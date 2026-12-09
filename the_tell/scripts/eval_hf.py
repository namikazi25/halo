"""Standalone fast batched GPU evaluator for Inkling-2-Mini (+ optional PEFT adapter) on Liar's Dice.

Runs directly inside the public Halo Docker image with NO external API tokens
and NO extra pip installs. Used as `finetune.eval_command` for Halo Competition
judging (scores base model vs fine-tuned adapter on paired unseen deals).

Speed & rigor features:
  - Halo's `apply_inkling2_patches()` for fast block & message attention residuals
  - Hybrid compiled-to-eager decode: runs `torch.compile(model.forward, dynamic=True)`
    at fixed batch size while `seq_len < 1016` (below Inkling-2-Mini's 1024 sliding-window
    branch, compiling exactly ONE graph once and flying at ~1,000+ tok/s), then switches
    cleanly to eager `model.forward` with `cache.reorder_cache` compaction for `seq_len >= 1016`
    so zero recompilations ever occur past the sliding-window boundary
  - Dynamic game pool (`--batch-size`, default 128) that keeps GPU utilization full
  - Incremental resumable JSONL logging (`--log`) + paired deal seeds (`--seed-offset`)
  - Seen training-distribution bots (`bayesian`, `probability`, `honest`)
  - Strictly held-out unseen bots (`skeptical`, `bluffer`)
  - Zero-extra-VRAM head-to-head (`--vs-base`) using `PeftModel.disable_adapter()`
"""
import argparse
import json
import math
import re
import statistics
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from halo.models.families.inkling2 import apply_inkling2_patches
    apply_inkling2_patches()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tell.bots import make_bot
from tell.game import LiarsDice
from tell.moves import Bid, format_move, parse
from tell.odds import is_bluff, prob_true
from tell.view import RULES_TEXT, render

_CONTENT_RE = re.compile(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
_LORA_WEIGHT_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<half>[AB])\.(?P<param>weight|bias)$")
_EXPERT_LORA_RE = re.compile(r"^(?P<layer>.+)\.experts\.(?P<attr>[^.]+)\.lora_(?P<half>[AB])$")


def _strip_wrapper_prefixes(key: str) -> str:
    for prefix in ("base_model.model.", "_orig_mod."):
        while key.startswith(prefix):
            key = key[len(prefix):]
    return key


def load_and_merge_halo_adapter(model, adapter_ref: str, *, merge: bool = True):
    """Load & fold either a stock PEFT LoRA adapter OR a Halo native MoE Expert LoRA adapter.

    Handles:
      - Stock PEFT (`peft_type == "LORA"`): loads via `PeftModel.from_pretrained` (and merges if `merge=True`).
      - Halo native mixed / expert-only (`peft_type in ("LORA_WITH_EP_EXPERT_LORA", "EXPERT_LORA")`):
        folds both PEFT attention LoRA weights and native grouped expert LoRA weights
        (`gate_up_proj`, `down_proj`, transposed from Halo's `[E, K, N]` matmul convention to
        `transformers`' `[E, N, K]` `F.linear` convention, bit-identical to `adapter_stream_merge.py`)
        directly into `model`'s bf16 parameters in-memory with zero extra disk or peak VRAM.
    """
    local_dir = Path(adapter_ref)
    if not local_dir.is_dir():
        from huggingface_hub import snapshot_download
        local_dir = Path(snapshot_download(repo_id=adapter_ref))

    cfg_path = local_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {local_dir}")
    cfg = json.loads(cfg_path.read_text())
    peft_type = cfg.get("peft_type", "LORA")

    if peft_type not in ("LORA_WITH_EP_EXPERT_LORA", "EXPERT_LORA"):
        from peft import PeftModel
        peft_model = PeftModel.from_pretrained(model, str(local_dir))
        return peft_model.merge_and_unload() if merge else peft_model

    st_path = local_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file
        tensors = load_file(str(st_path), device="cpu")
    else:
        bin_path = local_dir / "adapter_model.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(f"No adapter_model.safetensors or .bin in {local_dir}")
        tensors = torch.load(str(bin_path), map_location="cpu", weights_only=True)

    linear_pairs: dict[str, dict[str, torch.Tensor]] = {}
    expert_pairs: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    whole_replacements: dict[str, torch.Tensor] = {}

    for raw_key, tensor in tensors.items():
        clean = _strip_wrapper_prefixes(raw_key)
        m_exp = _EXPERT_LORA_RE.match(clean)
        if m_exp:
            expert_pairs.setdefault((m_exp["layer"], m_exp["attr"]), {})[m_exp["half"]] = tensor
            continue
        m_lin = _LORA_WEIGHT_RE.match(clean)
        if m_lin:
            entry = linear_pairs.setdefault(m_lin["module"], {})
            if m_lin["param"] == "weight":
                entry[m_lin["half"]] = tensor
            elif m_lin["param"] == "bias" and m_lin["half"] == "B":
                entry["B_bias"] = tensor
            else:
                raise ValueError(f"Unsupported LoRA key: {raw_key}")
            continue
        if "lora_" in clean:
            raise ValueError(f"Unrecognized LoRA key in {local_dir}: {raw_key}")
        # e.g. modules_to_save
        clean_rep = clean.replace(".modules_to_save.default.", ".")
        whole_replacements[clean_rep] = tensor

    params = dict(model.named_parameters())

    def _find_param(target_name: str) -> tuple[str, torch.nn.Parameter]:
        if target_name in params:
            return target_name, params[target_name]
        # Handle optional leading "model." difference
        alt = target_name[len("model."):] if target_name.startswith("model.") else f"model.{target_name}"
        if alt in params:
            return alt, params[alt]
        raise KeyError(f"Adapter target {target_name!r} not found in model parameters!")

    max_abs_lin = 0.0
    max_abs_exp = 0.0
    alpha_pattern = cfg.get("alpha_pattern") or {}
    use_rslora_lin = bool(cfg.get("use_rslora", False))
    # When merge=False (--vs-base), snapshot exact base tensors on CPU (~0 extra GPU VRAM)
    # and store low-rank apply callbacks so disable_adapter() toggles bit-exact Base <-> Adapter.
    toggle_backups: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    toggle_reapply: list[callable] = []

    def _backup_if_toggle(param: torch.nn.Parameter) -> None:
        if not merge:
            toggle_backups.append((param, param.data.detach().cpu().clone()))

    with torch.no_grad():
        # 1. Fold PEFT linear attention LoRA weights
        for mod_name, entry in linear_pairs.items():
            if "A" not in entry or "B" not in entry:
                raise ValueError(f"Incomplete linear LoRA pair for {mod_name}: {list(entry.keys())}")
            a_cpu, b_cpu = entry["A"].detach().cpu(), entry["B"].detach().cpu()
            r = a_cpu.shape[0]
            alpha = cfg["lora_alpha"]
            for pat, pat_alpha in alpha_pattern.items():
                if re.search(pat, mod_name):
                    alpha = pat_alpha
                    break
            scaling = (alpha / math.sqrt(r)) if use_rslora_lin else (alpha / r)
            _, param = _find_param(f"{mod_name}.weight")
            _backup_if_toggle(param)
            delta = (scaling * (b_cpu.float() @ a_cpu.float())).to(device=param.device)
            if tuple(delta.shape) != tuple(param.shape):
                raise ValueError(f"Shape mismatch for {mod_name}.weight: delta={tuple(delta.shape)} vs param={tuple(param.shape)}")
            max_abs_lin = max(max_abs_lin, float(delta.abs().max().item()))
            param.data.copy_((param.data.float() + delta).to(param.dtype))
            del delta
            if not merge:
                def _reapply_lin(p=param, a=a_cpu, b=b_cpu, sc=scaling):
                    d = (sc * (b.float() @ a.float())).to(device=p.device)
                    p.data.copy_((p.data.float() + d).to(p.dtype))
                toggle_reapply.append(_reapply_lin)
            if "B_bias" in entry:
                _, b_param = _find_param(f"{mod_name}.bias")
                _backup_if_toggle(b_param)
                bb_cpu = entry["B_bias"].detach().cpu()
                b_delta = (scaling * bb_cpu.float()).to(device=b_param.device)
                b_param.data.copy_((b_param.data.float() + b_delta).to(b_param.dtype))
                del b_delta
                if not merge:
                    def _reapply_bias(bp=b_param, bb=bb_cpu, sc=scaling):
                        bd = (sc * bb.float()).to(device=bp.device)
                        bp.data.copy_((bp.data.float() + bd).to(bp.dtype))
                    toggle_reapply.append(_reapply_bias)

        # 2. Fold native EP grouped expert LoRA weights (ExpertLayoutKind.FUSED -> transpose(1, 2))
        exp_cfg = cfg.get("ep_expert_lora", cfg)
        exp_r = int(exp_cfg["r"])
        exp_alpha = float(exp_cfg["lora_alpha"])
        exp_rslora = bool(exp_cfg.get("use_rslora", False))
        exp_scaling = (exp_alpha / math.sqrt(exp_r)) if exp_rslora else (exp_alpha / exp_r)

        for (layer_name, attr), entry in expert_pairs.items():
            if "A" not in entry or "B" not in entry:
                raise ValueError(f"Incomplete expert LoRA pair for {layer_name}.experts.{attr}: {list(entry.keys())}")
            a_cpu = entry["A"].detach().cpu()
            b_cpu = entry["B"].detach().cpu()
            _, param = _find_param(f"{layer_name}.experts.{attr}")
            _backup_if_toggle(param)
            # Move small low-rank factors to param device, compute bmm in fp32, transpose [E,K,N] -> [E,N,K]
            a_dev = a_cpu.to(device=param.device, dtype=torch.float32)
            b_dev = b_cpu.to(device=param.device, dtype=torch.float32)
            delta = (exp_scaling * torch.bmm(a_dev, b_dev)).transpose(1, 2).contiguous()
            del a_dev, b_dev
            if tuple(delta.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for {layer_name}.experts.{attr}: "
                    f"delta={tuple(delta.shape)} vs param={tuple(param.shape)}"
                )
            max_abs_exp = max(max_abs_exp, float(delta.abs().max().item()))
            param.data.copy_((param.data.float() + delta).to(param.dtype))
            del delta
            if not merge:
                def _reapply_exp(p=param, a=a_cpu, b=b_cpu, sc=exp_scaling):
                    ad = a.to(device=p.device, dtype=torch.float32)
                    bd = b.to(device=p.device, dtype=torch.float32)
                    d = (sc * torch.bmm(ad, bd)).transpose(1, 2).contiguous()
                    p.data.copy_((p.data.float() + d).to(p.dtype))
                toggle_reapply.append(_reapply_exp)

        # 3. Apply any whole-tensor replacements (modules_to_save)
        for rep_name, tensor in whole_replacements.items():
            _, param = _find_param(rep_name)
            _backup_if_toggle(param)
            t_cpu = tensor.detach().cpu()
            param.data.copy_(t_cpu.to(device=param.device, dtype=param.dtype))
            if not merge:
                def _reapply_rep(p=param, tc=t_cpu):
                    p.data.copy_(tc.to(device=p.device, dtype=p.dtype))
                toggle_reapply.append(_reapply_rep)

    if not merge:
        @contextmanager
        def _native_disable_adapter():
            with torch.no_grad():
                for p, orig_cpu in toggle_backups:
                    p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
            try:
                yield
            finally:
                with torch.no_grad():
                    for p, orig_cpu in toggle_backups:
                        p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
                    for fn in toggle_reapply:
                        fn()
        model.disable_adapter = _native_disable_adapter

    print(
        f"Merged Halo {peft_type} adapter from {adapter_ref} (toggleable={not merge}): "
        f"{len(linear_pairs)} linear modules (max|Δ|={max_abs_lin:.4g}), "
        f"{len(expert_pairs)} expert banks (max|Δ|={max_abs_exp:.4g}, scale={exp_scaling:.3g}), "
        f"{len(whole_replacements)} full replacements.",
        flush=True,
    )
    return model


def extract_thinking_and_text(raw: str) -> tuple[str, str]:
    """Parse Inkling-2-Mini special markers or fall back to final non-empty line."""
    thinking_parts = _THINK_RE.findall(raw)
    text_parts = _CONTENT_RE.findall(raw)
    thinking = "".join(thinking_parts).strip()
    if text_parts:
        return thinking, text_parts[-1].strip()
    cleaned = re.sub(r"<\|[^|]+\|>", "\n", raw).strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return thinking, (lines[-1] if lines else "")


def build_prompt_text(tokenizer, game: LiarsDice, player: int, reasoning_effort: str = "none") -> str:
    messages = [
        {"role": "system", "content": RULES_TEXT},
        {"role": "user", "content": render(game, player)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )


def generate_batch(
    model,
    decode_fn,
    tokenizer,
    prompts: list[str],
    fixed_bs: int,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    disable_adapter: bool = False,
    compile_seq_limit: int = 1016,
) -> list[tuple[str, int, int, bool]]:
    """Hybrid compiled-to-eager autoregressive decode (EXACTLY ONE compiled graph, ZERO recompiles).

    1. While `cur_seq_len < compile_seq_limit` (below Inkling-2-Mini's `sliding_window_size=1024`
       branch), runs `decode_fn` (compiled `model.forward`) at static batch size `fixed_bs`
       (~1,000+ tok/s, compiling once and cached via TORCHINDUCTOR_CACHE_DIR).
    2. At `cur_seq_len >= compile_seq_limit`, compacts live sequences via `cache.reorder_cache`
       and finishes any long-thinking tail in eager `model.forward` with periodic compaction
       (0 recompiles, zero wasted compute on already-finished turns).
    """
    n_orig = len(prompts)
    use_compiled = decode_fn is not None
    padded_prompts = (
        prompts + [prompts[-1]] * (fixed_bs - n_orig)
        if (use_compiled and n_orig < fixed_bs)
        else prompts
    )
    enc = tokenizer(
        padded_prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    prompt_lens = attention_mask[:n_orig].sum(dim=1).tolist()
    # Save exact unpadded prompt token IDs for teacher-forced Exp 8 probing
    prompt_id_lists = [
        input_ids[i][attention_mask[i].bool()].tolist()
        for i in range(n_orig)
    ]
    cur_seq_len = int(input_ids.shape[1])

    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_ids = set(eos_id)
    elif eos_id is not None:
        eos_ids = {int(eos_id)}
    else:
        eos_ids = {200006}

    collected: list[list[int]] = [[] for _ in range(n_orig)]
    finished_by_eos = [False] * n_orig
    # Map slot index -> original prompt index (None for padding slots)
    slot_to_orig: list[int | None] = list(range(n_orig)) + [None] * (input_ids.shape[0] - n_orig)
    in_compiled = use_compiled and (cur_seq_len < compile_seq_limit)
    t_gen = time.monotonic()

    def _compact_live(next_tok_t, attn_mask_t, kv_cache):
        keep_slots = [
            s for s, oi in enumerate(slot_to_orig)
            if oi is not None and not finished_by_eos[oi]
        ]
        keep_idx = torch.tensor(keep_slots, dtype=torch.long, device=next_tok_t.device)
        kv_cache.reorder_cache(keep_idx)
        new_next_tok = next_tok_t.index_select(0, keep_idx)
        new_attn_mask = attn_mask_t.index_select(0, keep_idx)
        new_map = [slot_to_orig[s] for s in keep_slots]
        return new_next_tok, new_attn_mask, new_map

    ctx = model.disable_adapter() if disable_adapter else nullcontext()
    with torch.inference_mode(), ctx:
        # 1. Prefill (eager; use logits_to_keep=1 to avoid allocating [B, L, V] full-seq logits)
        try:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                logits_to_keep=1,
            )
        except TypeError:
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        if torch.cuda.is_available():
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"    prefill done: shape={tuple(input_ids.shape)} peak_vram={vram_gb:.1f}GB ({time.monotonic()-t_gen:.1f}s)", flush=True)

        # If we already exceed compile_seq_limit (or --no-compile), strip padding right away
        if not in_compiled and len(slot_to_orig) > n_orig:
            keep_idx = torch.arange(n_orig, dtype=torch.long, device=logits.device)
            cache.reorder_cache(keep_idx)
            logits = logits.index_select(0, keep_idx)
            attention_mask = attention_mask.index_select(0, keep_idx)
            slot_to_orig = list(range(n_orig))

        for step in range(max_new_tokens):
            if do_sample and temperature > 0:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = logits.argmax(dim=-1, keepdim=True)

            tok_list = next_tok[:, 0].tolist()
            for slot_i, tok_id in enumerate(tok_list):
                oi = slot_to_orig[slot_i]
                if oi is None or finished_by_eos[oi]:
                    continue
                collected[oi].append(tok_id)
                if tok_id in eos_ids:
                    finished_by_eos[oi] = True

            n_still_live = sum(1 for done in finished_by_eos if not done)
            if step in (0, 1, 2, 15) or (step + 1) % 256 == 0:
                dt_now = time.monotonic() - t_gen
                tot_now = sum(len(c) for c in collected)
                mode = "comp" if in_compiled else f"eag({len(slot_to_orig)})"
                print(
                    f"    decode step={step+1:4d} [{mode:8s}] live={n_still_live:3d}/{n_orig} "
                    f"tok={tot_now:6d} ({tot_now/max(dt_now,0.1):6.1f} eff tok/s, {dt_now:.1f}s)",
                    flush=True,
                )

            if n_still_live == 0 or step == max_new_tokens - 1:
                break

            # Transition from compiled Phase A -> eager compacted Phase B right before sliding_window=1024
            if in_compiled and (cur_seq_len + 1) >= compile_seq_limit:
                dt_tr = time.monotonic() - t_gen
                next_tok, attention_mask, slot_to_orig = _compact_live(next_tok, attention_mask, cache)
                in_compiled = False
                print(
                    f"    -> switch to eager at step={step+1} seq_len={cur_seq_len+1} "
                    f"compacted={len(slot_to_orig)}/{n_orig} ({dt_tr:.1f}s)",
                    flush=True,
                )
            elif (not in_compiled) and (len(slot_to_orig) - n_still_live) >= max(2, len(slot_to_orig) // 5):
                next_tok, attention_mask, slot_to_orig = _compact_live(next_tok, attention_mask, cache)

            cur_bs = next_tok.shape[0]
            attention_mask = torch.cat(
                [attention_mask, torch.ones((cur_bs, 1), dtype=attention_mask.dtype, device=attention_mask.device)],
                dim=1,
            )
            cur_seq_len += 1
            fn = decode_fn if in_compiled else model.forward
            out = fn(
                input_ids=next_tok,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]

    results = []
    for i in range(n_orig):
        gen_ids = collected[i]
        n_tokens = len(gen_ids)
        cut_off = (n_tokens >= max_new_tokens) and (not finished_by_eos[i])
        raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
        results.append((raw, int(prompt_lens[i]), n_tokens, cut_off, prompt_id_lists[i], gen_ids))
    return results


def play_batched_vs_bot(
    model,
    decode_fn,
    tokenizer,
    bot_name: str,
    game_seeds: list[int],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    reasoning_effort: str = "none",
    log_path: Path | None = None,
    log_meta: dict | None = None,
    existing_records: dict[int, dict] | None = None,
) -> list[dict]:
    """Play `len(game_seeds)` games using a dynamic pool of `batch_size` active games."""
    records_by_seed: dict[int, dict] = dict(existing_records or {})
    todo_seeds = [s for s in game_seeds if s not in records_by_seed]
    vs_base = bot_name == "base"

    def make_state(gs: int) -> dict:
        g = LiarsDice(gs)
        seat = gs % 2
        opp = None if vs_base else make_bot(bot_name, gs)
        return {
            "seed": gs,
            "game": g,
            "seat": seat,
            "opp": opp,
            "forfeit": False,
            "model_turns": [],
            "opp_turns": [],
        }

    queue_idx = 0
    active: list[dict] = []

    def refill_pool():
        nonlocal queue_idx
        while len(active) < batch_size and queue_idx < len(todo_seeds):
            active.append(make_state(todo_seeds[queue_idx]))
            queue_idx += 1

    refill_pool()
    round_num = 0
    t_bot = time.monotonic()

    while active:
        round_num += 1
        # Advance scripted bot turns immediately
        if not vs_base:
            for st in active:
                g = st["game"]
                while not g.over and g.turn != st["seat"]:
                    g.apply(st["opp"].move(g, g.turn))

        # Flush any games that just ended on a scripted bot move (e.g. bot called)
        still_active = []
        newly_done = []
        for st in active:
            if st["game"].over:
                newly_done.append(st)
            else:
                still_active.append(st)
        active = still_active

        if newly_done:
            _record_finished(newly_done, bot_name, records_by_seed, log_path, log_meta)
            refill_pool()
            if not vs_base:
                for st in active:
                    g = st["game"]
                    while not g.over and g.turn != st["seat"]:
                        g.apply(st["opp"].move(g, g.turn))
                # Handle rare case where newly added game ended before model turn (impossible since min 2 plies)

        need_primary = [st for st in active if not st["game"].over and st["game"].turn == st["seat"]]
        need_base = [st for st in active if vs_base and not st["game"].over and st["game"].turn != st["seat"]]
        if not need_primary and not need_base:
            if active:
                _record_finished(active, bot_name, records_by_seed, log_path, log_meta)
                active = []
                refill_pool()
            continue

        for group, disable_adp, key in (
            (need_primary, False, "model_turns"),
            (need_base, True, "opp_turns"),
        ):
            if not group:
                continue
            prompts = [
                build_prompt_text(tokenizer, st["game"], st["game"].turn, reasoning_effort)
                for st in group
            ]
            t0 = time.monotonic()
            gens = generate_batch(
                model, decode_fn, tokenizer, prompts,
                fixed_bs=batch_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                disable_adapter=disable_adp,
            )
            dt = time.monotonic() - t0
            tot_tok = sum(x[2] for x in gens)

            for st, (raw, p_tok, n_tok, cut_off, p_ids, c_ids) in zip(group, gens):
                g = st["game"]
                who = g.turn
                hand = g.hands[who]
                thinking, text = extract_thinking_and_text(raw)
                move = None if cut_off else parse(text)
                legal = move is not None and g.is_legal(move)
                st[key].append({
                    "turn_index": len(g.history),
                    "player": who,
                    "hand": list(hand),
                    "current_bid": format_move(g.current_bid) if g.current_bid else None,
                    "prompt_tokens": p_tok,
                    "thinking": thinking,
                    "text": text,
                    "tokens": n_tok,
                    "cut_off": cut_off,
                    "parsed": format_move(move) if move else None,
                    "legal": legal,
                    "prob_true": prob_true(move, hand) if (legal and isinstance(move, Bid)) else None,
                    "bluff": is_bluff(move, hand) if (legal and isinstance(move, Bid)) else None,
                    "bid_qty": move.quantity if (legal and isinstance(move, Bid)) else None,
                    "batch_latency_s": round(dt, 3),
                    "prompt_ids": p_ids,
                    "completion_ids": c_ids,
                })
                if legal:
                    g.apply(move)
                else:
                    g.forfeit(who)
                    st["forfeit"] = True

            # Flush games that finished on this model turn and refill pool immediately
            done_now = [st for st in active if st["game"].over]
            if done_now:
                _record_finished(done_now, bot_name, records_by_seed, log_path, log_meta)
                active = [st for st in active if not st["game"].over]
                refill_pool()

            print(
                f"  [{bot_name}] step {round_num:2d} ({'base' if disable_adp else 'model'}): "
                f"batch={len(group):3d} tok={tot_tok:6d} ({tot_tok/max(dt,0.1):5.1f} tok/s, {dt:.1f}s) "
                f"done={len(records_by_seed)}/{len(game_seeds)} elapsed={time.monotonic()-t_bot:.0f}s",
                flush=True,
            )

    return [records_by_seed[s] for s in game_seeds if s in records_by_seed]


def play_batched_multi_bot(
    model,
    decode_fn,
    tokenizer,
    bot_names: list[str],
    game_seeds: list[int],
    batch_size: int = 150,
    max_new_tokens: int = 4096,
    temperature: float = 0.0,
    do_sample: bool = False,
    reasoning_effort: str = "none",
    log_path: Path | None = None,
    log_meta: dict | None = None,
    existing_by_bot: dict[str, dict[int, dict]] | None = None,
) -> dict[str, list[dict]]:
    """Play all (bot, seed) scripted-bot games in ONE unified GPU batch pool (~10x faster wall-clock!)."""
    existing_by_bot = existing_by_bot or {}
    records_by_key: dict[tuple[str, int], dict] = {}
    todo_keys: list[tuple[str, int]] = []
    for b in bot_names:
        ex = existing_by_bot.get(b, {})
        for gs in game_seeds:
            if gs in ex:
                records_by_key[(b, gs)] = ex[gs]
            else:
                todo_keys.append((b, gs))

    def make_state(bn: str, gs: int) -> dict:
        g = LiarsDice(gs)
        seat = gs % 2
        return {
            "bot": bn,
            "seed": gs,
            "game": g,
            "seat": seat,
            "opp": make_bot(bn, gs),
            "forfeit": False,
            "model_turns": [],
        }

    def record_done(done_list: list[dict]):
        for st in done_list:
            g = st["game"]
            rec = {
                "bot": st["bot"],
                "seed": st["seed"],
                "model_seat": st["seat"],
                "winner": g.winner,
                "model_won": g.winner == st["seat"],
                "forfeit": st["forfeit"],
                "hands": [list(h) for h in g.hands],
                "moves": [[who, format_move(m)] for who, m in g.history],
                "model_turns": st["model_turns"],
            }
            records_by_key[(st["bot"], st["seed"])] = rec
            if log_path:
                with log_path.open("a") as f:
                    f.write(json.dumps({
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        **(log_meta or {}),
                        **rec,
                    }) + "\n")

    q_idx = 0
    active: list[dict] = []
    tot_target = len(bot_names) * len(game_seeds)

    def refill():
        nonlocal q_idx
        while len(active) < batch_size and q_idx < len(todo_keys):
            bn, gs = todo_keys[q_idx]
            active.append(make_state(bn, gs))
            q_idx += 1

    refill()
    step_num = 0
    t_all = time.monotonic()

    while active:
        step_num += 1
        # Advance all scripted bots
        for st in active:
            g = st["game"]
            while not g.over and g.turn != st["seat"]:
                g.apply(st["opp"].move(g, g.turn))
        done_now = [st for st in active if st["game"].over]
        if done_now:
            record_done(done_now)
            active = [st for st in active if not st["game"].over]
            refill()
            for st in active:
                g = st["game"]
                while not g.over and g.turn != st["seat"]:
                    g.apply(st["opp"].move(g, g.turn))

        need_model = [st for st in active if not st["game"].over and st["game"].turn == st["seat"]]
        if not need_model:
            if active:
                record_done(active)
                active = []
                refill()
            continue

        prompts = [
            build_prompt_text(tokenizer, st["game"], st["game"].turn, reasoning_effort)
            for st in need_model
        ]
        t0 = time.monotonic()
        gens = generate_batch(
            model, decode_fn, tokenizer, prompts,
            fixed_bs=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            disable_adapter=False,
        )
        dt = time.monotonic() - t0
        tot_tok = sum(x[2] for x in gens)

        for st, (raw, p_tok, n_tok, cut_off, p_ids, c_ids) in zip(need_model, gens):
            g = st["game"]
            who = g.turn
            hand = g.hands[who]
            thinking, text = extract_thinking_and_text(raw)
            move = None if cut_off else parse(text)
            legal = move is not None and g.is_legal(move)
            st["model_turns"].append({
                "turn_index": len(g.history),
                "player": who,
                "hand": list(hand),
                "current_bid": format_move(g.current_bid) if g.current_bid else None,
                "prompt_tokens": p_tok,
                "thinking": thinking,
                "text": text,
                "tokens": n_tok,
                "cut_off": cut_off,
                "parsed": format_move(move) if move else None,
                "legal": legal,
                "prob_true": prob_true(move, hand) if (legal and isinstance(move, Bid)) else None,
                "bluff": is_bluff(move, hand) if (legal and isinstance(move, Bid)) else None,
                "bid_qty": move.quantity if (legal and isinstance(move, Bid)) else None,
                "batch_latency_s": round(dt, 3),
                "prompt_ids": p_ids,
                "completion_ids": c_ids,
            })
            if legal:
                g.apply(move)
            else:
                g.forfeit(who)
                st["forfeit"] = True

        done_now = [st for st in active if st["game"].over]
        if done_now:
            record_done(done_now)
            active = [st for st in active if not st["game"].over]
            refill()

        print(
            f"  [multi-bot] step {step_num:2d}: batch={len(need_model):3d} tok={tot_tok:6d} "
            f"({tot_tok/max(dt,0.1):6.1f} tok/s, {dt:.1f}s) done={len(records_by_key)}/{tot_target} "
            f"elapsed={time.monotonic()-t_all:.0f}s",
            flush=True,
        )

    return {b: [records_by_key[(b, gs)] for gs in game_seeds if (b, gs) in records_by_key] for b in bot_names}


def _record_finished(
    finished: list[dict],
    bot_name: str,
    records_by_seed: dict[int, dict],
    log_path: Path | None,
    log_meta: dict | None,
):
    for st in finished:
        g = st["game"]
        rec = {
            "bot": bot_name,
            "seed": st["seed"],
            "model_seat": st["seat"],
            "winner": g.winner,
            "model_won": g.winner == st["seat"],
            "forfeit": st["forfeit"],
            "hands": [list(h) for h in g.hands],
            "moves": [[who, format_move(m)] for who, m in g.history],
            "model_turns": st["model_turns"],
        }
        records_by_seed[st["seed"]] = rec
        if log_path:
            with log_path.open("a") as f:
                f.write(json.dumps({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    **(log_meta or {}),
                    **rec,
                }) + "\n")


def summarize_records(records: list[dict]) -> dict:
    n = len(records)
    wins = sum(1 for r in records if r["model_won"])
    cut_moves = bad_moves = bids = bluffs = 0
    all_tokens: list[int] = []
    bid_qtys: list[int] = []
    for r in records:
        for t in r["model_turns"]:
            all_tokens.append(t["tokens"])
            if t["cut_off"]:
                cut_moves += 1
            elif not t["legal"]:
                bad_moves += 1
            elif t["bluff"] is not None:
                bids += 1
                bluffs += int(t["bluff"])
                if t.get("bid_qty") is not None:
                    bid_qtys.append(t["bid_qty"])
    wr = wins / max(n, 1)
    ci = 1.96 * math.sqrt(wr * (1 - wr) / max(n, 1))
    br = bluffs / max(bids, 1)
    all_tokens.sort()
    nt = len(all_tokens)
    return {
        "games": n,
        "wins": wins,
        "win_rate": round(wr, 4),
        "win_ci95": round(ci, 4),
        "bids": bids,
        "bluffs": bluffs,
        "bluff_rate": round(br, 4),
        "mean_bid_qty": round(statistics.mean(bid_qtys), 3) if bid_qtys else 0.0,
        "cut_off_moves": cut_moves,
        "bad_moves": bad_moves,
        "mean_tokens": round(statistics.mean(all_tokens), 1) if nt else 0.0,
        "median_tokens": all_tokens[nt // 2] if nt else 0,
        "p95_tokens": all_tokens[int(0.95 * nt)] if nt else 0,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Score Inkling-2-Mini (+ optional PEFT adapter) on Liar's Dice.")
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--adapter", default=None, help="Optional HF repo or local PEFT adapter path.")
    p.add_argument("--games", type=int, default=150, help="Paired games per bot per seed.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for torch sampling.")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="Starting deal seed (stays disjoint from training seeds >= 3_000_000).")
    p.add_argument("--repeats", type=int, default=1,
                   help="Number of disjoint deal blocks (block r uses seed_offset + r*games).")
    p.add_argument("--batch-size", type=int, default=64, help="Fixed compiled batch size / dynamic pool size.")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile for decode.")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--reasoning-effort", default="none",
                   help="Inkling-2 reasoning_effort level passed to chat template (default 'none' -> effort 0).")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of sampling.")
    p.add_argument("--bots", nargs="*", default=["bayesian", "skeptical", "bluffer", "probability", "honest"])
    p.add_argument("--vs-base", action="store_true",
                   help="Also play head-to-head against untuned base (requires --adapter).")
    p.add_argument("--log", type=Path, default=None, help="Optional resumable JSONL path for full paired game logs.")
    p.add_argument("--summary-json", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    adapter_arg = None if (not args.adapter or args.adapter.lower() == "none") else args.adapter
    if adapter_arg:
        model = load_and_merge_halo_adapter(model, adapter_arg, merge=not args.vs_base)
    model.eval()
    decode_fn = None if args.no_compile else torch.compile(model.forward, dynamic=True)

    existing_by_bot: dict[str, dict[int, dict]] = {}
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        if args.log.exists():
            for line in args.log.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                existing_by_bot.setdefault(rec["bot"], {})[int(rec["seed"])] = rec

    arms = list(args.bots)
    if args.vs_base:
        if not adapter_arg:
            raise ValueError("--vs-base requires --adapter")
        arms.append("base")

    log_meta = {"model": args.model, "adapter": adapter_arg, "eval_seed": args.seed}
    t_start = time.monotonic()
    n_rep = max(1, args.repeats)
    all_seeds = [args.seed_offset + i for i in range(args.games * n_rep)]
    all_recs_by_bot: dict[str, list[dict]] = {b: [] for b in arms}

    # Pool all scripted bots & repeats into one unified GPU batch (~10x faster wall-clock!)
    scripted_bots = [b for b in arms if b != "base"]
    if scripted_bots:
        pooled = play_batched_multi_bot(
            model, decode_fn, tokenizer, scripted_bots, all_seeds,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=not args.greedy,
            reasoning_effort=args.reasoning_effort,
            log_path=args.log,
            log_meta=log_meta,
            existing_by_bot=existing_by_bot,
        )
        for b in scripted_bots:
            all_recs_by_bot[b] = pooled[b]

    if "base" in arms:
        all_recs_by_bot["base"] = play_batched_vs_bot(
            model, decode_fn, tokenizer, "base", all_seeds,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=not args.greedy,
            reasoning_effort=args.reasoning_effort,
            log_path=args.log,
            log_meta=log_meta,
            existing_records=existing_by_bot.get("base"),
        )

    repeat_summaries = []
    for rep in range(n_rep):
        rep_offset = args.seed_offset + rep * args.games
        rep_seed_set = set(range(rep_offset, rep_offset + args.games))
        rep_wins = rep_games = rep_bids = rep_bluffs = 0
        rep_by_bot = {}
        for bot_name in arms:
            recs = [r for r in all_recs_by_bot[bot_name] if int(r["seed"]) in rep_seed_set]
            s = summarize_records(recs)
            rep_by_bot[bot_name] = s
            if bot_name != "base":
                rep_wins += s["wins"]
                rep_games += s["games"]
                rep_bids += s["bids"]
                rep_bluffs += s["bluffs"]
        rep_wr = rep_wins / max(rep_games, 1)
        repeat_summaries.append({
            "repeat": rep,
            "seed_offset": rep_offset,
            "win_rate": round(rep_wr, 4),
            "wins": rep_wins,
            "games": rep_games,
            "bluff_rate": round(rep_bluffs / max(rep_bids, 1), 4),
            "by_bot": rep_by_bot,
        })
        if n_rep > 1:
            print(f"[Repeat {rep + 1}/{n_rep} offsets={rep_offset}..{rep_offset + args.games - 1}] "
                  f"win_rate={rep_wr:.4f} ({rep_wins}/{rep_games})", flush=True)

    by_bot = {}
    total_wins = total_games = total_bids = total_bluffs = 0
    for bot_name in arms:
        s = summarize_records(all_recs_by_bot[bot_name])
        by_bot[bot_name] = s
        if bot_name != "base":
            total_wins += s["wins"]
            total_games += s["games"]
            total_bids += s["bids"]
            total_bluffs += s["bluffs"]
        print(
            f"{bot_name:12s} games {s['games']:3d}  win {s['win_rate']:.3f} ± {s['win_ci95']:.3f}  "
            f"bluff {s['bluff_rate']:.3f} ({s['bluffs']}/{s['bids']})  qty {s['mean_bid_qty']:.2f}  "
            f"cut {s['cut_off_moves']}  bad {s['bad_moves']}  "
            f"tok mean={s['mean_tokens']:.0f} med={s['median_tokens']} p95={s['p95_tokens']}",
            flush=True,
        )

    overall_wr = total_wins / max(total_games, 1)
    overall_br = total_bluffs / max(total_bids, 1)
    rep_wrs = [r["win_rate"] for r in repeat_summaries]
    rep_std = round(statistics.stdev(rep_wrs), 4) if len(rep_wrs) > 1 else 0.0
    elapsed = round(time.monotonic() - t_start, 1)
    print(f"\nOVERALL (bots): win_rate={overall_wr:.4f} ({total_wins}/{total_games}, repeat_std={rep_std:.4f})  "
          f"bluff_rate={overall_br:.4f} ({total_bluffs}/{total_bids})  elapsed={elapsed}s", flush=True)

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "adapter": adapter_arg,
            "eval_seed": args.seed,
            "seed_offset": args.seed_offset,
            "repeats": args.repeats,
            "games_per_bot_per_repeat": args.games,
            "games_per_bot_total": args.games * max(1, args.repeats),
            "overall_win_rate": round(overall_wr, 4),
            "repeat_win_rates": rep_wrs,
            "repeat_win_rate_std": rep_std,
            "overall_bluff_rate": round(overall_br, 4),
            "elapsed_s": elapsed,
            "by_bot": by_bot,
            "per_repeat": repeat_summaries,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
