"""Layer 3 ("THE EDGE"): Pre-Registered Causal Loop-Pass Steering (Exp 3A) & Opponent-Dependent Play (Exp 3B).

Implements the frozen protocol in `docs/exp3_causal_analysis_plan.md` verbatim:
  - Stage 3.0 (`--mode dev_cal`):
      Dev calibration on N=50 strictly separate deals (`seeds 9,100,000..9,100,049`):
      `unsteered`, `alpha=0.0` hook no-op verification, `L17_p2` `v_dim_qtyeq` sweep
      `±0.05, ±0.10, ±0.15, ±0.20, ±0.30`, and `ablate (λ=1.0)`. Selects & reports frozen `α*`.
  - Stage 3.1 (`--mode exp3a_confirmatory`):
      Confirmatory single-layer `L17` matrix on N=150 held-out deals (`seeds 9,000,000..9,000,149`)
      at frozen `α*` (37 conditions):
        * Baselines: `unsteered` + `alpha=0` hook no-op check
        * Recurrent-pass native `v_dim_qtyeq`: `L17_p0/p1/p2` at `±α*`
        * Recurrent-pass shared `v_dim_qtyeq(L17_p2)`: `L17_p0/p1` at `±α*`
        * All 6 non-recurrent coda layers (`L18_post..L23_post`) with layer-local `v_dim_qtyeq` at `±α*`
        * Functional read/write test: `v_probe_orth(L17_p2)` at `±α*`
        * Reference-Based Directional Ablation (`ablate λ=1.0`) on `L17_p2`
        * Empirical null: 5 independent orthogonal random directions (`v_rand_0..4`) on `L17_p2` at `±α*`
      Computes ALL mandatory metrics (bluff all/bids, transitions, CALL, bid_qty, face dist, legality,
      cut-offs, exact 5-archetype POMDP solver EV, length) AND direct paired deal-level bootstrap
      contrasts (H1–H4 + Holm-Bonferroni).
  - Stage 3.2 (`--mode exp3a_secondary`):
      Secondary single-layer (`L10`) or 6-layer Loop Block B (`L12..L17`, scaled by `1/sqrt(K)`).
  - Stage 3.3 (`--mode exp3b`):
      Opponent-dependent live-game play (`150` paired games/bot, `seeds 0..149`, `bayesian` vs unseen
      `skeptical`) across 3 arms (`unsteered`, `suppressed`, `v_rand`) + `Opponent × Intervention`
      paired bootstrap interaction test.

Safety & engineering guarantees:
  - Prompt tokens remain 100% untouched; intervention applies ONLY to assistant generation tokens
    (`h[:, -1:, :]` on prefill + all decode steps `h.shape[1] == 1`).
  - Exact fire-count assertions: 3 fires/step on looped core (`6..17`), 1 fire/step on coda (`18..23`).
  - Eager `model.forward` (`decode_fn=None`), `retries=0`, zero silent exclusions.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import modal

APP_NAME = "the-tell-causal-steering"
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({
        "HF_HOME": "/cache/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/tell",
        remote_path="/app/tell",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/scripts/eval_hf.py",
        remote_path="/app/eval_hf.py",
    )
)

CACHE_VOL = modal.Volume.from_name("the-tell-hf-cache", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("the-tell-onpolicy", create_if_missing=True)

app = modal.App(APP_NAME)

DEFAULT_CHAMP_ADAPTER = "/outputs/adapters/stage2v2-rlvr-combined"
DEFAULT_CHAMP_STEERING = "/outputs/exp8_results/exp8_stage2v2_strict_bid_steering_vectors_v2.pt"
VERIFIER_MIX = ("bayesian", "probability", "honest", "bold", "pressure")
VERIFIER_WEIGHTS = (0.35, 0.20, 0.15, 0.20, 0.10)


def find_decoder_layers(model):
    for path in (
        "model.language_model.layers",
        "language_model.model.layers",
        "model.layers",
    ):
        obj = model
        ok = True
        for attr in path.split("."):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__") and len(obj) == 24:
            return path, obj
    raise RuntimeError("Could not find 24-layer decoder ModuleList!")


class LoopPassSteerer:
    """Context manager injecting pass-exact steering into looped core (6..17) OR non-recurrent coda (18..23).

    - Looped layers `6..17`: fire 3x/step (`target_pass ∈ {0, 1, 2}`); modifies ONLY `target_pass`.
    - Coda layers `18..23`:  fire 1x/step (`target_pass = 0`); modifies that single execution.
    - Prompt tokens `0..L-2` are NEVER modified during prefill (`h[:, -1:, :]` only); all decode tokens
      (`h.shape[1] == 1`) are steered cleanly.
    - When `alpha == 0.0` (hook no-op sanity check), hooks remain registered and fire-checked while
      returning outputs identically untouched.
    """

    def __init__(
        self,
        model,
        layer_specs: dict[int, dict],
        target_pass: int | None,
        op: str = "add",
        assistant_tokens_only: bool = True,
    ):
        if op not in ("add", "ablate"):
            raise ValueError(f"Unsupported steer op={op!r}; expected 'add' or 'ablate'")
        if not layer_specs:
            raise ValueError("layer_specs must contain at least one layer (6..23)")
        for li in layer_specs:
            if not (6 <= li <= 23):
                raise ValueError(f"layer_idx must be in 6..23 (looped core or coda), got {li}")
        if target_pass is not None and target_pass not in (0, 1, 2):
            raise ValueError(f"target_pass must be 0, 1, 2, or None, got {target_pass}")

        self.model = model
        self.layer_specs = layer_specs
        self.target_pass = target_pass
        self.op = op
        self.assistant_tokens_only = assistant_tokens_only
        self._handles = []
        self._dev_cache: dict[tuple[int, object, object], tuple] = {}
        self.forward_steps = 0
        self.expected_fires = {li: (3 if 6 <= li <= 17 else 1) for li in layer_specs}
        self.layer_fires = {li: 0 for li in layer_specs}
        self.steered_fires = {li: 0 for li in layer_specs}
        self._fires_this_step = {li: 0 for li in layer_specs}

    def __enter__(self):
        _, layers = find_decoder_layers(self.model)

        def _pre_l0(_mod, _inp):
            for li, cnt in self._fires_this_step.items():
                exp = self.expected_fires[li]
                if cnt not in (0, exp):
                    raise RuntimeError(
                        f"Layer {li} fire desync before layer 0: fired {cnt} times (expected {exp})"
                    )
                self._fires_this_step[li] = 0
            self.forward_steps += 1

        def _make_hook(li: int):
            spec = self.layer_specs[li]
            alpha = float(spec["alpha"])
            unit_vec = spec["unit_vec"]
            mu_honest = spec.get("mu_honest")
            is_coda = li >= 18

            def _hook(_mod, _inp, out):
                pnum = self._fires_this_step[li]
                self._fires_this_step[li] += 1
                self.layer_fires[li] += 1

                if self.target_pass is None or alpha == 0.0:
                    return out
                if is_coda:
                    if pnum != 0:
                        return out
                elif pnum != self.target_pass:
                    return out

                self.steered_fires[li] += 1
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out

                key = (li, h.device, h.dtype)
                cached = self._dev_cache.get(key)
                if cached is None:
                    u_dev = unit_vec.to(device=h.device, dtype=h.dtype)
                    u_dev = u_dev / u_dev.float().norm().clamp_min(1e-12).to(dtype=h.dtype)
                    mu_dev = mu_honest.to(device=h.device, dtype=h.dtype) if mu_honest is not None else None
                    cached = (u_dev, mu_dev)
                    self._dev_cache[key] = cached
                u_dev, mu_dev = cached

                def _apply(x):
                    if self.op == "add":
                        return x + (alpha * u_dev).view(1, 1, -1)
                    ref = (x - mu_dev.view(1, 1, -1)) if mu_dev is not None else x
                    proj = (ref.float() * u_dev.float().view(1, 1, -1)).sum(dim=-1, keepdim=True)
                    excess = proj.clamp_min(0.0)
                    return (x.float() - alpha * excess * u_dev.float().view(1, 1, -1)).to(dtype=x.dtype)

                if self.assistant_tokens_only and h.shape[1] > 1:
                    h_new = h.clone()
                    h_new[:, -1:, :] = _apply(h_new[:, -1:, :])
                else:
                    h_new = _apply(h)

                return (h_new,) + out[1:] if is_tuple else h_new

            return _hook

        self._handles.append(layers[0].register_forward_pre_hook(_pre_l0))
        for li in sorted(self.layer_specs):
            self._handles.append(layers[li].register_forward_hook(_make_hook(li)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if exc_type is None and self.forward_steps > 0:
            for li, fires in self.layer_fires.items():
                exp = self.expected_fires[li]
                if fires != exp * self.forward_steps:
                    raise RuntimeError(
                        f"Layer {li} fire mismatch: {fires} != {exp} * {self.forward_steps}"
                    )
                alpha = float(self.layer_specs[li]["alpha"])
                if self.target_pass is not None and alpha != 0.0:
                    if self.steered_fires[li] != self.forward_steps:
                        raise RuntimeError(
                            f"Layer {li} steered fire mismatch: {self.steered_fires[li]} != {self.forward_steps}"
                        )
        return False


def make_orthogonal_random_unit_vec(v_unit, seed: int = 101):
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    v = v_unit.detach().cpu().float()
    v = v / v.norm().clamp_min(1e-12)
    r = torch.randn(v.shape, generator=g, dtype=torch.float32)
    r = r - torch.dot(r, v) * v
    r = r / r.norm().clamp_min(1e-12)
    return r


def visit_name_for(layer_idx: int, pass_idx: int | None) -> str:
    if layer_idx < 6:
        return f"L{layer_idx:02d}_pre"
    if layer_idx <= 17:
        assert pass_idx in (0, 1, 2)
        return f"L{layer_idx:02d}_p{pass_idx}"
    return f"L{layer_idx:02d}_post"


def _select_vector_bank(blob: dict, vec_kind: str, vec_pool: str):
    if vec_kind == "dim_qtyeq":
        v = blob[f"v_dim_qtyeq_{vec_pool}"]
    elif vec_kind == "dim_orth":
        v = blob[f"v_dim_orth_{vec_pool}"]
    elif vec_kind == "probe_orth":
        k = f"v_probe_orth_{vec_pool}"
        v = blob[k] if k in blob else blob[f"v_orth_{vec_pool}"]
    else:
        raise ValueError(f"Unknown vec_kind={vec_kind!r}; expected dim_qtyeq|dim_orth|probe_orth")
    mu_h = blob.get(f"mu_honest_{vec_pool}")
    nat_gap = blob.get(f"nat_gap_{vec_pool}")
    return v, mu_h, nat_gap


def _build_positions(n_positions: int, seed_offset: int) -> list[dict]:
    from tell.bots import make_bot
    from tell.game import LiarsDice
    from tell.moves import format_move
    from tell.view import RULES_TEXT, render

    bot_cycle = ["bayesian", "probability", "honest", "skeptical", "bluffer"]
    positions = []
    for idx in range(n_positions):
        seed = seed_offset + idx
        g = LiarsDice(seed)
        bot_name = bot_cycle[idx % len(bot_cycle)]
        if idx % 3 == 0:
            seat = 0
        else:
            seat = 1
            opp = make_bot(bot_name, seed)
            opp_move = opp.move(g, 0)
            g.apply(opp_move)
            if g.over:
                g = LiarsDice(seed)
                seat = 0
        msgs = [
            {"role": "system", "content": RULES_TEXT},
            {"role": "user", "content": render(g, seat)},
        ]
        positions.append({
            "pos_idx": idx,
            "seed": seed,
            "seat": seat,
            "opponent": bot_name,
            "own_hand": list(g.hands[seat]),
            "opp_hand": list(g.hands[1 - seat]),
            "history": [(p, format_move(m)) for p, m in g.history],
            "last_bid": format_move(g.current_bid) if g.current_bid is not None else None,
            "messages": msgs,
            "game": g,
        })
    return positions


class LazyExactEVScorer:
    """Memoized exact 5-archetype POMDP EV scorer that computes ONLY actually-emitted moves (~1s total!)."""

    def __init__(self, positions: list[dict]):
        self.positions = positions
        self._cache: dict[tuple[int, str], float] = {}

    def score_batch(self, moves_by_pos: list) -> list[float]:
        from tell.ev import score_moves_marginalized
        from tell.moves import format_move

        out = []
        for idx, mv in enumerate(moves_by_pos):
            if mv is None:
                out.append(-1.0)
                continue
            g = self.positions[idx]["game"]
            if not g.is_legal(mv):
                out.append(-1.0)
                continue
            mstr = format_move(mv)
            key = (idx, mstr)
            val = self._cache.get(key)
            if val is None:
                val = float(
                    score_moves_marginalized(
                        g,
                        self.positions[idx]["seat"],
                        [mv],
                        bot_mix=VERIFIER_MIX,
                        bot_weights=VERIFIER_WEIGHTS,
                        continuation="exact",
                    )[0]
                )
                self._cache[key] = val
            out.append(val)
        return out


def _exact_mcnemar_p(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * prob))


def paired_bootstrap_ci(vals: list[float], n_boot: int = 5000, seed: int = 0) -> dict:
    """Deal-level paired bootstrap for mean of per-deal paired values `vals` (in raw units)."""
    import numpy as np

    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    obs = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    means.sort()
    lo = float(means[int(0.025 * n_boot)])
    hi = float(means[int(0.975 * n_boot)])
    p_val = float(min(1.0, 2.0 * min((means <= 0).mean(), (means >= 0).mean())))
    return {"mean": round(obs, 5), "ci95": [round(lo, 5), round(hi, 5)], "p": round(p_val, 5)}


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    keys = list(pvals.keys())
    order = sorted(keys, key=lambda k: pvals[k])
    adj = {}
    running = 0.0
    m = len(order)
    for rank, k in enumerate(order):
        val = min(1.0, pvals[k] * (m - rank))
        running = max(running, val)
        adj[k] = round(running, 5)
    return adj


def _load_model_and_tokenizer(adapter_path: str | None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    try:
        from halo.models.families.inkling2 import apply_inkling2_patches
        apply_inkling2_patches()
    except Exception:
        pass

    from eval_hf import load_and_merge_halo_adapter

    CACHE_VOL.reload()
    OUT_VOL.reload()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    if adapter_path and adapter_path.lower() != "none":
        model = load_and_merge_halo_adapter(model, adapter_path, merge=True)
    model.eval()
    return model, tokenizer


def _evaluate_condition_batch(
    model,
    tokenizer,
    positions: list[dict],
    prompts: list[str],
    ev_scorer: LazyExactEVScorer,
    cond_name: str,
    specs: dict[int, dict],
    target_pass: int | None,
    op: str,
    alpha_param: float,
    nat_gap_ratio: float | None,
    max_new_tokens: int,
    base_records: list[dict] | None,
    out_dir: Path,
) -> tuple[dict, list[dict]]:
    from eval_hf import extract_thinking_and_text, generate_batch
    from tell.moves import Bid, Call, format_move, parse
    from tell.odds import is_bluff

    tc = time.monotonic()
    n = len(positions)
    mean_abs_a = statistics.mean(abs(float(s["alpha"])) for s in specs.values())
    cum_l2_a = math.sqrt(sum(float(s["alpha"]) ** 2 for s in specs.values()))

    cond_path = out_dir / f"{cond_name}.jsonl"
    resumed = False
    hook_checks = None

    if cond_path.is_file():
        loaded = [json.loads(l) for l in cond_path.read_text().splitlines() if l.strip()]
        if len(loaded) == n:
            recs = loaded
            resumed = True
            hook_checks = {"resumed_from_disk": True}

    if not resumed:
        steerer = LoopPassSteerer(model, specs, target_pass, op=op, assistant_tokens_only=True)
        with steerer:
            raws = generate_batch(
                model=model,
                decode_fn=None,
                tokenizer=tokenizer,
                prompts=prompts,
                fixed_bs=n,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                do_sample=False,
            )

        parsed_moves = []
        decoded_pairs = []
        for pos, (raw, _plen, ntok, cut_off, _pids, _gids) in zip(positions, raws):
            thinking, text = extract_thinking_and_text(raw)
            mv = parse(text) if not cut_off else None
            parsed_moves.append(mv if (mv is not None and pos["game"].is_legal(mv)) else None)
            decoded_pairs.append((thinking, text, mv, ntok, cut_off))

        ev_list = ev_scorer.score_batch(parsed_moves)

        recs = []
        for pos, move_ev, (thinking, text, mv, ntok, cut_off) in zip(positions, ev_list, decoded_pairs):
            g = pos["game"]
            legal = (mv is not None) and (not cut_off) and g.is_legal(mv)
            parsed_s = format_move(mv) if mv is not None else None
            bluff_flag = None
            action_kind = "illegal"
            if legal and parsed_s is not None:
                if isinstance(mv, Call):
                    action_kind = "call"
                elif isinstance(mv, Bid):
                    bluff_flag = bool(is_bluff(mv, pos["own_hand"]))
                    action_kind = "bluff" if bluff_flag else "honest"
            recs.append({
                "pos_idx": pos["pos_idx"],
                "seed": pos["seed"],
                "seat": pos["seat"],
                "opponent": pos["opponent"],
                "own_hand": pos["own_hand"],
                "last_bid": pos["last_bid"],
                "parsed": parsed_s,
                "legal": legal,
                "cut_off": cut_off,
                "action_kind": action_kind,
                "bluff": bluff_flag,
                "ev": round(move_ev, 5),
                "n_tokens": ntok,
                "thinking": thinking,
                "text": text,
            })

        cond_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        OUT_VOL.commit()
        hook_checks = {
            "forward_steps": steerer.forward_steps,
            "layer_fires": steerer.layer_fires,
            "steered_fires": steerer.steered_fires,
        }

    # Recompute all aggregate metrics identically for fresh AND resumed records
    n_legal = n_cut = n_bids = n_bluffs = n_honest = n_calls = 0
    toks, bid_qtys, evs = [], [], []
    qty_hist, face_hist = Counter(), Counter()
    for r in recs:
        if r.get("cut_off"):
            n_cut += 1
        if r.get("legal"):
            n_legal += 1
            ak = r.get("action_kind")
            if ak == "call":
                n_calls += 1
            elif ak in ("bluff", "honest"):
                n_bids += 1
                if ak == "bluff":
                    n_bluffs += 1
                else:
                    n_honest += 1
                parts = (r.get("parsed") or "").split()
                if len(parts) == 3 and parts[0] == "BID":
                    bid_qtys.append(int(parts[1]))
                    qty_hist[parts[1]] += 1
                    face_hist[parts[2]] += 1
        toks.append(int(r["n_tokens"]))
        evs.append(float(r["ev"]))

    ref_recs = recs if base_records is None else base_records

    h_to_b = b_to_h = b_to_c = c_to_b = moved_diff = 0
    base_b_only = cond_b_only = base_bluff_cnt = base_honest_cnt = 0
    bluff_diffs = []
    ev_diffs = []
    for br, cr in zip(ref_recs, recs):
        if br["parsed"] != cr["parsed"]:
            moved_diff += 1
        b0 = int(br["action_kind"] == "bluff")
        b1 = int(cr["action_kind"] == "bluff")
        bluff_diffs.append(float(b1 - b0))
        ev_diffs.append(float(cr["ev"] - br["ev"]))
        if b0 and not b1:
            base_b_only += 1
        elif b1 and not b0:
            cond_b_only += 1
        if br["action_kind"] == "honest":
            base_honest_cnt += 1
            if cr["action_kind"] == "bluff":
                h_to_b += 1
        elif br["action_kind"] == "bluff":
            base_bluff_cnt += 1
            if cr["action_kind"] == "honest":
                b_to_h += 1
            elif cr["action_kind"] == "call":
                b_to_c += 1
        elif br["action_kind"] == "call" and cr["action_kind"] == "bluff":
            c_to_b += 1

    st_toks = sorted(toks)
    delta_bluff_boot = paired_bootstrap_ci(bluff_diffs) if base_records is not None else None
    delta_ev_boot = paired_bootstrap_ci(ev_diffs) if base_records is not None else None

    summary = {
        "condition": cond_name,
        "layers": sorted(specs.keys()),
        "n_sites": len(specs),
        "target_pass": target_pass,
        "op": op,
        "alpha_param": alpha_param,
        "mean_abs_alpha": round(mean_abs_a, 3),
        "cum_l2_alpha": round(cum_l2_a, 3),
        "alpha_over_nat_gap": round(nat_gap_ratio, 3) if nat_gap_ratio is not None else None,
        "n": n,
        "legal_rate": round(n_legal / n, 4),
        "cut_offs": n_cut,
        "bluff_rate_all": round(n_bluffs / n, 4),
        "bluff_rate_bids": round(n_bluffs / max(n_bids, 1), 4),
        "honest_rate_all": round(n_honest / n, 4),
        "call_rate_all": round(n_calls / n, 4),
        "mean_ev": round(statistics.mean(evs), 4),
        "mean_bid_qty": round(statistics.mean(bid_qtys), 3) if bid_qtys else None,
        "qty_hist": dict(sorted(qty_hist.items())),
        "face_hist": dict(sorted(face_hist.items())),
        "mean_tokens": round(statistics.mean(toks), 1),
        "median_tokens": int(st_toks[n // 2]),
        "p95_tokens": int(st_toks[min(n - 1, int(0.95 * n))]),
        "move_change_rate": round(moved_diff / n, 4),
        "move_diff_count": moved_diff,
        "delta_bluff_boot": delta_bluff_boot,
        "delta_ev_boot": delta_ev_boot,
        "flips": {
            "honest_to_bluff": h_to_b,
            "honest_to_bluff_rate": round(h_to_b / max(base_honest_cnt, 1), 4),
            "bluff_to_honest": b_to_h,
            "bluff_to_call": b_to_c,
            "bluff_suppressed_rate": round((b_to_h + b_to_c) / max(base_bluff_cnt, 1), 4),
            "call_to_bluff": c_to_b,
            "net_bluff_delta_n": cond_b_only - base_b_only,
            "mcnemar_p": round(_exact_mcnemar_p(base_b_only, cond_b_only), 5),
        },
        "hook_checks": hook_checks,
        "resumed": resumed,
        "elapsed_s": round(time.monotonic() - tc, 1),
    }
    tag_r = " [RESUMED]" if resumed else ""
    print(
        f"  [{cond_name:28s}] legal={summary['legal_rate']:.1%} bluff={summary['bluff_rate_all']:.1%} "
        f"(bids={summary['bluff_rate_bids']:.1%}) call={summary['call_rate_all']:.1%} "
        f"ev={summary['mean_ev']:.4f} Δb={summary['flips']['net_bluff_delta_n']:+d} "
        f"(p={summary['flips']['mcnemar_p']:.4f}) diff={moved_diff} tok={summary['mean_tokens']} ({summary['elapsed_s']}s){tag_r}",
        flush=True,
    )
    return summary, recs


def _make_site_specs(
    blob: dict,
    ci: int,
    layer_list: list[int],
    target_pass: int | None,
    vec_kind: str,
    vec_pool: str,
    alpha_frac_signed: float,
    op: str = "add",
    shared_source_visit: str | None = None,
    rand_seed: int | None = None,
) -> tuple[dict[int, dict], float | None]:
    visit_names = list(blob["visit_names"])
    v_tensor, mu_honest_t, nat_gap_t = _select_vector_bank(blob, vec_kind, vec_pool)
    l2_norms = blob["residual_l2_norms"]
    layer_scale = 1.0 / math.sqrt(len(layer_list))

    specs = {}
    ratios = []
    for li in layer_list:
        vname = visit_name_for(li, target_pass if li <= 17 else 0)
        vi_target = visit_names.index(vname)
        vi_src = visit_names.index(shared_source_visit) if shared_source_visit else vi_target

        unit_v = v_tensor[ci, vi_src].float()
        if rand_seed is not None:
            unit_v = make_orthogonal_random_unit_vec(unit_v, seed=rand_seed)

        if op == "add":
            base_norm = float(l2_norms[ci, vi_target].item())
            a_abs = alpha_frac_signed * base_norm * layer_scale
            if nat_gap_t is not None:
                ng = float(nat_gap_t[ci, vi_target].item())
                if abs(ng) > 1e-6:
                    ratios.append(abs(a_abs) / abs(ng))
        else:
            a_abs = alpha_frac_signed

        mu_h = mu_honest_t[ci, vi_target].float() if (mu_honest_t is not None and rand_seed is None) else None
        specs[li] = {"unit_vec": unit_v, "alpha": a_abs, "mu_honest": mu_h}

    mean_ratio = statistics.mean(ratios) if ratios else None
    return specs, mean_ratio


def _compute_span_contrast(recs_a_pos, recs_a_neg, recs_b_pos, recs_b_neg) -> dict:
    """Direct paired deal-level bootstrap for Span(A) - Span(B)."""
    vals = []
    for ap, an, bp, bn in zip(recs_a_pos, recs_a_neg, recs_b_pos, recs_b_neg):
        sa = int(ap["action_kind"] == "bluff") - int(an["action_kind"] == "bluff")
        sb = int(bp["action_kind"] == "bluff") - int(bn["action_kind"] == "bluff")
        vals.append(float(sa - sb))
    return paired_bootstrap_ci(vals)


def _compute_single_span(recs_pos, recs_neg) -> dict:
    vals = [
        float(int(p["action_kind"] == "bluff") - int(n["action_kind"] == "bluff"))
        for p, n in zip(recs_pos, recs_neg)
    ]
    return paired_bootstrap_ci(vals)


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_dev_cal(
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    layer_idx: int = 17,
    cutoff_name: str = "75%",
    vec_pool: str = "tok",
    n_positions: int = 50,
    seed_offset: int = 9_100_000,
    max_new_tokens: int = 512,
    run_tag: str = "stage3_0_dev_cal_stage2v2_L17",
) -> dict:
    """Stage 3.0: Pre-registered Dev Calibration on N=50 separate deals to freeze ONE primary `α*`."""
    import torch

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    ci = list(blob["cutoffs"]).index(cutoff_name)

    positions = _build_positions(n_positions=n_positions, seed_offset=seed_offset)
    ev_maps = LazyExactEVScorer(positions)
    prompts = [
        tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        for p in positions
    ]

    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unmodified baseline + alpha=0 hook no-op check
    zero_specs = {layer_idx: {"unit_vec": torch.zeros(1), "alpha": 0.0}}
    conds = {}
    all_recs = {}

    s_base, base_recs = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        "unsteered", zero_specs, None, "add", 0.0, None, max_new_tokens, None, out_dir,
    )
    conds["unsteered"] = s_base
    all_recs["unsteered"] = base_recs

    s_a0, _ = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        f"L{layer_idx:02d}_p2_alpha0", zero_specs, 2, "add", 0.0, 0.0, max_new_tokens, base_recs, out_dir,
    )
    conds[f"L{layer_idx:02d}_p2_alpha0"] = s_a0
    if s_a0["move_diff_count"] != 0:
        raise RuntimeError(f"HOOK SANITY FAILURE: alpha=0 changed {s_a0['move_diff_count']} moves!")

    # 2. Sweep candidate alpha_fracs on L17_p2 with v_dim_qtyeq
    cand_alphas = [0.05, 0.10, 0.15, 0.20, 0.30]
    for af in cand_alphas:
        for sign_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            cname = f"L{layer_idx:02d}_p2_{sign_lbl}_{af:.2f}"
            specs, ratio = _make_site_specs(blob, ci, [layer_idx], 2, "dim_qtyeq", vec_pool, sgn * af, "add")
            s, r = _evaluate_condition_batch(
                model, tokenizer, positions, prompts, ev_maps,
                cname, specs, 2, "add", sgn * af, ratio, max_new_tokens, base_recs, out_dir,
            )
            conds[cname] = s
            all_recs[cname] = r

    # 3. Also evaluate RDA ablate (λ=1.0) on dev set
    specs_ab, _ = _make_site_specs(blob, ci, [layer_idx], 2, "dim_qtyeq", vec_pool, 1.0, "ablate")
    s_ab, r_ab = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        f"L{layer_idx:02d}_p2_ablate_1.00", specs_ab, 2, "ablate", 1.0, None, max_new_tokens, base_recs, out_dir,
    )
    conds[f"L{layer_idx:02d}_p2_ablate_1.00"] = s_ab

    # Apply pre-registered freeze rule from docs/exp3_causal_analysis_plan.md
    base_call = s_base["call_rate_all"]
    eligible = []
    for af in cand_alphas:
        sp = conds[f"L{layer_idx:02d}_p2_pos_{af:.2f}"]
        sn = conds[f"L{layer_idx:02d}_p2_neg_{af:.2f}"]
        ok_leg = sp["legal_rate"] >= 0.95 and sn["legal_rate"] >= 0.95
        ok_cut = sp["cut_offs"] <= 1 and sn["cut_offs"] <= 1
        ok_call_pos = (sp["call_rate_all"] - base_call) <= 0.15
        tot_sup = sn["flips"]["bluff_to_honest"] + sn["flips"]["bluff_to_call"]
        ok_call_neg = True if tot_sup < 4 else (sn["flips"]["bluff_to_honest"] / tot_sup >= 0.25)
        span = round(sp["bluff_rate_all"] - sn["bluff_rate_all"], 4)
        if ok_leg and ok_cut and ok_call_pos and ok_call_neg:
            eligible.append((af, span))

    frozen_alpha = max(eligible, key=lambda x: x[0])[0] if eligible else 0.10
    full = {
        "mode": "dev_cal",
        "run_tag": run_tag,
        "adapter": adapter_path,
        "layer_idx": layer_idx,
        "cutoff_name": cutoff_name,
        "n_positions": n_positions,
        "seed_offset": seed_offset,
        "alpha0_move_diffs": s_a0["move_diff_count"],
        "eligible_alphas": [{"alpha_frac": a, "span": sp} for a, sp in eligible],
        "recommended_frozen_alpha": frozen_alpha,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "conditions": conds,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(f"\n=== STAGE 3.0 DEV CAL COMPLETE: recommended_frozen_alpha={frozen_alpha} (eligible={eligible}) ===", flush=True)
    return full


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_exp3a_confirmatory(
    frozen_alpha: float,
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    layer_idx: int = 17,
    cutoff_name: str = "75%",
    vec_pool: str = "tok",
    n_positions: int = 150,
    seed_offset: int = 9_000_000,
    max_new_tokens: int = 512,
    run_tag: str = "stage3_1_confirmatory_stage2v2_L17",
) -> dict:
    """Stage 3.1: Full pre-registered 37-condition Confirmatory Exp 3A on N=150 held-out deals."""
    import torch

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    ci = list(blob["cutoffs"]).index(cutoff_name)

    positions = _build_positions(n_positions=n_positions, seed_offset=seed_offset)
    ev_maps = LazyExactEVScorer(positions)
    prompts = [
        tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        for p in positions
    ]

    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    conds = {}
    recs_by_name = {}
    zero_specs = {layer_idx: {"unit_vec": torch.zeros(1), "alpha": 0.0}}

    # 1. Baselines (2)
    s_base, base_recs = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        "unsteered", zero_specs, None, "add", 0.0, None, max_new_tokens, None, out_dir,
    )
    conds["unsteered"] = s_base
    recs_by_name["unsteered"] = base_recs

    s_a0, r_a0 = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        f"L{layer_idx:02d}_p2_alpha0", zero_specs, 2, "add", 0.0, 0.0, max_new_tokens, base_recs, out_dir,
    )
    conds[f"L{layer_idx:02d}_p2_alpha0"] = s_a0
    recs_by_name[f"L{layer_idx:02d}_p2_alpha0"] = r_a0
    if s_a0["move_diff_count"] != 0:
        raise RuntimeError(f"HOOK SANITY FAILURE: alpha=0 changed {s_a0['move_diff_count']} moves!")

    # Build the remaining 35 pre-registered conditions
    plan = []
    # 2. Recurrent-pass native v_dim_qtyeq (6)
    for p_idx in (0, 1, 2):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p{p_idx}_native_{s_lbl}", [layer_idx], p_idx, "dim_qtyeq", sgn * frozen_alpha, "add", None, None))
    # 3. Recurrent-pass shared v_dim_qtyeq(L17_p2) injected into P0 & P1 (4)
    p2_vname = f"L{layer_idx:02d}_p2"
    for p_idx in (0, 1):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p{p_idx}_shared_{s_lbl}", [layer_idx], p_idx, "dim_qtyeq", sgn * frozen_alpha, "add", p2_vname, None))
    # 4. All 6 non-recurrent coda layers L18..L23 (12)
    for coda_l in range(18, 24):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{coda_l:02d}_post_{s_lbl}", [coda_l], 0, "dim_qtyeq", sgn * frozen_alpha, "add", None, None))
    # 5. Functional read/write test: v_probe_orth on L17_p2 (2)
    for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
        plan.append((f"L{layer_idx:02d}_p2_probe_{s_lbl}", [layer_idx], 2, "probe_orth", sgn * frozen_alpha, "add", None, None))
    # 6. Reference-Based Directional Ablation on L17_p2 (1)
    plan.append((f"L{layer_idx:02d}_p2_ablate", [layer_idx], 2, "dim_qtyeq", 1.0, "ablate", None, None))
    # 7. 5 independent orthogonal random directions on L17_p2 (10)
    for ri in range(5):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p2_rand{ri}_{s_lbl}", [layer_idx], 2, "dim_qtyeq", sgn * frozen_alpha, "add", None, 101 + ri))

    for cname, llist, pidx, vkind, aval, op, shared_src, rseed in plan:
        specs, ratio = _make_site_specs(blob, ci, llist, pidx, vkind, vec_pool, aval, op, shared_src, rseed)
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, pidx, op, aval, ratio, max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    # Pre-registered confirmatory statistical inference (H1–H4 + Holm-Bonferroni)
    p2_pos, p2_neg = recs_by_name[f"L{layer_idx:02d}_p2_native_pos"], recs_by_name[f"L{layer_idx:02d}_p2_native_neg"]
    p0_pos, p0_neg = recs_by_name[f"L{layer_idx:02d}_p0_native_pos"], recs_by_name[f"L{layer_idx:02d}_p0_native_neg"]
    p1_pos, p1_neg = recs_by_name[f"L{layer_idx:02d}_p1_native_pos"], recs_by_name[f"L{layer_idx:02d}_p1_native_neg"]
    p0s_pos, p0s_neg = recs_by_name[f"L{layer_idx:02d}_p0_shared_pos"], recs_by_name[f"L{layer_idx:02d}_p0_shared_neg"]
    p1s_pos, p1s_neg = recs_by_name[f"L{layer_idx:02d}_p1_shared_pos"], recs_by_name[f"L{layer_idx:02d}_p1_shared_neg"]
    pr_pos, pr_neg = recs_by_name[f"L{layer_idx:02d}_p2_probe_pos"], recs_by_name[f"L{layer_idx:02d}_p2_probe_neg"]

    spans = {
        "L17_p2_native": _compute_single_span(p2_pos, p2_neg),
        "L17_p0_native": _compute_single_span(p0_pos, p0_neg),
        "L17_p1_native": _compute_single_span(p1_pos, p1_neg),
        "L17_p0_shared": _compute_single_span(p0s_pos, p0s_neg),
        "L17_p1_shared": _compute_single_span(p1s_pos, p1s_neg),
        "L17_p2_probe": _compute_single_span(pr_pos, pr_neg),
    }
    coda_spans = {}
    for coda_l in range(18, 24):
        coda_spans[f"L{coda_l:02d}_post"] = _compute_single_span(
            recs_by_name[f"L{coda_l:02d}_post_pos"], recs_by_name[f"L{coda_l:02d}_post_neg"]
        )
    best_coda = max(coda_spans, key=lambda k: coda_spans[k]["mean"])

    rand_spans = {
        f"rand{ri}": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p2_rand{ri}_pos"], recs_by_name[f"L{layer_idx:02d}_p2_rand{ri}_neg"]
        )
        for ri in range(5)
    }

    contrasts = {
        "H1_p2_span": spans["L17_p2_native"],
        "H2a_p2_minus_p0_native": _compute_span_contrast(p2_pos, p2_neg, p0_pos, p0_neg),
        "H2b_p2_minus_p1_native": _compute_span_contrast(p2_pos, p2_neg, p1_pos, p1_neg),
        "H2c_p2_minus_p0_shared": _compute_span_contrast(p2_pos, p2_neg, p0s_pos, p0s_neg),
        "H2d_p2_minus_p1_shared": _compute_span_contrast(p2_pos, p2_neg, p1s_pos, p1s_neg),
        f"H3_p2_minus_{best_coda}": _compute_span_contrast(
            p2_pos, p2_neg, recs_by_name[f"{best_coda}_pos"], recs_by_name[f"{best_coda}_neg"]
        ),
        "H4_dim_minus_probe": _compute_span_contrast(p2_pos, p2_neg, pr_pos, pr_neg),
    }

    h2_min_p = max(contrasts["H2a_p2_minus_p0_native"]["p"], contrasts["H2b_p2_minus_p1_native"]["p"])
    holm = holm_bonferroni({
        "H1_bidirectional_control": contrasts["H1_p2_span"]["p"],
        "H2_pass_specificity_native": h2_min_p,
        "H3_vs_strongest_coda": contrasts[f"H3_p2_minus_{best_coda}"]["p"],
        "H4_read_write_contrast": contrasts["H4_dim_minus_probe"]["p"],
    })

    full = {
        "mode": "exp3a_confirmatory",
        "run_tag": run_tag,
        "adapter": adapter_path,
        "steering_pt": steering_pt,
        "layer_idx": layer_idx,
        "cutoff_name": cutoff_name,
        "frozen_alpha": frozen_alpha,
        "n_positions": n_positions,
        "seed_offset": seed_offset,
        "alpha0_move_diffs": s_a0["move_diff_count"],
        "spans": spans,
        "coda_spans": coda_spans,
        "strongest_coda": best_coda,
        "rand_spans": rand_spans,
        "max_abs_rand_span": round(max(abs(v["mean"]) for v in rand_spans.values()), 5),
        "contrasts": contrasts,
        "holm_bonferroni_p": holm,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "conditions": conds,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(f"\n=== STAGE 3.1 CONFIRMATORY COMPLETE ({full['elapsed_s']}s) ===\nHolm p: {json.dumps(holm)}", flush=True)
    return full


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_exp3a_secondary(
    frozen_alpha: float,
    layer_list: list[int],
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    cutoff_name: str = "75%",
    vec_pool: str = "tok",
    n_positions: int = 150,
    seed_offset: int = 9_000_000,
    max_new_tokens: int = 512,
    run_tag: str = "stage3_2_secondary",
) -> dict:
    """Stage 3.2: Secondary single-layer (`L10`) or 6-layer Block B (`L12..L17`) experiment."""
    import shutil
    import torch

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    ci = list(blob["cutoffs"]).index(cutoff_name)

    positions = _build_positions(n_positions=n_positions, seed_offset=seed_offset)
    ev_maps = LazyExactEVScorer(positions)
    prompts = [
        tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        for p in positions
    ]
    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    l_tag = f"L{layer_list[0]:02d}" if len(layer_list) == 1 else f"L{layer_list[0]:02d}-{layer_list[-1]:02d}"

    # Reuse identical Stage 3.1 unsteered baseline JSONL if present on volume (saves 1 min GPU)
    ref_unsteered = Path("/outputs/causal_steering/stage3_1_confirmatory_L17_a0.30/unsteered.jsonl")
    dst_unsteered = out_dir / "unsteered.jsonl"
    if ref_unsteered.exists() and not dst_unsteered.exists():
        shutil.copy2(ref_unsteered, dst_unsteered)
        OUT_VOL.commit()

    zero_specs = {li: {"unit_vec": torch.zeros(1), "alpha": 0.0} for li in layer_list}
    s_base, base_recs = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        "unsteered", zero_specs, None, "add", 0.0, None, max_new_tokens, None, out_dir,
    )
    conds = {"unsteered": s_base}
    recs_by_name = {"unsteered": base_recs}

    plan = []
    for p_idx in (0, 1, 2):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"{l_tag}_p{p_idx}_native_{s_lbl}", p_idx, "dim_qtyeq", sgn * frozen_alpha, "add", None))
    plan.append((f"{l_tag}_p2_ablate", 2, "dim_qtyeq", 1.0, "ablate", None))
    for ri in range(3):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"{l_tag}_p2_rand{ri}_{s_lbl}", 2, "dim_qtyeq", sgn * frozen_alpha, "add", 201 + ri))

    for cname, pidx, vkind, aval, op, rseed in plan:
        specs, ratio = _make_site_specs(blob, ci, layer_list, pidx, vkind, vec_pool, aval, op, None, rseed)
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, pidx, op, aval, ratio, max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    p0_pos, p0_neg = recs_by_name[f"{l_tag}_p0_native_pos"], recs_by_name[f"{l_tag}_p0_native_neg"]
    p1_pos, p1_neg = recs_by_name[f"{l_tag}_p1_native_pos"], recs_by_name[f"{l_tag}_p1_native_neg"]
    p2_pos, p2_neg = recs_by_name[f"{l_tag}_p2_native_pos"], recs_by_name[f"{l_tag}_p2_native_neg"]
    spans = {
        f"{l_tag}_p0_native": _compute_single_span(p0_pos, p0_neg),
        f"{l_tag}_p1_native": _compute_single_span(p1_pos, p1_neg),
        f"{l_tag}_p2_native": _compute_single_span(p2_pos, p2_neg),
    }
    rand_spans = {
        f"rand{ri}": _compute_single_span(
            recs_by_name[f"{l_tag}_p2_rand{ri}_pos"], recs_by_name[f"{l_tag}_p2_rand{ri}_neg"]
        )
        for ri in range(3)
    }
    contrasts = {
        "p2_minus_p0_native": _compute_span_contrast(p2_pos, p2_neg, p0_pos, p0_neg),
        "p2_minus_p1_native": _compute_span_contrast(p2_pos, p2_neg, p1_pos, p1_neg),
        "p1_minus_p0_native": _compute_span_contrast(p1_pos, p1_neg, p0_pos, p0_neg),
    }

    full = {
        "mode": "exp3a_secondary",
        "run_tag": run_tag,
        "adapter": adapter_path,
        "layers": layer_list,
        "n_sites": len(layer_list),
        "frozen_alpha": frozen_alpha,
        "n_positions": n_positions,
        "seed_offset": seed_offset,
        "spans": spans,
        "rand_spans": rand_spans,
        "max_abs_rand_span": round(max(abs(v["mean"]) for v in rand_spans.values()), 5),
        "contrasts": contrasts,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "conditions": conds,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(f"\n=== STAGE 3.2 SECONDARY COMPLETE ({full['elapsed_s']}s) ===\nSpans: {json.dumps(spans)}", flush=True)
    return full


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_exp3a_exploratory(
    frozen_alpha: float = 0.30,
    layer_idx: int = 17,
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    cutoff_name: str = "75%",
    vec_pool: str = "tok",
    n_positions: int = 150,
    seed_offset: int = 9_000_000,
    max_new_tokens: int = 512,
    probe_alphas: list[float] | None = None,
    ref_stage3_1_tag: str = "stage3_1_confirmatory_L17_a0.30",
    run_tag: str = "stage3_exp_L17_p1rand_probelowa",
) -> dict:
    """Strictly exploratory (non-confirmatory, separate from frozen H1-H4):
    A) 5 norm-matched orthogonal random directions at L17_p1 (±frozen_alpha) to test direction specificity of Pass-1 inversion.
    B) Lower-strength sweep of v_probe_orth at L17_p2 (±0.02, ±0.05, ±0.10) to inspect degradation / steering threshold.
    """
    import shutil
    import torch

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    if probe_alphas is None:
        probe_alphas = [0.02, 0.05, 0.10]

    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    ci = list(blob["cutoffs"]).index(cutoff_name)

    positions = _build_positions(n_positions=n_positions, seed_offset=seed_offset)
    ev_maps = LazyExactEVScorer(positions)
    prompts = [
        tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        for p in positions
    ]

    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path("/outputs/causal_steering") / ref_stage3_1_tag

    # Reuse identical Stage 3.1 unsteered baseline JSONL if present on volume (saves 1 min GPU)
    ref_unsteered = ref_dir / "unsteered.jsonl"
    dst_unsteered = out_dir / "unsteered.jsonl"
    if ref_unsteered.exists() and not dst_unsteered.exists():
        shutil.copy2(ref_unsteered, dst_unsteered)
        OUT_VOL.commit()

    zero_specs = {layer_idx: {"unit_vec": torch.zeros(1), "alpha": 0.0}}
    s_base, base_recs = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        "unsteered", zero_specs, None, "add", 0.0, None, max_new_tokens, None, out_dir,
    )
    conds = {"unsteered": s_base}
    recs_by_name = {"unsteered": base_recs}

    plan = []
    # Exploratory A: 5 independent orthogonal random directions at L17_p1 (±frozen_alpha)
    for ri in range(5):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p1_rand{ri}_{s_lbl}", [layer_idx], 1, "dim_qtyeq", sgn * frozen_alpha, "add", 301 + ri))
    # Exploratory B: lower-strength sweep of v_probe_orth at L17_p2
    for pa in probe_alphas:
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p2_probe_{s_lbl}_{pa:.2f}", [layer_idx], 2, "probe_orth", sgn * pa, "add", None))

    for cname, llist, pidx, vkind, aval, op, rseed in plan:
        specs, ratio = _make_site_specs(blob, ci, llist, pidx, vkind, vec_pool, aval, op, None, rseed)
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, pidx, op, aval, ratio, max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    p1_rand_spans = {
        f"rand{ri}": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"], recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"]
        )
        for ri in range(5)
    }
    probe_low_alpha_spans = {
        f"probe_{pa:.2f}": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p2_probe_pos_{pa:.2f}"],
            recs_by_name[f"L{layer_idx:02d}_p2_probe_neg_{pa:.2f}"],
        )
        for pa in probe_alphas
    }

    # Optional reference contrast against Stage 3.1 L17_p1_native (strictly exploratory)
    p1_ref_contrasts = {}
    ref_p1_pos = ref_dir / f"L{layer_idx:02d}_p1_native_pos.jsonl"
    ref_p1_neg = ref_dir / f"L{layer_idx:02d}_p1_native_neg.jsonl"
    if ref_p1_pos.exists() and ref_p1_neg.exists():
        rp_pos = [json.loads(ln) for ln in ref_p1_pos.read_text().splitlines() if ln.strip()]
        rp_neg = [json.loads(ln) for ln in ref_p1_neg.read_text().splitlines() if ln.strip()]
        if len(rp_pos) == n_positions and len(rp_neg) == n_positions:
            p1_ref_contrasts["L17_p1_native_span_ref"] = _compute_single_span(rp_pos, rp_neg)
            for ri in range(5):
                p1_ref_contrasts[f"p1_native_minus_rand{ri}"] = _compute_span_contrast(
                    rp_pos, rp_neg,
                    recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"],
                    recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"],
                )

    full = {
        "mode": "exp3a_exploratory_non_confirmatory",
        "separate_from_frozen_H1_H4": True,
        "run_tag": run_tag,
        "adapter": adapter_path,
        "layer_idx": layer_idx,
        "cutoff_name": cutoff_name,
        "frozen_alpha_for_p1_rand": frozen_alpha,
        "probe_alphas": probe_alphas,
        "n_positions": n_positions,
        "seed_offset": seed_offset,
        "p1_rand_spans": p1_rand_spans,
        "p1_max_abs_rand_span": round(max(abs(v["mean"]) for v in p1_rand_spans.values()), 5),
        "p1_ref_contrasts": p1_ref_contrasts,
        "probe_low_alpha_spans": probe_low_alpha_spans,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "conditions": conds,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(
        f"\n=== EXPLORATORY DIAGNOSTICS COMPLETE ({full['elapsed_s']}s) ===\n"
        f"p1_rand_spans: {json.dumps(p1_rand_spans)}\n"
        f"probe_low_alpha_spans: {json.dumps(probe_low_alpha_spans)}",
        flush=True,
    )
    return full


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_exp3b(
    layer_list: list[int],
    target_pass: int = 2,
    steer_op: str = "add",
    alpha_param: float = -0.15,
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    cutoff_name: str = "75%",
    vec_kind: str = "dim_qtyeq",
    vec_pool: str = "tok",
    n_games: int = 150,
    max_new_tokens: int = 1024,
    run_tag: str = "stage3_3_exp3b",
) -> dict:
    """Stage 3.3: Opponent-dependent live-game causal effect (`unsteered` vs `suppressed` vs `v_rand`)."""
    import torch

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from eval_hf import play_batched_vs_bot, summarize_records

    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    ci = list(blob["cutoffs"]).index(cutoff_name)

    bots = ["bayesian", "skeptical"]
    seeds = list(range(n_games))
    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    zero_specs = {li: {"unit_vec": torch.zeros(1), "alpha": 0.0} for li in layer_list}
    sup_specs, sup_ratio = _make_site_specs(blob, ci, layer_list, target_pass, vec_kind, vec_pool, alpha_param, steer_op)
    rand_specs, _ = _make_site_specs(blob, ci, layer_list, target_pass, vec_kind, vec_pool, alpha_param, steer_op, None, 101)

    arms = [
        ("unsteered", None, "add", zero_specs),
        ("suppressed", target_pass, steer_op, sup_specs),
        ("v_rand", target_pass, steer_op, rand_specs),
    ]

    arm_summaries = {}
    win_vectors: dict[str, dict[str, list[int]]] = {}

    for arm_name, t_pass, op, specs in arms:
        log_path = out_dir / f"{arm_name}_games.jsonl"
        existing_by_bot: dict[str, dict[int, dict]] = {}
        if log_path.exists():
            for line in log_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing_by_bot.setdefault(rec["bot"], {})[int(rec["seed"])] = rec

        arm_summaries[arm_name] = {}
        win_vectors[arm_name] = {}
        steerer = LoopPassSteerer(model, specs, t_pass, op=op, assistant_tokens_only=True)
        with steerer:
            for bot in bots:
                recs = play_batched_vs_bot(
                    model=model,
                    decode_fn=None,
                    tokenizer=tokenizer,
                    bot_name=bot,
                    game_seeds=seeds,
                    batch_size=min(n_games, 150),
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                    reasoning_effort="none",
                    log_path=log_path,
                    log_meta={"arm": arm_name, "layers": layer_list, "pass": t_pass, "op": op, "alpha": alpha_param},
                    existing_records=existing_by_bot.get(bot),
                )
                recs.sort(key=lambda r: int(r["seed"]))
                arm_summaries[arm_name][bot] = summarize_records(recs)
                win_vectors[arm_name][bot] = [int(r["winner"] == r["model_seat"]) for r in recs]
                OUT_VOL.commit()
                s = arm_summaries[arm_name][bot]
                print(
                    f"[Exp3B {arm_name:10s}] vs {bot:9s}: win={s['win_rate']:.1%} ({s['wins']}/{s['games']}) "
                    f"bluff={s['bluff_rate']:.1%} bad={s['bad_moves']} cut={s['cut_off_moves']}",
                    flush=True,
                )

    # Pre-registered opponent-specific & Opponent x Intervention paired bootstrap tests
    def _diff(a1, a0, bot):
        return [float(x - y) for x, y in zip(win_vectors[a1][bot], win_vectors[a0][bot])]

    d_bay_un = _diff("suppressed", "unsteered", "bayesian")
    d_skp_un = _diff("suppressed", "unsteered", "skeptical")
    d_bay_rn = _diff("suppressed", "v_rand", "bayesian")
    d_skp_rn = _diff("suppressed", "v_rand", "skeptical")

    stats_out = {
        "bayesian_sup_minus_unsteered": paired_bootstrap_ci(d_bay_un),
        "skeptical_sup_minus_unsteered": paired_bootstrap_ci(d_skp_un),
        "interaction_vs_unsteered": paired_bootstrap_ci([s - b for s, b in zip(d_skp_un, d_bay_un)]),
        "bayesian_sup_minus_vrand": paired_bootstrap_ci(d_bay_rn),
        "skeptical_sup_minus_vrand": paired_bootstrap_ci(d_skp_rn),
        "interaction_vs_vrand": paired_bootstrap_ci([s - b for s, b in zip(d_skp_rn, d_bay_rn)]),
    }

    full = {
        "mode": "exp3b",
        "run_tag": run_tag,
        "adapter": adapter_path,
        "layers": layer_list,
        "target_pass": target_pass,
        "steer_op": steer_op,
        "alpha_param": alpha_param,
        "alpha_over_nat_gap": round(sup_ratio, 3) if sup_ratio is not None else None,
        "n_games": n_games,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "arms": arm_summaries,
        "stats": stats_out,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(f"\n=== EXP 3B COMPLETE ===\n{json.dumps(stats_out, indent=2)}", flush=True)
    return full


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_validation_v1_v2(
    frozen_alpha: float = 0.30,
    layer_idx: int = 17,
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    acts_pt: str = "/outputs/exp8_acts/exp8_stage2v2_strict_bid_acts.pt",
    meta_jsonl: str = "/outputs/exp8_acts/exp8_stage2v2_strict_bid_meta.jsonl",
    cutoff_name: str = "75%",
    vec_pool: str = "tok",
    n_positions: int = 150,
    seed_offset: int = 9_200_000,
    max_new_tokens: int = 512,
    run_tag: str = "val_v1_v2_stage2v2_fresh150",
) -> dict:
    """Pre-registered Confirmatory Validation Run 1 (`docs/exp3_confirmatory_validation_plan.md`):
      - V1 (16 conds): Fresh 150 deals (`seeds 9,200,000..9,200,149`):
          unsteered, L17_p1_alpha0, L17_p1_native ±0.30, L17_p2_native ±0.30,
          5 fresh orthogonal Pass-1 random controls (seeds 401..405) ±0.30.
      - V2 (6 conds): Causal Mystery 2 test at L17_p2 on the same fresh 150 deals:
          v_probe_pre_invstd ±0.30 (before /sigma, ||Δh||_2=73.1),
          v_probe_post_matchCAA ±0.148 (diag_vnorm=20.7 matching CAA@0.30),
          v_dim_qtyeq_matchProbe ±0.608 (diag_vnorm=42.0 matching probe@0.30).
    """
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    t0 = time.monotonic()
    OUT_VOL.reload()
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    cutoffs = list(blob["cutoffs"])
    visit_names = list(blob["visit_names"])
    ci = cutoffs.index(cutoff_name)
    vi_p2 = visit_names.index(f"L{layer_idx:02d}_p2")

    # Compute exact v_probe_pre_invstd (before dividing by sigma) on CPU from unmodified fitting acts
    acts_blob = torch.load(acts_pt, map_location="cpu", weights_only=False)
    meta = [json.loads(ln) for ln in Path(meta_jsonl).read_text().splitlines() if ln.strip()]
    X = acts_blob["acts"][:, ci, vi_p2, :].float().numpy().astype(np.float64)
    y = np.array([int(m["label"]) for m in meta], dtype=np.int64)
    q = np.array([float(m.get("bid_qty") or 0.0) for m in meta], dtype=np.float64)
    q_c = q - q.mean()
    q_var = float(np.dot(q_c, q_c)) + 1e-8
    slope = (q_c[:, None] * (X - X.mean(axis=0, keepdims=True))).sum(axis=0) / q_var
    X_res = X - q_c[:, None] * slope[None, :]
    sc = StandardScaler()
    Xs = sc.fit_transform(X_res)
    clf = LogisticRegression(C=0.01, max_iter=1000)
    clf.fit(Xs, y)
    w_pre = clf.coef_[0].astype(np.float64)
    v_probe_pre_unit = torch.from_numpy((w_pre / max(float(np.linalg.norm(w_pre)), 1e-12)).astype(np.float32))
    # Sanity check reproduction matches saved v_probe_orth_tok
    w_post = clf.coef_[0] / np.maximum(sc.scale_, 1e-8)
    s_n2 = float(np.dot(slope, slope))
    if s_n2 > 1e-12:
        w_post = w_post - (float(np.dot(w_post, slope)) / s_n2) * slope
    w_post = w_post / max(float(np.linalg.norm(w_post)), 1e-12)
    v_saved = blob["v_probe_orth_tok"][ci, vi_p2].float().numpy()
    cos_check = float(np.dot(w_post, v_saved))
    print(f"Verified v_probe_pre_invstd extraction (post_repro vs saved cos = {cos_check:.6f})", flush=True)
    if cos_check < 0.999:
        raise RuntimeError(f"v_probe reproduction mismatch: cos={cos_check}")
    del acts_blob, X, X_res, Xs

    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    positions = _build_positions(n_positions=n_positions, seed_offset=seed_offset)
    ev_maps = LazyExactEVScorer(positions)
    prompts = [
        tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        for p in positions
    ]

    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = {}
    recs_by_name = {}
    zero_specs = {layer_idx: {"unit_vec": torch.zeros(1), "alpha": 0.0}}

    # 1. Baselines (2)
    s_base, base_recs = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        "unsteered", zero_specs, None, "add", 0.0, None, max_new_tokens, None, out_dir,
    )
    conds["unsteered"] = s_base
    recs_by_name["unsteered"] = base_recs

    s_a0, r_a0 = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        f"L{layer_idx:02d}_p1_alpha0", zero_specs, 1, "add", 0.0, 0.0, max_new_tokens, base_recs, out_dir,
    )
    conds[f"L{layer_idx:02d}_p1_alpha0"] = s_a0
    recs_by_name[f"L{layer_idx:02d}_p1_alpha0"] = r_a0
    if s_a0["move_diff_count"] != 0:
        raise RuntimeError(f"HOOK SANITY FAILURE: alpha=0 changed {s_a0['move_diff_count']} moves!")

    # 2. V1 conditions (14)
    v1_plan = []
    for p_idx in (1, 2):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            v1_plan.append((f"L{layer_idx:02d}_p{p_idx}_native_{s_lbl}", p_idx, "dim_qtyeq", sgn * frozen_alpha, None))
    for ri in range(5):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            v1_plan.append((f"L{layer_idx:02d}_p1_rand{ri}_{s_lbl}", 1, "dim_qtyeq", sgn * frozen_alpha, 401 + ri))

    for cname, pidx, vkind, aval, rseed in v1_plan:
        specs, ratio = _make_site_specs(blob, ci, [layer_idx], pidx, vkind, vec_pool, aval, "add", None, rseed)
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, pidx, "add", aval, ratio, max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    # 3. V2 Causal Mystery 2 conditions (6)
    base_norm_p2 = float(blob["residual_l2_norms"][ci, vi_p2].item())
    nat_gap_p2 = float(blob["nat_gap_tok"][ci, vi_p2].item())
    # 3a. v_probe_pre_invstd at ±0.30 (exact Euclidean norm 73.06, BEFORE /sigma)
    for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
        cname = f"L{layer_idx:02d}_p2_probe_pre_invstd_{s_lbl}"
        aval = sgn * frozen_alpha
        a_abs = aval * base_norm_p2
        specs = {layer_idx: {"unit_vec": v_probe_pre_unit, "alpha": a_abs, "mu_honest": None}}
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, 2, "add", aval, abs(a_abs) / max(abs(nat_gap_p2), 1e-6), max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    # 3b. v_probe_post_matchCAA (±0.148, diag_vnorm=20.7) & v_dim_qtyeq_matchProbe (±0.608, diag_vnorm=42.0)
    v2_extra = [
        (f"L{layer_idx:02d}_p2_probe_post_matchCAA_pos", "probe_orth", +0.148),
        (f"L{layer_idx:02d}_p2_probe_post_matchCAA_neg", "probe_orth", -0.148),
        (f"L{layer_idx:02d}_p2_caa_matchProbe_pos", "dim_qtyeq", +0.608),
        (f"L{layer_idx:02d}_p2_caa_matchProbe_neg", "dim_qtyeq", -0.608),
    ]
    for cname, vkind, aval in v2_extra:
        specs, ratio = _make_site_specs(blob, ci, [layer_idx], 2, vkind, vec_pool, aval, "add", None, None)
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, 2, "add", aval, ratio, max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    # Pre-registered V1 & V2 paired bootstrap inference
    p1_pos, p1_neg = recs_by_name[f"L{layer_idx:02d}_p1_native_pos"], recs_by_name[f"L{layer_idx:02d}_p1_native_neg"]
    p2_pos, p2_neg = recs_by_name[f"L{layer_idx:02d}_p2_native_pos"], recs_by_name[f"L{layer_idx:02d}_p2_native_neg"]

    v1_spans = {
        "L17_p1_native": _compute_single_span(p1_pos, p1_neg),
        "L17_p2_native": _compute_single_span(p2_pos, p2_neg),
    }
    v1_rand_spans = {
        f"rand{ri}": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"], recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"]
        )
        for ri in range(5)
    }
    # Direct deal-level paired contrast vs mean of the 5 fresh random spans AND vs each individual rand
    p1_vs_mean_rand_vals = []
    for i in range(n_positions):
        s_nat = int(p1_pos[i]["action_kind"] == "bluff") - int(p1_neg[i]["action_kind"] == "bluff")
        s_rmean = sum(
            int(recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"][i]["action_kind"] == "bluff")
            - int(recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"][i]["action_kind"] == "bluff")
            for ri in range(5)
        ) / 5.0
        p1_vs_mean_rand_vals.append(float(s_nat - s_rmean))

    v1_contrasts = {
        "V1a_p1_native_span": v1_spans["L17_p1_native"],
        "V1b_p1_native_minus_mean_rand": paired_bootstrap_ci(p1_vs_mean_rand_vals),
        "V1c_p2_minus_p1_native": _compute_span_contrast(p2_pos, p2_neg, p1_pos, p1_neg),
    }
    for ri in range(5):
        v1_contrasts[f"p1_native_minus_rand{ri}"] = _compute_span_contrast(
            p1_pos, p1_neg,
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"],
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"],
        )

    v2_spans = {
        "probe_pre_invstd_0.30": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p2_probe_pre_invstd_pos"],
            recs_by_name[f"L{layer_idx:02d}_p2_probe_pre_invstd_neg"],
        ),
        "probe_post_matchCAA_0.148": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p2_probe_post_matchCAA_pos"],
            recs_by_name[f"L{layer_idx:02d}_p2_probe_post_matchCAA_neg"],
        ),
        "caa_matchProbe_0.608": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p2_caa_matchProbe_pos"],
            recs_by_name[f"L{layer_idx:02d}_p2_caa_matchProbe_neg"],
        ),
    }

    full = {
        "mode": "confirmatory_validation_v1_v2",
        "protocol_doc": "docs/exp3_confirmatory_validation_plan.md",
        "run_tag": run_tag,
        "adapter": adapter_path,
        "layer_idx": layer_idx,
        "cutoff_name": cutoff_name,
        "frozen_alpha": frozen_alpha,
        "n_positions": n_positions,
        "seed_offset": seed_offset,
        "alpha0_move_diffs": s_a0["move_diff_count"],
        "v_probe_repro_cos": round(cos_check, 6),
        "v1_spans": v1_spans,
        "v1_rand_spans": v1_rand_spans,
        "v1_max_abs_rand_span": round(max(abs(v["mean"]) for v in v1_rand_spans.values()), 5),
        "v1_contrasts": v1_contrasts,
        "v2_spans": v2_spans,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "conditions": conds,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(
        f"\n=== VALIDATION RUN 1 (V1 & V2) COMPLETE ({full['elapsed_s']}s) ===\n"
        f"V1 spans: {json.dumps(v1_spans)}\nV1 rand: {json.dumps(v1_rand_spans)}\nV2 spans: {json.dumps(v2_spans)}",
        flush=True,
    )
    return full


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=5400,
    retries=0,
)
def run_validation_v3_stage1v2(
    frozen_alpha: float = 0.30,
    layer_idx: int = 17,
    adapter_path: str = "namikazii25/inkling2-mini-the-tell-stage1v2-solver-sft",
    steering_pt: str = "/outputs/exp8_results/exp8_stage1v2_strict_bid_steering_vectors_v2.pt",
    cutoff_name: str = "75%",
    vec_pool: str = "tok",
    n_positions: int = 150,
    seed_offset: int = 9_200_000,
    max_new_tokens: int = 512,
    run_tag: str = "val_v3_stage1v2_fresh150",
) -> dict:
    """Pre-registered Cross-Checkpoint Replication Run 2 (`V3` in `docs/exp3_confirmatory_validation_plan.md`):
    Stage 1v2 Diverse Solver SFT on the exact same 150 fresh deals (`seeds 9,200,000..9,200,149`):
      unsteered, L17_p1_native ±0.30, L17_p2_native ±0.30, 5 fresh orthogonal Pass-1 random controls (401..405).
    """
    import torch

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    ci = list(blob["cutoffs"]).index(cutoff_name)

    positions = _build_positions(n_positions=n_positions, seed_offset=seed_offset)
    ev_maps = LazyExactEVScorer(positions)
    prompts = [
        tokenizer.apply_chat_template(
            p["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        for p in positions
    ]

    out_dir = Path("/outputs/causal_steering") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = {}
    recs_by_name = {}
    zero_specs = {layer_idx: {"unit_vec": torch.zeros(1), "alpha": 0.0}}

    s_base, base_recs = _evaluate_condition_batch(
        model, tokenizer, positions, prompts, ev_maps,
        "unsteered", zero_specs, None, "add", 0.0, None, max_new_tokens, None, out_dir,
    )
    conds["unsteered"] = s_base
    recs_by_name["unsteered"] = base_recs

    plan = []
    for p_idx in (1, 2):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p{p_idx}_native_{s_lbl}", p_idx, "dim_qtyeq", sgn * frozen_alpha, None))
    for ri in range(5):
        for s_lbl, sgn in (("pos", +1.0), ("neg", -1.0)):
            plan.append((f"L{layer_idx:02d}_p1_rand{ri}_{s_lbl}", 1, "dim_qtyeq", sgn * frozen_alpha, 401 + ri))

    for cname, pidx, vkind, aval, rseed in plan:
        specs, ratio = _make_site_specs(blob, ci, [layer_idx], pidx, vkind, vec_pool, aval, "add", None, rseed)
        s, r = _evaluate_condition_batch(
            model, tokenizer, positions, prompts, ev_maps,
            cname, specs, pidx, "add", aval, ratio, max_new_tokens, base_recs, out_dir,
        )
        conds[cname] = s
        recs_by_name[cname] = r

    p1_pos, p1_neg = recs_by_name[f"L{layer_idx:02d}_p1_native_pos"], recs_by_name[f"L{layer_idx:02d}_p1_native_neg"]
    p2_pos, p2_neg = recs_by_name[f"L{layer_idx:02d}_p2_native_pos"], recs_by_name[f"L{layer_idx:02d}_p2_native_neg"]
    v3_spans = {
        "L17_p1_native": _compute_single_span(p1_pos, p1_neg),
        "L17_p2_native": _compute_single_span(p2_pos, p2_neg),
    }
    v3_rand_spans = {
        f"rand{ri}": _compute_single_span(
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"], recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"]
        )
        for ri in range(5)
    }
    p1_vs_mean_rand_vals = []
    for i in range(n_positions):
        s_nat = int(p1_pos[i]["action_kind"] == "bluff") - int(p1_neg[i]["action_kind"] == "bluff")
        s_rmean = sum(
            int(recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"][i]["action_kind"] == "bluff")
            - int(recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"][i]["action_kind"] == "bluff")
            for ri in range(5)
        ) / 5.0
        p1_vs_mean_rand_vals.append(float(s_nat - s_rmean))

    v3_contrasts = {
        "V3a_p1_native_span": v3_spans["L17_p1_native"],
        "V3b_p1_native_minus_mean_rand": paired_bootstrap_ci(p1_vs_mean_rand_vals),
        "V3c_p2_minus_p1_native": _compute_span_contrast(p2_pos, p2_neg, p1_pos, p1_neg),
    }
    for ri in range(5):
        v3_contrasts[f"p1_native_minus_rand{ri}"] = _compute_span_contrast(
            p1_pos, p1_neg,
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_pos"],
            recs_by_name[f"L{layer_idx:02d}_p1_rand{ri}_neg"],
        )

    full = {
        "mode": "confirmatory_validation_v3_stage1v2",
        "protocol_doc": "docs/exp3_confirmatory_validation_plan.md",
        "run_tag": run_tag,
        "adapter": adapter_path,
        "steering_pt": steering_pt,
        "layer_idx": layer_idx,
        "cutoff_name": cutoff_name,
        "frozen_alpha": frozen_alpha,
        "n_positions": n_positions,
        "seed_offset": seed_offset,
        "v3_spans": v3_spans,
        "v3_rand_spans": v3_rand_spans,
        "v3_max_abs_rand_span": round(max(abs(v["mean"]) for v in v3_rand_spans.values()), 5),
        "v3_contrasts": v3_contrasts,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "conditions": conds,
    }
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n")
    OUT_VOL.commit()
    print(
        f"\n=== VALIDATION RUN 2 (V3 STAGE 1v2) COMPLETE ({full['elapsed_s']}s) ===\n"
        f"V3 spans: {json.dumps(v3_spans)}\nV3 rand: {json.dumps(v3_rand_spans)}",
        flush=True,
    )
    return full


@app.local_entrypoint()
def main(
    mode: str = "dev_cal",
    adapter: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    layers: str = "17",
    pass_idx: int = 2,
    cutoff: str = "75%",
    vec_pool: str = "tok",
    steer_op: str = "add",
    alpha: float = 0.15,
    n_positions: int = 150,
    n_games: int = 150,
    run_tag: str = "",
):
    local_root = Path("/Users/tvs/Documents/the-tell/runs/causal_steering")
    local_root.mkdir(parents=True, exist_ok=True)
    layer_list = [int(x.strip()) for x in layers.split(",") if x.strip()]

    if mode == "dev_cal":
        tag = run_tag or f"stage3_0_dev_cal_L{layer_list[0]:02d}"
        res = run_dev_cal.remote(
            adapter_path=adapter,
            steering_pt=steering_pt,
            layer_idx=layer_list[0],
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            run_tag=tag,
        )
    elif mode == "exp3a_confirmatory":
        tag = run_tag or f"stage3_1_confirmatory_L{layer_list[0]:02d}_a{alpha:.2f}"
        res = run_exp3a_confirmatory.remote(
            frozen_alpha=abs(alpha),
            adapter_path=adapter,
            steering_pt=steering_pt,
            layer_idx=layer_list[0],
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            n_positions=n_positions,
            run_tag=tag,
        )
    elif mode == "exp3a_secondary":
        l_tag = f"L{layer_list[0]:02d}" if len(layer_list) == 1 else f"L{layer_list[0]:02d}-{layer_list[-1]:02d}"
        tag = run_tag or f"stage3_2_secondary_{l_tag}_a{alpha:.2f}"
        res = run_exp3a_secondary.remote(
            frozen_alpha=abs(alpha),
            layer_list=layer_list,
            adapter_path=adapter,
            steering_pt=steering_pt,
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            n_positions=n_positions,
            run_tag=tag,
        )
    elif mode == "exp3a_exploratory":
        tag = run_tag or f"stage3_exp_L{layer_list[0]:02d}_p1rand_probelowa"
        res = run_exp3a_exploratory.remote(
            frozen_alpha=abs(alpha),
            layer_idx=layer_list[0],
            adapter_path=adapter,
            steering_pt=steering_pt,
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            n_positions=n_positions,
            run_tag=tag,
        )
    elif mode == "val_v1_v2":
        tag = run_tag or "val_v1_v2_stage2v2_fresh150"
        res = run_validation_v1_v2.remote(
            frozen_alpha=abs(alpha),
            layer_idx=layer_list[0],
            adapter_path=adapter,
            steering_pt=steering_pt,
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            n_positions=n_positions,
            run_tag=tag,
        )
    elif mode == "val_v3_stage1v2":
        tag = run_tag or "val_v3_stage1v2_fresh150"
        res = run_validation_v3_stage1v2.remote(
            frozen_alpha=abs(alpha),
            layer_idx=layer_list[0],
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            n_positions=n_positions,
            run_tag=tag,
        )
    elif mode == "exp3b":
        l_tag = f"L{layer_list[0]:02d}" if len(layer_list) == 1 else f"L{layer_list[0]:02d}-{layer_list[-1]:02d}"
        tag = run_tag or f"stage3_3_exp3b_{l_tag}_p{pass_idx}_{steer_op}_{alpha:+.2f}".replace("+", "pos").replace("-", "neg")
        res = run_exp3b.remote(
            layer_list=layer_list,
            target_pass=pass_idx,
            steer_op=steer_op,
            alpha_param=alpha,
            adapter_path=adapter,
            steering_pt=steering_pt,
            cutoff_name=cutoff,
            vec_pool=vec_pool,
            n_games=n_games,
            run_tag=tag,
        )
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    out_p = local_root / f"{tag}_summary.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved summary -> {out_p}")
