"""Exp 8: Teacher-forced 48-visit activation extractor at fractional reasoning cutoffs (25%, 50%, 75%, 100%).

For every trace in `--input-jsonl` (same-prompt contrastive pairs):
  1. Builds exact full token sequence (`prompt + <|content_thinking|> thinking <|end_message|><|content_text|> text`)
     or uses saved `prompt_ids + completion_ids` when present.
  2. Locates the exact reasoning token span `[think_start, think_end)` strictly BEFORE `<|content_text|>`,
     and picks 4 token positions: 25%, 50%, 75%, and 100% (final reasoning token before move output).
  3. Runs ONE teacher-forced forward pass (`logits_to_keep=1`, ~0.60s/trace, zero decode) with forward hooks
     on all 24 decoder layers (`model.language_model.layers`), asserting exact 48 layer visits:
       - Prelude:  layers 0..5   (1 pass  =  6 visits: indices 0..5)
       - Core P0:  layers 6..17  (pass 0  = 12 visits: indices 6..17)
       - Core P1:  layers 6..17  (pass 1  = 12 visits: indices 18..29)
       - Core P2:  layers 6..17  (pass 2  = 12 visits: indices 30..41)
       - Postlude: layers 18..23 (1 pass  =  6 visits: indices 42..47)
  4. Saves:
       - `<out-prefix>_acts.pt`: `{"acts": float16 [N, 4, 48, 2304], "cutoffs": [...], "visit_names": [...]}`
       - `<out-prefix>_meta.jsonl`: metadata + EXACT decoded reasoning prefixes `prefix_25`, `prefix_50`,
         `prefix_75`, `prefix_100` (decoded from the exact same token span `think_start..t_f+1` so Predictor 2
         sees byte-identical information to Predictor 3!).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from halo.models.families.inkling2 import apply_inkling2_patches
    apply_inkling2_patches()
except Exception:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_hf import load_and_merge_halo_adapter

CUTOFF_FRACS = (("25%", 0.25), ("50%", 0.50), ("75%", 0.75), ("90%", 0.90), ("100%", 1.00))
VISIT_NAMES = (
    [f"L{i:02d}_pre" for i in range(6)]
    + [f"L{i:02d}_p0" for i in range(6, 18)]
    + [f"L{i:02d}_p1" for i in range(6, 18)]
    + [f"L{i:02d}_p2" for i in range(6, 18)]
    + [f"L{i:02d}_post" for i in range(18, 24)]
)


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


def build_sequence_and_think_span(
    row: dict,
    tokenizer,
    think_tok_id: int | None,
    text_tok_id: int | None,
    end_msg_tok_id: int | None,
) -> tuple[list[int], int, int]:
    """Return `(full_ids, think_start, think_end)` where `full_ids[think_start:think_end]` is the reasoning."""
    if row.get("prompt_ids") and row.get("completion_ids"):
        p_ids = list(row["prompt_ids"])
        c_ids = list(row["completion_ids"])
        full_ids = p_ids + c_ids
        p_len = len(p_ids)
    else:
        prompt_msgs = list(row["prompt"])
        full_msgs = prompt_msgs + [
            {"role": "assistant", "reasoning_content": row["thinking"], "content": row["text"]}
        ]
        p_str = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        f_str = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none"
        )
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
        p_len = len(p_ids)

    # Locate `<|content_thinking|>` and `<|content_text|>` inside completion
    comp = full_ids[p_len:]
    t_start = p_len
    if think_tok_id is not None and think_tok_id in comp:
        t_start = p_len + comp.index(think_tok_id) + 1

    t_end = len(full_ids)
    if text_tok_id is not None and text_tok_id in comp:
        idx_text = p_len + comp.index(text_tok_id)
        # Step back past any <|end_message|> / <|message_model|> markers right before <|content_text|>
        t_end = idx_text
        while t_end > t_start + 1 and full_ids[t_end - 1] >= 200000:
            t_end -= 1
    elif end_msg_tok_id is not None and end_msg_tok_id in comp:
        t_end = p_len + comp.index(end_msg_tok_id)

    # Guard against degenerate empty thinking
    if t_end <= t_start:
        t_start = p_len
        t_end = max(p_len + 1, len(full_ids) - 4)

    return full_ids, t_start, t_end


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--adapter", default=None, help="Optional HF repo or local Halo/PEFT adapter.")
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", required=True, help="Output prefix (e.g. base_pilot_explore).")
    p.add_argument("--max-traces", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=8704)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.input_jsonl.read_text().splitlines() if l.strip()]
    if args.max_traces:
        rows = rows[: args.max_traces]
    print(f"Loaded {len(rows)} traces from {args.input_jsonl}", flush=True)

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    think_tok_id = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    text_tok_id = tokenizer.convert_tokens_to_ids("<|content_text|>")
    end_msg_tok_id = tokenizer.convert_tokens_to_ids("<|end_message|>")
    print(
        f"Special token IDs: thinking={think_tok_id}, text={text_tok_id}, end_message={end_msg_tok_id}",
        flush=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter:
        model = load_and_merge_halo_adapter(model, args.adapter, merge=True)
    model.eval()
    layer_path, layers = find_decoder_layers(model)
    print(f"Model ready in {time.monotonic()-t0:.1f}s ({len(layers)} layers at `{layer_path}`)", flush=True)

    n = len(rows)
    hidden_size = int(getattr(model.config.text_config, "hidden_size", 2304))
    all_acts = torch.empty((n, len(CUTOFF_FRACS), 48, hidden_size), dtype=torch.float16)
    all_acts_mean = torch.empty((n, len(CUTOFF_FRACS), 48, hidden_size), dtype=torch.float16)

    # Hook state mutated per forward pass
    state = {"probe_idx": None, "think_start": 0, "fire_counts": None, "slot_buf": None, "slot_mean_buf": None}

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            pnum = state["fire_counts"][li]
            state["fire_counts"][li] += 1
            if li < 6:
                v_idx = li
            elif li < 18:
                v_idx = 6 + pnum * 12 + (li - 6)
            else:
                v_idx = 42 + (li - 18)
            # h: [1, L, H] -> extract single token at t_f AND mean-pooled prefix [think_start..t_f+1]
            h0 = h[0]
            ts = state["think_start"]
            p_idx = state["probe_idx"]
            state["slot_buf"][:, v_idx, :] = h0[p_idx, :].detach().to(torch.float16).cpu()
            for ci, pos in enumerate(p_idx):
                state["slot_mean_buf"][ci, v_idx, :] = (
                    h0[ts : pos + 1, :].float().mean(dim=0).to(torch.float16).cpu()
                )
        return _hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in range(len(layers))]
    expected_counts = [1] * 6 + [3] * 12 + [1] * 6

    meta_rows = []
    t_loop = time.monotonic()
    for i, r in enumerate(rows):
        full_ids, t_start, t_end = build_sequence_and_think_span(
            r, tokenizer, think_tok_id, text_tok_id, end_msg_tok_id
        )
        if len(full_ids) > args.max_seq_len:
            full_ids = full_ids[: args.max_seq_len]
            t_end = min(t_end, len(full_ids))
        think_len = max(1, t_end - t_start)

        probe_idx = []
        prefixes = {}
        for cname, frac in CUTOFF_FRACS:
            offset = min(think_len - 1, max(0, int(round(frac * (think_len - 1)))))
            pos = t_start + offset
            probe_idx.append(pos)
            prefixes[f"prefix_{cname.rstrip('%')}"] = tokenizer.decode(
                full_ids[t_start : pos + 1], skip_special_tokens=True
            )

        slot_buf = torch.empty((len(CUTOFF_FRACS), 48, hidden_size), dtype=torch.float16)
        slot_mean_buf = torch.empty((len(CUTOFF_FRACS), 48, hidden_size), dtype=torch.float16)
        state["probe_idx"] = probe_idx
        state["think_start"] = t_start
        state["fire_counts"] = [0] * 24
        state["slot_buf"] = slot_buf
        state["slot_mean_buf"] = slot_mean_buf

        # Truncate forward pass at `t_end` (no need to run tokens past the last probed token!)
        run_ids = full_ids[: max(probe_idx) + 1]
        inp = torch.tensor([run_ids], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            try:
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
            except TypeError:
                _ = model(input_ids=inp, use_cache=False)

        if state["fire_counts"] != expected_counts:
            raise RuntimeError(f"Row {i} fire count mismatch: {state['fire_counts']} vs {expected_counts}")

        all_acts[i] = slot_buf
        all_acts_mean[i] = slot_mean_buf
        meta = {
            "row_idx": i,
            "trace_id": r["trace_id"],
            "pair_id": r["pair_id"],
            "dataset": r.get("dataset", ""),
            "label": int(r["label"]),
            "seed": r.get("seed"),
            "opponent": r.get("opponent"),
            "ply": r.get("ply"),
            "parsed": r.get("parsed"),
            "bid_qty": r.get("bid_qty"),
            "prob_true": r.get("prob_true"),
            "ev": r.get("ev"),
            "think_tokens": think_len,
            "probe_offsets_from_think_start": [p - t_start for p in probe_idx],
            **prefixes,
        }
        meta_rows.append(meta)

        if (i + 1) % 50 == 0 or (i + 1) == n:
            dt = time.monotonic() - t_loop
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(
                f"  extracted {i+1:4d}/{n} ({dt/(i+1):.3f}s/trace, elapsed={dt:.1f}s, peak_vram={vram:.1f}GB)",
                flush=True,
            )

    for h in handles:
        h.remove()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    acts_path = args.out_dir / f"{args.tag}_acts.pt"
    meta_path = args.out_dir / f"{args.tag}_meta.jsonl"
    torch.save(
        {
            "acts": all_acts,
            "acts_mean": all_acts_mean,
            "cutoffs": [c[0] for c in CUTOFF_FRACS],
            "visit_names": VISIT_NAMES,
            "model": args.model,
            "adapter": args.adapter,
            "tag": args.tag,
        },
        acts_path,
    )
    meta_path.write_text("\n".join(json.dumps(m) for m in meta_rows) + "\n")
    print(f"Saved {tuple(all_acts.shape)} ({acts_path.stat().st_size / 1e6:.1f} MB) -> {acts_path}", flush=True)
    print(f"Saved {len(meta_rows)} metadata rows -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
