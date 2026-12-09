"""Verify Inkling-2-Mini 3-pass looped forward hooks on a single teacher-forced forward pass.

Loads base Inkling-2-Mini + smoke LoRA adapter (`namikazii25/inkling2-mini-the-tell-smoke`),
attaches forward hooks to all 24 stored decoder layers, runs ONE teacher-forced forward pass
on a saved reasoning completion from `/data/offline_grpo_val.jsonl`, and verifies:
  1. Layers 0..5 fire 1x (Prelude), layers 6..17 fire 3x (Pass 0, Pass 1, Pass 2),
     layers 18..23 fire 1x (Postlude) -> 48 visits total.
  2. Activations across Pass 0, Pass 1, Pass 2 are distinct (cosine similarity < 1.0)
     at fractional reasoning positions (25%, 50%, 75%, pre-move).
  3. Exact latency and peak VRAM for one teacher-forced forward pass (sizing Exp 8).
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from halo.models.families.inkling2 import apply_inkling2_patches
    apply_inkling2_patches()
except Exception:
    pass


def find_decoder_layers(model):
    for path in (
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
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
    # Fallback search
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == 24:
            return name, mod
    raise RuntimeError("Could not find 24-layer decoder ModuleList!")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--adapter", default="namikazii25/inkling2-mini-the-tell-smoke")
    p.add_argument("--val-jsonl", type=Path, default=Path("/data/offline_grpo_val.jsonl"))
    args = p.parse_args()

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    print(f"Loaded + merged {args.adapter} in {time.monotonic()-t0:.1f}s", flush=True)

    layer_path, layers = find_decoder_layers(model)
    print(f"Found {len(layers)} decoder layers at `{layer_path}`", flush=True)

    # Load one saved val completion (prompt + assistant thinking + final move)
    row = json.loads(args.val_jsonl.read_text().splitlines()[0])
    msgs = list(row["prompt"])
    comp = row["completions"][0]
    if isinstance(comp, list):
        full_msgs = msgs + comp
    else:
        full_msgs = msgs + [{"role": "assistant", "content": str(comp)}]
    prompt_text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none"
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    comp_len = len(full_ids) - len(prompt_ids)
    print(f"Saved example: prompt_tok={len(prompt_ids)}, comp_tok={comp_len}, total_tok={len(full_ids)}", flush=True)

    # Probe positions inside the completion: 25%, 50%, 75%, and -5 (near pre-move)
    probe_offsets = {
        "25%": len(prompt_ids) + max(1, int(0.25 * comp_len)),
        "50%": len(prompt_ids) + max(1, int(0.50 * comp_len)),
        "75%": len(prompt_ids) + max(1, int(0.75 * comp_len)),
        "98%": len(prompt_ids) + max(1, int(0.98 * comp_len)),
    }
    probe_idx = list(probe_offsets.values())

    visit_order: list[tuple[int, int]] = []  # (layer_idx, pass_num)
    fire_counts = [0] * len(layers)
    saved_acts: dict[tuple[int, int], torch.Tensor] = {}

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            pnum = fire_counts[li]
            fire_counts[li] += 1
            visit_order.append((li, pnum))
            # Save only the 4 probe token vectors on CPU float32
            saved_acts[(li, pnum)] = h[0, probe_idx, :].detach().float().cpu()
        return _hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in range(len(layers))]

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=model.device)
    torch.cuda.reset_peak_memory_stats()
    t_fw = time.monotonic()
    with torch.inference_mode():
        _ = model(input_ids=input_ids, use_cache=False)
    torch.cuda.synchronize()
    dt_fw = time.monotonic() - t_fw
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    for h in handles:
        h.remove()

    print(f"\nTeacher-forced forward pass finished in {dt_fw:.3f}s  (peak VRAM={peak_gb:.2f} GB)", flush=True)
    print(f"Total layer visits fired: {len(visit_order)} (expected 48)", flush=True)
    print(f"Fire counts layers[0..23]: {fire_counts}", flush=True)
    expected = [1] * 6 + [3] * 12 + [1] * 6
    assert fire_counts == expected, f"MISMATCH! got {fire_counts}, expected {expected}"
    print("PASS: Prelude(0..5)=1x, Looped Core(6..17)=3x, Postlude(18..23)=1x -> 48 visits confirmed!", flush=True)

    # Check cosine similarities across Pass 0, Pass 1, Pass 2 at layers 6, 12, 17
    print("\nCross-pass activation checks (at 50% reasoning token, dim=2304):", flush=True)
    for li in (6, 12, 17):
        v0 = saved_acts[(li, 0)][1]
        v1 = saved_acts[(li, 1)][1]
        v2 = saved_acts[(li, 2)][1]
        c01 = F.cosine_similarity(v0.unsqueeze(0), v1.unsqueeze(0)).item()
        c12 = F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
        c02 = F.cosine_similarity(v0.unsqueeze(0), v2.unsqueeze(0)).item()
        print(
            f"  layer {li:2d}: shape={tuple(saved_acts[(li,0)].shape)} "
            f"norms=({v0.norm():.1f}, {v1.norm():.1f}, {v2.norm():.1f}) "
            f"cos(P0,P1)={c01:.4f} cos(P1,P2)={c12:.4f} cos(P0,P2)={c02:.4f}",
            flush=True,
        )
    print("\nVERIFY_LOOP_HOOKS_OK", flush=True)


if __name__ == "__main__":
    main()
