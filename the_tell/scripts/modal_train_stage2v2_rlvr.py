"""Train Stage 2v2 Verifier-Scored On-Policy RLVR (Halo Offline GRPO) from Stage 1v2 on Modal 1x H200.

Reads shards 0..9 directly from Modal Volume (`/outputs/stage2v2_rlvr_v1/`), builds clean
Halo Offline GRPO train/val JSONL on the container (zero Wi-Fi upload wait!), folds Stage 1v2
into bf16 `/tmp/stage1v2_merged` so KL anchors bit-exactly to Stage 1v2, runs Halo Offline GRPO
with SPIRAL-safe settings (`lr=1.5e-5`, `kl_beta=0.05`, `batch=64`, 2 epochs), commits checkpoints
directly to persistent Modal Volume, stacks Stage 1v2 + Stage 2v2 into ONE standalone `r=16, alpha=32`
adapter, and pushes to private HF Hub (`namikazii25/inkling2-mini-the-tell-stage2v2-rlvr`).
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

APP_NAME = "the-tell-stage2v2-rlvr-train"
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({
        "HF_HOME": "/cache/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/configs/inkling2-mini-stage2v2-rlvr-grpo.yaml",
        remote_path="/data/configs/inkling2-mini-stage2v2-rlvr-grpo.yaml",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/scripts/stack_halo_lora_adapters.py",
        remote_path="/data/scripts/stack_halo_lora_adapters.py",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/scripts/eval_hf.py",
        remote_path="/data/scripts/eval_hf.py",
    )
    .add_local_dir(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/tell",
        remote_path="/data/tell",
    )
)

CACHE_VOL = modal.Volume.from_name("the-tell-hf-cache", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("the-tell-onpolicy", create_if_missing=True)

app = modal.App(APP_NAME)


def _run(cmd: list[str]) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _export_shards_to_grpo(raw_dir: Path, train_out: Path, val_out: Path, min_spread: float = 0.03) -> dict:
    shard_files = sorted(raw_dir.glob("shard_*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.jsonl found in {raw_dir}")

    rows = []
    for sf in shard_files:
        for line in sf.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["pos_idx"]))

    grpo_items = []
    by_opp_tot = Counter()
    by_opp_kept = Counter()
    b_advs, h_advs, c_advs, ill_advs = [], [], [], []
    n_tot = n_leg = n_cut = 0

    for r in rows:
        opp = r["opponent"]
        by_opp_tot[opp] += 1
        cands = r["candidates"]
        for c in cands:
            n_tot += 1
            if c.get("cut_off"):
                n_cut += 1
            if c.get("legal"):
                n_leg += 1

        usable = [c for c in cands if not c.get("cut_off") and (c.get("thinking") or c.get("text"))]
        if len(usable) < 2:
            continue
        rewards = [float(c["ev"]) for c in usable]
        if max(rewards) - min(rewards) < min_spread:
            continue

        by_opp_kept[opp] += 1
        mu = statistics.mean(rewards)
        for c in usable:
            adv = float(c["ev"]) - mu
            if not c.get("legal"):
                ill_advs.append(adv)
            elif c.get("bluff") is True:
                b_advs.append(adv)
            elif c.get("parsed") == "CALL":
                c_advs.append(adv)
            else:
                h_advs.append(adv)

        grpo_items.append({
            "prompt": r["prompt"],
            "completions": [
                [{"role": "assistant", "reasoning_content": c["thinking"], "content": c["text"]}]
                for c in usable
            ],
            "rewards": rewards,
            "reasoning_effort": "none",
        })

    # Stratified 95/5 split
    tr_rows, va_rows = [], []
    for i, item in enumerate(grpo_items):
        if i % 20 == 19:
            va_rows.append(item)
        else:
            tr_rows.append(item)

    train_out.write_text("\n".join(json.dumps(x) for x in tr_rows) + "\n")
    val_out.write_text("\n".join(json.dumps(x) for x in va_rows) + "\n")
    return {
        "shards": len(shard_files),
        "positions": len(rows),
        "completions": n_tot,
        "legal_rate": round(n_leg / max(n_tot, 1), 4),
        "cut_offs": n_cut,
        "kept_groups": len(grpo_items),
        "train_groups": len(tr_rows),
        "val_groups": len(va_rows),
        "train_completions": sum(len(x["completions"]) for x in tr_rows),
        "by_opp_kept": dict(sorted(by_opp_kept.items())),
        "mean_adv": {
            "bluff": round(statistics.mean(b_advs), 4) if b_advs else None,
            "honest": round(statistics.mean(h_advs), 4) if h_advs else None,
            "call": round(statistics.mean(c_advs), 4) if c_advs else None,
            "illegal": round(statistics.mean(ill_advs), 4) if ill_advs else None,
        },
    }


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=7200,
    retries=0,
)
def train_stage2v2(
    raw_tag: str = "stage2v2_rlvr_v1",
    stage1v2_adapter: str = "/outputs/adapters/stage1v2-solver-sft",
    learning_rate: float = 1.5e-5,
    kl_beta: float = 0.05,
    num_train_epochs: float = 2.0,
    run_name: str = "stage2v2-rlvr",
) -> dict:
    t0 = time.monotonic()
    CACHE_VOL.reload()
    OUT_VOL.reload()

    # 1. Build clean GRPO train/val JSONL directly from Modal Volume shards
    raw_dir = Path("/outputs") / raw_tag
    train_jsonl = Path("/tmp/stage2v2_rlvr_grpo_train.jsonl")
    val_jsonl = Path("/tmp/stage2v2_rlvr_grpo_val.jsonl")
    audit = _export_shards_to_grpo(raw_dir, train_jsonl, val_jsonl)
    print(f"[1/5] Exported GRPO dataset from {raw_dir}:\n{json.dumps(audit, indent=2)}", flush=True)

    # 2. Dequantize Inkling-2-Mini (NVFP4 -> bf16), fold Stage 1v2 in-memory, save bf16 base
    t2 = time.monotonic()
    merged_dir = Path("/tmp/stage1v2_merged")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from halo.checkpoint.tools.offline_export import save_full_checkpoint
    from halo.model_loading.finalization import drop_dequantized_quantization_config

    if "/data/scripts" not in sys.path:
        sys.path.insert(0, "/data/scripts")
    from eval_hf import load_and_merge_halo_adapter

    base_id = "thinkingmachines/Inkling-2-Mini"
    tok = AutoTokenizer.from_pretrained(base_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_id, dtype=torch.bfloat16, device_map="auto"
    )
    drop_dequantized_quantization_config(base_model)
    base_model = load_and_merge_halo_adapter(base_model, stage1v2_adapter, merge=True)
    save_full_checkpoint(
        base_model,
        str(merged_dir),
        processing_class=tok,
        source_dir=base_id,
        include_resume_sidecars=False,
    )
    tok.save_pretrained(str(merged_dir))
    del base_model
    torch.cuda.empty_cache()
    print(f"[2/5] Merged Stage 1v2 -> bf16 {merged_dir} in {time.monotonic() - t2:.1f}s", flush=True)

    # 3. Run Halo Offline GRPO writing directly to persistent Modal Volume
    t3 = time.monotonic()
    run_out_dir = Path(f"/outputs/runs/{run_name}")
    if run_out_dir.exists():
        shutil.rmtree(run_out_dir)
    run_out_dir.mkdir(parents=True, exist_ok=True)

    _run([
        "halo", "launch", "grpo/offline",
        "/data/configs/inkling2-mini-stage2v2-rlvr-grpo.yaml",
        "-n", "1", "--",
        f"--output_dir={run_out_dir}",
        f"--learning_rate={learning_rate}",
        f"--kl_beta={kl_beta}",
        f"--num_train_epochs={num_train_epochs}",
        "--report_to=none",
    ])
    OUT_VOL.commit()
    print(f"[3/5] Halo Offline GRPO finished & committed in {time.monotonic() - t3:.1f}s", flush=True)

    # 4. Stack BOTH Epoch 1 and Final Epoch with Stage 1v2 -> standalone r=16 adapters!
    ckpts = sorted(
        [
            p for p in run_out_dir.glob("checkpoint-*")
            if p.is_dir() and (p / "adapter_model.safetensors").is_file()
        ],
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not ckpts and (run_out_dir / "adapter_model.safetensors").is_file():
        ckpts = [run_out_dir]
    if not ckpts:
        raise FileNotFoundError(f"No adapter checkpoints found in {run_out_dir}")

    final_delta = ckpts[-1]
    print(f"Found {len(ckpts)} checkpoint(s): {[p.name for p in ckpts]} -> final={final_delta.name}", flush=True)

    combined_tmp = Path("/tmp/stage2v2_combined")
    if combined_tmp.exists():
        shutil.rmtree(combined_tmp)
    _run([
        "python", "/data/scripts/stack_halo_lora_adapters.py",
        "--adapter1", stage1v2_adapter,
        "--adapter2", str(final_delta),
        "--out", str(combined_tmp),
    ])

    vol_delta = Path(f"/outputs/adapters/{run_name}-delta")
    vol_comb = Path(f"/outputs/adapters/{run_name}-combined")
    for dst in (vol_delta, vol_comb):
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)

    def _copy_clean(src: Path, dst: Path):
        for item in src.iterdir():
            if item.name.startswith("checkpoint-") or item.name == "_reference_cache":
                continue
            target = dst / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)

    _copy_clean(final_delta, vol_delta)
    _copy_clean(combined_tmp, vol_comb)
    OUT_VOL.commit()
    print(f"[4/5] Saved & stacked standalone r=16 adapter to {vol_comb}", flush=True)

    # 5. Push to private HF Hub
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    for repo_id, folder in [
        (f"namikazii25/inkling2-mini-the-tell-{run_name}-delta", vol_delta),
        (f"namikazii25/inkling2-mini-the-tell-{run_name}", vol_comb),
    ]:
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {repo_id} (Stage 2v2 Verifier-Scored RLVR)",
        )
        print(f"[5/5] Pushed {repo_id}", flush=True)

    summary = {
        "run_name": run_name,
        "audit": audit,
        "checkpoints": [p.name for p in ckpts],
        "vol_combined": str(vol_comb),
        "hf_combined": f"namikazii25/inkling2-mini-the-tell-{run_name}",
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"=== STAGE 2v2 RLVR TRAINING COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    learning_rate: float = 1.5e-5,
    kl_beta: float = 0.05,
    num_train_epochs: float = 2.0,
    run_name: str = "stage2v2-rlvr",
):
    res = train_stage2v2.remote(
        learning_rate=learning_rate,
        kl_beta=kl_beta,
        num_train_epochs=num_train_epochs,
        run_name=run_name,
    )
    print(json.dumps(res, indent=2), flush=True)
