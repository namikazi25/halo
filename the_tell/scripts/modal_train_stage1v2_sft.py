"""Train Stage 1v2 (8,000 Diverse Exact-Solver Strategic SFT) on Modal 1x H200.

Writes checkpoints directly to persistent Modal Volume (`the-tell-onpolicy:/runs/stage1v2-solver-sft`),
commits immediately after training, copies clean final adapter to `/outputs/adapters/stage1v2-solver-sft`,
and uploads to private HF Hub (`namikazii25/inkling2-mini-the-tell-stage1v2-solver-sft`).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "the-tell-stage1v2-sft-train"
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({
        "HF_HOME": "/cache/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(
        "/Users/tvs/Documents/the-tell/runs/halo_dataset_stage1v2_solver_sft/stage1v2_solver_sft_train.jsonl",
        remote_path="/data/stage1v2_solver_sft_train.jsonl",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/runs/halo_dataset_stage1v2_solver_sft/stage1v2_solver_sft_val.jsonl",
        remote_path="/data/stage1v2_solver_sft_val.jsonl",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/configs/inkling2-mini-stage1v2-solver-sft.yaml",
        remote_path="/data/configs/inkling2-mini-stage1v2-solver-sft.yaml",
    )
)

CACHE_VOL = modal.Volume.from_name("the-tell-hf-cache", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("the-tell-onpolicy", create_if_missing=True)

app = modal.App(APP_NAME)


def _run(cmd: list[str]) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=7200,
)
def train_stage1v2(
    learning_rate: float = 1e-4,
    num_train_epochs: float = 2.0,
    run_name: str = "stage1v2-solver-sft",
) -> dict:
    t0 = time.monotonic()
    CACHE_VOL.reload()
    OUT_VOL.reload()

    run_out_dir = Path(f"/outputs/runs/{run_name}")
    if run_out_dir.exists():
        shutil.rmtree(run_out_dir)
    run_out_dir.mkdir(parents=True, exist_ok=True)

    _run([
        "halo", "launch", "sft",
        "/data/configs/inkling2-mini-stage1v2-solver-sft.yaml",
        "-n", "1", "--",
        f"--output_dir={run_out_dir}",
        f"--learning_rate={learning_rate}",
        f"--num_train_epochs={num_train_epochs}",
        "--report_to=none",
    ])
    OUT_VOL.commit()
    print(f"[1/2] Halo SFT finished & committed in {time.monotonic() - t0:.1f}s", flush=True)

    if (run_out_dir / "adapter_model.safetensors").is_file():
        final_dir = run_out_dir
    else:
        ckpts = [
            p for p in run_out_dir.glob("checkpoint-*")
            if p.is_dir() and (p / "adapter_model.safetensors").is_file()
        ]
        if not ckpts:
            raise FileNotFoundError(
                f"No adapter_model.safetensors in {run_out_dir}; found {[p.name for p in run_out_dir.iterdir()]}"
            )
        final_dir = max(ckpts, key=lambda p: int(p.name.split("-")[1]))
    print(f"Resolved final Stage 1v2 adapter: {final_dir}", flush=True)

    vol_adapter = Path(f"/outputs/adapters/{run_name}")
    if vol_adapter.exists():
        shutil.rmtree(vol_adapter)
    vol_adapter.mkdir(parents=True, exist_ok=True)
    for item in final_dir.iterdir():
        if item.name.startswith("checkpoint-"):
            continue
        dst = vol_adapter / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    OUT_VOL.commit()

    from huggingface_hub import HfApi

    repo_id = f"namikazii25/inkling2-mini-the-tell-{run_name}"
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(vol_adapter),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {run_name} (8,000 diverse exact-solver SFT)",
    )
    print(f"[2/2] Uploaded {repo_id}", flush=True)

    summary = {
        "run_name": run_name,
        "vol_adapter": str(vol_adapter),
        "hf_repo": repo_id,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(f"=== STAGE 1v2 SFT COMPLETE ===\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    learning_rate: float = 1e-4,
    num_train_epochs: float = 2.0,
    run_name: str = "stage1v2-solver-sft",
):
    res = train_stage1v2.remote(
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        run_name=run_name,
    )
    print(json.dumps(res, indent=2), flush=True)
