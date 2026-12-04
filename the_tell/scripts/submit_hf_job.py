"""Submit a Halo Inkling-2-Mini training job to Hugging Face Jobs (1x H200).

Uses `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and your Hugging Face credits.
Requires `huggingface_hub>=1.8.0` and `hf auth login` with `job.write` + `repo.write`.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token, run_job

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def parse_args():
    p = argparse.ArgumentParser(description="Launch Halo Inkling-2-Mini job on HF Jobs (1x H200).")
    p.add_argument("--mode", choices=("offline-grpo", "sft"), default="offline-grpo")
    p.add_argument("--hf-user", required=True, help="Your Hugging Face username.")
    p.add_argument("--dataset-repo", required=True,
                   help="HF dataset repo (e.g. <user>/the-tell-offline-grpo).")
    p.add_argument("--hub-model-id", required=True,
                   help="Target HF model repo to push LoRA adapter (e.g. <user>/inkling2-mini-the-tell-lora).")
    p.add_argument("--bucket", default="halo-runs",
                   help="Private HF Storage Bucket name (created via `hf buckets create halo-runs --private`).")
    p.add_argument("--flavor", default="h200")
    p.add_argument("--timeout", default="3h")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Optional override (e.g. 10 for a quick smoke test).")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    if args.mode == "offline-grpo":
        method = "grpo/offline"
        cfg_name = "inkling2-mini-offline-grpo-1gpu.yaml"
        out_dir = "/outputs/the-tell-offline-grpo"
    else:
        method = "sft"
        cfg_name = "inkling2-mini-sft-1gpu.yaml"
        out_dir = "/outputs/the-tell-sft"

    local_cfg = cfg_dir / cfg_name
    remote_cfg = f"/data/configs/{cfg_name}"

    cmd = [
        "halo", "launch", method, remote_cfg, "-n", "1", "--",
        f"--output_dir={out_dir}",
        "--push_to_hub=true",
        f"--hub_model_id={args.hub_model_id}",
        "--hub_private_repo=true",
        "--report_to=none",
    ]
    if args.max_steps is not None:
        cmd.append(f"--max_steps={args.max_steps}")

    print("Image:  ", HALO_IMAGE)
    print("Flavor: ", args.flavor)
    print("Config: ", local_cfg, "->", remote_cfg)
    print("Dataset:", f"hf://datasets/{args.dataset_repo} -> /data:ro")
    print("Bucket: ", f"{args.hf_user}/{args.bucket} -> /outputs")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        print("\n[dry-run] Nothing submitted.")
        return

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("Run `hf auth login` or set HF_TOKEN first.")

    # Sync the YAML config into the dataset repo so /data/configs/<cfg_name> matches local.
    api = HfApi(token=hf_token)
    api.upload_file(
        path_or_fileobj=str(local_cfg),
        path_in_repo=f"configs/{cfg_name}",
        repo_id=args.dataset_repo,
        repo_type="dataset",
        commit_message=f"Sync {cfg_name}",
    )

    job = run_job(
        image=HALO_IMAGE,
        command=cmd,
        flavor=args.flavor,
        timeout=args.timeout,
        name=f"the-tell-{args.mode}-h200",
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/outputs/hf",
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[
            Volume(type="bucket", source=f"{args.hf_user}/{args.bucket}", mount_path="/outputs"),
            Volume(type="dataset", source=args.dataset_repo, mount_path="/data", read_only=True),
        ],
    )
    print(f"\nSubmitted HF Job: {job.id} ({job.url})")


if __name__ == "__main__":
    main()
