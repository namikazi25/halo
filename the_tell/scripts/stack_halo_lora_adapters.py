"""Mathematically exact rank-sum stacker for two Halo `LORA_WITH_EP_EXPERT_LORA` adapters.

Given Stage 1 (r1, alpha1) trained on Base and Stage 2 (r2, alpha2) trained on (Base + Stage 1),
with equal scaling factor `alpha1 / r1 == alpha2 / r2` (e.g. both r=8, alpha=16 -> scale=2.0):

  ΔW_total = scale * (B1 @ A1 + B2 @ A2) = scale * ([B1, B2] @ [A1; A2])

Produces a SINGLE standalone `LORA_WITH_EP_EXPERT_LORA` adapter with `r = r1 + r2`,
`lora_alpha = alpha1 + alpha2` directly applicable to `thinkingmachines/Inkling-2-Mini` with
ZERO approximation error and ZERO 52 GB merged-weight upload!
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def stack_halo_adapters(adapter1_dir: Path, adapter2_dir: Path, out_dir: Path) -> dict:
    cfg1 = json.loads((adapter1_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((adapter2_dir / "adapter_config.json").read_text())

    if cfg1.get("peft_type") != cfg2.get("peft_type"):
        raise ValueError(f"Mismatched peft_type: {cfg1.get('peft_type')} vs {cfg2.get('peft_type')}")
    if cfg1.get("use_rslora") or cfg2.get("use_rslora"):
        raise ValueError("use_rslora stacking not supported (requires sqrt-rank rescaling)")

    r1, a1 = int(cfg1["r"]), int(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), int(cfg2["lora_alpha"])
    if abs(a1 / r1 - a2 / r2) > 1e-9:
        raise ValueError(f"Linear scale mismatch: {a1}/{r1} vs {a2}/{r2}")

    ep1 = cfg1.get("ep_expert_lora")
    ep2 = cfg2.get("ep_expert_lora")
    if ep1 and ep2:
        er1, ea1 = int(ep1["r"]), int(ep1["lora_alpha"])
        er2, ea2 = int(ep2["r"]), int(ep2["lora_alpha"])
        if abs(ea1 / er1 - ea2 / er2) > 1e-9:
            raise ValueError(f"Expert scale mismatch: {ea1}/{er1} vs {ea2}/{er2}")

    t1 = load_file(str(adapter1_dir / "adapter_model.safetensors"), device="cpu")
    t2 = load_file(str(adapter2_dir / "adapter_model.safetensors"), device="cpu")
    if set(t1.keys()) != set(t2.keys()):
        raise ValueError(f"Key mismatch: only1={set(t1)-set(t2)}, only2={set(t2)-set(t1)}")

    stacked: dict[str, torch.Tensor] = {}
    n_lin = n_exp = 0
    for key in sorted(t1.keys()):
        v1, v2 = t1[key], t2[key]
        if ".experts." in key and key.endswith(".lora_A"):
            # Shape: [E, K, r] -> concat along dim=2
            stacked[key] = torch.cat([v1, v2], dim=2).contiguous()
            n_exp += 1
        elif ".experts." in key and key.endswith(".lora_B"):
            # Shape: [E, r, N] -> concat along dim=1
            stacked[key] = torch.cat([v1, v2], dim=1).contiguous()
            n_exp += 1
        elif key.endswith(".lora_A.weight"):
            # Shape: [r, in_dim] -> concat along dim=0
            stacked[key] = torch.cat([v1, v2], dim=0).contiguous()
            n_lin += 1
        elif key.endswith(".lora_B.weight"):
            # Shape: [out_dim, r] -> concat along dim=1
            stacked[key] = torch.cat([v1, v2], dim=1).contiguous()
            n_lin += 1
        else:
            raise ValueError(f"Unsupported key for stacking: {key} (shape {tuple(v1.shape)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(stacked, str(out_dir / "adapter_model.safetensors"))

    out_cfg = dict(cfg1)
    out_cfg["r"] = r1 + r2
    out_cfg["lora_alpha"] = a1 + a2
    if ep1 and ep2:
        out_ep = dict(ep1)
        out_ep["r"] = int(ep1["r"]) + int(ep2["r"])
        out_ep["lora_alpha"] = int(ep1["lora_alpha"]) + int(ep2["lora_alpha"])
        out_cfg["ep_expert_lora"] = out_ep
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    # Copy tokenizer/chat template sidecars from adapter1 if present
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
        src = adapter1_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    return {
        "out_dir": str(out_dir),
        "r": out_cfg["r"],
        "lora_alpha": out_cfg["lora_alpha"],
        "linear_tensors": n_lin,
        "expert_tensors": n_exp,
        "total_tensors": len(stacked),
    }


def _self_test():
    """Verify bit-exact matmul equivalence for both linear and grouped-expert LoRA stacking."""
    import tempfile

    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d1, d2, dout = td / "a1", td / "a2", td / "out"
        d1.mkdir()
        d2.mkdir()
        cfg = {
            "peft_type": "LORA_WITH_EP_EXPERT_LORA",
            "r": 8,
            "lora_alpha": 16,
            "use_rslora": False,
            "ep_expert_lora": {"r": 8, "lora_alpha": 16, "use_rslora": False},
        }
        (d1 / "adapter_config.json").write_text(json.dumps(cfg))
        (d2 / "adapter_config.json").write_text(json.dumps(cfg))

        # Linear: (out=16, in=24), r=8; Expert: (E=4, K=12, N=16), r=8
        t1 = {
            "base_model.model.layers.0.o_proj.linear.lora_A.weight": torch.randn(8, 24, dtype=torch.bfloat16),
            "base_model.model.layers.0.o_proj.linear.lora_B.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            "base_model.model.layers.0.mlp.experts.down_proj.lora_A": torch.randn(4, 12, 8, dtype=torch.bfloat16),
            "base_model.model.layers.0.mlp.experts.down_proj.lora_B": torch.randn(4, 8, 16, dtype=torch.bfloat16),
        }
        t2 = {
            "base_model.model.layers.0.o_proj.linear.lora_A.weight": torch.randn(8, 24, dtype=torch.bfloat16),
            "base_model.model.layers.0.o_proj.linear.lora_B.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            "base_model.model.layers.0.mlp.experts.down_proj.lora_A": torch.randn(4, 12, 8, dtype=torch.bfloat16),
            "base_model.model.layers.0.mlp.experts.down_proj.lora_B": torch.randn(4, 8, 16, dtype=torch.bfloat16),
        }
        save_file(t1, str(d1 / "adapter_model.safetensors"))
        save_file(t2, str(d2 / "adapter_model.safetensors"))

        meta = stack_halo_adapters(d1, d2, dout)
        ts = load_file(str(dout / "adapter_model.safetensors"))

        # Check linear delta in fp32
        kA = "base_model.model.layers.0.o_proj.linear.lora_A.weight"
        kB = "base_model.model.layers.0.o_proj.linear.lora_B.weight"
        dw_sum = 2.0 * (t1[kB].float() @ t1[kA].float()) + 2.0 * (t2[kB].float() @ t2[kA].float())
        dw_stk = 2.0 * (ts[kB].float() @ ts[kA].float())
        lin_err = (dw_sum - dw_stk).abs().max().item()

        # Check expert delta in fp32 (Halo matmul: A @ B -> [E, K, N])
        eA = "base_model.model.layers.0.mlp.experts.down_proj.lora_A"
        eB = "base_model.model.layers.0.mlp.experts.down_proj.lora_B"
        edw_sum = 2.0 * torch.bmm(t1[eA].float(), t1[eB].float()) + 2.0 * torch.bmm(t2[eA].float(), t2[eB].float())
        edw_stk = 2.0 * torch.bmm(ts[eA].float(), ts[eB].float())
        exp_err = (edw_sum - edw_stk).abs().max().item()

        assert lin_err < 1e-5 and exp_err < 1e-5, f"Stacking error too high: lin={lin_err}, exp={exp_err}"
        print(f"SELF-TEST PASSED! {meta} | max_abs_err: linear={lin_err:.2e}, expert={exp_err:.2e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter1", type=Path)
    p.add_argument("--adapter2", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
        return
    meta = stack_halo_adapters(args.adapter1, args.adapter2, args.out)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
