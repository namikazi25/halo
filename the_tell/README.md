# `the_tell` — End-to-End Clean-Checkout Reproduction Guide

All scripts below live in `the_tell/scripts/` and run inside the stock Halo container (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with no extra package installs.

## 1. Evaluate the Final Checkpoint vs. Untuned Base (Zero-Token, 1× H200)

```bash
# Stage 2v2 RLVR Champion (4.85 min on 1x H200 -> 66.0%, 99/150, 0 cut-offs)
python the_tell/scripts/eval_hf.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter namikazii25/inkling2-mini-the-tell-stage2v2-rlvr \
  --games 10 --repeats 3 --seed-offset 0 --seed 42 \
  --batch-size 150 --max-new-tokens 4096 --greedy --no-compile \
  --bots bayesian probability honest skeptical bluffer

# Untuned Base on identical 150 paired games (39.3%, 59/150, 36 cut-offs)
python the_tell/scripts/eval_hf.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter none \
  --games 10 --repeats 3 --seed-offset 0 --seed 42 \
  --batch-size 150 --max-new-tokens 4096 --greedy --no-compile \
  --bots bayesian probability honest skeptical bluffer
```

## 2. Full Training Pipeline (Stage 1v2 SFT → Stage 2v2 Verifier RLVR → Stacked `r=16` Adapter)

1. **Generate Stage 1v2 exact-solver SFT dataset (`8,000` traces, CPU, ~5 min):**
   ```bash
   python the_tell/scripts/generate_solver_sft_v2.py --out-dir ./data/stage1v2_sft
   ```
2. **Train Stage 1v2 Diverse Exact-Solver SFT (`r=8` Routed-Expert LoRA, 1× H200, ~67 min):**
   - Config: `the_tell/configs/inkling2-mini-stage1v2-solver-sft.yaml`
   - Runner: `modal run the_tell/scripts/modal_train_stage1v2_sft.py` (or `python -m halo.train --config the_tell/configs/inkling2-mini-stage1v2-solver-sft.yaml --report_to=none`)
3. **Harvest & exact-verifier-score Stage 2v2 on-policy rollouts (`1,000 × 8 = 8,000` completions, 10 shards):**
   - Runner: `modal run the_tell/scripts/modal_generate_stage2v2_rlvr.py`
4. **Merge Stage 1v2 into `/tmp/stage1v2_merged`, format `/tmp/stage2v2_rlvr_grpo_{train,val}.jsonl`, train Stage 2v2 RLVR GRPO (`154` steps, `lr=1.5e-5`, `kl_beta=0.05`, ~78 min), and stack `r=8 + r=8 -> r=16`:**
   - Config: `the_tell/configs/inkling2-mini-stage2v2-rlvr-grpo.yaml`
   - End-to-end runner (performs NVFP4→bf16 merge to `/tmp/stage1v2_merged`, formats `/tmp/stage2v2_rlvr_grpo_{train,val}.jsonl`, runs `halo.train`, and calls `stack_halo_lora_adapters.py`):
     `modal run the_tell/scripts/modal_train_stage2v2_rlvr.py`
   - Standalone adapter stacker:
     `python the_tell/scripts/stack_halo_lora_adapters.py --adapter-a <stage1v2_dir> --adapter-b <stage2v2_delta_dir> --out <stage2v2_combined_dir>`

## 3. Frozen Analysis Plans & Interpretability Harnesses

- Layer 2 (48-visit probing & 128-expert MoE router audit): `the_tell/docs/exp8_analysis_plan.md`, `the_tell/scripts/extract_loop_activations.py`, `the_tell/scripts/eval_exp8_probes.py`, `the_tell/scripts/modal_fit_caa_vectors.py`
- Layer 3 (Causal steering & fresh-deal validation): `the_tell/docs/exp3_causal_analysis_plan.md`, `the_tell/docs/exp3_confirmatory_validation_plan.md`, `the_tell/scripts/modal_causal_steering.py`, `the_tell/scripts/modal_mechanistic_diagnostics.py`
