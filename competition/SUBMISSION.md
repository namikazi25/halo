# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @namikazi25
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `thinkingmachines/Inkling-2-Mini` (26.4B 3-pass looped MoE) to play strategic 5v5 single-round Liar's Dice (`tell`, deterministic seeds, exact belief-state POMDP solver) using Halo native Routed-Expert LoRA (`gate_up_proj`, `down_proj`, `o_proj.linear`). Attention-only LoRA (`0.03%` parameters) failed to unlock bluffing, and noisy 1-hand self-play GRPO (`Stage 2 Ep1`) regressed by `-6.7 pp` (`p = 0.0013`) via a Knowing-Doing Gap. Replacing naive self-play with a two-stage pipeline — diverse 5-archetype exact-solver SFT (`Stage 1v2`, `r=8`, keeping `skeptical`, `bluffer`, and `Base` strictly unseen) followed by conservative verifier-scored on-policy GRPO RLVR (`Stage 2v2`, `lr=1.5e-5`, `kl_beta=0.05`, stacked bit-exactly to `r=16`) — unlocked calibrated strategic bluffing and 6.0x shorter reasoning. We added `the_tell/` (game engine, exact POMDP solver, Stage 1v2 and Stage 2v2 dataset/training/stacking scripts, unified multi-bot batched zero-token evaluator `eval_hf.py`, Halo YAML recipes, end-to-end build guide `the_tell/README.md`, and frozen analysis protocols) and ran a 48-visit probing, 128-expert router, and 104-condition causal steering audit.

## Result

- **Headline zero-token stock-Halo repro (5-bot full-game win rate under shared `4,096`-token cap, 3 disjoint 50-game repeats = 150 paired games, `1x H200`, greedy, `seed=42`):**
  - Untuned Base (`--adapter none`): **0.3933** (`59/150`; repeats `0.48, 0.42, 0.28`; `36` cut-offs; `1,496` mean tok/move)
  - Stage 2v2 RLVR Champion (full SFT + RLVR pipeline): **0.6600** (`99/150`, **+26.7 pp**; repeats `0.78, 0.70, 0.50`; `0` cut-offs; `248` mean tok/move; **4.85 min**)
- **Per-opponent breakdown (30 paired games each in repro, 4,096-token cap):** `bayesian` `0.333 -> 0.667`, `probability` `0.433 -> 0.700`, `honest` `0.233 -> 0.567`, unseen `skeptical` `0.567 -> 0.767`, unseen `bluffer` `0.400 -> 0.600`.
- **Full 750-game paired 5-bot benchmark (`seeds 0..149`):** Stage 1 `0.6253`, rejected Stage 2 Ep1 self-play ablation `0.5587` (`-6.7 pp` vs. Stage 1), Stage 1v2 `0.6440` (`0.6933` unseen), **Stage 2v2 Champion `0.6520`** (`489/750`, `0.6733` unseen, `0` unseen bad moves). Relative to its immediate Stage 1v2 parent, Stage 2v2 is `+0.8 pp` overall (`paired McNemar p = 0.705`; unseen `69.3% -> 67.3%`); relative to the rejected Ep1 ablation, Stage 2v2 is `+9.3 pp` (`p < 0.0001`).
- **Direct head-to-head vs. untuned Base (`148/150` balanced games; seeds `33` and `92` omitted by 2-hour container timeout):** **0.7230** raw (`107/148`, `p = 1e-7`, `0` vs. `27` forfeits), **0.6612** clean zero-forfeit (`80/121`, `p = 0.0005`).
- **Mechanistic findings (summary):** Bluff readout peaks in Pass 2 (`0.974` full-pair, `0.994` on 90 quantity-matched pairs; `L0 = 0.939 > TF-IDF 0.925` at 75% prefix); tested additive Pass-2 steering is null (`+0.00 pp`, `+1.33 pp` Block B, `-0.67 pp` fresh); Stage 2v2 exhibits a replicated `-14.7 pp` (`95% CI [-21.3, -8.0]`) Pass-1 sign-inversion on fresh deals (more negative than all 5 random controls, `p = 0.128` vs. strongest; absent in Stage 1v2 `-0.7 pp`, paired contrast `-14.0 pp` outside the preregistered Holm family, `p_boot = 0.0006`); and cross-split testing links `/sigma` inverse-standardization to probe collapse (`0.0%/0.7%` legal on `9.0M` vs. `99.3%/98.7%` on `9.2M` at matched Euclidean norm).

## How to reproduce

### 1. Zero-token evaluation (Champion and Base arms)

```bash
# Stage 2v2 Champion (~5 min on 1x H200)
python the_tell/scripts/eval_hf.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter namikazii25/inkling2-mini-the-tell-stage2v2-rlvr \
  --games 10 --repeats 3 --seed-offset 0 --seed 42 \
  --batch-size 150 --max-new-tokens 4096 --greedy --no-compile \
  --bots bayesian probability honest skeptical bluffer

# Untuned Base comparator (~40 min on 1x H200 under shared 4,096-token cap)
python the_tell/scripts/eval_hf.py \
  --model thinkingmachines/Inkling-2-Mini \
  --adapter none \
  --games 10 --repeats 3 --seed-offset 0 --seed 42 \
  --batch-size 150 --max-new-tokens 4096 --greedy --no-compile \
  --bots bayesian probability honest skeptical bluffer
```

Runs on **1x H200** inside the stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image with zero extra installs and zero API tokens.

### 2. Full training pipeline from a clean checkout

See `the_tell/README.md` for the exact commands that:
1. Generate Stage 1v2 solver SFT data (`the_tell/scripts/generate_solver_sft_v2.py`) and train Stage 1v2 (`the_tell/configs/inkling2-mini-stage1v2-solver-sft.yaml`),
2. Merge Stage 1v2 into `/tmp/stage1v2_merged`,
3. Harvest and score on-policy rollouts into `/tmp/stage2v2_rlvr_grpo_train.jsonl` (`the_tell/scripts/modal_generate_stage2v2_rlvr.py`),
4. Train Stage 2v2 GRPO RLVR (`python -m halo.train --config the_tell/configs/inkling2-mini-stage2v2-rlvr-grpo.yaml --report_to=none`), and
5. Bit-exact rank-stack the Stage 1v2 (`r=8`) and Stage 2v2 (`r=8`) adapters into the final single `r=16` adapter (`the_tell/scripts/stack_halo_lora_adapters.py`).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base model)
- `whitecircle/halo` (training framework and container)

## Limits

- Evaluated on a single domain (5v5 single-round Liar's Dice) and single model (`Inkling-2-Mini`).
- On 750 paired games, Stage 2v2 vs. Stage 1v2 is `+0.8 pp` (`McNemar p = 0.705`; unseen bots `69.3% -> 67.3%`), so the headline gain over untuned Base comes from the combined SFT + RLVR pipeline rather than RLVR alone.
- Head-to-head `--vs-base` completed `148/150` games (seeds `33` and `92` omitted by a 2-hour container timeout).
- Tested additive Pass-2 residual steering showed no bidirectional control (`+0.00 pp` single-layer, `+1.33 pp` 6-layer Block B, `-0.67 pp` fresh split); non-additive, router-level, and direct message-gate interventions remain untested.
- The direct cross-checkpoint Pass-1 sign-inversion contrast (`Stage 2v2 - Stage 1v2 = -14.0 pp`, `p_boot = 0.0006`, `p_perm = 0.0007`) was outside the preregistered Holm family and compares checkpoints differing in RLVR training, adapter rank (`r=16` vs. `r=8`), and checkpoint-fitted steering directions.
- The `V2a` matched-Euclidean-norm legality comparison (`0.0%/0.7%` vs. `99.3%/98.7%`) compares original `9.0M` vs. fresh `9.2M` deals rather than paired arms on `9.2M`.
- Under the shared `4,096`-token cap, untuned Base averages `1,496` tok/move (`~40 min` for 150 games, `36` cut-offs) vs. `248` tok/move (`4.85 min`, `0` cut-offs) for Stage 2v2.

## Acknowledgment

- Rules read and accepted by: @namikazi25, 2026-12-04
