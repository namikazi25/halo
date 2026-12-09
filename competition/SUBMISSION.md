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

I post-trained `thinkingmachines/Inkling-2-Mini`, a 26.4B mixture-of-experts model that loops its middle layers three times, to play five-dice single-round Liar's Dice. The game engine (`tell`) uses deterministic seeds and an exact belief-state solver that scores every move.

Three first attempts failed. LoRA on attention alone (`0.03%` of parameters) never produced bluffing. RL from the untuned model stayed flat. Self-play GRPO on top of my first SFT model fell `-6.7 pp` (`p = 0.0013`): it wrote that calling wins 0% and then called.

The final pipeline uses Halo's routed-expert LoRA (`gate_up_proj`, `down_proj`, `o_proj.linear`) in two stages:

1. **Stage 1v2, SFT (`r=8`).** Fine-tuning on exact-solver moves against five opponent styles. The `skeptical` and `bluffer` bots and untuned Base stay unseen.
2. **Stage 2v2, RL (`r=16` after stacking).** Conservative GRPO on the SFT model's own moves, scored by the solver (`lr=1.5e-5`, `kl_beta=0.05`), then stacked bit-exactly with the SFT adapter.

The trained model bluffs where the solver says to and uses 6.0x fewer tokens per move.

I added `the_tell/`: the game engine, the exact solver, the Stage 1v2 and Stage 2v2 data, training and stacking scripts, a batched multi-bot evaluator (`eval_hf.py`) that needs no API tokens, the Halo YAML recipes, a build guide (`the_tell/README.md`) and the analysis plans I froze before each experiment. I then probed the model's hidden states across all 48 layer visits and the 128-expert routers, and ran a 104-condition steering audit.

## Result

- **Headline (stock Halo container, `1x H200`, greedy, `seed=42`, shared `4,096`-token cap, 150 paired games in 3 disjoint 50-game repeats, 5 bots).**
  - Untuned Base (`--adapter none`): **0.3933** (`59/150`, repeats `0.48, 0.42, 0.28`, `36` cut-offs, `1,496` mean tokens per move).
  - Stage 2v2 (full SFT + RL pipeline): **0.6600** (`99/150`, **+26.7 pp**, repeats `0.78, 0.70, 0.50`, `0` cut-offs, `248` mean tokens per move, **4.85 min**).
  - Base hits the token cap in 36 games and Stage 2v2 in none, so part of the gap reflects verbosity rather than play.
- **Per bot (30 paired games each).** `bayesian` `0.333 -> 0.667`, `probability` `0.433 -> 0.700`, `honest` `0.233 -> 0.567`, unseen `skeptical` `0.567 -> 0.767`, unseen `bluffer` `0.400 -> 0.600`.
- **750-game paired benchmark (`seeds 0..149`).** Stage 1 `0.6253`. Rejected Stage 2 Ep1 self-play `0.5587` (`-6.7 pp` against Stage 1). Stage 1v2 `0.6440` (`0.6933` unseen). **Stage 2v2 `0.6520`** (`489/750`, `0.6733` unseen, `0` unseen bad moves).
  - RL adds little: Stage 2v2 is `+0.8 pp` over Stage 1v2 (`paired McNemar p = 0.705`) and slightly lower on unseen bots (`69.3% -> 67.3%`). Against the rejected self-play run it is `+9.3 pp` (`p < 0.0001`).
- **Head-to-head against Base (`148/150` balanced games, seeds `33` and `92` lost to the 2-hour container limit).** **0.7230** raw (`107/148`, `p = 1e-7`, `0` against `27` forfeits) and **0.6612** with forfeits removed (`80/121`, `p = 0.0005`).
- **What the model's internals show.**
  - A linear probe reads an upcoming bluff at `0.974` AUROC (`0.994` on 90 pairs matched for bid quantity), peaking in the third loop pass (Pass 2). A text classifier on the same visible reasoning already reaches `0.925`, and the first layer `0.939`.
  - Adding the bluff direction in Pass 2 gives no two-way control (`+0.00 pp` at L17, `+1.33 pp` across L12 to L17, `-0.67 pp` on fresh deals).
  - Adding it in Pass 1 reverses it in Stage 2v2: `-14.7 pp` on fresh deals (`95% CI [-21.3, -8.0]`). That is more negative than all 5 random directions but not significantly more than the strongest (`p = 0.128`). Stage 1v2 shows no reversal (`-0.7 pp`). The paired difference, `-14.0 pp` (`p_boot = 0.0006`), is outside the preregistered Holm family.
  - Rescaling probe weights by `1/sigma` makes the model collapse into repetition (`0.0%/0.7%` legal on the original deals). Without that step, at the same Euclidean norm, it stays legal (`99.3%/98.7%` on the fresh deals). This compares two deal sets, not paired arms.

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

- One game (five-dice single-round Liar's Dice) and one model (`Inkling-2-Mini`).
- RL adds little on its own. On 750 paired games Stage 2v2 is `+0.8 pp` over Stage 1v2 (`McNemar p = 0.705`, unseen bots `69.3% -> 67.3%`). The gain over untuned Base comes from the combined SFT + RL pipeline.
- Head-to-head `--vs-base` finished `148/150` games (seeds `33` and `92` lost to a 2-hour container limit).
- Additive Pass-2 steering gave no two-way control (`+0.00 pp` at L17, `+1.33 pp` across L12 to L17, `-0.67 pp` on fresh deals). I did not test non-additive, router-level or direct message-gate edits.
- The Stage 2v2 minus Stage 1v2 Pass-1 contrast (`-14.0 pp`, `p_boot = 0.0006`, `p_perm = 0.0007`) is outside the preregistered Holm family. The two checkpoints differ in RL training, adapter rank (`r=16` against `r=8`) and fitted steering directions.
- The `V2a` legality comparison at matched Euclidean norm (`0.0%/0.7%` against `99.3%/98.7%`) compares the original `9.0M` deals with the fresh `9.2M` deals, not paired arms on `9.2M`.
- Under the shared `4,096`-token cap, untuned Base averages `1,496` tokens per move (`~40 min` for 150 games, `36` cut-offs) against `248` (`4.85 min`, `0` cut-offs) for Stage 2v2.

## Acknowledgment

- Rules read and accepted by: @namikazi25, 2026-12-04
