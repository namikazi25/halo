# The Tell: We Thought We’d Caught a Bluff

[Play the investigation](https://huggingface.co/spaces/namikazii25/the-tell) · [Competition summary](../competition/SUBMISSION.md) · [Manifest](../competition/submission.yaml) · [Final adapter](https://huggingface.co/namikazii25/inkling2-mini-the-tell-stage2v2-rlvr)

**The result depends on the task.** On 72 balanced positions, Inkling-2-Mini with the Stage 2v2 adapter returned the better action type within 512 tokens 50 times. Untuned Inkling returned no complete answer. On a separate test that required adapting to a change in an earlier bid, neither model got all four decisions right in any of 36 sets.

At 4,096 tokens on the same 72 positions, Base got 11 right and the trained model got 50. Both got 11 right on the 18 they finished together. The trained model got 39 right on the other 54. This comparison does not identify how Base would have performed with unlimited time. Giving Base an automatic challenge on failure raises its score to 39. The trained model still leads by 11 decisions.

## What looked like a bluff

Inkling held 1, 1, 3, 4 and 5. It raised “two fives” to “three fives”. The [hand-only rule](tell/odds.py) flagged that raise because five random hidden dice have a 19.6% chance of supplying the missing fives. Given the opening bid and our five opponent policies, the estimate rose to 86.1%. The hidden hand actually contained two fives.

When we changed the model’s internal activity, it challenged instead. The solver valued that move at a 1.7% chance of winning. This [example from match 9](results/archive/opening.json) was selected after analysis. The odds describe the solver’s assumptions. They cannot tell us what Inkling believed. Recompute the odds and score the recorded moves on CPU with Python and NumPy from the repository root.

```sh
python the_tell/scripts/check_opening.py
```

We could predict the hand-only label on 209 selected pairs of bids (0.974 AUROC versus 0.924 for text at 75% of the recorded reasoning). Finding that point required knowing the final length. We excluded challenges. The experiment does not demonstrate a live warning before a decision.

In a separate steering test on 75 pairs, we measured how the change in challenge rate differed when the best raise had low or high probability from the player’s dice alone. Adjusting the intervention strengths reduced the gap from 42.7 to 6.7 percentage points (95% interval −10.7 to +24.0). Sixteen of 19 random directions matched or exceeded the adjusted magnitude. Only 10 passed the calibration check, below the required 15. This comparison is exploratory.

## Did the earlier bid matter?

We changed one earlier bid while keeping the hand and final bid fixed. The trained player challenged 133 times in 144 positions. It got 74 decisions right. Always challenging scored 72. A counting rule selected after seeing solver answers scored 137 and solved 29 of 36 complete sets. We kept the failed history result and designed a separate test of how many useful decisions each player could deliver under a token limit.

## Reproduce the bounded evaluation

Run from the checkout root on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Use the checkout's Halo code. Both commands use the same pinned public model and adapter. Each command downloads any missing weights. Neither requires sign-in or installation. Outputs go to a new temporary directory outside the checkout.

Run the first command for one comparison at seed 42. Run the second to reproduce the full three measurements.

```sh
python the_tell/scripts/eval_pair.py --seed 42
python the_tell/scripts/eval_bounded.py
```

With weights in the cache, [one comparison](results/bounded/paired_check.json) took 2 minutes 40 seconds. A [clean repeat](results/bounded/rehearsal.json) of all three measurements took 7 minutes 37 seconds. The final moves and generated token sequences matched the first evaluation exactly. Both tests used a clean export with the evaluation scripts and unmodified Halo code. The original upstream checkout alone does not include these scripts.

The trained player got all 36 challenge cases right and 14 of 36 raise cases right. Always challenging scored 36/72 and the fixed counting rule scored 33/72. Resampling whole pairs gave a 95% interval of +11.1 to +27.8 percentage points over always challenging and +13.9 to +34.7 over counting. These intervals describe variation across the selected pairs.

The [protocol](results/bounded/protocol.md) specifies the 72 inputs, two rules, timing limit, scoring and comparisons. Three greedy generation calls per model use seeds 42, 43 and 44. Repetition checks reproducibility. Sample size is 36 pairs. Each pair contains the same four public bids with two different hands. The solver favours a challenge for one hand and a raise for the other. Invalid and incomplete answers score zero. The score does not require an optimal choice of bid within the raise category.

## Other checks

The longer diagnostic uses the same 72 prompts once at 4,096 tokens. The history command runs the original separate 144-position test at 4,096 tokens. It needs a new output directory. These commands generate model replies and take longer.

```sh
python the_tell/scripts/eval_bounded.py --long
python the_tell/scripts/eval_history.py --out /tmp/tell-history-$$
```

Use the following commands to check published moves and aggregate scores without loading weights. They run with Python and NumPy. The last command also needs the public training files. Use `--source-dir PATH` to supply the pinned dataset snapshot locally. The checks cannot recover private generated reasoning or independently retrain the model.

```sh
python the_tell/scripts/eval_bounded.py --verify
python the_tell/scripts/eval_bounded.py --verify --long
python the_tell/scripts/check_history.py
python the_tell/scripts/check_shortcuts.py
python the_tell/scripts/check_steering.py
python the_tell/scripts/check_sources.py
```

## Evidence

* [Original game audit](results/archive/overlap.json). The earlier 39.3% and 66.0% win rates include training prompts in 121 of the trained player's 150 games. These are historical results only.
* [Training comparisons](results/archive/training.json). The final adapter won six more games than its supervised parent in 750 paired games. Resampling whole seeds gives an interval from −2.40 to +4.13 percentage points for the difference.
* [Four-decision sets](results/history/summary.json). This test had no complete-set successes and no sets with all eight replies legal. The later time-budget test does not replace this result.
* [Archived prediction check](results/archive/archived_probe_audit.json) and [steering contrasts](results/steering/analysis.json). Prediction on selected bid pairs did not establish intent or a control specific to low-probability bids. The earlier plans in `the_tell/docs/` record hypotheses. The [steering methods](results/steering/plan.txt) explain the later checks.
* [Bounded results](results/bounded/512/summary.json) and [longer diagnostic](results/bounded/4096/summary.json). The comparisons use exactly the same inputs for the two models.

## Training record

Evaluation uses the published weights. Training is a separate, paid operation. The original jobs used one Modal workspace, volumes `the-tell-hf-cache` and `the-tell-onpolicy`, and a secret named `the-tell-hf`. The training jobs replace outputs with matching names and upload checkpoints to the original Hugging Face account. Use isolated volumes and change the upload destinations before any independent retraining. The commands below document the sequence. Local source paths are now relative to this checkout.

1. Generate 8,000 examples from the solver. Run from the checkout root.

   ```sh
   python the_tell/scripts/generate_solver_sft_v2.py --out-dir ./data/stage1v2_sft
   ```

2. Train a rank-8 adapter by supervised fine-tuning. The runner uses `the_tell/configs/inkling2-mini-stage1v2-solver-sft.yaml`.

   ```sh
   modal run the_tell/scripts/modal_train_stage1v2_sft.py
   ```

3. Generate ten shards of 100 positions each. Sample eight replies per position from the supervised adapter. Score them with the solver.

   ```sh
   modal run the_tell/scripts/modal_generate_stage2v2_rlvr.py --start-shard 0 --num-shards 10
   ```

4. Prepare the offline GRPO data, merge the supervised adapter into the base model and train a second rank-8 adapter. The runner uses `the_tell/configs/inkling2-mini-stage2v2-rlvr-grpo.yaml`. It stacks the two adapters into the published rank-16 adapter.

   ```sh
   modal run the_tell/scripts/modal_train_stage2v2_rlvr.py
   ```

The stacking script takes `--adapter1`, `--adapter2` and `--out`. The [training archive](https://huggingface.co/datasets/namikazii25/the-tell-stage1v2-stage2v2-datasets/tree/adde041b87af8967ba72dbdb4e3ae524ed1858ff) contains the original inputs and generated records.
