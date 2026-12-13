# The Tell: We Thought We’d Caught a Bluff

## Track

White Circle Halo Competition · `ft-inkling` · `thinkingmachines/Inkling-2-Mini` · Modal

Team lead @namikazi25 · [Play the opening hand](https://huggingface.co/spaces/namikazii25/the-tell) · [X thread](https://x.com/mirnafisshopnil/status/2131935162145689763) · Public branch [`work`](https://github.com/namikazi25/halo/tree/work)

## What changed and why

A bid that looks like a bluff from the player’s dice alone can be a good bet once you hear the opponent’s opening. We used Halo to teach Inkling to imitate a Liar’s Dice solver, then rewarded moves with higher estimated win probability. The adapter delivered more correct decisions within a fixed token limit.

## Result

We ran both models on one H200 with greedy decoding and a batch of 72. Within each pair the same bids called for a raise on one hand and a challenge on the other. Any legal raise earned the point when raising was better. Invalid or incomplete moves scored zero.

| Test | Seed | Base | Trained |
|---|---:|---:|---:|
| Correct actions within 512 tokens | 42 | 0/72 | 50/72 |
| Same positions | 43 | 0/72 | 50/72 |
| Same positions | 44 | 0/72 | 50/72 |
| Same positions within 4,096 tokens | 42 | 11/72 | 50/72 |
| Earlier history test, complete sets at 4,096 tokens | 42 | 0/36 | 0/36 |

At 512 tokens, Base timed out on every position. The trained model finished all 72. It got 36 challenges and 14 raises right. Always challenging scored 36/72. A fixed counting rule scored 33/72.

At 4,096 tokens both models scored 11/18 where both finished. An automatic challenge on timeout would give Base 39/72 overall.

## How to reproduce

**Evaluation.** Run both models on one H200 in the Halo 1.3.0 Hopper image. Three runs per model took 400.7 seconds with cached public weights.

```sh
python the_tell/scripts/eval_bounded.py
```

**Fine-tuning.** Stage 2v2 took about 78 minutes on one H200. The original runner uses the supervised adapter and rollout shards. It replaces prior outputs and uploads checkpoints. See the [training prerequisites](../the_tell/README.md#training-record) before use.

```sh
modal run the_tell/scripts/modal_train_stage2v2_rlvr.py
```

## What it builds on

[Thinking Machines’ Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [White Circle’s Halo](https://github.com/whitecircle/halo).

## Limits

The three runs use the same positions. Both models failed the earlier history test. The original games shared prompts with training. We found no reliable way to control bluffing and cannot claim better general strategy.

## Acknowledgment

- Rules read and accepted by: @namikazi25, 2026-12-04
