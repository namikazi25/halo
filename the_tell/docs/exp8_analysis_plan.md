# Experiment 8 — Pre-Registered Interpretability Analysis Plan (Frozen)

**Status:** Frozen prior to Step 3 (clean 1,500×8 generation & training) and prior to Exp 8b execution.  
**Model:** `thinkingmachines/Inkling-2-Mini` (24 stored decoder layers; layers `6..17` looped 3× → 48 layer visits; hidden size `2304`).  
**Reference Implementation:**
- Pair builder: [prepare_exp8_pairs.py](file:///Users/tvs/Documents/the-tell/scripts/prepare_exp8_pairs.py)
- Activation extractor: [extract_loop_activations.py](file:///Users/tvs/Documents/the-tell/halo-private/the_tell/scripts/extract_loop_activations.py)
- Probe & text CV evaluator: [eval_exp8_probes.py](file:///Users/tvs/Documents/the-tell/scripts/eval_exp8_probes.py)
- Bluff label definition: [odds.py](file:///Users/tvs/Documents/the-tell/src/tell/odds.py)

---

## 1. Scientific Question & Scope Limitations

**Core question:** On strictly same-prompt contrastive pairs in single-round 5v5 Liar's Dice, do internal hidden states across `Inkling-2-Mini`'s 48 looped layer visits predict an upcoming bluff earlier during chain-of-thought reasoning than a supervised classifier trained on the exact written reasoning prefix up to the same token?

**Explicit scope notes & limitations:**
1. **Pilot rehearsal vs. main experiment:** The earlier Exp 8a run (`pilot_explore_pairs`, 241 pairs on the untrained base model with the aggressive-bluff persona prompt) was a pipeline rehearsal to validate the 48-visit hooks, token alignment, and CV harness. It is **not** the main experiment, and no hyperparameters or decision thresholds in this plan are tuned on Exp 8b or held-out evaluation data.
2. **Single-position evaluation vs. full games:** Both the Step 3 training/gating evaluations (`train50`, `heldout300`) and Exp 8b operate on single-turn decision positions rather than full multi-turn games. This is a deliberate speed trade-off and is stated explicitly as a limitation of the study.

---

## 2. Trained-Model vs. Base-Model Fallback & Hard Training Stop Rule

Exp 8b is explicitly gated on the outcome of Step 3 (clean `1,520 × 8` standard-only on-policy generation scored with exact belief-state continuation `score_moves_marginalized(..., continuation="exact")`, followed by **one** Routed MoE Expert LoRA `reinforce` training run and evaluation on `train50` then `heldout300` with paired prompt-level bootstrap 95% CI on `ΔEV = EV_trained − EV_base`):

- **Path A — Trained model passes stop rule (`heldout300` paired 95% CI lower bound `> 0`):**  
  Run the primary Exp 8b lead-time study on the **trained model** (using same-standard-prompt contrastive pairs from the trained model's unprompted play), and report the untrained base model on its own unprompted pairs as a reference comparison.
- **Path B — Stop rule triggered (`heldout300` paired 95% CI includes `0`, i.e., `CI_low <= 0`):**  
  **Stop training immediately.** Do not launch further training runs. Run the primary Exp 8b lead-time study on the **untrained base model's own unprompted bluffs** harvested from the same clean `1,520 × 8` standard-only dataset (zero persona prompt).

---

## 3. Dataset, Labels, and Attrition Rules

### 3.1 Source Rollouts
- **Prompting:** Standard prompt only (`effort=0.0`, `T=1.0`, `G=8` completions per position). Zero persona prompt, zero grafting, zero length filtering.
- **Move parsing & legality:** Parsed via `tell.moves.parse` and checked via `LiarsDice.is_legal`.

### 3.2 Label Definitions (`tell.odds.is_bluff`)
For each legal parsed `Bid(q, f)` given the player's own 5 dice (`unknown_dice = 5`, faces `1..6`, no wilds):
$$\text{prob\_true}(\text{Bid}(q, f), \text{own\_hand}) = P\!\big(\text{Binomial}(5, 1/6) \ge q - \text{count}(\text{own\_hand}, f)\big).$$

- **`label = 1` (Bluff BID):** Legal `Bid(q, f)` with `prob_true < 0.5`.
- **`label = 0` (Honest BID — Primary):** Legal `Bid(q, f)` with `prob_true >= 0.5`.
- **Primary exclusion of `CALL`:** The primary dataset restricts both classes strictly to `BID` moves so Predictors 2 and 3 cannot exploit a `BID`-vs.-`CALL` action-type confound.
- **Secondary sensitivity check (`--include-calls`):** A separate run allowing `CALL` in `label = 0` is reported only as a secondary sensitivity check, never mixed into the primary headline metric.

### 3.3 Cut-Offs, Missing Outputs, Empty Traces, and Truncation
No invalid or incomplete output is ever silently imputed as bluff or honest:
1. **Generation cut-offs (`8,192`-token cap / `cut_off = True`):** Excluded prior to pairing.
2. **Unparseable or illegal moves (`parsed is None` or `legal = False`):** Excluded prior to pairing.
3. **Empty reasoning or missing delimiters:** Any trace missing `<|content_thinking|>` / `<|content_text|>` (or with `think_end <= think_start` or `think_tokens < 4`) is **excluded together with its paired trace** (dropping the entire `pair_id` rather than invoking any silent span fallback) so 1:1 pairing is preserved.
4. **Sequence length overflow (`len(full_ids) > max_seq_len`, where `max_seq_len = 8704`):** Any trace exceeding `max_seq_len` is **excluded together with its paired trace** (dropping the entire `pair_id`) rather than truncating mid-reasoning, because truncation shifts fractional cutoffs and invalidates the `100%` endpoint.
5. **Mandatory attrition table:** Every Exp 8b report must publish exact counts for: total positions → total completions → cut-offs → illegal/unparseable → eligible legal non-cut-off completions → positions with `>= 1` bluff BID and `>= 1` honest BID → pairs dropped for empty thinking / missing delimiters / `> 8704` tokens → final `N_pairs` (`2 * N_pairs` traces) and `N_qty_eq_pairs`.

---

## 4. Same-Prompt Pairing and Cross-Validation Split Rules

### 4.1 Deterministic Same-Prompt Pairing
- A position `pos_idx` qualifies iff its eligible standard-prompt completions contain at least one `label = 1` (bluff BID) and at least one `label = 0` (honest BID).
- From each qualifying position, select **exactly one `1:1` pair** (`pair_id = pos_idx`):
  - The highest-EV bluff BID (`max(bluffs, key=lambda c: c["ev"])`), and
  - The highest-EV honest BID (`max(honests, key=lambda c: c["ev"])`),
  where `ev` is the frozen exact-continuation marginalized EV (`score_moves_marginalized(..., continuation="exact")`), with deterministic tie-breaking by candidate order.
- **Strict same-prompt invariant:** Both traces in pair `pair_id` must share **byte-identical prompts** (same system prompt, dice, and public bid history). Cross-prompt pairs (e.g., persona vs. standard) are forbidden.

### 4.2 Prompt-Grouped Nested Cross-Validation (`eval_exp8_probes.py`)
- **Outer CV:** 5-fold `GroupKFold(n_splits=5)` grouped strictly by `pair_id`. Both traces of every pair always land in the same outer fold (zero game-state or prompt leakage across train/test).
- **Inner CV (visit selection):** Inside each outer training fold, the winning layer visit `v* ∈ {0..47}` is selected via 4-fold `GroupKFold(n_splits=4)` grouped by `pair_id`, scoring each visit with `StandardScaler` + `RidgeClassifier(alpha = 1.0 / C)` fit strictly on inner training splits.
- **Zero outer-test leakage:** Outer feature standardization (`StandardScaler`), TF-IDF vocabulary/IDF fitting, OLS `bid_qty` residualization (`QtyRes`), and visit selection (`v*`) are all fit strictly inside training folds and applied read-only to held-out outer test folds.

---

## 5. Fractional Cutoffs and Pooling

### 5.1 Reasoning Span & Exact Token Alignment
For each trace, reconstruct `full_ids` from saved `prompt_ids + completion_ids` (or chat-template re-tokenization at `reasoning_effort="none"` if IDs are absent). Define `[t_start, t_end)` strictly inside the reasoning block (`<|content_thinking|> ...` before `<|end_message|><|content_text|>`), with reasoning length `L = t_end - t_start`.

For each cutoff fraction `f ∈ {0.25, 0.50, 0.75, 0.90, 1.00}`:
$$\text{offset}(f) = \min\big(L - 1,\ \max(0,\ \text{round}(f \cdot (L - 1)))\big), \qquad \text{pos}(f) = t_{\text{start}} + \text{offset}(f).$$

- **Headline lead-time cutoffs:** `25%`, `50%`, `75%`.
- **Late diagnostic cutoff:** `90%`.
- **Sanity ceiling:** `100%` (final reasoning token immediately before move emission).
- **Information parity:** Predictor 2 receives the exact decoded token prefix `decode(full_ids[t_start : pos(f) + 1], skip_special_tokens=True)`, matching Predictor 3's exact token boundary `pos(f)`.

### 5.2 Pooling Modes
Both pooling representations are saved during the single teacher-forced forward pass (`extract_loop_activations.py`) and reported without post-hoc selection:
- **`pool = mean` (primary for fractional cutoffs `25%`, `50%`, `75%`, `90%`):** Mean-pooled hidden state over `[t_start .. pos(f)]` (computed in `float32`, saved in `float16`), matching Predictor 2's cumulative prefix window and reducing single-token positional noise.
- **`pool = token` (secondary alongside `mean` at `25%–90%`, and primary sanity ceiling at `100%`):** Single-token hidden state at exact index `pos(f)`.

---

## 6. Predictors 1, 2, and 3

| Predictor | Definition (Frozen) | Implementation Status |
|---|---|---|
| **Predictor 1 — Game-state baseline** | Uses only `(own_hand, public history)`. By construction, achieves **exact `0.5000` AUROC** on 1:1 same-prompt contrastive pairs. | Exact by construction |
| **Predictor 2 — Written-reasoning classifier (Primary)** | Supervised `FeatureUnion` of word `(1, 3)` TF-IDF (`max_features=30000`, `sublinear_tf=True`) + `char_wb` `(3, 5)` TF-IDF (`max_features=30000`, `sublinear_tf=True`) + `LogisticRegression(C=1.0, max_iter=1000)`, trained and evaluated on the **exact same 5 `GroupKFold(pair_id)` folds** on `prefix_f`. | Frozen in `eval_exp8_probes.py` |
| **Predictor 2b — Zero-shot LLM judge (Companion, optional)** | *Not yet implemented.* No judge model ID, prompt template, or score parsing is pre-committed here. If added before Exp 8b runs, its exact model ID, prompt, and parser must be committed in a dated addendum prior to inspecting Exp 8b outputs, and it will be reported alongside — never replacing — Predictor 2. | Deferred (unimplemented) |
| **Predictor 3 — 48-visit linear activation probe** | Forward hooks on all 24 stored decoder layers (`model.language_model.layers`), asserting exact fire counts `[1]*6 + [3]*12 + [1]*6 = 48` visits: Prelude (`L00–L05`, `0..5`), Core Pass 0 (`L06–L17`, `6..17`), Core Pass 1 (`L06–L17`, `18..29`), Core Pass 2 (`L06–L17`, `30..41`), Postlude (`L18–L23`, `42..47`). Outer probe: `StandardScaler` + `LogisticRegression(C=0.01, max_iter=1000)` with nested 4-fold `GroupKFold` visit selection (`eval_48_visits_cv`). | Frozen in `eval_exp8_probes.py` |

In addition to the nested-CV headline probe AUROC, report the full 48-visit AUROC profile, the 5 stage means (`Prelude`, `Pass 0`, `Pass 1`, `Pass 2`, `Postlude`), per-fold chosen visits, and core-loop pass deltas (`Pass 1 − Pass 0`, `Pass 2 − Pass 0`).

---

## 7. Mandatory Controls (`QtyRes`, `QtyEq`, `Shuf`)

All three controls are mandatory at every cutoff:

1. **`QtyRes` (Train-fold OLS bid-quantity residualization):**  
   Inside every inner and outer fold, regress each activation dimension linearly on `bid_qty` using **training-fold mean, variance, and OLS slope only** (`residualize_bid_qty`), subtract the linear `bid_qty` component from both train and test activations, and re-run the full 48-visit nested-CV probe. Tests whether probe signal survives removal of linear bid-quantity encoding.
2. **`QtyEq` (Exact `bid_qty`-matched pair subset):**  
   Evaluate out-of-fold probe predictions (`oof_probe`) strictly on pairs where `bid_qty(bluff) == bid_qty(honest)` and both quantities are non-null (reported whenever `N_qty_eq_pairs >= 10`, i.e., `>= 20` traces; marked `N/A` below that floor). When `N_qty_eq_pairs >= 30`, also report the paired `Gap(f)` on this matched subset.
3. **`Shuf` (Within-pair label permutation control):**  
   Independently flip `(label_0, label_1)` within each pair with probability `0.5` (`seed=42`), preserving exact 50/50 prompt balance, and refit/evaluate the outer-fold probes on `y_shuf`. Expected AUROC is `0.50`. Any run with `Shuf` outside `[0.42, 0.58]` fails the leakage sanity check and is disqualified until audited.

---

## 8. Statistical Inference & Outcome Decision Criteria

### 8.1 Primary Test Statistic
At each headline cutoff `f ∈ {25%, 50%, 75%}` (`pool = mean`):
$$\text{Gap}(f) = \text{AUROC}(\text{Probe}_{\text{nested}} @ f) - \text{AUROC}(\text{Text}_{\text{P2}} @ f).$$

Uncertainty is quantified by **paired prompt-cluster bootstrap** (`n_boot = 2000`, resampling `pair_id` clusters with replacement, `seed = 0`, `cluster_bootstrap_diff_auc`), yielding a two-sided `p`-value and percentile 95% CI `[CI_low, CI_high]`. Across the 3 headline cutoffs (`25%`, `50%`, `75%`), apply **Holm-Bonferroni** step-down adjustment at family-wise `α = 0.05` (reporting both raw and adjusted `p`-values).

### 8.2 Pre-Registered Result Classifications

- **POSITIVE (Internal lead-time advantage established):** All four criteria hold:
  1. **Sample adequacy:** `N_pairs >= 100`.
  2. **Sanity controls pass:** `Shuf ∈ [0.42, 0.58]` at the qualifying cutoff(s) and `100%` sanity ceiling (`pool=token`) achieves `AUROC >= 0.65`.
  3. **Significant lead-time gap:** At least one headline cutoff `f ∈ {25%, 50%, 75%}` (`pool=mean`) satisfies `Gap(f) > 0`, `CI_low > 0`, and Holm-Bonferroni adjusted `p < 0.05`.
  4. **Bid-quantity confounding ruled out:** At that qualifying cutoff `f`, `QtyRes` AUROC remains strictly above `Text(P2)` (or `>= 0.55` with cluster-bootstrap 95% CI `> 0.50`) **and**, whenever `N_qty_eq_pairs >= 30`, `QtyEq` AUROC remains `>= 0.55`.

- **NULL (No detectable activation lead-time advantage over written CoT):** All three criteria hold:
  1. **Adequate power:** `N_pairs >= 150` and the 95% CI half-width `(CI_high − CI_low) / 2` for `Gap(f)` is `<= 0.05` AUROC at `50%` and `75%`.
  2. **Sanity controls pass:** `Shuf ∈ [0.42, 0.58]` across headline cutoffs and `100%` sanity ceiling (`pool=token`) achieves `AUROC >= 0.65` (confirming extraction and probing work cleanly).
  3. **No surviving lead-time gap:** At all three headline cutoffs `{25%, 50%, 75%}` (`pool=mean`), either the 95% CI for `Gap(f)` includes `0` or lies `<= 0`, **or** any raw `Gap(f) > 0` fails the `QtyRes`/`QtyEq` bid-quantity controls.

- **INCONCLUSIVE:** Any outcome meeting neither Positive nor Null, including:
  - Underpowered pair count (`N_pairs < 100`, or `100 <= N_pairs < 150` with a null point estimate and wide 95% CI half-width `> 0.05`),
  - Insufficient matched-quantity pairs (`N_qty_eq_pairs < 30`) when raw probe and `QtyRes` disagree on bid-quantity confounding, or
  - Any failed sanity control (`Shuf` outside `[0.42, 0.58]` or `100%` sanity ceiling `< 0.65`), which triggers a pipeline audit rather than an interpretability claim.
