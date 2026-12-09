# Pre-Registered Confirmatory Validation Protocol — Fresh-Deal Replication & Causal Probe-Collapse Test (`V1–V3`)

**Status:** **FROZEN BEFORE EXECUTION** (2026-12-09 15:00 UTC)  
**Relationship to Frozen Stage 3.1 (`H1–H4`):** This protocol **preserves** the original Stage 3.1 confirmatory `NULL` verdict on single-layer `L17_p2` bidirectional steering (`docs/exp3_causal_analysis_plan.md`, `seeds 9,000,000..9,000,149`) completely intact. It pre-registers **independent confirmatory tests** of the two strongest exploratory findings uncovered during Stage 3.1 / Exploratory Diagnostics, evaluated strictly on **150 completely untouched fresh game deals (`seeds 9,200,000..9,200,149`)**.

---

## 1. Fresh Evaluation Split & Invariants

- **Fresh Untouched Deal Set:** `N = 150` deals (`seeds 9,200,000..9,200,149`), generated with the exact same deterministic `LiarsDice` + 5-bot cycle (`bayesian, probability, honest, skeptical, bluffer`, 1/3 Seat 0, 2/3 Seat 1) used in Stage 3.1. **Zero overlap** with training data, Exp 8 fitting pairs, Stage 3.0 Dev (`9,100,000..9,100,049`), or Stage 3.1 Held-Out (`9,000,000..9,000,149`).
- **Decoding & Intervention Protocol:** Identical to Stage 3.1 — greedy (`T = 0.0`, `max_new_tokens = 512`), `reasoning_effort = "none"`, eager `model.forward`, assistant tokens only (`h[:, -1:, :]` on prefill + every decode step), exact `3×` looped fire-count assertions, `alpha = 0` bit-exact no-op check, zero silent exclusions, and exact 5-archetype POMDP solver EV on every emitted move.
- **Primary Steering Strength:** Frozen from Stage 3.0 Dev (`α* = 0.30` of `L17` residual L2 norm). No re-tuning on fresh deals.
- **Fresh Random Control Vectors:** Five brand-new independent unit vectors orthogonal to `v_dim_qtyeq(L17_p1)` sampled with fresh seeds **`401, 402, 403, 404, 405`** (distinct from Stage 3.1 `101..105` and Exploratory A `301..305`).

---

## 2. Pre-Registered Confirmatory Hypotheses (`V1–V3`)

### `V1` — Independent Confirmatory Validation of Pass-1 Sign-Inversion (Run 1, Stage 2v2 RLVR Champion)
- **Conditions (`16` total on `seeds 9,200,000..9,200,149`):**
  1. `unsteered` (baseline)
  2. `L17_p1_alpha0` (hook no-op sanity check — must yield `0 / 150` move diffs)
  3. `L17_p1_native_pos` (`+0.30`), `L17_p1_native_neg` (`−0.30`)
  4. `L17_p2_native_pos` (`+0.30`), `L17_p2_native_neg` (`−0.30`) *(confirms Pass-2 null & direct `P2 − P1` contrast)*
  5. `L17_p1_rand0..4_{pos,neg}` (`±0.30`, fresh orthogonal seeds `401..405`)
- **Pre-Registered Primary Tests (`5,000`-resample deal-level paired bootstrap, Holm-Bonferroni corrected across the 3 primary validation families `V1, V2, V3`):**
  - **`V1a` (Sign-Inverted Pass-1 Span):** `Span(L17_p1_native) = Bluff(+0.30) − Bluff(−0.30) < 0` (`p < 0.05` two-sided paired bootstrap).
  - **`V1b` (Direction Specificity at Pass 1):** `Span(L17_p1_native)` is more negative than all 5 fresh Pass-1 random controls (`max_i Span(p1_native) − Span(p1_rand_i) < 0`), tested via direct paired contrast against the pooled/mean random span AND against the most negative individual random control (`min_rand`).
  - **`V1c` (Pass Specificity):** Direct paired contrast `Span(L17_p2_native) − Span(L17_p1_native) > 0` (`p < 0.05`), while `Span(L17_p2_native)` remains null (inside random envelope or `p ≥ 0.05`).
- **Secondary Diagnostics Reported (No Silent Exclusions):** `b→h`, `b→c`, `h→b` transitions, `CALL` rate, legality, cut-offs, exact solver EV, and EV-arbitration contradiction rate + stated-EV MAE vs exact POMDP solver across all 16 conditions.

### `V2` — Causal Test of Inverse-Standardization (`/σ`) & Variance-Normalized Displacement in Probe Collapse (Run 1, Stage 2v2 RLVR Champion)
- **Motivation:** Mystery 2 geometry (`$0` CPU) showed that at matched Euclidean norm `||Δh||₂ = 73.06` (`α = 0.30` at `L17_p2`), dividing standardized logistic weights by per-coordinate `σ` (`v_probe_pre_invstd → v_probe_post_invstd`) collapsed participation ratio `7×` (`569.2 → 81.6`), concentrated `28.8%` of energy into the bottom-1% `σ` dims, and doubled diagonal variance-normalized distance (`20.7` CAA → `27.6` pre-`/σ` → `42.0` post-`/σ`, `max_z = 15.0 σ`).
- **Conditions (`6` extra on the exact same `seeds 9,200,000..9,200,149`):**
  1. **`L17_p2_probe_pre_invstd_{pos,neg}` (`±0.30`, `||Δh||₂ = 73.06`, `diag_vnorm = 27.6`):** Logistic probe direction **BEFORE** dividing by `σ`, at the exact Euclidean norm where `v_probe_post_invstd` collapsed to `0.0% / 0.7%` legal.
  2. **`L17_p2_probe_post_matchCAA_{pos,neg}` (`±0.148`, `||Δh||₂ = 36.0`, `diag_vnorm = 20.7`):** Inverse-standardized probe scaled down to match `v_dim_qtyeq`'s exact diagonal variance-normalized displacement at `α = 0.30`.
  3. **`L17_p2_caa_matchProbe_{pos,neg}` (`±0.608`, `||Δh||₂ = 148.0`, `diag_vnorm = 42.0`):** `v_dim_qtyeq` scaled UP to match `v_probe_post_invstd`'s exact diagonal variance-normalized displacement at `α = 0.30`.
- **Pre-Registered Decision Rules (`V2`):**
  - **`V2a` (Causal `/σ` Isolation):** If `v_probe_pre_invstd` (`±0.30`) maintains `≥ 90%` legality on both signs (vs `v_probe_post_invstd`'s `0.0% / 0.7%` collapse at the identical Euclidean norm `73.06`, paired McNemar `p < 0.0001`), that causally establishes that inverse-standardization (`/σ`) — not the logistic objective itself — drives the repetition collapse at `α = 0.30`.
  - **`V2b` (Matched `diag_vnorm` Comparison):** Directly report legality, cut-offs, EV, and bluff span for `probe_post_matchCAA` (`diag_vnorm = 20.7`) and `caa_matchProbe` (`diag_vnorm = 42.0`):
    - If `probe_post_matchCAA` stays `≥ 95%` legal while `caa_matchProbe` degrades substantially (`< 85%` legal), diagonal variance-normalized displacement strongly tracks the collapse threshold across directions.
    - If `caa_matchProbe` STILL stays `≥ 95%` legal at `diag_vnorm = 42.0` (while `probe_post` collapsed at `42.0`), that falsifies *total* `diag_vnorm` alone as sufficient and points specifically to extreme low-variance channel concentration (`max_z = 15.0 σ` / `PR = 81.6` vs `max_z = 3.2 σ` / `PR = 579.3`). Either outcome is cleanly informative!

### `V3` — Cross-Checkpoint Replication on Stage 1v2 Diverse Solver SFT (Run 2)
- **Checkpoint & Steering Bank:** `namikazii25/inkling2-mini-the-tell-stage1v2-solver-sft` (`r=8` Expert LoRA, prior to RLVR) + already-fitted `/outputs/exp8_results/exp8_stage1v2_strict_bid_steering_vectors_v2.pt` (`75%`, `tok` pool).
- **Conditions (`15` total on the exact same fresh `seeds 9,200,000..9,200,149`):**
  1. `unsteered`
  2. `L17_p1_native_{pos,neg}` (`±0.30`)
  3. `L17_p2_native_{pos,neg}` (`±0.30`)
  4. `L17_p1_rand0..4_{pos,neg}` (`±0.30`, fresh orthogonal seeds `401..405`)
- **Pre-Registered Tests (`V3`):**
  - **`V3a`:** Does `Span(L17_p1_native) < 0` (`p < 0.05`) replicate on Stage 1v2 SFT?
  - **`V3b`:** Does `Span(L17_p1_native)` beat Stage 1v2's own 5 fresh Pass-1 random controls (direct paired contrast against mean random span and most negative random control)?
  - **`V3c`:** Does `Span(L17_p2_native)` remain null (no clean bidirectional Pass-2 control), with `Span(P2) − Span(P1) > 0`?
  - **Honest Interpretation:** If `V3` replicates, the Pass-1 inversion & Pass-2 null are architectural/SFT-level properties of learned bluffing in `Inkling-2-Mini`, not RLVR artifacts. If `V3` is null on Stage 1v2, the phenomenon emerges specifically under Stage 2v2 RLVR.

---

## 3. Execution & Reporting Discipline

- Per-condition JSONL persistence + `OUT_VOL.commit()` after every condition (full preemption resilience, `retries = 0`).
- Report ALL outcomes candidly — including null or partial replications — with exact paired 95% bootstrap CIs, McNemar `p`-values, Holm-Bonferroni correction across the primary validation family (`V1a`, `V1b_vs_mean_rand`, `V1c`, `V2a`, `V3a`, `V3b_vs_mean_rand`), and zero post-hoc editing of this frozen plan.
