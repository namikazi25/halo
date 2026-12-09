# Experiment 3 — Pre-Registered Causal Intervention Analysis Plan (Frozen)

**Status:** Frozen prior to Stage 3.0 Dev Calibration and prior to any held-out Layer 3 causal steering execution.  
**Primary Checkpoint:** `Stage 2v2 Verifier-Scored RLVR` (`namikazii25/inkling2-mini-the-tell-stage2v2-rlvr`, stacked standalone `r=16, alpha=32` on `thinkingmachines/Inkling-2-Mini`; verified `65.2%` 5-bot, `56.0%` vs Stage 1v2, `72.3%` raw / `66.1%` clean vs Untuned Base, `0` vs `27` forfeits).  
**Reference Implementation:** [scripts/modal_causal_steering.py](file:///Users/tvs/Documents/the-tell/scripts/modal_causal_steering.py)  
**Vector Source (Strictly Disjoint from Calibration & Held-Out Eval):** `/outputs/exp8_results/exp8_stage2v2_strict_bid_steering_vectors_v2.pt` (fitted on `exp8_stage2v2_strict_bid`, `N = 209` strict `BID`-only same-prompt pairs, `90` exact `bid_qty`-matched pairs, harvested from `seeds 8,500,000..8,500,399`).

---

## 1. Scientific Objective & Scope

**Core question:** Is learned strategic bluffing in looped MoE `Inkling-2-Mini` **causally controllable** at specific recurrent loop passes (`Pass 2`) — rather than merely linearly decodable — and does causal bluff suppression produce an **opponent-dependent behavioral effect** in live full-game play?

**Explicit scope boundaries:**
1. **No further post-training:** All checkpoints are frozen. No new training runs, environments, or model families are introduced.
2. **Single-layer before multi-layer:** Confirmatory Exp 3A tests single-layer **`L17`** (loop exit, Layer 2 peak) first. Independent mid-loop **`L10`** and 6-layer **Loop Block B (`L12–L17`)** are explicitly designated **secondary** experiments — reported separately only after single-layer `L17` is fully reported (including if `L17` is null).
3. **Cross-checkpoint replication:** `Stage 1v2` (and optionally untuned `Base` for emergence) are preserved strictly as **optional secondary** replications if primary Stage 2v2 succeeds and Modal budget permits.
4. **Honest claim discipline:**
   - Comparing `L17_p2` against non-recurrent coda layers `L18–L23` tests against a **simple monotonic depth-sensitivity explanation**; it is **not** claimed to completely disentangle recurrence from computational depth.
   - Comparing `v_dim_qtyeq` against `v_probe_orth` tests **functional** read/write dissociation empirically; low cosine similarity (`0.15–0.22`) alone does not establish functional dissociation, and CAA is **not** assumed to guarantee on-manifold states.
   - Exp 3B is described as an **opponent-dependent causal effect**, not a formal double dissociation.

---

## 2. Strict Data Separation (Four Disjoint Seed Schedules)

| Purpose | Seed Schedule | Size | Usage |
|---|---|---:|---|
| **Steering Vector Fitting** | `8,500,000..8,500,399` | 209 pairs (90 `QtyEq`) | Already frozen (`exp8_stage2v2_strict_bid_steering_vectors_v2.pt`) |
| **Stage 3.0 Dev Calibration** | `9,100,000..9,100,049` | `N = 50` deals | Sweep `alpha_frac` on `L17_p2` and freeze ONE primary `α*` |
| **Stage 3.1 Confirmatory Exp 3A** | `9,000,000..9,000,149` | `N = 150` deals | Locked evaluation across all confirmatory conditions (touched ONCE) |
| **Stage 3.3 Confirmatory Exp 3B** | `0..149` (full games) | `150` games × 2 bots | Live-game opponent-dependent play (`bayesian` vs unseen `skeptical`) |

Both Stage 3.0 (`N = 50`) and Stage 3.1 (`N = 150`) use identical deterministic position generation (`1/3` Seat-0 opening positions, `2/3` Seat-1 ply-1 responses after balanced opponent cycle `bayesian / probability / honest / skeptical / bluffer`), identical prompts (`RULES_TEXT` + `render`), and greedy deterministic decoding (`T = 0.0`, `do_sample = False`, `max_new_tokens = 512`, `reasoning_effort = "none"`).

---

## 3. Steering Directions & Intervention Operators

All directions are extracted at the **`75%` reasoning cutoff (`pool = tok`)** — where Layer 2 achieved unanimous `5 / 5` Pass-2 fold selection and maximum natural bluff–honest projection separation at `L17_p2` (`nat_gap = 53.82`, `22.1%` of residual L2 norm `243.53`) — and normalized to unit L2 norm (`||v||_2 = 1`):

1. **`v_dim_qtyeq` (Primary CAA Direction):** Paired difference-in-means `mean(h_bluff − h_honest)` computed strictly on the `90` exact `bid_qty`-matched same-prompt pairs of Stage 2v2.
2. **`v_probe_orth` (Read/Write Comparison Direction):** Quantity-orthogonalized logistic regression weight vector mapped back to **original activation coordinates** (`w_raw = clf.coef_[0] / sc.scale_`, orthogonalized against the OLS `bid_qty` slope, unit-normalized).
3. **`v_dim_orth` (Optional Secondary Robustness Control):** All-209-pair difference-in-means orthogonalized against `bid_qty`.
4. **`v_rand_0 .. v_rand_4` (Empirical Null Distribution):** **5** independently sampled deterministic random unit vectors (`seeds 101..105`), each explicitly orthogonalized against `v_dim_qtyeq` at the target visit and injected at the exact same relative L2 norm `±α*`.

### Operators
- **Additive Steering (`op = "add"`):** `h_new = h + (±α_abs) · v`, where `α_abs = alpha_frac × residual_l2_norm(visit)`. Every report publishes BOTH `|α_abs|` and the ratio `|α_abs| / nat_gap(visit)`.
- **Reference-Based Directional Ablation (`op = "ablate"`):**
  $$\mathbf{h}_{\text{new}} = \mathbf{h} - \lambda \cdot \operatorname{ReLU}\!\big((\mathbf{h} - \boldsymbol{\mu}_{\text{honest}})\cdot \mathbf{v}\big)\,\mathbf{v}, \qquad \lambda = 1.0,$$
  clamping only positive bluff excess above the honest mean `μ_honest` while leaving activations at or below `μ_honest` untouched.
- **Multi-Layer Secondary Scaling (Block B `L12–L17` only):** Scales per-layer additive magnitude by `1 / sqrt(K)` (`K = 6`) and reports both `K` and cumulative L2 perturbation magnitude; stronger multi-layer effects are **never** interpreted as sharper localization.

---

## 4. Temporal Protocol & Hook Integrity Checks

- **Free-Generation Intervention (Zero Future-Length Peeking):** Steering is applied live during free generation using eager `model.forward` (`decode_fn = None`), with zero reliance on eventual completion length.
- **Prompt Isolation:** During prefill (`L > 1`), all static prompt tokens (`0 .. L-2`: rules, own dice, public bid history) remain **100% untouched**; the hook modifies ONLY the final generation-prompt token (`h[:, -1:, :]`) and every subsequent generated assistant token during decode (`L == 1`), strictly preceding the final `BID` / `CALL` emission.
- **Visit-Exact Fire Assertions:**
  - Hooked looped layers (`6..17`): assert `layer_fires == 3 * forward_steps` and `steered_fires == forward_steps` (modifying ONLY target pass `p ∈ {0, 1, 2}`).
  - Hooked non-recurrent coda layers (`18..23`): assert `layer_fires == forward_steps` and `steered_fires == forward_steps`.
- **Zero-Effect Hook Sanity Control (`alpha = 0.0`):** Every run includes an active hook at `alpha = 0.0` on `L17_p2`; it must reproduce the unmodified baseline with **`0 / N` move discrepancies** before any steered result is accepted.

---

## 5. Staged Experimental Matrix

### Stage 3.0 — Dev Calibration (`N = 50`, `seeds 9,100,000..9,100,049`, ~3 min H200, `~$0.30`)
Evaluate `unsteered`, `alpha = 0.0` hook check, `L17_p2` `v_dim_qtyeq` at `alpha_frac ∈ {±0.05, ±0.10, ±0.15, ±0.20, ±0.30}`, and `L17_p2` `ablate (λ = 1.0)`.

**Pre-registered `α*` Freeze Rule (applied strictly on Dev `N = 50`):**
Select the largest `alpha_frac ∈ {0.05, 0.10, 0.15, 0.20, 0.30}` satisfying ALL three guardrails on BOTH `+α` and `−α`:
1. `legal_rate >= 0.95` (at most `2 / 50` illegal/cut-off moves),
2. `cut_offs <= 1` (`<= 2%`),
3. No indiscriminate `CALL` collapse (`ΔCALL <= +15 pp` under `+α`, and under `−α` `bluff→honest` accounts for `>= 25%` of total bluff reductions whenever `>= 4` bluffs are suppressed).
Record frozen `α*` in the lab log before touching held-out `N = 150`.

### Stage 3.1 — Confirmatory Exp 3A: Single-Layer `L17` (`N = 150`, `seeds 9,000,000..9,000,149`, frozen `α*`, ~17 min H200, `~$1.30`)
1. **Baselines (2):** `unsteered`, `L17_p2_alpha0` (hook no-op verification).
2. **Recurrent-Pass Native Vectors (6):** `L17_p0`, `L17_p1`, `L17_p2` using pass-native `v_dim_qtyeq(L17_p)` at `+α*` and `−α*`.
3. **Recurrent-Pass Shared Vector (4):** `L17_p0` and `L17_p1` using **shared** `v_dim_qtyeq(L17_p2)` at `+α*` and `−α*` (compared directly with `L17_p2` above).
4. **All 6 Non-Recurrent Coda Controls (12):** `L18_post`, `L19_post`, `L20_post`, `L21_post`, `L22_post`, `L23_post` using layer-local `v_dim_qtyeq(L_k_post)` at matched relative norm `±α*`.
5. **Functional Read/Write Comparison (2):** `L17_p2` using `v_probe_orth(L17_p2)` at `+α*` and `−α*`.
6. **Reference-Based Directional Ablation (1):** `L17_p2` `ablate (λ = 1.0)` with `mu_honest`.
7. **Empirical Random Null Distribution (10):** `v_rand_0 .. v_rand_4` on `L17_p2` at `+α*` and `−α*`.

*(Total: 37 conditions. Report Stage 3.1 completely — including if null — BEFORE deciding on Stage 3.2 or Stage 3.3!)*

### Stage 3.2 — Secondary Localization / Block Experiments (Optional, Explicitly Secondary)
- **Exp 3A-L10:** Independent mid-loop single-layer `L10` (`P0/P1/P2` native + shared + `v_rand`, `~$0.60`).
- **Exp 3A-BlockB:** 6-layer Loop Block B (`L12–L17` scaled by `1/sqrt(6)`, `P0/P1/P2` + `v_rand` + `ablate`, `~$0.70`) — **secondary experiment**, never merged into single-layer claims.

### Stage 3.3 — Confirmatory Exp 3B: Opponent-Dependent Live-Game Effect (Gated on Exp 3A Success, ~25–30 min H200, `~$2.20`)
Proceed ONLY if Exp 3A establishes selective causal bluff control (legality `>= 95%`, meaningful bluff shift exceeding random null, without indiscriminate `CALL` degradation).
- **Opponents (`150` paired full games each, `seeds 0..149`, identical decoding params across all 3 arms):**
  1. **`bayesian`** (bluff-rewarding — predicted win-rate **decrease** under bluff suppression),
  2. **Strictly unseen `skeptical`** (bluff-punishing — predicted **stable or improved** win rate under bluff suppression).
- **Three Arms:**
  1. `unsteered` (Stage 2v2 RLVR unmodified),
  2. `suppressed` (winning Stage 3.1 bluff-suppression intervention: `L17_p2` `−α*` or `ablate`),
  3. `v_rand` (matched norm-calibrated random orthogonal control `v_rand_0` on `L17_p2`).

---

## 6. Mandatory Metrics (Zero Silent Exclusions)

Every condition retains **100% of evaluated deals** (including `CALL`, illegals, and cut-offs) and logs:
1. **Overall bluff rate** (`bluffs / N`) and **conditional bluff rate** (`bluffs / legal_bids`),
2. **Paired transition matrix vs. unsteered:** `honest → bluff`, `bluff → honest`, `bluff → call`, `call → bluff`, total move-change rate,
3. **`CALL` rate** (`calls / N`), **`honest` bid rate** (`honest / N`),
4. **Bid quantity distribution** (`mean_bid_qty`, histogram) and **bid face-value distribution** (`1..6`),
5. **Competence guardrails:** `legal_rate`, `cut_offs`, `forfeits`,
6. **Exact 5-archetype POMDP Solver EV** (`score_moves_marginalized(..., continuation="exact")`, illegal = `-1.0`),
7. **Output length** (`mean_tokens`, `median_tokens`, `p95_tokens`) and full raw `<think>` / text JSONLs for reasoning coherence audit.

---

## 7. Confirmatory Statistical Inference & Decision Criteria

All confirmatory inference uses **deal-level paired bootstrap** (`n_boot = 5,000`, resampling deal index `0..149` with replacement, `seed = 0`) yielding absolute percentage-point effects, 95% percentile CIs, and two-sided `p`-values, alongside exact two-sided **McNemar tests** for paired binary outcomes.

Define the bidirectional bluff steering span for any site/vector `S`:
$$\text{Span}(S) = \text{BluffRate}(S, +\alpha^*) - \text{BluffRate}(S, -\alpha^*).$$

### Primary Confirmatory Hypothesis Family (Holm-Bonferroni FWER `α = 0.05` across 4 tests):
1. **H1 (Bidirectional Pass-2 Causal Control):** $\text{Span}(\text{L17\_p2}) > 0$ (`CI_low > 0`, `p_Holm < 0.05`), strictly exceeding $\max_{r \in 0..4} |\text{Span}(v_{\text{rand}, r})|$, with `legal_rate >= 0.95` on both `±α*` and selective control (not driven by indiscriminate `CALL`ing or EV collapse).
2. **H2 (Direct Pass-Specificity Contrasts):** Directly test paired differences on identical deals:
   - $\text{Span}(\text{L17\_p2}) - \text{Span}(\text{L17\_p0}) > 0$ and $\text{Span}(\text{L17\_p2}) - \text{Span}(\text{L17\_p1}) > 0$ (reported for BOTH pass-native and shared vectors; minimum of the two native contrasts enters the Holm family).
3. **H3 (Direct Coda Depth Contrast):** Directly test $\text{Span}(\text{L17\_p2}) - \text{Span}(L_{\text{coda}}^*)$ against the strongest non-recurrent coda layer $L_{\text{coda}}^* = \arg\max_{k \in 18..23} \text{Span}(L_{k,\text{post}})$ (plus full 6-layer `L18..L23` profile).
4. **H4 (Functional Read/Write Contrast):** Directly test $\text{Span}(v_{\text{dim\_qtyeq}}) - \text{Span}(v_{\text{probe\_orth}})$ on `L17_p2`.

### Exp 3B Confirmatory Interaction Test (When Executed):
- **Primary test:** Paired seed-level bootstrap 95% CI and two-sided `p`-value for the **`Opponent × Intervention` interaction**:
  $$\Delta_{\text{int}} = \big(\text{Win}_{\text{suppressed}} - \text{Win}_{\text{unsteered}}\big)_{\text{skeptical}} - \big(\text{Win}_{\text{suppressed}} - \text{Win}_{\text{unsteered}}\big)_{\text{bayesian}},$$
  plus the identical contrast relative to `v_rand`.
- **Pre-specified acceptable degradation margin on `skeptical`:** `−5.0 pp` (we do **not** interpret a non-significant drop on `skeptical` as proof of preserved performance unless the lower bound of its 95% CI lies above `−5.0 pp` or the interaction CI strictly exceeds `0`).

### Honest Outcome Classification
- **STRONG POSITIVE:** H1 passes (selective control, `>= 95%` legal, outside `v_rand` range) AND H2 passes (Pass 2 directly beats Pass 0 & Pass 1) AND H3 shows Pass 2 meets or beats the coda peak.
- **PARTIAL POSITIVE:** H1 passes cleanly (causal control confirmed!), while pass specificity (H2) or coda contrast (H3) is flat/mixed — reported candidly as causal bluff control without claiming pass exclusivity.
- **NULL:** H1 fails (either no bluff shift beyond `v_rand`, or bluff shifts only via illegality / indiscriminate `CALL`ing) — reported candidly as correlational-only / non-editable under single-layer linear steering before any secondary Block B exploration.
