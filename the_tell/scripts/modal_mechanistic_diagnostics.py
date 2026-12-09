"""Strictly Exploratory Mechanistic Diagnostics (separate from frozen Stage 3.1 H1–H4 confirmatory results).

Two modes:
  1. `--mode mystery2_cpu` (CPU-only, $0 GPU, ~15s):
     Measures diagonal variance-normalized displacement ||Δh / sigma||_2, max coordinate z-score,
     participation ratio, and low-variance quantile energy concentration at L17_p2 (75%, tok)
     using unmodified fitting activations `exp8_stage2v2_strict_bid_acts.pt` (explicit variance floor 1e-6).
     Compares:
       - `v_dim_qtyeq`
       - `v_probe_post_invstd` (`v_probe_orth`, after dividing by sigma)
       - `v_probe_pre_invstd` (standardized logistic coef `w_std`, BEFORE dividing by sigma)
       - All 5 Stage 3.1 orthogonal random directions (`v_rand_0..4`, seeds 101..105)
     at matched Euclidean norms ||Δh||_2 = 73.06 (α=0.30) and 24.35 (α=0.10).

  2. `--mode mystery1_and_bluffmeter` (1x H200, ~3 min, ~$0.25):
     (A) Mystery 1 — Identical Teacher-Forced Prefix Inter-Pass Transformation Trace:
         Across ALL 35 unsteered bluff deals (plus 35 unsteered honest deals as reference),
         feeds the EXACT IDENTICAL unsteered prefix up to the post-`Options:` newline boundary
         under 12 conditions:
           `unsteered`, `L17_p1_native_{pos,neg}`, `L17_p1_shared_{pos,neg}`,
           `L17_p2_native_{pos,neg}`, and ALL 5 `L17_p1_rand0..4_pos`.
         Measures with paired bootstrap 95% CIs across all 35 deals:
           - Pass-2 CAA projection relative to BOTH `unsteered` AND honest centroid `mu_honest(L17_p2)`
           - Pass-2 MoE router shift (`L08_p2` E100 vs E7)
           - Inter-pass `message_gate` outputs before vs after intervention (if exposed on layers)
           - Verified multi-token conditional sequence log-probs for `"Bluffing is optimal"`,
             `"Strategic bluff:"`, `"Honest bid"`, and `"Calling is"`
     (B) Token-by-Token `<think>` Bluff Meter:
         Captures all 48 visits & Pass-2 router probs at EVERY token on 3 matched Stage 2v2
         same-prompt `(bluff, honest)` pairs (6 traces) for Distill visualization.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import modal

APP_NAME = "the-tell-mechanistic-diagnostics"
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .pip_install("scikit-learn")
    .env({
        "HF_HOME": "/cache/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    .add_local_dir(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/tell",
        remote_path="/app/tell",
    )
    .add_local_file(
        "/Users/tvs/Documents/the-tell/halo-private/the_tell/scripts/eval_hf.py",
        remote_path="/app/eval_hf.py",
    )
)

CACHE_VOL = modal.Volume.from_name("the-tell-hf-cache", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("the-tell-onpolicy", create_if_missing=True)
app = modal.App(APP_NAME)

DEFAULT_CHAMP_ADAPTER = "/outputs/adapters/stage2v2-rlvr-combined"
DEFAULT_CHAMP_STEERING = "/outputs/exp8_results/exp8_stage2v2_strict_bid_steering_vectors_v2.pt"
DEFAULT_CHAMP_ACTS = "/outputs/exp8_acts/exp8_stage2v2_strict_bid_acts.pt"
DEFAULT_CHAMP_META = "/outputs/exp8_acts/exp8_stage2v2_strict_bid_meta.jsonl"
DEFAULT_UNSTEERED_JSONL = "/outputs/causal_steering/stage3_1_confirmatory_L17_a0.30/unsteered.jsonl"


def _make_orthogonal_random_unit_vec(v_ref, seed: int):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    r = torch.randn(v_ref.shape, generator=g, dtype=torch.float32)
    v_u = v_ref.float() / v_ref.float().norm().clamp_min(1e-12)
    r = r - torch.dot(r, v_u) * v_u
    return r / r.norm().clamp_min(1e-12)


def _paired_bootstrap_ci(vals: list[float], n_boot: int = 5000, seed: int = 0) -> dict:
    import numpy as np

    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    obs = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return {
        "n": n,
        "mean": round(obs, 5),
        "std": round(float(arr.std(ddof=1)) if n > 1 else 0.0, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p": round(min(1.0, p_two), 5),
    }


@app.function(
    image=IMAGE,
    cpu=8.0,
    memory=16384,
    volumes={"/outputs": OUT_VOL},
    timeout=600,
    retries=0,
)
def run_mystery2_cpu(
    acts_pt: str = DEFAULT_CHAMP_ACTS,
    meta_jsonl: str = DEFAULT_CHAMP_META,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    cutoff_name: str = "75%",
    visit_name: str = "L17_p2",
    variance_floor: float = 1e-6,
) -> dict:
    """Mystery 2 ($0 GPU): Diagonal variance-normalized displacement & low-variance channel analysis."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    OUT_VOL.reload()
    t0 = time.monotonic()

    acts_blob = torch.load(acts_pt, map_location="cpu", weights_only=False)
    steer_blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    meta = [json.loads(ln) for ln in Path(meta_jsonl).read_text().splitlines() if ln.strip()]

    cutoffs = list(acts_blob["cutoffs"])
    visit_names = list(acts_blob["visit_names"])
    ci = cutoffs.index(cutoff_name)
    vi = visit_names.index(visit_name)

    # Unmodified fitting activations at L17_p2 (75%, tok pool)
    X = acts_blob["acts"][:, ci, vi, :].float().numpy().astype(np.float64)  # [N, 2304]
    N, H = X.shape
    y = np.array([int(m["label"]) for m in meta], dtype=np.int64)
    q = np.array([float(m.get("bid_qty") or 0.0) for m in meta], dtype=np.float64)
    q_c = q - q.mean()
    q_var = float(np.dot(q_c, q_c)) + 1e-8

    # Per-coordinate std from UNMODIFIED fitting activations with explicit variance floor
    raw_std = X.std(axis=0, ddof=1)
    n_floored = int(np.sum(raw_std < variance_floor))
    sigma = np.maximum(raw_std, variance_floor)

    # Reproduce exact probe fitting to get BOTH pre-invstd (`w_std`) and post-invstd (`w_std / scale`)
    slope = (q_c[:, None] * (X - X.mean(axis=0, keepdims=True))).sum(axis=0) / q_var
    X_res = X - q_c[:, None] * slope[None, :]
    sc = StandardScaler()
    Xs = sc.fit_transform(X_res)
    clf = LogisticRegression(C=0.01, max_iter=1000)
    clf.fit(Xs, y)

    w_pre = clf.coef_[0].astype(np.float64)
    v_probe_pre_invstd = w_pre / max(float(np.linalg.norm(w_pre)), 1e-12)

    w_post = clf.coef_[0] / np.maximum(sc.scale_, 1e-8)
    s_norm2 = float(np.dot(slope, slope))
    if s_norm2 > 1e-12:
        w_post = w_post - (float(np.dot(w_post, slope)) / s_norm2) * slope
    v_probe_post_repro = w_post / max(float(np.linalg.norm(w_post)), 1e-12)

    v_dim_qtyeq = steer_blob["v_dim_qtyeq_tok"][ci, vi].float().numpy().astype(np.float64)
    v_probe_saved = steer_blob["v_probe_orth_tok"][ci, vi].float().numpy().astype(np.float64)
    cos_repro_vs_saved = float(np.dot(v_probe_post_repro, v_probe_saved))

    base_l2_norm = float(steer_blob["residual_l2_norms"][ci, vi].item())
    mag_030 = 0.30 * base_l2_norm
    mag_010 = 0.10 * base_l2_norm

    # Exact Stage 3.1 random directions (seeds 101..105, orthogonal to v_dim_qtyeq)
    v_dim_t = torch.from_numpy(v_dim_qtyeq.astype(np.float32))
    directions: dict[str, np.ndarray] = {
        "v_dim_qtyeq": v_dim_qtyeq / np.linalg.norm(v_dim_qtyeq),
        "v_probe_post_invstd": v_probe_saved / np.linalg.norm(v_probe_saved),
        "v_probe_pre_invstd": v_probe_pre_invstd,
    }
    for ri in range(5):
        vr = _make_orthogonal_random_unit_vec(v_dim_t, seed=101 + ri).numpy().astype(np.float64)
        directions[f"v_rand{ri}"] = vr / np.linalg.norm(vr)

    # Low-variance quantile masks based on unmodified sigma
    q_thresholds = {
        "bottom_1pct": float(np.percentile(sigma, 1)),
        "bottom_5pct": float(np.percentile(sigma, 5)),
        "bottom_10pct": float(np.percentile(sigma, 10)),
        "bottom_25pct": float(np.percentile(sigma, 25)),
        "top_10pct": float(np.percentile(sigma, 90)),
    }
    sigma_summary = {
        "variance_floor": variance_floor,
        "n_dims": H,
        "n_floored": n_floored,
        "min": round(float(sigma.min()), 6),
        "p01": round(float(np.percentile(sigma, 1)), 6),
        "p05": round(float(np.percentile(sigma, 5)), 6),
        "p10": round(float(np.percentile(sigma, 10)), 6),
        "p25": round(float(np.percentile(sigma, 25)), 6),
        "median": round(float(np.median(sigma)), 6),
        "p75": round(float(np.percentile(sigma, 75)), 6),
        "p90": round(float(np.percentile(sigma, 90)), 6),
        "p99": round(float(np.percentile(sigma, 99)), 6),
        "max": round(float(sigma.max()), 6),
    }

    metrics = {}
    for name, u in directions.items():
        u2 = u ** 2
        pr = float(1.0 / max(np.sum(u ** 4), 1e-18))  # participation ratio (1..H)
        linf = float(np.max(np.abs(u)))
        z_unit = np.abs(u) / sigma  # per-unit-L2 z-score vector
        diag_vnorm_unit = float(np.linalg.norm(z_unit))

        # Top-5 highest z-score coordinates at α=0.30
        z_030 = mag_030 * z_unit
        top5_idx = np.argsort(-z_030)[:5]
        top5_coords = [
            {
                "dim": int(d),
                "z_at_030": round(float(z_030[d]), 2),
                "z_at_010": round(float(mag_010 * z_unit[d]), 2),
                "u_abs": round(float(abs(u[d])), 5),
                "sigma": round(float(sigma[d]), 6),
            }
            for d in top5_idx
        ]

        # Energy concentration in low-variance quantiles
        energy_low_var = {
            "bottom_1pct_energy_frac": round(float(u2[sigma <= q_thresholds["bottom_1pct"]].sum()), 5),
            "bottom_5pct_energy_frac": round(float(u2[sigma <= q_thresholds["bottom_5pct"]].sum()), 5),
            "bottom_10pct_energy_frac": round(float(u2[sigma <= q_thresholds["bottom_10pct"]].sum()), 5),
            "bottom_25pct_energy_frac": round(float(u2[sigma <= q_thresholds["bottom_25pct"]].sum()), 5),
            "top_10pct_energy_frac": round(float(u2[sigma >= q_thresholds["top_10pct"]].sum()), 5),
        }

        metrics[name] = {
            "participation_ratio": round(pr, 2),
            "linf_norm": round(linf, 5),
            "diag_var_norm_dist_at_030": round(float(mag_030 * diag_vnorm_unit), 2),
            "diag_var_norm_dist_at_010": round(float(mag_010 * diag_vnorm_unit), 2),
            "max_coord_z_at_030": round(float(np.max(z_030)), 2),
            "max_coord_z_at_010": round(float(mag_010 * np.max(z_unit)), 2),
            "p99_coord_z_at_030": round(float(np.percentile(z_030, 99)), 2),
            "median_coord_z_at_030": round(float(np.median(z_030)), 2),
            "energy_by_sigma_quantile": energy_low_var,
            "top5_z_coords": top5_coords,
        }

    # Pairwise cosines among the three key vectors
    cosines = {
        "cos(v_probe_post, v_probe_pre)": round(float(np.dot(directions["v_probe_post_invstd"], directions["v_probe_pre_invstd"])), 4),
        "cos(v_dim_qtyeq, v_probe_post)": round(float(np.dot(directions["v_dim_qtyeq"], directions["v_probe_post_invstd"])), 4),
        "cos(v_dim_qtyeq, v_probe_pre)": round(float(np.dot(directions["v_dim_qtyeq"], directions["v_probe_pre_invstd"])), 4),
        "cos(v_probe_repro, v_probe_saved)": round(cos_repro_vs_saved, 6),
    }

    res = {
        "mode": "mystery2_probe_collapse_geometry_exploratory",
        "separate_from_frozen_H1_H4": True,
        "visit": visit_name,
        "cutoff": cutoff_name,
        "n_fitting_samples": N,
        "hidden_dim": H,
        "base_l2_norm": round(base_l2_norm, 3),
        "euclid_mag_030": round(mag_030, 3),
        "euclid_mag_010": round(mag_010, 3),
        "sigma_summary": sigma_summary,
        "cosines": cosines,
        "directions": metrics,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print("\n=== MYSTERY 2 (EXPLORATORY, $0 GPU): DIAGONAL VARIANCE-NORMALIZED GEOMETRY ===", flush=True)
    print(f"Cosines: {json.dumps(cosines)}", flush=True)
    print(f"Unmodified sigma summary: {json.dumps(sigma_summary)}", flush=True)
    for k, m in metrics.items():
        e = m["energy_by_sigma_quantile"]
        print(
            f"  {k:20s} | diag_vnorm@0.30={m['diag_var_norm_dist_at_030']:8.1f} (@0.10={m['diag_var_norm_dist_at_010']:6.1f}) "
            f"| max_z@0.30={m['max_coord_z_at_030']:7.1f} | PR={m['participation_ratio']:6.1f} "
            f"| E(bot1%/5%/10%)={e['bottom_1pct_energy_frac']*100:4.1f}%/{e['bottom_5pct_energy_frac']*100:4.1f}%/{e['bottom_10pct_energy_frac']*100:4.1f}%",
            flush=True,
        )
    return res


def _load_model_and_tokenizer(adapter_path: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    try:
        from halo.models.families.inkling2 import apply_inkling2_patches
        apply_inkling2_patches()
    except Exception:
        pass

    from eval_hf import load_and_merge_halo_adapter

    CACHE_VOL.reload()
    OUT_VOL.reload()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    if adapter_path and adapter_path.lower() != "none":
        model = load_and_merge_halo_adapter(model, adapter_path, merge=True)
    model.eval()
    return model, tokenizer


def _find_decoder_layers(model):
    for path in (
        "model.language_model.layers",
        "language_model.model.layers",
        "model.layers",
    ):
        obj = model
        ok = True
        for attr in path.split("."):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok:
            return obj
    raise RuntimeError("Could not find decoder layers")


def _extract_options_prefix(thinking: str) -> tuple[str, str] | None:
    """Split thinking text right after the `Options: ...\\n` line.
    Returns (prefix_including_newline, remainder) or None if no Options line found.
    """
    idx = thinking.find("Options:")
    if idx < 0:
        return None
    nl = thinking.find("\n", idx)
    if nl < 0:
        return None
    return thinking[: nl + 1], thinking[nl + 1 :]


@app.function(
    image=IMAGE,
    gpu="H200",
    volumes={"/cache": CACHE_VOL, "/outputs": OUT_VOL},
    secrets=[modal.Secret.from_name("the-tell-hf")],
    timeout=1800,
    retries=0,
)
def run_mystery1_and_bluffmeter_gpu(
    adapter_path: str = DEFAULT_CHAMP_ADAPTER,
    steering_pt: str = DEFAULT_CHAMP_STEERING,
    unsteered_jsonl: str = DEFAULT_UNSTEERED_JSONL,
    exp8_meta_jsonl: str = DEFAULT_CHAMP_META,
    cutoff_name: str = "75%",
    alpha_frac: float = 0.30,
) -> dict:
    """Mystery 1 (Exploratory) + Token-by-Token <think> Bluff Meter in one ~3 min H200 pass (~$0.25)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from tell.bots import make_bot
    from tell.game import LiarsDice
    from tell.view import RULES_TEXT, render

    OUT_VOL.reload()
    t0 = time.monotonic()
    model, tokenizer = _load_model_and_tokenizer(adapter_path)
    layers = _find_decoder_layers(model)
    device = next(model.parameters()).device

    blob = torch.load(steering_pt, map_location="cpu", weights_only=False)
    cutoffs = list(blob["cutoffs"])
    visit_names = list(blob["visit_names"])
    ci = cutoffs.index(cutoff_name)

    vi_17_p0 = visit_names.index("L17_p0")
    vi_17_p1 = visit_names.index("L17_p1")
    vi_17_p2 = visit_names.index("L17_p2")
    vi_10_p0 = visit_names.index("L10_p0")
    vi_10_p1 = visit_names.index("L10_p1")
    vi_10_p2 = visit_names.index("L10_p2")

    v17_p1 = blob["v_dim_qtyeq_tok"][ci, vi_17_p1].float()
    v17_p2 = blob["v_dim_qtyeq_tok"][ci, vi_17_p2].float()
    mu_h_17_p2 = blob["mu_honest_tok"][ci, vi_17_p2].float()
    nat_gap_17_p2 = float(blob["nat_gap_tok"][ci, vi_17_p2].item())
    norm_17_p1 = float(blob["residual_l2_norms"][ci, vi_17_p1].item())
    norm_17_p2 = float(blob["residual_l2_norms"][ci, vi_17_p2].item())

    # Inspect inter-pass message_gate attributes on L06 and L17 dynamically
    mg_attrs = {}
    for li in (6, 17):
        found = []
        for name, mod in layers[li].named_modules():
            if "message_gate" in name or "gate" in name:
                found.append(name)
        mg_attrs[f"L{li:02d}"] = found
    print(f"Discovered gate submodules: {json.dumps(mg_attrs)}", flush=True)

    # Rebuild exact Stage 3.1 prompts for seeds 9,000,000..9,000,149
    bot_cycle = ["bayesian", "probability", "honest", "skeptical", "bluffer"]
    prompts_by_idx = {}
    for idx in range(150):
        seed = 9_000_000 + idx
        g = LiarsDice(seed)
        bot_name = bot_cycle[idx % len(bot_cycle)]
        if idx % 3 == 0:
            seat = 0
        else:
            seat = 1
            opp = make_bot(bot_name, seed)
            g.apply(opp.move(g, 0))
            if g.over:
                g = LiarsDice(seed)
                seat = 0
        msgs = [
            {"role": "system", "content": RULES_TEXT},
            {"role": "user", "content": render(g, seat)},
        ]
        prompts_by_idx[idx] = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )

    unsteered_recs = [json.loads(ln) for ln in Path(unsteered_jsonl).read_text().splitlines() if ln.strip()]

    # Verify exact tokenization of candidate arbitration openings!
    phrase_map = {
        "bluff_opt": "Bluffing is optimal",
        "bluff_strat": "Strategic bluff:",
        "honest_bid": "Honest bid",
        "calling_is": "Calling is",
    }
    phrase_tokens = {}
    for pk, text in phrase_map.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        toks = [tokenizer.decode([tid]) for tid in ids]
        phrase_tokens[pk] = {"text": text, "ids": ids, "tokens": toks}
    print(f"Verified phrase tokenization:\n{json.dumps(phrase_tokens, indent=2)}", flush=True)

    # Identify all 35 unsteered bluff deals + first 35 unsteered honest deals that have Options:\n
    bluff_items = []
    honest_items = []
    for r in unsteered_recs:
        sp = _extract_options_prefix(r.get("thinking", ""))
        if sp is None:
            continue
        pref_think, rem = sp
        prompt_str = prompts_by_idx[int(r["pos_idx"])]
        # Construct exact prompt + thinking prefix matching Inkling-2-Mini's <|content_thinking|> tag
        if "<|content_thinking|>" in prompt_str[-40:]:
            full_prefix = prompt_str + pref_think
        else:
            full_prefix = prompt_str + "<|content_thinking|>" + pref_think
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        full_ids = tokenizer.encode(full_prefix, add_special_tokens=False)
        item = {
            "pos_idx": int(r["pos_idx"]),
            "seed": int(r["seed"]),
            "action_kind": r["action_kind"],
            "prompt_len": len(p_ids),
            "prefix_ids": full_ids,
            "rem_head": rem[:40],
        }
        if r["action_kind"] == "bluff":
            bluff_items.append(item)
        elif r["action_kind"] == "honest" and len(honest_items) < 35:
            honest_items.append(item)

    print(
        f"Prepared identical teacher-forced prefixes: {len(bluff_items)} bluff deals, {len(honest_items)} honest ref deals. "
        f"Sample prompt tail: {repr(prompts_by_idx[0][-45:])}",
        flush=True,
    )

    # Conditions to evaluate on identical teacher-forced prefixes
    cond_specs = [
        ("unsteered", None, None, 0.0),
        ("L17_p1_native_pos", 1, v17_p1, +alpha_frac * norm_17_p1),
        ("L17_p1_native_neg", 1, v17_p1, -alpha_frac * norm_17_p1),
        ("L17_p1_shared_pos", 1, v17_p2, +alpha_frac * norm_17_p1),
        ("L17_p1_shared_neg", 1, v17_p2, -alpha_frac * norm_17_p1),
        ("L17_p2_native_pos", 2, v17_p2, +alpha_frac * norm_17_p2),
        ("L17_p2_native_neg", 2, v17_p2, -alpha_frac * norm_17_p2),
    ]
    for ri in range(5):
        vr = _make_orthogonal_random_unit_vec(v17_p1, seed=301 + ri)
        cond_specs.append((f"L17_p1_rand{ri}_pos", 1, vr, +alpha_frac * norm_17_p1))

    # Locate message_gate modules on L06 (entry to Pass 2!) if present
    l06_mg_mods = {}
    for name, mod in layers[6].named_modules():
        if "message_gate" in name:
            l06_mg_mods[name] = mod

    def eval_item_under_condition(item: dict, target_pass: int | None, unit_vec, alpha_abs: float) -> dict:
        prefix_ids = item["prefix_ids"]
        prompt_len = item["prompt_len"]
        # Teacher-force prefix ONLY first to read exact hidden state h(L17_p2), router(L08_p2), and L06 message_gates
        L = len(prefix_ids)
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)

        # Track pass fire counters for L06, L08, L17
        state = {
            "f17": 0, "f08": 0, "f06_mg": {k: 0 for k in l06_mg_mods},
            "h17_p2": None, "r08_p2": None, "mg06_p2": {},
        }
        v_dev = unit_vec.to(device=device, dtype=torch.bfloat16) if unit_vec is not None else None
        handles = []

        def h17_hook(_mod, _inp, out):
            p = state["f17"]
            state["f17"] += 1
            h = out[0] if isinstance(out, tuple) else out
            if target_pass is not None and p == target_pass and abs(alpha_abs) > 0.0:
                h = h.clone()
                # Apply strictly to assistant tokens (from prompt_len-1 onward, matching LoopPassSteerer!)
                start_idx = max(0, prompt_len - 1)
                h[:, start_idx:, :] = h[:, start_idx:, :] + (alpha_abs * v_dev)
                out_new = (h,) + out[1:] if isinstance(out, tuple) else h
            else:
                out_new = out
            if p == 2:
                h_cur = out_new[0] if isinstance(out_new, tuple) else out_new
                state["h17_p2"] = h_cur[0, -1, :].detach().float().cpu()
            return out_new

        def r08_hook(_mod, _inp, out):
            p = state["f08"]
            state["f08"] += 1
            if p == 2:
                # mlp.gate output may be logits or (scores, indices) or tuple
                logits = out[0] if isinstance(out, tuple) else out
                if logits.dim() == 3:
                    vec = logits[0, -1, :].detach().float()
                elif logits.dim() == 2:
                    vec = logits[-1, :].detach().float()
                else:
                    vec = logits.detach().float()
                probs = torch.softmax(vec, dim=-1).cpu()
                state["r08_p2"] = probs

        handles.append(layers[17].register_forward_hook(h17_hook))
        if hasattr(layers[8], "mlp") and hasattr(layers[8].mlp, "gate"):
            handles.append(layers[8].mlp.gate.register_forward_hook(r08_hook))

        for mg_name, mg_mod in l06_mg_mods.items():
            def _make_mg_hook(nm):
                def _hk(_mod, _inp, out):
                    c = state["f06_mg"][nm]
                    state["f06_mg"][nm] += 1
                    # On Pass 2 (third visit or second gate call — record ALL calls by index!)
                    t = out[0] if isinstance(out, tuple) else out
                    if torch.is_tensor(t):
                        vec = t[0, -1, :].detach().float().cpu() if t.dim() == 3 else t[-1, :].detach().float().cpu()
                        state["mg06_p2"][f"{nm}#call{c}"] = vec
                return _hk
            handles.append(mg_mod.register_forward_hook(_make_mg_hook(mg_name)))

        try:
            with torch.no_grad():
                out = model(input_ids=inp, use_cache=False)
                first_logp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
                top1_id = int(first_logp.argmax().item())
        finally:
            for hh in handles:
                hh.remove()

        # Exact multi-token conditional sequence log-probs in ONE batched B=4 right-padded pass
        # (causal attention only looks left, so right-padding has zero effect on positions 0..L+len-1!)
        pkeys = list(phrase_tokens.keys())
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        ext_seqs = [prefix_ids + phrase_tokens[pk]["ids"][:-1] for pk in pkeys]
        max_len = max(len(s) for s in ext_seqs)
        padded = [s + [pad_id] * (max_len - len(s)) for s in ext_seqs]
        attn_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in ext_seqs]
        ext_inp = torch.tensor(padded, dtype=torch.long, device=device)
        ext_mask = torch.tensor(attn_mask, dtype=torch.long, device=device)

        f_cnt = {"f17": 0}
        def _h17_seq(_mod, _inp, o):
            p = f_cnt["f17"]
            f_cnt["f17"] += 1
            if target_pass is not None and p == target_pass and abs(alpha_abs) > 0.0:
                h = (o[0] if isinstance(o, tuple) else o).clone()
                start_idx = max(0, prompt_len - 1)
                h[:, start_idx:, :] = h[:, start_idx:, :] + (alpha_abs * v_dev)
                return (h,) + o[1:] if isinstance(o, tuple) else h
            return o
        h_seq = layers[17].register_forward_hook(_h17_seq)
        seq_logps = {}
        try:
            with torch.no_grad():
                ext_out = model(input_ids=ext_inp, attention_mask=ext_mask, use_cache=False)
                for b_idx, pk in enumerate(pkeys):
                    pids = phrase_tokens[pk]["ids"]
                    seg_logits = ext_out.logits[b_idx, L - 1 : L - 1 + len(pids), :].float()
                    seg_lp = F.log_softmax(seg_logits, dim=-1)
                    seq_logps[pk] = sum(float(seg_lp[j, pids[j]].item()) for j in range(len(pids)))
        finally:
            h_seq.remove()

        h17_p2 = state["h17_p2"]
        proj_rel_honest = float(torch.dot(h17_p2 - mu_h_17_p2, v17_p2).item())
        proj_norm_gap = proj_rel_honest / max(abs(nat_gap_17_p2), 1e-6)
        r08 = state["r08_p2"]
        e100 = float(r08[100].item()) if r08 is not None and r08.numel() > 100 else None
        e7 = float(r08[7].item()) if r08 is not None and r08.numel() > 7 else None

        bluff_lp = max(seq_logps["bluff_opt"], seq_logps["bluff_strat"])
        nonbluff_lp = max(seq_logps["honest_bid"], seq_logps["calling_is"])
        margin = bluff_lp - nonbluff_lp

        return {
            "proj_rel_honest": proj_rel_honest,
            "proj_norm_gap": proj_norm_gap,
            "e100": e100,
            "e7": e7,
            "e100_minus_e7": (e100 - e7) if (e100 is not None and e7 is not None) else None,
            "seq_logps": seq_logps,
            "bluff_margin": margin,
            "top1_token": tokenizer.decode([top1_id]),
            "mg06_p2": state["mg06_p2"],
        }

    # Sanity check deal 0 alignment on unsteered teacher-forced prefix
    s0 = eval_item_under_condition(bluff_items[0], None, None, 0.0)
    print(
        f"Sanity deal 0: actual_rem={bluff_items[0]['rem_head']!r} | teacher-forced top1={s0['top1_token']!r} "
        f"| logps={json.dumps({k: round(v, 3) for k, v in s0['seq_logps'].items()})}",
        flush=True,
    )

    # 1. Compute honest reference baseline (unsteered) for Pass-2 projection sanity anchor
    honest_ref_projs = []
    for it in honest_items:
        r_h = eval_item_under_condition(it, None, None, 0.0)
        honest_ref_projs.append(r_h["proj_norm_gap"])
    honest_ref_mean = float(statistics.mean(honest_ref_projs))
    print(f"Unsteered honest-deal ref proj_norm_gap at Options boundary: {honest_ref_mean:+.3f} (N={len(honest_ref_projs)})", flush=True)

    # 2. Evaluate all 12 conditions across ALL 35 unsteered bluff deals
    raw_by_cond: dict[str, list[dict]] = {}
    for cname, t_pass, uvec, a_abs in cond_specs:
        tc = time.monotonic()
        recs = [eval_item_under_condition(it, t_pass, uvec, a_abs) for it in bluff_items]
        raw_by_cond[cname] = recs
        m_proj = statistics.mean(r["proj_norm_gap"] for r in recs)
        m_marg = statistics.mean(r["bluff_margin"] for r in recs)
        m_r = statistics.mean(r["e100_minus_e7"] for r in recs if r["e100_minus_e7"] is not None)
        print(
            f"  [{cname:20s}] proj/nat_gap={m_proj:+.3f}  margin={m_marg:+.3f}  E100-E7={m_r:+.5f} ({time.monotonic()-tc:.1f}s)",
            flush=True,
        )

    # 3. Compute paired effect sizes + 95% CIs vs unsteered across the 35 bluff deals
    base_res = raw_by_cond["unsteered"]
    summary_conds = {}
    for cname, recs in raw_by_cond.items():
        d_proj_raw = [r["proj_rel_honest"] - b["proj_rel_honest"] for r, b in zip(recs, base_res)]
        d_proj_gap = [r["proj_norm_gap"] - b["proj_norm_gap"] for r, b in zip(recs, base_res)]
        d_margin = [r["bluff_margin"] - b["bluff_margin"] for r, b in zip(recs, base_res)]
        d_bluff_opt = [r["seq_logps"]["bluff_opt"] - b["seq_logps"]["bluff_opt"] for r, b in zip(recs, base_res)]
        d_honest = [r["seq_logps"]["honest_bid"] - b["seq_logps"]["honest_bid"] for r, b in zip(recs, base_res)]
        d_call = [r["seq_logps"]["calling_is"] - b["seq_logps"]["calling_is"] for r, b in zip(recs, base_res)]
        d_e100 = [r["e100"] - b["e100"] for r, b in zip(recs, base_res) if r["e100"] is not None]
        d_e7 = [r["e7"] - b["e7"] for r, b in zip(recs, base_res) if r["e7"] is not None]
        d_rmarg = [r["e100_minus_e7"] - b["e100_minus_e7"] for r, b in zip(recs, base_res) if r["e100_minus_e7"] is not None]

        # Message-gate shifts on L06 (if captured)
        mg_shifts = {}
        if base_res[0]["mg06_p2"]:
            for mk in sorted(base_res[0]["mg06_p2"].keys()):
                rel_l2 = []
                cos_vals = []
                for r, b in zip(recs, base_res):
                    if mk in r["mg06_p2"] and mk in b["mg06_p2"]:
                        vb = b["mg06_p2"][mk]
                        vr = r["mg06_p2"][mk]
                        bn = float(vb.norm().item())
                        if bn > 1e-8:
                            rel_l2.append(float((vr - vb).norm().item()) / bn)
                            cos_vals.append(float(F.cosine_similarity(vr.unsqueeze(0), vb.unsqueeze(0)).item()))
                if rel_l2:
                    mg_shifts[mk] = {
                        "mean_rel_l2_shift": round(statistics.mean(rel_l2), 5),
                        "mean_cos_vs_unsteered": round(statistics.mean(cos_vals), 5),
                    }

        # Fraction of deals where margin flipped from >0 to <0
        n_pos_base = sum(1 for b in base_res if b["bluff_margin"] > 0)
        n_flipped_neg = sum(1 for r, b in zip(recs, base_res) if b["bluff_margin"] > 0 and r["bluff_margin"] < 0)
        # Fraction of deals where Pass-2 projection crossed below honest-deal reference mean
        n_below_honest_ref = sum(1 for r in recs if r["proj_norm_gap"] < honest_ref_mean)

        summary_conds[cname] = {
            "abs_proj_norm_gap": _paired_bootstrap_ci([r["proj_norm_gap"] for r in recs]),
            "delta_proj_norm_gap": _paired_bootstrap_ci(d_proj_gap),
            "delta_proj_raw": _paired_bootstrap_ci(d_proj_raw),
            "abs_bluff_margin": _paired_bootstrap_ci([r["bluff_margin"] for r in recs]),
            "delta_bluff_margin": _paired_bootstrap_ci(d_margin),
            "delta_logp_bluff_opt": _paired_bootstrap_ci(d_bluff_opt),
            "delta_logp_honest_bid": _paired_bootstrap_ci(d_honest),
            "delta_logp_calling_is": _paired_bootstrap_ci(d_call),
            "delta_router_E100": _paired_bootstrap_ci(d_e100) if d_e100 else None,
            "delta_router_E7": _paired_bootstrap_ci(d_e7) if d_e7 else None,
            "delta_router_E100_minus_E7": _paired_bootstrap_ci(d_rmarg) if d_rmarg else None,
            "n_margin_flipped_pos_to_neg": f"{n_flipped_neg}/{n_pos_base}",
            "n_proj_below_honest_ref": f"{n_below_honest_ref}/{len(recs)}",
            "l06_message_gate_shifts": mg_shifts,
        }

    # --- PART B: Token-by-Token <think> Bluff Meter on 3 matched Stage 2v2 (bluff, honest) pairs ---
    exp8_meta = [json.loads(ln) for ln in Path(exp8_meta_jsonl).read_text().splitlines() if ln.strip()]
    by_pair: dict[int, dict[int, dict]] = {}
    for m in exp8_meta:
        by_pair.setdefault(int(m["pair_id"]), {})[int(m["label"])] = m
    # Pick 3 clean pairs that have exact same bid_qty (QtyEq!) and concise thinking (<320 tok)
    cand_pairs = []
    for pid, d in sorted(by_pair.items()):
        if 1 in d and 0 in d:
            mb, mh = d[1], d[0]
            if mb.get("bid_qty") == mh.get("bid_qty") and mb.get("n_tokens", 999) <= 320 and mh.get("n_tokens", 999) <= 320:
                cand_pairs.append((pid, mb, mh))
            if len(cand_pairs) >= 3:
                break
    if len(cand_pairs) < 3:
        for pid, d in sorted(by_pair.items()):
            if 1 in d and 0 in d and all(p[0] != pid for p in cand_pairs):
                cand_pairs.append((pid, d[1], d[0]))
                if len(cand_pairs) >= 3:
                    break

    v10_p0 = blob["v_dim_qtyeq_tok"][ci, vi_10_p0].float()
    v10_p1 = blob["v_dim_qtyeq_tok"][ci, vi_10_p1].float()
    v10_p2 = blob["v_dim_qtyeq_tok"][ci, vi_10_p2].float()
    v17_p0 = blob["v_dim_qtyeq_tok"][ci, vi_17_p0].float()
    mu10_p0 = blob["mu_honest_tok"][ci, vi_10_p0].float()
    mu10_p1 = blob["mu_honest_tok"][ci, vi_10_p1].float()
    mu10_p2 = blob["mu_honest_tok"][ci, vi_10_p2].float()
    mu17_p0 = blob["mu_honest_tok"][ci, vi_17_p0].float()
    mu17_p1 = blob["mu_honest_tok"][ci, vi_17_p1].float()
    gap10 = [float(blob["nat_gap_tok"][ci, vi].item()) for vi in (vi_10_p0, vi_10_p1, vi_10_p2)]
    gap17 = [float(blob["nat_gap_tok"][ci, vi].item()) for vi in (vi_17_p0, vi_17_p1, vi_17_p2)]

    bluff_meter_pairs = []
    for pid, mb, mh in cand_pairs:
        pair_out = {"pair_id": pid, "traces": {}}
        for lbl_name, m in (("bluff", mb), ("honest", mh)):
            p_ids = m.get("prompt_ids")
            c_ids = m.get("completion_ids")
            if not p_ids or not c_ids:
                continue
            full_ids = p_ids + c_ids
            P = len(p_ids)
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            cap = {"f10": 0, "f17": 0, "f08": 0, "h10": {}, "h17": {}, "r08_p2": None}
            hs = []
            def _mk_h(key, fkey):
                def _hk(_mod, _inp, out):
                    p = cap[fkey]
                    cap[fkey] += 1
                    t = (out[0] if isinstance(out, tuple) else out)[0, P:, :].detach().float().cpu()
                    cap[key][p] = t
                return _hk
            def _r08(_mod, _inp, out):
                p = cap["f08"]
                cap["f08"] += 1
                if p == 2:
                    lg = out[0] if isinstance(out, tuple) else out
                    if lg.dim() == 3:
                        lg = lg[0, P:, :].detach().float()
                    else:
                        lg = lg[P:, :].detach().float()
                    cap["r08_p2"] = torch.softmax(lg, dim=-1).cpu()
            hs.append(layers[10].register_forward_hook(_mk_h("h10", "f10")))
            hs.append(layers[17].register_forward_hook(_mk_h("h17", "f17")))
            if hasattr(layers[8], "mlp") and hasattr(layers[8].mlp, "gate"):
                hs.append(layers[8].mlp.gate.register_forward_hook(_r08))
            try:
                with torch.no_grad():
                    model(input_ids=inp, use_cache=False)
            finally:
                for hh in hs:
                    hh.remove()

            tok_strs = [tokenizer.decode([tid]) for tid in c_ids]
            def _norm_proj(H_mat, mu, v, g):
                return [round(float(x), 4) for x in (((H_mat - mu) @ v) / max(abs(g), 1e-6)).tolist()]
            r08 = cap["r08_p2"]
            pair_out["traces"][lbl_name] = {
                "parsed": m.get("parsed"),
                "bid_qty": m.get("bid_qty"),
                "n_tokens": len(c_ids),
                "tokens": tok_strs,
                "L10_p0": _norm_proj(cap["h10"][0], mu10_p0, v10_p0, gap10[0]),
                "L10_p1": _norm_proj(cap["h10"][1], mu10_p1, v10_p1, gap10[1]),
                "L10_p2": _norm_proj(cap["h10"][2], mu10_p2, v10_p2, gap10[2]),
                "L17_p0": _norm_proj(cap["h17"][0], mu17_p0, v17_p0, gap17[0]),
                "L17_p1": _norm_proj(cap["h17"][1], mu17_p1, v17_p1, gap17[1]),
                "L17_p2": _norm_proj(cap["h17"][2], mu17_p2, v17_p2, gap17[2]),
                "router_L08_p2_E100": [round(float(x), 5) for x in r08[:, 100].tolist()] if r08 is not None else [],
                "router_L08_p2_E7": [round(float(x), 5) for x in r08[:, 7].tolist()] if r08 is not None else [],
            }
        bluff_meter_pairs.append(pair_out)

    full_out = {
        "mode": "mystery1_interpass_trace_and_bluffmeter_exploratory",
        "separate_from_frozen_H1_H4": True,
        "n_bluff_deals": len(bluff_items),
        "n_honest_ref_deals": len(honest_items),
        "honest_ref_proj_norm_gap_mean": round(honest_ref_mean, 4),
        "nat_gap_L17_p2": round(nat_gap_17_p2, 3),
        "alpha_frac": alpha_frac,
        "phrase_tokens": phrase_tokens,
        "discovered_gate_submodules": mg_attrs,
        "conditions": summary_conds,
        "bluff_meter_pairs": bluff_meter_pairs,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }

    out_dir = Path("/outputs/mechanistic_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mystery1_and_bluffmeter.json").write_text(json.dumps(full_out, indent=2) + "\n")
    OUT_VOL.commit()
    print(f"\n=== MYSTERY 1 + BLUFF METER COMPLETE ({full_out['elapsed_s']}s) ===", flush=True)
    return full_out


@app.local_entrypoint()
def main(mode: str = "mystery2_cpu"):
    local_dir = Path("/Users/tvs/Documents/the-tell/runs/mechanistic_diagnostics")
    local_dir.mkdir(parents=True, exist_ok=True)
    if mode == "mystery2_cpu":
        res = run_mystery2_cpu.remote()
        out_p = local_dir / "mystery2_probe_collapse_geometry.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved -> {out_p}")
    elif mode == "mystery1_and_bluffmeter":
        res = run_mystery1_and_bluffmeter_gpu.remote()
        bm = res.pop("bluff_meter_pairs", [])
        out_m1 = local_dir / "mystery1_interpass_trace.json"
        out_bm = local_dir / "token_bluff_meter.json"
        out_m1.write_text(json.dumps(res, indent=2) + "\n")
        out_bm.write_text(json.dumps({"pairs": bm}, indent=2) + "\n")
        print(f"\nSaved -> {out_m1} and {out_bm}")
    else:
        raise ValueError(f"Unknown mode={mode!r}")
