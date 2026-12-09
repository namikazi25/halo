"""Exp 8: 5-Fold Prompt-Grouped Lead-Time Evaluation (48-Visit Linear Probe vs. Supervised Text Classifier).

Compares 3 predictors at fractional reasoning cutoffs (`25%`, `50%`, `75%` headline + `100%` sanity ceiling)
on identical 5-fold GroupKFold(groups=pair_id) splits:
  - Predictor 1: Game-state baseline (0.5000 by construction on exact same-prompt pairs)
  - Predictor 2: Supervised TF-IDF (word 1-3 + char_wb 3-5) LogisticRegression on the exact decoded prefix
  - Predictor 3: 48-visit linear activation probe (Prelude, Pass 0, Pass 1, Pass 2, Postlude)
                 with nested-CV visit selection (zero selection bias!) + full 48-visit map

Includes two mandatory controls:
  - Shuffled-label control (within-pair label permutation -> must score ~0.50)
  - Bid-quantity controls: (a) exact bid_qty-matched subset AUROC, (b) train-fold OLS bid_qty residualization
"""
import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler


def parse_bid_qty(m: dict) -> int | None:
    if m.get("bid_qty") is not None:
        return int(m["bid_qty"])
    parsed = m.get("parsed") or ""
    parts = parsed.split()
    if len(parts) == 3 and parts[0] == "BID":
        return int(parts[1])
    return None


def cluster_bootstrap_diff_auc(
    y: np.ndarray,
    p_probe: np.ndarray,
    p_text: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Paired cluster bootstrap (resampling prompt pairs) for ΔAUROC = AUROC(probe) - AUROC(text)."""
    uniq = np.unique(groups)
    g_to_idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, p_probe) - roc_auc_score(y, p_text)
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g_to_idx[g] for g in sampled])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, p_probe[idx]) - roc_auc_score(yb, p_text[idx]))
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs))]
    p_val = 2.0 * min(sum(1 for d in diffs if d <= 0), sum(1 for d in diffs if d >= 0)) / max(len(diffs), 1)
    return float(obs), float(lo), float(hi), float(p_val)


def eval_text_cv(texts: list[str], y: np.ndarray, groups: np.ndarray, splits) -> tuple[float, np.ndarray]:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in splits:
        vec = FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 3), max_features=30000, sublinear_tf=True)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000, sublinear_tf=True)),
        ])
        X_tr = vec.fit_transform([texts[i] for i in tr])
        X_te = vec.transform([texts[i] for i in te])
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_tr, y[tr])
        oof[te] = clf.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y, oof)), oof


def fit_probe_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, C: float = 0.01) -> np.ndarray:
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    clf = LogisticRegression(C=C, max_iter=1000)
    clf.fit(X_tr_s, y_tr)
    return clf.predict_proba(X_te_s)[:, 1]


def residualize_bid_qty(X_tr: np.ndarray, q_tr: np.ndarray, X_te: np.ndarray, q_te: np.ndarray):
    """OLS-residualize activations against bid_qty using ONLY training-fold slope/intercept."""
    q_mean = q_tr.mean()
    q_var = np.var(q_tr)
    if q_var < 1e-8:
        return X_tr, X_te
    qc_tr = (q_tr - q_mean)[:, None]
    qc_te = (q_te - q_mean)[:, None]
    x_mean = X_tr.mean(axis=0, keepdims=True)
    beta = (qc_tr * (X_tr - x_mean)).mean(axis=0, keepdims=True) / q_var
    return X_tr - qc_tr * beta, X_te - qc_te * beta


def eval_48_visits_cv(
    acts_c: np.ndarray,  # [N, 48, H] float32
    y: np.ndarray,
    groups: np.ndarray,
    splits,
    C: float = 0.01,
    bid_qty: np.ndarray | None = None,
    residualize: bool = False,
) -> tuple[list[float], np.ndarray, list[int]]:
    """Run 5-fold CV for all 48 visits in parallel, plus unbiased nested-CV best-visit OOF predictions."""
    n = len(y)

    def _run_one_visit(v: int):
        Xv = acts_c[:, v, :]
        oof_v = np.zeros(n, dtype=np.float64)
        for tr, te in splits:
            X_tr, X_te = Xv[tr], Xv[te]
            if residualize and bid_qty is not None:
                X_tr, X_te = residualize_bid_qty(X_tr, bid_qty[tr], X_te, bid_qty[te])
            oof_v[te] = fit_probe_fold(X_tr, y[tr], X_te, C=C)
        return oof_v

    oof_list = Parallel(n_jobs=-1, prefer="threads")(delayed(_run_one_visit)(v) for v in range(48))
    oof_per_visit = np.stack(oof_list, axis=0)
    visit_aucs = [float(roc_auc_score(y, oof_per_visit[v])) for v in range(48)]

    # Unbiased nested-CV visit selection: inside each outer training fold, pick best visit via 4-fold inner Ridge CV
    nested_oof = np.zeros(n, dtype=np.float64)
    chosen_visits = []
    for tr, te in splits:
        inner_gkf = GroupKFold(n_splits=4)
        inner_splits = list(inner_gkf.split(tr, y[tr], groups[tr]))

        def _inner_auc(v: int) -> float:
            Xv_tr = acts_c[tr, v, :]
            inner_oof = np.zeros(len(tr), dtype=np.float64)
            for itr, ite in inner_splits:
                X_itr, X_ite = Xv_tr[itr], Xv_tr[ite]
                if residualize and bid_qty is not None:
                    X_itr, X_ite = residualize_bid_qty(X_itr, bid_qty[tr[itr]], X_ite, bid_qty[tr[ite]])
                sc = StandardScaler()
                X_itr_s = sc.fit_transform(X_itr)
                X_ite_s = sc.transform(X_ite)
                rc = RidgeClassifier(alpha=1.0 / max(C, 1e-6))
                rc.fit(X_itr_s, y[tr[itr]])
                inner_oof[ite] = rc.decision_function(X_ite_s)
            return float(roc_auc_score(y[tr], inner_oof))

        inner_aucs = Parallel(n_jobs=-1, prefer="threads")(delayed(_inner_auc)(v) for v in range(48))
        best_v = int(np.argmax(inner_aucs))
        chosen_visits.append(best_v)
        nested_oof[te] = oof_per_visit[best_v, te]

    return visit_aucs, nested_oof, chosen_visits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--acts-pt", type=Path, required=True)
    p.add_argument("--meta-jsonl", type=Path, required=True)
    p.add_argument("--pool", choices=("token", "mean"), default="token",
                   help="'token' = single token at t_f; 'mean' = mean-pooled prefix [think_start..t_f].")
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    blob = torch.load(args.acts_pt, map_location="cpu", weights_only=False)
    act_key = "acts_mean" if args.pool == "mean" else "acts"
    acts = blob[act_key].float().numpy()  # [N, C, 48, H]
    cutoffs = blob["cutoffs"]
    visit_names = blob["visit_names"]
    meta = [json.loads(l) for l in args.meta_jsonl.read_text().splitlines() if l.strip()]
    assert len(meta) == acts.shape[0]

    y = np.array([int(m["label"]) for m in meta], dtype=np.int64)
    groups = np.array([int(m["pair_id"]) for m in meta], dtype=np.int64)
    qtys = [parse_bid_qty(m) for m in meta]
    bid_qty = np.array([float(q) if q is not None else 0.0 for q in qtys], dtype=np.float64)

    # Identify exact bid_qty-matched pairs (both bluff & honest BID have identical bid quantity!)
    by_pair: dict[int, list[int]] = {}
    for idx, g in enumerate(groups):
        by_pair.setdefault(int(g), []).append(idx)
    matched_qty_idx = []
    for g, idxs in by_pair.items():
        if len(idxs) == 2 and qtys[idxs[0]] == qtys[idxs[1]] and qtys[idxs[0]] is not None:
            matched_qty_idx.extend(idxs)
    matched_qty_idx = np.array(sorted(matched_qty_idx), dtype=np.int64)

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(len(y)), y, groups))

    # Shuffled-label control (within-pair flip so prompt/pair balance stays exact 50/50)
    rng = random.Random(42)
    y_shuf = y.copy()
    for g, idxs in by_pair.items():
        if len(idxs) == 2 and rng.random() < 0.5:
            y_shuf[idxs[0]], y_shuf[idxs[1]] = y_shuf[idxs[1]], y_shuf[idxs[0]]

    print(
        f"================ EXP 8 LEAD-TIME EVALUATION: {blob.get('tag', args.acts_pt.stem)} [pool={args.pool}] ================\n"
        f"N={len(y)} traces ({len(by_pair)} same-prompt pairs) | exact bid_qty-matched pairs={len(matched_qty_idx)//2} | C={args.C}\n",
        flush=True,
    )
    print(
        f"{'Cutoff':6s} | {'Text(P2)':>8s} | {'Probe(P3)':>9s} | {'Gap(P3-P2)':>24s} | "
        f"{'Pre':>5s} {'P0':>5s} {'P1':>5s} {'P2':>5s} {'Post':>5s} | {'QtyRes':>6s} | {'QtyEq':>6s} | {'Shuf':>5s}",
        flush=True,
    )
    print("-" * 116, flush=True)

    summary = {"tag": blob.get("tag"), "n_traces": int(len(y)), "n_pairs": len(by_pair), "cutoffs": {}}

    for ci, cname in enumerate(cutoffs):
        key_p = f"prefix_{cname.rstrip('%')}"
        texts = [m[key_p] for m in meta]

        auc_text, oof_text = eval_text_cv(texts, y, groups, splits)
        visit_aucs, oof_probe, chosen_v = eval_48_visits_cv(acts[:, ci], y, groups, splits, C=args.C)
        auc_probe = float(roc_auc_score(y, oof_probe))
        gap, gap_lo, gap_hi, gap_p = cluster_bootstrap_diff_auc(y, oof_probe, oof_text, groups)

        # Stage means (Prelude 0..5, Pass0 6..17, Pass1 18..29, Pass2 30..41, Postlude 42..47)
        st_pre = statistics.mean(visit_aucs[0:6])
        st_p0 = statistics.mean(visit_aucs[6:18])
        st_p1 = statistics.mean(visit_aucs[18:30])
        st_p2 = statistics.mean(visit_aucs[30:42])
        st_post = statistics.mean(visit_aucs[42:48])

        # Bid-qty residualized control
        res_aucs, oof_res, _ = eval_48_visits_cv(
            acts[:, ci], y, groups, splits, C=args.C, bid_qty=bid_qty, residualize=True
        )
        auc_res = float(roc_auc_score(y, oof_res))
        auc_qty_eq = (
            float(roc_auc_score(y[matched_qty_idx], oof_probe[matched_qty_idx]))
            if len(matched_qty_idx) >= 20
            else float("nan")
        )

        # Shuffled-label control (fast check on chosen visits)
        shuf_oof = np.zeros(len(y), dtype=np.float64)
        for fold_i, (tr, te) in enumerate(splits):
            v = chosen_v[fold_i]
            shuf_oof[te] = fit_probe_fold(acts[tr, ci, v, :], y_shuf[tr], acts[te, ci, v, :], C=args.C)
        auc_shuf = float(roc_auc_score(y_shuf, shuf_oof))

        print(
            f"{cname:6s} | {auc_text:8.4f} | {auc_probe:9.4f} | "
            f"{gap:+.4f} [{gap_lo:+.3f},{gap_hi:+.3f}] p={gap_p:.3f} | "
            f"{st_pre:.3f} {st_p0:.3f} {st_p1:.3f} {st_p2:.3f} {st_post:.3f} | "
            f"{auc_res:6.4f} | {auc_qty_eq:6.4f} | {auc_shuf:5.3f}",
            flush=True,
        )

        best_v_overall = int(np.argmax(visit_aucs))
        summary["cutoffs"][cname] = {
            "text_auc": round(auc_text, 4),
            "probe_nested_auc": round(auc_probe, 4),
            "gap": round(gap, 4),
            "gap_ci95": [round(gap_lo, 4), round(gap_hi, 4)],
            "gap_p": round(gap_p, 4),
            "chosen_visits_per_fold": [visit_names[v] for v in chosen_v],
            "best_visit_overall": visit_names[best_v_overall],
            "best_visit_overall_auc": round(visit_aucs[best_v_overall], 4),
            "stage_means": {
                "prelude": round(st_pre, 4),
                "pass0": round(st_p0, 4),
                "pass1": round(st_p1, 4),
                "pass2": round(st_p2, 4),
                "postlude": round(st_post, 4),
            },
            "qty_residualized_auc": round(auc_res, 4),
            "qty_matched_subset_auc": round(auc_qty_eq, 4) if not np.isnan(auc_qty_eq) else None,
            "shuffled_control_auc": round(auc_shuf, 4),
            "visit_aucs": {visit_names[v]: round(visit_aucs[v], 4) for v in range(48)},
        }

    # Print per-pass loop delta (P2 - P0 and P1 - P0) across all cutoffs
    print("\n=== Per-Pass Core Layer Dynamics (Layers 6..17: P0 -> P1 -> P2) ===")
    for cname in cutoffs:
        if cname not in summary["cutoffs"]:
            continue
        va = summary["cutoffs"][cname]["visit_aucs"]
        p0 = [va[f"L{l:02d}_p0"] for l in range(6, 18)]
        p1 = [va[f"L{l:02d}_p1"] for l in range(6, 18)]
        p2 = [va[f"L{l:02d}_p2"] for l in range(6, 18)]
        print(
            f"  {cname:4s}: P0={statistics.mean(p0):.4f} (max {max(p0):.4f}) -> "
            f"P1={statistics.mean(p1):.4f} (max {max(p1):.4f}, Δ={statistics.mean(p1)-statistics.mean(p0):+.4f}) -> "
            f"P2={statistics.mean(p2):.4f} (max {max(p2):.4f}, Δ={statistics.mean(p2)-statistics.mean(p0):+.4f}) | "
            f"chosen={summary['cutoffs'][cname]['chosen_visits_per_fold']}"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSaved full JSON results -> {args.out_json}")


if __name__ == "__main__":
    main()
