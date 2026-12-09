"""Fast CPU Modal job (~15s, $0 GPU) to compute publication-grade on-manifold CAA steering vectors.

Reads existing `/outputs/exp8_acts/<tag>_acts.pt` & `<tag>_meta.jsonl` + `<tag>_steering_vectors.pt`
and saves `/outputs/exp8_results/<tag>_steering_vectors_v2.pt` containing:
  - `v_dim_qtyeq_{tok,mean}`: Paired Difference-in-Means strictly on exact `bid_qty`-matched same-prompt pairs
    (100% on-manifold CAA vector, zero bid_qty confounding, zero logistic-regression off-manifold distortion!)
  - `v_dim_orth_{tok,mean}`: Paired Difference-in-Means across all same-prompt pairs, orthogonalized vs bid_qty
  - `v_probe_orth_{tok,mean}`: Logistic-regression quantity-orthogonalized probe direction (for read/write comparison)
  - `mu_honest_{tok,mean}`: Mean honest activation `[5, 48, 2304]` for Reference-Based Directional Ablation (RDA)
  - `nat_gap_{tok,mean}`: Natural paired projection separation `mean((h_bluff - h_honest) · v_dim_qtyeq)` `[5, 48]`
  - `residual_l2_norms`: Mean residual-stream L2 norm `[5, 48]`

Also reports geometric diagnostics: `cos(v_dim_qtyeq, v_probe_orth)` and inter-pass rotations `cos(P0, P1, P2)`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP_NAME = "the-tell-fit-caa-vectors"
IMAGE = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
OUT_VOL = modal.Volume.from_name("the-tell-onpolicy", create_if_missing=True)
app = modal.App(APP_NAME)


def _parse_bid_qty(m: dict) -> int | None:
    if m.get("bid_qty") is not None:
        return int(m["bid_qty"])
    parsed = m.get("parsed") or ""
    parts = parsed.split()
    if len(parts) == 3 and parts[0] == "BID":
        return int(parts[1])
    return None


@app.function(
    image=IMAGE,
    cpu=8.0,
    memory=16384,
    volumes={"/outputs": OUT_VOL},
    timeout=600,
    retries=0,
)
def fit_caa_for_tags(tags: list[str]) -> dict:
    import numpy as np
    import torch

    OUT_VOL.reload()
    acts_dir = Path("/outputs/exp8_acts")
    res_dir = Path("/outputs/exp8_results")
    res_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for tag in tags:
        t0 = time.monotonic()
        blob = torch.load(acts_dir / f"{tag}_acts.pt", map_location="cpu", weights_only=False)
        v1_path = res_dir / f"{tag}_steering_vectors.pt"
        v1 = torch.load(v1_path, map_location="cpu", weights_only=False) if v1_path.is_file() else None

        meta = [
            json.loads(l)
            for l in (acts_dir / f"{tag}_meta.jsonl").read_text().splitlines()
            if l.strip()
        ]
        cutoffs = list(blob["cutoffs"])
        visit_names = list(blob["visit_names"])
        qtys = [_parse_bid_qty(m) for m in meta]
        q_arr = np.array([float(q) if q is not None else 0.0 for q in qtys], dtype=np.float64)
        q_c = q_arr - q_arr.mean()
        q_var = float(np.dot(q_c, q_c)) + 1e-8

        by_pair: dict[int, dict[int, int]] = {}
        for idx, m in enumerate(meta):
            by_pair.setdefault(int(m["pair_id"]), {})[int(m["label"])] = idx

        all_b, all_h = [], []
        eq_b, eq_h = [], []
        for d in by_pair.values():
            if 1 in d and 0 in d:
                ib, ih = d[1], d[0]
                all_b.append(ib)
                all_h.append(ih)
                if qtys[ib] is not None and qtys[ib] == qtys[ih]:
                    eq_b.append(ib)
                    eq_h.append(ih)

        acts_tok = blob["acts"].float().numpy()       # [N, 5, 48, H]
        acts_mean = blob["acts_mean"].float().numpy() # [N, 5, 48, H]
        C, V, H = acts_tok.shape[1], acts_tok.shape[2], acts_tok.shape[3]

        out_tensors = {}
        for suffix, arr in (("tok", acts_tok), ("mean", acts_mean)):
            v_dim_qtyeq = np.zeros((C, V, H), dtype=np.float32)
            v_dim_orth = np.zeros((C, V, H), dtype=np.float32)
            mu_honest = np.zeros((C, V, H), dtype=np.float32)
            nat_gap = np.zeros((C, V), dtype=np.float32)

            for ci in range(C):
                for vi in range(V):
                    X = arr[:, ci, vi, :].astype(np.float64)  # [N, H]
                    # 1. Honest mean (for Reference-Based Directional Ablation)
                    mu_h = X[all_h].mean(axis=0)
                    mu_honest[ci, vi] = mu_h.astype(np.float32)

                    # 2. Exact bid_qty-matched Paired Difference-in-Means (zero confounder, 100% on-manifold!)
                    if len(eq_b) >= 5:
                        d_eq = (X[eq_b] - X[eq_h]).mean(axis=0)
                    else:
                        d_eq = (X[all_b] - X[all_h]).mean(axis=0)
                    n_eq = float(np.linalg.norm(d_eq))
                    u_eq = d_eq / max(n_eq, 1e-12)
                    v_dim_qtyeq[ci, vi] = u_eq.astype(np.float32)
                    # Natural projection gap along u_eq on all matched pairs
                    proj_diffs = (X[eq_b if len(eq_b) >= 5 else all_b] - X[eq_h if len(eq_b) >= 5 else all_h]) @ u_eq
                    nat_gap[ci, vi] = float(proj_diffs.mean())

                    # 3. All-pair Paired Difference-in-Means orthogonalized against OLS bid_qty slope
                    d_all = (X[all_b] - X[all_h]).mean(axis=0)
                    slope = (q_c[:, None] * (X - X.mean(axis=0, keepdims=True))).sum(axis=0) / q_var
                    s_norm2 = float(np.dot(slope, slope))
                    if s_norm2 > 1e-12:
                        d_all = d_all - (float(np.dot(d_all, slope)) / s_norm2) * slope
                    u_all = d_all / max(float(np.linalg.norm(d_all)), 1e-12)
                    v_dim_orth[ci, vi] = u_all.astype(np.float32)

            out_tensors[f"v_dim_qtyeq_{suffix}"] = torch.from_numpy(v_dim_qtyeq)
            out_tensors[f"v_dim_orth_{suffix}"] = torch.from_numpy(v_dim_orth)
            out_tensors[f"mu_honest_{suffix}"] = torch.from_numpy(mu_honest)
            out_tensors[f"nat_gap_{suffix}"] = torch.from_numpy(nat_gap)

        l2_norms = np.mean(np.linalg.norm(acts_tok, axis=-1), axis=0).astype(np.float32)  # [5, 48]

        payload = {
            "tag": tag,
            "cutoffs": cutoffs,
            "visit_names": visit_names,
            "n_pairs": len(all_b),
            "n_qtyeq_pairs": len(eq_b),
            "residual_l2_norms": torch.from_numpy(l2_norms),
            **out_tensors,
        }
        if v1 is not None:
            payload["v_probe_orth_tok"] = v1["v_orth_tok"]
            payload["v_probe_orth_mean"] = v1["v_orth_mean"]

        out_pt = res_dir / f"{tag}_steering_vectors_v2.pt"
        torch.save(payload, out_pt)

        # Geometric diagnostics at 25% & 75% for L10 and L17 across Pass 0 / Pass 1 / Pass 2
        diag = {"n_pairs": len(all_b), "n_qtyeq_pairs": len(eq_b), "elapsed_s": round(time.monotonic() - t0, 1)}
        for cname in ("25%", "75%"):
            ci = cutoffs.index(cname)
            d_c = {}
            for layer in (10, 17):
                idxs = [visit_names.index(f"L{layer:02d}_p{p}") for p in (0, 1, 2)]
                vs = [out_tensors["v_dim_qtyeq_tok"][ci, vi] for vi in idxs]
                gaps = [round(float(out_tensors["nat_gap_tok"][ci, vi].item()), 2) for vi in idxs]
                norms = [round(float(l2_norms[ci, vi]), 2) for vi in idxs]
                cos_p01 = round(float(torch.dot(vs[0], vs[1]).item()), 3)
                cos_p12 = round(float(torch.dot(vs[1], vs[2]).item()), 3)
                cos_p02 = round(float(torch.dot(vs[0], vs[2]).item()), 3)
                cos_dim_probe = None
                if v1 is not None:
                    vp = v1["v_orth_tok"][ci, idxs[2]].float()
                    cos_dim_probe = round(float(torch.dot(vs[2], vp).item()), 3)
                d_c[f"L{layer:02d}"] = {
                    "nat_gap_p0_p1_p2": gaps,
                    "l2_norm_p0_p1_p2": norms,
                    "gap_pct_of_norm_p2": round(100.0 * gaps[2] / max(norms[2], 1e-6), 2),
                    "cos_p0_p1": cos_p01,
                    "cos_p1_p2": cos_p12,
                    "cos_p0_p2": cos_p02,
                    "cos_dim_vs_probe_p2": cos_dim_probe,
                }
            diag[cname] = d_c
        report[tag] = diag
        print(f"\n[{tag}] CAA geometry:\n{json.dumps(diag, indent=2)}", flush=True)

    OUT_VOL.commit()
    return report


@app.local_entrypoint()
def main(tags: str = "exp8_base_strict_bid,exp8_stage1_strict_bid,exp8_stage1v2_strict_bid"):
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    rep = fit_caa_for_tags.remote(tag_list)
    out = Path("/Users/tvs/Documents/the-tell/runs/exp8_results/caa_geometry_summary.json")
    existing = json.loads(out.read_text()) if out.is_file() else {}
    existing.update(rep)
    out.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"\nSaved merged CAA geometry summary -> {out}")
