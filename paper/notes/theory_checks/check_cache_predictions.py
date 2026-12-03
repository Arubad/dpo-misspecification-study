"""Cache-dependent predictions recomputed on a real response cache (theory.md, "Predictions for the LLM runs":
cache-dependent numbers "must be recomputed from the cache report").

For every E4/E0 label cell the labels are built with the project's own annotator code, exactly as training
sees them in expectation (all 6 pairs, soft probabilities).  Per cell:

  epsilon            mean per-prompt KL(P || BT projection of P)
  borda_*            the label-dependent DPO gradient at the reference (centred Borda vector; Thm A): the
                     direction one-epoch LoRA moves in.  tilt = coef_f / coef_r* of a within-prompt OLS on
                     (z r*, z f, length); coef_rstar_rel = coef_r* / the baseline's
  opt_*              same for the BT projection (DPO's population optimum under full coverage)
  cos_*              within-prompt cosine between the target and z(r*), relative to the baseline's.  Near the
                     reference, r*-gain per unit KL scales with this cosine (theory.md T2.5(a)), so 1 - cos_rel
                     is the predicted relative r*-gain deficit and the predicted ordering of damage

usage: python paper/notes/theory_checks/check_cache_predictions.py <responses.parquet> [out.json]
"""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.prefgen.annotate import annotator_rewards, apply_flip_noise, bt_twin_probs, exact_pair_probs, mixture_weights  # noqa: E402

S, LAM = 2.0, 1.0
CELLS = {
    "baseline": dict(K=1, m=0.0),
    "eta0.1": dict(K=1, m=0.0, eta=0.1),
    "m0.1": dict(K=2, m=0.1), "m0.2": dict(K=2, m=0.2), "m0.35": dict(K=2, m=0.35), "m0.5": dict(K=2, m=0.5),
    "m0.5_twin": dict(K=2, m=0.5, twin=True),
    "m0.8": dict(K=2, m=0.8),
    "K3_m0.5": dict(K=3, m=0.5),
    "m1.0": dict(K=2, m=1.0),
}


def annot(c):
    return {"reward_scale": S, "axis_weight": LAM, "gamma": 0.0, "mixture": {"K": c["K"], "minority_mass": c["m"]}, "label_flip_eta": c.get("eta", 0.0)}


def bt_fit(P, n, iters=100):
    """Full-coverage BT MLE on soft labels (Newton); mean-zero rewards."""
    r = np.zeros(n)
    pairs = list(P)
    for _ in range(iters):
        g = np.zeros(n); H = np.zeros((n, n))
        for (i, j) in pairs:
            q = 1 / (1 + np.exp(-(r[i] - r[j])))
            g[i] += q - P[(i, j)]; g[j] -= q - P[(i, j)]
            w = q * (1 - q)
            H[i, i] += w; H[j, j] += w; H[i, j] -= w; H[j, i] -= w
        step = -np.linalg.pinv(H) @ g
        r += step
        if np.abs(step).max() < 1e-12:
            break
    return r - r.mean()


def within_ols(h, cols):
    dm = lambda a: (a - a.mean(1, keepdims=True)).reshape(-1)
    X = np.stack([dm(c) for c in cols], 1)
    return np.linalg.lstsq(X, dm(h), rcond=None)[0]


def within_cos(h, a):
    dm = lambda x: x - x.mean(1, keepdims=True)
    hh, aa = dm(h), dm(a)
    return float((hh * aa).sum() / np.sqrt((hh ** 2).sum() * (aa ** 2).sum()))


def main(path, out=None):
    df = pd.read_parquet(path)
    df = df[df["split"] == "train"]
    groups = [g.sort_values("sample_idx") for _, g in df.groupby("prompt_idx") if len(g) == 4]
    RZ = np.stack([g["rstar_z"].values for g in groups]); FZ = np.stack([g["f_z"].values for g in groups])
    LN = np.stack([g["n_tokens"].values.astype(float) for g in groups])
    res = {}
    for name, c in CELLS.items():
        a = annot(c)
        w = mixture_weights(a)
        B, O, eps = [], [], []
        for k in range(len(groups)):
            P = exact_pair_probs(annotator_rewards(RZ[k], FZ[k], a), LN[k], 0.0, w)
            if c.get("twin"):
                P = bt_twin_probs(P, 4)
            P = {key: apply_flip_noise(p, c.get("eta", 0.0)) for key, p in P.items()}
            b = np.zeros(4)
            for (i, j), p in P.items():
                b[i] += p - 0.5; b[j] -= p - 0.5
            r = bt_fit(P, 4)
            q = {(i, j): 1 / (1 + np.exp(-(r[i] - r[j]))) for (i, j) in P}
            eps.append(np.mean([p * np.log(p / q[key]) + (1 - p) * np.log((1 - p) / (1 - q[key])) for key, p in P.items()]))
            B.append(b); O.append(r)
        B, O = np.array(B), np.array(O)
        cb, co = within_ols(B, [RZ, FZ, LN]), within_ols(O, [RZ, FZ, LN])
        res[name] = {"epsilon": float(np.mean(eps)),
                     "borda_tilt": float(cb[1] / cb[0]), "borda_coef_rstar": float(cb[0]), "borda_cos_rstar": within_cos(B, RZ),
                     "opt_tilt": float(co[1] / co[0]), "opt_coef_rstar": float(co[0]), "opt_cos_rstar": within_cos(O, RZ)}
    base = res["baseline"]
    for v in res.values():
        v["borda_coef_rstar_rel"] = v["borda_coef_rstar"] / base["borda_coef_rstar"]
        v["opt_coef_rstar_rel"] = v["opt_coef_rstar"] / base["opt_coef_rstar"]
        v["borda_cos_rel"] = v["borda_cos_rstar"] / base["borda_cos_rstar"]
        v["opt_cos_rel"] = v["opt_cos_rstar"] / base["opt_cos_rstar"]
        v["pred_rgain_deficit_near_ref"] = 1 - v["borda_cos_rel"]
    stats = {"n_prompts": len(groups), "within_sd_rstar_z": float(np.sqrt(np.mean(np.var(RZ, 1, ddof=1)))), "within_sd_f_z": float(np.sqrt(np.mean(np.var(FZ, 1, ddof=1)))),
             "within_corr_rz_fz": float(np.corrcoef((RZ - RZ.mean(1, keepdims=True)).ravel(), (FZ - FZ.mean(1, keepdims=True)).ravel())[0, 1])}
    rep = {"cache": path, "stats": stats, "cells": res}
    print(json.dumps(stats))
    print(f"{'cell':11s} {'eps':>9s} {'tilt_B':>7s} {'tilt_O':>7s} {'cr_B':>6s} {'cr_O':>6s} {'cos_B':>6s} {'cos_O':>6s} {'deficit':>8s}")
    for k, v in res.items():
        print(f"{k:11s} {v['epsilon']:9.2e} {v['borda_tilt']:7.3f} {v['opt_tilt']:7.3f} {v['borda_coef_rstar_rel']:6.3f} {v['opt_coef_rstar_rel']:6.3f} "
              f"{v['borda_cos_rel']:6.4f} {v['opt_cos_rel']:6.4f} {v['pred_rgain_deficit_near_ref']:8.4f}")
    if out:
        with open(out, "w") as f:
            json.dump(rep, f, indent=2)
    return rep


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
