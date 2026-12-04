"""Label-only predictions of what DPO learns from a label cell (paper/notes/theory.md Thm A, T2.5; amendment 2026-12-04c).

For DPO the labels enter only through the weighted Borda vector (Thm A), so the cache alone determines, before
any training:

  borda_*  the label-dependent gradient at the reference (centred Borda vector): the direction one-epoch LoRA moves
  opt_*    the full-coverage BT projection (DPO's population optimum on these responses)

Per cell: tilt = coef_f / coef_r* of the within-prompt OLS on (z r*, z f, length) (the same regression the evaluation
runs on the trained policy's implicit reward); cos_rstar = within-prompt cosine with z(r*); and the predicted
near-reference r*-gain deficit 1 - cos_rstar(cell) / cos_rstar(baseline).  Near the reference, r*-gain per unit KL is
proportional to that cosine, so the deficit predicts the ordering (and roughly the size) of each cell's damage.
Expectations over labels: all K(K-1)/2 pairs with soft probabilities.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from ..prefgen.annotate import annotator_rewards, apply_flip_noise, bt_twin_probs, exact_pair_probs, mixture_weights
from .epsilon import bt_projection_one_prompt


def _within_ols(h: np.ndarray, cols) -> np.ndarray:
    dm = lambda a: (a - a.mean(1, keepdims=True)).reshape(-1)
    X = np.stack([dm(c) for c in cols], 1)
    return np.linalg.lstsq(X, dm(h), rcond=None)[0]


def _within_cos(h: np.ndarray, a: np.ndarray) -> float:
    hh, aa = h - h.mean(1, keepdims=True), a - a.mean(1, keepdims=True)
    return float((hh * aa).sum() / np.sqrt((hh ** 2).sum() * (aa ** 2).sum()))


def _targets(RZ, FZ, LN, annot: Dict):
    w = mixture_weights(annot)
    eta = float(annot.get("label_flip_eta", 0.0))
    n = RZ.shape[1]
    B, O = np.zeros_like(RZ), np.zeros_like(RZ)
    for k in range(RZ.shape[0]):
        P = exact_pair_probs(annotator_rewards(RZ[k], FZ[k], annot), LN[k], float(annot.get("gamma", 0.0)), w)
        if annot.get("bt_twin"):
            P = bt_twin_probs(P, n)
        P = {key: apply_flip_noise(p, eta) for key, p in P.items()}
        for (i, j), p in P.items():
            B[k, i] += p - 0.5
            B[k, j] -= p - 0.5
        _, r = bt_projection_one_prompt(P, n)
        O[k] = np.asarray(r, dtype=float) - np.mean(r)
    return B, O


def target_geometry_for_cell(responses: pd.DataFrame, annot: Dict, max_prompts: int = 2000) -> Dict[str, float]:
    df = responses[responses["split"] == "train"] if "split" in responses else responses
    sizes = df.groupby("prompt_idx").size()
    K = int(sizes.mode().iloc[0])
    keep = sorted(sizes[sizes == K].index)[:max_prompts]
    d = df[df["prompt_idx"].isin(keep)].sort_values(["prompt_idx", "sample_idx"])
    RZ = d["rstar_z"].values.reshape(-1, K).astype(float)
    FZ = d["f_z"].values.reshape(-1, K).astype(float)
    LN = d["n_tokens"].values.reshape(-1, K).astype(float)
    base_annot = dict(annot, mixture={"K": 1, "minority_mass": 0.0}, label_flip_eta=0.0, bt_twin=False, gamma=0.0)
    Bb, Ob = _targets(RZ, FZ, LN, base_annot)
    B, O = _targets(RZ, FZ, LN, annot)
    cb, co = _within_ols(B, [RZ, FZ, LN]), _within_ols(O, [RZ, FZ, LN])
    cbb, cob = _within_ols(Bb, [RZ, FZ, LN]), _within_ols(Ob, [RZ, FZ, LN])
    cos_b, cos_o = _within_cos(B, RZ), _within_cos(O, RZ)
    cos_bb, cos_ob = _within_cos(Bb, RZ), _within_cos(Ob, RZ)
    return {"n_prompts": int(RZ.shape[0]),
            "borda_tilt": float(cb[1] / cb[0]), "opt_tilt": float(co[1] / co[0]),
            "borda_coef_rstar_rel": float(cb[0] / cbb[0]), "opt_coef_rstar_rel": float(co[0] / cob[0]),
            "borda_cos_rel": cos_b / cos_bb, "opt_cos_rel": cos_o / cos_ob,
            "pred_rgain_deficit_near_ref": 1.0 - cos_b / cos_bb, "pred_rgain_deficit_opt": 1.0 - cos_o / cos_ob,
            # fixed training budget (theory.md T2.8, amendment 2026-12-04h): after one epoch the policy has moved by a
            # displacement linear in the Borda target, so the r* gain scales with the raw projection <b, r*> (direction
            # *and* norm) and the KL with the squared norm (exact for the eta control; isotropic-kernel approximation otherwise)
            **_fixed_step(B, Bb, RZ)}


def _fixed_step(B: np.ndarray, Bb: np.ndarray, RZ: np.ndarray) -> Dict[str, float]:
    c = lambda a: a - a.mean(1, keepdims=True)
    proj = float((c(B) * c(RZ)).sum() / (c(Bb) * c(RZ)).sum())
    norm = float(np.sqrt((c(B) ** 2).sum() / (c(Bb) ** 2).sum()))
    return {"borda_proj_rstar_rel": proj, "borda_norm_rel": norm,
            "pred_rgain_deficit_fixed_step": 1.0 - proj, "pred_kl_rel_fixed_step": norm ** 2}
