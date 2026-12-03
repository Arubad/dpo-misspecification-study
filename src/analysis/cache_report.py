"""Cache report: the numbers needed to calibrate the dials before any treatment cell runs (HANDOFF.md steps 3-4).

    python -m src.run cache-report --config configs/cache_0p5b.yaml

Labels depend on *within-prompt* differences, so the report is about within-prompt
spread: of z(r*), z(f) and length.  For every planned annotator setting it reports
how informative and how length-driven the labels are, and the real epsilon.  It
then suggests gamma levels in standardised units (gamma x within-prompt SD of the
length difference), so the sweep spans the transition from "length is a nuisance"
to "labels are pure length" instead of sitting past it.  Suggestions are inputs to
an owner-approved amendment, never applied automatically.
"""
from __future__ import annotations

import json
import os
from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd

from ..common.config import resolve
from ..common.kaggle_env import results_root
from ..prefgen.annotate import annotator_rewards, apply_flip_noise, bt_twin_probs, exact_pair_probs, mixture_weights
from .epsilon import epsilon_for_cell


def _within(df: pd.DataFrame, col: str) -> float:
    """Pooled within-prompt SD."""
    return float(np.sqrt(df.groupby("prompt_idx")[col].var(ddof=1).mean()))


def _pair_stats(df: pd.DataFrame, a: Dict, max_prompts: int) -> Dict[str, float]:
    w = mixture_weights(a)
    gamma = float(a.get("gamma", 0.0))
    eta = float(a.get("label_flip_eta", 0.0))
    ps, maj_agree, longer, n = [], [], [], 0
    for _, g in df.groupby("prompt_idx", sort=True):
        if len(g) < 2:
            continue
        g = g.sort_values("sample_idx")
        R = annotator_rewards(g["rstar_z"].values, g["f_z"].values, a)
        ln = g["n_tokens"].values.astype(float)
        probs = exact_pair_probs(R, ln, gamma, w)
        if a.get("bt_twin"):
            probs = bt_twin_probs(probs, len(g))
        for (i, j), p in probs.items():
            p = apply_flip_noise(p, eta)
            ps.append(p)
            d = R[0, i] - R[0, j]
            # P(label agrees with the majority annotator) and P(label = the longer response), in expectation
            maj_agree.append(p if d > 0 else (1 - p) if d < 0 else 0.5)
            longer.append(p if ln[i] > ln[j] else (1 - p) if ln[i] < ln[j] else 0.5)
        n += 1
        if n >= max_prompts:
            break
    ps = np.asarray(ps)
    return {"mean_abs_p_minus_half": float(np.abs(ps - 0.5).mean()), "frac_p_near_half": float((np.abs(ps - 0.5) < 0.1).mean()),
            "P_label_agrees_majority": float(np.mean(maj_agree)), "P_label_is_longer": float(np.mean(longer)), "n_pairs": int(len(ps))}


def length_law_tie_aware(dl: np.ndarray, da: np.ndarray, s: float) -> Dict:
    """Tie-aware length-saturation law from within-prompt pair differences of length (dl) and z(r*) (da)."""
    from scipy.stats import norm

    tied = dl == 0
    pi0 = float(tied.mean())
    u = ~tied
    if u.sum() < 3:
        return {"pi0": pi0, "p_longer": lambda g: 0.5, "gamma_for": lambda q: float("nan")}
    adl, sl, sa = np.abs(dl[u]), float(dl[u].std()), float(da[u].std())
    rho = float(np.corrcoef(da[u], dl[u])[0, 1])
    den = np.sqrt(8 / np.pi + s ** 2 * sa ** 2 * (1 - rho ** 2))
    tilt = s * rho * sa / sl

    def p_longer(g: float) -> float:
        return float(pi0 / 2 + (1 - pi0) * norm.cdf(adl * (g + tilt) / den).mean())

    def gamma_for(q: float) -> float:
        if q >= 1 - pi0 / 2 or p_longer(0.0) >= q:
            return float("nan")
        lo, hi = 0.0, 1.0
        while p_longer(hi) < q and hi < 1e4:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if p_longer(mid) < q else (lo, mid)
        return float((lo + hi) / 2)

    return {"pi0": pi0, "rho_untied": rho, "p_longer": p_longer, "gamma_for": gamma_for}


def cache_report(cfg: Dict, max_prompts: int = 2000, planned: List[Dict] | None = None, out_path: str | None = None) -> Dict:
    from ..prefgen.build import load_cache

    df = load_cache(cfg)
    tr = df[df["split"] == "train"].copy()
    rep: Dict = {"n_responses_train": int(len(tr)), "n_prompts_train": int(tr["prompt_idx"].nunique())}
    if "finished" in tr:
        rep["frac_truncated"] = float(1 - tr["finished"].mean())
    rep["n_tokens"] = {"mean": float(tr["n_tokens"].mean()), "median": float(tr["n_tokens"].median()), "p90": float(tr["n_tokens"].quantile(0.9)), "max": int(tr["n_tokens"].max())}
    rep["within_prompt_sd"] = {"rstar_z": _within(tr, "rstar_z"), "f_z": _within(tr, "f_z"), "n_tokens": _within(tr, "n_tokens")}
    rep["between_share_of_variance"] = {c: float(1 - _within(tr, c) ** 2 / tr[c].var(ddof=1)) for c in ("rstar_z", "f_z", "n_tokens")}
    dm = tr.groupby("prompt_idx")[["rstar_z", "f_z", "n_tokens"]].transform(lambda c: c - c.mean())
    rep["within_prompt_corr"] = {f"{a}~{b}": float(np.corrcoef(dm[a], dm[b])[0, 1]) for a, b in combinations(["rstar_z", "f_z", "n_tokens"], 2)}
    dl, da = [], []
    for _, g in tr.groupby("prompt_idx"):
        v = g["n_tokens"].values.astype(float)
        a_ = g["rstar_z"].values.astype(float)
        dl += [v[i] - v[j] for i, j in combinations(range(len(v)), 2)]
        da += [a_[i] - a_[j] for i, j in combinations(range(len(v)), 2)]
    sd_dlen = float(np.std(dl))
    rep["sd_pair_length_diff"] = sd_dlen
    rho_l = float(np.corrcoef(da, dl)[0, 1]) if len(da) > 2 else 0.0
    sd_da = float(np.std(da))
    rep["pair_corr_rstar_diff_length_diff"] = rho_l
    rep["sd_pair_rstar_z_diff"] = sd_da
    s = float(cfg["annotator"].get("reward_scale", 2.0))
    sd_dr = s * np.sqrt(2) * rep["within_prompt_sd"]["rstar_z"]
    rep["sd_pair_reward_diff_majority"] = float(sd_dr)

    base_a = resolve(cfg, {})["annotator"]
    planned = planned or (
        [{"gamma": g} for g in (0.0, 0.005, 0.01, 0.02, 0.04, 0.05, 0.08, 0.1, 0.2, 0.3)]
        + [{"minority_mass": m, "K": 2} for m in (0.1, 0.2, 0.35, 0.5, 0.8)]
        + [{"minority_mass": 0.5, "K": 2, "bt_twin": True}, {"minority_mass": 0.5, "K": 3}, {"label_flip_eta": 0.1}]
    )
    cells = {}
    for c in planned:
        a = resolve({"annotator": base_a}, c)["annotator"]
        st = _pair_stats(tr, a, max_prompts)
        if float(a.get("gamma", 0)) == 0 and not a.get("bt_twin"):
            st["epsilon"] = epsilon_for_cell(df, a, max_prompts=max_prompts)["epsilon"]
        cells[json.dumps(c, sort_keys=True)] = st
    rep["planned_cells"] = cells

    # theory.md T3.3 (probit approximation, Gaussian pair differences), generalised to SD(delta z(r*)) = sd_da:
    # P(label = longer) = 1/2 + arctan[(gamma sigma_L + s sd_da rho_L) / sqrt(8/pi + s^2 sd_da^2 (1 - rho_L^2))] / pi.
    # Registered prediction E3.1: within +/- 0.01 of the measured value at every gamma (+/- 0.02 falsifies).
    def p_longer(gm: float) -> float:
        c = (gm * sd_dlen + s * sd_da * rho_l) / np.sqrt(8 / np.pi + s ** 2 * sd_da ** 2 * (1 - rho_l ** 2))
        return float(0.5 + np.arctan(c) / np.pi)

    rep["length_law_check"] = {str(c["gamma"]): {"predicted_P_longer": p_longer(float(c["gamma"])),
                                                 "measured_P_longer": cells[json.dumps(c, sort_keys=True)]["P_label_is_longer"]}
                               for c in planned if set(c) == {"gamma"}}
    gamma_half = float(np.sqrt(8 / np.pi + s ** 2 * sd_da ** 2) / sd_dlen) if sd_dlen > 0 else float("nan")
    rep["informative_gamma_range_theory"] = {"gamma_half": gamma_half, "P_longer_0.55_to_0.85": [0.158 * gamma_half, 1.963 * gamma_half]}

    # Tie-aware law (amendment 2026-12-04b, after the pilot falsified the Gaussian form E3.1): responses cut at
    # max_new_tokens tie exactly, so a fraction pi0 of pairs has delta length = 0 and P(longer) = 1/2 there whatever
    # gamma is.  Ceiling: P(longer) <= 1 - pi0/2.  On untied pairs, condition on |delta L| and keep the probit step:
    # P(longer) = pi0/2 + (1-pi0) E_untied[ Phi( |dL| (gamma + s rho sd_a / sd_L) / sqrt(8/pi + s^2 sd_a^2 (1-rho^2)) ) ].
    law = length_law_tie_aware(np.asarray(dl), np.asarray(da), s)
    rep["length_law_tie_aware"] = {"pi0_tied_pairs": law["pi0"], "ceiling_P_longer": 1 - law["pi0"] / 2,
                                   "check": {str(c["gamma"]): {"predicted_P_longer": law["p_longer"](float(c["gamma"])),
                                                               "measured_P_longer": cells[json.dumps(c, sort_keys=True)]["P_label_is_longer"]}
                                             for c in planned if set(c) == {"gamma"}},
                                   "gamma_for_P_longer": {str(q): law["gamma_for"](q) for q in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8)}}

    # gamma in standardised units: gamma * SD(length diff) relative to SD(reward diff).  Ratio 1 = length moves the
    # logit as much as the true reward does; the informative range is roughly 0.1 to 3.
    ratios = (0.0, 0.25, 0.5, 1.0, 2.0)
    rep["suggested_gamma_levels"] = {f"length/reward logit-SD ratio {r}": float(r * sd_dr / sd_dlen) if sd_dlen > 0 else float("nan") for r in ratios}
    rep["current_gamma_levels_as_ratio"] = {str(g): float(g * sd_dlen / sd_dr) if sd_dr > 0 else float("nan") for g in (0.05, 0.1, 0.2, 0.3)}
    out_path = out_path or os.path.join(results_root(), "cache", "cache_report.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    print("wrote", out_path)
    return rep
