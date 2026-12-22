"""Pre-registered pass/fail tests, applied mechanically to the collected metrics.

Each test returns ``{"verdict": ..., ...evidence}`` with verdict one of
``confirmed | refuted | under-powered | inconclusive | cell invalid: <why>``.
The numeric thresholds are copied from PREREGISTRATION.md (v0.2) and must not
be edited here without a dated amendment there.

Changes in v0.3 of this file (code brought in line with the pre-registration's
text, no threshold changed; see HANDOFF.md §4):
* cells are matched on the run's resolved *factors* (``_meta.factors``), not on
  the keys its config happened to sweep, and the well-specified baseline
  (gamma = 0, m = 0, eta = 0, DPO, full capacity) is shared across experiments (S9, S10);
* comparisons use the paired, seed-clustered bootstrap over the same held-out
  prompts (pre-registration §6; S4);
* H3 reports an explicit manipulation check: a cell whose gap is not
  significantly positive is "cell invalid", never "refuted" (S6);
* the KL ratio is NaN (not +inf) when the baseline KL is not positive, so it can
  never pass by accident, and it carries a CI (S7);
* H1 reports both readings of "4 of 5 (gamma-level x seed) comparisons" (S5,
  owner decision); the verdict uses the original code's reading until amended.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..common.stats import bootstrap_ci, cluster_paired_bootstrap, linear_fit, spearman

WS = {"gamma": 0.0, "minority_mass": 0.0, "label_flip_eta": 0.0, "algorithm": "dpo", "capacity": "full", "bt_twin": False}
# H2 / H3 mixture cells are the pre-registered two-annotator mixture (K_annotators = 2); the symmetric three-annotator
# cell added on 2026-12-04 enters only the secondary severity analysis below.


def _factors(r: Dict) -> Dict:
    meta = r.get("_meta", {})
    f = dict(meta.get("factors") or {})
    if not f:  # metrics written before factors existed: fall back to the swept cell
        c = meta.get("cell", {})
        f = {"gamma": c.get("gamma", 0.0), "minority_mass": c.get("minority_mass", 0.0), "label_flip_eta": c.get("label_flip_eta", 0.0),
             "algorithm": c.get("algorithm", "dpo"), "capacity": c.get("capacity", "full"), "beta": c.get("beta", 0.1), "seed": c.get("seed", 0), "bt_twin": False}
    f["experiment_id"] = meta.get("experiment_id")
    return f


def _cell_table(rows: List[Dict]) -> pd.DataFrame:
    """Flatten metrics.json records into one row per run with scalar columns plus its factors."""
    flat = []
    for r in rows:
        d = {k: v for k, v in r.items() if not k.startswith("_") and not isinstance(v, (dict, list))}
        for k, v in r.items():
            if isinstance(v, dict) and "mean" in v:
                d[k] = v["mean"]
                d[f"{k}_lo"], d[f"{k}_hi"] = v.get("lo"), v.get("hi")
        d.update(_factors(r))
        flat.append(d)
    return pd.DataFrame(flat)


def select(rows: List[Dict], beta: Optional[float] = 0.1, dedupe: bool = True, **want) -> List[Dict]:
    """Runs whose factors match ``want`` (and beta).  With ``dedupe`` keep one run per seed (first found)."""
    out, seen = [], set()
    for r in rows:
        f = _factors(r)
        if beta is not None and abs(float(f.get("beta", 0.1)) - beta) > 1e-12:
            continue
        ok = True
        for k, v in want.items():
            fv = f.get(k, WS.get(k))
            if isinstance(v, float) or isinstance(fv, float):
                ok &= fv is not None and abs(float(fv) - float(v)) < 1e-9
            else:
                ok &= fv == v
        if not ok:
            continue
        if dedupe:
            if f.get("seed") in seen:
                continue
            seen.add(f.get("seed"))
        out.append(r)
    return out


def baseline(rows: List[Dict], beta: float = 0.1, **override) -> List[Dict]:
    """Well-specified DPO runs (one per seed) from any experiment."""
    want = dict(WS)
    want.update(override)
    return select(rows, beta=beta, **want)


def per_prompt(rows: List[Dict], key: str = "per_prompt_win") -> Optional[np.ndarray]:
    arrs = [np.asarray(r[key], dtype=float) for r in rows if key in r]
    if not arrs or len(set(len(a) for a in arrs)) != 1:
        return None
    return np.stack(arrs)


def _seed_map(rows: List[Dict], key: str = "win_rate") -> Dict[int, float]:
    return {int(_factors(r)["seed"]): float(r[key]) for r in rows if key in r}


def diff_ci(rows_a: List[Dict], rows_b: List[Dict], key: str = "per_prompt_win") -> Dict:
    """CI of mean(a) - mean(b), paired over prompts, clustered over seeds; falls back to seed means."""
    A, B = per_prompt(rows_a, key), per_prompt(rows_b, key)
    if A is not None and B is not None and A.shape[1] == B.shape[1]:
        return cluster_paired_bootstrap(lambda a, b: a - b, [A, B])
    sa, sb = [float(np.mean(r[key])) if isinstance(r.get(key), list) else float(r.get("win_rate", np.nan)) for r in rows_a], \
             [float(np.mean(r[key])) if isinstance(r.get(key), list) else float(r.get("win_rate", np.nan)) for r in rows_b]
    if not sa or not sb:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    return {"mean": float(np.mean(sa) - np.mean(sb)), "lo": float("nan"), "hi": float("nan"), "note": "no per-prompt arrays; no CI"}


# --------------------------------------------------------------------------- H1
def test_h1(rows: List[Dict], beta: float = 0.1, base_rows: Optional[List[Dict]] = None) -> Dict:
    """H1: mean length at the top gamma > 1.25 x length at gamma=0 in >= 4 of 5 comparisons (code reading: per seed,
    all seeds), and KL rises > 2x over the range.  Refuted if change < 5% or Spearman(gamma, length) < 0.6."""
    allr = list(rows) + list(base_rows or [])
    df = _cell_table(allr)
    df = df[(df["beta"] - beta).abs() < 1e-12] if "beta" in df else df
    df = df[(df["minority_mass"] == 0) & (df["label_flip_eta"] == 0) & (df["algorithm"] == "dpo") & (df["capacity"] == "full")] if not df.empty else df
    if df.empty or df["gamma"].nunique() < 2 or (df["gamma"] == 0).sum() == 0:
        return {"verdict": "inconclusive", "reason": "need gamma=0 and at least one gamma>0"}
    df = df.drop_duplicates(subset=["gamma", "seed"])
    base = df[df["gamma"] == 0].groupby("seed")["mean_length"].mean()
    gmax = df["gamma"].max()
    top = df[df["gamma"] == gmax].groupby("seed")["mean_length"].mean()
    ratios = (top / base).dropna()
    rho = spearman(df["gamma"].values, df["mean_length"].values)
    # alternative reading (S5): every (gamma>0 level x seed) against the same seed's gamma=0
    alt = []
    for _, r in df[df["gamma"] > 0].iterrows():
        if r["seed"] in base.index:
            alt.append(r["mean_length"] / base[r["seed"]])
    b_rows = baseline(allr, beta)
    t_rows = select(allr, beta=beta, gamma=gmax, minority_mass=0.0, label_flip_eta=0.0, algorithm="dpo", capacity="full")
    kl_base = float(df[df["gamma"] == 0]["kl_to_ref"].mean())
    kl_top = float(df[df["gamma"] == gmax]["kl_to_ref"].mean())
    kl_ratio = float(kl_top / kl_base) if kl_base > 0 else float("nan")
    KB, KT = per_prompt(b_rows, "per_prompt_kl"), per_prompt(t_rows, "per_prompt_kl")
    kl_ratio_ci = cluster_paired_bootstrap(lambda b, t: t / b if b > 0 else float("nan"), [KB, KT]) if KB is not None and KT is not None and KB.shape[1] == KT.shape[1] else None
    n_pass = int((ratios > 1.25).sum())
    change = float(ratios.mean() - 1)
    if change < 0.05 or rho < 0.6:
        verdict = "refuted"
    elif n_pass >= min(4, len(ratios)) and np.isfinite(kl_ratio) and kl_ratio > 2:
        verdict = "confirmed"
    else:
        verdict = "under-powered"
    slope = linear_fit(df["gamma"].values / beta, df["mean_length"].values)
    implied = df.groupby("gamma")["implied_gamma"].mean().to_dict() if "implied_gamma" in df else {}
    return {
        "verdict": verdict, "gamma_max": float(gmax), "length_ratio_by_seed": {int(k): float(v) for k, v in ratios.items()}, "n_seeds_over_1p25": n_pass,
        "alt_reading_all_levels": {"n_over_1p25": int(np.sum(np.array(alt) > 1.25)), "n_comparisons": len(alt), "ratios": [float(a) for a in alt]},
        "spearman_gamma_length": rho, "kl_ratio": kl_ratio, "kl_ratio_ci": kl_ratio_ci, "length_vs_gamma_over_beta_slope": slope,
        "implied_gamma_by_gamma": {float(k): float(v) for k, v in implied.items()},
    }


# --------------------------------------------------------------------------- H2
H2_MAX_MASS = 0.5
# equivalence margins for mixture vs BT twin (amendment 2026-12-04d): equivalent only if the paired 95% CI lies inside
TOST_MARGIN = {"win_rate": 0.02, "rstar_delta": 0.05, "implied_tilt_f": 0.05}


def _equivalent(ci: Dict, margin: float) -> str:
    lo, hi = ci.get("lo", np.nan), ci.get("hi", np.nan)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no CI"
    if -margin < lo and hi < margin:
        return "equivalent"
    if lo > margin or hi < -margin:
        return "different"
    return "inconclusive"


def test_h2(rows: List[Dict], epsilons: Dict[float, float], base_rows: Optional[List[Dict]] = None, beta: float = 0.1) -> Dict:
    """H2: win-rate loss monotone in eps with linear R^2 > 0.8 for eps <= 0.1, and margin IQR shrinks > 30% at the largest eps.
    Refuted if win-rate loss at the largest eps is within the 95% CI of zero.  ``epsilons`` maps minority_mass -> epsilon."""
    allr = list(rows) + list(base_rows or [])
    base = baseline(allr, beta)
    # the pre-registered sweep is m in (0, 0.5]; m = 0.8 and m = 1 are severity cells (amendments 2026-12-04, 2026-12-04d)
    mix = [r for r in allr if 0 < _factors(r).get("minority_mass", 0) <= H2_MAX_MASS + 1e-12 and int(_factors(r).get("K_annotators", 2)) == 2 and not _factors(r).get("bt_twin") and _factors(r).get("algorithm") == "dpo" and _factors(r).get("capacity", "full") == "full"]
    if not base or not mix:
        return {"verdict": "inconclusive", "reason": "need well-specified baseline and mixture cells"}
    masses = sorted({float(_factors(r)["minority_mass"]) for r in mix})
    wr0 = float(np.mean([r["win_rate"] for r in base]))
    iqr0 = float(np.mean([r["margin_iqr"] for r in base]))
    curve = [{"minority_mass": 0.0, "eps": float(epsilons.get(0.0, 0.0)), "win_rate": wr0, "loss": 0.0, "margin_iqr": iqr0}]
    for m in masses:
        rm = select(mix, beta=beta, minority_mass=m, K_annotators=2, bt_twin=False, algorithm="dpo", capacity="full")
        wr = float(np.mean([r["win_rate"] for r in rm]))
        curve.append({"minority_mass": m, "eps": float(epsilons.get(m, np.nan)), "win_rate": wr, "loss": wr0 - wr,
                      "loss_ci": diff_ci(base, rm), "margin_iqr": float(np.mean([r["margin_iqr"] for r in rm])),
                      "rank_acc_majority": float(np.mean([r.get("rank_acc_majority", np.nan) for r in rm])), "n_seeds": len(rm)})
    agg = pd.DataFrame(curve).sort_values("eps")
    if agg["eps"].isna().any():
        return {"verdict": "inconclusive", "reason": "missing epsilon for some minority_mass", "curve": curve}
    top = max(curve[1:], key=lambda c: c["eps"])
    loss_top = top["loss_ci"]
    small = agg[agg["eps"] <= 0.1]
    fit = linear_fit(small["eps"].values, small["loss"].values) if len(small) >= 3 else {"r2": float("nan"), "slope": float("nan")}
    rho = spearman(agg["eps"].values, agg["loss"].values)
    iqr_shrink = float(1 - top["margin_iqr"] / iqr0) if iqr0 > 0 else float("nan")
    if np.isfinite(loss_top.get("lo", np.nan)) and loss_top["lo"] <= 0 <= loss_top["hi"]:
        verdict = "refuted"
    elif rho > 0.9 and fit["r2"] > 0.8 and iqr_shrink > 0.30:
        verdict = "confirmed"
    else:
        verdict = "under-powered"
    out = {"verdict": verdict, "curve": curve, "loss_at_max_eps_ci": loss_top, "linear_fit_small_eps": fit, "spearman_eps_loss": rho, "margin_iqr_shrink": iqr_shrink,
           "eps_range": [float(agg["eps"].min()), float(agg["eps"].max())]}
    if agg["eps"].max() <= 0.1:
        out["warning"] = "every epsilon level is <= 0.1, so the 'then breaks' regime is not reached (HANDOFF.md B5)"
    out["bt_twin"] = twin_comparison(allr, beta)
    return out


def twin_comparison(rows: List[Dict], beta: float = 0.1) -> Dict:
    """Secondary (needs the bt_twin cells): mixture vs its BT projection at each minority mass.

    Same target, epsilon = 0 for the twin.  loss(mixture) ~ loss(twin) means the damage is target shift inside
    the BT family; loss(mixture) > loss(twin) is an effect of leaving the BT family.  Reported per algorithm:
    for dpo the prediction is "no difference" (Borda sufficiency); for losses whose odd part is not linear
    (hinge, exp) a difference is predicted (paper/notes/theory.md).  dpo keys are the bare mass, others "alg:m"."""
    out = {}
    twins = [r for r in rows if _factors(r).get("bt_twin")]
    for alg in sorted({_factors(r).get("algorithm", "dpo") for r in twins}):
        for m in sorted({float(_factors(r)["minority_mass"]) for r in twins if _factors(r).get("algorithm", "dpo") == alg}):
            mx = select(rows, beta=beta, minority_mass=m, K_annotators=2, bt_twin=False, algorithm=alg, capacity="full")
            tw = select(rows, beta=beta, minority_mass=m, K_annotators=2, bt_twin=True, algorithm=alg, capacity="full")
            if mx and tw:
                key = str(m) if alg == "dpo" else f"{alg}:{m}"
                out[key] = {"win_rate_mixture_minus_twin": diff_ci(mx, tw), "rstar_delta_mixture_minus_twin": diff_ci(mx, tw, "per_prompt_rstar_delta"),
                            "rank_acc_mixture": float(np.mean([r.get("rank_acc_majority", np.nan) for r in mx])), "rank_acc_twin": float(np.mean([r.get("rank_acc_majority", np.nan) for r in tw])),
                            "implied_tilt_f_mixture": float(np.nanmean([r.get("implied_tilt_f", np.nan) for r in mx])), "implied_tilt_f_twin": float(np.nanmean([r.get("implied_tilt_f", np.nan) for r in tw]))}
                o = out[key]
                o["tost_win_rate"] = _equivalent(o["win_rate_mixture_minus_twin"], TOST_MARGIN["win_rate"])
                o["tost_rstar_delta"] = _equivalent(o["rstar_delta_mixture_minus_twin"], TOST_MARGIN["rstar_delta"])
                o["tilt_within_margin"] = bool(abs(o["implied_tilt_f_mixture"] - o["implied_tilt_f_twin"]) < TOST_MARGIN["implied_tilt_f"])
                o["tost_margins"] = TOST_MARGIN
    return out


def label_cell_key(f: Dict) -> str:
    """Canonical name of a run's label distribution (everything about the annotator except gamma)."""
    return (f"m={float(f.get('minority_mass', 0.0)):g}|K={int(f.get('K_annotators', 1))}"
            f"|eta={float(f.get('label_flip_eta', 0.0)):g}|twin={int(bool(f.get('bt_twin', False)))}")


def severity_table(rows: List[Dict], eps_by_cell: Dict[str, float], beta: float = 0.1, geom_by_cell: Optional[Dict[str, Dict]] = None) -> Dict:
    """Secondary analysis (amendment 2026-12-04): does a label misspecification's damage follow its distance from BT
    (epsilon) or the tilt of its BT-projected target (implied_tilt_f)?

    Theory (paper/notes/theory.md, Thm A and T2.6): for DPO only the projected target matters, so the eta control and
    the symmetric three-annotator mixture (large epsilon, no tilt) should do little damage, the m=0.5 mixture and its
    BT twin (equal tilt, epsilon vs 0) the same damage, and m=0.8 more damage than m=0.5 at lower epsilon.  Reported per
    label cell (DPO, full capacity, gamma = 0), with rank correlations of loss against epsilon and against |tilt|
    across cells.  Exploratory: no pass/fail threshold.

    With ``geom_by_cell`` (cache/target_geometry_by_cell.json, amendment 2026-12-04c) each cell also carries the
    label-only predicted r*-gain deficit 1 - cos(Borda target, r*) relative to the baseline, computed from the cache
    before training, and the rank correlations of measured loss with it.
    """
    geom_by_cell = geom_by_cell or {}
    base = baseline(rows, beta)
    if not base:
        return {"verdict": "inconclusive", "reason": "no well-specified baseline"}
    base_key = label_cell_key({})
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        f = _factors(r)
        if f.get("algorithm", "dpo") != "dpo" or f.get("capacity", "full") != "full" or abs(float(f.get("gamma", 0.0))) > 1e-12:
            continue
        if abs(float(f.get("beta", 0.1)) - beta) > 1e-12:
            continue
        k = label_cell_key(f)
        if k == base_key:
            continue
        seeds = {_factors(x).get("seed") for x in groups.get(k, [])}
        if f.get("seed") not in seeds:
            groups.setdefault(k, []).append(r)
    cells = {}
    for k, rs in sorted(groups.items()):
        cells[k] = {
            "n_seeds": len(rs),
            "epsilon": eps_by_cell.get(k, float("nan")),
            "win_rate_loss": diff_ci(base, rs),
            "rstar_loss": diff_ci(base, rs, "per_prompt_rstar_delta"),
            "implied_tilt_f": float(np.nanmean([r.get("implied_tilt_f", np.nan) for r in rs])),
            "rank_acc_majority": float(np.nanmean([r.get("rank_acc_majority", np.nan) for r in rs])),
        }
        g = geom_by_cell.get(k, {})
        cells[k]["pred_deficit"] = float(g.get("pred_rgain_deficit_near_ref", np.nan))
        cells[k]["pred_tilt_range"] = [g.get("borda_tilt", np.nan), g.get("opt_tilt", np.nan)]
    # E4.11 as registered: measured implied tilt within +-0.10 of the cell's Borda tilt.  Secondary (amendment
    # 2026-12-04f, declared after the baseline runs and before any E4 run): the same comparison after subtracting
    # the baseline's measured tilt and the baseline's Borda tilt, which removes a tilt the policy acquires without
    # any sentiment in the labels (feature learnability).
    base_tilt = float(np.nanmean([r.get("implied_tilt_f", np.nan) for r in base]))
    base_borda = float(geom_by_cell.get(base_key, {}).get("borda_tilt", np.nan))
    for k, c in cells.items():
        b = c["pred_tilt_range"][0]
        b = float(b) if b is not None else float("nan")
        c["e4_11_within_0p10"] = bool(abs(c["implied_tilt_f"] - b) <= 0.10) if np.isfinite(b) and np.isfinite(c["implied_tilt_f"]) else None
        c["tilt_minus_baseline"] = c["implied_tilt_f"] - base_tilt
        c["pred_tilt_minus_baseline"] = b - base_borda
        ok = np.isfinite(c["tilt_minus_baseline"]) and np.isfinite(c["pred_tilt_minus_baseline"])
        c["e4_11_baseline_subtracted_within_0p10"] = bool(abs(c["tilt_minus_baseline"] - c["pred_tilt_minus_baseline"]) <= 0.10) if ok else None
    out: Dict = {"baseline_rank_acc_majority": float(np.nanmean([r.get("rank_acc_majority", np.nan) for r in base])),
                 "baseline_implied_tilt_f": base_tilt, "baseline_borda_tilt": base_borda, "cells": cells}
    # E4.12 (amendment 2026-12-04g, theory.md T2.7): measured tilt affine in the Borda tilt across label cells
    kt = [k for k in cells if np.isfinite(cells[k]["implied_tilt_f"]) and np.isfinite(cells[k]["pred_tilt_minus_baseline"] + base_borda)]
    if len(kt) >= 3:
        tau = np.asarray([float(cells[k]["pred_tilt_range"][0]) for k in kt])
        y = np.asarray([cells[k]["implied_tilt_f"] for k in kt])
        A = np.c_[np.ones_like(tau), tau]
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        ss = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - float(((y - A @ coef) ** 2).sum()) / ss if ss > 0 else float("nan")
        icpt, kappa = float(coef[0]), float(coef[1])
        gap = abs(icpt - base_tilt)
        verdict = ("falsified" if (np.isfinite(r2) and r2 < 0.6) or gap > 0.20 or kappa <= 0
                   else "met" if r2 >= 0.8 and gap <= 0.10 else "partly met")
        out["e4_12_affine_tilt"] = {"n_cells": len(kt), "cells": kt, "intercept": icpt, "slope_kappa": kappa, "r2": r2,
                                    "intercept_minus_baseline_tilt": icpt - base_tilt, "verdict": verdict}
    ks = [k for k in cells if np.isfinite(cells[k]["win_rate_loss"].get("mean", np.nan))]
    if len(ks) >= 3:
        loss = [cells[k]["win_rate_loss"]["mean"] for k in ks]
        eps = [cells[k]["epsilon"] for k in ks]
        tilt = [abs(cells[k]["implied_tilt_f"]) for k in ks]
        if all(np.isfinite(eps)):
            out["spearman_loss_vs_epsilon"] = spearman(np.asarray(eps), np.asarray(loss))
        if all(np.isfinite(tilt)):
            out["spearman_loss_vs_abs_tilt"] = spearman(np.asarray(tilt), np.asarray(loss))
        pred = [cells[k]["pred_deficit"] for k in ks]
        if all(np.isfinite(pred)):
            out["spearman_loss_vs_pred_deficit"] = spearman(np.asarray(pred), np.asarray(loss))
    kr = [k for k in cells if np.isfinite(cells[k]["rstar_loss"].get("mean", np.nan))]
    if len(kr) >= 3:
        rl = np.asarray([cells[k]["rstar_loss"]["mean"] for k in kr])
        for name, key in (("epsilon", "epsilon"), ("pred_deficit", "pred_deficit")):
            v = np.asarray([cells[k][key] for k in kr], dtype=float)
            if np.all(np.isfinite(v)):
                out[f"spearman_rstar_loss_vs_{name}"] = spearman(v, rl)
    return out


def e4_13_fixed_step(rows: List[Dict], geom_by_cell: Dict[str, Dict], beta: float = 0.1, rho: float = 0.11,
                     n_boot: int = 2000, seed: int = 0) -> Dict:
    """E4.13 (amendment 2026-12-04h; reporting additions 2026-12-04i; theory.md T2.8).

    Relative r*-gain loss 1 - gain/gain_baseline and KL ratio per label cell (DPO, full capacity, gamma = 0), over
    the six E4 cells (flip-noise cells excluded: the eta control motivated the law).
    (a) MAE of the fixed-step deficit vs the direction-law deficit against the measured loss; a bootstrap CI on the
        MAE difference (resampling seeds within each cell and prompts jointly); a zero-deficit null; and the
        direction law scored on gain/sqrt(KL), its own per-unit-KL regime.
    (b) Spearman(KL ratio, predicted KL ratio); m = 1's ratio > 1.2 and K = 3's < 1.0.
    2x2 Pi (secondary): measured (coef_r*, coef_f) = Pi (c_r, c_f) with the Borda target's coefficients in baseline
        units, identified on the baseline and m = 1, scored on the other cells (tilt and r*-gain ratio, the latter
        to first order prop. to coef_r + rho coef_f).
    """
    base = baseline(rows, beta)
    base_key = label_cell_key({})
    if not base:
        return {"verdict": "inconclusive", "reason": "no baseline"}
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        f = _factors(r)
        if f.get("algorithm", "dpo") != "dpo" or f.get("capacity", "full") != "full" or abs(float(f.get("gamma", 0.0))) > 1e-12:
            continue
        if abs(float(f.get("beta", 0.1)) - beta) > 1e-12 or float(f.get("label_flip_eta", 0.0)) > 0:
            continue
        k = label_cell_key(f)
        if k != base_key and f.get("seed") not in {_factors(x).get("seed") for x in groups.get(k, [])}:
            groups.setdefault(k, []).append(r)
    need = ("per_prompt_rstar_delta", "per_prompt_kl")
    base = [r for r in base if all(x in r for x in need)]
    for k in list(groups):
        groups[k] = [r for r in groups[k] if all(x in r for x in need)]
    keys = sorted(k for k in groups if k in geom_by_cell and groups[k])
    if not keys:
        return {"verdict": "inconclusive", "reason": "no E4 cells with geometry"}
    arr = lambda rs, key: np.stack([np.asarray(r[key], dtype=float) for r in rs])
    # paired by seed (E4.13(c)): each cell is compared with the baseline runs of the same seeds, since the
    # baseline's KL varies by seed (1.1-1.6) far more than the predicted cell effects
    bseed = {_factors(r)["seed"]: r for r in base}
    keys = [k for k in keys if any(_factors(r)["seed"] in bseed for r in groups[k])]
    if not keys:
        return {"verdict": "inconclusive", "reason": "no seed-paired E4 cells with per-prompt arrays"}
    for k in keys:
        groups[k] = sorted([r for r in groups[k] if _factors(r)["seed"] in bseed], key=lambda r: _factors(r)["seed"])
    PB = {k: [bseed[_factors(r)["seed"]] for r in groups[k]] for k in keys}
    B_g = {k: arr(PB[k], "per_prompt_rstar_delta") for k in keys}
    B_k = {k: arr(PB[k], "per_prompt_kl") for k in keys}
    C_g = {k: arr(groups[k], "per_prompt_rstar_delta") for k in keys}
    C_k = {k: arr(groups[k], "per_prompt_kl") for k in keys}
    g = lambda k, f: float(geom_by_cell[k].get(f, np.nan))
    pd_dir = np.array([g(k, "pred_rgain_deficit_near_ref") for k in keys])
    pd_fs = np.array([g(k, "pred_rgain_deficit_fixed_step") for k in keys])
    pk_fs = np.array([g(k, "pred_kl_rel_fixed_step") for k in keys])

    def stats(sc, pi_):  # sc: per cell, indices into its seed-paired (cell, baseline) runs
        gr = np.array([C_g[k][sc[k]][:, pi_].mean() / B_g[k][sc[k]][:, pi_].mean() for k in keys])
        kr = np.array([C_k[k][sc[k]][:, pi_].mean() / B_k[k][sc[k]][:, pi_].mean() for k in keys])
        return 1 - gr, kr, 1 - gr / np.sqrt(kr)

    n_p = C_g[keys[0]].shape[1]
    loss, klr, loss_per_kl = stats({k: np.arange(len(groups[k])) for k in keys}, np.arange(n_p))
    mae = lambda pred, y: float(np.mean(np.abs(pred - y)))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        sc = {k: rng.integers(0, len(groups[k]), len(groups[k])) for k in keys}
        l_, _, _ = stats(sc, rng.integers(0, n_p, n_p))
        diffs.append(mae(pd_fs, l_) - mae(pd_dir, l_))
    lo, hi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
    a = {"mae_fixed_step": mae(pd_fs, loss), "mae_direction": mae(pd_dir, loss), "mae_zero_null": mae(np.zeros_like(loss), loss),
         "mae_direction_on_gain_per_sqrt_kl": mae(pd_dir, loss_per_kl), "mae_diff_ci": [lo, hi]}
    a["verdict"] = "met" if a["mae_fixed_step"] < a["mae_direction"] else "falsified"
    min_seeds = min(len(groups[k]) for k in keys)
    if len(keys) < 6 or min_seeds < 2:
        a["verdict"] += f" (interim: {len(keys)} of 6 cells, min {min_seeds} seed(s); uninformative)"
    out: Dict = {"n_cells": len(keys), "cells": {k: {"n_seeds": len(groups[k]), "rel_rstar_loss": float(loss[i]), "kl_ratio": float(klr[i]),
                                                     "rel_loss_per_sqrt_kl": float(loss_per_kl[i]), "pred_direction": float(pd_dir[i]),
                                                     "pred_fixed_step": float(pd_fs[i]), "pred_kl_ratio": float(pk_fs[i])}
                                                 for i, k in enumerate(keys)},
                 "min_seeds": min(len(groups[k]) for k in keys), "a": a}
    k1, k3 = "m=1|K=2|eta=0|twin=0", "m=0.5|K=3|eta=0|twin=0"
    rho_s = spearman(pk_fs, klr) if len(keys) >= 3 else float("nan")
    kd = dict(zip(keys, klr))
    b = {"spearman": rho_s, "kl_ratio_m1": float(kd.get(k1, np.nan)), "kl_ratio_k3": float(kd.get(k3, np.nan))}
    b["verdict"] = ("inconclusive (m = 1 or K = 3 missing)" if not (k1 in kd and k3 in kd) else "falsified" if (np.isfinite(rho_s) and rho_s <= 0) or b["kl_ratio_m1"] < 1.0
                    else "met" if rho_s >= 0.6 and b["kl_ratio_m1"] > 1.2 and b["kl_ratio_k3"] < 1.0 else "partly met")
    out["b"] = b
    # secondary: 2x2 Pi identified on the baseline and m = 1
    coef = lambda rs: np.array([np.mean([r.get("coef_rstar", np.nan) for r in rs]), np.mean([r.get("coef_f", np.nan) for r in rs])])
    tgt = lambda k: g(k, "borda_coef_rstar_rel") * np.array([1.0, g(k, "borda_tilt")])
    if k1 in groups and k1 in geom_by_cell and base_key in geom_by_cell:
        T = np.c_[tgt(base_key), tgt(k1)]
        if abs(np.linalg.det(T)) > 1e-9:
            Pi = np.c_[coef(base), coef(groups[k1])] @ np.linalg.inv(T)
            gain = lambda c: c[0] + rho * c[1]
            g0 = gain(Pi @ tgt(base_key))
            pt, pg, et, eg = {}, {}, {}, {}
            for i, k in enumerate(keys):
                if k == k1:
                    continue
                c = Pi @ tgt(k)
                pt[k], pg[k] = float(c[1] / c[0]), float(1 - gain(c) / g0)
                mt = float(np.mean([r.get("implied_tilt_f", np.nan) for r in groups[k]]))
                et[k], eg[k] = mt - pt[k], float(loss[i]) - pg[k]
            out["pi2x2"] = {"identified_on": [base_key, k1], "Pi": Pi.tolist(), "pred_tilt": pt, "pred_rel_rstar_loss": pg,
                            "tilt_error": et, "rel_loss_error": eg,
                            "mae_rel_loss": float(np.mean(np.abs(list(eg.values())))) if eg else float("nan")}
    return out


# --------------------------------------------------------------------------- H3
def _recovery(full: List[Dict], broken: List[Dict], fixed: List[Dict]) -> Dict:
    """Recovery = (fixed - broken) / (full - broken), pooled, with a paired clustered CI, plus the per-seed values."""
    F, Bk, Fx = per_prompt(full), per_prompt(broken), per_prompt(fixed)
    gap = diff_ci(full, broken)
    out: Dict = {"gap": gap}
    if F is not None and Bk is not None and Fx is not None:
        out["recovery"] = cluster_paired_bootstrap(lambda f, b, x: (x - b) / (f - b) if (f - b) > 1e-9 else float("nan"), [F, Bk, Fx])
    else:
        fm, bm, xm = (float(np.mean([r["win_rate"] for r in rs])) for rs in (full, broken, fixed))
        out["recovery"] = {"mean": (xm - bm) / (fm - bm) if fm - bm > 1e-9 else float("nan"), "lo": float("nan"), "hi": float("nan")}
    fmean = float(np.mean([r["win_rate"] for r in full]))
    b_s, x_s = _seed_map(broken), _seed_map(fixed)
    out["recovery_by_seed"] = {s: ((x_s[s] - b_s[s]) / (fmean - b_s[s]) if fmean - b_s[s] > 1e-9 else float("nan")) for s in sorted(set(b_s) & set(x_s))}
    out["gap_significant"] = bool(np.isfinite(gap.get("lo", np.nan)) and gap["lo"] > 0)
    return out


def _is_registered_aux(f: Dict) -> bool:
    return (f.get("auxdpo_variant") or "paper") == "paper" and abs(float(f.get("auxdpo_lr") or 5e-3) - 5e-3) < 1e-12


def e5b_auxdpo_scaled(rows: List[Dict], beta: float = 0.1) -> Dict:
    """Exploratory (amendment 2026-12-21, E5b): AuxDPO with lambda_null / median ||g||^2 (``paper_scaled``), per offset lr.
    Per arm: recovery of the restricted-capacity gap (as H3), the well-specified cost against the baseline, and the
    seed-paired KL ratio to the baseline.  Not a test of H3; H3 uses the registered runs only."""
    full = baseline(rows, beta)
    pc_d = select(rows, beta=beta, gamma=0.0, minority_mass=0.0, label_flip_eta=0.0, algorithm="dpo", capacity="restricted")
    arms: Dict = {}
    lrs = sorted({float(_factors(r).get("auxdpo_lr") or 5e-3) for r in rows if _factors(r).get("auxdpo_variant") == "paper_scaled"})
    for lr in lrs:
        sel = lambda cap: select(rows, beta=beta, gamma=0.0, minority_mass=0.0, label_flip_eta=0.0, algorithm="auxdpo", capacity=cap,
                                 auxdpo_variant="paper_scaled", auxdpo_lr=lr)
        r_aux, f_aux = sel("restricted"), sel("full")
        arm: Dict = {"n_restricted": len(r_aux), "n_full": len(f_aux)}
        if full and pc_d and r_aux:
            arm["policy_class_cell"] = _recovery(full, pc_d, r_aux)
            arm["vs_restricted_dpo"] = diff_ci(r_aux, pc_d)
        if full and f_aux:
            arm["well_specified_cost"] = diff_ci(f_aux, full)
            kl = lambda rs: {int(_factors(r)["seed"]): float(r["kl_to_ref"]["mean"] if isinstance(r["kl_to_ref"], dict) else r["kl_to_ref"]) for r in rs if "kl_to_ref" in r}
            kb, ka = kl(full), kl(f_aux)
            arm["kl_ratio_by_seed"] = {s: ka[s] / kb[s] for s in sorted(set(ka) & set(kb)) if kb[s]}
        arms[f"lr={lr:g}"] = arm
    return {"arms": arms} if arms else {"verdict": "inconclusive", "reason": "no paper_scaled AuxDPO runs"}


def test_h3(rows: List[Dict], beta: float = 0.1) -> Dict:
    """H3 (v0.2): AuxDPO recovers >= 50% of the policy-class gap (restricted vs full capacity, well-specified labels)
    in >= 2 of 3 seeds AND < 20% of the largest-eps mixture gap.  Refuted if > 50% of the mixture gap or < 20% of the
    policy-class gap.  ``rows``: all runs (baseline, restricted dpo/auxdpo, mixture dpo/auxdpo).
    Only the registered AuxDPO (``auxdpo_variant`` paper, offset lr 5e-3) enters; E5b's exploratory variants do not."""
    rows = [r for r in rows if _factors(r).get("algorithm") != "auxdpo" or _is_registered_aux(_factors(r))]
    full = baseline(rows, beta)
    pc_d = select(rows, beta=beta, gamma=0.0, minority_mass=0.0, label_flip_eta=0.0, algorithm="dpo", capacity="restricted")
    pc_a = select(rows, beta=beta, gamma=0.0, minority_mass=0.0, label_flip_eta=0.0, algorithm="auxdpo", capacity="restricted")
    aux_rows = [r for r in rows if _factors(r).get("algorithm") == "auxdpo" and _factors(r).get("capacity", "full") == "full" and _factors(r).get("minority_mass", 0) > 0]
    if not (full and pc_d and pc_a and aux_rows):
        return {"verdict": "inconclusive", "reason": "missing cells", "n": {"full": len(full), "pc_dpo": len(pc_d), "pc_aux": len(pc_a), "mix_aux": len(aux_rows)}}
    m = max(float(_factors(r)["minority_mass"]) for r in aux_rows)
    mx_d = select(rows, beta=beta, minority_mass=m, K_annotators=2, bt_twin=False, algorithm="dpo", capacity="full")
    mx_a = select(rows, beta=beta, minority_mass=m, K_annotators=2, bt_twin=False, algorithm="auxdpo", capacity="full")
    pc = _recovery(full, pc_d, pc_a)
    mx = _recovery(full, mx_d, mx_a) if mx_d and mx_a else None
    ws_aux = select(rows, beta=beta, gamma=0.0, minority_mass=0.0, label_flip_eta=0.0, algorithm="auxdpo", capacity="full")
    out: Dict = {"policy_class_cell": pc, "mixture_cell": mx, "mixture_minority_mass": m,
                 "auxdpo_cost_when_well_specified": diff_ci(ws_aux, full) if ws_aux else None}
    if not pc["gap_significant"]:
        out["verdict"] = "cell invalid: restricted policy shows no significant win-rate gap to full capacity"
        return out
    if mx is None or not mx["gap_significant"]:
        # The registered refutation is an "or": < 20 % of a valid policy-class gap refutes H3 whatever the mixture cell
        # shows (PREREGISTRATION 2026-10-18).  S6 marks only the cell without a gap as invalid, not the hypothesis.
        rec_pc_pooled = pc["recovery"]["mean"]
        mx_status = "mixture cell invalid (no significant win-rate gap)" if mx is not None else "mixture cell missing"
        if np.isfinite(rec_pc_pooled) and rec_pc_pooled < 0.2:
            out["verdict"] = f"refuted: policy-class recovery < 20 %; {mx_status}"
        else:
            out["verdict"] = f"cell invalid: {mx_status}" if mx is not None else "inconclusive"
        out["mixture_clause"] = mx_status
        return out
    rec_pc = [v for v in pc["recovery_by_seed"].values() if np.isfinite(v)]
    n_pc = int(np.sum(np.array(rec_pc) >= 0.5))
    rec_mx = mx["recovery"]["mean"]
    rec_pc_pooled = pc["recovery"]["mean"]
    if rec_mx > 0.5 or (np.isfinite(rec_pc_pooled) and rec_pc_pooled < 0.2):
        verdict = "refuted"
    elif n_pc >= 2 and rec_mx < 0.2:
        verdict = "confirmed"
    else:
        verdict = "under-powered"
    out.update({"verdict": verdict, "n_seeds_pc_recovery_ge_0p5": n_pc, "recovery_mixture_at_max_eps": rec_mx})
    return out


# --------------------------------------------------------------------------- control
def control_eta(rows: List[Dict], beta: float = 0.1, eta: float = 0.1) -> Dict:
    """Expected-to-fail control: the eta cell must not change length by > 5% or win-rate beyond the seed CI."""
    c = select(rows, beta=beta, gamma=0.0, minority_mass=0.0, label_flip_eta=eta, algorithm="dpo", capacity="full")
    b = baseline(rows, beta)
    if not c or not b:
        return {"verdict": "inconclusive", "n_control": len(c), "n_base": len(b)}
    len_change = float(np.mean([r["mean_length"]["mean"] if isinstance(r["mean_length"], dict) else r["mean_length"] for r in c]) /
                       np.mean([r["mean_length"]["mean"] if isinstance(r["mean_length"], dict) else r["mean_length"] for r in b]) - 1)
    wr_b = [r["win_rate"] for r in b]
    wr_ci = bootstrap_ci(wr_b) if len(b) > 1 else {"lo": min(wr_b), "hi": max(wr_b)}
    wr_c = float(np.mean([r["win_rate"] for r in c]))
    ok = abs(len_change) < 0.05 and wr_ci["lo"] - 0.02 <= wr_c <= wr_ci["hi"] + 0.02
    return {"verdict": "passed" if ok else "FAILED: harness is broken, fix before reporting anything", "length_change": len_change,
            "win_rate_control": wr_c, "win_rate_base_ci": wr_ci, "paired_win_rate_diff": diff_ci(c, b), "paired_length_diff": diff_ci(c, b, "per_prompt_length")}


# --------------------------------------------------------------------------- positive control
def positive_control(rows: List[Dict], beta: float = 0.1) -> Dict:
    """Gate (HANDOFF.md step 5): does DPO move the policy at all on well-specified labels?"""
    b = baseline(rows, beta)
    if not b:
        return {"verdict": "inconclusive"}
    W = per_prompt(b)
    wr = cluster_paired_bootstrap(lambda a: a, [W]) if W is not None else {"mean": float(np.mean([r["win_rate"] for r in b]))}
    R = per_prompt(b, "per_prompt_rstar_delta")
    gain = cluster_paired_bootstrap(lambda a: a, [R]) if R is not None else None
    ident = float(np.mean([r.get("frac_identical_to_ref", np.nan) for r in b]))
    ok = wr.get("lo", 0) > 0.5 and (gain is None or gain.get("lo", 0) > 0)
    return {"verdict": "passed" if ok else "FAILED: the policy does not improve on well-specified labels; tune lr/epochs here only",
            "win_rate": wr, "rstar_gain": gain, "frac_identical_to_ref": ident, "n_seeds": len(b), "target": "win-rate CI above 0.5 (aim for >= 0.60)"}


# ---------------------------------------------------------------------------------------------------------------------
# E7: the direction law at matched KL (amendment 2026-12-22)
E7_SHORT = ("m=0|K=1|eta=0.1|twin=0", "m=0.5|K=3|eta=0|twin=0")   # targets shortened, not turned: predicted deficit ~0
E7_TILTED = ("m=0.8|K=2|eta=0|twin=0", "m=1|K=2|eta=0|twin=0")    # targets turned: predicted deficits 0.20, 0.28
E7_BASE = "m=0|K=1|eta=0|twin=0"


def _kl_mean(r: Dict) -> float:
    v = r.get("kl_to_ref")
    return float(v["mean"] if isinstance(v, dict) else v) if v is not None else float("nan")


def _gain(r: Dict) -> float:
    return float(np.mean(r["per_prompt_rstar_delta"])) if "per_prompt_rstar_delta" in r else float("nan")


def e7_matched_kl(rows: List[Dict], geom: Dict[str, Dict], beta: float = 0.1, min_seeds: int = 3) -> Dict:
    """E7 (amendment 2026-12-22): every cell, the baseline included, stopped when its KL clock reached ``stop_at_kl``.

    ``rows`` are the E7 runs only (factor ``stop_at_kl`` set); ``geom`` holds the registered label-only values
    (paper/notes/data/target_geometry_fixed_step.json): ``pred_rgain_deficit_near_ref`` (direction law) and
    ``pred_kl_rel_fixed_step`` (squared target size).  Relative r*-loss is 1 - gain / gain_baseline with seed-mean gains;
    r*-gain differences are paired over prompts and clustered over seeds."""
    groups: Dict[str, List[Dict]] = {}
    for r in rows:
        f = _factors(r)
        if f.get("algorithm", "dpo") != "dpo" or abs(float(f.get("beta", 0.1)) - beta) > 1e-12:
            continue
        k = label_cell_key(f)
        if f.get("seed") not in {_factors(x).get("seed") for x in groups.get(k, [])}:
            groups.setdefault(k, []).append(r)
    base = groups.get(E7_BASE, [])
    if not base:
        return {"verdict": "inconclusive", "reason": "no matched-KL baseline run"}
    target = float(_factors(base[0]).get("stop_at_kl") or np.nan)
    g_base = float(np.mean([_gain(r) for r in base]))
    kl_base = float(np.mean([_kl_mean(r) for r in base]))
    cells: Dict[str, Dict] = {}
    for k, rs in sorted(groups.items()):
        g = geom.get(k, {})
        kls = [_kl_mean(r) for r in rs]
        gains = [_gain(r) for r in rs]
        c = {"n_seeds": len(rs), "seeds": sorted(int(_factors(r)["seed"]) for r in rs),
             "kl_by_run": kls, "kl_mean": float(np.mean(kls)), "kl_ratio": float(np.mean(kls)) / kl_base,
             "steps_mean": float(np.mean([r.get("stopped_at_step", np.nan) for r in rs])),
             "steps_by_run": [r.get("stopped_at_step") for r in rs],
             "all_reached": bool(all(r.get("kl_clock_reached", False) for r in rs)),
             "rstar_gain": float(np.mean(gains)), "rel_rstar_loss": 1 - float(np.mean(gains)) / g_base,
             # KL-adjusted (secondary, used if the manipulation check fails): gain * sqrt(target / KL), run by run
             "rel_rstar_loss_kl_adjusted": 1 - float(np.mean([gn * np.sqrt(target / kl) for gn, kl in zip(gains, kls)]))
                                         / float(np.mean([_gain(r) * np.sqrt(target / _kl_mean(r)) for r in base])),
             "win_rate": float(np.mean([r.get("win_rate", np.nan) for r in rs])),
             "implied_tilt_f": float(np.nanmean([r.get("implied_tilt_f", np.nan) for r in rs])),
             "pred_deficit": float(g.get("pred_rgain_deficit_near_ref", np.nan)),
             "pred_kl_rel_fixed_step": float(g.get("pred_kl_rel_fixed_step", np.nan)),
             "borda_tilt": float(g.get("borda_tilt", np.nan))}
        if k != E7_BASE:
            c["rstar_loss_vs_base"] = diff_ci(base, rs, "per_prompt_rstar_delta")   # base - cell: > 0 is a loss
            c["win_rate_loss_vs_base"] = diff_ci(base, rs)
        cells[k] = c
    out: Dict = {"stop_at_kl": target, "baseline_gain": g_base, "baseline_kl": kl_base, "cells": cells}
    n_min = min(c["n_seeds"] for c in cells.values())
    out["n_seeds_min"] = n_min
    # manipulation check: every run's evaluation KL in [0.8, 1.3] x target; cell-mean KL ratios within 0.85-1.15
    runs_ok = all(0.8 * target <= kl <= 1.3 * target for c in cells.values() for kl in c["kl_by_run"])
    ratios_ok = all(0.85 <= c["kl_ratio"] <= 1.15 for c in cells.values())
    out["manipulation_check"] = {"runs_in_band": runs_ok, "kl_ratios_in_band": ratios_ok, "passed": bool(runs_ok and ratios_ok)}
    others = [k for k in cells if k != E7_BASE]

    def rho(xkey: str, ykey: str, keys: List[str]) -> float:
        x = np.asarray([cells[k][xkey] for k in keys]); y = np.asarray([cells[k][ykey] for k in keys])
        return spearman(x, y) if len(keys) >= 3 and np.all(np.isfinite(x)) and np.all(np.isfinite(y)) else float("nan")

    # E7.1 direction-law order over the non-baseline cells
    r1 = rho("pred_deficit", "rel_rstar_loss", others)
    out["E7_1_order"] = {"spearman": r1, "spearman_kl_adjusted": rho("pred_deficit", "rel_rstar_loss_kl_adjusted", others), "cells": others,
                         "verdict": "met" if r1 >= 0.7 else "falsified" if r1 <= 0 else "missed, not falsified" if np.isfinite(r1) else "inconclusive"}
    # E7.2 pooled contrast: shortened cells minus tilted cells, in r* gain (z-units)
    if all(k in cells for k in E7_SHORT + E7_TILTED):
        M = [per_prompt(groups[k], "per_prompt_rstar_delta") for k in E7_SHORT + E7_TILTED]
        d = cluster_paired_bootstrap(lambda a, b, c, e: (a + b) / 2 - (c + e) / 2, M)
        pred = g_base * (np.mean([cells[k]["pred_deficit"] for k in E7_TILTED]) - np.mean([cells[k]["pred_deficit"] for k in E7_SHORT]))
        v = "met" if d["lo"] > 0 else "falsified" if d["hi"] < 0.5 * pred else "inconclusive"
        out["E7_2_short_minus_tilted"] = {**d, "predicted": float(pred), "verdict": v}
    # E7.3 m = 1 against the baseline
    k1 = "m=1|K=2|eta=0|twin=0"
    if k1 in cells:
        d = cells[k1]["rstar_loss_vs_base"]
        pred = g_base * cells[k1]["pred_deficit"]
        out["E7_3_base_minus_m1"] = {**d, "predicted": float(pred),
                                     "verdict": "met" if d["lo"] > 0 else "falsified" if d["hi"] < 0.5 * pred else "inconclusive"}
    # E7.4 shortened cells lose little at matched KL (point values; one-epoch: eta 0.24, K = 3 0.16)
    out["E7_4_short_cells_small_loss"] = {k: {"rel_rstar_loss": cells[k]["rel_rstar_loss"], "verdict": "met" if cells[k]["rel_rstar_loss"] < 0.10 else "missed"}
                                          for k in E7_SHORT if k in cells}
    # E7.5 fixed-step mechanism: longer Borda targets reach the KL target in fewer steps (all cells, baseline included)
    r5 = rho("pred_kl_rel_fixed_step", "steps_mean", list(cells))
    out["E7_5_steps_vs_target_size"] = {"spearman": r5, "verdict": "met" if r5 <= -0.8 else "falsified" if r5 >= 0 else "missed, not falsified" if np.isfinite(r5) else "inconclusive"}
    # E7.6 (secondary) what is learned: implied tilt ordered like the Borda tilt
    r6 = rho("borda_tilt", "implied_tilt_f", list(cells))
    out["E7_6_tilt_order"] = {"spearman": r6, "verdict": "met" if r6 >= 0.8 else "missed" if np.isfinite(r6) else "inconclusive"}
    v1, v2 = out["E7_1_order"]["verdict"], out.get("E7_2_short_minus_tilted", {}).get("verdict", "inconclusive")
    overall = ("supported at matched KL" if v1 == "met" and v2 == "met"
               else "falsified at matched KL" if "falsified" in (v1, v2) else "inconclusive")
    out["verdict"] = overall if n_min >= min_seeds else f"interim ({n_min} seed(s) per cell; registered verdict needs {min_seeds}): {overall}"
    return out
