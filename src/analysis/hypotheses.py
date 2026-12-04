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


def test_h3(rows: List[Dict], beta: float = 0.1) -> Dict:
    """H3 (v0.2): AuxDPO recovers >= 50% of the policy-class gap (restricted vs full capacity, well-specified labels)
    in >= 2 of 3 seeds AND < 20% of the largest-eps mixture gap.  Refuted if > 50% of the mixture gap or < 20% of the
    policy-class gap.  ``rows``: all runs (baseline, restricted dpo/auxdpo, mixture dpo/auxdpo)."""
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
        out["verdict"] = "cell invalid: mixture cell shows no significant win-rate gap" if mx is not None else "inconclusive"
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
