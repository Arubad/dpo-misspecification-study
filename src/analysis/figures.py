"""Collect metrics from results/ and draw the paper's figures.

    python -m src.run analyze --results results

Figures (PNG + CSV of the plotted numbers, in results/figures/):
  fig1_length_vs_gamma.png      H1: mean length (CI) vs gamma/beta, KL vs gamma
  fig2_winrate_vs_epsilon.png   H2: win-rate loss vs numerical epsilon, margin IQR
  fig3_auxdpo_recovery.png      H3: recovery in the policy-class cell vs the mixture cell
  fig4_convergence.png          E6: ||theta_n - theta_T||^2 vs a_n with the C a_n + b fit
  control_eta.json              expected-to-fail control verdict
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from ..common.stats import linear_fit
from .hypotheses import _cell_table, _factors, baseline, control_eta, e4_13_fixed_step, e5b_auxdpo_scaled, e7_matched_kl, positive_control, severity_table, test_h1, test_h2, test_h3


def load_epsilons(path: str) -> Dict[float, float]:
    """minority_mass -> epsilon.  Non-numeric keys (e.g. ``control_eta``) are reported separately, not parsed (B1)."""
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        try:
            out[float(k)] = float(v["epsilon"])
        except (TypeError, ValueError):
            continue
    return out


def load_all_metrics(results_root: str) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    for path in glob.glob(os.path.join(results_root, "*", "*", "metrics.json")):
        with open(path) as f:
            m = json.load(f)
        exp = m.get("_meta", {}).get("experiment_id") or path.split(os.sep)[-3]
        out.setdefault(exp, []).append(m)
    return out


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fig_length_vs_gamma(rows: List[Dict], beta: float, out: str) -> None:
    plt = _plt()
    df = _cell_table(rows)
    if df.empty or "gamma" not in df:
        return
    df = df[((df["beta"] - beta).abs() < 1e-12) & (df["minority_mass"] == 0) & (df["label_flip_eta"] == 0) & (df["algorithm"] == "dpo") & (df["capacity"] == "full")]
    df = df.drop_duplicates(subset=["gamma", "seed"])
    g = df.groupby("gamma").agg(length=("mean_length", "mean"), lo=("mean_length_lo", "mean"), hi=("mean_length_hi", "mean"), kl=("kl_to_ref", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].errorbar(g["gamma"] / beta, g["length"], yerr=[g["length"] - g["lo"], g["hi"] - g["length"]], marker="o")
    ax[0].set_xlabel("gamma / beta (nats per token)")
    ax[0].set_ylabel("mean response length (tokens)")
    ax[1].plot(g["gamma"], g["kl"], marker="o")
    ax[1].set_xlabel("gamma")
    ax[1].set_ylabel("KL(pi || pi_ref)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    g.to_csv(out.replace(".png", ".csv"), index=False)


def fig_winrate_vs_epsilon(rows: List[Dict], epsilons: Dict[float, float], out: str) -> None:
    plt = _plt()
    df = _cell_table(rows)
    if df.empty or "minority_mass" not in df:
        return
    df = df[(df["algorithm"] == "dpo") & (df["capacity"] == "full") & (df["gamma"] == 0) & (df["label_flip_eta"] == 0) & (~df["bt_twin"].fillna(False).astype(bool))]
    # H2's cells only: the baseline and the two-annotator mixtures (the K = 3 cell shares minority_mass 0.5)
    if "K_annotators" in df:
        df = df[(df["minority_mass"] == 0) | (df["K_annotators"].fillna(2).astype(int) == 2)]
    df = df.drop_duplicates(subset=["minority_mass", "seed"])
    df["eps"] = df["minority_mass"].map(epsilons)
    # evaluate_cell stores the win-rate CI under win_rate_ci (B2)
    g = df.groupby("eps").agg(wr=("win_rate", "mean"), lo=("win_rate_ci_lo", "mean"), hi=("win_rate_ci_hi", "mean"), iqr=("margin_iqr", "mean"), rho=("calibration_rho", "mean")).reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    ax[0].errorbar(g["eps"], g["wr"], yerr=[g["wr"] - g["lo"], g["hi"] - g["wr"]], marker="o")
    ax[0].set_xlabel("epsilon (KL to BT family)")
    ax[0].set_ylabel("win-rate vs reference (majority reward)")
    ax[1].plot(g["eps"], g["iqr"], marker="o")
    ax[1].set_xlabel("epsilon")
    ax[1].set_ylabel("implicit-reward margin IQR")
    ax[2].plot(g["eps"], g["rho"], marker="o")
    ax[2].set_xlabel("epsilon")
    ax[2].set_ylabel("calibration Spearman(implicit, r*)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    g.to_csv(out.replace(".png", ".csv"), index=False)


def fig_convergence(results_root: str, out: str) -> Dict:
    plt = _plt()
    curves = glob.glob(os.path.join(results_root, "E6*", "*", "convergence_curve.csv"))
    if not curves:
        return {}
    fig, ax = plt.subplots(figsize=(5, 3.5))
    fits = {}
    for c in curves:
        df = pd.read_csv(c)
        fit = linear_fit(df["a_n"].values, df["sq_dist_to_final"].values)  # sq_dist ~ C a_n + b
        name = os.path.basename(os.path.dirname(c))
        fits[name] = fit
        ax.plot(df["a_n"], df["sq_dist_to_final"], marker="o", label=f"{name} (b={fit['intercept']:.3g})")
    ax.set_xlabel("a_n (fast step size)")
    ax.set_ylabel("||theta_n - theta_T||^2")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fits


def analyze(results_root: str, epsilons: Dict[float, float] | None = None, beta: float = 0.1, exclude_smoke: bool = True) -> Dict:
    figdir = os.path.join(results_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    allm = load_all_metrics(results_root)
    if exclude_smoke:
        allm.pop("SMOKE", None)
    rows = [r for exp in sorted(allm) for r in allm[exp]]  # every test selects its cells by run factors
    # matched-KL runs (E7, amendment 2026-12-22) stop early: they enter only their own analysis, never the one-epoch tests
    e7_rows = [r for r in rows if _factors(r).get("stop_at_kl")]
    rows = [r for r in rows if not _factors(r).get("stop_at_kl")]
    eps_path = os.path.join(results_root, "cache", "epsilon_by_minority_mass.json")
    if epsilons is None and os.path.exists(eps_path):
        epsilons = load_epsilons(eps_path)
    epsilons = epsilons or {}
    report: Dict = {"experiments_found": {k: len(v) for k, v in allm.items()}}
    report["positive_control"] = positive_control(rows, beta)
    report["control_eta"] = control_eta(rows, beta)
    if any(_factors(r).get("gamma", 0) > 0 for r in rows):
        fig_length_vs_gamma(rows, beta, os.path.join(figdir, "fig1_length_vs_gamma.png"))
        report["H1"] = test_h1(rows, beta)
    if any(_factors(r).get("minority_mass", 0) > 0 for r in rows):
        if epsilons:
            fig_winrate_vs_epsilon(rows, epsilons, os.path.join(figdir, "fig2_winrate_vs_epsilon.png"))
            report["H2"] = test_h2(rows, epsilons, beta=beta)
        else:
            report["H2"] = {"verdict": "inconclusive", "reason": "no epsilon_by_minority_mass.json; run `python -m src.run epsilon` first"}
    if any(_factors(r).get("algorithm") == "auxdpo" for r in rows):
        report["H3"] = test_h3(rows, beta)
    if any(_factors(r).get("auxdpo_variant") == "paper_scaled" for r in rows):
        report["E5b_auxdpo_scaled"] = e5b_auxdpo_scaled(rows, beta)
    cell_eps_path = os.path.join(results_root, "cache", "epsilon_by_cell.json")
    eps_by_cell = {}
    if os.path.exists(cell_eps_path):
        with open(cell_eps_path) as f:
            eps_by_cell = {k: float(v["epsilon"]) for k, v in json.load(f).items()}
    geom_path = os.path.join(results_root, "cache", "target_geometry_by_cell.json")
    geom_by_cell = {}
    if os.path.exists(geom_path):
        with open(geom_path) as f:
            geom_by_cell = json.load(f)
    report["severity"] = severity_table(rows, eps_by_cell, beta, geom_by_cell=geom_by_cell)
    # E4.13 scores against the registered label-only values committed with amendment 2026-12-04h (notebook 03's
    # output predates the fixed-step fields), so the analysis uses exactly what was registered
    reg_geom = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "paper", "notes", "data", "target_geometry_fixed_step.json")
    if os.path.exists(reg_geom):
        with open(reg_geom) as f:
            report["E4_13_fixed_step"] = e4_13_fixed_step(rows, json.load(f), beta)
    if e7_rows and os.path.exists(reg_geom):
        with open(reg_geom) as f:
            report["E7_matched_kl"] = e7_matched_kl(e7_rows, json.load(f), beta)
    gates = [report["positive_control"].get("verdict", ""), report["control_eta"].get("verdict", "")]
    if any(g.startswith("FAILED") for g in gates):
        report["GATE"] = "a gate failed: per the pre-registration, no hypothesis verdict may be reported until it passes"
    report["E6_convergence_fits"] = fig_convergence(results_root, os.path.join(figdir, "fig4_convergence.png"))
    with open(os.path.join(figdir, "hypothesis_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(json.dumps({k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else v) for k, v in report.items() if k != "E6_convergence_fits"}, indent=2, default=str))
    return report
