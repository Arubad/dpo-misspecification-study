"""Figures for the tabular testbed (PNG + the JSON report they are drawn from)."""
from __future__ import annotations

import os
from typing import Dict


def draw(report: Dict, out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "T2_h1" in report:
        rows = report["T2_h1"]["rows"]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        g = [r["gamma"] for r in rows]
        ax[0].plot(g, [r["P_label_is_longer"] for r in rows], marker="o")
        ax[0].set_xscale("symlog", linthresh=0.005)
        ax[0].set_xlabel("gamma (nats per token)")
        ax[0].set_ylabel("P(label = longer response)")
        ax[0].set_title("label saturation")
        ax[1].plot(g, [r["final"]["mean_length"] for r in rows], marker="o")
        ax[1].set_xscale("symlog", linthresh=0.005)
        ax[1].set_xlabel("gamma")
        ax[1].set_ylabel("mean length under pi (tokens)")
        ax[1].set_title("length at the optimum")
        for r in rows:
            if r["gamma"] > 0:
                steps = sorted(int(k) for k in r["implied_gamma_at_steps"])
                ax[2].plot(steps, [r["implied_gamma_at_steps"][k] / r["gamma"] for k in steps], label=f"gamma={r['gamma']}")
        ax[2].axhline(1.0, color="k", lw=0.8, ls="--")
        ax[2].set_xlabel("optimiser step")
        ax[2].set_ylabel("implied gamma / true gamma")
        ax[2].set_title("calibration along training")
        ax[2].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "T2_h1_calibration.png"), dpi=150)
        plt.close(fig)

    if "T3_h2" in report:
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for key, rows in report["T3_h2"].items():
            for lam in sorted({r["lambda"] for r in rows}):
                rr = [r for r in rows if r["lambda"] == lam]
                lab = f"{key}, lambda={lam}"
                ax[0].plot([r["epsilon"] for r in rr], [r["win_rate_loss"] for r in rr], marker="o", label=lab)
                ax[1].plot([r["m"] for r in rr], [r["win_rate_mixture_minus_twin"] for r in rr], marker="o", label=lab)
                ax[2].plot([r["m"] for r in rr], [r["implied_tilt_f"] for r in rr], marker="o", label=lab)
        ax[0].set_xlabel("epsilon (nats per pair)")
        ax[0].set_ylabel("win-rate loss vs well-specified")
        ax[0].set_title("H2 dose-response at the optimum")
        ax[1].set_xlabel("minority mass m")
        ax[1].set_ylabel("win-rate: mixture minus BT twin")
        ax[1].set_title("leaving the BT family costs nothing")
        ax[2].set_xlabel("minority mass m")
        ax[2].set_ylabel("implied sentiment tilt (coef_f / coef_r*)")
        ax[2].set_title("what the loss is made of")
        ax[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "T3_h2_dose_response.png"), dpi=150)
        plt.close(fig)
