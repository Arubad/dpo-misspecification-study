"""E4.10 mechanism check in the tabular testbed, world matched to the pilot cache's within-prompt statistics
(SD z r* 0.56, SD z f 0.51, corr 0.16; K = 4; s = 2; lambda = 1; beta = 0.1).

For the six severity cells (eta control, m = 0.2, 0.5, BT twin, 0.8, K = 3) plus the baseline: epsilon, the
label-only predicted deficit (src/analysis/target_geometry.py), and the r*-gain loss 1 - gain(cell)/gain(baseline)
after (a) a short full-batch run (near the reference), (b) the population optimum (tabular policy), and (c) one epoch
of sampled labels, 3 of 6 pairs per prompt, MLP policy on (z r*, z f, length) (the LLM-like regime), several seeds.
Prints the rank correlation of loss with the predicted deficit and with epsilon in each regime.

usage: python paper/notes/theory_checks/check_severity_tabular.py [--full]
  --full: world matched to the full 5,000-prompt cache instead (SD z r* 0.54, SD z f 0.57, corr 0.11, length SD 44)
"""
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from src.analysis.target_geometry import target_geometry_for_cell  # noqa: E402
from src.common.stats import spearman  # noqa: E402
from src.tabular.core import Policy, fit, label_probs, make_world, policy_metrics  # noqa: E402
from src.tabular.experiments import BETA, S, _eps, _sgd_sampled  # noqa: E402

torch.set_num_threads(4)
BASE = {"reward_scale": S, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0}
CELLS = {
    "baseline": {},
    "eta0.1": {"label_flip_eta": 0.1},
    "m0.2": {"mixture": {"K": 2, "minority_mass": 0.2}},
    "m0.5": {"mixture": {"K": 2, "minority_mass": 0.5}},
    "m0.5_twin": {"mixture": {"K": 2, "minority_mass": 0.5}, "bt_twin": True},
    "m0.8": {"mixture": {"K": 2, "minority_mass": 0.8}},
    "K3_m0.5": {"mixture": {"K": 3, "minority_mass": 0.5}},
    "m1.0": {"mixture": {"K": 2, "minority_mass": 1.0}},
}
WORLDS = {"pilot": dict(sd_r=0.56, sd_f=0.51, rho_rf=0.16, len_sd=48.0), "full": dict(sd_r=0.54, sd_f=0.57, rho_rf=0.11, len_sd=44.0)}


def main(P=3000, n_seeds=4, world="pilot"):
    print("world:", world, WORLDS[world])
    w = make_world(P=P, K=4, seed=5, **WORLDS[world])
    df = pd.DataFrame({"prompt_idx": np.repeat(np.arange(P), 4), "sample_idx": np.tile(np.arange(4), P), "split": "train",
                       "rstar_z": w.rz.ravel(), "f_z": w.fz.ravel(), "n_tokens": w.length.ravel()})
    rows = {}
    for name, c in CELLS.items():
        a = dict(BASE, **c)
        p = label_probs(w, a)
        g = target_geometry_for_cell(df, a, max_prompts=P)
        out = {"eps": _eps(w, p), "pred_deficit": g["pred_rgain_deficit_near_ref"], "pred_deficit_opt": g["pred_rgain_deficit_opt"], "borda_tilt": g["borda_tilt"]}
        pol = Policy(w, "tabular"); fit(pol, p, BETA, steps=15, lr=0.01)
        m = policy_metrics(pol, w, BETA, S); out["gain_near"], out["kl_near"] = m["rstar_gain"], m["kl_to_ref"]
        pol = Policy(w, "tabular"); fit(pol, p, BETA, steps=3000, lr=0.05)
        m = policy_metrics(pol, w, BETA, S); out["gain_opt"], out["kl_opt"] = m["rstar_gain"], m["kl_to_ref"]
        gs, ts = [], []
        for sd in range(n_seeds):
            r = _sgd_sampled(w, p, sd, "mlp", ["rstar", "f", "len"], pairs_per_prompt=3, epochs=1, lr=0.01)
            gs.append(r["rstar_gain"]); ts.append(r.get("implied_tilt_f", np.nan))
        out["gain_sgd"], out["gain_sgd_sd"], out["tilt_sgd"] = float(np.mean(gs)), float(np.std(gs) / np.sqrt(n_seeds)), float(np.nanmean(ts))
        rows[name] = out
        print(name, {k: round(v, 5) for k, v in out.items()}, flush=True)
    b = rows["baseline"]
    for v in rows.values():
        for reg in ("near", "opt", "sgd"):
            v[f"loss_{reg}"] = 1 - v[f"gain_{reg}"] / b[f"gain_{reg}"]
    cells = [k for k in rows if k != "baseline"]
    print(f"\n{'cell':10s} {'eps':>9s} {'pred':>7s} {'loss_near':>9s} {'loss_opt':>9s} {'loss_sgd':>9s} {'tilt_B':>7s} {'tilt_sgd':>8s}")
    for k in cells:
        v = rows[k]
        print(f"{k:10s} {v['eps']:9.2e} {v['pred_deficit']:7.4f} {v['loss_near']:9.4f} {v['loss_opt']:9.4f} {v['loss_sgd']:9.4f} {v['borda_tilt']:7.3f} {v['tilt_sgd']:8.3f}")
    for reg in ("near", "opt", "sgd"):
        L = np.array([rows[k][f"loss_{reg}"] for k in cells])
        print(reg, "spearman(loss, pred_deficit) =", round(spearman(np.array([rows[k]["pred_deficit"] for k in cells]), L), 3),
              " spearman(loss, eps) =", round(spearman(np.array([rows[k]["eps"] for k in cells]), L), 3))
    print("baseline sgd gain SE / gain:", round(b["gain_sgd_sd"] / b["gain_sgd"], 4), " kl near/opt/sgd-free:", round(b["kl_near"], 4), round(b["kl_opt"], 3))


if __name__ == "__main__":
    main(world="full" if "--full" in sys.argv else "pilot")
