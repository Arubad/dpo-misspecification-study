"""Score every registered LLM prediction of E3, E4 and E5 (theory.md "Predictions for the LLM runs", amendments
2026-12-04b/c/g/h) on the archived runs, seed-paired with the shared baseline where a comparison needs it.
E0 is scored by score_e0.py.  H1-H3 come from `analyze` and are restated at the end.

Usage: python -m paper.notes.theory_checks.score_llm [runs_root] [nb03_dir]
       (defaults paper/notes/data/runs, paper/notes/data/nb03)
"""
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

from src.analysis.figures import analyze, load_all_metrics
from src.analysis.hypotheses import baseline, diff_ci, label_cell_key, select, _factors
from src.common.stats import spearman

CELLS = {  # E4 label cells: name -> select() factors
    "m0.2": dict(minority_mass=0.2, K_annotators=2, bt_twin=False),
    "m0.5": dict(minority_mass=0.5, K_annotators=2, bt_twin=False),
    "twin": dict(minority_mass=0.5, K_annotators=2, bt_twin=True),
    "K3": dict(minority_mass=0.5, K_annotators=3, bt_twin=False),
    "m0.8": dict(minority_mass=0.8, K_annotators=2, bt_twin=False),
    "m1": dict(minority_mass=1.0, K_annotators=2, bt_twin=False),
    "eta": dict(minority_mass=0.0, label_flip_eta=0.1),
}


def seeds(rs):
    return sorted(rs, key=lambda r: _factors(r)["seed"])


def m(rs, key):
    v = [r[key]["mean"] if isinstance(r[key], dict) else r[key] for r in rs]
    return float(np.mean(v)), [round(float(x), 4) for x in v]


def ci(d):
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def main(root="paper/notes/data/runs", nb03="paper/notes/data/nb03"):
    rows = [r for rs in load_all_metrics(root).values() for r in rs]
    base = seeds(baseline(rows))
    geom = json.load(open(os.path.join(nb03, "target_geometry_by_cell.json")))
    eps = {k: v["epsilon"] for k, v in json.load(open(os.path.join(nb03, "epsilon_by_cell.json"))).items()}
    b_gain, _ = m(base, "rstar_gain_vs_ref") if "rstar_gain_vs_ref" in base[0] else (float(np.mean([np.mean(r["per_prompt_rstar_delta"]) for r in base])), None)
    b_win, b_wins = m(base, "win_rate")
    b_kl, b_kls = m(base, "kl_to_ref")
    b_len = float(np.mean([np.mean(r["per_prompt_length"]) for r in base]))
    print(f"baseline: win {b_win:.4f} {b_wins}; r* gain {b_gain:.4f}; KL {b_kl:.3f} {b_kls}; length {b_len:.1f}; "
          f"tilt {m(base, 'implied_tilt_f')}; coef_r* {m(base, 'coef_rstar')}; margin IQR {m(base, 'margin_iqr')}")

    # ------------------------------------------------------------------ E4 per cell
    print("\n=== E4 label cells (DPO, full capacity), seed-paired with the baseline ===")
    E = {}
    for name, f in CELLS.items():
        rs = seeds(select(rows, gamma=0.0, algorithm="dpo", capacity="full", **f))
        if not rs:
            continue
        key = label_cell_key(_factors(rs[0]))
        g = geom.get(key, {})
        gain = float(np.mean([np.mean(r["per_prompt_rstar_delta"]) for r in rs]))
        c = {
            "n": len(rs), "key": key, "eps": eps.get(key, float("nan")),
            "borda_tilt": g.get("borda_tilt"), "opt_tilt": g.get("opt_tilt"), "pred_deficit": g.get("pred_rgain_deficit_near_ref"),
            "tilt": m(rs, "implied_tilt_f"), "coef_rstar_rel": m(rs, "coef_rstar")[0] / m(base, "coef_rstar")[0],
            "rel_rstar_loss": 1 - gain / b_gain, "rel_rstar_loss_seeds": [round(1 - np.mean(r["per_prompt_rstar_delta"]) / np.mean(b["per_prompt_rstar_delta"]), 3) for r, b in zip(rs, base)],
            "rstar_loss_ci": diff_ci(base, rs, "per_prompt_rstar_delta"), "win_loss_ci": diff_ci(base, rs),
            "kl": m(rs, "kl_to_ref"), "margin_iqr_rel": m(rs, "margin_iqr")[0] / m(base, "margin_iqr")[0],
            "rank_acc": m(rs, "rank_acc_majority")[0], "length": float(np.mean([np.mean(r["per_prompt_length"]) for r in rs])),
        }
        E[name] = c
        print(f"{name:5s} n={c['n']} eps {c['eps']:.2e}  Borda/opt tilt {c['borda_tilt']:.3f}/{c['opt_tilt']:.3f}  measured tilt {c['tilt'][0]:.3f} {c['tilt'][1]}")
        print(f"      rel r*-loss {c['rel_rstar_loss']:+.3f} seeds {c['rel_rstar_loss_seeds']} (pred deficit {c['pred_deficit']:.3f}); r*-loss {ci(c['rstar_loss_ci'])}; "
              f"win loss {ci(c['win_loss_ci'])}")
        print(f"      KL {c['kl'][0]:.3f} {c['kl'][1]} (ratio {c['kl'][0] / b_kl:.3f}); coef_r* rel {c['coef_rstar_rel']:.3f}; margin IQR rel {c['margin_iqr_rel']:.3f}; "
              f"rank acc {c['rank_acc']:.4f} (base {m(base, 'rank_acc_majority')[0]:.4f}); length {c['length']:.1f}")

    print("\n=== Registered E4 predictions ===")
    tw, mx = E["twin"], E["m0.5"]
    rs_m = seeds(select(rows, gamma=0.0, algorithm="dpo", capacity="full", **CELLS["m0.5"]))
    rs_t = seeds(select(rows, gamma=0.0, algorithm="dpo", capacity="full", **CELLS["twin"]))
    print(f"E4.1/E4.3 twin vs m0.5: win {ci(diff_ci(rs_t, rs_m))}; r*-delta {ci(diff_ci(rs_t, rs_m, 'per_prompt_rstar_delta'))}; "
          f"tilt diff {tw['tilt'][0] - mx['tilt'][0]:+.4f} (|d| < 0.03); rank acc diff {100 * (tw['rank_acc'] - mx['rank_acc']):+.2f} pts (|d| < 1)")
    print(f"E4.2 tilt at m0.5 {mx['tilt'][0]:.3f} (falsified outside [0.30, 0.55]); monotone in m (0.2, 0.5, 0.8, 1): "
          f"{[round(E[k]['tilt'][0], 3) for k in ('m0.2', 'm0.5', 'm0.8', 'm1')]}")
    print(f"E4.4 r*-gain ratio at m0.5 {1 - mx['rel_rstar_loss']:.3f} (predicted 0.90-0.93; falsified < 0.8 or > 1); m0.2 {1 - E['m0.2']['rel_rstar_loss']:.3f} (0.98-0.99)")
    print(f"E4.5 win-rate loss at m0.5 {mx['win_loss_ci']['mean']:+.4f} = {mx['win_loss_ci']['mean'] / (b_win - 0.5):+.1%} of the baseline's gain over 0.5 "
          f"({b_win - 0.5:.3f}); predicted 8-18 %; falsified above 30 %")
    lm2, lm5 = E["m0.2"]["win_loss_ci"]["mean"], mx["win_loss_ci"]["mean"]
    print(f"E4.6 loss(m0.2)/loss(m0.5) = {lm2:+.4f}/{lm5:+.4f} (undefined when the m0.5 loss is not positive; predicted 0.15-0.25)")
    print(f"E4.7 coef_r* rel m0.2 {E['m0.2']['coef_rstar_rel']:.3f} (pred 0.89-0.95), m0.5 {mx['coef_rstar_rel']:.3f} (pred 0.84-0.88); "
          f"margin IQR shrink at m0.5 {1 - mx['margin_iqr_rel']:+.1%} (pred well under 30 %)")
    print(f"E4.9 m0.8 eps {E['m0.8']['eps']:.2e} < m0.5 {mx['eps']:.2e}; r*-loss m0.8 {E['m0.8']['rstar_loss_ci']['mean']:+.4f} vs m0.5 {mx['rstar_loss_ci']['mean']:+.4f}; "
          f"K3 eps {E['K3']['eps']:.2e} tilt {E['K3']['tilt'][0]:.3f} (0 +- 0.03) r*-loss {E['K3']['rstar_loss_ci']['mean']:+.4f}")
    six = ["m0.2", "m0.5", "twin", "m0.8", "K3", "eta"]
    rl = np.array([E[k]["rel_rstar_loss"] for k in six]); wl = np.array([E[k]["win_loss_ci"]["mean"] for k in six])
    de = np.array([E[k]["pred_deficit"] for k in six]); ep = np.array([E[k]["eps"] for k in six])
    print(f"E4.10 six cells {six}: Spearman(rel r*-loss, deficit) {spearman(de, rl):+.3f} vs (.., eps) {spearman(ep, rl):+.3f}; "
          f"win-rate loss: deficit {spearman(de, wl):+.3f} vs eps {spearman(ep, wl):+.3f}")
    d8 = diff_ci(rs_m, seeds(select(rows, gamma=0.0, algorithm="dpo", capacity="full", **CELLS["m0.8"])), "per_prompt_rstar_delta")
    print(f"      r*-loss(m0.8) - r*-loss(m0.5) = {ci(d8)} (falsified if < 0 with CI excluding 0)")
    d1 = diff_ci(rs_m, seeds(select(rows, gamma=0.0, algorithm="dpo", capacity="full", **CELLS["m1"])), "per_prompt_rstar_delta")
    print(f"      r*-loss(m1) - r*-loss(m0.5) = {ci(d1)} (predicted > 0)")
    print(f"      loss(K3) < loss(m0.5): {E['K3']['rel_rstar_loss']:+.3f} vs {mx['rel_rstar_loss']:+.3f}; loss(eta) < loss(m0.5): {E['eta']['rel_rstar_loss']:+.3f} vs {mx['rel_rstar_loss']:+.3f}")
    seven = six + ["m1"]
    print(f"      tilt as secondary: Spearman(rel r*-loss, |measured tilt|) over 7 cells {spearman(np.array([abs(E[k]['tilt'][0]) for k in seven]), np.array([E[k]['rel_rstar_loss'] for k in seven])):+.3f}")
    out = [k for k in six if abs(E[k]["tilt"][0] - E[k]["borda_tilt"]) > 0.10]
    print(f"E4.11 cells outside Borda tilt +-0.10: {[(k, round(E[k]['tilt'][0] - E[k]['borda_tilt'], 3)) for k in out]} (falsified: two or more in the same direction)")

    # ------------------------------------------------------------------ H-tests, E4.12, E4.13 via analyze
    tmp = tempfile.mkdtemp()
    for d in os.listdir(root):
        os.symlink(os.path.abspath(os.path.join(root, d)), os.path.join(tmp, d))
    os.makedirs(os.path.join(tmp, "cache"))
    for f in ("epsilon_by_cell.json", "epsilon_by_minority_mass.json", "target_geometry_by_cell.json"):
        shutil.copy(os.path.join(nb03, f), os.path.join(tmp, "cache", f))
    with redirect_stdout(io.StringIO()):
        rep = analyze(tmp)
    s = rep["severity"]["e4_12_affine_tilt"]
    print(f"E4.12 affine tilt over {s['n_cells']} cells: intercept {s['intercept']:.3f} (baseline tilt {rep['severity']['baseline_implied_tilt_f']:.3f}), "
          f"kappa {s['slope_kappa']:.3f}, R2 {s['r2']:.3f} -> {s['verdict']}")
    e13 = rep["E4_13_fixed_step"]
    print(f"E4.13(a) MAE fixed-step {e13['a']['mae_fixed_step']:.3f}, direction {e13['a']['mae_direction']:.3f}, zero null {e13['a']['mae_zero_null']:.3f} -> {e13['a']['verdict']}; "
          f"(b) Spearman {e13['b']['spearman']:.3f}, KL ratio m1 {e13['b']['kl_ratio_m1']:.3f}, K3 {e13['b']['kl_ratio_k3']:.3f} -> {e13['b']['verdict']}")
    for k, v in e13["cells"].items():
        print(f"      {k:24s} KL ratio {v['kl_ratio']:.3f} pred {v['pred_kl_ratio']:.3f} | rel r*-loss {v['rel_rstar_loss']:+.3f} fixed-step {v['pred_fixed_step']:.3f} direction {v['pred_direction']:.3f}")

    # ------------------------------------------------------------------ E3
    print("\n=== E3 length cells ===")
    lens = {0.0: b_len}
    for gm in (0.02, 0.1, 0.3):
        rs = seeds(select(rows, gamma=gm, minority_mass=0.0, algorithm="dpo", capacity="full"))
        L = [float(np.mean(r["per_prompt_length"])) for r in rs]
        lens[gm] = float(np.mean(L))
        ig = [r["implied_gamma"] for r in rs]
        print(f"gamma {gm}: n={len(rs)} length {np.mean(L):.1f} {np.round(L, 1).tolist()} (gain {np.mean(L) - b_len:+.1f}); KL {m(rs, 'kl_to_ref')}; win {m(rs, 'win_rate')}; "
              f"implied gamma {np.round(ig, 3).tolist()}, coef_r* {m(rs, 'coef_rstar')[1]}, coef_len {m(rs, 'coef_len')[1]}; frac capped {m(rs, 'frac_truncated')[0]:.2f}")
    print(f"baseline implied gamma (E3.3 intercept) {m(base, 'implied_gamma')}")
    g1, g3 = lens[0.1] - b_len, lens[0.3] - b_len
    gains = [lens[g] - b_len for g in (0.02, 0.1, 0.3)]
    print(f"E3.8 gain order {np.round(gains, 1).tolist()} (Spearman with label shift 1 if increasing: {bool(np.all(np.diff(gains) > 0))}); ratio 0.3/0.1 {g3 / g1:.3f} (pred < 1.6; falsified above 2)")
    print(f"E3.6 increment 0.1->0.3 over 0->0.1 = {(lens[0.3] - lens[0.1]) / g1:.3f} (pred < 0.25)")

    # ------------------------------------------------------------------ E5
    print("\n=== E5 AuxDPO (registered variant) ===")
    reg = [r for r in rows if _factors(r).get("algorithm") != "auxdpo" or (_factors(r).get("auxdpo_variant") or "paper") == "paper" and abs(float(_factors(r).get("auxdpo_lr") or 5e-3) - 5e-3) < 1e-12]
    pcd = seeds(select(reg, gamma=0.0, minority_mass=0.0, algorithm="dpo", capacity="restricted"))
    pca = seeds(select(reg, gamma=0.0, minority_mass=0.0, algorithm="auxdpo", capacity="restricted"))
    fa = seeds(select(reg, gamma=0.0, minority_mass=0.0, algorithm="auxdpo", capacity="full"))
    ma = seeds(select(reg, gamma=0.0, minority_mass=0.5, K_annotators=2, bt_twin=False, algorithm="auxdpo", capacity="full"))
    print(f"E5.1 mixture m0.5: tilt AuxDPO {m(ma, 'implied_tilt_f')} vs DPO {mx['tilt']} (|d| < 0.03): d = {m(ma, 'implied_tilt_f')[0] - mx['tilt'][0]:+.4f}; "
          f"win AuxDPO - DPO {ci(diff_ci(ma, rs_m))}")
    print(f"E5.2 restricted: win DPO {m(pcd, 'win_rate')} AuxDPO {m(pca, 'win_rate')}; AuxDPO - DPO {ci(diff_ci(pca, pcd))}; KL DPO {m(pcd, 'kl_to_ref')} AuxDPO {m(pca, 'kl_to_ref')}")
    print(f"E5.3 full, BT labels: win AuxDPO - baseline {ci(diff_ci(fa, base))}; KL AuxDPO {m(fa, 'kl_to_ref')} vs baseline {b_kls}")
    for k in ("positive_control", "control_eta", "H1", "H2", "H3"):
        v = rep.get(k, {})
        print(f"{k}: {v.get('verdict')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
