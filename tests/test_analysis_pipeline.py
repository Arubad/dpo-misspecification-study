"""CPU tests for the analysis pipeline on synthetic metrics.json trees (HANDOFF.md B1, B2, S4-S10).

The smoke test cannot reach these paths (its experiment id is SMOKE), which is how
two crashes in ``analyze`` survived until review.  Each scenario writes a results
tree shaped exactly like ``evaluate_cell`` + ``finish_entry`` output and checks
the verdict.  Run:  python -m pytest tests  (or python tests/test_analysis_pipeline.py)
"""
import json
import os
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from src.analysis.epsilon import epsilon_from_groups
from src.analysis.figures import analyze, load_epsilons
from src.common.config import iter_cells, load_yaml, resolve
from src.analysis.hypotheses import label_cell_key
from src.common.explog import run_factors
from src.common.stats import cluster_paired_bootstrap
from src.prefgen.annotate import annotate_prompt_group, annotator_rewards, bt_twin_probs, exact_pair_probs, mixture_weights

N_PROMPTS = 300
BASE_CFG = {"annotator": {"reward_scale": 2.0, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0},
            "train": {"algorithm": "dpo", "beta": 0.1, "seed": 0, "learning_rate": 2e-5, "epochs": 1}, "model": {"name": "m", "capacity": "full"}, "data": {"n_prompts": 5000}}


def _write(root, exp, cell, win_p, length, kl=1.0, iqr=1.0, seed_noise=0.0):
    """One run.  ``cell`` overrides the resolved config; per-prompt wins are Bernoulli(win_p) with a fixed prompt effect."""
    cfg = resolve(BASE_CFG, cell)
    f = run_factors(cfg)
    # common random numbers within a seed (stable across processes): cells differ only through win_p / length,
    # so the test checks the decision logic, not Bernoulli noise (power is examined separately)
    rng = np.random.default_rng(zlib.crc32(f"seed{cell.get('seed', 0)}".encode()))
    prompt_effect = np.random.default_rng(123).normal(0, 1, N_PROMPTS)  # shared across runs: makes pairing matter
    u = rng.random(N_PROMPTS)
    win = (u < 1 / (1 + np.exp(-(np.log(win_p / (1 - win_p)) + prompt_effect + seed_noise * rng.normal())))).astype(float)
    lens = np.maximum(1, length + rng.normal(0, 10, N_PROMPTS))
    d = os.path.join(root, exp, "_".join(f"{k}{v}" for k, v in cell.items()))
    os.makedirs(d, exist_ok=True)
    m = {
        "win_rate": float(win.mean()), "win_rate_ci": {"mean": float(win.mean()), "lo": float(win.mean() - .05), "hi": float(win.mean() + .05)},
        "mean_length": {"mean": float(lens.mean()), "lo": float(lens.mean() - 3), "hi": float(lens.mean() + 3)},
        "kl_to_ref": {"mean": kl, "lo": kl * .8, "hi": kl * 1.2}, "margin_iqr": iqr, "calibration_rho": .3, "rank_acc_majority": .6, "frac_identical_to_ref": .1,
        "per_prompt_win": win.tolist(), "per_prompt_rstar_delta": (win - .5).tolist(), "per_prompt_length": lens.tolist(),
        "per_prompt_kl": (kl + rng.normal(0, .1, N_PROMPTS)).tolist(),
        "_meta": {"experiment_id": exp, "cell": cell, "factors": f, "config_hash": "x"},
    }
    with open(os.path.join(d, "metrics.json"), "w") as fh:
        json.dump(m, fh)


def _tree(h3_gap=True, control_ok=True, pos_ok=True, with_control_eps_key=True):
    root = tempfile.mkdtemp()
    w0 = 0.70 if pos_ok else 0.50
    for s in range(3):
        _write(root, "E_base_wellspecified", {"seed": s}, w0, 100, kl=1.0, iqr=1.0)
        _write(root, "E0_control_eta", {"label_flip_eta": 0.1, "seed": s}, w0 if control_ok else 0.45, 101 if control_ok else 140)
        for g, L, kl in ((0.1, 150, 2.5), (0.3, 190, 4.0)):
            _write(root, "E3_gamma_sweep", {"gamma": g, "seed": s}, 0.6, L, kl=kl)
        for mm, wr, iq in ((0.2, 0.64, 0.8), (0.5, 0.58, 0.6)):
            _write(root, "E4_epsilon_sweep", {"minority_mass": mm, "K": 2, "seed": s}, wr, 100, iqr=iq)
        _write(root, "E5_auxdpo", {"algorithm": "dpo", "capacity": "restricted", "seed": s}, 0.55 if h3_gap else w0, 100)
        _write(root, "E5_auxdpo", {"algorithm": "auxdpo", "capacity": "restricted", "seed": s}, 0.67, 100)
        _write(root, "E5_auxdpo", {"algorithm": "auxdpo", "capacity": "full", "minority_mass": 0.5, "K": 2, "seed": s}, 0.585, 100)
        _write(root, "E5_auxdpo", {"algorithm": "auxdpo", "capacity": "full", "seed": s}, w0, 100)
    os.makedirs(os.path.join(root, "cache"))
    eps = {"0.0": {"epsilon": 0.0}, "0.2": {"epsilon": 0.03}, "0.5": {"epsilon": 0.08}}
    if with_control_eps_key:
        eps["control_eta"] = {"epsilon": 0.004}
    with open(os.path.join(root, "cache", "epsilon_by_minority_mass.json"), "w") as fh:
        json.dump(eps, fh)
    return root


def test_analyze_full_tree_no_crash_and_verdicts():
    root = _tree()
    rep = analyze(root)
    assert rep["positive_control"]["verdict"] == "passed", rep["positive_control"]
    assert rep["control_eta"]["verdict"] == "passed", rep["control_eta"]
    assert rep["H1"]["verdict"] == "confirmed", rep["H1"]
    assert rep["H2"]["verdict"] in ("confirmed", "under-powered"), rep["H2"]["verdict"]
    assert rep["H2"]["loss_at_max_eps_ci"]["lo"] > 0  # paired CI excludes zero for a 12-point loss
    assert rep["H3"]["verdict"] == "confirmed", rep["H3"]
    assert "GATE" not in rep
    for f in ("fig1_length_vs_gamma.png", "fig2_winrate_vs_epsilon.png", "hypothesis_report.json"):
        assert os.path.exists(os.path.join(root, "figures", f)), f


def test_epsilon_file_with_control_key_is_parsed():  # B1
    root = _tree(with_control_eps_key=True)
    eps = load_epsilons(os.path.join(root, "cache", "epsilon_by_minority_mass.json"))
    assert set(eps) == {0.0, 0.2, 0.5}
    analyze(root)
    assert os.path.exists(os.path.join(root, "figures", "fig2_winrate_vs_epsilon.png"))  # B2: figure 2 is drawn


def test_h3_no_policy_class_gap_is_cell_invalid():  # S6
    rep = analyze(_tree(h3_gap=False))
    assert rep["H3"]["verdict"].startswith("cell invalid"), rep["H3"]["verdict"]


def test_failed_control_raises_gate():
    rep = analyze(_tree(control_ok=False))
    assert rep["control_eta"]["verdict"].startswith("FAILED") and "GATE" in rep


def test_failed_positive_control_raises_gate():
    rep = analyze(_tree(pos_ok=False))
    assert rep["positive_control"]["verdict"].startswith("FAILED") and "GATE" in rep


def test_explicit_cells():  # S9
    cfg = {"cells": [{"a": 1}, {"a": 2, "seed": 0}], "sweep": {"seed": [0, 1], "beta": [0.1]}}
    assert list(iter_cells(cfg)) == [{"a": 1, "seed": 0, "beta": 0.1}, {"a": 1, "seed": 1, "beta": 0.1}, {"a": 2, "seed": 0, "beta": 0.1}]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    e5 = load_yaml(os.path.join(here, "configs", "auxdpo_cells.yaml"))
    assert len(list(iter_cells(e5, minimum=True))) == 12


def test_baseline_labels_identical_across_configs():  # S9 relies on this: K=2 with m=0 is the same annotator as K=1
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    group = [{"prompt_idx": 0, "sample_idx": k, "rstar_z": float(v), "f_z": float(f), "n_tokens": 50 + 10 * k} for k, (v, f) in enumerate(zip([.3, -1, 2, .1], [1, -1, 0, 2]))]
    a1 = {"reward_scale": 2.0, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0}
    a2 = dict(a1, mixture={"K": 2, "minority_mass": 0.0})
    pa, pb = annotate_prompt_group(group, a1, rng_a), annotate_prompt_group(group, a2, rng_b)
    assert [(p["chosen"], p["p_exact"]) for p in pa] == [(p["chosen"], p["p_exact"]) for p in pb]
    assert run_factors({"annotator": a1})["minority_mass"] == run_factors({"annotator": a2})["minority_mass"] == 0.0


def test_bt_twin_is_bt_and_same_label_uniforms():
    rng = np.random.default_rng(0)
    groups, twins = [], []
    for s in range(40):
        r = np.random.default_rng(s)
        rz, fz = r.normal(size=4), r.normal(size=4)
        cfg = {"reward_scale": 2.0, "axis_weight": 2.0, "mixture": {"K": 2, "minority_mass": 0.5}}
        p = exact_pair_probs(annotator_rewards(rz, fz, cfg), np.zeros(4), 0.0, mixture_weights(cfg))
        groups.append(p)
        twins.append(bt_twin_probs(p, 4))
    assert epsilon_from_groups(groups, 4)["epsilon"] > 1e-4
    assert epsilon_from_groups(twins, 4)["epsilon"] < 1e-8
    # DPO's population loss is linear in p, so for each pair the mixture and its twin give the same expected label
    # *only on average over the prompt's pairs* in the sense of the projection's first-order condition:
    for p, t in zip(groups, twins):
        for i in range(4):  # sum_j (p_ij - q_ij) = 0 for every item i  (stationarity of the projection)
            tot = sum((p[k] - t[k]) * (1 if k[0] == i else -1) for k in p if i in k)
            assert abs(tot) < 1e-5


def test_cluster_bootstrap_pairs_prompts():
    rng = np.random.default_rng(0)
    eff = rng.normal(0, 2, 300)  # strong prompt effect shared by both conditions
    A = np.stack([eff + 0.2 + rng.normal(0, .3, 300) for _ in range(3)])
    B = np.stack([eff + rng.normal(0, .3, 300) for _ in range(3)])
    paired = cluster_paired_bootstrap(lambda a, b: a - b, [A, B], n_boot=500)
    assert paired["lo"] > 0.1 and paired["hi"] < 0.3, paired  # pairing removes the prompt effect


def test_auxdpo_penalty_prefers_null_directions():
    import torch

    from src.train.auxdpo import AuxOffsets, auxdpo_penalties

    s = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])  # responses 0,1 share a gradient; so do 2,3
    cw, cl = torch.tensor([0, 2]), torch.tensor([1, 3])
    null_dir = torch.tensor([1.0, -1.0, 0.5, -0.5])  # sum_i delta_i s_i = 0: invisible to the policy class
    range_dir = torch.tensor([1.0, 1.0, 0.5, 0.5])
    pn = auxdpo_penalties(null_dir, s, cw, cl, 1.0, 0.0)["null"]
    pr = auxdpo_penalties(range_dir, s, cw, cl, 1.0, 0.0)["null"]
    assert pn < 1e-12 < pr
    a = AuxOffsets(4, cap=1.0)
    a.raw.data = torch.tensor([10.0, -10.0, 0.0, 0.1])
    assert a.value().abs().max() <= 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)


def test_severity_follows_tilt_not_epsilon_and_k3_stays_out_of_h2():
    """Severity analysis: K=3 and twin cells are reported per label cell and kept out of the H2 dose-response."""
    root = _tree()
    for s in range(3):
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.5, "K": 2, "bt_twin": True, "seed": s}, 0.58, 100)
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.5, "K": 3, "seed": s}, 0.69, 100)
    by_cell = {label_cell_key(run_factors(resolve(BASE_CFG, c))): {"epsilon": e} for c, e in (
        ({"minority_mass": 0.2, "K": 2}, 0.0015), ({"minority_mass": 0.5, "K": 2}, 0.003), ({"minority_mass": 0.5, "K": 2, "bt_twin": True}, 0.0),
        ({"minority_mass": 0.5, "K": 3}, 0.005), ({"label_flip_eta": 0.1}, 0.0036))}
    with open(os.path.join(root, "cache", "epsilon_by_cell.json"), "w") as fh:
        json.dump(by_cell, fh)
    rep = analyze(root)
    cells = rep["severity"]["cells"]
    assert set(cells) == set(by_cell)
    assert cells["m=0.5|K=3|eta=0|twin=0"]["win_rate_loss"]["mean"] < cells["m=0.5|K=2|eta=0|twin=0"]["win_rate_loss"]["mean"]
    assert abs(cells["m=0.5|K=2|eta=0|twin=1"]["epsilon"]) < 1e-12
    # the K=3 runs (win 0.69) must not leak into H2's m=0.5 cell (win 0.58)
    assert rep["H2"]["bt_twin"]["0.5"]["win_rate_mixture_minus_twin"]["mean"] == 0.0


def test_h2_uses_only_registered_masses_and_twin_tost_flags():
    """m = 0.8 and m = 1 are severity cells (amendment 2026-12-04d): they appear in the severity table, not in H2's curve."""
    root = _tree()
    for s in range(3):
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.8, "K": 2, "seed": s}, 0.52, 100)
        _write(root, "E4_epsilon_sweep", {"minority_mass": 1.0, "K": 2, "seed": s}, 0.50, 100)
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.5, "K": 2, "bt_twin": True, "seed": s}, 0.58, 100)
    rep = analyze(root)
    masses = [c["minority_mass"] for c in rep["H2"]["curve"]]
    assert 0.8 not in masses and 1.0 not in masses and 0.5 in masses
    assert "m=1|K=2|eta=0|twin=0" in rep["severity"]["cells"] and "m=0.8|K=2|eta=0|twin=0" in rep["severity"]["cells"]
    assert rep["H2"]["bt_twin"]["0.5"]["tost_win_rate"] in ("equivalent", "inconclusive", "different", "no CI")


def test_e5b_scaled_runs_do_not_enter_h3_and_get_own_report():  # amendment 2026-12-21
    root = _tree()
    rep0 = analyze(root)
    for s in range(3):  # exploratory arm whose restricted cell would flip H3 if it leaked in (it recovers nothing)
        _write(root, "E5b_auxdpo_scaled", {"algorithm": "auxdpo", "auxdpo_variant": "paper_scaled", "auxdpo_lr": 0.05, "capacity": "restricted", "seed": s}, 0.55, 100)
        _write(root, "E5b_auxdpo_scaled", {"algorithm": "auxdpo", "auxdpo_variant": "paper_scaled", "auxdpo_lr": 0.05, "capacity": "full", "seed": s}, 0.70, 100, kl=0.8)
    rep = analyze(root)
    assert rep["H3"]["verdict"] == rep0["H3"]["verdict"] == "confirmed", rep["H3"]
    assert rep["H3"]["policy_class_cell"]["recovery"]["mean"] == rep0["H3"]["policy_class_cell"]["recovery"]["mean"]
    arm = rep["E5b_auxdpo_scaled"]["arms"]["lr=0.05"]
    assert arm["n_restricted"] == arm["n_full"] == 3
    assert abs(arm["policy_class_cell"]["recovery"]["mean"]) < 1e-9  # same per-prompt wins as restricted DPO
    assert all(abs(v - 0.8) < 1e-9 for v in arm["kl_ratio_by_seed"].values())


def test_e5b_config_cells():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_yaml(os.path.join(here, "configs", "auxdpo_scaled.yaml"))
    cells = list(iter_cells(cfg))
    assert len(cells) == 8
    f = [run_factors(resolve(cfg, c)) for c in cells]
    assert all(x["algorithm"] == "auxdpo" and x["auxdpo_variant"] == "paper_scaled" for x in f)
    assert sorted({x["auxdpo_lr"] for x in f}) == [0.005, 0.05]
    assert sum(x["auxdpo_lr"] == 0.05 for x in f) == 6


def test_h3_policy_class_refutes_even_when_mixture_cell_invalid():  # registered "or" (2026-10-18); S6 invalidates cells only
    root = tempfile.mkdtemp()
    for s in range(3):
        _write(root, "E_base_wellspecified", {"seed": s}, 0.70, 100)
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.5, "K": 2, "seed": s}, 0.70, 100)  # no mixture gap
        _write(root, "E5_auxdpo", {"algorithm": "dpo", "capacity": "restricted", "seed": s}, 0.55, 100)
        _write(root, "E5_auxdpo", {"algorithm": "auxdpo", "capacity": "restricted", "seed": s}, 0.55, 100)  # recovers nothing
        _write(root, "E5_auxdpo", {"algorithm": "auxdpo", "capacity": "full", "minority_mass": 0.5, "K": 2, "seed": s}, 0.70, 100)
    rep = analyze(root)
    assert rep["H3"]["verdict"].startswith("refuted"), rep["H3"]["verdict"]
    assert "mixture cell invalid" in rep["H3"]["verdict"]


def test_fig2_uses_only_two_annotator_mixtures():  # the K = 3 cell shares minority_mass 0.5 and must not enter the H2 figure
    import pandas as pd
    root = tempfile.mkdtemp()
    for s in range(3):
        _write(root, "E_base_wellspecified", {"seed": s}, 0.60, 100)
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.5, "K": 2, "seed": s}, 0.70, 100)
        _write(root, "E4_epsilon_sweep", {"minority_mass": 0.5, "K": 3, "seed": s}, 0.40, 100)
    os.makedirs(os.path.join(root, "cache"), exist_ok=True)
    json.dump({"0.0": {"epsilon": 0.0}, "0.5": {"epsilon": 5e-4}}, open(os.path.join(root, "cache", "epsilon_by_minority_mass.json"), "w"))
    analyze(root)
    g = pd.read_csv(os.path.join(root, "figures", "fig2_winrate_vs_epsilon.csv"))
    assert g.loc[g["eps"] > 0, "wr"].iloc[0] > 0.62  # K = 2 runs only (about 0.70); pooling with K = 3 gives about 0.55


E7_CELLS = {  # label cell -> (cell overrides, steps to the KL target)
    "base": ({"minority_mass": 0.0, "K": 1}, 200), "eta": ({"label_flip_eta": 0.1}, 300), "k3": ({"minority_mass": 0.5, "K": 3}, 260),
    "m8": ({"minority_mass": 0.8, "K": 2}, 170), "m1": ({"minority_mass": 1.0, "K": 2}, 150)}


def _e7_tree(win_by_cell, kl=0.5, seeds=3):
    root = tempfile.mkdtemp()
    for s in range(seeds):
        _write(root, "E_base_wellspecified", {"seed": s}, 0.70, 100, kl=1.3)  # one-epoch runs, must not enter E7
        for name, (cell, steps) in E7_CELLS.items():
            c = {**cell, "train.stop_at_kl": 0.5, "seed": s}
            _write(root, "E7_matched_kl", c, win_by_cell[name], 100, kl=kl)
            d = os.path.join(root, "E7_matched_kl", "_".join(f"{k}{v}" for k, v in c.items()))
            m = json.load(open(os.path.join(d, "metrics.json")))
            m.update(stopped_at_step=steps + s, kl_clock_reached=True)
            json.dump(m, open(os.path.join(d, "metrics.json"), "w"))
    return root


def test_e7_runs_stay_out_of_one_epoch_tests():  # amendment 2026-12-22: early-stopped runs are not baselines
    root = _e7_tree({"base": 0.30, "eta": 0.30, "k3": 0.30, "m8": 0.30, "m1": 0.30})
    rep = analyze(root)
    assert rep["positive_control"]["verdict"] == "passed"  # uses the one-epoch baseline (0.70), not E7's 0.30
    assert "E7_matched_kl" in rep and rep["E7_matched_kl"]["baseline_kl"] == 0.5


def test_e7_direction_law_verdicts():
    # direction law true: shortened cells keep the baseline's gain, tilted cells lose
    rep = analyze(_e7_tree({"base": 0.75, "eta": 0.75, "k3": 0.75, "m8": 0.62, "m1": 0.55}))["E7_matched_kl"]
    assert rep["E7_2_short_minus_tilted"]["verdict"] == "met" and rep["E7_1_order"]["verdict"] == "met"
    assert rep["E7_3_base_minus_m1"]["verdict"] == "met" and rep["verdict"] == "supported at matched KL"
    assert rep["E7_5_steps_vs_target_size"]["verdict"] == "met" and rep["manipulation_check"]["passed"]
    # direction law false: tilted cells gain more than the shortened ones
    rep = analyze(_e7_tree({"base": 0.75, "eta": 0.62, "k3": 0.62, "m8": 0.75, "m1": 0.78}))["E7_matched_kl"]
    assert rep["E7_2_short_minus_tilted"]["verdict"] == "falsified" and rep["verdict"] == "falsified at matched KL"
    # off-target KL fails the manipulation check; too few seeds gives an interim verdict
    assert not analyze(_e7_tree({k: 0.7 for k in E7_CELLS}, kl=0.9))["E7_matched_kl"]["manipulation_check"]["passed"]
    assert analyze(_e7_tree({k: 0.7 for k in E7_CELLS}, seeds=2))["E7_matched_kl"]["verdict"].startswith("interim")


def test_e7_config_cells_match_one_epoch_cells():
    from src.common.config import cell_name
    b = load_yaml(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "matched_kl.yaml"))
    cells = list(iter_cells(b))
    assert len(cells) == 20
    keys = {label_cell_key(run_factors(resolve(b, c))) for c in cells}
    assert keys == {"m=0|K=1|eta=0|twin=0", "m=0|K=1|eta=0.1|twin=0", "m=0.5|K=3|eta=0|twin=0", "m=0.8|K=2|eta=0|twin=0", "m=1|K=2|eta=0|twin=0"}
    assert all(run_factors(resolve(b, c))["stop_at_kl"] == 0.5 for c in cells)
