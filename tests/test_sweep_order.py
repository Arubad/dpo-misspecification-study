"""Sweep scheduling under the GPU budget (amendment 2026-12-04f): seed-major order and a per-session run cap."""
import argparse
import os

from src import run
from src.common.config import load_yaml, resolve, run_dir


def _args(**kw):
    d = dict(config="configs/epsilon_sweep_0p5b.yaml", minimum=True, skip_existing=True, shard="", seed_major=False, max_runs=0, defer="")
    d.update(kw)
    return argparse.Namespace(**d)


def _record(monkeypatch):
    seen = []
    monkeypatch.setattr(run, "_train_eval", lambda cfg, skip_existing=False: seen.append(dict(cfg["_cell"])))
    return seen


def test_seed_major_shards_and_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    seen = _record(monkeypatch)
    run.cmd_sweep(_args(seed_major=True))
    assert len(seen) == 18
    assert [c["seed"] for c in seen] == [0] * 6 + [1] * 6 + [2] * 6
    assert seen[5]["minority_mass"] == 1.0  # m = 1 stays last within each seed

    # mark the first seed-0 cell finished: the cap counts only unfinished runs
    base = load_yaml("configs/epsilon_sweep_0p5b.yaml")
    cfg = resolve(base, seen[0])
    cfg["logging"]["output_dir"] = str(tmp_path / "results")
    open(os.path.join(run_dir(cfg), "metrics.json"), "w").write("{}")

    shard0, shard1 = [], []
    for i, out in ((0, shard0), (1, shard1)):
        seen.clear()
        run.cmd_sweep(_args(seed_major=True, shard=f"{i}/2", max_runs=4))
        out.extend(seen)
    assert len(shard0) == len(shard1) == 4
    together = shard0 + shard1
    assert seen_first_not_in(together, cfg["_cell"])
    assert sorted(c["seed"] for c in together) == [0] * 5 + [1] * 3


def seen_first_not_in(cells, finished):
    return all(c != finished for c in cells)


def test_default_order_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    seen = _record(monkeypatch)
    run.cmd_sweep(_args())
    assert [c["seed"] for c in seen[:3]] == [0, 1, 2]


def test_e4_11_registered_and_baseline_subtracted_tilt():
    from src.analysis.hypotheses import label_cell_key, severity_table
    from src.common.explog import run_factors

    base_cfg = {"annotator": {"reward_scale": 2.0, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0},
                "train": {"algorithm": "dpo", "beta": 0.1, "seed": 0}, "model": {"capacity": "full"}}

    def row(cell, tilt):
        f = run_factors(resolve(base_cfg, cell))
        return {"_meta": {"factors": f}, "win_rate": 0.6, "implied_tilt_f": tilt, "rank_acc_majority": 0.6}

    rows = [row({"seed": s}, t) for s, t in ((0, 0.04), (1, 0.17), (2, 0.19))]  # the baseline's measured tilts
    rows += [row({"minority_mass": 0.5, "K": 2, "seed": s}, 0.53) for s in range(3)]
    key = label_cell_key(run_factors(resolve(base_cfg, {"minority_mass": 0.5, "K": 2})))
    base_key = label_cell_key({})
    geom = {key: {"borda_tilt": 0.409, "opt_tilt": 0.379, "pred_rgain_deficit_near_ref": 0.088}, base_key: {"borda_tilt": -0.012}}
    out = severity_table(rows, {key: 5.7e-4}, geom_by_cell=geom)
    c = out["cells"][key]
    assert abs(out["baseline_implied_tilt_f"] - 0.4 / 3) < 1e-9
    assert c["e4_11_within_0p10"] is False  # 0.53 vs 0.409: outside the registered band
    assert abs(c["tilt_minus_baseline"] - (0.53 - 0.4 / 3)) < 1e-9
    assert c["e4_11_baseline_subtracted_within_0p10"] is True  # 0.397 vs 0.421


def test_e4_12_affine_tilt_fit():
    from src.analysis.hypotheses import label_cell_key, severity_table
    from src.common.explog import run_factors

    base_cfg = {"annotator": {"reward_scale": 2.0, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0},
                "train": {"algorithm": "dpo", "beta": 0.1, "seed": 0}, "model": {"capacity": "full"}}
    rows, geom = [], {label_cell_key({}): {"borda_tilt": -0.012}}
    for s in range(3):
        rows.append({"_meta": {"factors": run_factors(resolve(base_cfg, {"seed": s}))}, "win_rate": 0.6, "implied_tilt_f": 0.13})
    for m, tau in ((0.2, 0.145), (0.5, 0.409), (0.8, 0.712), (1.0, 0.941)):
        cell = {"minority_mass": m, "K": 2}
        k = label_cell_key(run_factors(resolve(base_cfg, cell)))
        geom[k] = {"borda_tilt": tau, "opt_tilt": tau, "pred_rgain_deficit_near_ref": 0.1}
        rows.append({"_meta": {"factors": run_factors(resolve(base_cfg, dict(cell, seed=0)))}, "win_rate": 0.6, "implied_tilt_f": 0.13 + 1.2 * tau})
    e = severity_table(rows, {}, geom_by_cell=geom)["e4_12_affine_tilt"]
    assert e["n_cells"] == 4 and abs(e["slope_kappa"] - 1.2) < 1e-9 and abs(e["intercept"] - 0.13) < 1e-9 and e["verdict"] == "met"


def test_defer_moves_registered_cut_cells_last(tmp_path, monkeypatch):
    """E3's cut rule (amendment 2026-12-04b/f): gamma = 0.02 seeds 1-2 are dropped first, so they run last."""
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    seen = _record(monkeypatch)
    run.cmd_sweep(_args(config="configs/gamma_sweep_0p5b.yaml", seed_major=True, defer="gamma=0.02,seed=1;gamma=0.02,seed=2"))
    assert len(seen) == 10
    assert [(c.get("gamma"), c.get("seed")) for c in seen[-2:]] == [(0.02, 1), (0.02, 2)]
    assert all(c.get("seed", 0) == 0 for c in seen[:4])
