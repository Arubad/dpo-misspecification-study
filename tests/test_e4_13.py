"""E4.13 (amendment 2026-12-04h/i, theory.md T2.8): fixed-step vs direction law, KL ordering, 2x2 Pi predictor."""
import numpy as np

from src.analysis.hypotheses import e4_13_fixed_step, label_cell_key
from src.common.config import resolve
from src.common.explog import run_factors

BASE = {"annotator": {"reward_scale": 2.0, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 1, "minority_mass": 0.0}, "label_flip_eta": 0.0},
        "train": {"algorithm": "dpo", "beta": 0.1, "seed": 0}, "model": {"capacity": "full"}}
CELLS = {  # cell -> (direction deficit, fixed-step deficit, fixed-step KL ratio, Borda r* coef rel, Borda tilt)
    (0.2, 2, False): (0.013, 0.023, 0.98, 0.959, 0.145),
    (0.5, 2, False): (0.088, 0.059, 1.07, 0.896, 0.409),
    (0.5, 2, True): (0.088, 0.059, 1.07, 0.896, 0.409),
    (0.8, 2, False): (0.202, 0.094, 1.29, 0.834, 0.712),
    (0.5, 3, False): (0.005, 0.087, 0.84, 0.917, -0.030),
    (1.0, 2, False): (0.283, 0.117, 1.52, 0.793, 0.941),
}
PI = np.array([[0.08, 0.004], [0.010, 0.06]])  # measured (coef_r, coef_f) = PI @ (c_r, c_f), baseline c_r = 1


def _row(cell, seed, gain, kl, coefs, n=50):
    rng = np.random.default_rng(seed)
    f = run_factors(resolve(BASE, dict(cell, seed=seed)))
    return {"_meta": {"factors": f}, "win_rate": 0.6, "per_prompt_rstar_delta": list(gain + 0.01 * rng.normal(size=n)),
            "per_prompt_kl": list(kl + 0.01 * rng.normal(size=n)), "coef_rstar": coefs[0], "coef_f": coefs[1],
            "implied_tilt_f": coefs[1] / coefs[0]}


def _world():
    rows, geom = [], {label_cell_key({}): {"borda_tilt": 0.0, "borda_coef_rstar_rel": 1.0, "pred_rgain_deficit_near_ref": 0.0,
                                         "pred_rgain_deficit_fixed_step": 0.0, "pred_kl_rel_fixed_step": 1.0}}
    for s in range(3):
        rows.append(_row({}, s, 0.24, 1.3, PI @ np.array([1.0, 0.0])))
    for (m, K, tw), (dd, fd, kl, cr, tau) in CELLS.items():
        cell = {"minority_mass": m, "K": K, "bt_twin": tw}
        k = label_cell_key(run_factors(resolve(BASE, cell)))
        geom[k] = {"borda_tilt": tau, "borda_coef_rstar_rel": cr, "pred_rgain_deficit_near_ref": dd,
                   "pred_rgain_deficit_fixed_step": fd, "pred_kl_rel_fixed_step": kl}
        for s in range(3):  # a world where the fixed-step law is exactly right
            rows.append(_row(cell, s, 0.24 * (1 - fd), 1.3 * kl, PI @ np.array([cr, cr * tau])))
    return rows, geom


def test_fixed_step_world_is_recognised():
    rows, geom = _world()
    out = e4_13_fixed_step(rows, geom, n_boot=200)
    assert out["n_cells"] == 6
    a = out["a"]
    assert a["mae_fixed_step"] < 0.01 < a["mae_direction"] and a["verdict"] == "met"
    assert a["mae_diff_ci"][1] < 0  # fixed minus direction, whole CI below 0
    b = out["b"]
    assert b["spearman"] > 0.9 and b["verdict"] == "met"
    pi = out["pi2x2"]
    assert pi["identified_on"] == [label_cell_key({}), "m=1|K=2|eta=0|twin=0"]
    assert max(abs(v) for v in pi["tilt_error"].values()) < 1e-6
