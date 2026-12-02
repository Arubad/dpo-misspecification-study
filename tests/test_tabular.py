"""Fast checks of the tabular testbed's two load-bearing results (full run: python -m src.run tabular)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.tabular.core import Policy, dpo_population_loss, label_probs, make_world
from src.tabular.experiments import _annot, t5_prop3


def _grad(pol, p):
    pol.zero_grad()
    dpo_population_loss(pol, torch.tensor(p), 0.1).backward()
    return torch.cat([q.grad.reshape(-1).clone() for q in pol.parameters()])


def test_mixture_and_bt_twin_have_identical_dpo_gradients():
    w = make_world(P=80, seed=3)
    pm = label_probs(w, _annot(m=0.5, axis_weight=2.0))
    pt = label_probs(w, _annot(m=0.5, axis_weight=2.0, bt_twin=True))
    assert abs(pm - pt).max() > 0.1  # the labels really differ
    for kind, feats in (("tabular", None), ("linear", ["rstar", "f", "len"]), ("mlp", ["rstar", "f", "len"])):
        pol = Policy(w, kind, feats, seed=1)
        with torch.no_grad():
            for q in pol.parameters():
                q.add_(torch.randn(q.shape, generator=torch.Generator().manual_seed(5)) * 0.5)
        gm, gt = _grad(pol, pm), _grad(pol, pt)
        assert (gm - gt).norm() / gm.norm() < 1e-6, kind


def test_prop3_reversal_and_auxdpo_repair():
    r = t5_prop3()
    assert r["dpo"]["argmax_response"] == 0 and r["dpo"]["expected_rstar"] < r["reference"]["expected_rstar"]
    assert r["auxdpo_exact"]["argmax_response"] == 1
    assert abs(r["auxdpo_exact"]["theta"] - r["auxdpo_theta_predicted"]) < 1e-4


if __name__ == "__main__":
    test_mixture_and_bt_twin_have_identical_dpo_gradients(); print("ok gradient identity")
    test_prop3_reversal_and_auxdpo_repair(); print("ok prop3")
