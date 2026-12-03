"""Pairwise losses: values, and which ones have a linear odd part (Borda-blind) versus not."""
import torch

from src.train.dpo_loss import compute_loss


def _loss(alg, z):
    zero = torch.zeros_like(z)
    return compute_loss(alg, z, zero, zero, zero, beta=1.0)["loss"]


def test_loss_values():
    z = torch.tensor([0.5])
    assert torch.isclose(_loss("dpo", z), -torch.nn.functional.logsigmoid(z)).all()
    assert torch.isclose(_loss("hinge", z), torch.tensor(0.5))
    assert torch.isclose(_loss("exp", z), torch.exp(-z)).all()


def test_odd_part_linearity():
    xs = torch.linspace(-4, 4, 81)
    odd = {a: torch.stack([_loss(a, x.view(1)) - _loss(a, -x.view(1)) for x in xs]) for a in ("dpo", "hinge", "exp")}
    assert torch.allclose(odd["dpo"], -xs, atol=1e-5)            # logistic: f(z) - f(-z) = -z exactly
    inner = xs.abs() <= 1
    assert torch.allclose(odd["hinge"][inner], -2 * xs[inner], atol=1e-6)   # hinge: (1-z)-(1+z) = -2z, linear only inside |z| <= 1
    assert not torch.allclose(odd["hinge"], -2 * xs, atol=1e-2)
    assert not torch.allclose(odd["exp"], -2 * xs, atol=1e-1)      # exp: -2 sinh z
