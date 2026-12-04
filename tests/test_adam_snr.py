"""adam_snr2 (theory.md T2.8 diagnostic): near 1 for a constant gradient, well below 1 for pure noise."""
import torch

from src.train.trainer import adam_snr2


def _run(grad_fn, steps=200):
    p = torch.nn.Parameter(torch.zeros(500))
    opt = torch.optim.AdamW([p], lr=1e-3)
    for _ in range(steps):
        p.grad = grad_fn()
        opt.step()
    return adam_snr2(opt, [p])


def test_signal_vs_noise():
    torch.manual_seed(0)
    assert _run(lambda: torch.ones(500)) > 0.95
    assert _run(lambda: torch.randn(500)) < 0.2
    assert 0.1 < _run(lambda: 1.0 + torch.randn(500)) < 0.6
