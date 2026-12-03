"""Shared helpers for the theory checks (paper/notes/theory.md).  CPU only, numpy.

Run every script from the repo root:  .venv/bin/python paper/notes/theory_checks/<script>.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.tabular.core import make_world, pair_index  # noqa: E402

BETA, S = 0.1, 2.0


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def sp(x):
    return np.logaddexp(0.0, x)


def pair_probs(w, m=0.0, lam=1.0, gamma=0.0, eta=0.0, s=S, three=False):
    """(P, n_pairs) exact p*(i>j); same formula as src/prefgen/annotate.py (checked against it in check_t1)."""
    pr = pair_index(w.K)
    I, J = pr[:, 0], pr[:, 1]
    da, df, dl = w.rz[:, I] - w.rz[:, J], w.fz[:, I] - w.fz[:, J], w.length[:, I] - w.length[:, J]
    p1 = sig(s * da + gamma * dl)
    if three:
        p = (1 - m) * p1 + 0.5 * m * sig(s * (da + lam * df) + gamma * dl) + 0.5 * m * sig(s * (da - lam * df) + gamma * dl)
    else:
        p = (1 - m) * p1 + m * sig(s * (da + lam * df) + gamma * dl)
    return eta + (1 - 2 * eta) * p


def borda_w(p, K, wts=None):
    """(P, K) weighted Borda b_i = sum_j w_ij P(i>j)."""
    pr = pair_index(K)
    wts = np.ones_like(p) if wts is None else wts
    b = np.zeros((p.shape[0], K))
    for c, (i, j) in enumerate(pr):
        b[:, i] += wts[:, c] * p[:, c]
        b[:, j] += wts[:, c] * (1 - p[:, c])
    return b


def bt_project(p, K, wts=None, iters=200, tol=1e-13):
    """Batched weighted BT KL projection: min_r sum_c w_c KL(p_c || sigma(r_i - r_j)).  Damped Newton, min-norm solution.

    Returns r (P, K) (mean zero on every connected component of the weight graph) and q (P, n_pairs)."""
    pr = pair_index(K)
    I, J = pr[:, 0], pr[:, 1]
    P = p.shape[0]
    wts = np.ones_like(p) if wts is None else wts
    r = np.zeros((P, K))
    E = np.zeros((len(pr), K))
    E[np.arange(len(pr)), I], E[np.arange(len(pr)), J] = 1.0, -1.0  # incidence
    for _ in range(iters):
        q = sig(r[:, I] - r[:, J])
        g = ((wts * (q - p))[:, :, None] * E[None]).sum(1)  # (P, K)
        if np.abs(g).max() < tol:
            break
        H = np.einsum("pc,ci,cj->pij", wts * q * (1 - q), E, E)
        step = -np.einsum("pij,pj->pi", np.linalg.pinv(H, hermitian=True), g)
        nrm = np.abs(step).max(1, keepdims=True)
        r = r + step * np.minimum(1.0, 2.0 / np.maximum(nrm, 1e-300))
    q = sig(r[:, I] - r[:, J])
    return r, q


def kl_bern(p, q):
    e = 1e-300
    return p * np.log((p + e) / (q + e)) + (1 - p) * np.log((1 - p + e) / (1 - q + e))


def ent(p):
    e = 1e-300
    return -(p * np.log(p + e) + (1 - p) * np.log(1 - p + e))


def within_ols(h, cols):
    """Within-prompt OLS of h (P, K) on the listed (P, K) regressors; returns coefficients."""
    dm = lambda a: (a - a.mean(1, keepdims=True)).reshape(-1)
    X = np.stack([dm(c) for c in cols], 1)
    return np.linalg.lstsq(X, dm(h), rcond=None)[0]


def soft_policy(w, h, beta=BETA):
    lg = w.ref_logits + h / beta
    lg = lg - lg.max(1, keepdims=True)
    pi = np.exp(lg)
    return pi / pi.sum(1, keepdims=True)


def ref_policy(w):
    return soft_policy(w, np.zeros_like(w.rz))


def win_rate(w, pi):
    pi0 = ref_policy(w)
    r = w.rz
    gt = (r[:, :, None] > r[:, None, :]) + 0.5 * (r[:, :, None] == r[:, None, :])
    return float(np.einsum("pi,pj,pij->p", pi, pi0, gt).mean())


def rstar_gain(w, pi):
    return float(((pi - ref_policy(w)) * w.rz).sum(1).mean())
