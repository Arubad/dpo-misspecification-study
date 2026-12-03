"""T1 checks: weighted identity, weight-matched twin, entropy identity, 3-of-6 pair subsampling, coverage-dependent target."""
from itertools import combinations

import numpy as np
import torch

from tc_common import BETA, S, bt_project, borda_w, ent, kl_bern, pair_index, pair_probs, soft_policy, win_rate, within_ols, make_world, sig
from src.tabular.core import Policy

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(0)
K = 4
PR = pair_index(K)
M = len(PR)


def wloss(pol, p, wts):
    r = BETA * (pol.logp() - pol.ref_logp())
    z = r[:, PR[:, 0]] - r[:, PR[:, 1]]
    return -(torch.tensor(wts) * (torch.tensor(p) * torch.nn.functional.logsigmoid(z) + (1 - torch.tensor(p)) * torch.nn.functional.logsigmoid(-z))).sum()


def grad(pol, p, wts):
    pol.zero_grad()
    wloss(pol, p, wts).backward()
    return torch.cat([q.grad.reshape(-1).clone() for q in pol.parameters()])


def A():
    print("== A. weighted identity and weight-matched twin (MLP policy, random parameters, m=0.5, lambda=1)")
    w = make_world(P=400, seed=0)
    pm = pair_probs(w, 0.5, 1.0)
    pol = Policy(w, "mlp", ["rstar", "f", "len"], seed=3)
    with torch.no_grad():
        for q in pol.parameters():
            q.add_(torch.randn(q.shape, generator=torch.Generator().manual_seed(5)) * 0.5)
    wts = np.exp(rng.normal(size=pm.shape))  # uneven symmetric pair weights
    h = (BETA * (pol.logp() - pol.ref_logp())).detach().numpy()
    d = h[:, PR[:, 0]] - h[:, PR[:, 1]]
    phi = (wts * np.log(2 * np.cosh(d / 2))).sum()
    btil = borda_w(pm, K, wts) - 0.5 * borda_w(np.full_like(pm, 0.5), K, wts) * 2
    print(f"  |L - (Phi_w(h) - <b - W/2, h>)| = {abs(wloss(pol, pm, wts).item() - (phi - (btil * h).sum())):.2e}")
    uni = np.ones_like(pm)
    for nm, wtrain in (("uneven lognormal weights", wts), ("uniform weights", uni)):
        for nv, v in (("projection with the training weights", wtrain), ("projection with the other weights", uni if wtrain is wts else wts)):
            _, q = bt_project(pm, K, v)
            gm, gt, gh = grad(pol, pm, wtrain), grad(pol, q, wtrain), grad(pol, np.full_like(pm, 0.5), wtrain)
            print(f"  train: {nm:26s} twin: {nv:38s} max|weighted Borda diff| {np.abs(borda_w(pm, K, wtrain) - borda_w(q, K, wtrain)).max():.1e}   grad diff / label part {float((gm - gt).norm() / (gm - gh).norm()):.2e}")


def B():
    print("== B. epsilon = entropy gap (twin - mixture); Pinsker bound sum d^2 <= M eps / 2  (P=2000)")
    w = make_world(P=2000, seed=11)
    for m, lam in ((0.2, 1.0), (0.5, 1.0), (0.5, 2.0)):
        pm = pair_probs(w, m, lam)
        _, q = bt_project(pm, K)
        eps = kl_bern(pm, q).mean(1)
        gap = (ent(q) - ent(pm)).mean(1)
        d = pm - q
        print(f"  m={m} lam={lam}: eps={eps.mean():.5f}  mean entropy gap={gap.mean():.5f}  max|eps-gap| per prompt={np.abs(eps - gap).max():.1e}  "
              f"mean sum d^2={(d ** 2).sum(1).mean():.5f} <= M eps/2={M * eps.mean() / 2:.5f}  E|d|={np.abs(d).mean():.4f}  max|d|={np.abs(d).max():.3f}")


def C():
    print("== C. 3-of-6 subsampling (the LLM design): what the realised pairs look like and how big the mixture-twin score difference is")
    subs = list(combinations(range(M), 3))
    tri = 0
    for sset in subs:
        nodes = set()
        for c in sset:
            nodes |= set(PR[c])
        tri += len(nodes) == 3
    print(f"  3-edge subgraphs of K4: {len(subs)}; triangles (contain a cycle): {tri}; spanning trees: {len(subs) - tri}  -> on {100 * (len(subs) - tri) / len(subs):.0f}% of prompts ANY labels on the trained pairs are BT-consistent")
    w = make_world(P=2000, seed=11)
    phi = np.stack([w.rz, w.fz, w.length / 100.0], -1)
    g = BETA * (phi[:, PR[:, 0]] - phi[:, PR[:, 1]])  # (P, M, 3): grad of margin for the linear policy, any theta
    for m, lam in ((0.5, 1.0), (0.5, 2.0), (0.2, 2.0)):
        pm = pair_probs(w, m, lam)
        _, q = bt_project(pm, K)
        d = pm - q
        tr = (g ** 2).sum(-1)
        v_label = 0.5 * (pm * (1 - pm) * tr).sum()                 # Bernoulli label noise of one arm
        v_crn = 0.5 * (np.abs(d) * (1 - np.abs(d)) * tr).sum()     # label disagreement under common random numbers
        v_sub = 0.3 * (d ** 2 * tr).sum()                          # n(M-n)/(M(M-1)) = 0.3: which 3 pairs were drawn
        sig_norm2 = ((0.5 * ((pm - 0.5)[:, :, None] * g).sum(1)).sum(0) ** 2).sum()  # squared norm of the expected label-dependent score
        # Monte Carlo of the summed score difference
        acc = []
        for t in range(400):
            sel = np.stack([rng.permutation(M)[:3] for _ in range(w.P)])
            u = rng.random((w.P, 3))
            rows = np.arange(w.P)[:, None]
            dy = (u < pm[rows, sel]).astype(float) - (u < q[rows, sel]).astype(float)
            acc.append((dy[:, :, None] * g[rows, sel]).sum((0, 1)))
        acc = np.array(acc)
        print(f"  m={m} lam={lam}: E[score_mix - score_twin] MC mean norm {np.linalg.norm(acc.mean(0)):.3f} (theory 0; MC se {np.sqrt(acc.var(0).sum() / 400):.3f});  trace var MC {acc.var(0, ddof=1).sum():.3f}  "
              f"theory {v_crn + v_sub:.3f} (label-disagreement {v_crn:.3f} + subsample {v_sub:.3f});  one-arm label-noise var {v_label:.2f};  ratio {(v_crn + v_sub) / v_label:.3f} (indep. draws: 2.0);  "
              f"subsample share of one-arm noise {v_sub / v_label:.4f};  rms diff / signal norm = {np.sqrt(v_crn + v_sub) / np.sqrt(sig_norm2):.4f} at P={w.P}")


def D():
    print("== D. tabular policy, exact soft labels on the REALISED 3 pairs per prompt (no label noise): mixture vs twins (P=4000, 5 subsample draws)")
    w = make_world(P=4000, seed=5)
    for m, lam in ((0.5, 1.0), (0.5, 2.0)):
        pm = pair_probs(w, m, lam)
        p0 = pair_probs(w, 0.0)
        _, q_all = bt_project(pm, K)
        rows = []
        for t in range(5):
            sel = np.stack([rng.permutation(M)[:3] for _ in range(w.P)])
            wts = np.zeros_like(pm)
            wts[np.arange(w.P)[:, None], sel] = 1.0
            out = {}
            for tag, p in (("ws", p0), ("mix", pm), ("twin6", q_all)):
                h, _ = bt_project(np.clip(p, 1e-9, 1 - 1e-9), K, wts, iters=400)
                out[tag] = win_rate(w, soft_policy(w, h))
                if tag == "mix":
                    hm = h
                if tag == "twin6":
                    out["rms_dh"] = np.sqrt(((h - hm) ** 2).mean())
            rows.append(out)
        f = lambda k: np.array([r[k] for r in rows])
        hfull, _ = bt_project(pm, K)
        print(f"  m={m} lam={lam}: win ws {f('ws').mean():.4f}  mixture {f('mix').mean():.4f}  all-6 twin {f('twin6').mean():.4f}  mixture - twin {np.mean(f('mix') - f('twin6')):+.5f} "
              f"(sd over draws {np.std(f('mix') - f('twin6'), ddof=1):.5f});  rms(h_mix - h_twin) {f('rms_dh').mean():.3f}   [all 6 pairs: win {win_rate(w, soft_policy(w, hfull)):.4f}]")


def E():
    print("== E. coverage-dependent target: tilt coef_f/coef_r* of the weighted BT projection under different pair weights (P=4000, m=0.5, lambda=1)")
    w = make_world(P=4000, seed=5)
    pm = pair_probs(w, 0.5, 1.0)
    pbt = pair_probs(w, 0.0, gamma=0.0)
    r0, _ = bt_project(pm, K)
    c0 = within_ols(r0, [w.rz, w.fz])
    da = np.abs(w.rz[:, PR[:, 0]] - w.rz[:, PR[:, 1]])
    df = np.abs(w.fz[:, PR[:, 0]] - w.fz[:, PR[:, 1]])
    pi_opt = soft_policy(w, r0)
    schemes = {"uniform": np.ones_like(pm), "lognormal(sd 1) random": np.exp(rng.normal(size=pm.shape)),
               "close-in-r* pairs upweighted, exp(-2|da|)": np.exp(-2 * da), "far-in-r* pairs upweighted, exp(+|da|)": np.exp(da),
               "far-in-f pairs upweighted, exp(+|df|)": np.exp(df), "on-policy at the DPO optimum, pi_i pi_j (+1e-6)": pi_opt[:, PR[:, 0]] * pi_opt[:, PR[:, 1]] + 1e-6}
    for nm, wts in schemes.items():
        r, _ = bt_project(pm, K, wts, iters=500)
        c = within_ols(r, [w.rz, w.fz])
        rb, _ = bt_project(pbt, K, wts, iters=500)
        print(f"  {nm:50s} tilt {c[1] / c[0]:.3f}  coef_r* {c[0]:.3f}  rms(r_w - r_uniform) {np.sqrt(((r - r0) ** 2).mean()):.3f}  win {win_rate(w, soft_policy(w, r)):.4f}   "
              f"| BT labels: rms(r_w - s z) {np.sqrt(((rb - S * (w.rz - w.rz.mean(1, keepdims=True))) ** 2).mean()):.1e}")


if __name__ == "__main__":
    A(); B(); C(); D(); E()
