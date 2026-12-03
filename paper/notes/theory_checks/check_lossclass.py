"""Theorem A (loss-class characterisation): mixture vs BT twin, gradient and optimum, for a family of pairwise losses.

Loss per pair: P f(d) + (1 - P) f(-d), d = h_i - h_j, h = beta (log pi - log pi_ref).  g(x) = f(x) - f(-x).
Prediction: mixture == twin for every policy class iff g is linear on the attained margins.
"""
import numpy as np
import torch

from tc_common import BETA, S, bt_project, pair_index, pair_probs, soft_policy, win_rate, rstar_gain, within_ols, make_world
from src.tabular.core import Policy, label_probs

torch.set_default_dtype(torch.float64)
F = torch.nn.functional
GAM = 0.5
LOSSES = {
    "logistic (DPO)":            lambda d: F.softplus(-d),
    "label-smoothed 0.1 (cDPO)": lambda d: 0.9 * F.softplus(-d) + 0.1 * F.softplus(d),
    "squared (IPO)":             lambda d: (d - 1.0) ** 2,
    "trunc. quadratic (GPO)":    lambda d: torch.clamp(1.0 - d, min=0) ** 2,
    "hinge (SLiC)":              lambda d: torch.clamp(1.0 - d, min=0),
    "exponential (GPO)":         lambda d: torch.exp(-d),
    "savage (GPO)":              lambda d: torch.sigmoid(-d) ** 2,
    "sigmoid / unhinged":        lambda d: torch.sigmoid(-d),
    "logistic + margin 0.5":     lambda d: F.softplus(GAM - d),
}
CONVEX = ["logistic (DPO)", "squared (IPO)", "trunc. quadratic (GPO)", "hinge (SLiC)", "exponential (GPO)", "logistic + margin 0.5"]


def pop_loss(h, p, f):
    pr = pair_index(h.shape[1])
    d = h[:, pr[:, 0]] - h[:, pr[:, 1]]
    return (p * f(d) + (1 - p) * f(-d)).mean()


def annot(m, lam, twin=False):
    return {"reward_scale": S, "axis_weight": lam, "gamma": 0.0, "mixture": {"K": 2, "minority_mass": m}, "label_flip_eta": 0.0, "bt_twin": twin}


def part1():
    print("== Part 1: gradient, mixture vs repo BT twin (m=0.5, lambda=1): ||g(P_mix) - g(P_twin)|| / ||g(P_mix) - g(P=1/2)||  (denominator = label-dependent part)")
    w = make_world(P=500, seed=0)
    pm = torch.tensor(label_probs(w, annot(0.5, 1.0)))
    pt = torch.tensor(label_probs(w, annot(0.5, 1.0, True)))
    assert np.abs(pm.numpy() - pair_probs(w, 0.5, 1.0)).max() < 1e-12  # tc_common formula == repo annotator
    rproj, _ = bt_project(pm.numpy(), w.K)
    cols = []
    # (a) the repo's policies at random parameters, beta = 0.1 (margins are small)
    for kind in ("linear", "mlp"):
        pol = Policy(w, kind, ["rstar", "f", "len"], seed=1)
        with torch.no_grad():
            for q in pol.parameters():
                q.add_(torch.randn(q.shape, generator=torch.Generator().manual_seed(8)) * 0.5)
        cols.append((f"{kind}, beta=0.1", lambda pol=pol: BETA * (pol.logp() - pol.ref_logp()), list(pol.parameters())))
    # (b) tabular reward table at t * r_proj: margins of controlled size
    for t in (0.1, 0.3, 1.0):
        th = torch.tensor(t * rproj, requires_grad=True)
        cols.append((f"tabular h={t}*r_proj", lambda th=th: th, [th]))
    pr = pair_index(w.K)
    hdr = "loss".ljust(28) + "".join(c[0].rjust(22) for c in cols)
    print(hdr)
    rms = []
    for name, hfn, params in cols:
        h = hfn().detach()
        rms.append(float((h[:, pr[:, 0]] - h[:, pr[:, 1]]).pow(2).mean().sqrt()))
    print("rms margin |d|".ljust(28) + "".join(f"{v:22.3f}" for v in rms))
    chi = float((pm - pt).norm() / (pm - 0.5).norm())
    print(f"cyclic share chi = ||P_mix - P_twin|| / ||P_mix - 1/2|| = {chi:.3f};  cubic-order prediction for the exponential loss, chi * rms(d)^2 / 6:")
    print("".ljust(28) + "".join(f"{chi * v * v / 6:22.2e}" for v in rms))
    half = torch.full_like(pm, 0.5)
    for ln, f in LOSSES.items():
        row = ln.ljust(28)
        for name, hfn, params in cols:
            gm = torch.cat([g.reshape(-1) for g in torch.autograd.grad(pop_loss(hfn(), pm, f), params)])
            gt = torch.cat([g.reshape(-1) for g in torch.autograd.grad(pop_loss(hfn(), pt, f), params)])
            gh = torch.cat([g.reshape(-1) for g in torch.autograd.grad(pop_loss(hfn(), half, f), params)])
            row += f"{float((gm - gt).norm() / (gm - gh).norm()):22.2e}"
        print(row)


def tab_opt(p, f, K, ridge=0.0, smooth=True, init=None):
    p = torch.tensor(p)
    h = torch.zeros(p.shape[0], K, requires_grad=True) if init is None else torch.tensor(init, requires_grad=True)
    obj = lambda: pop_loss(h, p, f) * p.shape[0] * p.shape[1] + ridge * (h ** 2).sum()
    if smooth:
        opt = torch.optim.LBFGS([h], max_iter=3000, tolerance_grad=1e-11, tolerance_change=1e-15, history_size=30, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = obj()
            l.backward()
            return l

        opt.step(closure)
    else:
        opt = torch.optim.Adam([h], lr=0.05)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.999)
        for _ in range(6000):
            opt.zero_grad()
            obj().backward()
            opt.step()
            sched.step()
    h = h.detach().numpy()
    return h - h.mean(1, keepdims=True)


def rank_acc(h, w):
    pr = pair_index(w.K)
    return float((np.sign(h[:, pr[:, 0]] - h[:, pr[:, 1]]) == np.sign(w.rz[:, pr[:, 0]] - w.rz[:, pr[:, 1]])).mean())


def part2():
    print("\n== Part 2: tabular population optimum per loss (P=1500, beta=0.1, s=2); policy pi ~ pi_ref exp(h/beta)")
    w = make_world(P=1500, seed=0)
    for lam in (1.0, 2.0):
        p0 = pair_probs(w, 0.0)
        pm = pair_probs(w, 0.5, lam)
        _, pt = bt_project(pm, w.K)
        print(f"-- m=0.5, lambda={lam};  columns: tilt coef_f/coef_r*, pairwise rank-acc of h vs r*, win-rate, each for mixture | twin; then well-specified win-rate and mixture-twin win-rate")
        for ln in CONVEX:
            f = LOSSES[ln]
            hinge = ln.startswith("hinge")
            kw = dict(ridge=1e-3, smooth=False) if hinge else {}
            res = {}
            for tag, p in (("ws", p0), ("mix", pm), ("twin", pt)):
                h = tab_opt(p, f, w.K, **kw)
                c = within_ols(h, [w.rz, w.fz])
                res[tag] = (c[1] / c[0], rank_acc(h, w), win_rate(w, soft_policy(w, h)), rstar_gain(w, soft_policy(w, h)), np.abs(h[:, :, None] - h[:, None, :]).max())
            a, b, z = res["mix"], res["twin"], res["ws"]
            print(f"{ln:26s} tilt {a[0]:.3f} | {b[0]:.3f}   rank-acc {a[1]:.4f} | {b[1]:.4f}   win {a[2]:.4f} | {b[2]:.4f}   ws win {z[2]:.4f}   "
                  f"mix-twin win {a[2]-b[2]:+.4f}  r*-gain {a[3]-b[3]:+.4f}   max|d| {a[4]:.1f}")


def part3():
    print("\n== Part 3: dose-response of the mixture-minus-twin gap in m for the exponential loss (lambda=1) vs epsilon")
    w = make_world(P=1500, seed=0)
    from tc_common import kl_bern
    for m in (0.1, 0.2, 0.35, 0.5):
        pm = pair_probs(w, m, 1.0)
        _, pt = bt_project(pm, w.K)
        eps = kl_bern(pm, pt).mean()
        out = []
        for ln in ("logistic (DPO)", "exponential (GPO)", "trunc. quadratic (GPO)"):
            hm, ht = tab_opt(pm, LOSSES[ln], w.K), tab_opt(pt, LOSSES[ln], w.K)
            cm, ct = within_ols(hm, [w.rz, w.fz]), within_ols(ht, [w.rz, w.fz])
            out.append(f"{ln.split()[0]}: d_win {win_rate(w, soft_policy(w, hm)) - win_rate(w, soft_policy(w, ht)):+.4f} d_tilt {cm[1]/cm[0]-ct[1]/ct[0]:+.4f} rms(h_mix-h_twin) {np.sqrt(((hm-ht)**2).mean()):.3f}")
        print(f"m={m:.2f} eps={eps:.4f}  " + "   ".join(out))


if __name__ == "__main__":
    part1()
    part2()
    part3()
