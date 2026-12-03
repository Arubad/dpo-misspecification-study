"""T4 checks: gap decomposition for a restricted log-linear class, coverage dependence of DPO's projection, AuxDPO = natural-gradient solution.

Class: log pi_theta(i|x) = log pi0(i|x) + theta . phi(x,i) - log Z;  features cannot express r*.  Labels are BT (well specified).
J(pi) = E_x[ E_pi r - beta KL(pi || pi0) ];  J(pi*) - J(pi) = beta E_x KL(pi || pi*).
"""
import numpy as np
import torch

from tc_common import pair_index, make_world

torch.set_default_dtype(torch.float64)
K = 4
PR = pair_index(K)
I, J_ = PR[:, 0], PR[:, 1]
rng = np.random.default_rng(0)


def setup(P, s, feats, seed=0):
    w = make_world(P=P, rho_rl=0.3, seed=seed)
    f = {"len": w.length / 100.0, "f": w.fz, "noise": np.random.default_rng(seed + 99).normal(size=w.rz.shape), "rstar": w.rz}
    phi = torch.tensor(np.stack([f[k] for k in feats], -1))
    return w, phi, torch.tensor(s * w.rz), torch.log_softmax(torch.tensor(w.ref_logits), -1)


def logp(theta, phi, l0):
    return torch.log_softmax(l0 + phi @ theta, -1)


def Jval(lp, l0, r, beta):
    pi = lp.exp()
    return float(((pi * r).sum(1) - beta * (pi * (lp - l0)).sum(1)).mean())


def lbfgs(fn, params):
    opt = torch.optim.LBFGS(params, max_iter=5000, tolerance_grad=1e-12, tolerance_change=1e-16, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = fn()
        l.backward()
        return l

    opt.step(closure)


def fit_oracle(phi, l0, r, beta):
    th = torch.zeros(phi.shape[-1], requires_grad=True)
    lbfgs(lambda: -(((logp(th, phi, l0).exp() * r).sum(1) - beta * (logp(th, phi, l0).exp() * (logp(th, phi, l0) - l0)).sum(1)).mean()), [th])
    return th.detach()


def pair_loss(h, p, wts):
    z = h[:, I] - h[:, J_]
    return -(wts * (p * torch.nn.functional.logsigmoid(z) + (1 - p) * torch.nn.functional.logsigmoid(-z))).sum()


def fit_dpo(phi, l0, r, beta, wts):
    p = torch.sigmoid(r[:, I] - r[:, J_])
    th = torch.zeros(phi.shape[-1], requires_grad=True)
    lbfgs(lambda: pair_loss(beta * (phi @ th), p, wts), [th])  # the log Z term cancels in every margin
    return th.detach()


def fit_aux(phi, l0, r, beta, wts):
    """AuxDPO, exact population form: reward beta*phi.theta + delta, delta in {sum_i pi0_i delta_i psi_i = 0}, psi = phi - E_pi0 phi."""
    p = torch.sigmoid(r[:, I] - r[:, J_])
    pi0 = l0.exp()
    psi = phi - (pi0[..., None] * phi).sum(1, keepdim=True)
    M = (pi0[..., None] * psi).reshape(-1, phi.shape[-1]).T  # (d, P*K)
    Ginv = torch.linalg.inv(M @ M.T)
    proj = lambda c: (c.reshape(-1) - M.T @ (Ginv @ (M @ c.reshape(-1)))).reshape(c.shape)
    th = torch.zeros(phi.shape[-1], requires_grad=True)
    raw = torch.zeros(r.shape, requires_grad=True)
    lbfgs(lambda: pair_loss(beta * (phi @ th) + proj(raw), p, wts), [th, raw])
    return th.detach()


def npg(phi, l0, r, beta):
    pi0 = l0.exp()
    psi = phi - (pi0[..., None] * phi).sum(1, keepdim=True)
    F = torch.einsum("pi,pik,pil->kl", pi0, psi, psi)
    c = torch.einsum("pi,pik,pi->k", pi0, psi, r)
    return torch.linalg.solve(F, c) / beta


def win(lp, l0, w):
    pi, pi0 = lp.exp().numpy(), l0.exp().numpy()
    a = w.rz
    gt = (a[:, :, None] > a[:, None, :]) + 0.5 * (a[:, :, None] == a[:, None, :])
    return float(np.einsum("pi,pj,pij->p", pi, pi0, gt).mean())


def report(P, s, beta, feats, tag):
    w, phi, r, l0 = setup(P, s, feats)
    pi0 = l0.exp()
    lstar = torch.log_softmax(l0 + r / beta, -1)
    Jstar, J0 = Jval(lstar, l0, r, beta), Jval(l0, l0, r, beta)
    th_o = fit_oracle(phi, l0, r, beta)
    Jo = Jval(logp(th_o, phi, l0), l0, r, beta)
    th_n = npg(phi, l0, r, beta)
    sp_ = torch.sigmoid(r[:, I] - r[:, J_]); fis = sp_ * (1 - sp_)
    pp = pi0[:, I] * pi0[:, J_]
    one = torch.ones_like(pp)
    skew = torch.tensor(np.exp(1.5 * rng.normal(size=pp.shape)))
    ten = one.clone(); ten[:, 1] = 10.0  # one pair slot (0,2) covered 10x, as in Prop. 3's 1:10:1
    schemes = {"uniform (LLM design)": one, "pi0_i pi0_j": pp, "pi0_i pi0_j / sigma'(r_ij)": pp / fis, "lognormal sd 1.5": skew, "one pair 10x": ten,
               "adversarial: prop. to |r_i - r_j|^3": (r[:, I] - r[:, J_]).abs() ** 3 + 1e-3}
    print(f"\n== {tag}: P={P}, s={s}, beta={beta}, features {feats}.  J(pi*)-J(pi0) = {Jstar - J0:.4f};  expressivity gap J(pi*)-J(best in class) = {Jstar - Jo:.4f} ({100 * (Jstar - Jo) / (Jstar - J0):.1f}% of what full capacity gains)")
    print(f"   win-rate: full {win(lstar, l0, w):.4f}  best-in-class {win(logp(th_o, phi, l0), l0, w):.4f}  reference 0.5")
    print("   coverage w                              kappa(w)   distortion J(best)-J(DPO)   share of total gap   bound (kappa-1)*expr. [quadratic regime]   J(best)-J(AuxDPO)   |theta_Aux - theta_NPG|   win DPO   win Aux")
    for nm, wts in schemes.items():
        ratio = wts * fis / pp
        kap = float(ratio.max() / ratio.min())
        th_d = fit_dpo(phi, l0, r, beta, wts)
        th_a = fit_aux(phi, l0, r, beta, wts)
        Jd, Ja = Jval(logp(th_d, phi, l0), l0, r, beta), Jval(logp(th_a, phi, l0), l0, r, beta)
        print(f"   {nm:38s} {kap:9.1f}   {Jo - Jd:12.5f}               {100 * (Jo - Jd) / max(Jstar - Jd, 1e-12):6.2f}%            {(kap - 1) * (Jstar - Jo):12.3f}                      {Jo - Ja:10.5f}          {float((th_a - th_n).abs().max()):.1e}            {win(logp(th_d, phi, l0), l0, w):.4f}   {win(logp(th_a, phi, l0), l0, w):.4f}")
    print(f"   J(best) - J(NPG closed form) = {Jo - Jval(logp(th_n, phi, l0), l0, r, beta):.5f}")


def prop3():
    print("\n== Prop. 3 instance (r* = [1,2,0], a = [1,-1,0], beta = 1): sign of DPO's first step vs the policy gradient")
    r, a = np.array([1.0, 2.0, 0.0]), np.array([1.0, -1.0, 0.0])
    pairs = [(0, 1), (0, 2), (1, 2)]
    t = np.array([1 / (1 + np.exp(-(r[i] - r[j]))) - 0.5 for i, j in pairs])
    da = np.array([a[i] - a[j] for i, j in pairs]); dr = np.array([r[i] - r[j] for i, j in pairs])
    print(f"   policy gradient dJ/dtheta at theta=0: sum pi0_i pi0_j dr da = {(dr * da).sum() / 9:+.3f}  (natural-gradient step = {(dr * da).sum() / 9 / (2 / 3):+.3f}, the AuxDPO solution)")
    for n in ((1, 1, 1), (1, 10, 1)):
        print(f"   pair counts {n}: -dL_DPO/dtheta at theta=0 = sum n_c (p_c - 1/2) da_c = {(np.array(n) * t * da).sum():+.3f}")


if __name__ == "__main__":
    report(400, 0.3, 1.0, ["len", "f", "noise"], "small-signal regime")
    report(400, 0.3, 1.0, ["rstar", "f"], "small-signal, realisable class (contains r*; shares are 0/0 noise)")
    report(400, 2.0, 0.1, ["len", "f", "noise"], "study regime (testbed T6 cell)")
    prop3()
