"""T2 checks: the mixture's projected target (tilt, attenuation), win-rate loss as a function of tilt, epsilon's scaling in m."""
import numpy as np

from tc_common import BETA, S, bt_project, borda_w, kl_bern, pair_index, pair_probs, soft_policy, win_rate, rstar_gain, within_ols, make_world, sig, sp, ref_policy

K = 4
PR = pair_index(K)
KAP2 = np.pi / 8  # logistic ~ probit: sigma(x) ~ Phi(kappa x), kappa^2 = pi/8
rng = np.random.default_rng(0)


def tilt_closed(m, lam, rho=0.0, s=S):
    """Brillinger / probit closed form for the tilt of the Borda vector (the DPO gradient at initialisation)."""
    d1 = np.sqrt(1 + 2 * KAP2 * s * s)
    d2 = np.sqrt(1 + 2 * KAP2 * s * s * (1 + 2 * lam * rho + lam * lam))
    return m * lam / ((1 - m) * d2 / d1 + m), ((1 - m) + m * d1 / d2)


def first_order_tilt(w, lam):
    """r_proj = s a + m rho + O(m^2), L0 rho = c with L0 the Laplacian weighted by sigma'(s (a_i - a_j)), c_i = sum_j [sigma(D2) - sigma(D1)]."""
    I, J = PR[:, 0], PR[:, 1]
    da, df = w.rz[:, I] - w.rz[:, J], w.fz[:, I] - w.fz[:, J]
    p1, p2 = sig(S * da), sig(S * (da + lam * df))
    E = np.zeros((len(PR), K)); E[np.arange(len(PR)), I] = 1; E[np.arange(len(PR)), J] = -1
    L0 = np.einsum("pc,ci,cj->pij", p1 * (1 - p1), E, E)
    c = np.einsum("pc,ci->pi", p2 - p1, E)
    rho = np.einsum("pij,pj->pi", np.linalg.pinv(L0, hermitian=True), c)
    return within_ols(rho, [w.rz, w.fz])  # d coef_a / dm, d coef_f / dm


def softplus_loss(tau, c_a, n=400000, ref_sd=1.0):
    """Closed form: loss ~ p_g(0) * (1/K) * (beta / c_a) * E[sp(l + kappa tau D) - sp(l)], top-two approximation."""
    pg0 = 12 * (1 / (2 * np.sqrt(np.pi))) * (0.25 + np.arcsin(1 / 3) / (2 * np.pi))  # density at 0 of the top-two gap, K = 4 normals
    l = rng.normal(0, np.sqrt(2) * ref_sd, n)
    D = rng.normal(0, np.sqrt(2), n)
    kap = c_a / BETA
    return pg0 * 0.25 / kap * float((sp(l + kap * tau * D) - sp(l)).mean())


def main():
    P = 20000
    for rho in (0.0, 0.3, -0.3):
        w = make_world(P=P, rho_rf=rho, seed=0)
        pi0 = ref_policy(w)
        r_ws, _ = bt_project(pair_probs(w, 0.0), K)
        base_win, base_gain = win_rate(w, soft_policy(w, r_ws)), rstar_gain(w, soft_policy(w, r_ws))
        c_ws = within_ols(r_ws, [w.rz, w.fz])[0]
        b_ws = borda_w(pair_probs(w, 0.0), K)
        cb_ws = within_ols(b_ws, [w.rz, w.fz])[0]

        def budget_gain(h):  # small-signal r* gain per unit sqrt(KL): E Cov_pi0(a, h) / sqrt(E Var_pi0(h))
            mh, ma = (pi0 * h).sum(1, keepdims=True), (pi0 * w.rz).sum(1, keepdims=True)
            return float((pi0 * (h - mh) * (w.rz - ma)).sum(1).mean() / np.sqrt((pi0 * (h - mh) ** 2).sum(1).mean()))

        for lam in (1.0, 2.0):
            fo = first_order_tilt(w, lam)
            print(f"\n== rho(r*,f)={rho}, lambda={lam}, P={P}; baseline win {base_win:.4f}; first-order-in-m slope of tilt at m=0: {fo[1] / c_ws:.3f} (naive: lambda={lam}); d coef_r*/dm / coef = {fo[0] / c_ws:+.3f}")
            print("   m    eps      tilt: optimum  Borda-vec  closed   m*lam | coef_r* rel: opt  Borda  closed | win loss  surrogate  softplus-formula | r*-gain loss rel | small-signal budget gain ratio (opt, Borda) vs cos = (1+tau rho)/sqrt(1+2 tau rho+tau^2)")
            for m in (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0):
                pm = pair_probs(w, m, lam)
                r, q = bt_project(pm, K)
                eps = kl_bern(pm, q).mean()
                c = within_ols(r, [w.rz, w.fz])
                tau = c[1] / c[0]
                b = borda_w(pm, K)
                cb = within_ols(b, [w.rz, w.fz])
                tc, ac = tilt_closed(m, lam, rho)
                pol = soft_policy(w, r)
                loss = base_win - win_rate(w, pol)
                sur = base_win - win_rate(w, soft_policy(w, c[0] * (w.rz + tau * w.fz)))
                sf = softplus_loss(tau, c[0]) if rho == 0.0 else float("nan")
                cosv = (1 + tau * rho) / np.sqrt(1 + 2 * tau * rho + tau * tau)
                print(f"  {m:4.2f} {eps:.5f}       {tau:.3f}     {cb[1] / cb[0]:.3f}     {tc:.3f}   {m * lam:.3f} |          {c[0] / c_ws:.3f}  {cb[0] / cb_ws:.3f}  {ac:.3f} |"
                      f"  {loss:.4f}   {sur:.4f}    {sf:.4f}         | {1 - rstar_gain(w, pol) / base_gain:.4f}          | {budget_gain(r) / budget_gain(r_ws):.4f}  {budget_gain(b) / budget_gain(b_ws):.4f}   cos {cosv:.4f}")

    w = make_world(P=P, seed=0)
    print("\n== epsilon scaling (rho=0): local exponents")
    for lam in (0.1, 0.25, 0.5, 1.0, 2.0):
        e = {}
        for m in (0.01, 0.02, 0.25, 0.5, 0.75, 0.98, 0.99):
            pm = pair_probs(w, m, lam)
            _, q = bt_project(pm, K)
            e[m] = kl_bern(pm, q).mean()
        da = w.fz[:, PR[:, 0]] - w.fz[:, PR[:, 1]]
        bound = 0.25 * S * S * lam * lam * (da ** 2).mean() / 8
        print(f"  lambda={lam}: eps(0.5)={e[0.5]:.3e}  d log eps/d log m at m~0.015: {np.log(e[0.02] / e[0.01]) / np.log(2):.2f}   d log eps / d log(1-m) at m~0.985: {np.log(e[0.98] / e[0.99]) / np.log(2):.2f}   "
              f"eps(0.25)/eps(0.5)={e[0.25] / e[0.5]:.3f} eps(0.75)/eps(0.5)={e[0.75] / e[0.5]:.3f} [m(1-m): 0.75; m^2(1-m)^2: 0.5625]   bound m(1-m)s^2 lam^2 E(df^2)/8 at 0.5 = {bound:.3e}")
    e1 = {lam: kl_bern(pair_probs(w, 0.5, lam), bt_project(pair_probs(w, 0.5, lam), K)[1]).mean() for lam in (0.05, 0.1, 0.2)}
    print(f"  d log eps / d log lambda at small lambda (m=0.5): {np.log(e1[0.1] / e1[0.05]) / np.log(2):.2f}, {np.log(e1[0.2] / e1[0.1]) / np.log(2):.2f}  (theory: 4)")

    print("\n== symmetric three-annotator mixture (r*, r* + lam f, r* - lam f; minority mass m split equally), lambda=1 and 2")
    r_ws, _ = bt_project(pair_probs(w, 0.0), K)
    base = win_rate(w, soft_policy(w, r_ws)); c_ws = within_ols(r_ws, [w.rz, w.fz])[0]
    for lam in (1.0, 2.0):
        for m in (0.2, 0.5):
            pm = pair_probs(w, m, lam, three=True)
            r, q = bt_project(pm, K)
            c = within_ols(r, [w.rz, w.fz])
            p2 = pair_probs(w, m, lam); r2, q2 = bt_project(p2, K)
            print(f"  lam={lam} m={m}: K=3 eps {kl_bern(pm, q).mean():.5f} tilt {c[1] / c[0]:+.4f} coef_r* rel {c[0] / c_ws:.3f} win loss {base - win_rate(w, soft_policy(w, r)):.4f}   ||   K=2 eps {kl_bern(p2, q2).mean():.5f} win loss {base - win_rate(w, soft_policy(w, r2)):.4f}")

    print("\n== flip-noise control eta (single annotator)")
    for eta in (0.05, 0.1, 0.2):
        pe = pair_probs(w, 0.0, eta=eta)
        r, q = bt_project(pe, K)
        c = within_ols(r, [w.rz, w.fz])
        b = borda_w(pe, K) - 1.5; b0 = borda_w(pair_probs(w, 0.0), K) - 1.5
        print(f"  eta={eta}: eps {kl_bern(pe, q).mean():.5f}  coef_r* rel at optimum {c[0] / c_ws:.3f} (small-margin theory 1-2eta = {1 - 2 * eta:.2f})  tilt {c[1] / c[0]:+.4f}  win loss at optimum {base - win_rate(w, soft_policy(w, r)):.4f}  "
              f"centred Borda ratio (exact theory 1-2eta): {float((b * b0).sum() / (b0 * b0).sum()):.4f}  max|r_eta - k r| / rms: {np.abs(r - c[0] / c_ws * r_ws).max() / np.sqrt((r ** 2).mean()):.2f}")


if __name__ == "__main__":
    main()
