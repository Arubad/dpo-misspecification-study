"""T3 checks: P(longer wins) closed form, ratio invariance of implied gamma along the tabular gradient path, informative gamma range."""
import numpy as np

from tc_common import S, bt_project, borda_w, pair_index, pair_probs, within_ols, make_world, sig

K = 4
PR = pair_index(K)
I, J = PR[:, 0], PR[:, 1]


def p_longer_formula(gamma, sd_dl, rho=0.0, s=S):
    return 0.5 + np.arctan((gamma * sd_dl + s * np.sqrt(2) * rho) / np.sqrt(8 / np.pi + 2 * s * s * (1 - rho * rho))) / np.pi


def flow(p, steps, lr=0.5):
    """Tabular gradient descent on the population DPO loss in reward space, from h = 0; returns h at the requested steps."""
    h = np.zeros((p.shape[0], K))
    out = {}
    for t in range(max(steps) + 1):
        if t in steps:
            out[t] = h.copy()
        h = h + lr * (borda_w(p, K) - borda_w(sig(h[:, I] - h[:, J]), K))
    return out


def run(w, tag):
    dl = w.length[:, I] - w.length[:, J]
    da = w.rz[:, I] - w.rz[:, J]
    sd = dl.std()
    rho = np.corrcoef(dl.ravel(), da.ravel())[0, 1]
    print(f"\n== {tag}: SD of pairwise length difference {sd:.1f} tokens; corr(d r*, d len) {rho:+.3f};  gamma_half = sqrt(8/pi + 2 s^2)/SD = {np.sqrt(8 / np.pi + 2 * S * S) / sd:.4f}")
    print("   gamma   P(label=longer): exact  formula | implied gamma = s*coef_len/coef_r* at GD step 0 (Borda vector), 1, 5, 50 | at the optimum (weighted BT projection)")
    for g in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3):
        p = pair_probs(w, 0.0, gamma=g)
        pl = np.where(dl > 0, p, np.where(dl < 0, 1 - p, 0.5)).mean()
        fl = flow(p, (1, 5, 50))
        imp = lambda h: S * (lambda c: c[1] / c[0])(within_ols(h, [w.rz, w.length, w.fz]))
        r, _ = bt_project(np.clip(p, 1e-12, 1 - 1e-12), K, iters=300)
        print(f"   {g:5.3f}        {pl:.3f}   {p_longer_formula(g, sd, rho):.3f}     |  {imp(borda_w(p, K)):.4f}  {imp(fl[1]):.4f}  {imp(fl[5]):.4f}  {imp(fl[50]):.4f}  |  {imp(r):.4f}     ratio to gamma at step 0: {imp(borda_w(p, K)) / g:.3f}")


if __name__ == "__main__":
    run(make_world(P=20000, seed=0), "testbed world (Gaussian length, independent of r*)")
    run(make_world(P=20000, seed=0, rho_rl=0.3), "length correlated with r* at 0.3")
    w = make_world(P=20000, seed=0)
    z = (w.length - 150.0) / 60.0
    w.length = np.minimum(256.0, np.round(40 + 90 * np.exp(0.6 * z)))  # right-skewed lengths, capped at 256 tokens like the LLM cache
    run(w, "skewed lengths capped at 256 (log-normal body, point mass at the cap)")
    print("\ninformative range, defined as P(label = longer) in [0.55, 0.85] at rho = 0:  gamma in [tan(0.05 pi), tan(0.35 pi)] * gamma_half = [0.158, 1.963] * gamma_half")
    for sd in (40, 60, 83, 120):
        gh = np.sqrt(8 / np.pi + 2 * S * S) / sd
        print(f"   SD(d len) = {sd:4d}: gamma_half = {gh:.4f}; informative gamma in [{0.158 * gh:.4f}, {1.963 * gh:.4f}]; P(longer) at the pre-registered 0.05 / 0.1 / 0.2 / 0.3: " + " / ".join(f"{p_longer_formula(g, sd):.2f}" for g in (0.05, 0.1, 0.2, 0.3)))
