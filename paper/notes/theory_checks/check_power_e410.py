"""Power of the E4.10 comparison (does r*-loss rank-follow the label-only predicted deficit rather than epsilon?)
as a function of the per-cell noise SE of the relative r*-loss.  Pilot-cache values for the seven severity cells
(incl. the m = 1 cell, amendment 2026-12-04d); true loss = deficit + attenuation cost seen in the testbed optimum."""
import numpy as np
from scipy.stats import spearmanr

cells = ["eta", "K3", "m0.2", "m0.5", "twin", "m0.8", "m1"]
deficit = np.array([0.000, 0.005, 0.009, 0.055, 0.055, 0.130, 0.188])
eps = np.array([6.1e-4, 8.9e-4, 1.2e-4, 3.4e-4, 0.0, 2.8e-4, 0.0])
extra = np.array([0.008, 0.006, 0.001, 0.006, 0.006, 0.0, 0.0])  # testbed: attenuation cost at the optimum
rng = np.random.default_rng(0)
print("SE   P[rho_def > rho_eps]  median rho_def  median rho_eps  P[m1 > m0.5 sig]  P[m0.8 > m0.5]")
for se in (0.01, 0.02, 0.04, 0.06, 0.08, 0.12):
    wins, rd, re, s1, s8 = 0, [], [], 0, 0
    for _ in range(4000):
        L = deficit + extra + rng.normal(0, se, len(cells))
        a, b = spearmanr(L, deficit)[0], spearmanr(L, eps)[0]
        wins += a > b; rd.append(a); re.append(b)
        s1 += (L[6] - L[3]) > 1.96 * se * np.sqrt(2); s8 += L[5] > L[3]
    print(f"{se:.2f}  {wins/4000:.3f}               {np.median(rd):.2f}            {np.median(re):.2f}            {s1/4000:.3f}            {s8/4000:.3f}")
