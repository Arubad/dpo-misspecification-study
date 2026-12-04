"""Score the registered E0 predictions (theory.md, E0.1-E0.5) on the eta-control runs against the shared baseline.

Usage: python -m paper.notes.theory_checks.score_e0 [results_root]   (default paper/notes/data/runs)
"""
import sys

import numpy as np

from src.analysis.figures import load_all_metrics
from src.analysis.hypotheses import baseline, diff_ci, select


def main(root="paper/notes/data/runs"):
    rows = [r for rs in load_all_metrics(root).values() for r in rs]
    base = sorted(baseline(rows), key=lambda r: r["_meta"]["factors"]["seed"])
    eta = sorted(select(rows, label_flip_eta=0.1, minority_mass=0.0, gamma=0.0, algorithm="dpo", capacity="full"),
                 key=lambda r: r["_meta"]["factors"]["seed"])
    print(f"baseline seeds {[r['_meta']['factors']['seed'] for r in base]}, eta seeds {[r['_meta']['factors']['seed'] for r in eta]}")

    def show(name, key):
        a, b = [r[key] for r in eta], [r[key] for r in base]
        print(f"{name:28s} eta {np.round(a, 4)} mean {np.mean(a):.4f} | base {np.round(b, 4)} mean {np.mean(b):.4f} | ratio {np.mean(a) / np.mean(b):.3f}")
        return np.array(a), np.array(b)

    print("\nE0.2 win-rate and length")
    show("win_rate", "win_rate")
    for key in ("per_prompt_win", "per_prompt_rstar_delta", "per_prompt_length", "per_prompt_kl"):
        ci = diff_ci(eta, base, key)
        print(f"  eta - base {key:24s} {ci['mean']:+.4f}  95% CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}]")
    la = np.mean([np.mean(r["per_prompt_length"]) for r in eta]); lb = np.mean([np.mean(r["per_prompt_length"]) for r in base])
    print(f"  mean length eta {la:.1f} base {lb:.1f}  ratio {la / lb:.3f} (registered: within 5%)")

    print("\nE0.3 r* scale of the implicit reward (registered 0.52-1.0, most likely 0.8-1.0)")
    a, b = show("coef_rstar", "coef_rstar")
    print(f"  per-seed ratio {np.round(a / b, 3)}")
    a, b = show("margin_iqr", "margin_iqr")
    print(f"  per-seed ratio {np.round(a / b, 3)}")

    print("\nE0.4 symmetry: tilt and implied gamma equal to the baseline's")
    for k in ("implied_tilt_f", "implied_gamma", "coef_f"):
        a, b = show(k, k)
        d = a - b
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"  paired per-seed diff {np.round(d, 4)} mean {d.mean():+.4f}, t(2) 95% CI [{d.mean() - 4.303 * se:+.4f}, {d.mean() + 4.303 * se:+.4f}]")

    print("\nLabel sanity: frac labels matching majority, expected 0.9*base + 0.1*(1-base)")
    for re, rb in zip(eta, base):
        fb, fe = rb["label_frac_label_matches_majority"], re["label_frac_label_matches_majority"]
        print(f"  seed {re['_meta']['factors']['seed']}: eta {fe:.4f}  expected {0.9 * fb + 0.1 * (1 - fb):.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
