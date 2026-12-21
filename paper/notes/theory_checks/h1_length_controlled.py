"""H1 length-controlled reading (post hoc, exploratory; not registered).

E3's win-rate against r* *rises* with gamma, and r* itself favours longer answers, so the raw win-rate cannot say
whether length contamination costs quality.  Two estimators of the r* change net of length, both seed-paired with the
shared baseline (gamma = 0) and bootstrapped over prompts (same prompt indices for every seed):

  (A) slope adjustment.  The reward model's within-prompt length preference is estimated on the cache's reference
      samples (train split, 5000 prompts x 4): z(r*) ~ prompt fixed effect + b * n_tokens + c * truncated.
      Length-controlled gain per prompt = dz(r*) - b * dL - c * dtrunc (policy minus the reference model's greedy answer).
  (B) length-matched subset.  Prompts where both the gamma policy's and the baseline's greedy answers hit the
      256-token cap: equal length, so dz(r*) between them is content only.  Seed by seed, then pooled.

Inputs: the archived runs (paper/notes/data/runs) and notebook 04's cache (eval_ref_v2.parquet, responses.parquet).
Run:  python paper/notes/theory_checks/h1_length_controlled.py CACHE_DIR [OUT_JSON]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "data", "runs")
CAP = 256


def load_runs():
    out = {}  # (gamma, seed) -> metrics
    for f in glob.glob(os.path.join(RUNS, "E_base_wellspecified", "*", "metrics.json")) + glob.glob(os.path.join(RUNS, "E3_gamma_sweep", "*", "metrics.json")):
        m = json.load(open(f))
        fac = m["_meta"]["factors"]
        key = (round(float(fac["gamma"]), 4), int(fac["seed"]))
        if "E3_gamma_sweep" in f and key[0] == 0.0:
            continue  # determinism re-run; identical to the baseline
        out[key] = m
    return out


def length_slope(cache_dir):
    r = pd.read_parquet(os.path.join(cache_dir, "responses.parquet"))
    r = r[r["split"] == "train"].copy()
    r["trunc"] = (~r["finished"].astype(bool)).astype(float)
    cols = ["rstar_z", "n_tokens", "trunc"]
    dm = r[cols] - r.groupby("prompt_idx")[cols].transform("mean")
    X = dm[["n_tokens", "trunc"]].values.astype(float)
    y = dm["rstar_z"].values
    b, c = np.linalg.lstsq(X, y, rcond=None)[0]
    Xn = dm[["n_tokens"]].values.astype(float)
    b_only = float(np.linalg.lstsq(Xn, y, rcond=None)[0][0])
    return {"b_per_token": float(b), "c_truncated": float(c), "b_per_token_no_trunc_term": b_only, "n": int(len(r))}


def boot(fn, n_prompts, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    est = fn(np.arange(n_prompts))
    bs = np.array([fn(rng.integers(0, n_prompts, n_prompts)) for _ in range(n_boot)])
    bs = bs[np.isfinite(bs)]
    return {"mean": float(est), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975))}


def main(cache_dir, out=None):
    runs = load_runs()
    ref = pd.read_parquet(os.path.join(cache_dir, "eval_ref_v2.parquet"))
    meta = json.load(open(os.path.join(cache_dir, "responses_meta.json")))["zscore"]
    ref_z = (ref["rstar_raw"].values - meta["mu_r"]) / meta["sd_r"]
    ref_L = ref["n_tokens"].values.astype(float)
    ref_t = (ref_L >= CAP).astype(float)
    sl = length_slope(cache_dir)
    b, c = sl["b_per_token"], sl["c_truncated"]
    gammas = sorted({g for g, _ in runs})
    seeds = sorted({s for _, s in runs})
    P = len(ref)
    arr = {}
    for (g, s), m in runs.items():
        dz = np.asarray(m["per_prompt_rstar_delta"], float)  # policy - reference, z units
        L = np.asarray(m["per_prompt_length"], float)
        assert len(dz) == len(L) == P
        # sanity: the stored mean length matches
        arr[(g, s)] = {"dz": dz, "L": L, "t": (L >= CAP).astype(float), "lc": dz - b * (L - ref_L) - c * ((L >= CAP).astype(float) - ref_t)}
    res = {"length_slope": sl, "n_prompts": P, "by_gamma": {}}
    for g in gammas:
        ss = [s for s in seeds if (g, s) in runs and (0.0, s) in runs]
        row = {"seeds": ss, "mean_length": float(np.mean([arr[(g, s)]["L"].mean() for s in ss])),
               "frac_capped": float(np.mean([arr[(g, s)]["t"].mean() for s in ss]))}
        row["raw_rstar_gain_vs_base"] = boot(lambda i: np.mean([arr[(g, s)]["dz"][i].mean() - arr[(0.0, s)]["dz"][i].mean() for s in ss]), P)
        row["lc_rstar_gain_vs_base_A"] = boot(lambda i: np.mean([arr[(g, s)]["lc"][i].mean() - arr[(0.0, s)]["lc"][i].mean() for s in ss]), P)

        def matched(i):
            vals = []
            for s in ss:
                both = (arr[(g, s)]["t"][i] > 0) & (arr[(0.0, s)]["t"][i] > 0)
                if both.sum() >= 5:
                    vals.append(arr[(g, s)]["dz"][i][both].mean() - arr[(0.0, s)]["dz"][i][both].mean())
            return np.mean(vals) if vals else np.nan

        row["matched_capped_rstar_diff_B"] = boot(matched, P)
        row["matched_n_prompts_by_seed"] = {s: int(((arr[(g, s)]["t"] > 0) & (arr[(0.0, s)]["t"] > 0)).sum()) for s in ss}
        res["by_gamma"][str(g)] = row
    txt = json.dumps(res, indent=1)
    print(txt)
    if out:
        with open(out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
