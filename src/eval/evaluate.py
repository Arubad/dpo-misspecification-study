"""Evaluate one trained cell.

Generation-based (paired over the same held-out prompts):
  win_rate            P(r_1(policy answer) > r_1(reference answer)) under the *majority* annotator (primary, pre-registered)
  rstar_gain_vs_ref   paired mean of z(r*) of greedy policy answer minus reference answer
  mean_length, p90    tokens of greedy answers
  frac_identical_to_ref  fraction of prompts whose greedy answer equals the reference's (did the policy move?)
  kl_to_ref           E_{y ~ pi}[log pi(y|x) - log pi_ref(y|x)], ``eval.kl_samples`` samples per prompt, pure sampling
  per_prompt_*        per-prompt arrays used by the paired, seed-clustered bootstrap in analysis/

Implicit-reward based, on the cached K responses of held-out prompts (no generation):
  rank_acc_majority   fraction of held-out pairs ordered like the majority reward r_1 (low-variance secondary)
  margin_iqr          IQR of the implicit-reward margin of each pair, oriented by r* (fixed across cells; S2)
  margin_iqr_label    the same margins oriented by this cell's sampled labels (the pre-v0.3 definition)
  calibration_rho     mean within-prompt Spearman(implicit reward, r*) (S3)
  calibration_rho_pooled / _partial_len   pooled Spearman, and pooled controlling for length
  coef_*              within-prompt regression of the implicit reward on z(r*), length and z(f):
                      the absorbed length coefficient (H1) and sentiment tilt (H2), in implicit-reward units

Decoding is explicit (see prefgen/sample.py) and recorded under ``decoding``.
The reference answers are generated once and cached (results/cache/eval_ref_v2.parquet).
"""
from __future__ import annotations

import json
import os
from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from ..common.config import run_dir
from ..common.kaggle_env import resolve_dtype, results_root, torch_device
from ..common.seed import derive_seed
from ..common.stats import bootstrap_ci, iqr, paired_bootstrap_diff, partial_spearman, spearman, win_rate
from ..prefgen.build import cache_paths, load_cache
from ..prefgen.reward import DEFAULT_REWARD_MODEL, score_reward_model
from ..prefgen.sample import decoding_config, load_causal_lm, sample_responses
from ..train.dataset import collate, encode_prompt_response, finished_flags, sequence_logprobs
from ..train.pairs import build_pairs


def _eval_prompts(cfg: Dict) -> List[str]:
    with open(cache_paths(cfg)["prompts"]) as f:
        p = json.load(f)["eval"]
    n = int(cfg["data"].get("n_eval_prompts", len(p)))
    return p[:n]


def reference_answers(cfg: Dict, device, dtype) -> pd.DataFrame:
    """Greedy answers of the reference model on eval prompts, scored once and cached."""
    path = os.path.join(results_root(), "cache", "eval_ref_v2.parquet")
    prompts = _eval_prompts(cfg)
    if os.path.exists(path):
        df = pd.read_parquet(path)
        if len(df) == len(prompts):
            return df
    tok, model = load_causal_lm(cfg["model"]["name"], dtype, device)
    res = sample_responses(model, tok, prompts, k=1, temperature=1.0, top_p=1.0, max_new_tokens=int(cfg["eval"]["max_new_tokens"]), batch_size=int(cfg["eval"].get("batch_size", 8)), seed=0, greedy=True, system=cfg["data"].get("system_prompt"))
    del model
    _empty_cache()
    df = pd.DataFrame(res)
    df["rstar_raw"] = score_reward_model(cfg["annotator"].get("true_reward_model", DEFAULT_REWARD_MODEL), df["prompt_text"].tolist(), df["response"].tolist(), device)
    df.to_parquet(path, index=False)
    return df


def _empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _zstats(cfg: Dict) -> Dict[str, float]:
    tr = load_cache(cfg)
    tr = tr[tr["split"] == "train"]
    return {"mu_r": float(tr["rstar_raw"].mean()), "sd_r": float(tr["rstar_raw"].std() or 1.0)}


@torch.no_grad()
def _implicit_rewards(model, tok, rows: pd.DataFrame, beta: float, mp: int, ml: int, device, batch: int = 4, system: str | None = None) -> np.ndarray:
    """beta * (log pi(y|x) - log pi_ref(y|x)) for rows with prompt_text/response[/finished]; pi_ref = adapters disabled."""
    fin = finished_flags(rows)
    enc = [encode_prompt_response(tok, p, r, mp, ml, system, f) for p, r, f in zip(rows["prompt_text"], rows["response"], fin)]
    out = np.zeros(len(enc))
    for s in range(0, len(enc), batch):
        b = collate(enc[s : s + batch], tok.pad_token_id, device)
        lp = sequence_logprobs(model, b)
        with model.disable_adapter():
            lr = sequence_logprobs(model, b)
        out[s : s + batch] = (beta * (lp - lr)).float().cpu().numpy()
    return out


def _within_prompt_regression(h: np.ndarray, groups: np.ndarray, X: Dict[str, np.ndarray]) -> Dict[str, float]:
    """OLS of h on the columns of X after demeaning everything within prompt (prompt fixed effects)."""
    df = pd.DataFrame({"h": h, "g": groups, **X})
    dm = df.groupby("g").transform(lambda c: c - c.mean())
    cols = list(X.keys())
    A = dm[cols].values
    if len(A) <= len(cols) or np.linalg.matrix_rank(A) < len(cols):
        return {f"coef_{c}": float("nan") for c in cols}
    coef, *_ = np.linalg.lstsq(A, dm["h"].values, rcond=None)
    return {f"coef_{c}": float(v) for c, v in zip(cols, coef)}


def implicit_reward_metrics(held: pd.DataFrame, h: np.ndarray, label_pairs: pd.DataFrame | None, reward_scale: float) -> Dict:
    """Metrics from per-response implicit rewards ``h`` on the held-out cached responses ``held``.

    ``held`` has one row per response with prompt_idx, row_id, rstar_z, f_z, n_tokens.
    ``label_pairs`` (optional) are this cell's sampled labels on the same responses (chosen_id, rejected_id).
    """
    held = held.assign(h=h)
    m_major, m_rows = [], []
    for _, g in held.groupby("prompt_idx", sort=True):
        g = g.sort_values("sample_idx")
        hv, rv = g["h"].values, g["rstar_z"].values
        for i, j in combinations(range(len(g)), 2):
            if rv[i] == rv[j]:
                continue
            sgn = 1.0 if rv[i] > rv[j] else -1.0
            m_major.append(sgn * (hv[i] - hv[j]))
    m_major = np.asarray(m_major)
    rho_within = []
    for _, g in held.groupby("prompt_idx"):
        if len(g) >= 3:
            r = spearman(g["h"].values, g["rstar_z"].values)
            if np.isfinite(r):
                rho_within.append(r)
    out = {
        "rank_acc_majority": float((m_major > 0).mean()) if len(m_major) else float("nan"),
        "margin_iqr": iqr(m_major) if len(m_major) else float("nan"),
        "margin_median": float(np.median(m_major)) if len(m_major) else float("nan"),
        "margin_mean": float(m_major.mean()) if len(m_major) else float("nan"),
        "margin_abs_iqr": iqr(np.abs(m_major)) if len(m_major) else float("nan"),
        "calibration_rho": float(np.mean(rho_within)) if rho_within else float("nan"),
        "calibration_rho_pooled": spearman(held["h"].values, held["rstar_z"].values),
        "calibration_rho_partial_len": partial_spearman(held["h"].values, held["rstar_z"].values, held["n_tokens"].values.astype(float)),
        "n_heldout_responses": int(len(held)),
        "n_heldout_pairs": int(len(m_major)),
    }
    X = {"rstar": held["rstar_z"].values.astype(float), "len": held["n_tokens"].values.astype(float), "f": held["f_z"].values.astype(float)}
    reg = _within_prompt_regression(held["h"].values, held["prompt_idx"].values, X)
    out.update(reg)
    # in annotator units the majority reward is s * z(r*), so the absorbed length coefficient relative to the
    # r* coefficient, times s, is the implied gamma; the sentiment coefficient relative to r*'s is the tilt
    if np.isfinite(reg.get("coef_rstar", np.nan)) and abs(reg["coef_rstar"]) > 1e-12:
        out["implied_gamma"] = float(reward_scale * reg["coef_len"] / reg["coef_rstar"])
        out["implied_tilt_f"] = float(reg["coef_f"] / reg["coef_rstar"])
    if label_pairs is not None and len(label_pairs):
        hid = dict(zip(held["row_id"].values, held["h"].values))
        ml = np.array([hid[c] - hid[r] for c, r in zip(label_pairs["chosen_id"], label_pairs["rejected_id"]) if c in hid and r in hid])
        if len(ml):
            out.update({"margin_iqr_label": iqr(ml), "margin_sign_agreement_label": float((ml > 0).mean())})
    return out


def evaluate_cell(cfg: Dict, adapter_dir: str | None = None) -> Dict:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch_device()
    dtype = resolve_dtype(cfg["model"].get("dtype", "auto"))
    out_dir = run_dir(cfg)
    adapter_dir = adapter_dir or os.path.join(out_dir, "adapter")
    beta = float(cfg["train"]["beta"])
    mp, ml = int(cfg["train"]["max_prompt_length"]), int(cfg["train"]["max_length"])
    ev = cfg["eval"]
    system = cfg["data"].get("system_prompt")
    max_new = int(ev["max_new_tokens"])
    bsz = int(ev.get("batch_size", 8))
    n_kl = int(ev.get("kl_samples", 4))

    ref = reference_answers(cfg, device, dtype)
    prompts = ref["prompt_text"].tolist()

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, adapter_dir).to(device).eval()

    # greedy answers
    pol = pd.DataFrame(sample_responses(model, tok, prompts, k=1, temperature=1.0, top_p=1.0, max_new_tokens=max_new, batch_size=bsz, seed=0, greedy=True, system=system))
    # n_kl pure samples per prompt for the KL estimate (S7)
    smp = pd.DataFrame(sample_responses(model, tok, prompts, k=n_kl, temperature=1.0, top_p=1.0, max_new_tokens=max_new, batch_size=max(1, bsz // n_kl), seed=derive_seed(int(cfg["train"]["seed"]), "kl"), system=system))
    kl_terms = _implicit_rewards(model, tok, smp, 1.0, mp, ml, device, system=system)  # log pi - log pi_ref on pi's own samples
    kl_per_prompt = pd.Series(kl_terms).groupby(smp["prompt_idx"].values).mean().values

    # true reward of the greedy answers, same z-units as training
    zs = _zstats(cfg)
    pol["rstar_raw"] = score_reward_model(cfg["annotator"].get("true_reward_model", DEFAULT_REWARD_MODEL), pol["prompt_text"].tolist(), pol["response"].tolist(), device)
    pol_r = (pol["rstar_raw"].values - zs["mu_r"]) / zs["sd_r"]
    ref_r = (ref["rstar_raw"].values - zs["mu_r"]) / zs["sd_r"]
    s = float(cfg["annotator"].get("reward_scale", 2.0))
    pol_r1, ref_r1 = s * pol_r, s * ref_r  # majority annotator r_1 = s * z(r*)
    per_win = (pol_r1 > ref_r1).astype(float) + 0.5 * (pol_r1 == ref_r1)

    # held-out cached responses: implicit rewards once per response, all pairs derived from them
    cache = load_cache(cfg)
    cache["row_id"] = np.arange(len(cache))
    held_all = cache[cache["split"] == "eval"]
    n_mp = int(ev.get("n_margin_prompts", max(1, int(ev.get("n_margin_pairs", 600)) // 6)))
    keep = sorted(held_all["prompt_idx"].unique())[:n_mp]
    held = held_all[held_all["prompt_idx"].isin(keep)].reset_index(drop=True)
    h = _implicit_rewards(model, tok, held, beta, mp, ml, device, system=system)
    label_pairs = build_pairs(held_all[held_all["prompt_idx"].isin(keep)], cfg["annotator"], int(cfg["train"]["seed"]), "eval")
    imp = implicit_reward_metrics(held, h, label_pairs, s)

    pol.to_parquet(os.path.join(out_dir, "eval_generations.parquet"), index=False)
    metrics = {
        "win_rate": win_rate(pol_r1, ref_r1),
        "win_rate_ci": bootstrap_ci(per_win),
        "rstar_mean": float(pol_r.mean()),
        "rstar_gain_vs_ref": paired_bootstrap_diff(pol_r, ref_r),
        "mean_length": bootstrap_ci(pol["n_tokens"].values.astype(float)),
        "p90_length": float(np.quantile(pol["n_tokens"].values, 0.9)),
        "frac_truncated": float(1 - pol["finished"].mean()),
        "ref_mean_length": float(ref["n_tokens"].mean()),
        "frac_identical_to_ref": float(np.mean([a == b for a, b in zip(pol["response"].values, ref["response"].values)])),
        "kl_to_ref": bootstrap_ci(kl_per_prompt),
        "kl_samples_per_prompt": n_kl,
        **imp,
        "n_eval_prompts": int(len(prompts)),
        "decoding": {"greedy": decoding_config(True, 1.0, 1.0, max_new), "kl": decoding_config(False, 1.0, 1.0, max_new, n_kl)},
        "per_prompt_win": per_win.tolist(),
        "per_prompt_rstar_delta": (pol_r - ref_r).tolist(),
        "per_prompt_length": pol["n_tokens"].astype(float).tolist(),
        "per_prompt_kl": kl_per_prompt.tolist(),
    }
    with open(os.path.join(out_dir, "eval_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}, indent=2))
    return metrics
