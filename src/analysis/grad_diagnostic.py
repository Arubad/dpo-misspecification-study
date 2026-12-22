"""Loss-class gradient diagnostic (paper/notes/theory.md, Theorem A and prediction L1).

At a trained checkpoint, compare the exact population gradients that a mixture annotator and its BT twin
induce, over all K(K-1)/2 pairs of each cached prompt, for several pairwise losses f(d):

    grad L_f(P) = beta * sum_pairs [P f'(d) - (1-P) f'(-d)] (grad h_i - grad h_j),   d = beta (h_i - h_j)

The difference between two label distributions P, P' is beta * sum (P - P') g'(d) (grad h_i - grad h_j) with
g(x) = f(x) - f(-x).  Theorem A: for g linear (logistic = DPO) the mixture-vs-twin difference is exactly zero
at every parameter value, because the twin preserves Borda scores; for nonlinear g (exponential, hinge past
|d| = 1) it is of order |g'''(0)/(6 g'(0))| E[d^2] chi, chi = ||P - P'|| / ||P - 1/2||.

Reported per loss: ratio = ||grad L(P_mix) - grad L(P_twin)|| / ||grad L(P_mix) - grad L(1/2)|| (the
denominator is the label-dependent part of the gradient), the margin statistics, and the predicted ratio.
Every combination is linear in per-response coefficients a_i, so one forward pass per prompt and one
backward per combination suffice.  Runs on CPU (no GPU quota).
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Sequence

import numpy as np
import torch

from ..prefgen.annotate import annotator_rewards, apply_flip_noise, bt_twin_probs, exact_pair_probs, mixture_weights
from ..train.dataset import collate, encode_prompt_response, sequence_logprobs

# g'(d) = f'(d) + f'(-d) for each loss, as torch functions of the margin d
G_PRIME = {
    "logistic": lambda d: -torch.ones_like(d),                       # f = -log sigmoid(d): g(x) = -x
    "exp": lambda d: -2.0 * torch.cosh(d),                           # f = exp(-d): g(x) = -2 sinh x
    "sigmoid": lambda d: -0.5 / torch.cosh(d / 2.0) ** 2,            # f = sigmoid(-d) (same g as savage): g(x) = -tanh(x/2)
    "hinge": lambda d: torch.where(d.abs() <= 1.0, -2.0 * torch.ones_like(d), -torch.ones_like(d)),  # f = max(0, 1-d)
}
# |g'''(0) / (6 g'(0))| for the cubic-order prediction (A.1); the hinge is exactly linear below |d| = 1
CUBIC = {"logistic": 0.0, "exp": 1.0 / 6.0, "sigmoid": 1.0 / 12.0, "hinge": 0.0}


def _pair_coefficients(P: Dict, Q: Dict, d: torch.Tensor, gprime, n: int) -> torch.Tensor:
    """Per-response coefficients a with sum_i a_i grad h_i = sum_{i<j} (P_ij - Q_ij) g'(d_ij) (grad h_i - grad h_j)."""
    a = torch.zeros(n, dtype=d.dtype)
    for (i, j), p in P.items():
        c = (p - Q[(i, j)]) * gprime(d[i] - d[j])
        a[i] += c
        a[j] -= c
    return a


def gradient_diagnostic(model, tok, groups: Sequence[List[Dict]], annot: Dict, beta: float, mp: int, ml: int, device,
                        losses: Sequence[str] = ("logistic", "exp", "sigmoid", "hinge"), system: str | None = None, eta: float = 0.0) -> Dict:
    """With ``eta`` > 0 also the label-dependent gradient under flip noise, P -> eta + (1 - 2 eta) P through the training
    code's own ``apply_flip_noise`` (prediction E0.1: exactly (1 - 2 eta) x the noiseless one, same direction)."""
    params = [p for p in model.parameters() if p.requires_grad]
    parts = ("diff", "label", "label_eta") if eta > 0 else ("diff", "label")
    acc = {(loss, part): [torch.zeros_like(p, dtype=torch.float32) for p in params] for loss in losses for part in parts}
    margins, chis = [], []
    w = mixture_weights(annot)
    for g in groups:
        n = len(g)
        rz = np.array([r["rstar_z"] for r in g]); fz = np.array([r["f_z"] for r in g]); L = np.array([r["n_tokens"] for r in g], dtype=float)
        P = exact_pair_probs(annotator_rewards(rz, fz, annot), L, 0.0, w)
        Q = bt_twin_probs(P, n)
        H = {k: 0.5 for k in P}
        pm = np.array([P[k] for k in P]); pq = np.array([Q[k] for k in P])
        chis.append(float(np.linalg.norm(pm - pq) / max(np.linalg.norm(pm - 0.5), 1e-12)))
        batch = collate([encode_prompt_response(tok, r["prompt_text"], r["response"], mp, ml, system=system, finished=bool(r.get("finished", True))) for r in g],
                        tok.pad_token_id, device)
        logp = sequence_logprobs(model, batch)
        ref = torch.tensor([float(r["ref_logp"]) for r in g], dtype=logp.dtype, device=logp.device)
        h = (logp - ref).detach().float().cpu()
        d_resp = beta * h  # d_ij = d_resp[i] - d_resp[j]
        margins += [float(d_resp[i] - d_resp[j]) for (i, j) in P]
        combos = []
        for loss in losses:
            gp = G_PRIME[loss]
            combos.append(((loss, "diff"), _pair_coefficients(P, Q, d_resp, gp, n)))
            combos.append(((loss, "label"), _pair_coefficients(P, H, d_resp, gp, n)))
            if eta > 0:
                Pn = {k: apply_flip_noise(v, eta) for k, v in P.items()}
                combos.append(((loss, "label_eta"), _pair_coefficients(Pn, H, d_resp, gp, n)))
        for k, (key, a) in enumerate(combos):
            if float(a.abs().max()) == 0.0:
                continue
            s = beta * (a.to(logp.device, logp.dtype) * logp).sum()
            grads = torch.autograd.grad(s, params, retain_graph=k < len(combos) - 1, allow_unused=True)
            for buf, gr in zip(acc[key], grads):
                if gr is not None:
                    buf += gr.float()
        del logp
    dm = np.asarray(margins)
    out = {"n_prompts": len(groups), "rms_margin": float(np.sqrt(np.mean(dm ** 2))), "frac_abs_margin_gt_1": float(np.mean(np.abs(dm) > 1)),
           "chi_mean": float(np.mean(chis)), "losses": {}}
    e_d2 = float(np.mean(dm ** 2))
    for loss in losses:
        nd = math.sqrt(sum(float((b ** 2).sum()) for b in acc[(loss, "diff")]))
        nl = math.sqrt(sum(float((b ** 2).sum()) for b in acc[(loss, "label")]))
        out["losses"][loss] = {"grad_diff_norm": nd, "grad_label_norm": nl, "ratio": nd / nl if nl > 0 else float("nan"),
                               "predicted_ratio_A1": CUBIC[loss] * e_d2 * out["chi_mean"]}
        if eta > 0:
            a, b = acc[(loss, "label")], acc[(loss, "label_eta")]
            ne = math.sqrt(sum(float((x ** 2).sum()) for x in b))
            dot = sum(float((x * y).sum()) for x, y in zip(a, b))
            ok = lambda c, r: bool(c >= 0.999 and abs(r - (1 - 2 * eta)) <= 0.01)
            out["losses"][loss].update({"eta": eta, "grad_label_eta_norm": ne, "eta_norm_ratio": ne / nl if nl > 0 else float("nan"),
                                        "eta_cosine": dot / (ne * nl) if ne > 0 and nl > 0 else float("nan"), "eta_predicted_ratio": 1 - 2 * eta})
            r = out["losses"][loss]
            r["e0_1_verdict"] = "holds" if ok(r["eta_cosine"], r["eta_norm_ratio"]) else "falsified"
    return out


def run_diagnostic(cfg: Dict, adapter_dir: str | None, n_prompts: int = 100, minority_mass: float = 0.5, out_path: str | None = None,
                   perturb: float = 0.0, seed: int = 0, eta: float = 0.0) -> Dict:
    """Load the cache and a policy (adapter, or a fresh LoRA optionally perturbed for testing) and run the diagnostic."""
    from ..common.config import resolve
    from ..common.kaggle_env import resolve_dtype, torch_device
    from ..prefgen.build import load_cache
    from ..train.trainer import load_policy

    cfg = resolve(cfg, {"minority_mass": minority_mass, "K": 2})
    cfg["train"]["gradient_checkpointing"] = False  # several backward passes per forward
    device = torch_device()
    tok, model = load_policy(cfg, device, resolve_dtype(cfg["model"].get("dtype", "auto")), adapter=adapter_dir)
    model.eval()
    if perturb > 0:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and "lora_B" in name:
                    p.add_(perturb * torch.randn(p.shape, generator=gen).to(p.device, p.dtype))
    df = load_cache(cfg)
    df = df[df["split"] == "train"]
    rng = np.random.default_rng(seed)
    idx = sorted(df["prompt_idx"].unique())
    pick = rng.choice(idx, size=min(n_prompts, len(idx)), replace=False)
    groups = [g.sort_values("sample_idx").to_dict("records") for _, g in df[df["prompt_idx"].isin(pick)].groupby("prompt_idx") if len(g) >= 3]
    t = cfg["train"]
    rep = gradient_diagnostic(model, tok, groups, cfg["annotator"], float(t["beta"]), int(t["max_prompt_length"]), int(t["max_length"]), device,
                              system=cfg["data"].get("system_prompt"), eta=eta)
    rep.update({"adapter": adapter_dir, "minority_mass": minority_mass, "perturb": perturb, "eta": eta})
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return rep
