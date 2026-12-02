"""AuxDPO (Gopalan, Ray Chowdhury, Banerjee, ICLR 2026, arXiv 2510.20413), large-model recipe.

The paper's population objective lets the implicit reward be r_theta + delta with
delta constrained to the null space of A_{theta0}, the d x m matrix whose
columns are grad_theta log pi_theta0(y | x): delta may only add reward in
directions the policy class *cannot* move.  For large d the paper replaces the
constraint by a per-batch soft penalty (Appendix B.2):

    maximise  sum_i log sigma(m_i)  -  lam_null || A_{theta0,B} delta_B ||^2  +  lam_amp || delta_B ||^2
    m_i = r_theta(y_w) - r_theta(y_l) + delta(y_w) - delta(y_l),     |delta| <= cap  (tanh bound)

with the paper's constants lam_null = 1.0, lam_amp = 0.01, cap = 1.0 and a
separate learning rate 5e-3 for delta.  Choices where the paper is ambiguous
(record these in any write-up):

* delta enters *outside* beta, i.e. in reward units (main text: r^beta_theta + delta).
  Appendix B.2 writes it inside beta(...).  With cap 1 and beta 0.1 the inside
  reading would bound delta's effect on the logit to 0.2, too small to matter.
* one delta per cached response (the population form indexes delta by (s, a)),
  not one per (example, role) slot.
* the norm is || (1/|B|) sum_{i in B} delta_i g_i ||^2 (the paper's 1/2n
  normalisation, applied per batch), and lam_amp multiplies mean(delta_B^2).
* the D_{rho, theta0} weighting is dropped, as the paper's empirical version does.

A_{theta0} is never materialised.  Its columns g_i (gradients w.r.t. the LoRA
parameters at initialisation, where B = 0 so only the lora_B gradients are
non-zero) are computed once per (seed, LoRA config) with one forward/backward
per response and compressed with an independent Kronecker sketch per LoRA
module, s_i = sum_l vec(P_l G_il Q_l), which preserves inner products in
expectation.  The per-batch penalty only needs the |B| x |B| Gram matrix of
the batch's g_i, which a 256-dimensional sketch approximates well.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ..common.kaggle_env import results_root
from .dataset import collate, encode_prompt_response, finished_flags, sequence_logprobs


class AuxOffsets(torch.nn.Module):
    """One free scalar per cached response.  ``cap > 0`` bounds it by cap * tanh(raw)."""

    def __init__(self, n_responses: int, cap: float = 1.0):
        super().__init__()
        self.raw = torch.nn.Parameter(torch.zeros(n_responses))
        self.cap = float(cap)

    def value(self) -> torch.Tensor:
        return self.cap * torch.tanh(self.raw) if self.cap > 0 else self.raw


def auxdpo_penalties(delta: torch.Tensor, sketch: torch.Tensor, cw: torch.Tensor, cl: torch.Tensor, lam_null: float, lam_amp: float) -> Dict[str, torch.Tensor]:
    """Per-batch null-space penalty minus amplitude reward, as a term to *add* to the loss."""
    ids = torch.cat([cw, cl])
    d = delta[ids]
    s = sketch[ids]  # (2b, k)
    v = (d.unsqueeze(1) * s).sum(0) / len(ids)  # (1/|B|) sum_i delta_i s_i  ~  (1/|B|) A_B delta_B
    null = (v**2).sum()
    amp = (d**2).mean()
    return {"penalty": lam_null * null - lam_amp * amp, "null": null.detach(), "amp": amp.detach()}


def _lora_B_modules(model) -> List[Tuple[str, torch.nn.Linear]]:
    out = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_B") and isinstance(getattr(mod, "lora_B"), torch.nn.ModuleDict) and "default" in mod.lora_B:
            out.append((name, mod.lora_B["default"]))
    return out


def _sketch_mats(mods, k1: int, k2: int, seed: int, device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    mats = []
    for _, lin in mods:
        out_dim, r = lin.weight.shape
        P = torch.randn(k1, out_dim, generator=g) / np.sqrt(k1)
        Q = torch.randn(r, k2, generator=g) / np.sqrt(k2)
        mats.append((P.to(device), Q.to(device)))
    return mats


def compute_grad_sketch(model, tok, prompts: List[str], responses: List[str], finished: List[bool], mp: int, ml: int, device, k1: int = 16, k2: int = 16, seed: int = 0, batch_size: int = 4, system: str | None = None) -> Tuple[np.ndarray, Dict]:
    """Sketch s_i of grad_{lora} log pi(y_i | x_i) at the model's *current* LoRA weights (call before training)."""
    mods = _lora_B_modules(model)
    if not mods:
        raise RuntimeError("no LoRA modules found for the AuxDPO sketch")
    mats = _sketch_mats(mods, k1, k2, seed, device)
    captured: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def make_hook(j):
        def hook(mod, inp, out):
            captured[j] = (inp[0].detach(), out)
        return hook

    handles = [lin.register_forward_hook(make_hook(j)) for j, (_, lin) in enumerate(mods)]
    was_training = model.training
    model.eval()  # no dropout; HF skips gradient checkpointing in eval mode, so hooks fire once
    enc = [encode_prompt_response(tok, p, r, mp, ml, system, f) for p, r, f in zip(prompts, responses, finished)]
    order = np.argsort([len(e.input_ids) for e in enc])
    out = np.zeros((len(enc), k1 * k2), dtype=np.float32)
    gnorm_sq = np.zeros(len(enc))
    try:
        for s in tqdm(range(0, len(enc), batch_size), desc="AuxDPO grad sketch"):
            idx = order[s : s + batch_size]
            captured.clear()
            b = collate([enc[i] for i in idx], tok.pad_token_id, device)
            with torch.enable_grad():
                lp = sequence_logprobs(model, b)
                outs = [captured[j][1] for j in range(len(mods))]
                grads = torch.autograd.grad(lp.sum(), outs, allow_unused=True)
            sk = torch.zeros(len(idx), k1, k2, device=device)
            gn = torch.zeros(len(idx), device=device)
            for j, (P, Q) in enumerate(mats):
                G = grads[j]
                if G is None:
                    continue
                U = captured[j][0]
                # per-sample gradient of lora_B.weight is G_i^T U_i  (out x r); sketch P (G^T U) Q
                sk += torch.einsum("btk,btj->bkj", G.float() @ P.T, U.float() @ Q)
                gn += _frob_sq(G.float(), U.float())
            out[idx] = sk.reshape(len(idx), -1).cpu().numpy()
            gnorm_sq[idx] = gn.cpu().numpy()
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    diag = {"sketch_dim": k1 * k2, "grad_norm_median": float(np.median(np.sqrt(gnorm_sq))), "grad_norm_p90": float(np.quantile(np.sqrt(gnorm_sq), 0.9)),
            "sketch_norm_median": float(np.median(np.linalg.norm(out, axis=1)))}
    return out, diag


def _frob_sq(G: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """||G_i^T U_i||_F^2 per sample: the exact squared gradient norm for this module (diagnostic for lam_null)."""
    M = torch.einsum("bto,btr->bor", G, U)
    return (M**2).sum(dim=(1, 2))


def _sketch_key(cfg: Dict, n_rows: int) -> str:
    t, m = cfg["train"], cfg["model"]
    payload = {"model": m["name"], "lora": m["lora"], "capacity": m.get("capacity", "full"), "seed": int(t["seed"]), "n_rows": n_rows,
               "k": int(t.get("auxdpo_sketch_k", 16)), "mp": int(t["max_prompt_length"]), "ml": int(t["max_length"]), "data": cfg["data"].get("n_prompts")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def load_or_compute_sketch(cfg: Dict, model, tok, responses: pd.DataFrame, pairs: pd.DataFrame, device) -> Tuple[torch.Tensor, Dict]:
    """Sketch for every response used in ``pairs`` (rows indexed by ``row_id``), cached per (seed, LoRA config).

    The LoRA A matrices are random at initialisation and depend on the seed, so
    the sketch is per seed; it does not depend on labels, so all AuxDPO cells
    with the same seed and capacity share it.
    """
    k = int(cfg["train"].get("auxdpo_sketch_k", 16))
    path = os.path.join(results_root(), "cache", f"aux_sketch_{_sketch_key(cfg, len(responses))}.pt")
    used = np.unique(np.r_[pairs["chosen_id"].values, pairs["rejected_id"].values])
    if os.path.exists(path):
        blob = torch.load(path)
        if set(used.tolist()) <= set(blob["ids"].tolist()):
            full = torch.zeros(len(responses), blob["sketch"].shape[1])
            full[torch.as_tensor(blob["ids"])] = blob["sketch"]
            print("loaded AuxDPO sketch", path)
            return full, blob["diag"]
    rows = responses.set_index("row_id").loc[used]
    t = cfg["train"]
    sk, diag = compute_grad_sketch(model, tok, rows["prompt_text"].tolist(), rows["response"].tolist(), finished_flags(rows), int(t["max_prompt_length"]), int(t["max_length"]), device,
                                   k1=k, k2=k, seed=int(t["seed"]), system=cfg["data"].get("system_prompt"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"ids": torch.as_tensor(used), "sketch": torch.as_tensor(sk), "diag": diag}, path)
    full = torch.zeros(len(responses), sk.shape[1])
    full[torch.as_tensor(used)] = torch.as_tensor(sk)
    print("AuxDPO sketch diagnostics:", diag)
    return full, diag
