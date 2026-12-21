"""Why AuxDPO's offsets came out label-independent in E5, and whether rescaling lambda_null fixes it.

Simulates only the offset optimisation of src/train/auxdpo.py + trainer.py, with the policy margin held fixed:
one epoch, 2 pairs per micro-batch, 16 micro-batches per AdamW step, offset lr 5e-3, |delta| <= cap * tanh,
lambda_amp 0.01, a 256-dim sketch whose rows have the measured median norm (324 full LoRA) and a shared
component (real per-response gradients are strongly correlated).  Each response appears in about 1.5 pairs,
as in the cache (5000 prompts x 4 responses, 3 pairs per prompt).

Reports, for lambda_null = 1 (paper) and lambda_null / median||g||^2 (rescaled):
  agree  : fraction of pairs whose offset difference delta_w - delta_l has the sign the labels push it to
           (0.5 = offsets ignore the labels)
  |delta|: mean absolute offset; logit: mean |delta_w - delta_l| (offsets enter outside beta)
  pen/dpo: null-space penalty over the DPO loss at the end
Run:  python paper/notes/theory_checks/check_auxdpo_offsets.py
"""
import numpy as np
import torch


def simulate(lam_scale: float, gnorm: float = 324.0, shared: float = 0.7, n_prompts: int = 2000, seed: int = 0, lr: float = 5e-3):
    g = torch.Generator().manual_seed(seed)
    n_resp, k = n_prompts * 4, 256
    common = torch.randn(k, generator=g)
    common /= common.norm()
    own = torch.randn(n_resp, k, generator=g)
    own /= own.norm(dim=1, keepdim=True)
    s = shared**0.5 * common + (1 - shared) ** 0.5 * own
    s = gnorm * s / s.norm(dim=1, keepdim=True)
    # 3 of the 6 pairs per prompt; the chosen side is random (labels only matter through the DPO gradient sign)
    pairs = []
    for p in range(n_prompts):
        ids = [4 * p + j for j in range(4)]
        all_pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
        for j in torch.randperm(6, generator=g)[:3].tolist():
            a, b = all_pairs[j]
            pairs.append((a, b) if torch.rand(1, generator=g).item() < 0.5 else (b, a))
    pairs = torch.tensor(pairs)[torch.randperm(len(pairs), generator=g)]
    policy_margin = 0.1 * torch.randn(len(pairs), generator=g)  # beta * log-ratio margin, held fixed
    raw = torch.zeros(n_resp, requires_grad=True)
    opt = torch.optim.AdamW([raw], lr=lr, weight_decay=0.0)
    lam_null, lam_amp, cap, b, accum = 1.0 * lam_scale, 0.01, 1.0, 2, 16
    dpo_l = pen_l = 0.0
    for step_start in range(0, len(pairs), b * accum):
        opt.zero_grad()
        for mb in range(step_start, min(step_start + b * accum, len(pairs)), b):
            idx = torch.arange(mb, min(mb + b, len(pairs)))
            cw, cl = pairs[idx, 0], pairs[idx, 1]
            d = cap * torch.tanh(raw)
            m = policy_margin[idx] + d[cw] - d[cl]
            dpo = -torch.nn.functional.logsigmoid(m).mean()
            ids = torch.cat([cw, cl])
            v = (d[ids].unsqueeze(1) * s[ids]).sum(0) / len(ids)
            pen = lam_null * (v**2).sum() - lam_amp * (d[ids] ** 2).mean()
            ((dpo + pen) / accum).backward()
            dpo_l, pen_l = float(dpo), float(lam_null * (v**2).sum())
        opt.step()
    d = (cap * torch.tanh(raw)).detach()
    diff = d[pairs[:, 0]] - d[pairs[:, 1]]
    used = torch.unique(pairs.flatten())
    return {"agree": float((diff > 0).float().mean()), "abs_delta": float(d[used].abs().mean()), "max_delta": float(d.abs().max()),
            "logit": float(diff.abs().mean()), "pen_over_dpo": pen_l / max(dpo_l, 1e-9)}


if __name__ == "__main__":
    for name, gn in [("full (median ||g|| 324)", 324.0), ("restricted (median ||g|| 92)", 92.0)]:
        print(name)
        for label, scale in [("paper  lam_null = 1          ", 1.0), ("scaled lam_null = 1/med||g||^2", 1.0 / gn**2)]:
            r = [simulate(scale, gnorm=gn, seed=s) for s in range(3)]
            print("  ", label, {k: round(float(np.mean([x[k] for x in r])), 4) for k in r[0]})
