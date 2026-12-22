"""Minimal DPO trainer on a LoRA policy with cached reference log-probs.

One call to ``train_cell(cfg)`` trains one cell end to end and returns a
summary.  Checkpoints are LoRA adapters only (never merged models).

AuxDPO (Gopalan, Ray Chowdhury, Banerjee, ICLR 2026, arXiv 2510.20413) follows
the paper's large-model recipe (Appendix B.2), see ``auxdpo.py``.  The earlier
version (plain L2 penalty, offsets in the LoRA optimiser group at the LoRA
learning rate) is kept as ``auxdpo_variant: l2`` for ablation only: at lr 2e-5
its offsets move < 0.01 logits in one epoch, so it is numerically DPO.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..common.config import run_dir
from ..common.kaggle_env import resolve_dtype, torch_device
from ..common.seed import derive_seed, seed_everything
from ..prefgen.build import load_cache
from .auxdpo import AuxOffsets, auxdpo_penalties, load_or_compute_sketch
from .dataset import collate, encode_prompt_response, finished_flags, sequence_logprobs
from .dpo_loss import compute_loss
from .pairs import build_pairs, label_sanity


def lora_targets(capacity: str) -> Dict:
    """``full``: the config's LoRA (r16 on q/k/v/o).

    ``restricted``: r2 on q/v only (policy-class-misspecification cell for H3, pre-registered).
    ``last_block``: r4 on q/k/v/o of the last transformer block only; the constrained baseline
    Gopalan et al. use.  Only for the manipulation check if ``restricted`` shows no gap.
    """
    if capacity == "restricted":
        return {"r": 2, "alpha": 4, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]}
    if capacity == "last_block":
        return {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "last_block_only": True}
    return {}


def load_policy(cfg: Dict, device, dtype, adapter: Optional[str] = None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = cfg["model"]["name"]
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.config.use_cache = False
    if cfg["train"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        l = dict(cfg["model"]["lora"])
        l.update(lora_targets(cfg["model"].get("capacity", "full")))
        kw = {}
        if l.get("last_block_only"):
            kw["layers_to_transform"] = [model.config.num_hidden_layers - 1]
        lcfg = LoraConfig(r=int(l["r"]), lora_alpha=int(l["alpha"]), lora_dropout=float(l["dropout"]), target_modules=list(l["target_modules"]), task_type="CAUSAL_LM", **kw)
        model = get_peft_model(model, lcfg)
    model.to(device)
    return tok, model


def _lr_at(step: int, total: int, base: float, warmup: float, schedule: str) -> float:
    w = max(1, int(total * warmup))
    if step < w:
        return base * (step + 1) / w
    if schedule == "constant":
        return base
    prog = (step - w) / max(1, total - w)
    return base * 0.5 * (1 + math.cos(math.pi * prog))


def adam_snr2(opt, params) -> float:
    """Aggregate bias-corrected m-hat^2 / v-hat over the LoRA parameters (theory.md T2.8: the update is linear in the
    label target only when this is << 1, i.e. Adam's second moment is set by gradient noise, not by the mean)."""
    num = den = 0.0
    corr = None
    for p in params:
        st = opt.state.get(p, {})
        if "exp_avg" not in st:
            continue
        if corr is None:
            b1, b2 = opt.param_groups[0]["betas"]
            t = float(st["step"])
            corr = (1 - b2 ** t) / (1 - b1 ** t) ** 2
        num += float((st["exp_avg"].float() ** 2).sum())
        den += float(st["exp_avg_sq"].float().sum())
    return float(num / den * corr) if den > 0 and corr is not None else float("nan")


@torch.no_grad()
def kl_clock(model, tok, prompts: List[str], cfg: Dict, seed: int, device, batch: int = 2) -> float:
    """Rao-Blackwellised estimate of KL(pi || pi_ref) for the matched-KL stop (amendment 2026-12-22, E7).

    One sample y ~ pi per prompt (temperature 1, top-p 1, the same seed at every check, so successive checks share
    their random numbers), then the full-vocabulary KL(pi(.|x, y_<t) || pi_ref(.|x, y_<t)) summed over response
    tokens.  Its expectation is the evaluation's ``kl_to_ref`` (which averages log pi - log pi_ref over samples), with
    much lower variance.  pi_ref = adapters disabled.  The global RNG is restored afterwards, so the training
    trajectory (dropout, data order) is the one an unstopped run of the same seed follows.
    """
    from ..prefgen.sample import sample_responses

    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training
    old_side, old_cache = tok.padding_side, model.config.use_cache
    model.eval()
    tok.padding_side = "left"
    model.config.use_cache = True
    try:
        ev = cfg["eval"]
        system = cfg["data"].get("system_prompt")
        smp = sample_responses(model, tok, prompts, k=1, temperature=1.0, top_p=1.0, max_new_tokens=int(ev["max_new_tokens"]),
                               batch_size=int(ev.get("batch_size", 8)), seed=seed, system=system)
        mp, ml = int(cfg["train"]["max_prompt_length"]), int(cfg["train"]["max_length"])
        enc = [encode_prompt_response(tok, r["prompt_text"], r["response"], mp, ml, system, r["finished"]) for r in smp]
        tot = []
        for s0 in range(0, len(enc), batch):
            b = collate(enc[s0 : s0 + batch], tok.pad_token_id, device)
            mask = b["response_mask"][:, 1:]
            lp = torch.log_softmax(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1, :].float(), dim=-1)
            with model.disable_adapter():
                lq = torch.log_softmax(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1, :].float(), dim=-1)
            kl_t = (lp.exp() * (lp - lq)).sum(-1)
            tot.append((kl_t * mask).sum(-1).cpu())
            del lp, lq, kl_t
        return float(torch.cat(tot).mean())
    finally:
        tok.padding_side = old_side
        model.config.use_cache = old_cache
        if was_training:
            model.train()
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def train_cell(cfg: Dict, expected_note: str = "") -> Dict:
    t = cfg["train"]
    seed = int(t["seed"])
    seed_everything(derive_seed(seed, "lora"))
    device = torch_device()
    dtype = resolve_dtype(cfg["model"].get("dtype", "auto"))
    out_dir = run_dir(cfg)

    # ---- data
    responses = load_cache(cfg)
    responses["row_id"] = np.arange(len(responses))
    pairs = build_pairs(responses, cfg["annotator"], seed, "train", cfg["data"].get("pairs_per_prompt"))
    n_limit = cfg["data"].get("max_train_pairs")
    if n_limit:
        pairs = pairs.iloc[: int(n_limit)]
    sanity = label_sanity(pairs)
    print("label sanity:", sanity)
    pairs.to_parquet(os.path.join(out_dir, "train_pairs.parquet"), index=False)

    tok, model = load_policy(cfg, device, dtype)
    system = cfg["data"].get("system_prompt")
    mp, ml = int(t["max_prompt_length"]), int(t["max_length"])
    fw, fl = finished_flags(pairs, "finished_w"), finished_flags(pairs, "finished_l")
    enc_w = [encode_prompt_response(tok, p, r, mp, ml, system, f) for p, r, f in zip(pairs["prompt_text"], pairs["chosen"], fw)]
    enc_l = [encode_prompt_response(tok, p, r, mp, ml, system, f) for p, r, f in zip(pairs["prompt_text"], pairs["rejected"], fl)]
    ref_w = torch.tensor(pairs["ref_w"].values, dtype=torch.float32)
    ref_l = torch.tensor(pairs["ref_l"].values, dtype=torch.float32)
    len_w = torch.tensor(pairs["len_w"].values, dtype=torch.float32)
    len_l = torch.tensor(pairs["len_l"].values, dtype=torch.float32)

    algorithm = t["algorithm"]
    variant = t.get("auxdpo_variant", "paper")
    lora_params: List[torch.nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": float(t["learning_rate"]), "name": "lora"}]
    aux: Optional[AuxOffsets] = None
    sketch: Optional[torch.Tensor] = None
    aux_diag: Dict = {}
    if algorithm == "auxdpo":
        paper_like = variant in ("paper", "paper_scaled")
        aux = AuxOffsets(len(responses), cap=float(t.get("auxdpo_cap", 1.0)) if paper_like else 0.0).to(device)
        if paper_like:
            # A_{theta0}: per-response gradients of log pi at the LoRA initialisation, sketched once
            sketch, aux_diag = load_or_compute_sketch(cfg, model, tok, responses, pairs, device)
            if variant == "paper_scaled":
                # exploratory (amendment 2026-12-21, E5b): lambda_null / median ||g||^2, i.e. the penalty sees unit-median
                # gradients.  With the paper's constants the penalty is ~100x the DPO loss here and the offsets ignore the labels.
                used_ids = torch.as_tensor(np.unique(np.r_[pairs["chosen_id"].values, pairs["rejected_id"].values]))
                scale = float(sketch[used_ids].norm(dim=1).median())
                sketch = sketch / scale
                aux_diag = {**aux_diag, "null_scale_median_norm": scale}
            sketch = sketch.to(device)
            param_groups.append({"params": [aux.raw], "lr": float(t.get("auxdpo_lr", 5e-3)), "name": "aux", "fixed_lr": True})
        else:
            param_groups[0]["params"] = lora_params + [aux.raw]  # ablation: the old behaviour
    opt = torch.optim.AdamW(param_groups, lr=float(t["learning_rate"]), weight_decay=float(t.get("weight_decay", 0.0)))
    all_params = [p for g in param_groups for p in g["params"]]

    bs = int(t["per_device_batch_size"])
    accum = int(t["gradient_accumulation_steps"])
    epochs = int(t.get("epochs", 1))
    steps_per_epoch = math.ceil(len(pairs) / (bs * accum))
    total_steps = steps_per_epoch * epochs
    use_amp = dtype == torch.float16 and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ckpt_every = int(t.get("checkpoint_every_steps", 0) or 0)

    # matched-KL stop (amendment 2026-12-22, E7): train until the KL clock reaches stop_at_kl, then save and evaluate
    stop_kl = t.get("stop_at_kl")
    clock: Dict = {}
    if stop_kl:
        from ..eval.evaluate import _eval_prompts

        clock = {"target": float(stop_kl), "prompts": _eval_prompts(cfg)[: int(t.get("kl_clock_prompts", 128))],
                 "seed": derive_seed(seed, "kl_clock"), "next": int(t.get("kl_clock_start", 40)), "trace": [], "seconds": 0.0,
                 "min_every": int(t.get("kl_clock_min_every", 5)), "max_every": int(t.get("kl_clock_max_every", 25)), "reached": False}
    stop_now = False

    history: List[Dict] = []
    window: List[Dict[str, float]] = []  # one record per micro-batch; averaged per optimiser step (S8)
    model.train()
    step = 0
    micro = 0
    t0 = time.time()
    order_rng = np.random.default_rng(derive_seed(seed, "order"))

    def optimiser_step(final: bool = False) -> None:
        nonlocal step, window, stop_now
        lr = _lr_at(min(step, total_steps - 1), total_steps, float(t["learning_rate"]), float(t.get("warmup_ratio", 0.05)), t.get("lr_schedule", "cosine"))
        for g in opt.param_groups:
            if not g.get("fixed_lr"):
                g["lr"] = lr
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, float(t.get("max_grad_norm", 1.0))))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "lr": lr, "elapsed_s": time.time() - t0, "n_micro": len(window), "grad_norm_preclip": gnorm,
               "adam_snr2": adam_snr2(opt, lora_params)}
        for k in window[0].keys():
            rec[k] = float(np.mean([w[k] for w in window]))
        if aux is not None:
            d = aux.value().detach()
            rec.update(aux_abs_mean=float(d.abs().mean()), aux_abs_max=float(d.abs().max()))
        history.append(rec)
        window = []
        if step % 10 == 0 or step == 1 or final:
            print(json.dumps(rec))
        if not math.isfinite(rec["loss"]):
            raise RuntimeError("non-finite loss: switch dtype to float32 (T4 has no bf16; fp16 Qwen can overflow)")
        if ckpt_every and step % ckpt_every == 0:
            model.save_pretrained(os.path.join(out_dir, f"ckpt_step{step:05d}"))
        if clock and step >= clock["next"] and not final:
            c0 = time.time()
            kl = kl_clock(model, tok, clock["prompts"], cfg, clock["seed"], device)
            clock["seconds"] += time.time() - c0
            clock["trace"].append({"step": step, "kl": kl})
            rec["kl_clock"] = kl
            print(json.dumps({"kl_clock_step": step, "kl": kl, "target": clock["target"], "check_s": round(time.time() - c0, 1)}))
            if kl >= clock["target"]:
                clock["reached"] = True
                stop_now = True
            else:
                tr = clock["trace"]
                gap = clock["max_every"]
                if len(tr) >= 2 and tr[-1]["kl"] > tr[-2]["kl"]:
                    rate = (tr[-1]["kl"] - tr[-2]["kl"]) / max(1, tr[-1]["step"] - tr[-2]["step"])
                    gap = int(round(0.5 * (clock["target"] - kl) / rate))
                clock["next"] = step + max(clock["min_every"], min(clock["max_every"], gap))

    for ep in range(epochs):
        order = order_rng.permutation(len(pairs))
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            bw = collate([enc_w[i] for i in idx], tok.pad_token_id, device)
            bl = collate([enc_l[i] for i in idx], tok.pad_token_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lp_w = sequence_logprobs(model, bw)
                lp_l = sequence_logprobs(model, bl)
            idx_t = torch.tensor(idx)
            kw = dict(
                logp_w=lp_w, logp_l=lp_l, ref_w=ref_w[idx_t].to(device), ref_l=ref_l[idx_t].to(device), beta=float(t["beta"]),
                len_w=len_w[idx_t].to(device), len_l=len_l[idx_t].to(device), alpha=float(t.get("rdpo_alpha", 0.0)),
            )
            extra = {}
            if aux is not None:
                d = aux.value()
                cw = torch.tensor(pairs["chosen_id"].values[idx], device=device)
                cl = torch.tensor(pairs["rejected_id"].values[idx], device=device)
                kw.update(delta_w=d[cw], delta_l=d[cl])
                if variant in ("paper", "paper_scaled"):
                    pen = auxdpo_penalties(d, sketch, cw, cl, float(t.get("auxdpo_lambda_null", 1.0)), float(t.get("auxdpo_lambda_amp", 0.01)))
                    kw.update(aux_penalty=pen["penalty"])
                    extra = {"aux_null": float(pen["null"].item()), "aux_amp": float(pen["amp"].item())}
                else:
                    kw.update(delta_all=aux.value(), lam=float(t.get("auxdpo_lambda", 0.1)))
            res = compute_loss(algorithm, **kw)
            loss = res["loss"] / accum
            scaler.scale(loss).backward()
            window.append({"loss": float(res["loss"].item()), "margin": float(res["margin_mean"].item()), "reward_acc": float(res["reward_acc"].item()), **extra})
            micro += 1
            if micro % accum == 0:
                optimiser_step()
                if stop_now:
                    break
        if stop_now:
            break
    if micro % accum != 0 and not stop_now:  # flush the last partial accumulation window
        optimiser_step(final=True)
    adapter_dir = os.path.join(out_dir, "adapter")
    model.save_pretrained(adapter_dir)
    if aux is not None:
        torch.save(aux.value().detach().cpu(), os.path.join(out_dir, "aux_delta.pt"))
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "train_history.csv"), index=False)

    # ---- likelihood displacement (Razin et al.): did log pi(y_w) go *down* during training?
    disp = likelihood_displacement(model, tok, pairs, ref_w, mp, ml, device, n=int(t.get("displacement_pairs", 256)), system=system)
    summary = {
        "n_pairs": int(len(pairs)),
        "steps": step,
        "final_loss": history[-1]["loss"] if history else float("nan"),
        "final_reward_acc": history[-1]["reward_acc"] if history else float("nan"),
        "last10_reward_acc": float(np.mean([h["reward_acc"] for h in history[-10:]])) if history else float("nan"),
        "train_gpu_hours": (time.time() - t0) / 3600.0,
        "device": str(device),
        "adapter": adapter_dir,
        **{f"label_{k}": v for k, v in sanity.items()},
        **disp,
    }
    if clock:
        summary.update({"stop_at_kl": clock["target"], "kl_clock_reached": clock["reached"], "stopped_at_step": step, "total_steps": total_steps,
                        "kl_clock_final": clock["trace"][-1]["kl"] if clock["trace"] else float("nan"), "kl_clock_trace": clock["trace"],
                        "kl_clock_hours": clock["seconds"] / 3600.0, "kl_clock_prompts": len(clock["prompts"])})
    if aux is not None:
        d = aux.value().detach().cpu()
        used = torch.tensor(np.unique(np.r_[pairs["chosen_id"].values, pairs["rejected_id"].values]))
        dw, dl = d[torch.as_tensor(pairs["chosen_id"].values)], d[torch.as_tensor(pairs["rejected_id"].values)]
        summary.update({"aux_variant": variant, "aux_lr": float(t.get("auxdpo_lr", 5e-3)), "aux_abs_mean_used": float(d[used].abs().mean()), "aux_abs_max": float(d.abs().max()),
                        # do the offsets follow the labels?  0.5 = they ignore them; and their size on the DPO logit
                        "aux_label_agree": float((dw > dl).float().mean()), "aux_logit_abs_mean": float((dw - dl).abs().mean()),
                        **{f"aux_{k}": v for k, v in aux_diag.items()}})
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


@torch.no_grad()
def likelihood_displacement(model, tok, pairs: pd.DataFrame, ref_w: torch.Tensor, mp: int, ml: int, device, n: int = 256, system: str | None = None) -> Dict[str, float]:
    model.eval()
    sub = pairs.iloc[:n]
    fw = finished_flags(sub, "finished_w")
    enc = [encode_prompt_response(tok, p, r, mp, ml, system, f) for p, r, f in zip(sub["prompt_text"], sub["chosen"], fw)]
    lps = []
    for s in range(0, len(enc), 4):
        b = collate(enc[s : s + 4], tok.pad_token_id, device)
        lps.append(sequence_logprobs(model, b).float().cpu())
    lp = torch.cat(lps)
    delta = (lp - ref_w[: len(lp)]).numpy()
    model.train()
    return {"displacement_mean_logp_delta_chosen": float(delta.mean()), "displacement_frac_chosen_decreased": float((delta < 0).mean())}
