"""Tiny end-to-end run: 16 prompts, K=3 samples, a few training steps per cell, 6 eval prompts.

Run this first (a few minutes on a T4; it also runs on an Apple-silicon laptop via
mps or cpu).  It exercises every code path the hypotheses use: build -> epsilon ->
cache report -> train (well-specified dpo, mixture dpo, eta control, gamma, rdpo,
AuxDPO paper variant on the policy-class and mixture cells, restricted dpo) ->
eval -> the pre-registered tests.  Nothing it produces is a result; with this
little training the verdicts are meaningless, the point is that nothing crashes
and the AuxDPO offsets actually move.
"""
from __future__ import annotations

import json
import os
import tempfile

from .common.config import resolve, run_dir
from .common.explog import finish_entry, start_entry


def smoke_config(model: str, tmp: str) -> dict:
    return {
        "experiment_id": "SMOKE",
        "model": {"name": model, "dtype": "auto", "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}, "capacity": "full"},
        "data": {"prompt_source": "alpaca_cleaned", "n_prompts": 16, "n_eval_prompts": 6, "seed": 0, "sampling": {"n_samples_per_prompt": 3, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 48, "batch_size": 8}},
        "annotator": {"reward_scale": 2.0, "axis_weight": 1.0, "gamma": 0.0, "mixture": {"K": 2, "minority_mass": 0.0}, "label_flip_eta": 0.0},
        "train": {"algorithm": "dpo", "beta": 0.1, "epochs": 1, "learning_rate": 5e-5, "lr_schedule": "cosine", "warmup_ratio": 0.1, "per_device_batch_size": 2, "gradient_accumulation_steps": 2,
                  "max_length": 192, "max_prompt_length": 128, "checkpoint_every_steps": 0, "seed": 0, "gradient_checkpointing": False, "displacement_pairs": 16, "rdpo_alpha": 0.005,
                  "auxdpo_variant": "paper", "auxdpo_lr": 5e-3, "auxdpo_lambda_null": 1.0, "auxdpo_lambda_amp": 0.01, "auxdpo_cap": 1.0, "auxdpo_sketch_k": 4},
        "eval": {"max_new_tokens": 48, "batch_size": 8, "n_margin_prompts": 6, "kl_samples": 2},
        "logging": {"output_dir": os.path.join(tmp, "results")},
    }


SMOKE_CELLS = (
    {"seed": 0},  # well-specified baseline
    {"minority_mass": 0.5},
    {"label_flip_eta": 0.1},
    {"gamma": 0.1},
    {"algorithm": "rdpo"},
    {"algorithm": "dpo", "capacity": "restricted"},
    {"algorithm": "auxdpo", "capacity": "restricted"},
    {"algorithm": "auxdpo", "minority_mass": 0.5},
)


def run_smoke(model: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
    from .analysis.cache_report import cache_report
    from .analysis.epsilon import epsilon_for_cell
    from .analysis.figures import analyze
    from .eval.evaluate import evaluate_cell
    from .prefgen.build import build_cache, load_cache
    from .train.trainer import train_cell

    tmp = tempfile.mkdtemp(prefix="dpo_smoke_")
    os.environ["RESULTS_ROOT"] = os.path.join(tmp, "results")
    cfg = smoke_config(model, tmp)
    build_cache(cfg, force=True)
    cache = load_cache(cfg)
    assert "finished" in cache.columns, "sampler must record whether each response finished"
    print("fraction of responses cut off at max_new_tokens:", float(1 - cache["finished"].mean()))
    eps = epsilon_for_cell(cache, resolve(cfg, {"minority_mass": 0.5})["annotator"], max_prompts=24)
    print("epsilon (mixture, should be > 0):", eps)
    eps0 = epsilon_for_cell(cache, cfg["annotator"], max_prompts=24)
    print("epsilon (single annotator, should be ~0):", eps0)
    assert eps0["epsilon"] < 1e-4, eps0
    cache_report(cfg, max_prompts=24, planned=[{"gamma": 0.1}, {"minority_mass": 0.5}, {"label_flip_eta": 0.1}], out_path=os.path.join(tmp, "results", "cache", "cache_report.json"))
    aux_moved = []
    for cell in SMOKE_CELLS:
        c = resolve(cfg, cell)
        d = run_dir(c)
        meta = start_entry(c, d, "smoke", log_path=os.path.join(tmp, "log.md"))
        m = train_cell(c)
        m.update(evaluate_cell(c))
        finish_entry(meta, m, log_path=os.path.join(tmp, "log.md"))
        print(cell, json.dumps({k: v for k, v in m.items() if isinstance(v, (int, float))}, default=float))
        if cell.get("algorithm") == "auxdpo":
            aux_moved.append(m.get("aux_abs_mean_used", 0.0))
    assert all(a > 1e-3 for a in aux_moved), f"AuxDPO offsets did not move: {aux_moved}"
    rep = analyze(os.path.join(tmp, "results"), epsilons={0.0: 0.0, 0.5: eps["epsilon"]}, exclude_smoke=False)
    for k in ("positive_control", "control_eta", "H1", "H2", "H3"):
        assert k in rep, f"analysis did not run {k}"
    print("SMOKE OK ->", tmp)
