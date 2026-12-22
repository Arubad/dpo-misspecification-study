"""Experiment-log entries: one per run, expectation written before launch.

``start_entry`` appends the pre-launch part (config hash, commit, expectation)
to ``EXPERIMENT_LOG.md`` and writes ``results/<run>/run.json``.  ``finish_entry``
appends observed metrics and writes ``metrics.json``.  Entries are append-only.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
from typing import Any, Dict

from .config import config_hash, git_commit_short


def _gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return platform.processor() or "cpu"


def run_factors(resolved: Dict[str, Any]) -> Dict[str, Any]:
    """The resolved values that define *what* a run is, independent of which experiment config launched it.

    Analysis matches cells on these (not on the swept keys), so the well-specified
    baseline can be trained once and reused by every experiment (S9), and a cell's
    gamma/eta/capacity are known even when its config did not sweep them.
    """
    a, t, m, d = resolved.get("annotator", {}), resolved.get("train", {}), resolved.get("model", {}), resolved.get("data", {})
    mix = a.get("mixture", {}) or {}
    mass = float(mix.get("minority_mass", 0.0)) if int(mix.get("K", 1)) > 1 else 0.0
    return {
        "gamma": float(a.get("gamma", 0.0)),
        "minority_mass": mass,
        "K_annotators": int(mix.get("K", 1)) if mass > 0 else 1,
        "label_flip_eta": float(a.get("label_flip_eta", 0.0)),
        "bt_twin": bool(a.get("bt_twin", False)),
        "reward_scale": float(a.get("reward_scale", 2.0)),
        "axis_weight": float(a.get("axis_weight", 1.0)),
        "algorithm": t.get("algorithm", "dpo"),
        "auxdpo_variant": t.get("auxdpo_variant", "paper") if t.get("algorithm") == "auxdpo" else None,
        "auxdpo_lr": float(t.get("auxdpo_lr", 5e-3)) if t.get("algorithm") == "auxdpo" else None,
        "capacity": m.get("capacity", "full"),
        "beta": float(t.get("beta", 0.1)),
        "seed": int(t.get("seed", 0)),
        "learning_rate": float(t.get("learning_rate", 0.0)),
        "epochs": int(t.get("epochs", 1)),
        "model": m.get("name"),
        "n_prompts": d.get("n_prompts"),
        # matched-KL runs (amendment 2026-12-22, E7) stop early; the one-epoch analyses must not pool them
        "stop_at_kl": float(t["stop_at_kl"]) if t.get("stop_at_kl") else None,
    }


def start_entry(resolved: Dict[str, Any], run_dir: str, expected: str, log_path: str = "EXPERIMENT_LOG.md") -> Dict[str, Any]:
    meta = {
        "experiment_id": resolved.get("experiment_id"),
        "cell": resolved.get("_cell", {}),
        "config_hash": config_hash(resolved),
        "git_commit": git_commit_short(),
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "hardware": _gpu_name(),
        "expected": expected,
        "run_dir": run_dir,
        "factors": run_factors(resolved),
    }
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump({"meta": meta, "config": {k: v for k, v in resolved.items() if not k.startswith("_")}}, f, indent=2, default=str)
    if os.path.exists(log_path):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"\n## {meta['started'][:10]} — {meta['experiment_id']} — {meta['cell']}\n"
                f"- Config hash: `{meta['config_hash']}`\n- Git commit: `{meta['git_commit']}`\n"
                f"- Hardware: {meta['hardware']}\n- Expected: {expected}\n- Observed: _(running)_\n"
            )
    return meta


def finish_entry(meta: Dict[str, Any], metrics: Dict[str, Any], log_path: str = "EXPERIMENT_LOG.md", next_change: str = "") -> None:
    metrics = dict(metrics)
    metrics["_meta"] = meta
    metrics["_finished"] = _dt.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(meta["run_dir"], "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    if os.path.exists(log_path):
        short = {k: v for k, v in metrics.items() if not k.startswith("_") and isinstance(v, (int, float, str))}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"- Observed ({meta['config_hash']}): `{json.dumps(short, default=float)}`\n")
            if next_change:
                f.write(f"- Next change: {next_change}\n")


def sync_log_from_results(results_root: str, log_path: str = "EXPERIMENT_LOG.md") -> int:
    """Append log entries for finished runs found under ``results_root`` that the log does not yet contain (S11).

    On Kaggle the log is written into the throw-away clone, so after downloading a
    notebook's ``results/`` run this locally.  Idempotent: keyed by config hash + run dir.
    """
    import glob

    existing = open(log_path, encoding="utf-8").read() if os.path.exists(log_path) else ""
    added = 0
    for mpath in sorted(glob.glob(os.path.join(results_root, "*", "*", "metrics.json"))):
        with open(mpath) as f:
            m = json.load(f)
        meta = m.get("_meta", {})
        key = f"<!-- run {meta.get('config_hash')} {os.path.basename(os.path.dirname(mpath))} -->"
        if key in existing:
            continue
        short = {k: v for k, v in m.items() if not k.startswith("_") and isinstance(v, (int, float, str))}
        for k, v in m.items():
            if isinstance(v, dict) and "mean" in v:
                short[k] = [round(v["mean"], 4), round(v.get("lo", float("nan")), 4), round(v.get("hi", float("nan")), 4)]
        entry = (
            f"\n## {str(meta.get('started', ''))[:10]} — {meta.get('experiment_id')} — {meta.get('cell')}\n{key}\n"
            f"- Config hash: `{meta.get('config_hash')}` · Git commit: `{meta.get('git_commit')}` · Hardware: {meta.get('hardware')}\n"
            f"- Expected: {meta.get('expected', '')}\n"
            f"- Observed (finished {m.get('_finished', '?')}): `{json.dumps(short, default=float)}`\n"
            f"- Next change: _(fill in)_\n"
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry)
        existing += entry
        added += 1
    return added
