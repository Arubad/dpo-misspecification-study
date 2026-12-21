"""Build the input of the CPU analysis notebook (10) from the committed archive, and upload it as a private dataset.

The training notebooks' outputs hold LoRA adapters and caches (gigabytes); `analyze` needs only each run's
metrics.json (plus train_summary.json for the AuxDPO diagnostics) and notebook 03's four cache files. Building
the input from `paper/notes/data/` makes the official analysis reproducible from the repository alone.

    python tools/build_analysis_input.py                 # build into a temp dir and print it
    python tools/build_analysis_input.py --upload        # also create / version arushb/dpo-misspec-results-all
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "paper", "notes", "data", "runs")
NB03 = os.path.join(ROOT, "paper", "notes", "data", "nb03")
CACHE_FILES = ["cache_report.json", "epsilon_by_cell.json", "epsilon_by_minority_mass.json", "target_geometry_by_cell.json"]
KEEP = ["metrics.json", "train_summary.json"]


def build(out: str) -> dict[str, int]:
    res = os.path.join(out, "wrap", "results")
    counts: dict[str, int] = {}
    for m in sorted(glob.glob(os.path.join(RUNS, "*", "*", "metrics.json"))):
        run = os.path.dirname(m)
        exp = os.path.basename(os.path.dirname(run))
        dst = os.path.join(res, exp, os.path.basename(run))
        os.makedirs(dst, exist_ok=True)
        for f in KEEP:
            if os.path.exists(os.path.join(run, f)):
                shutil.copy2(os.path.join(run, f), dst)
        counts[exp] = counts.get(exp, 0) + 1
    os.makedirs(os.path.join(res, "cache"))
    for f in CACHE_FILES:
        shutil.copy2(os.path.join(NB03, f), os.path.join(res, "cache", f))
    return counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--upload", action="store_true")
    p.add_argument("--user", default="arushb")
    p.add_argument("--slug", default="dpo-misspec-results-all")
    a = p.parse_args()
    out = tempfile.mkdtemp(prefix="analysis_input_")
    counts = build(out)
    print(out, json.dumps(counts))
    if not a.upload:
        return
    meta = {"title": a.slug, "id": f"{a.user}/{a.slug}", "licenses": [{"name": "CC0-1.0"}]}
    with open(os.path.join(out, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f)
    exists = subprocess.run(["kaggle", "datasets", "status", meta["id"]], capture_output=True, text=True).returncode == 0
    cmd = (["kaggle", "datasets", "version", "-m", "archive " + json.dumps(counts)] if exists else ["kaggle", "datasets", "create"])
    subprocess.run(cmd + ["-p", out, "--dir-mode", "zip"], check=True)


if __name__ == "__main__":
    main()
