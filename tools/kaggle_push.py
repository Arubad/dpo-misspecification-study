"""Push one generated notebook to Kaggle as a committed (batch) run, with earlier notebooks' outputs attached.

    python tools/kaggle_push.py 02_build_cache
    python tools/kaggle_push.py 04_positive_control --sources 03_epsilon_and_cache_report
    python tools/kaggle_push.py 07_E4_epsilon_sweep --sources 04_positive_control --datasets dpo-misspec-results-e4

The accelerator comes from the notebook's own metadata (tools/make_notebooks.py tags every
notebook cpu or gpu), so a CPU notebook can never be pushed onto a GPU machine.  Kernels are
private and named ``<user>/dpo-misspec-<notebook>``.  Needs the Kaggle CLI logged in.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def slug(nb: str) -> str:
    return "dpo-misspec-" + nb.replace("_", "-").lower()


def push(nb: str, user: str, sources: list[str], datasets: list[str] | None = None) -> str:
    src = os.path.join(ROOT, "notebooks", f"{nb}.ipynb")
    meta = json.load(open(src))["metadata"]["kaggle"]
    gpu = bool(meta.get("isGpuEnabled"))
    d = tempfile.mkdtemp(prefix=f"kaggle_{nb}_")
    shutil.copy(src, d)
    km = {
        "id": f"{user}/{slug(nb)}", "title": slug(nb), "code_file": f"{nb}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [d if "/" in d else f"{user}/{d}" for d in (datasets or [])], "competition_sources": [], "kernel_sources": [f"{user}/{slug(s)}" for s in sources], "model_sources": [],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(km, f, indent=1)
    cmd = ["kaggle", "kernels", "push", "-p", d] + (["--accelerator", "NvidiaTeslaT4"] if gpu else [])
    out = subprocess.run(cmd, capture_output=True, text=True)
    print(out.stdout.strip(), out.stderr.strip())
    out.check_returncode()
    return km["id"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("notebook")
    p.add_argument("--sources", nargs="*", default=[])
    # a kernel cannot attach its own output; chain a notebook's sessions through a private dataset instead
    p.add_argument("--datasets", nargs="*", default=[])
    p.add_argument("--user", default=os.environ.get("KAGGLE_USER", "arushb"))
    a = p.parse_args()
    print("pushed", push(a.notebook, a.user, a.sources, a.datasets))
