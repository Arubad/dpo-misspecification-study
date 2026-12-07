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


def guard_cell(expect: dict[str, int]) -> dict:
    """A cell placed right after setup: stop within minutes if the attached inputs lack runs that should already exist
    (otherwise --skip-existing silently re-trains them and the session spends hours of quota on duplicates)."""
    code = (
        "import glob\n"
        f"EXPECT = {expect!r}\n"
        "for exp, n in EXPECT.items():\n"
        "    found = {os.path.basename(os.path.dirname(f)) for p in PREV for f in glob.glob(os.path.join(p, exp, '*', 'metrics.json'))}\n"
        "    print(f'{exp}: {len(found)} finished runs attached (expected >= {n}):', sorted(found))\n"
        "    assert len(found) >= n, f'{exp}: only {len(found)} finished runs in the inputs, expected {n}; stopping before any training'\n"
    )
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code}


def push(nb: str, user: str, sources: list[str], datasets: list[str] | None = None, expect: dict[str, int] | None = None) -> str:
    src = os.path.join(ROOT, "notebooks", f"{nb}.ipynb")
    book = json.load(open(src))
    meta = book["metadata"]["kaggle"]
    gpu = bool(meta.get("isGpuEnabled"))
    d = tempfile.mkdtemp(prefix=f"kaggle_{nb}_")
    if expect:
        i = next(j for j, c in enumerate(book["cells"]) if "importing:" in "".join(c.get("source", "")))
        book["cells"].insert(i + 1, guard_cell(expect))
    with open(os.path.join(d, f"{nb}.ipynb"), "w") as f:
        json.dump(book, f, indent=1)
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
    if "not valid" in out.stdout + out.stderr:
        raise SystemExit("A source was rejected (see above) but Kaggle started the run anyway: stop it on the website.")
    return km["id"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("notebook")
    p.add_argument("--sources", nargs="*", default=[])
    # a kernel cannot attach its own output; chain a notebook's sessions through a private dataset instead
    p.add_argument("--datasets", nargs="*", default=[])
    p.add_argument("--expect-done", nargs="*", default=[], help="EXPERIMENT_ID=N: abort the notebook early unless N finished runs are attached")
    p.add_argument("--user", default=os.environ.get("KAGGLE_USER", "arushb"))
    a = p.parse_args()
    print("pushed", push(a.notebook, a.user, a.sources, a.datasets, {k: int(v) for k, v in (e.split("=") for e in a.expect_done)}))
