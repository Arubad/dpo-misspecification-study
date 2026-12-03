"""Paths and device handling that differ between Kaggle, Colab and a local machine.

On Kaggle, ``/kaggle/working`` is the only writable, persisted directory (20 GB).
Results and caches go there so they survive the session and appear as the
notebook's output.  Attach a previous notebook's output as a *Dataset* input and
point ``PREV_RESULTS`` at it to reuse caches (pairs parquet, adapters).
"""
from __future__ import annotations

import os
import shutil
from typing import Optional


def is_kaggle() -> bool:
    return os.path.exists("/kaggle/working")


def is_colab() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def working_dir() -> str:
    if is_kaggle():
        return "/kaggle/working"
    if is_colab():
        return "/content"
    return os.getcwd()


def results_root(default: str = "results") -> str:
    """Where ``results/`` lives: under /kaggle/working on Kaggle, else repo-relative."""
    env = os.environ.get("RESULTS_ROOT")
    if env:
        return env
    if is_kaggle():
        return os.path.join("/kaggle/working", default)
    return default


def hf_cache_dir() -> Optional[str]:
    """Model downloads go outside /kaggle/working, which Kaggle saves as the notebook's output."""
    if is_kaggle():
        d = "/tmp/hf_cache"
        os.makedirs(d, exist_ok=True)
        os.environ.setdefault("HF_HOME", d)
        return d
    return None


def import_previous_results(prev_dir: Optional[str] = None) -> Optional[str]:
    """Copy results from attached Kaggle inputs (``/kaggle/input/<name>/results``) into results_root.

    ``PREV_RESULTS`` may list several directories separated by commas (the
    analysis notebook attaches every experiment's output).  Run directories are
    named by config hash, so merging outputs of different notebooks is safe.
    """
    prev = prev_dir or os.environ.get("PREV_RESULTS")
    if not prev:
        return None
    dst = results_root()
    # Import once per session: every `src.run` call reaches here, and two sweep shards
    # copying into the same folder at once could hand the other a half-written file.
    marker = os.path.join(dst, ".imported_from")
    if os.path.exists(marker):
        with open(marker) as f:
            if f.read() == prev:
                return dst
    found = False
    for src in (p.strip() for p in prev.split(",")):
        if not src or not os.path.isdir(src) or os.path.abspath(src) == os.path.abspath(dst):
            continue
        found = True
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(src):
            s, d = os.path.join(src, name), os.path.join(dst, name)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
    if found:
        with open(marker, "w") as f:
            f.write(prev)
    return dst if found else None


def find_input_results(root: str = "/kaggle/input", max_depth: int = 6) -> list:
    """Every ``results`` directory under the attached Kaggle inputs (how deep Kaggle mounts them varies:
    ``/kaggle/input/<slug>/results`` or ``/kaggle/input/notebooks/<user>/<slug>/results``).

    The name is checked before the depth limit, so a ``results`` folder at exactly ``max_depth`` is found.
    If nothing is found under an existing input root, the top of the tree is printed so the mount layout
    shows up in the notebook log.
    """
    out = []
    if not os.path.isdir(root):
        return out
    base = root.rstrip(os.sep).count(os.sep)
    for d, subdirs, _ in os.walk(root):
        if os.path.basename(d) == "results":
            out.append(d)
            subdirs[:] = []
            continue
        if d.count(os.sep) - base >= max_depth:
            subdirs[:] = []
    if not out:
        print(f"find_input_results: no 'results' folder under {root}; layout:")
        for d, subdirs, files in os.walk(root):
            depth = d.count(os.sep) - base
            print("  " * depth + (os.path.basename(d) or d) + "/", f"({len(files)} files)")
            if depth >= 4:
                subdirs[:] = []
    return sorted(out)


def require_accelerator(kind: str) -> None:
    """Stop a notebook that is attached to the wrong kind of Kaggle machine.

    Kaggle counts GPU quota for every hour a GPU session is open, whether or not
    anything uses the GPU.  CPU notebooks therefore refuse to run on a GPU
    machine, and GPU notebooks refuse to run without one (they would take days).
    """
    import torch

    has_gpu = torch.cuda.is_available()
    if kind == "cpu" and has_gpu:
        raise SystemExit(
            "This notebook needs no GPU, but a GPU is attached and is using your weekly quota. "
            "Settings -> Accelerator -> None, then run again."
        )
    if kind == "gpu" and not has_gpu:
        raise SystemExit("This notebook needs a GPU. Settings -> Accelerator -> GPU T4 x2, then run again.")
    print("accelerator:", torch.cuda.get_device_name(0) if has_gpu else f"CPU only ({os.cpu_count()} cores)", "- OK for this notebook")


def torch_device():
    """cuda, else Apple mps (local smoke runs), else cpu.  ``DPO_DEVICE=cpu`` forces a device."""
    import torch

    forced = os.environ.get("DPO_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preferred_dtype():
    """bf16 where supported (A100/L4), else fp16 on GPU, fp32 on CPU.

    T4 (sm75) has no bf16.  Qwen2.5 in fp16 can overflow in rare cases; the
    0.5B model is small enough to run in fp32, which the configs select.
    """
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def resolve_dtype(name: str):
    import torch

    name = (name or "auto").lower()
    if name == "auto":
        return preferred_dtype()
    return {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[name]
