"""Kaggle plumbing: merging several notebook outputs, importing once, and the accelerator guard."""
import json
import os

import pytest

from src.common import kaggle_env


def _write(path, text="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def test_import_merges_several_inputs_once(tmp_path, monkeypatch):
    a, b, dst = tmp_path / "in" / "nb04" / "results", tmp_path / "in" / "nb06" / "results", tmp_path / "work" / "results"
    _write(str(a / "cache" / "responses.parquet"), "cache")
    _write(str(a / "E_base" / "h1" / "metrics.json"), json.dumps({"win_rate": 0.6}))
    _write(str(b / "cache" / "responses.parquet"), "cache")
    _write(str(b / "E3" / "h2" / "metrics.json"), json.dumps({"win_rate": 0.55}))
    monkeypatch.setenv("RESULTS_ROOT", str(dst))
    found = kaggle_env.find_input_results(str(tmp_path / "in"))
    assert found == sorted([str(a), str(b)])
    monkeypatch.setenv("PREV_RESULTS", ",".join(found))
    assert kaggle_env.import_previous_results() == str(dst)
    assert (dst / "E_base" / "h1" / "metrics.json").exists() and (dst / "E3" / "h2" / "metrics.json").exists()
    # a second call (every src.run command makes one, including parallel shards) must not copy again
    _write(str(dst / "cache" / "responses.parquet"), "being read by a shard")
    kaggle_env.import_previous_results()
    assert (dst / "cache" / "responses.parquet").read_text() == "being read by a shard"


def test_finds_results_mounted_at_max_depth(tmp_path, capsys):
    # Kaggle mounts kernel outputs at /kaggle/input/notebooks/<user>/<slug>/results: depth 4 below the input root
    deep = tmp_path / "in" / "notebooks" / "user" / "dpo-misspec-02-build-cache" / "results"
    _write(str(deep / "cache" / "responses.parquet"), "cache")
    assert kaggle_env.find_input_results(str(tmp_path / "in"), max_depth=4) == [str(deep)]
    # nothing named results: the layout is printed for the log
    empty = tmp_path / "in2" / "notebooks" / "user" / "slug"
    _write(str(empty / "other" / "f.txt"))
    assert kaggle_env.find_input_results(str(tmp_path / "in2")) == []
    assert "layout" in capsys.readouterr().out


def test_no_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.delenv("PREV_RESULTS", raising=False)
    assert kaggle_env.import_previous_results() is None
    assert kaggle_env.find_input_results(str(tmp_path / "missing")) == []


def test_accelerator_guard(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Tesla T4")
    with pytest.raises(SystemExit, match="Accelerator -> None"):
        kaggle_env.require_accelerator("cpu")
    kaggle_env.require_accelerator("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="needs a GPU"):
        kaggle_env.require_accelerator("gpu")
    kaggle_env.require_accelerator("cpu")
