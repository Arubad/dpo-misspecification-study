"""Command-line entry point.  Every notebook is a thin wrapper around these commands.

  python -m src.run build    --config configs/cache_0p5b.yaml                 # E1 + E2, once
  python -m src.run epsilon  --config configs/epsilon_sweep_0p5b.yaml         # numerical epsilon per minority_mass
  python -m src.run train    --config configs/gamma_sweep_0p5b.yaml --cell gamma=0.3,beta=0.1,seed=0
  python -m src.run eval     --config configs/gamma_sweep_0p5b.yaml --cell gamma=0.3,beta=0.1,seed=0
  python -m src.run sweep    --config configs/gamma_sweep_0p5b.yaml [--minimum] [--skip-existing]   # train + eval every cell
  python -m src.run online   --config configs/online_two_timescale.yaml --cell seed=0
  python -m src.run analyze  [--results results]
  python -m src.run cache-report --config configs/cache_0p5b.yaml            # dial calibration report (HANDOFF.md step 3)
  python -m src.run log-sync [--results results]                              # rebuild EXPERIMENT_LOG.md entries from downloaded results
  python -m src.run tabular  [--out results/tabular]                          # CPU tabular testbed (HANDOFF.md §7)
  python -m src.run grad-diagnostic [--adapter auto]                           # Theorem A at a trained checkpoint (CPU)
  python -m src.run smoke                                                      # tiny CPU/GPU end-to-end check

  sweep also takes --shard i/n (run every n-th cell starting at i) to use both T4s of a Kaggle session.
  --seed-major orders cells seed by seed; --max-runs N trains at most N unfinished cells (12 h session limit);
  --slice a:b keeps cells a..b-1 of that order (parallel sessions).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .common.config import cell_name, config_hash, iter_cells, load_yaml, parse_cell, resolve, run_dir
from .common.explog import finish_entry, start_entry
from .common.kaggle_env import hf_cache_dir, import_previous_results, results_root


def _expected(cfg) -> str:
    c = cfg.get("_cell", {})
    e = cfg.get("expected", {})
    if isinstance(e, dict):
        for k, v in c.items():
            key = f"{k}={v}"
            if key in e:
                return e[key]
        return e.get("default", "")
    return str(e)


def cmd_build(args):
    from .prefgen.build import build_cache

    cfg = load_yaml(args.config)
    build_cache(cfg, force=args.force)


def cmd_epsilon(args):
    from .analysis.epsilon import epsilon_for_cell
    from .prefgen.build import load_cache

    cfg = load_yaml(args.config)
    responses = load_cache(cfg)
    masses = cfg.get("sweep", {}).get("minority_mass", [cfg["annotator"]["mixture"].get("minority_mass", 0.0)])
    masses = sorted(set([0.0] + [float(m) for m in masses]))  # m = 0 is the shared baseline; always report it
    out = {}
    for m in masses:
        a = resolve(cfg, {"minority_mass": m})["annotator"]
        out[str(m)] = epsilon_for_cell(responses, a, max_prompts=int(args.max_prompts))
        print(m, out[str(m)])
    # the flip-noise control is *approximately* BT-consistent; report its epsilon too
    if "control" in cfg:
        a = resolve(cfg, {"label_flip_eta": cfg["control"]["label_flip_eta"], "minority_mass": 0.0})["annotator"]
        out["control_eta"] = epsilon_for_cell(responses, a, max_prompts=int(args.max_prompts))
    path = os.path.join(results_root(), "cache", "epsilon_by_minority_mass.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)
    # epsilon for every distinct label distribution among the config's explicit cells (twin, K=3, eta control, ...),
    # keyed like the analysis keys runs (hypotheses.label_cell_key), for the severity analysis
    from .analysis.hypotheses import label_cell_key
    from .common.explog import run_factors

    by_cell = {}
    cells = list(cfg.get("cells", []) or []) + list(cfg.get("cells_minimum", []) or []) + [{"minority_mass": m} for m in masses]
    if "control" in cfg:
        cells.append({"label_flip_eta": cfg["control"]["label_flip_eta"], "minority_mass": 0.0})
    for c in cells:
        r = resolve(cfg, {k: v for k, v in c.items() if k not in ("seed", "beta")})
        k = label_cell_key(run_factors(r))
        if k not in by_cell:
            by_cell[k] = epsilon_for_cell(responses, r["annotator"], max_prompts=int(args.max_prompts))
            print(k, by_cell[k])
    path = os.path.join(results_root(), "cache", "epsilon_by_cell.json")
    with open(path, "w") as f:
        json.dump(by_cell, f, indent=2)
    print("wrote", path)
    # label-only predictions of each cell's DPO target (amendment 2026-12-04c): tilt and predicted r*-gain deficit
    from .analysis.target_geometry import target_geometry_for_cell

    geom = {}
    for c in cells:
        r = resolve(cfg, {k: v for k, v in c.items() if k not in ("seed", "beta")})
        k = label_cell_key(run_factors(r))
        if k not in geom:
            geom[k] = target_geometry_for_cell(responses, r["annotator"], max_prompts=int(args.max_prompts))
            print(k, geom[k])
    path = os.path.join(results_root(), "cache", "target_geometry_by_cell.json")
    with open(path, "w") as f:
        json.dump(geom, f, indent=2)
    print("wrote", path)


def _train_eval(cfg, do_train=True, do_eval=True, skip_existing=False):
    from .eval.evaluate import evaluate_cell
    from .train.trainer import train_cell

    d = run_dir(cfg)
    if skip_existing and os.path.exists(os.path.join(d, "metrics.json")):
        print("skip existing", d)
        return
    meta = start_entry(cfg, d, _expected(cfg))
    metrics = {}
    if do_train:
        metrics.update(train_cell(cfg))
    if do_eval:
        metrics.update(evaluate_cell(cfg))
    finish_entry(meta, metrics)
    return metrics


def cmd_train(args):
    cfg = resolve(load_yaml(args.config), parse_cell(args.cell))
    cfg["logging"]["output_dir"] = results_root(cfg["logging"].get("output_dir", "results"))
    _train_eval(cfg, do_train=True, do_eval=False)


def cmd_eval(args):
    cfg = resolve(load_yaml(args.config), parse_cell(args.cell))
    cfg["logging"]["output_dir"] = results_root(cfg["logging"].get("output_dir", "results"))
    _train_eval(cfg, do_train=False, do_eval=True)


def _num_eq(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-12
    except (TypeError, ValueError):
        return False


def cmd_sweep(args):
    base = load_yaml(args.config)
    cells = list(iter_cells(base, minimum=args.minimum))
    if getattr(args, "seed_major", False):
        # all cells at seed 0 first, then seed 1, ...: a budget cut drops seeds, never whole cells (amendment 2026-12-04f)
        cells = sorted(cells, key=lambda c: int(c.get("seed", base.get("train", {}).get("seed", 0))))
    if getattr(args, "defer", ""):
        # move cells matching any clause ("k=v,k=v;k=v") to the end, keeping order: a registered cut rule's cells run last
        clauses = [dict(kv.split("=") for kv in cl.split(",")) for cl in args.defer.split(";") if cl]
        seed0 = base.get("train", {}).get("seed", 0)
        val = lambda c, k: c.get(k, seed0 if k == "seed" else None)
        hit = lambda c: any(all(str(val(c, k)) == v or (val(c, k) is not None and _num_eq(val(c, k), v)) for k, v in cl.items()) for cl in clauses)
        cells = [c for c in cells if not hit(c)] + [c for c in cells if hit(c)]
    if getattr(args, "slice", ""):
        # a fixed slice of the ordered cell list, so sessions that run in parallel (and cannot see each other's
        # output) train disjoint runs: --slice 0:4 is the first four cells in seed-major order
        a, b = (int(x) if x else None for x in args.slice.split(":"))
        cells = cells[a:b]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        cells = cells[i::n]
    max_runs = int(getattr(args, "max_runs", 0) or 0)
    if max_runs:
        # cap the runs this session trains (Kaggle sessions stop at 12 h); finished runs do not count
        pending = []
        for cell in cells:
            cfg = resolve(base, cell)
            cfg["logging"]["output_dir"] = results_root(cfg["logging"].get("output_dir", "results"))
            if not os.path.exists(os.path.join(run_dir(cfg), "metrics.json")):
                pending.append(cell)
        cells = pending[:max_runs]
    print(f"{len(cells)} cells")
    for cell in cells:
        cfg = resolve(base, cell)
        cfg["logging"]["output_dir"] = results_root(cfg["logging"].get("output_dir", "results"))
        print(f"\n===== cell {cell_name(cell)}  hash {config_hash(cfg)} =====")
        _train_eval(cfg, skip_existing=args.skip_existing)


def cmd_online(args):
    from .eval.evaluate import evaluate_cell
    from .train.two_timescale import train_two_timescale

    cfg = resolve(load_yaml(args.config), parse_cell(args.cell))
    cfg["logging"]["output_dir"] = results_root(cfg["logging"].get("output_dir", "results"))
    d = run_dir(cfg)
    meta = start_entry(cfg, d, _expected(cfg))
    m = train_two_timescale(cfg)
    m.update(evaluate_cell(cfg))
    finish_entry(meta, m)


def cmd_analyze(args):
    from .analysis.figures import analyze

    analyze(args.results or results_root())


def cmd_cache_report(args):
    from .analysis.cache_report import cache_report

    cache_report(load_yaml(args.config), max_prompts=int(args.max_prompts))


def cmd_prepare_eval(args):
    """Generate and score the reference model's greedy eval answers once (before parallel sweep shards start)."""
    from .common.kaggle_env import resolve_dtype, torch_device
    from .eval.evaluate import reference_answers

    cfg = load_yaml(args.config)
    df = reference_answers(cfg, torch_device(), resolve_dtype(cfg["model"].get("dtype", "auto")))
    print(f"reference answers: {len(df)} prompts, mean length {df['n_tokens'].mean():.1f}, truncated {1 - df['finished'].mean():.3f}")


def cmd_log_sync(args):
    from .common.explog import sync_log_from_results

    print("added", sync_log_from_results(args.results or results_root()), "entries to EXPERIMENT_LOG.md")


def cmd_grad_diagnostic(args):
    """Theorem A check at a trained checkpoint (CPU is fine): mixture vs BT-twin gradients per loss."""
    import glob

    from .analysis.grad_diagnostic import run_diagnostic

    adapter = args.adapter
    if adapter == "auto":  # the first well-specified baseline seed found
        found = sorted(glob.glob(os.path.join(results_root(), "E_base_wellspecified", "*", "adapter")))
        if not found:
            raise SystemExit("no E_base_wellspecified adapter under " + results_root())
        adapter = found[0]
    eta = float(getattr(args, "eta", 0.0) or 0.0)
    out = os.path.join(results_root(), "diagnostics", f"grad_diagnostic_m{args.minority_mass}" + (f"_eta{eta:g}" if eta else "") + ".json")
    run_diagnostic(load_yaml(args.config), adapter, n_prompts=int(args.n_prompts), minority_mass=float(args.minority_mass), out_path=out, eta=eta)


def cmd_tabular(args):
    from .tabular.experiments import run_all

    run_all(args.out)


def cmd_smoke(args):
    """End-to-end on a tiny model and 24 prompts; proves the plumbing before spending GPU hours."""
    from .smoke import run_smoke

    run_smoke(model=args.model)


def main(argv=None):
    hf_cache_dir()
    import_previous_results()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build"); s.add_argument("--config", required=True); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_build)
    s = sub.add_parser("epsilon"); s.add_argument("--config", required=True); s.add_argument("--max-prompts", default=2000); s.set_defaults(fn=cmd_epsilon)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval), ("online", cmd_online)):
        s = sub.add_parser(name); s.add_argument("--config", required=True); s.add_argument("--cell", default=""); s.set_defaults(fn=fn)
    s = sub.add_parser("sweep"); s.add_argument("--config", required=True); s.add_argument("--minimum", action="store_true"); s.add_argument("--skip-existing", action="store_true"); s.add_argument("--shard", default=""); s.add_argument("--seed-major", action="store_true"); s.add_argument("--max-runs", type=int, default=0); s.add_argument("--defer", default=""); s.add_argument("--slice", default=""); s.set_defaults(fn=cmd_sweep)
    s = sub.add_parser("cache-report"); s.add_argument("--config", required=True); s.add_argument("--max-prompts", default=2000); s.set_defaults(fn=cmd_cache_report)
    s = sub.add_parser("prepare-eval"); s.add_argument("--config", required=True); s.set_defaults(fn=cmd_prepare_eval)
    s = sub.add_parser("log-sync"); s.add_argument("--results", default=None); s.set_defaults(fn=cmd_log_sync)
    s = sub.add_parser("grad-diagnostic"); s.add_argument("--config", default="configs/epsilon_sweep_0p5b.yaml"); s.add_argument("--adapter", default="auto"); s.add_argument("--n-prompts", default=100); s.add_argument("--minority-mass", default=0.5); s.add_argument("--eta", default=0.0); s.set_defaults(fn=cmd_grad_diagnostic)
    s = sub.add_parser("tabular"); s.add_argument("--out", default=os.path.join("results", "tabular")); s.set_defaults(fn=cmd_tabular)
    s = sub.add_parser("analyze"); s.add_argument("--results", default=None); s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("smoke"); s.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct"); s.set_defaults(fn=cmd_smoke)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
