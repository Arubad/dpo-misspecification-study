"""Generate the Kaggle notebooks in notebooks/ from one spec (run: python tools/make_notebooks.py).

Each notebook is tagged CPU or GPU.  Kaggle counts GPU quota for every hour a GPU
session is open, used or not, so only the steps that generate text or train run
on a GPU: the full cache build, the reference eval answers and the training
sweeps.  Everything else (smoke test, pilot cache, epsilon, cache report,
analysis, tabular testbed) runs in CPU sessions, which have no weekly quota.
The setup cell refuses to run on the wrong machine (``require_accelerator``).

Each notebook: clone the repo, install requirements, import earlier notebooks'
outputs (Add Input -> that notebook's output; the setup cell finds every
attached ``results/`` folder), run ``python -m src.run``, and leave ``results/``
in /kaggle/working as the notebook's output.

GPU notebooks: use "Save Version -> Save & Run All (Commit)".  A committed run
shuts the machine down when the last cell finishes; an interactive session
keeps counting quota until you stop it.
"""
from __future__ import annotations

import json
import os

REPO = "https://github.com/Arubad/dpo-misspecification-study.git"
NAME = "dpo-misspecification-study"


def setup(kind: str, results_dir: str = "results", import_inputs: bool = True) -> str:
    return f"""# --- setup ----------------------------------------------------------------------------
import os, subprocess, sys
WORK = '/kaggle/working' if os.path.exists('/kaggle/working') else os.getcwd()
os.chdir(WORK)
if not os.path.exists('{NAME}'):
    subprocess.run(['git', 'clone', '--depth', '1', '{REPO}'], check=True)
os.chdir('{NAME}')
sys.path.insert(0, os.getcwd())
from src.common.kaggle_env import require_accelerator, find_input_results
require_accelerator('{kind}')   # stops here if this session has the wrong accelerator
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
# Kaggle's image ships torchao 0.10; PEFT's LoRA setup rejects torchao < 0.16 whenever it is installed. Unused here.
subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)
os.environ['RESULTS_ROOT'] = os.path.join(WORK, '{results_dir}')
{"PREV = find_input_results()   # every attached earlier notebook output; or set the list by hand" if import_inputs else "PREV = []   # this notebook starts from nothing"}
print('importing:', PREV)
if PREV:
    os.environ['PREV_RESULTS'] = ','.join(PREV)
"""


def sweep2(config: str, extra: str = "--minimum --skip-existing") -> str:
    """Run a sweep as two shards, one per T4 (Kaggle quota counts session hours, not GPUs)."""
    return (
        "import subprocess\n"
        f"cmd = 'python -m src.run sweep --config {config} {extra} --shard {{i}}/2'\n"
        "procs = [subprocess.Popen(f'CUDA_VISIBLE_DEVICES={i} ' + cmd.format(i=i) + f' > shard{i}.log 2>&1', shell=True) for i in range(2)]\n"
        "codes = [p.wait() for p in procs]\n"
        "for i in range(2): print(open(f'shard{i}.log').read()[-3000:])\n"
        "assert codes == [0, 0], codes"
    )


# quick per-run table at the end of a GPU notebook (seconds of CPU; the formal tests run in the CPU analysis notebook)
RUN_TABLE = (
    "import glob, json, datetime as dt, pandas as pd\n"
    "def _mean(v): return v.get('mean') if isinstance(v, dict) else v\n"
    "rows = []\n"
    "for f in sorted(glob.glob(os.path.join(os.environ['RESULTS_ROOT'], '**', 'metrics.json'), recursive=True)):\n"
    "    m = json.load(open(f)); meta = m.get('_meta', {}); fac = meta.get('factors', {})\n"
    "    r = {'experiment': meta.get('experiment_id')} | {k: fac.get(k) for k in ('algorithm', 'capacity', 'gamma', 'minority_mass', 'label_flip_eta', 'seed')}\n"
    "    ci = m.get('win_rate_ci') or {}\n"
    "    r.update(win_rate=m.get('win_rate'), ci_lo=ci.get('lo'), ci_hi=ci.get('hi'), length=_mean(m.get('mean_length')), kl=_mean(m.get('kl_to_ref')), train_h=m.get('train_gpu_hours'))\n"
    "    if meta.get('started') and m.get('_finished'):\n"
    "        r['wall_h'] = (dt.datetime.fromisoformat(m['_finished']) - dt.datetime.fromisoformat(meta['started'])).total_seconds() / 3600\n"
    "    rows.append(r)\n"
    "print(pd.DataFrame(rows).round(3).to_string())"
)

INSPECT_CACHE = (
    "import pandas as pd, numpy as np\n"
    "df = pd.read_parquet(os.path.join(os.environ['RESULTS_ROOT'], 'cache', 'responses.parquet'))\n"
    "print(df.groupby('split').size()); print(df[['n_tokens','rstar_z','f_z','ref_logp']].describe()); print('truncated:', 1 - df['finished'].mean())\n"
    "# 20 labelled pairs and the r* histogram\n"
    "from src.train.pairs import build_pairs\n"
    "df['row_id'] = np.arange(len(df))\n"
    "pairs = build_pairs(df, {'reward_scale':2.0,'axis_weight':1.0,'gamma':0.0,'mixture':{'K':2,'minority_mass':0.3},'label_flip_eta':0.0}, seed=0)\n"
    "print(pairs[['prompt_text','chosen','rejected','p_exact','len_w','len_l']].head(20).to_string())\n"
    "import matplotlib.pyplot as plt; plt.hist(df['rstar_z'], bins=50); plt.title('r* (z-scored)'); plt.show()"
)

SHOW_REPORT = "import json; print(json.dumps(json.load(open(os.path.join(os.environ['RESULTS_ROOT'], 'cache', 'cache_report.json'))), indent=2)[:8000])"

# (file, accelerator, title, description, cells, options)
NOTEBOOKS = [
    ("00_smoke_test", "cpu", "Smoke test and unit tests",
     "Runs the 21 unit tests, then every code path (all cell types, AuxDPO, the hypothesis tests) on 16 prompts. Configs run the model in fp32, so the CPU run exercises the same code as a T4. **Run this first.** Nothing it produces is a result.",
     ["!python -m pip install -q pytest && python -m pytest -q tests", "!DPO_DEVICE=cpu python -m src.run smoke"], {"import_inputs": False}),
    ("01_pilot_cache", "cpu", "Pilot cache and dial calibration (HANDOFF.md step 3)",
     "Builds a 150-prompt cache with the real decoding settings and writes the cache report: within-prompt spreads, P(label = longer) per gamma, epsilon per minority mass. **Read it before the full build**: it decides whether the gamma / mixture levels need an amendment. Writes to `results_pilot/`, which no other notebook imports.",
     ["!DPO_DEVICE=cpu python -m src.run build --config configs/pilot_cache.yaml", "!python -m src.run cache-report --config configs/pilot_cache.yaml --max-prompts 150", SHOW_REPORT, INSPECT_CACHE],
     {"results_dir": "results_pilot", "import_inputs": False}),
    ("02_build_cache", "gpu", "E1 + E2: full response cache",
     "Samples K=4 responses per prompt from the reference model, scores r* and the sentiment axis, caches reference log-probs, then generates the reference model's eval answers. Only GPU work happens here; epsilon and the cache report run in the CPU notebook 03. About 2-3 T4-hours for 5k prompts. **Save this notebook's output; every later notebook imports it.**",
     ["!python -m src.run build --config configs/cache_0p5b.yaml", "!python -m src.run prepare-eval --config configs/cache_0p5b.yaml",
      "!ls -la $RESULTS_ROOT/cache && cat $RESULTS_ROOT/cache/responses_meta.json"], {"import_inputs": False}),
    ("03_epsilon_and_cache_report", "cpu", "Epsilon and the full cache report",
     "Attach notebook 02's output. Computes the numerical epsilon per minority mass and per label cell (twin, m = 0.8, K = 3, eta control), the label-only target geometry per cell (amendment 2026-12-04c), and the cache report on the full cache (including the tie-aware length law), and shows 20 labelled pairs. Output: `results/cache/epsilon_by_minority_mass.json`, `epsilon_by_cell.json`, `target_geometry_by_cell.json` and `cache_report.json`; attach this output (not 02's) to the training notebooks.",
     ["!python -m src.run epsilon --config configs/epsilon_sweep_0p5b.yaml", "!python -m src.run cache-report --config configs/cache_0p5b.yaml", SHOW_REPORT, INSPECT_CACHE], {}),
    ("04_positive_control", "gpu", "Positive control and shared baseline",
     "Attach notebook 03's output. Well-specified DPO, 3 seeds. Gate (checked in notebook 10): win-rate CI above 0.5 (aim >= 0.60) and r* gain above 0. If it fails, tune learning_rate / epochs **here only**, freeze them in every config and log an amendment. These runs are the baseline every hypothesis test reuses. The table at the end shows each run's wall-clock: use it to plan the rest of the GPU budget.",
     [sweep2("configs/positive_control.yaml", "--skip-existing"), RUN_TABLE], {}),
    ("05_E0_control_eta", "gpu", "E0: expected-to-fail control",
     "Attach notebook 04's output (it carries the cache and epsilon from 03 and the shared baseline runs).BT-consistent label flips at eta=0.1 must not change length or win-rate beyond tolerance (expect a small margin attenuation). If it fails, the harness is broken: fix it before running any sweep.",
     [sweep2("configs/control_eta.yaml", "--skip-existing"), RUN_TABLE], {}),
    ("06_E3_gamma_sweep", "gpu", "E3: gamma sweep (H1)",
     "Attach notebook 04's output (it carries the cache and epsilon from 03 and the shared baseline runs).Minimum version (amendment 2026-12-04b): gamma 0.02 / 0.1 / 0.3 x 3 seeds + one determinism re-run of the baseline (10 runs). The grid was set from the pilot cache report: P(label = longer) 0.61 / 0.74 / 0.79, ceiling 0.85 because 29 % of pairs tie at the 256-token cap.",
     [sweep2("configs/gamma_sweep_0p5b.yaml", "--minimum --skip-existing --seed-major --max-runs 2 --defer \"gamma=0.02,seed=1;gamma=0.02,seed=2\""), RUN_TABLE], {}),
    ("07_E4_epsilon_sweep", "gpu", "E4: epsilon sweep (H2)",
     "Attach notebook 04's output (the cache and the shared baseline runs) and, from the second session on, the private dataset `dpo-misspec-results-e4` holding every finished E4 run (Kaggle will not attach a notebook's own output; refresh the dataset after each session). "
     "Minimum version: 6 label cells (m = 0.2, 0.5, BT twin of 0.5, 0.8, K = 3 at 0.5, m = 1) x 3 seeds = 18 runs; m = 0 is the shared baseline. "
     "About 2.6 h per run. One session trains at most 2 runs per T4 (4 runs in about 5.3 h), so a session killed by the quota or the 12 h cap loses at most about 5 GPU-hours. Seed by seed: "
     "all cells at seed 0 first, then seed 1, then seed 2 (amendment 2026-12-04f). Re-run with the previous output attached until all 18 exist. (The first session, 2026-12-04, ran 4 per T4.)",
     [sweep2("configs/epsilon_sweep_0p5b.yaml", "--minimum --skip-existing --seed-major --max-runs 2"), RUN_TABLE], {}),
    ("08_E5_auxdpo", "gpu", "E5: AuxDPO decomposition (H3)",
     "Attach notebook 04's output (it carries the cache and epsilon from 03 and the shared baseline runs).4 cells x 3 seeds: DPO and AuxDPO on the restricted policy, AuxDPO on the mixture and on the well-specified cell. The first AuxDPO run per seed and capacity computes the reference-gradient sketch (about half a training run); later cells reuse it. "
     "H3 cells were kept as registered (amendment 2026-12-04 (6), [delegated]). Seed by seed, at most 2 runs per T4 per session (about 7.5 h with the sketches); from the second session on, attach the private dataset `dpo-misspec-results-e5` holding the finished E5 runs.",
     [sweep2("configs/auxdpo_cells.yaml", "--minimum --skip-existing --seed-major --max-runs 2"), RUN_TABLE], {}),
    ("13_E5b_auxdpo_scaled", "gpu", "E5b (exploratory): AuxDPO with a rescaled null-space penalty, session A",
     "Exploratory, amendment 2026-12-21; not a test of H3. Attach notebook 04's output. AuxDPO `paper_scaled` (lambda_null / median ||g||^2) at offset lr 5e-2 (3 seeds) and 5e-3 (seed 0), "
     "restricted and full capacity, well-specified labels. This session trains seed 0 of all four cells (2 runs per T4, about 6 h); session B (13b) trains seeds 1-2 of the lr 5e-2 arm in parallel.",
     [sweep2("configs/auxdpo_scaled.yaml", "--skip-existing --seed-major --max-runs 2"), RUN_TABLE], {}),
    ("13b_E5b_auxdpo_scaled_s12", "gpu", "E5b (exploratory): AuxDPO with a rescaled null-space penalty, session B",
     "Exploratory, amendment 2026-12-21. Attach notebook 04's output. Same config as 13; `--defer seed=0` makes this session train seeds 1-2 of the lr 5e-2 arm (2 runs per T4) while 13 trains seed 0.",
     [sweep2("configs/auxdpo_scaled.yaml", "--skip-existing --seed-major --max-runs 2 --defer \"seed=0\""), RUN_TABLE], {}),
    ("09_E6_online_two_timescale", "gpu", "E6 (stretch): online two-timescale DPO",
     "Attach notebook 04's output. Only after milestone 4, and only if the owner keeps E6 (HANDOFF.md §6 recommends moving it to the tabular testbed). Produces `convergence_curve.csv` per cell.",
     ["!python -m src.run online --config configs/online_two_timescale.yaml --cell minority_mass=0.0,seed=0", "!python -m src.run online --config configs/online_two_timescale.yaml --cell minority_mass=0.3,seed=0", RUN_TABLE], {}),
    ("10_analysis_and_figures", "cpu", "Analysis and figures",
     "Attach notebook 03 and every training notebook's output. Collects every `metrics.json`, applies the pre-registered tests mechanically (gates first) and draws the figures into `results/figures/`. Download `results/` and run `python -m src.run log-sync` locally to fill EXPERIMENT_LOG.md.",
     ["!python -m src.run analyze", "import json; print(json.dumps(json.load(open(os.path.join(os.environ['RESULTS_ROOT'],'figures','hypothesis_report.json'))), indent=2)[:6000])",
      "from IPython.display import Image, display\nimport glob\nfor f in sorted(glob.glob(os.path.join(os.environ['RESULTS_ROOT'],'figures','*.png'))): display(Image(f))"], {}),
    ("12_loss_class_gradient_diagnostic", "cpu", "Loss-class gradient diagnostic (theory.md Theorem A, prediction L1)",
     "Attach notebook 04's output (it holds the trained baseline adapters). At the seed-0 baseline checkpoint, compares the exact gradients that the m = 0.5 mixture and its BT twin induce over all 6 pairs of 100 cached prompts, for the logistic (DPO), exponential and hinge losses. Registered prediction: the logistic difference is zero to float precision; the exponential ratio is about chi * E[d^2] / 6 (1e-4 to 4e-3); the hinge is zero while every margin is below 1. About 1-2 hours of CPU.",
     ["!DPO_DEVICE=cpu python -m src.run grad-diagnostic --n-prompts 100 --minority-mass 0.5", "!DPO_DEVICE=cpu python -m src.run grad-diagnostic --n-prompts 100 --minority-mass 0.8"], {}),
    ("11_tabular_testbed", "cpu", "Tabular testbed",
     "Exact population-level DPO on small worlds (HANDOFF.md §7, findings in `paper/notes/tabular_testbed.md`). About 10 minutes of CPU.",
     ["!python -m src.run tabular --out $RESULTS_ROOT/tabular", "import json; print(json.dumps(json.load(open(os.path.join(os.environ['RESULTS_ROOT'],'tabular','tabular_report.json'))), indent=1)[:6000])",
      "from IPython.display import Image, display\nimport glob\nfor f in sorted(glob.glob(os.path.join(os.environ['RESULTS_ROOT'],'tabular','*.png'))): display(Image(f))"], {"import_inputs": False}),
]

ACCEL_NOTE = {
    "cpu": "**Accelerator: None (CPU).** This notebook needs no GPU; the setup cell stops if one is attached, so no quota is spent. Internet: On.",
    "gpu": "**Accelerator: GPU T4 x2.** Internet: On. Run it with *Save Version -> Save & Run All (Commit)*: the machine shuts down when the last cell finishes, while an interactive session keeps using quota until you stop it.",
}

KAGGLE_META = {
    "cpu": {"accelerator": "none", "isGpuEnabled": False},
    "gpu": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True},
}


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "source": text, "outputs": [], "execution_count": None}


def build(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    keep = {f"{n[0]}.ipynb" for n in NOTEBOOKS}
    for old in os.listdir(outdir):
        if old.endswith(".ipynb") and old not in keep:
            os.remove(os.path.join(outdir, old))
            print("removed", old)
    for fname, kind, title, desc, cells, opts in NOTEBOOKS:
        results_dir = opts.get("results_dir", "results")
        nb_cells = [_md(f"# [{kind.upper()}] {title}\n\n{desc}\n\n{ACCEL_NOTE[kind]}  \nRepo: {REPO}. Results land in `/kaggle/working/{results_dir}`."),
                    _code(setup(kind, results_dir, opts.get("import_inputs", True)))]
        if opts.get("import_inputs", True):
            nb_cells.append(_code("# copy the attached outputs into RESULTS_ROOT (any src.run command also does this)\nfrom src.common.kaggle_env import import_previous_results\nprint(import_previous_results())"))
        nb_cells += [_code(c) for c in cells]
        nb_cells.append(_code("# results/ is this notebook's output: attach it as an input to the next notebook\n!du -sh $RESULTS_ROOT && ls $RESULTS_ROOT"))
        meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"},
                "kaggle": {**KAGGLE_META[kind], "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}}
        nb = {"cells": nb_cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
        with open(os.path.join(outdir, f"{fname}.ipynb"), "w") as f:
            json.dump(nb, f, indent=1)
        print("wrote", fname, f"[{kind}]")


if __name__ == "__main__":
    build(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks"))
