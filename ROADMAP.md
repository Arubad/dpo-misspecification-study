# Roadmap and progress tracker

Ten weeks, one project at a time, minimum-viable version first. Tick boxes as you go; GitHub renders the counts in the file view. Every GPU run also gets an entry in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

**Start date:** _fill in_ · **Target venue:** ICLR 2027 or NeurIPS 2027 workshop (4 pages); IndoML / CODS-COMAD as the Indian venue.

## Milestone 0 — Pre-registration v0.2 (done 2026-10-18)
- [x] Independent review ([`REVIEW.md`](REVIEW.md))
- [x] H3 rewritten; amendments logged in [`PREREGISTRATION.md`](PREREGISTRATION.md)
- [x] Scaffold committed (configs, requirements, src layout, log template)

## Milestone 1 — Weeks 1–2: reading and ownership (no GPU)
- [ ] Foundations block of [`READING.md`](READING.md) read, with a half-page note per paper in `paper/notes/`
- [ ] Project block of [`READING.md`](READING.md) read, same notes
- [ ] Derive the DPO population optimum and the γ/β-per-token prediction by hand (`paper/notes/derivation_h1.md`)
- [ ] Read Gopalan et al. Prop. 1, Prop. 3 and the AuxDPO definition; write one paragraph in your own words on why AuxDPO should not fix label misspecification
- [ ] Rewrite the three hypotheses in your own words in a new amendment (same tests; your wording)
- [ ] Semantic Scholar sweep for prior controlled synthetic-preference studies; record in `REVIEW.md` §6

## Milestone 2 — Weeks 3–4: harness and control
- [x] `src/prefgen`: prompts, K=4 sampling, r* scoring, sentiment axis, γ / mixture / η nuisance terms; one parquet cache (E1 + E2) — written 2026-10-20, not yet run on GPU
- [x] `src/train`: own DPO trainer on LoRA (dpo / rdpo / auxdpo / restricted capacity), fp32, checkpoints, config hash + commit tagging — written, not yet run on GPU
- [x] `src/eval`: win-rate vs r*, length, KL, margin IQR, calibration, likelihood displacement; paired bootstrap — written, not yet run on GPU
- [x] `src/analysis`: numerical ε (unit-tested), pre-registered tests, figures — written
- [x] Review fixes from `HANDOFF.md` (B1–B4, S1–S4, S6–S11) and 2026-12-02 amendments — done 2026-12-02, uncommitted pending owner review
- [x] Smoke test passes locally (Apple M4, mps) — every cell type, AuxDPO, the hypothesis tests
- [x] Tabular testbed (`src/tabular/`, `paper/notes/tabular_testbed.md`)
- [ ] `notebooks/00_smoke_test` passes on a Kaggle CPU session (unit tests + every code path, 16 prompts)
- [ ] `notebooks/01_pilot_cache` (CPU): 150-prompt cache report read; dial recalibration amendment decided by the owner (γ levels, reward_scale, axis_weight)
- [ ] `notebooks/02_build_cache` (GPU): full cache and reference eval answers built
- [ ] `notebooks/03_epsilon_and_cache_report` (CPU): ε table printed, 20 labelled pairs and the r* histogram shown, full cache report confirms the dials
- [ ] **Positive control passes** (`04_positive_control`): win-rate CI above 0.5; lr/epochs frozen; per-run wall-clock recorded for the GPU budget
- [ ] **Expected-to-fail control passes:** η = 0.1 cell shows no effect (logged)
- [ ] H3 amendment decided (recoverable-gap denominator or distorted-projection cell; power) before E5 runs
- [ ] Decide Qwen2.5-0.5B vs Qwen3-0.6B; log the decision

## Milestone 3 — Weeks 5–7: minimum-viable sweeps (~25 GPU-h)
- [ ] E3 γ sweep: 3 levels × β 0.1 × 3 seeds
- [ ] E4 ε sweep: 3 levels × 3 seeds; ε computed numerically
- [ ] E5 AuxDPO: policy-class cell + largest-ε cell × 3 seeds
- [ ] Length-vs-γ/β plot with CIs; KL plot
- [ ] Win-rate-vs-ε figure; margin-IQR table
- [ ] AuxDPO recovery table (two cells)
- [ ] Every run has a complete `EXPERIMENT_LOG.md` entry

## Milestone 4 — Weeks 8–10: analysis and write-up
- [ ] H1, H2, H3 each marked confirmed / refuted / under-powered against the pre-registered thresholds
- [ ] Negative-results section drafted
- [ ] 4-page workshop paper in `paper/`
- [ ] One-page summary for Aditya Gopalan (ε-scaling figure, calibration result, AuxDPO decomposition)
- [ ] `python -m src.reproduce --figure 1` works from cached results
- [ ] Decide whether the full version (E3 full grid, E8 1.5B replication, E6 stretch) is worth ~100 more GPU-hours

## Stretch (only after Milestone 4)
- [ ] E6 online two-timescale variant with a stated bias-floor prediction
- [ ] E8 1.5B replication of headline cells
- [ ] Length-normalised DPO baseline across all ε
