# Pre-registration — DPO under Bradley–Terry misspecification

**Project:** `dpo-misspecification-study` (local working name: `dpo-misspecification-sa`)
**Author:** Arush Badhe
**Date frozen:** 2026-10-13
**Status:** Frozen before the first sweep. This file is not edited after the freezing commit; any change goes in the dated "Amendments" appendix at the bottom with a justification.

## 1. Problem statement

Measure how, and explain why, DPO's learned policy degrades when the preference data violate the Bradley–Terry assumption it encodes.

## 2. Research question

Under what kinds and magnitudes of preference misspecification does DPO's learned policy degrade, and is the degradation graceful (bias proportional to the misspecification level ε, as a projected-fixed-point analysis predicts) or catastrophic (reward hacking such as verbosity growth that compounds with training)?

## 3. Hypotheses and pre-specified numeric tests

### H1 — Length is absorbed into the implicit reward
Prediction: under p*(y_w ≻ y_l | x) = σ(r*(y_w) − r*(y_l) + γ(|y_w| − |y_l|)), DPO converges to π ∝ π_ref · exp((r* + γ|y|)/β); mean length rises monotonically in γ/β.

- **Confirmed if:** mean response length at γ = 0.3 exceeds γ = 0 by more than 25 % in at least 4 of 5 (γ-level × seed) comparisons, AND KL(π‖π_ref) rises more than 2× over the same range.
- **Refuted if:** the length change is under 5 %, OR length is non-monotone in γ (Spearman ρ < 0.6).

### H2 — Mixture misspecification degrades gracefully then breaks
Prediction: under p* = Σ_k w_k σ(r_k(y_w) − r_k(y_l)), DPO converges to the BT information projection; implicit-reward margins compress; win-rate loss grows ≈ linearly in ε = min_r E_x KL(p*(·|x) ‖ BT_r(·|x)) for small ε, then nonlinearly.

- **Confirmed if:** win-rate loss against the majority annotator is monotone in ε with a linear fit R² > 0.8 for ε ≤ 0.1, AND the implicit-reward margin IQR shrinks by more than 30 % at the largest ε.
- **Refuted if:** win-rate loss at the largest ε is within the 95 % CI of zero.

### H3 — The ICLR-2026 fix works
Prediction: the correction of Gopalan et al. (ICLR 2026) recovers most of the lost win-rate in the mixture setting at the cost of higher variance.

- **Confirmed if:** the fix recovers at least 50 % of the win-rate gap at the largest ε in at least 2 of 3 seeds.
- **Refuted if:** recovery is under 20 %, OR the fix loses more than 3 win-rate points at ε = 0.

### Secondary, pre-specified analyses (not pass/fail)
- Fit E‖θ_n − θ_T‖² ≈ C·a_n + b(ε) on the online two-timescale runs and report whether b(ε) is linear in ε (slope, R²).
- Spearman calibration of the implicit reward against the true reward r*, per ε level.
- Federated ablation: whether the server policy's win-rate against the majority annotator drops relative to centralised DPO on the same data.

## 4. Expected-to-fail control

BT-consistent label-flip noise η = 0.1 (labels flipped independently of x, y). This is well-specified noise and **must not** change mean length by more than 5 % or win-rate by more than the seed-to-seed 95 % CI. If it does, the harness is declared broken and no sweep result is reported until the control passes.

## 5. Models, data and fixed settings

| Item | Value |
|---|---|
| Primary model | Qwen2.5-0.5B-Instruct, LoRA rank 16 (alpha 32, dropout 0.05, q/k/v/o projections) |
| Replication model (full budget only) | Qwen2.5-1.5B-Instruct |
| Fallback if too slow | SmolLM-360M or Pythia-410M |
| Prompts | 10k fixed prompts from a public instruction set (5k in the minimum version); 500 held-out evaluation prompts (300 in the minimum version) |
| Pair sampling | 2 samples per prompt from the reference model, temperature 0.8, max 256 new tokens |
| Ground-truth reward r* | small public reward model (sentiment/helpfulness scorer) |
| γ levels | {0, 0.05, 0.1, 0.2, 0.3} |
| ε levels | 5 mixture weights with minority mass in {0, 0.1, 0.2, 0.35, 0.5}; K = 2 (K = 3 as ablation) |
| β | 0.1 unless swept over {0.05, 0.1, 0.5} |
| Epochs | 1 |
| Decoding at evaluation | greedy |
| Seeds | {0, 1, 2} in every cell (5 seeds added only if CIs overlap on the headline cell) |

## 6. Statistics

- Every reported number is a mean over the 3 seeds with a 95 % bootstrap CI (10,000 resamples).
- Win-rate comparisons are paired over the same 500 evaluation prompts.
- Monotonicity is tested with Spearman ρ over γ (or ε) levels pooled across seeds.
- Linear-fit R² for H2 uses the three smallest ε levels (ε ≤ 0.1 after numerical computation of ε).

## 7. What will be reported regardless of outcome

The negative-results section lists every hypothesis with its outcome (confirmed / refuted / under-powered) and the mechanistic explanation we now believe. Under-powered is used only when the pre-specified CI contains both the confirm and refute thresholds.

## 8. Amendments

Format: `YYYY-MM-DD — what changed — why — git commit`. All amendments below were made **before any experiment was run** (Week 0), following an independent review recorded in [`REVIEW.md`](REVIEW.md).

- 2026-10-18 — **H3 rewritten.** Old: "the ICLR-2026 fix recovers most of the lost win-rate in the mixture setting." New: "AuxDPO recovers ≥ 50 % of the gap in a policy-class-misspecification cell (rank-2 LoRA on q/v only, well-specified labels) in ≥ 2 of 3 seeds, **and** recovers < 20 % of the gap in the largest-ε mixture cell. Refuted if AuxDPO recovers > 50 % of the mixture gap or < 20 % of the policy-class gap." — Why: Gopalan et al. (ICLR 2026, arXiv 2510.20413) study misspecification of the *policy class* under BT-distributed labels; AuxDPO still fits a BT model to the labels, so under a length-biased or mixture annotator it learns the biased target. The old H3 was likely false by construction. The new H3 is a decomposition that separates the two kinds of misspecification. — commit: this one.
- 2026-10-18 — **Added independent variable: policy-class capacity** {full LoRA r16 on q/k/v/o; restricted LoRA r2 on q/v}. — Why: needed for the new H3. — commit: this one.
- 2026-10-18 — **Added dependent variable: likelihood displacement** (log-probability of y_w before vs after training). — Why: Razin et al. (ICLR 2025) show DPO can reduce the probability of preferred responses; we must rule this out as the cause of win-rate loss before attributing it to misspecification. — commit: this one.
- 2026-10-18 — **H1 reframed as a calibration check.** The test is unchanged; the text now says the γ/β-nats-per-token constant is a closed-form corollary of DPO's optimum and that with LoRA and one epoch only the slope and monotonicity are tested. — Why: R-DPO (Park et al. 2024) and CoDPO (NeurIPS 2026) already establish length exploitation; the contribution is the calibration against a known γ, not the existence of the effect. — commit: this one.
- 2026-10-18 — **Dropped the federated-preference ablation** (secondary analysis 3). — Why: Distributed DPO (arXiv 2605.20696) and FedPDPO (arXiv 2603.19741) already cover federated DPO with heterogeneous users. — commit: this one.
- 2026-10-18 — **Online two-timescale variant demoted to stretch.** Kept only if it yields a testable prediction (bias floor vs step-size ratio b_n/a_n). — Why: no DPO-specific stochastic-approximation analysis was found in search, which makes it interesting, but it is the most expensive and least certain arm. — commit: this one.
- 2026-10-18 — **dtype changed from bfloat16 to float32** for the 0.5B model. — Why: T4 has no bf16 and Qwen2.5 in fp16 can produce NaNs; the 0.5B model fits in fp32. — commit: this one.
- 2026-10-18 — **Per-run GPU-hour estimate raised from 0.4 h to 0.8 h** and evaluation budget from 3 h to 12 h. — Why: review back-of-envelope (≈ 6M tokens through policy forward+backward plus reference forward, plus TRL overhead) and the cost of generation + reward scoring per checkpoint. — commit: this one.
- 2026-10-18 — **Algorithm name `dpo_fix_iclr2026` renamed `auxdpo`.** — Why: the fix has a name. — commit: this one.
- 2026-10-20 — **Responses per prompt raised from 2 to K = 4; all 6 pairs per prompt labelled, 3 used for training (`pairs_per_prompt`).** — Why: with only two responses per prompt *every* pairwise probability is representable by some Bradley–Terry reward, so the misspecification distance ε would be identically zero and H2 untestable. With K ≥ 3 the BT projection is a real constraint; ε is computed per prompt by convex minimisation (`src/analysis/epsilon.py`, unit-tested: ε = 0 for any single annotator at any γ, ε > 0 and increasing in minority mass for the mixture). Generation cost of E1 doubles. — commit: code drop.
- 2026-10-20 — **Second annotator axis fixed as sentiment (SST-2 log-odds), z-scored; r_2 = s·(z(r*) + λ·z(f)).** — Why: the pre-registration said "formality versus brevity" without defining it; sentiment is cheap, independent of helpfulness, and gives a known axis that no single BT reward can absorb across prompts. — commit: code drop.
- 2026-10-20 — **The flip-noise control is reported with its own ε.** — Why: η-flips map p to η + (1−2η)p, which is only approximately inside the BT family for K ≥ 3 (unit test: its ε is far below the mixture's). The control's job is unchanged: it must not move length or win-rate. — commit: code drop.
- 2026-10-20 — **Length-normalised baseline implemented as R-DPO (Park et al. 2024, α = 0.005).** — Why: it is the published length regulariser; "length-normalised DPO" was unspecified. — commit: code drop.
- 2026-10-20 — **Training uses our own minimal DPO trainer, not TRL.** — Why: AuxDPO, R-DPO, the restricted-capacity cell and the online variant need the loss and parameter set under our control; TRL internals change between versions. — commit: code drop.
- 2026-12-02 — **Implicit-reward margin (H2 margin-compression test) is oriented by r\*, not by the cell's sampled label.** The IQR is taken over all pairs of 150 held-out prompts × K = 4 cached responses (900 pairs), with each margin signed by the majority reward's ordering. The old label-oriented value is still reported as `margin_iqr_label`. — Why: the held-out pair set is identical across cells, but the label-oriented sign flips wherever the cell's noisy annotator flips, so the old metric changed with label noise even for identical implicit rewards; it measured the labels, not the model (HANDOFF.md S2). Made before any run. — commit: 68e71bf.
- 2026-12-02 — **Calibration ρ is the mean within-prompt Spearman** (implicit reward vs r\* over each prompt's K responses); the pooled and length-partialled versions are reported alongside. — Why: the implicit reward is identified only up to a per-prompt constant, so a pooled Spearman is dominated by between-prompt offsets and length (S3). Secondary analysis, not pass/fail. — commit: 68e71bf.
- 2026-12-02 — **KL to reference uses 4 pure samples per prompt** (temperature 1, top-p 1, top-k off, no repetition penalty); it was 1 sample drawn with the model's inherited top-k 20 / repetition penalty 1.1. The H1 KL ratio is NaN (never passes) when the baseline KL is not positive, and is reported with a paired CI. — Why: S7 and B4. — commit: 68e71bf.
- 2026-12-02 — **Code fixes, no protocol change** (logged here for completeness): all generation uses explicit decoding, overriding Qwen2.5's shipped `repetition_penalty=1.1`, `top_k=20`, `temperature=0.7`, `top_p=0.8` (B4); responses cut off at `max_new_tokens` are scored without an appended EOS (S1); win-rate comparisons use the paired bootstrap over held-out prompts, clustered over seeds, as §6 already specifies (S4); a policy-class or mixture cell without a significant gap is reported as "cell invalid", not "refuted" (S6); ε now includes the label noise of the cell it describes (the control's ε was silently computed without its noise). AuxDPO is implemented as the paper's per-batch null-space penalty with its constants (λ_null 1.0, λ_amp 0.01, |δ| ≤ 1, separate lr 5e-3); the previous L2 version moved δ by < 0.01 logits per epoch and is kept as `auxdpo_variant: l2` for ablation only (B3). — commit: 68e71bf.
- 2026-12-02 — **Operational: one shared well-specified baseline** (`configs/positive_control.yaml`, experiment `E_base_wellspecified`) replaces the identical γ = 0 / m = 0 / dpo-full-m = 0 cells previously trained separately in E3, E4 and E5. E3 re-runs one seed of it as a determinism check. E5 trains only the cells H3 uses. The minimum version drops from 45 to 31 runs with the same comparisons. Labels are provably identical across these configs (unit test `test_baseline_labels_identical_across_configs`). — commit: 68e71bf.
- 2026-12-02 — **Pending owner decision, NOT applied:** (1) recalibrate γ levels and `reward_scale` / `axis_weight` from the cache report (B5, B6); (2) add BT-twin cells to E4 as a secondary analysis (code exists behind `bt_twin`); (3) which reading of H1's "4 of 5 (γ-level × seed) comparisons" governs (both are reported); (4) keep or drop E6. See HANDOFF.md §8.
- 2026-12-04 — **[delegated] Owner decisions taken under the owner's overnight delegation (PROGRESS.md), all before any LLM training run.** (1) **E4 gains three label cells**, 3 seeds each, DPO, full capacity: the BT twin of the m = 0.5 mixture, m = 0.8, and the symmetric three-annotator mixture (r\*, r\* ± λf; weights 1 − m, m/2, m/2) at m = 0.5. H2's pre-registered test still uses only the two-annotator mixtures; the new cells enter a secondary **severity analysis** (`hypotheses.severity_table`): per label cell, ε, paired win-rate and r\* loss against the shared baseline, implied sentiment tilt, rank accuracy, and the rank correlation of loss with ε and with |tilt| across cells. (2) **Theory predictions registered before running:** `paper/notes/theory.md` section "Predictions for the LLM runs" at commit f7913fe (E0.1–E0.5, E3.1–E3.6, E4.1–E4.9, E5.1–E5.4) is the registered set of quantitative predictions; each states what falsifies it. These are not pass/fail criteria for H1–H3, which are unchanged; they are reported alongside them, hit or miss. (3) **H1 reading:** the code reading (per seed at γ = 0.3, all seeds) governs; the all-levels reading is reported. (4) **E6 dropped from the LLM study**; its question moves to the tabular testbed. (5) **Model stays Qwen2.5-0.5B-Instruct**; `reward_scale` 2 and `axis_weight` 1 unchanged (the theory predictions are computed at these values). (6) **H3 cells unchanged**; the theory predicts the policy-class clause fails (recovery under 5 % under uniform pair coverage, theory.md T4) and the mixture clause holds. The distorted-coverage cell (E5.4) is reported from the tabular testbed only: its predicted LLM effect (about one win-rate point) is below this design's resolution. — Why: HANDOFF.md §8 recommendations; the literature audit (`paper/notes/literature_audit.md`) shows the plain Borda identity is published, so the study's contribution moves to the loss-class characterisation (theory.md Thm A) and to the ε-versus-tilt contrast these cells test. — commit: this entry's commit.
- 2026-12-04b — **[delegated] E3 grid recalibrated from the pilot cache; E3.1 recorded as falsified on the pilot; tie-aware length law registered.** Before the full cache report and before any E3 run. (1) The 150-prompt pilot cache (CPU, same decoding as the real cache; nothing trained) shows 29 % of within-prompt pairs tie in length because both responses hit max_new_tokens = 256, which caps P(label = longer) at 1 − π₀/2 = 0.85. Registered prediction E3.1 (Gaussian length law) misses by up to 0.17 and is falsified on the pilot; it is reported as such, along with its value on the full cache. (2) New predictions E3.1′ (tie-aware law, theory.md T3.4, ±0.01 on the full cache), E3.7 (π₀ transfers: 0.29 ± 0.04) and E3.8 (trained length gain ordered like the label shift; gain ratio at γ = 0.3 vs 0.1 below 1.6, falsified above 2). E3.4 is untested on the minimum grid. (3) **E3 `cells_minimum` becomes γ ∈ {0.02, 0.1, 0.3} × 3 seeds plus the γ = 0 seed-0 determinism run (10 runs; was 7).** γ = 0.1 and 0.3 are kept as pre-registered, so H1's test is unchanged; γ = 0.02 (P(longer) 0.61 on the pilot, mid-transition) is added so the curve has a point below saturation. If GPU time runs short, seeds 1–2 of γ = 0.02 are dropped first, logged here before the cut. — Why: HANDOFF.md B6 (pre-registered levels saturate); the pilot says the saturation is set by the generation cap, not by Gaussian tails. — commit: this entry's commit.
- 2026-12-04c — **[delegated] Label-only target geometry added to the ε step and the severity analysis; predictions E4.10–E4.11 registered.** Before the full cache report and before any training. `python -m src.run epsilon` also writes `cache/target_geometry_by_cell.json` (`src/analysis/target_geometry.py`): per label cell, the tilt of DPO's target at the reference (Borda vector) and at the optimum (BT projection), and the predicted near-reference r\*-gain deficit 1 − cos(target, r\*) relative to the baseline. `severity_table` reports these per cell and the rank correlations of measured loss with the predicted deficit, next to those with ε and |tilt|. On the pilot cache the predicted deficit and ε are rank-correlated −0.56 across the six severity cells, so the analysis can tell the two apart. Registered: E4.10 (loss follows the predicted deficit, not ε) and E4.11 (measured tilt within ±0.10 of the cache's Borda tilt); E4.9's tilt clause is expected to fail at the cache's ρ = 0.16 (theory.md, "Label-only target geometry"). Secondary analysis; H1–H3 unchanged. — commit: this entry's commit.
- 2026-12-04d — **[delegated] After an internal review (a separate model instance asked to critique novelty, the mathematics and the risks; summary in PROGRESS.md), before any training.** (1) **E4 gains one cell, m = 1** (every label from r\* + λf, λ = 1; a single BT annotator, so ε = 0 exactly), 3 seeds, run last. It has the largest predicted target shift in the design (pilot deficit 0.19) at zero ε. Severity analysis only. (2) **H2 is computed on the pre-registered mass range m ∈ (0, 0.5] only** (`H2_MAX_MASS`). The 2026-12-04 amendment already placed m = 0.8 in the severity analysis, but the H2 code would have included it; it now does not, and m = 1 never enters H2. (3) **Equivalence margins for mixture vs twin (E4.1), replacing "inside the 95 % CI":** win-rate ±0.02, per-prompt r\*-delta ±0.05, implied tilt ±0.05. "Equivalent" only if the paired 95 % CI lies inside the margin; otherwise "inconclusive" or "different" (`twin_comparison`'s `tost_*` fields). (4) **Power of E4.10** (`theory_checks/check_power_e410.py`): because ε and the predicted deficit are anti-ordered across the seven cells, P[Spearman(loss, deficit) > Spearman(loss, ε)] is above 0.94 for per-cell noise SE up to 0.08 in relative r\*-loss. Ordering claims between individual cells (m = 1 vs m = 0.5) need SE ≤ 0.02. (5) **Wording rule for the paper:** "target shift" for what a cell asks the policy to learn; "damage" only for cells whose loss CI excludes zero. The primary readouts for the theory are the noise-free ones: the all-6-pair gradient diagnostic (L1) and implied tilt against the label-only target tilt (E4.11). Win-rate effects are reported with their CIs. (6) Theorem A is restated (theory.md, "Restatement"): universal, class-specific (cycle condition) and analytic forms, plus the hinge exception. Its likelihood special case is classical (Bühlmann & Huber 1963), and its local version overlaps GPO (Tang et al. 2024); `literature_audit.md` has an addendum. — commit: this entry's commit.
- 2026-12-04e — **Correction of a descriptive number, no protocol change.** Amendment 2026-12-04c quotes the pilot-cache rank correlation between ε and the predicted deficit as −0.56; the value computed from unrounded numbers is −0.66 over the six cells (−0.71 with m = 1). The registered predictions do not depend on it. — commit: this entry's commit.
