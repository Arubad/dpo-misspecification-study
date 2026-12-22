# Lab notebook

Running record of what was run, what came back and what was decided, newest entry last. Decisions that change the protocol are also logged as dated amendments in `PREREGISTRATION.md` §8 before the runs they affect. Kaggle kernels are private, under `arushb/dpo-misspec-*`.

## 2026-12-04 (night): the owner delegates the run

The owner asked for the study to be run end to end overnight: take the recommended steps in `HANDOFF.md` §8 (previously owner decisions), keep GPU sessions for generation and training only, aim for theory-backed conclusions with a small novel contribution that does not restate published work, keep reports, and commit often. Decisions taken under this delegation are marked **[delegated]** here and in the amendments, so the owner can review them.

**Kaggle, first runs (CPU sessions, no GPU quota):**
- `00_smoke_test` v1: 24/24 unit tests pass on Kaggle; cache build and ε work (single annotator ε ≈ 3e-17, mixture ε ≈ 4e-4). Training then crashed: the Kaggle image's `torchao` 0.10 is rejected by PEFT's LoRA dispatcher. Fixed in `5e5bfd5` (setup cell uninstalls torchao, which the project does not use); the HF model cache also moved to `/tmp` so it is no longer saved as notebook output. v2 running.
- `01_pilot_cache` (150 prompts, real decoding settings): running.

**Research agents started:** a literature novelty audit (`paper/notes/literature_audit.md`) and a theory write-up with proofs and LLM predictions (`paper/notes/theory.md`).

**Tooling:** `tools/kaggle_push.py` pushes a generated notebook as a committed run, takes the accelerator from the notebook's CPU/GPU tag, and attaches earlier notebooks' outputs as kernel sources.

### Research direction settled (about 01:00–02:00)

- **Literature audit** (`paper/notes/literature_audit.md`): the plain statement "DPO / BT reward learning sees labels only through Borda scores" is published (Siththaranjan et al. 2024; Procaccia et al. 2025; Shirali et al. 2025; classical win-count sufficiency; IPO's total preferences; HodgeRank). It is not claimed as new.
- **Theory** (`paper/notes/theory.md`, scripts in `paper/notes/theory_checks/`). New results, not found in the literature:
  - **Theorem A (loss class).** A pairwise loss sees non-BT structure iff its odd part f(x) − f(−x) is nonlinear on the attained margins, and a smooth loss sees it only at cubic order. DPO, IPO, cDPO, R-DPO and AuxDPO are blind to it; exponential, savage and sigmoid GPO losses, SimPO-type margins, and hinge losses past their margin are not.
  - **ε and damage come apart.** ε (distance from BT) cannot cause DPO's damage; the target tilt does. The η control and a symmetric 3-annotator mixture have ε at least as large as the m = 0.5 mixture but about a tenth of its loss; m = 0.8 has less ε and more loss.
  - **Closed forms** for the tilt, the length-saturation law P(longer wins), and the informative γ range.
  - **AuxDPO under uniform pair coverage** has almost nothing to recover: DPO's distortion is about 0.35 % of the policy-class gap.
- **Registered before any LLM run** (amendment 2026-12-04 [delegated]): theory predictions E0.1–E5.4 and L1; E4 gains the BT twin, m = 0.8 and K = 3 cells; a severity analysis (ε vs tilt per label cell); E6 dropped; the H1 code reading governs.
- **New code:** hinge and exp losses; per-cell ε (`epsilon_by_cell.json`); `severity_table`; H2/H3 restricted to two-annotator mixtures; `grad-diagnostic` (Theorem A at a trained checkpoint, CPU notebook 12). Local check with a perturbed LoRA: logistic difference exactly 0, exponential ratio 0.0059 against a predicted 0.0080.
- **Paper draft** being written by an agent (`paper/draft.md`): theory and tabular parts in full, LLM results as marked placeholders.

**Kaggle:** smoke v2 and the pilot are still running (CPU). The full cache build (GPU) is queued; it looks like Kaggle limits concurrent sessions, and the CLI cannot cancel a running kernel.

**01:42: smoke v2 passes on Kaggle (CPU).** 24/24 unit tests; cache, ε (single annotator 3e-17, mixture 4e-4), cache report; all 8 training cell types (DPO, mixture, η, γ, R-DPO, restricted DPO, AuxDPO restricted and mixture) train and evaluate; AuxDPO offsets move; `analyze` runs every test. The positive-control gate correctly reports FAILED after 12 steps on 16 prompts. CPU training cost about 4 s per pair on Kaggle's 4 cores.

## 2026-12-04, 02:47: pilot cache report

`01_pilot_cache` finished on Kaggle CPU (about 2 h 20 min for 150 prompts × 4 samples, generation plus reward scoring). Its report was produced by the older code, so the new report was re-run locally on the downloaded pilot cache (`results_pilot/cache/responses.parquet`, 600 responses).

- **Length:** mean 151 tokens, median 151, **33 % of responses cut off at 256 tokens**; within-prompt SD 48 tokens; SD of pair length differences 67.
- **Ties:** 29 % of within-prompt pairs have exactly equal length (84 % of them because both responses hit the cap). Labels on those pairs carry no length information whatever γ is, so **P(label = longer) can never exceed 1 − 0.29/2 = 0.85**.
- **Registered prediction E3.1 (Gaussian length law) fails on the pilot:** it over-predicts P(longer) by 0.03 at γ = 0.01 and 0.17 at γ = 0.3. A tie-aware version (theory.md T3.4, no fitted parameters) matches within 0.007 at every γ:

  | γ | 0 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 |
  |---|---|---|---|---|---|---|---|---|
  | measured P(longer) | 0.511 | 0.541 | 0.568 | 0.612 | 0.690 | 0.742 | 0.780 | 0.797 |
  | tie-aware law | 0.504 | 0.536 | 0.566 | 0.613 | 0.688 | 0.737 | 0.775 | 0.793 |
  | Gaussian law (E3.1) | 0.505 | 0.552 | 0.597 | 0.675 | 0.814 | 0.897 | 0.947 | 0.965 |

- **Label agreement with the majority annotator** falls from 0.72 (γ = 0) to 0.60 (γ = 0.3). Mixture cells barely change it (0.71 at m = 0.5), which is expected: the minority shares the majority's r\* term.
- **ε on the pilot** (per-prompt KL to BT): m = 0.1 → 4.0e-5, 0.2 → 1.2e-4, 0.35 → 2.4e-4, 0.5 → 3.4e-4, 0.8 → 2.8e-4; K = 3 at m = 0.5 → 8.9e-4; η = 0.1 control → 6.1e-4. As theory predicted (E0.5, E4), the control and the K = 3 mixture are further from BT than the m = 0.5 mixture, and m = 0.8 is closer to BT than m = 0.5. (Absolute ε here is about a tenth of the testbed values in theory.md E0.5, because the cached within-prompt reward spread is small: SD of z(r*) within prompt 0.56.)
- **Decision [delegated] (amendment 2026-12-04b):** E3 runs γ ∈ {0.02, 0.1, 0.3} × 3 seeds plus the γ = 0 determinism run. γ = 0.1 and 0.3 stay as pre-registered for H1; γ = 0.02 adds a point below saturation. New registered predictions E3.1′, E3.7, E3.8 (theory.md, end of E3).
- **Small theoretical note:** the length ceiling 1 − π₀/2 holds for any loss and any annotator that only uses length differences; how length-driven the labels can get is set by the decoding cap, not by γ. With the cap also applied at evaluation, H1's +25 % length threshold has limited headroom (mean 151, cap 256).

`02_build_cache` (GPU, full 5,000-prompt cache) started on Kaggle after the pilot finished.
- Pilot cache report (recomputed locally with the current code): `paper/notes/data/pilot_cache_report.json`.

## 2026-12-04, about 03:00: label-only predictions per cell

Because DPO sees labels only through the Borda vector (Thm A), what each label cell asks the policy to learn can be computed from the cache before training. New `src/analysis/target_geometry.py` (run by the ε step; unit-tested) and `paper/notes/theory_checks/check_cache_predictions.py`. On the pilot cache:

| cell | ε | target tilt | predicted r\*-gain deficit |
|---|---|---|---|
| η = 0.1 control | 6.1e-4 | −0.01 | 0.000 |
| K = 3, m = 0.5 | 8.9e-4 | −0.06 | 0.005 |
| m = 0.2 | 1.2e-4 | 0.14 | 0.009 |
| m = 0.5 | 3.4e-4 | 0.37 | 0.055 |
| m = 0.5 BT twin | 0 | 0.37 | 0.055 |
| m = 0.8 | 2.8e-4 | 0.63 | 0.130 |

ε and the predicted damage are rank-correlated −0.66 across these cells (−0.71 with the m = 1 cell added later; first reported as −0.56 from a hand calculation, corrected), so E4 can separate "distance from BT" from "target tilt" as the cause of damage. Registered as E4.10–E4.11 (amendment 2026-12-04c). One earlier prediction is expected to miss: E4.9 said the symmetric three-annotator mixture has tilt 0 ± 0.03, but with the cache's reward–sentiment correlation (0.16) its target tilt is −0.06.

**Testbed check of the mechanism (CPU, 30 s; `paper/notes/theory_checks/check_severity_tabular.py`).** In a tabular world matched to the pilot's statistics, the label-only predicted deficit 1 − cos(target, r\*) predicts each cell's relative r\*-gain loss in size, not just in order: m = 0.5 predicted 0.065, measured 0.067–0.074; m = 0.8 predicted 0.153, measured 0.150–0.158; across the six cells Spearman with the deficit is 0.94–1.0, with ε −0.54 to −0.71, in all three regimes (near the reference, at the optimum, and one epoch of sampled labels with an MLP policy). Written up in theory.md under "Label-only target geometry".

## 2026-12-04, about 03:20: internal review and the response (amendment 2026-12-04d)

A separate model instance (Fable) was asked to critique novelty, check Theorem A's mathematics, and name the biggest risk. Main points, and what was done about each:

| Review point | Response |
|---|---|
| Theorem A's likelihood case is classical (Bühlmann & Huber 1963), and its second-order version is implicit in GPO's Taylor analysis (Tang et al. 2024). Call it an organising result, not a "main new theorem" | Accepted. Status line rewritten; `literature_audit.md` addendum (web check: Huber 1963 says the row sum is not sufficient outside the BT form). What stays ours: non-likelihood surrogates, arbitrary policy classes, the cycle condition, cubic-order sensitivity, the catalogue |
| The headline "iff … on attained margins, for every class" mixes quantifiers; the hexagon hypothesis is unverified for LoRA | Restated as A-universal / A-class (cycle condition, P interior) / A-analytic (one open set of attained margins forces linearity for analytic losses) |
| The hinge is blind again on triangles whose margins are all past δ (g(a) + g(b) − g(a + b) = −δ) | Checked numerically; catalogue corrected |
| (A.1) is a heuristic | Labelled as such |
| Trained twin cells test Thm A only in expectation (80 % of prompts are trees under 3-of-6 subsampling) | Stated; the all-6-pair gradient diagnostic is the direct test |
| ε vs tilt: the idea follows from known Borda results; the test (Borda-matched twin, anti-ordered cells) is the paper's best asset | Agreed; strengthened by adding an ε = 0, maximum-shift cell (m = 1) |
| Biggest risk: every LLM effect lands inside noise, so "mixture = twin" is confirmed vacuously | Equivalence margins registered (TOST); E4.10 power simulated (robust because ε and the deficit are anti-ordered); noise-free readouts (gradient diagnostic, implied tilt) declared primary for the theory; "target shift" vs "damage" wording rule |
| The truncation-tie ceiling is trivial and a validity threat | Agreed: it goes in methods and limitations. 33 % of responses are scored on cut-off text |

E4 is now 18 runs (was 15). Tests: 30 pass.

**03:20–03:35: paper draft revised** (`paper/draft.md`, by a delegated agent; body 3,655 words, was 4,490). It now leads with the ε-versus-target-shift contrast, presents Theorem A as an organising result with prior art credited, applies the "target shift" / "damage" wording rule, moves the length material into methods and limitations (E3.1 reported as falsified), and adds the testbed severity table, the pilot-cache prediction table (with m = 1) and placeholders for E4.10, E4.11 and the TOST tests. All LLM numbers remain placeholders.

## 2026-12-04, 05:01–05:10: full cache built; registered cache predictions scored

**Notebook 02 (GPU, about 2 h 15 min) finished**: 5,000 train prompts × 4 responses, plus 300 eval prompts with reference answers. 61 % of responses finish before the 256-token cap (39 % are truncated). Within-prompt SD of z r\* 0.54, of z f 0.57, corr 0.11; corr(z r\*, length) 0.21.

**Notebooks 03 and 04 failed on their first attempt** (about 2 minutes each, about 2 GPU-minutes lost). Neither found its attached input (`importing: []`): Kaggle mounted notebook 02's output at `/kaggle/input/notebooks/<user>/<slug>/results`, depth 4, and `find_input_results` pruned at depth 4 *before* checking the folder name. Fixed in 31acbe3 (name checked first, depth 6, the input tree printed when nothing is found; a regression test fails on the old code). Both relaunched at about 05:05. Notebook 04 (positive control, GPU) was attached to 02 directly, because training reads nothing that 03 writes. 03's ε and geometry files are needed only by the analysis notebook (10). This takes 03 off the GPU critical path.

**Cache predictions, scored locally** (the same code as notebook 03, run on the downloaded cache; 03's own output will be checked against it):

| Prediction | Registered | Full cache | Verdict |
|---|---|---|---|
| E3.1 Gaussian length law | ±0.01 | errors up to 0.20 | **falsified** (again; already falsified on the pilot) |
| E3.1′ tie-aware law | ±0.01 at every γ (falsified above 0.02) | 7/10 within 0.01; 0.011–0.012 at γ ≤ 0.01; 0.008 / −0.002 / −0.005 at the run levels | **partly met, not falsified** |
| E3.7 π₀ transfers | 0.29 ± 0.04 | 0.364 | **falsified**. Truncation is a prompt property (P(second cut \| first cut) = 0.79), so π₀ is a prompt-mix statistic with SD 0.033 over 150-prompt subsets; the band was too tight |
| E0.5 ε(η) ≥ ½ ε(m = 0.5) | — | 5.5e-4 vs 6.1e-4 | holds |
| E4.2 tilt at m = 0.5 in [0.30, 0.55] | — | 0.414 (Borda target) | target inside the band |
| E4.8 ε magnitudes | 0.0007–0.0031 | 0.00009–0.0006 | magnitudes 5–8× too high (the cache's within-prompt reward spread is about half the testbed's); the falsifier (entropy identity) is unaffected |

**Label-only target geometry on the full cache** (`paper/notes/theory_checks/outputs/cache_predictions_full.json`): predicted r\*-gain deficits are η 0.000, K3 0.005, m0.2 0.013, m0.5 = twin 0.085, m0.8 0.197, m1 0.277. They are larger than on the pilot, because sentiment correlates less with r\* here. Spearman(ε, deficit) weakens to −0.26 over the six cells (−0.43 with m = 1). E4.10's power goes *up*, because the deficits are larger: P > 0.99 for noise SE ≤ 0.08 (`outputs/check_power_e410_full.txt`). The E4.11 tilt targets are now fixed at 0.15 / 0.41 / 0.41 / 0.72 / −0.03 / −0.01 / 0.95.

Nothing in the design changes. The E3 levels {0.02, 0.1, 0.3} still give P(longer) = 0.61 / 0.72 / 0.77, against a ceiling of 0.82.

**05:12: notebook 03 (CPU) finished.** Its cache report is identical to the local run. Its ε and target geometry use the first 2,000 train prompts, so they differ from the local 5,000-prompt numbers in the third decimal (m = 0.5 deficit 0.088 vs 0.085). They are archived in `paper/notes/data/nb03/` and are the official E4.11 targets; the rank correlations are unchanged. The testbed, re-matched to the full cache with m = 1 added, gives Spearman(loss, deficit) 0.93–0.96 and Spearman(loss, ε) −0.46 to −0.61, with the deficit within 10 % of the loss on tilted cells (draft Table 5 updated). Notebook 04 (positive control) is still training.

**05:05–05:14: consistency audit of the draft against theory.md** (a delegated read-only agent; it checked Theorem A's proofs, the catalogue's cubic ratios, Proposition 2, the ε bound and the tables by hand). Findings acted on:
- **Error in both theory.md T1.2 and the draft.** "The identity holds for all θ iff w ∝ v" is false for a single label distribution: zero divergence of w(P − Q) suffices, and for K = 4 there are positive weights not proportional to v that achieve it. It is true for every P; the proof is added in both places.
- **Hinge exception.** "Blind again past δ" needs a fixed ordering of the triangle. In general φ = δ[sgn(a+b) − sgn a − sgn b]; the proof now covers this.
- **Missing hypotheses restored:**
  - "Borda and optimum tilt within 0.03" holds at λ = 1, ρ = 0.
  - AuxDPO's natural-gradient form needs F ≻ 0 and connected coverage; it holds for the expected weights, not for 4 of the 20 realised subsets.
  - A-analytic needs θ ↦ h_θ to be C¹.
- **Wording:**
  - The deficit is now always defined relative to the baseline.
  - The novelty claim for "arbitrary classes" is softened, since that part is immediate.
  - "Within 10 %" is replaced by the true range (13 % near the reference, 30 % worst case, at m = 0.2).
- **Not yet done:** notation clashes (ρ, w and c each have two meanings).

## 2026-12-04, 10:10: positive control passed; E0 and E4 launched (amendment 2026-12-04f)

**Notebook 04 (GPU, 05:05–10:10) passed its gate** with no tuning:

| seed | win-rate vs reference (95 % CI) | r\* gain (95 % CI) | KL to ref | implied tilt f | train / wall h |
|---|---|---|---|---|---|
| 0 | 0.612 (0.558–0.665) | 0.235 (0.15–0.32) | 1.12 | 0.04 | 2.13 / 2.53 |
| 1 | 0.615 (0.560–0.668) | 0.239 (0.16–0.32) | 1.33 | 0.17 | 2.18 / 2.59 |
| 2 | 0.588 (0.535–0.640) | 0.239 (0.16–0.32) | 1.57 | 0.19 | 2.13 / 2.52 |

Mean length 151 against the reference's 150; 37 % of generations truncated; rank accuracy against the majority annotator on held-out pairs 0.58–0.60.

**Finding to watch.** The baseline learns a sentiment tilt of 0.13 on average although its labels contain none (Borda tilt −0.01). If this persists, E4.11 as registered fails in the same direction for every cell. It stays as registered; a baseline-subtracted comparison is declared as secondary before any E4 run (amendment 2026-12-04f (4)).

**Budget.** About 2.6 h per run means the remaining 43 runs need about 55 session-hours against roughly 30 h per week. Schedule (amendment 2026-12-04f): E0 + E4 now, with E4 seed-major and at most 8 runs per session; then the rest of E4, E3, and E5 (likely next quota week). If cut, E4 loses seeds, not cells. New `sweep --seed-major --max-runs` options, with tests (34 pass).

**10:15: running.** Notebook 07 (E4, GPU, session 1 of about 3: 8 runs, seed 0 of all six cells plus seed 1 of m = 0.2 and 0.5), notebook 05 (η control, GPU, 3 runs, about 5 h) and notebook 12 (gradient diagnostic, CPU) all started at about 10:12. Two GPU sessions run at once.

**10:15: E4.12 registered** before any E4 result (amendment 2026-12-04g; theory.md T2.7). If the policy learns a fixed, label-independent linear map of its Borda target, the implied tilt is a Möbius, nearly affine, function of the Borda tilt: tilt ≈ tilt₀ + κτ. tilt₀ explains the sentiment-free baseline's 0.13, and κ measures how easily sentiment is learned relative to r\*. In the testbed the affine fit has R² 0.998 (intercept 0.04, slope 0.95). The fit and its verdict are computed by `severity_table` (`e4_12_affine_tilt`).

**13:10: session size cut to about 5 h** (operational, not a protocol change). Asked whether progress survives running out of GPU access: a committed Kaggle run that is killed (12 h cap or quota exhaustion) may not save its output, so a long session risks all of its runs. From the next E4 session on, notebook 07 trains at most 2 runs per T4 (4 runs, about 5.3 h). The session started at 10:12 keeps its 4 per T4 (8 runs, about 10.5 h); the owner was asked to check the remaining weekly quota. These lessons are also in a personal skill, `kaggle-compute` (`~/.claude/skills/kaggle-compute/`), so future agents plan Kaggle work this way from the start.

**13:15: GPU quota nearly spent; first E4 session to be stopped (owner agreed).** The owner reports 3 h 30 min of weekly GPU quota left. Two GPU sessions draw on it at once, so it would run out around 15:00, before notebook 05 (η control, needs until about 15:40) or notebook 07 (E4 session 1, needs until about 21:00) finishes. A session cut off by quota may save nothing. Decision: stop notebook 07 on the website (no CLI cancel exists) and let 05 finish on its own (about 2.4 GPU-h). Expected loss: the E4 runs 07 has finished by now (probably seed 0 of m = 0.2 and m = 0.5, about 2 × 2.6 h of GPU) plus the run in progress. E4 restarts after the weekly quota resets, in ~5 h sessions (2 runs per T4). Lesson (now in the `kaggle-compute` skill): ask for the remaining quota before launching, and don't run two GPU sessions when the quota cannot cover both.

**14:04: notebook 07 stopped** (after about 3 h 50 min). The owner agreed to stopping it but could not be reached before the quota deadline, so it was stopped from the Kaggle website (Active Events → Stop Session); status is `CANCEL_REQUESTED`. Notebooks 05 (η control) and 12 (gradient diagnostic, CPU) keep running; 05 alone should finish around 15:40 within the remaining quota. Whether 07 saved any output will be checked once it has stopped; assume its finished E4 runs are lost.

**15:16: notebook 05 (η control) complete; 07's cancelled output was kept.**
- 05 finished at 15:16 with all three runs, inside the remaining quota (about 0.6 h left by the user's 13:13 figure).
- 07 (stopped at 14:04) ended `CANCEL_ACKNOWLEDGED`, and its output *was* saved: two finished E4 runs (m = 0.2 and m = 0.5, seed 0). One observation of a stopped session keeping `/kaggle/working`; not assumed in general.
- **E0 scored** (`paper/notes/theory_checks/score_e0.py`, output in `theory_checks/outputs/score_e0.txt`; run files archived in `paper/notes/data/runs/`):
  - E0.2 holds: win-rate −1.0 point, CI [−4.8, +3.2]; length −0.9 %.
  - E0.3 holds (r\* coefficient ratio 0.76, inside 0.52–1.0), below its "most likely 0.8–1.0".
  - E0.4 holds within CIs: implied γ +0.003, CI [−0.008, +0.013]; tilt −0.06, CI [−0.13, +0.01], every seed lower.
  - E0.5 held on the cache earlier. E0.1 (gradient check) is not run.
  - Label sanity: fraction of labels agreeing with the majority 0.645 vs 0.648 expected.
- **New: the η control moves the policy less.** r\* gain 0.76× and KL 0.62× the baseline's, against 0.80 and 0.64 for a linear response in the target. The registered direction law predicts no loss for this cell. Written up as theory.md T2.8 and registered forward as E4.13 (amendment 2026-12-04h) before any E4 metric was opened.

**15:40: first look at E4 (seed 0 of m = 0.2 and m = 0.5, from the stopped notebook 07), after E4.13 was committed.** Paired with baseline seed 0: KL ratio 0.99 / 1.13 (fixed-step prediction 0.98 / 1.07); implied tilt 0.165 / 0.392 (Borda 0.145 / 0.409, inside E4.11's band); relative r\*-loss +0.17 / −0.10 (direction law 0.013 / 0.088, fixed-step 0.023 / 0.058). Interim, one seed, two cells: nothing goes in the paper yet.
- **Power caveat, noted after registration.** One seed's relative r\*-loss has a paired per-prompt SE of about 0.11–0.14, and the η seeds alone range 0.18–0.35. The direction and fixed-step laws differ by at most 0.17 in a cell (m = 1), so E4.13(a) will be weak even with three seeds. The KL ratio is much less noisy (η seeds 0.54–0.66) and is the sharper test (E4.13(b)).
- **Quota:** about 0.6 GPU-h left this week by the 13:13 figure; nothing GPU runs until the reset. Next GPU session: notebook 07 with 04 and 07's own output attached (2 runs per T4), so the two finished E4 runs are skipped.

**16:05: T2.8 audited (Fable agent, adversarial brief).** Verdict: the derivation is a reasonable first-order heuristic; T2.8 overstated what E0 shows ("less signal, less movement" is firm; the linear law is only consistent). Its numbers checked here (train margin ratio 0.614, displacement 0.854). The 1 − 2η gradient attenuation follows from published flip-noise work (rDPO, arXiv 2403.00409), and the closest prior analysis is Im & Li, arXiv 2510.01458; the new part is the label-only fixed-budget predictions across misspecification types and the lengthen/shorten contrast. Acted on: T2.8 rewritten with caveats, conditions and citations; amendment 2026-12-04i adds reporting for E4.13 without changing its criteria; the trainer now logs pre-clip gradient norm and Adam m̂²/v̂ (test added; 36 tests pass). Still to do: the 2×2 Π predictor code, before the next E4 session; citations into the draft.

**16:20: L1 gradient diagnostic (notebook 12, CPU) scored.** Logistic mixture-vs-twin relative gradient difference 2.6e-9 / 2.2e-9 at m = 0.5 / 0.8 (registered < 1e-5: holds; Thm A to float precision). Exponential 1.6e-3 / 1.0e-3 (registered range 1e-4 to 4e-3: holds; the falsifier "at the logistic's level" is far from triggered). But the heuristic (A.1) is 5× low against the registered "within 2×": a miss, reported. Its χ-scaling (0.62 vs 0.57) and the sigmoid = ½ exponential ratio (0.48) hold. Hinge ≈ 0 (0.17 % of margins exceed 1). Data in `paper/notes/data/nb12/`; theory.md and draft Table 9 filled.

**19:20–20:30: prepared for the quota reset (owner: resets Sunday 2026-12-06).**
- E4.13 analysis coded (`hypotheses.e4_13_fixed_step`, wired into `analyze`; seed-paired with the baseline, which the smoke run showed matters: unpaired KL ratios were 0.83 / 0.94 against paired 0.99 / 1.13); the 2×2 Π predictor and the reporting additions of 2026-12-04i included. Scores against the committed registered values (`paper/notes/data/target_geometry_fixed_step.json`).
- Draft: new §3.5 (fixed training budget), related-work paragraph and five references (marked †), limitations updated.
- Notebook 06 (E3) capped at 2 runs per T4 with the registered cut cells last (`--defer`; amendment 2026-12-04j). 38 tests pass.
- **Plan from Sunday** (about 30 GPU-h; confirm the remaining quota first). Each GPU session ≈ 5.3 h and trains 4 runs.
  1. 07 (E4) session 2, sources 04 + 07: seed 0 of twin, m = 0.8, K = 3, m = 1. Check the log's `importing:` line within minutes; it must list 07's own results (the two finished runs). If not, stop the session.
  2. In parallel, 06 (E3) session 1, source 04: seed 0 of every γ and the determinism run.
  3. 07 sessions 3–4: seeds 1 and 2 (12 runs, 3 sessions).
  4. 06 session 2 if quota allows; E3's deferred cells and E5 (08) wait for the following week.
  Total for steps 1–3: about 26.5 GPU-h; 06 session 2 adds 5.3.

## 2026-12-07 (fresh weekly quota, about 30 GPU-h)
- 14:40 Pre-flight. A run takes about 2.6 GPU-h; a session trains 4 runs (2 per T4) in about 5.4 h, under the 12 h cap. E4's remaining 16 runs plus E3's 10 would need about 35 GPU-h, more than the quota. Priority goes to the primary experiment: **finish E4 at all 3 seeds (4 sessions) and run E3 at seed 0 (1 session)**, about 27 GPU-h with about 3 GPU-h held back as a margin. E3 seeds 1–2 (the registered cut cells last) and E5 go to next week. Traced the shard assignment: every session gives each T4 exactly 2 runs, so neither GPU waits idle. Worst case if a session dies at the last minute: 4 runs, about 5.4 GPU-h.
- 14:39 Pushed 07 v2 (E4 session 2) and 06 v1 (E3 session 1). Kaggle **rejected 07 as its own source** ("not valid kernel sources") and pushed anyway, so 07 v2 would have re-trained m = 0.2 and m = 0.5 at seed 0. Asked the owner to stop it during setup. Fix: the finished E4 runs (metrics, train summary, history) now sit in the private dataset `arushb/dpo-misspec-results-e4`, attached with `--datasets`. It is refreshed after each session. 06 queued behind 07.
- 15:07 Owner stopped 07 v2 (about 28 GPU-min spent). Pushed v3 with the dataset attached, but its log showed only 04 imported. Kaggle had unpacked `results.zip` into the dataset root, dropping the `results/` level that `find_input_results` looks for. The owner was asked to stop v3. Fixes: (1) the dataset was re-versioned with the files under `results/` (verified with `kaggle datasets files`); (2) `kaggle_push.py --expect-done E4_epsilon_sweep=N` inserts a cell right after setup that **fails the notebook within minutes** unless N finished runs are among the inputs, so a missing input can no longer silently re-train finished runs; (3) the push tool now raises if Kaggle rejected a source. The live log of a running kernel and the quota used are now readable through the API (scripts in the kaggle-compute skill).
- 15:27 Stopped 07 v3 myself (browser: View Active Events → … → Stop Session). Pushed v4 (dataset fixed, guard set to E4 = 2), but it and 06 v1 then sat QUEUED, apparently waiting for T4×2 capacity; queued time costs no quota. The owner stopped both at 15:41.
- 15:42 Relaunched the plan: **07 v5** (E4 session 2, sources 04 + dataset, guard E4 ≥ 2) and **06 v2** (E3 session 1, source 04, guard baseline ≥ 3). GPU used before launch: 0.76 h of 30.

## 2026-12-08
- Overnight: **06 v2 (E3 seed 0) and 07 v5 (E4 session 2) both COMPLETE**, one after the other (the account allows one GPU session at a time). 07's guard found the 2 attached runs, as it should. GPU used: 11.58 h of 30. Per-run wall time was 2.39–2.84 h; m = 0.8 and m = 1 are the slowest.
- 14:20 Dataset `dpo-misspec-results-e4` versioned with all 6 seed-0 E4 runs (6 metrics files verified). **07 v6 = E4 session 3** pushed (seed 1 of m = 0.2, twin, 0.5, 0.8; guard E4 ≥ 6). Budget: the three remaining E4 sessions take about 16.4 h, so the week ends at about 28.0 of 30 h.
- Archived the 10 new runs to `paper/notes/data/runs/` (E3 ×4, E4 ×4 new).
- **Determinism (S9) passes exactly**: the E3 γ = 0 seed-0 re-run reproduces baseline seed 0 bit for bit (win 0.612, length 151.900, KL 1.116).
- **E3 seed 0 (interim, 1 seed)**: mean length 152 → 183 → 214 → 216 at γ = 0 / 0.02 / 0.1 / 0.3 (it saturates, as the tie-aware label law with its 0.85 ceiling predicts); KL 1.1 → 4.7 → 10.9 → 11.9. H1's mechanical verdict is "confirmed" (length ratio 1.42 > 1.25, KL ratio 8.9). Caveat: win-rate against r* *rises* (0.612 → 0.637 → 0.683 → 0.640), so the r* reward model itself favours length. This was not predicted, and it needs a length-controlled reading before the paper says anything about "harm".
- **E4 seed 0, E4.13 (interim, 1 seed per cell, seed-paired with the baseline)**: the KL ratio predicted from labels alone (‖Kb‖² with isotropic K) against the observed ratio:

  | cell | KL obs | KL pred |
  |---|---|---|
  | m0.2 | 0.993 | 0.980 |
  | m0.5 | 1.126 | 1.066 |
  | twin | 1.111 | 1.066 |
  | K3 | 0.732 | 0.841 |
  | m0.8 | 1.274 | 1.290 |
  | m1 | 1.427 | 1.517 |

  Spearman = 1.0 over 6 cells, MAE ≈ 0.05. The mixture and its BT twin match (1.126 vs 1.111), as Theorem A says, and the symmetric K = 3 mixture *shortens* the target, as T2.8 predicted. E4.13(b) reads "met" (interim). E4.13(a) on r*-loss is uninformative at one seed: the zero null (MAE 0.13) beats both laws (fixed step 0.17, direction 0.24), as the power caveat expected.

## 2026-12-09

- 07 v6 (E4 session 3, seed 1 of m0.2, twin, m0.5, m0.8) COMPLETE at 22:25 IST 2026-12-08. The session was not open overnight, so session 4 was pushed only at 12:07 IST 2026-12-09 (~13.5 h of idle GPU slot; no quota lost).
- Quota before session 4: 17.09 / 30 GPU-h. Sessions 4 and 5 need ~11.1 h, leaving ~1.8 h margin before the Sat 05:30 IST reset.
- Dataset `dpo-misspec-results-e4` versioned with 10 E4 runs (seeds 0-1). Note: `kaggle datasets files` paginates at 20 files; use `--page-size 100` to count.
- Pushed 07 v7 (E4 session 4: seed 1 K3, m1; seed 2 m0.2, m0.5) with `--expect-done E4_epsilon_sweep=10`.
- Seed-1 runs archived to paper/notes/data/runs/E4_epsilon_sweep/.

### Interim E4 read, seeds 0-1 (seed-paired KL ratio to E_base)

| Cell | seed 0 | seed 1 | mean | predicted |
|---|---|---|---|---|
| m0.2 | 0.993 | 0.911 | 0.949 | 0.980 |
| m0.5 | 1.126 | 0.885 | 0.995 | 1.066 |
| BT twin of m0.5 | 1.111 | 0.882 | 0.986 | 1.066 |
| K3 | 0.732 | – | 0.732 | 0.841 |
| m0.8 | 1.274 | 1.114 | 1.187 | 1.290 |
| m1 | 1.427 | – | 1.427 | 1.517 |

- Seed-1 baseline KL is high (1.33 vs 1.12 for seed 0), so every seed-1 ratio is lower. Mean-cell Spearman is still 1.0, but the prediction now overshoots every cell (by 0.03-0.10), and within seed 1 m0.2 > m0.5 (0.911 vs 0.885, a reversal of the predicted order by a small margin).
- Theorem A check (mixture vs BT twin) is tight in both seeds: 1.126 vs 1.111, 0.885 vs 0.882.
- E4.13(a) (r* loss law) remains uninformative: zero-null MAE 0.10 beats fixed-step 0.14 and direction 0.21.

### 2026-12-09 evening

- 07 v7 (E4 session 4) COMPLETE 17:27 IST (5.2 GPU-h). Full-output download hung; re-downloading just the 4 new run folders worked in seconds.
- Dataset versioned to 14 runs; pushed 07 v8 (E4 session 5: seed 2 of twin, K3, m0.8, m1) at 18:32 IST; guard passed with 14 runs. Quota at push: 22.30 / 30 GPU-h; session 5 is ~5.8 h, ending the week near 28 h.
- Interim KL ratios (seed-paired) after 14 runs; mean over available seeds vs prediction:
  m0.2 0.966 (3 seeds) vs 0.980; m0.5 1.017 (3) vs 1.066; twin 0.997 (2) vs 1.066; K3 0.741 (2) vs 0.841; m0.8 1.194 (2) vs 1.290; m1 1.358 (2) vs 1.517.
  The order of cell means matches the prediction; K3 < 1 replicates (0.732, 0.750); m1 > m0.8 replicates in both seeds. The prediction still overshoots every cell (shrinkage-like), which the final write-up must report.

## 2026-12-19

- 07 v8 (E4 session 5: seed 2 of twin, K3, m0.8, m1) had finished (COMPLETE). K3 and twin seed 2 had been downloaded but not committed; m0.8 and m1 seed 2 were fetched now. **E4 is complete: 18 of 18 runs archived** in `paper/notes/data/runs/E4_epsilon_sweep/`.
- `analyze` over all archived runs (scratch results root; `cache/` from `paper/notes/data/nb03`). Gates: positive control passed, η control passed. H1 "confirmed" (E3 seed 0 only). E4.12 affine tilt: met.
- **E4.13 final (3 seeds per cell, seed-paired with E_base):**

  | cell | KL obs | KL pred | rel r*-loss | fixed-step | direction |
  |---|---|---|---|---|---|
  | m0.2 | 0.967 | 0.980 | 0.031 | 0.023 | 0.013 |
  | m0.5 | 1.013 | 1.066 | −0.001 | 0.058 | 0.088 |
  | BT twin of m0.5 | 1.027 | 1.066 | −0.014 | 0.058 | 0.088 |
  | K3 | 0.746 | 0.841 | 0.161 | 0.087 | 0.005 |
  | m0.8 | 1.197 | 1.290 | 0.021 | 0.094 | 0.202 |
  | m1 | 1.352 | 1.517 | −0.067 | 0.117 | 0.283 |

  - (b) **met**: Spearman 0.94 (interim was 1.0; m0.5 and the twin swap order by 0.014, inside noise). K3 < 1 and m1 > m0.8 hold. The label-only prediction lies above the observed ratio in every cell (obs − pred: −0.01, −0.05, −0.04, −0.10, −0.09, −0.17 in table order). This is not shrinkage toward 1: K3 and m0.2 land further below 1 than predicted. The write-up must report this downward offset.
  - Theorem A (mixture vs BT twin): KL 1.013 vs 1.027, r*-loss −0.001 vs −0.014.
  - (a) mechanically **met** (fixed-step MAE 0.078 beats direction 0.149; paired diff CI [−0.071, −0.012]). But the zero null (MAE 0.049) beats both laws, so the r*-loss reading must say that neither law beats "no loss". K3 is the only cell with a clear loss (0.161).
- Still open: E3 seeds 1–2 (deferred cells last), E5 (notebook 08), the H2 run with `epsilon_by_minority_mass.json`, and the paper write-up of E4.

### 2026-12-19 evening: use this week's GPU quota (owner request)

- Quota API at 18:25 IST: 0.00 GPU-h used this week, next reset 2026-12-26 00:00 UTC (05:30 IST). (The owner thought it resets tomorrow; the API says a week from now.)
- Remaining GPU work: E5 12 runs (never started), E3 seeds 1–2 6 runs, about 29 GPU-h in total. Order: E5 seed 0 → E3 seeds 1–2 at γ 0.1 / 0.3 → E5 seed 1 → E5 seed 2 → E3 γ = 0.02 seeds 1–2 (the registered cut cells).
- Notebook 08 now runs seed-major with at most 2 runs per T4 (`--minimum --skip-existing --seed-major --max-runs 2`). Its "do not run before the H3 decision" note is replaced: amendment 2026-12-04 (6) [delegated] kept the H3 cells.
- Dry run of the cell selection: 08 session 1 trains dpo/restricted and auxdpo/full/m0.5 on T4 0, auxdpo/restricted and auxdpo/full/m0 on T4 1 (seed 0). 06 session 2 trains γ 0.1 seeds 1–2 on T4 0 and γ 0.3 seeds 1–2 on T4 1.
- Cost estimate for E5: a DPO run is 2.4–2.8 h; each AuxDPO run whose sketch isn't cached adds about half a run, so 08 session 1 is about 7.5 h wall. Worst case if it dies at the end: 4 runs, about 7.5 GPU-h. The two full-capacity AuxDPO runs on separate T4s may both compute the seed-0 full sketch (duplicated work, not an error).
- New private dataset `arushb/dpo-misspec-results-e3` (E3 seed-0 runs, 4 run folders under `results/`; verified with `kaggle datasets files`).
- 18:27 IST pushed **08 v1** (E5 session 1; source 04; guard E_base ≥ 3) and **06 v3** (E3 session 2; source 04 + dataset e3; guard E3 ≥ 4, E_base ≥ 3). Both QUEUED at push.
- 18:47 IST 08 v1 RUNNING (about 20 min in the queue waiting for a T4×2 machine); guard passed (3 baseline runs and the cache imported from 04). 06 v3 stays QUEUED behind it (one GPU session per account). The shards log to files, so per-run progress is visible only when the session ends. Expected end about 02:30 IST 2026-12-20.

## 2026-12-20

- 00:55 IST **08 v1 (E5 seed 0) and 06 v3 (E3 seeds 1–2 at γ 0.1 / 0.3) both COMPLETE**, 4 of 4 runs each. They ran **in parallel**: the account allowed two GPU sessions this time (06 left the queue while 08 ran). GPU used 11.44 h of 30. AuxDPO wall time 2.7–3.4 h per run (sketch included), DPO restricted 2.35 h.
- Archived 8 runs (E3 ×4, E5 ×4). Dataset `dpo-misspec-results-e3` versioned to 8 runs; pushed **06 v4** (E3 session 3: γ = 0.02 seeds 1–2, guard E3 ≥ 8) at about 01:10 IST.
- Housekeeping: yesterday's dry run of the cell selection had created two empty run folders in the archive (`run_dir` makes the folder); removed. Harmless (guards and `--skip-existing` key on `metrics.json`).
- **H1, 3 seeds at γ = 0.1 / 0.3: confirmed.** Length ratio at γ = 0.3: 1.42 / 1.47 / 1.45 (all > 1.25); KL ratio 9.0 (CI 7.4–11.1); all-levels reading 6 of 7 comparisons > 1.25 (γ = 0.02 still has seed 0 only).
- **E5 seed 0 (interim):**
  - Policy-class gap significant (win-rate 0.097, CI 0.038–0.160), but restricted DPO barely leaves the reference (KL 0.033, win-rate 0.508). AuxDPO restricted gives the same policy (win 0.508, KL 0.032): **recovery 0.0**, as theory T4 predicted (< 5 %).
  - Mixture clause: **cell invalid**. DPO at m = 0.5 has no win-rate gap to the baseline (−0.024, CI −0.068 to +0.021), consistent with E4's three seeds (relative r*-loss −0.001), so more E5 seeds cannot make this clause testable.
  - AuxDPO costs nothing when well specified (+0.010, CI −0.030 to +0.051).
  - Diagnostic flagged in HANDOFF: median reference-gradient norm 324 (full) / 92 (restricted). The null-space penalty dominates the loss (final total 85 full / 8.0 restricted against DPO's 0.69). δ has |δ| mean 0.045 and max 0.168, **identical in all three AuxDPO cells**, so the offsets are set by the penalty terms, not by the labels. HANDOFF names a λ_null rescaling by 1/‖g‖² as an owner-approved amendment; not applied.
- E5 seeds 1–2 (about 12 GPU-h) held pending the owner's decision.
- Owner decision (about 08:45 IST): **run E5 seeds 1–2 as registered**; report the penalty-dominance diagnostic as a caveat. No amendment.
- 06 v4 (E3 γ = 0.02 seeds 1–2) COMPLETE; guard found 8 runs. **E3 is complete: 10 of 10 runs archived.** GPU used 14.32 h of 30.
- **H1 final (3 seeds): confirmed.** Length ratio at γ = 0.3: 1.42 / 1.47 / 1.45 (3 of 3 > 1.25); KL ratio 8.98 (CI 7.39–11.14); Spearman(γ, length) 0.97. All-levels reading: 6 of 9 comparisons > 1.25 (the three γ = 0.02 ratios are 1.18, 1.21, 1.23). The open caveat stands: win-rate against r* rises with γ (r* itself favours length), so "harm" needs the length-controlled reading.
- New private dataset `arushb/dpo-misspec-results-e5` (E5 seed 0, 4 runs).
- 08:55 IST pushed **08 v2** (E5 seed 1) and **08b v1** (E5 seed 2) in parallel; both RUNNING at once, both guards passed (E5 ≥ 4, E_base ≥ 3). 08b is a one-off copy of 08 (`notebooks/08b_E5_auxdpo_seed2.ipynb`, not generated by `make_notebooks.py`) whose sweep adds `--defer "seed=1"`, so it trains seed 2 while 08 trains seed 1 (dry-run checked). Budget: about 6.1 GPU-h each, so the week ends at about 26.5 of 30 h. Expected end about 15:00 IST.
- 16:18 IST **08 v2 (E5 seed 1) and 08b v1 (E5 seed 2) both COMPLETE**, 4 of 4 runs each. **E5 is complete: 12 of 12 runs archived.** With E3 (10), E4 (18), E0 (3) and the baseline (3), every registered GPU run of the minimum design now exists.
- **Quota surprise.** At 08:53 IST the API read 14.32 h used; at 16:18 IST it reads 2.96 h, still with `quotaRefreshTime` 2026-12-26T00:00Z. So the weekly window reset on Sunday 2026-12-20, as the owner said, and the API's refresh time is not reliable. About 27 GPU-h are free in the new week.
- **H3 final (3 seeds), registered verdict: "cell invalid: mixture cell shows no significant win-rate gap".**
  - Policy-class clause: gap significant (0.103, CI 0.045–0.161). AuxDPO recovery is **0.0 in all 3 seeds** (pooled CI −0.29 to 0.24). Restricted AuxDPO and restricted DPO reach the same win-rate seed by seed (0.508 / 0.497 / 0.500) and nearly the same KL (0.032–0.050 vs 0.033–0.051). Taken alone this clause meets the refutation condition (< 20 %), and it matches theory T4's prediction (< 5 % under uniform pair coverage).
  - Mixture clause untestable: DPO at m = 0.5 shows no win-rate gap to the baseline (−0.024, CI −0.068 to +0.021), as in E4.
  - Well-specified cost: 0.000 (CI −0.036 to +0.036). AuxDPO-full-m0 tracks the baseline seed by seed (win 0.615 / 0.615 / 0.585 vs 0.612 / 0.615 / 0.588; KL 1.12 / 1.31 / 1.59 vs 1.12 / 1.34 / 1.57).
  - **Caveat for the write-up:** in all 9 AuxDPO runs |δ| mean is 0.045 (max about 0.17) regardless of cell, and the null-space penalty dominates the training loss (final 85–108 full, 8–9 restricted, vs DPO 0.69). The offsets are set by the penalty terms and barely affect the policy, so as configured (the paper's constants) AuxDPO behaves as DPO here. Whether a λ_null rescaling by 1/‖g‖² changes this is untested (HANDOFF's suggested amendment; not run).
  - The restricted policy hardly trains (KL ≈ 0.04, win-rate ≈ 0.50, i.e. the reference). The "policy-class gap" is therefore mostly underfitting at lr 2e-5 with rank-2 LoRA. Worth stating when interpreting the clause.

## 2026-12-21: owner asked to "do it all" (H2, H1 length control, write-up, exploratory AuxDPO)

- **Why AuxDPO was inert (E5).** `paper/notes/theory_checks/check_auxdpo_offsets.py` simulates the offset optimiser alone and reproduces E5: with λ_null = 1 and median ‖g‖ 324 / 92 the offsets agree with the label direction on 53 % of pairs (chance), |δ| ≈ 0.03 and max ≈ 0.11 (E5: 0.045 / 0.17), penalty/DPO 184 / 15 (E5: about 123 / 12). Each offset is updated in about 1.5 pairs per epoch, and Adam's momentum then moves it a fixed distance in the penalty's direction. Rescaling λ_null by 1/median‖g‖² gives 94 % agreement but |δ_w − δ_l| only 0.08; offset lr 5e-2 brings it to 0.65.
- **E5b registered and launched** (amendment 2026-12-21, exploratory, predictions E5b.1–E5b.4 logged before any run). New variant `paper_scaled` (sketch divided by its median row norm), new diagnostics `aux_label_agree` / `aux_logit_abs_mean`, `auxdpo_lr` in the run factors, `test_h3` restricted to the registered AuxDPO, `e5b_auxdpo_scaled` report; 40 tests pass; local end-to-end run of the new variant on the 0.5B model (agreement 0.79 vs 0.58 for the paper variant). Notebooks 13 (seed 0, four cells) and 13b (seeds 1–2, lr 5e-2 arm) pushed at 23:43 IST, both RUNNING, guards passed. GPU used 2.96 h of this week's 30 before launch; about 13 h expected. (The generator deleted the one-off `08b` notebook; it is in commit 09ff182.)
- **H2: registered verdict "refuted"** (epsilon file fetched from notebook 03's output, now in `paper/notes/data/nb03/`): win-rate change at m = 0.5 +2.4 points, CI [−2.2, +7.0]; every ε ≤ 5.7e-4, so the "breaks" regime is never reached. The theory predicted this (E4.5).
- **H1 length-controlled reading (post hoc, `h1_length_controlled.py`).** The r* model's within-prompt length slope on the cache's reference samples is +0.004 z per token (−0.37 if cut off at 256). Raw r* gain over the baseline +0.10 / +0.24 / +0.20 z at γ = 0.02 / 0.1 / 0.3; slope-adjusted +0.03 / +0.09 / +0.03 (only γ = 0.1's CI excludes 0); length-matched subset (both answers capped, 103–115 prompts per seed) +0.05 / +0.02 / +0.00, all CIs include 0. Length contamination costs nothing measurable in content; 53–99 % of the apparent gain is length.
- **Every registered E3/E4/E5 prediction scored** (`score_llm.py` → `outputs/score_llm.txt`). Main points:
  - **E4.10 falsified**: Spearman(relative r*-loss, direction deficit) −0.77 vs (ε) +0.49 over the six cells. η and K = 3 (shortened targets) lose most; m = 1 (largest deficit) loses nothing.
  - E4.11 falsified as registered (2 cells above the band); baseline-subtracted secondary comparison 5 of 6 within.
  - E4.12 met (R² 0.98, κ 0.75). E4.13(a) met but beaten by the zero null; (b) met.
  - E4.2 holds; E4.4 on its boundary (1.001); E4.7 missed; E4.9's K = 3 clause falsified.
  - E3.2 falsified (implied γ ill-conditioned once coef_r* collapses); E3.6 and E3.8 met.
  - E5.1, E5.2 and E5.3 hold.
- **Draft rewritten** (`paper/draft.md`): every `[RESULT]` filled. Abstract, contributions and §5 are now built around what held (Theorem A twin + gradient, E4.12 tilt, E4.13(b) KL from labels) and the falsified direction law. New paragraphs "What E4 shows", "Is length harmful? (post hoc)" and "Caveats on E5"; limitations updated. One `[PENDING]` remains, for E5b.
- `EXPERIMENT_LOG.md` synced from the archive (`log-sync`): 46 run entries.
- An independent review of the draft's numbers and verdicts against the outputs is running.

## 2026-12-22: independent audit of the draft; H3 verdict corrected

- **H3's registered verdict is "refuted", not "cell invalid"; that was a code bug, now fixed.** The 2026-10-18 amendment refutes H3 if AuxDPO recovers "> 50 % of the mixture gap **or** < 20 % of the policy-class gap". S6 (2026-12-02) reports a *cell* without a gap as invalid; it does not suspend the other clause. `test_h3` returned "cell invalid" on the mixture cell before checking the policy-class clause. It now returns "refuted: policy-class recovery < 20 %; mixture cell invalid (no significant win-rate gap)" when the policy-class cell is valid and recovers < 20 % (pooled recovery 0.0, CI [−0.29, +0.24]; gap 10.3 points, CI [4.5, 16.1]). New test `test_h3_policy_class_refutes_even_when_mixture_cell_invalid`; 41 tests pass. The 2026-12-20 entry above ("registered verdict: cell invalid") is superseded. The caveat stands: the restricted gap is mostly underfitting (KL 0.03–0.05).
- **Draft corrected after an independent audit** (a subagent checked every number and verdict against score_llm.txt, score_e0.txt, h1_length_controlled.json, the analyze report, theory.md and PREREGISTRATION.md). I re-derived the new numbers before using them: Spearman(rel r*-loss, KL ratio) −0.89 over 7 cells; twin − mixture tilt t(2) CI [−0.046, +0.031]; E4.13 secondary readouts (direction law on gain/√KL MAE 0.082; 2×2-Π tilt errors ≤ 0.021, r*-loss MAE 0.072); H2 slope negative (Spearman −1 over m ∈ {0, 0.2, 0.5}).
  - Fixed numbers: "every ε below 0.001" (K = 3 is 1.1e-3); ½ε = 2.8e-4; r*-loss SE 0.10–0.15 (paired bootstrap), not 0.07; length share 64–84 % (estimator A only); penalty 120× full / 12× restricted; win-rate TOST CI twice the margin.
  - Verdict labels made strict: E4.4 falsified as registered (1.001 > 1, within noise); E4.5 missed, not falsified; E0.5 point value missed; E4.9 point estimates only; E3.1′ missed at 3 levels, not falsified.
  - Overclaims removed: "ε orders nothing" (it correlates +0.49, confounded with target size); "twin and mixture match" (only tilt is TOST-equivalent); "predicts KL" → "orders KL"; the m ≥ 0.5 "distance offsets direction" reading is now labelled post hoc in the text; amendments "precede any result they affect", not "any training run".
  - Previously unreported predictions added: E0.1 (not run), E0.3 IQR 0.83, E0.4, E4.8 (magnitudes 5–8× off; entropy identity holds), L3 (not cleanly tested: 0.17 % of margins > 1), E5.4 (tabular only), E3.5 (superseded), E4.10's K = 3 and η sub-clauses (reversed in point estimate).

## 2026-12-22: E5b complete (exploratory AuxDPO, rescaled penalty)

- Notebooks 13 v1 and 13b v1 finished at 07:13 IST (8 runs, about 2.0–2.1 GPU-h of training each; week total 15.5 GPU-h). The first output download stalled for 84 minutes; I restarted it per kernel in parallel and it finished in 4 minutes. Archived to `paper/notes/data/runs/E5b_auxdpo_scaled/`; `EXPERIMENT_LOG.md` synced.
- **Offsets work now.** Label agreement 0.947–0.951 in all 8 runs; |δ_w − δ_l| 0.13 (arm S, lr 5e-3) and 0.88–0.89 (arm SL, lr 5e-2); final total loss 0.66–0.91 (E5: 85–108 full).
- **Scored against amendment 2026-12-21:**
  - **E5b.1 met.**
  - **E5b.2 met:** SL recovery 1.6 % pooled, seeds 6.9 / −3.1 / 1.6 %, CI [−36 %, +29 %].
  - **E5b.3 KL clause met:** full-capacity KL ratio to the seed-paired baseline 0.876 / 0.871 / 0.912, all three below 1. **No-gain clause missed:** win-rate +0.8 points, CI [−2.7, +4.8], upper end above +3. **Not falsified.**
  - **E5b.4 met:** arm S restricted +1.0 point vs DPO; full KL ratio 0.988.
- Reading: E5's null was not an artefact of inert offsets. With working offsets AuxDPO absorbs part of the label signal at full capacity (about 10 % less KL for the same win-rate) and still recovers nothing in the rank-2 class. Draft updated; no `[PENDING]` left.
- **Official analysis (notebook 10, Kaggle CPU) done.** Input: private dataset `arushb/dpo-misspec-results-all`, built from the committed archive by `tools/build_analysis_input.py` (54 runs + notebook 03's cache, 471 KB). The guard confirmed all 54 runs. Verdicts are identical to the local run: positive control passed, η control passed, **H1 confirmed, H2 refuted, H3 refuted** (policy-class clause; mixture cell invalid); E4.12 R² 0.983; E4.13(b) Spearman 0.943; E5b KL ratios 0.876 / 0.871 / 0.912.
- **Figure 2 bug, fixed before archiving.** The m = 0.5 point mixed K = 2 and K = 3 seeds (0.625 instead of 0.629), because the K = 3 cell shares minority_mass 0.5 and `drop_duplicates` kept whichever came first. It now uses H2's two-annotator cells only. This affected the figure only; no verdict changed. New test, 42 pass. Notebook 10 re-run (v2); report and figures archived in `paper/figures/`.

## 2026-12-22 (afternoon): E7 prepared; LaTeX paper

- **E7 (matched KL), amendment 2026-12-22**, registered and committed (9798d33) before any run: five label cells × 4 seeds, each stopped when a Rao-Blackwellised KL clock reaches 0.5 nats. CPU check on the real model: the clock leaves the training trajectory unchanged (identical losses step by step), stops at the first check above target, and agrees with the evaluation KL within noise. 45 tests pass. Notebooks 14 (slice 0:4) and 14b (slice 4:8) ready.
- **Launch blocked by quota:** after re-login (`kaggle auth login --force`), the push of notebook 14 was refused: "Maximum weekly GPU quota of 30.00 hours reached", although the quota API reports 15.5 h used. Nothing started. E7 waits for the weekly reset (owner says Sunday; the API says 2026-12-26 00:00 UTC). Plan then: sessions of 4 runs (slices 0:4, 4:8, 8:12, then 12:16, 16:20), session A first with a live-log check of the clock's cost before pushing B.
- **LaTeX** version of the draft in `paper/latex/` (1bdddc0): 21 pages, compiles with tectonic, every decimal number of draft.md present. draft.md stays the source of truth.

## 2026-12-22 (evening): citation audit, arXiv package; paused until the GPU reset

- **Citation audit applied** (9c68c4d, d334653): all 37 references and cited theorem numbers checked against the papers; 18 entries corrected, R-DPO sign fixed (never used in a reported run). Report: `paper/notes/citation_audit_2026-12-22.md`.
- **arXiv package** (04023c5): `paper/arxiv/arxiv_submission.tar.gz` builds with pdflatex + bibtex (22 pages, 0 errors, 41 references). Form fields and checklist in `paper/arxiv/metadata.md`; regenerate with `tools/make_arxiv_package.py --tar`, check with `tools/arxiv_build_check.sh`. Test PDF: `paper/arxiv/check/main_pdflatex.pdf` (layout not yet checked by eye).
- **E0.1 holds** (notebook 15, Kaggle CPU, finished 16:17 IST; seed-0 baseline adapter, 100 prompts × 6 pairs). Under η = 0.1 the label-dependent gradient is 0.7999994 times the clean one with cosine 1.0000000 (logistic); all four losses are within 7 × 10⁻⁷ of 0.8 with cosine ≥ 0.99999999. Result in `paper/notes/data/nb15/`; draft, LaTeX and arXiv package updated (still 22 pages, 0 errors). Every registered prediction except E7 is now scored.

### Resume next week (after the Sunday GPU reset)
1. Check quota (`kaggle_quota.py`; a push refusal is authoritative). If `kaggle` says "Authentication required", the owner runs `kaggle auth login --force`.
2. Launch E7 session A: `python tools/kaggle_push.py 14_E7_matched_kl --sources 04_positive_control --expect-done E_base_wellspecified=3`; read its live log for the KL clock's cost, then push 14b (slice 4:8), then slices 8:12, 12:16, 16:20 (seed 3 is cut first if quota runs short).
3. Archive runs, run `e7_matched_kl` (via `analyze`), score E7.1–E7.6, write the E7 section into draft.md and LaTeX, add one sentence to the abstract, rebuild the arXiv package.
4. Optional writing: 4-page workshop version (ICBINB fit), one-pager for Gopalan.
5. Owner: check the PDF by eye, fill in affiliation and email, submit to arXiv.
