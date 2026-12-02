# Handoff slip: executing the DPO misspecification study

Written 2026-12-01 for the agent (Claude Opus) that will carry this repo from "code written, nothing run" to "hypotheses judged, paper drafted". It is a review of the repo at commit `3db88ce` plus a research judgement of each hypothesis. Read it once fully, then work from §5.

Owner: Arush Badhe. The owner decides anything marked **[OWNER]**. Everything else is yours to do.

---

## 0. Progress log

**2026-12-02 (Opus): step 0 done, uncommitted, pending owner review.**
- **Fixed:** B1, B2, B4 (confirmed: Qwen ships `repetition_penalty=1.1, top_k=20, temperature=0.7, top_p=0.8`), S1–S4, S6–S11, and B3 (AuxDPO is now the paper's per-batch null-space penalty; see `src/train/auxdpo.py` for the ambiguous points and the reading chosen). Also fixed a bug not in the list: `epsilon_for_cell` ignored flip noise, so the control's ε always printed 0.
- **New:** `positive_control.yaml` (the shared baseline; the minimum version is now 31 runs instead of 45), explicit `cells:` lists, `cache-report`, `prepare-eval`, `log-sync`, `--shard i/n`, the BT twin behind `bt_twin: true`, the coefficient regression (`implied_gamma`, `implied_tilt_f`), `rank_acc_majority`, and per-prompt arrays for paired CIs. Notebooks were regenerated (00–08).
- **Tests:** 21 CPU tests (`.venv/bin/python -m pytest tests`), including synthetic `analyze` trees for every verdict branch.
- **Smoke test passes locally** (Apple M4, mps, about 10 min): every cell type, the AuxDPO sketch, evaluation and the hypothesis tests. In it the gates correctly fail, because 12 steps on 16 prompts do not move the policy.
  - AuxDPO note: median reference-gradient norms were 50–90 (LoRA r4), so at the paper's λ_null = 1 the null-space penalty exceeds the DPO loss (0.76–0.97 total vs 0.69). Check `aux_grad_norm_median` and `aux_null` in the first real AuxDPO run. If δ stays near 0 in the mixture cell, λ_null may need rescaling by 1/‖g‖²; that is an owner-approved amendment, not a silent change.
- **Local environment:** `.venv` built with `uv` (pyenv's 3.12 lacks `_lzma`). Device selection is cuda > mps > cpu, and `DPO_DEVICE` overrides. If Hugging Face downloads stall, set `HF_HUB_DISABLE_XET=1`.
- **Tabular testbed:** `src/tabular/`, findings in `paper/notes/tabular_testbed.md`. Read it before §6: it settles several §6 questions.
  - (i) The mixture and its BT twin give identical DPO gradients for any policy class, at the population level and empirically with finite samples. ε cannot drive DPO, and H2's loss is target shift.
  - (ii) H2's > 30% margin-compression clause fails even at the exact optimum.
  - (iii) About 97% of a restricted-capacity gap is expressivity, so H3's "≥ 50% of the gap to full capacity" is nearly unreachable for AuxDPO as written.
  - (iv) At 300 prompts × 3 seeds, H3 would be confirmed less than half the time even if true.
  - (v) The implied-γ ratio is accurate early in training.
- **Amendments** are logged in `PREREGISTRATION.md` §8, dated 2026-12-02. The dial recalibration, BT-twin cells, H1 reading, H3 redesign and E6 are listed there as pending, **not applied**.
- **Kaggle layout (later on 2026-12-02, owner's request: all compute on Kaggle, no GPU quota spent on CPU work).** Notebooks regenerated as 00–11, each tagged [CPU] or [GPU], with a setup-cell guard (`require_accelerator`). The pilot cache (`configs/pilot_cache.yaml`), ε, the cache reports, analysis, smoke and tabular moved to CPU sessions. GPU notebooks end with a per-run table (win-rate, length, KL, wall-clock) instead of `analyze`. Inputs from several earlier notebooks are found and merged automatically, and imported only once per session, so the two parallel sweep shards no longer copy files over each other. 24 tests pass. The local pilot run that was killed for memory is superseded by `01_pilot_cache`.

---

## 1. The study in five lines

- **Question.** How does DPO's policy degrade when preference labels are *not* Bradley–Terry (BT), as opposed to the policy class being too small (Gopalan et al., ICLR 2026, arXiv 2510.20413)?
- **Method.** Synthetic annotator with a known reward r* (DeBERTa reward model). Three dials on the same cached responses: length coefficient γ, a 2-annotator mixture with minority mass m (minority also likes positive sentiment), flip noise η as control. Qwen2.5-0.5B + LoRA, own DPO trainer, T4 on Kaggle.
- **Hypotheses.** H1 length is absorbed (calibration check). H2 win-rate loss grows with the BT-projection distance ε. H3 AuxDPO fixes policy-class misspecification but not label misspecification.
- **State.** Pre-registration v0.2 frozen and amended, all before any run. No GPU run has ever happened. `results/` is empty, `EXPERIMENT_LOG.md` has only the template.
- **Readers.** Aditya Gopalan (primary). The deliverable is a 4-page workshop paper plus a one-page summary for him.

Read in this order: `REVIEW.md`, `PREREGISTRATION.md` (with §8 amendments), `ROADMAP.md`, `src/README.md`, then the code (about 2,000 lines, read all of it).

---

## 2. Rules that are not negotiable

1. **Pre-registration discipline.** Thresholds in `PREREGISTRATION.md` §3 and in `src/analysis/hypotheses.py` are frozen. Any change to a hypothesis, test, level or metric goes in the §8 Amendments appendix with date, reason and commit, and must be made **before the affected cells are run**. Fixing a bug so the code matches the pre-registered text is not an amendment, but log it.
2. **Never tune on an outcome cell.** Learning rate, epochs, reward scale and similar are tuned only on the well-specified cell (γ=0, m=0, η=0), and frozen before any treatment cell runs.
3. **Gates are hard.** Smoke test, then positive control, then the η control. Nothing downstream is reported while a gate is failing.
4. **Report what happened.** Refuted and under-powered are acceptable outcomes. A manipulation that did not take (for example the restricted policy shows no gap) is reported as "cell invalid", never folded into confirmed or refuted.
5. **Every run gets a log entry** with config hash, commit, expectation before launch, observation after.
6. **Do not commit or push unless the owner asks.** Note that Kaggle notebooks `git clone` from GitHub `main`, so code fixes only reach Kaggle after the owner approves a push.
7. **No "first" claims** until the Semantic Scholar sweep in `REVIEW.md` §6 is done and recorded.

---

## 3. Verified facts about the repo (checked on 2026-12-01)

| Fact | How it was checked |
|---|---|
| The 9 numpy tests pass locally | `python3 tests/test_epsilon_and_stats.py` |
| Local machine: Apple M4, 16 GB, Python 3.12, torch present; `transformers`, `peft`, `datasets`, `pyarrow` missing | import probe |
| `kaggle` CLI is installed; `~/.kaggle/` exists but holds `credentials.json`, not the usual `kaggle.json`, so API auth is unconfirmed | `which kaggle`, `ls` |
| `origin` is `github.com/Arubad/dpo-misspecification-study`, local `main` in sync | `git status -sb` |
| `analyze` crashes on any real E4 result (two separate bugs, B1 and B2 below) | synthetic `metrics.json` run through `analyze()` |
| ε is tiny under the configured dials (B5 below) | synthetic z-scores through `epsilon_from_groups` |
| AuxDPO as coded does not match the paper (B3 below) | arXiv HTML of 2510.20413 read in full |

Things the docs mention that do not exist: `python -m src.reproduce`, `python -m src.utils.config_hash`, `src/analysis/fits.py`, any W&B logging. `requirements.txt` lists `trl`, `wandb`, `seaborn`, none of which are imported; drop them to speed up Kaggle installs.

---

## 4. Defects to fix before any GPU hour is spent

Confidence is marked: **confirmed** (reproduced), **by reading** (clear from the code, not executed), **suspected** (verify first).

### Blocking

**B1. `analyze` crashes on the ε file (confirmed).** `cmd_epsilon` writes a `control_eta` key into `epsilon_by_minority_mass.json`; `figures.analyze` does `float(k)` on every key. `ValueError`. Fix: store the control under a separate top-level structure or skip non-numeric keys.

**B2. `analyze` crashes on Figure 2 (confirmed).** `evaluate_cell` writes `win_rate` (scalar) and `win_rate_ci` (dict). `_cell_table` therefore produces `win_rate_ci_lo/hi`, while `fig_winrate_vs_epsilon` asks for `win_rate_lo/hi`. `KeyError`. The smoke test cannot catch B1 or B2 because its experiment id is `SMOKE`, so no H1/H2/H3 path runs. Add a CPU test that feeds synthetic `metrics.json` trees through `analyze` and asserts each verdict branch.

**B3. AuxDPO is not the paper's AuxDPO, and as coded it is numerically a no-op (by reading, paper checked).**
- Paper: the penalty is a **null-space penalty** `λ‖A δ‖²`, where the columns of A are reference-model gradients `∇ log π_θ0(a|s)` of each response; δ is meant to live in the null space of A, the directions the policy class cannot move in. The LLM experiments use a **separate `aux_lr = 5e-3`**, `λ_null = 1.0`, a small amplitude term `λ_amp = 0.01` that keeps δ away from zero, and a tanh cap `|δ| ≤ 1`. For LoRA-sized d they describe an exact parametrisation δ = Γc with Γ a basis of N(A). No code is released; the paper has internal inconsistencies (β inside or outside δ, sign of the amplitude term), so state which reading you implement.
- Repo: plain L2 penalty `λ·mean(δ²)`, δ in the same AdamW group as LoRA at lr 2e-5. Adam moves each coordinate by about lr per step, so over about 470 steps δ moves less than 0.01 logits. AuxDPO then equals DPO to within noise, and because cells share seeds the two runs will be near-identical. H3 would come out "no recovery in the mixture cell" for a reason that has nothing to do with the hypothesis.
- Also: the per-prompt centring in `AuxOffsets.centred` cancels exactly in `δ_w − δ_l` (both responses share a prompt), so it does nothing. And `group_ids` are built from `prompt_idx`, which collides between train and eval splits. Harmless today, wrong in principle.
- Fix: implement the null-space penalty (per-batch `‖A_B δ_B‖²` with A_B from LoRA-parameter gradients of the reference log-probs, or a random-projection sketch of those gradients computed once), separate optimiser group for δ, the amplitude term and cap. Then run the validation in §5 step 6 before trusting any E5 number. An L2-only variant can stay as a labelled ablation.

**B4. Generation silently inherits Qwen's `generation_config` (suspected, verify by printing `model.generation_config`).** Qwen2.5-Instruct ships sampling defaults (top-k, temperature, and a repetition penalty above 1). `sample_responses` passes only `temperature`, `top_p`, `do_sample`. Consequences if true: the "temperature-1 sample from π" used for KL is drawn from a truncated distribution, so `kl_to_ref` is biased; greedy evaluation runs with a repetition penalty, which interacts with exactly the length behaviour H1 measures. Fix: pass `top_k=0`, `repetition_penalty=1.0` explicitly everywhere, and record the decoding config in `run.json`.

**B5. The dials are probably miscalibrated; ε is tiny and the control has a larger ε than the treatment (confirmed on synthetic data, must be re-measured on the real cache).** With `reward_scale=2`, `axis_weight=1`, K=4 and unit-normal within-prompt scores:

| minority mass | 0 | 0.1 | 0.2 | 0.35 | 0.5 | η=0.1 control |
|---|---|---|---|---|---|---|
| ε (nats per pair) | 0 | 0.0006 | 0.0014 | 0.0024 | 0.0030 | **0.0037** |

Three consequences. (a) H2's "linear fit for ε ≤ 0.1" clause selects every level, so the "then breaks" regime is never reached. (b) By the study's own distance, the control that "should not matter" is further from BT than the strongest treatment. The claim "labels outside BT hurt in proportion to ε" cannot survive that unless you separate ε from target shift (see H2 in §6). (c) Scores are z-scored over the pooled set, but labels depend on *within-prompt* differences, and within-prompt spread is likely well below 1 (most reward-model variance is between prompts). At a within-prompt SD of 0.4 the ε values drop another 15×. The unit test `test_flip_noise_is_nearly_bt` passes only because it uses `lam=2.0`, not the configured 1.0.

**B6. The γ grid saturates (confirmed on synthetic data, re-measure on the cache).** γ is in nats per token and length differences are tens of tokens. With a length-difference SD of 60 tokens the label is "longer wins" with probability 0.81 at γ=0.05, 0.89 at 0.1, 0.96 at 0.3. The sweep is a step function after the first level, not a dose–response. And γ/β = 3 nats per token at the top level, far above any per-token stop probability, so the population optimum is "never stop", bounded only by `max_new_tokens=256`. The measured effect is then set by the cap. Check what fraction of reference answers already hit 256 tokens.

### Should fix

- **S1. Truncated responses get an EOS appended** (`encode_prompt_response`). A response cut at 256 tokens is trained as "this text, then stop". Under γ>0 the winners are disproportionately truncated ones. Store a `finished` flag at sampling time and append EOS only when the model actually stopped.
- **S2. Held-out margins are oriented by the cell's noisy label.** `margin_iqr` and `margin_sign_agreement` in `evaluate.py` use chosen/rejected from the misspecified annotator, so the metric changes with label noise even if implicit rewards are identical. Orient by a fixed order (i<j) or by r*; the columns needed are already in the pairs frame.
- **S3. Calibration ρ is pooled across prompts.** The implicit reward is identified only up to a per-prompt constant and scales with length. Compute Spearman within prompt and average, and report the length-partialled version (`partial_spearman` exists and is unused).
- **S4. H2/H3 comparisons are not paired.** Pre-registration §6 says win-rate comparisons are paired over the same prompts. The code bootstraps over 3 seed means, which gives a degenerate interval. Per-prompt outputs are saved in `eval_generations.parquet`; implement a prompt-level paired bootstrap, clustered over seeds. This is bringing code in line with the text.
- **S5. H1 test does not match its text.** Text: "at least 4 of 5 (γ-level × seed) comparisons". Code: top γ vs γ=0 per seed, needing 3 of 3. The text is itself ambiguous. **[OWNER]** pick the reading; record as an amendment.
- **S6. H3 mislabels a failed manipulation as "refuted".** If the restricted policy shows no gap, `gap ≤ 0` gives NaN, `n_pc == 0`, verdict "refuted". Add an explicit manipulation check with its own verdict.
- **S7. `kl_ratio` is fragile.** One sample per prompt, heavy tails, and if the γ=0 estimate is ≤ 0 the ratio is set to infinity, which passes. Use several samples per prompt and report the CI of the ratio.
- **S8. Training history logs the last micro-batch only** (2 pairs), so `final_reward_acc` is meaningless. Log the mean over the accumulation window.
- **S9. Triplicate baseline.** E3 (γ=0), E4 (m=0) and E5 (dpo, full, m=0) are the same run three times per seed: about 5 GPU-h of a 25 h budget. Run one of the duplicates once as a determinism check, reuse the rest. E5's product grid also trains the (restricted, m=0.5) cells that no hypothesis uses; supporting an explicit `cells:` list brings E5 from 24 runs to 12.
- **S10. Control depends on E3.** `control_eta` compares against E3's γ=0 cells, but the roadmap runs the control first. Put η ∈ {0, 0.1} in the control sweep so it is self-contained.
- **S11. The experiment log is lost on Kaggle.** `explog` appends to the cloned repo's `EXPERIMENT_LOG.md` under `/kaggle/working`. Rebuild log entries locally from the downloaded `run.json`/`metrics.json`.

### Worth knowing, no action needed

- Labels use common random numbers across cells: for a given seed every cell thresholds the same uniforms and keeps the same 3 of 6 pairs. That makes cell comparisons paired at the label level. Preserve it when editing `annotate.py` and `pairs.py`.
- `derive_seed` uses sha256, so sub-seeds are stable across processes.
- The policy equals the reference exactly at step 0 (LoRA B = 0), and the reference is the same model with adapters off.

---

## 5. Work plan, in order

**Step 0. Local, CPU only (no owner input needed).**
1. Fix B1, B2, S2–S4, S6–S10; add the synthetic-metrics test for `analyze`.
2. Install `transformers peft datasets pyarrow` in a venv and run `python -m src.run smoke` on the M4. It is 24 prompts and 20 steps on a 0.5B model in fp32, feasible on CPU. `torch_device()` only knows cuda/cpu, which is fine here. This finds most plumbing bugs for free.
3. Fix B4 once you have printed the real generation config.
4. Build the tabular testbed in §7. It needs no GPU and tells you what the LLM runs should show.

**Step 1. Kaggle access. [OWNER]** Either the owner runs the notebooks by hand, or confirms API credentials so you can use `kaggle kernels push`. Also ask for a push of the Step 0 fixes, since notebooks clone `main`. Practical points: quota is commonly about 30 GPU-h per week and counts session hours, not GPUs, so on "T4 x2" run two sweep shards in parallel with `CUDA_VISIBLE_DEVICES` (add `--shard i/n` to `sweep`); sessions end at about 12 h, so rely on `--skip-existing` and `PREV_RESULTS`.

**GPU-quota rule (owner, 2026-12-02): everything runs on Kaggle, and only generation and training use a GPU session.** Notebooks are tagged [CPU] or [GPU]; the setup cell refuses the wrong machine. CPU: 00 smoke + tests, 01 pilot cache, 03 ε + cache report, 10 analysis, 11 tabular. GPU: 02 full cache + reference eval answers, 04–09 training. Run GPU notebooks as committed versions so the machine stops at the last cell. Do not move a CPU step back into a GPU notebook "for convenience".

**Step 2. Smoke on Kaggle** (`00_smoke_test`, CPU). The configs run the model in fp32, so there is no CUDA-only code path (no AMP) that a CPU run would miss. Wall-clock per training step on the GPU comes from notebook 04's run table instead.

**Step 3. Build the cache.** First the CPU pilot (`01_pilot_cache`, 150 prompts, same decoding) and its cache report, to settle the dials before spending GPU time. Then the full build (`02_build_cache`, GPU) and `03_epsilon_and_cache_report` (CPU). The **cache report** must be read before training anything:
- within-prompt SD of `rstar_z`, `f_z`, `n_tokens`; within-prompt correlations among the three;
- fraction of responses truncated at 256 tokens;
- for every planned cell: mean |p* − 0.5|, fraction of labels agreeing with the majority annotator, fraction "longer wins";
- real ε per minority mass and for the control.

**Step 4. Recalibrate the dials. [OWNER] to approve, as an amendment, before any treatment cell.** Based on the cache report, propose: γ levels in standardised units (γ × within-prompt SD of length difference, for example {0, 0.25, 0.5, 1, 2}) so the sweep spans the transition instead of sitting past it; `reward_scale` and `axis_weight` chosen so the well-specified cell has informative labels and the mixture has a non-trivial ε range; the ε threshold in H2 restated relative to the achievable range. Keep the original grid's top level as one cell so the pre-registered test can still be evaluated as written.

**Step 5. Positive control: does DPO move the policy at all?** Train the well-specified cell, 3 seeds. Required before anything else: win-rate vs reference clearly above 0.5 (aim for ≥ 0.60) and paired r* gain with a CI excluding 0. Also report the fraction of eval prompts where the greedy answer is identical to the reference. With lr 2e-5, LoRA, β=0.1 and about 470 optimiser steps I expect this to **fail** on the first try: the policy will barely move and every hypothesis will read "under-powered". Tune lr and epochs here only (LoRA DPO commonly needs an order of magnitude more than 2e-5), freeze, log as an amendment. If win-rate has no headroom, H2 and H3 have no gap to measure.

**Step 6. Validate AuxDPO before E5.** (a) In the tabular testbed, reproduce the paper's Proposition 3 example (r* = [1, 2, 0], π ∝ [e^θ, e^−θ, 1]): DPO must show preference reversal and your AuxDPO must repair it. (b) On the LLM, confirm δ actually moves (report ‖δ‖ and ‖Aδ‖ over training) and that AuxDPO costs nothing in the well-specified full-capacity cell.

**Step 7. η control** (E0, η ∈ {0, 0.1}). Expect a small attenuation, not zero: flips scale the expected initial gradient by (1 − 2η) = 0.8 and compress the fitted reward. Passing within the pre-registered tolerance is fine; a large change in length means a harness bug.

**Step 8. Sweeps**, minimum version: E3 (γ), E4 (mixture, plus the BT-twin cells from §6), E5 (explicit cell list). Time the first cell and re-budget before launching the rest.

**Step 9. Analysis.** Run the frozen tests mechanically. Then the secondary analyses in §6, labelled as secondary. Mark each hypothesis confirmed / refuted / under-powered / cell invalid.

**Step 10. Write-up.** Negative-results section first, then the 4-page paper in `paper/`, then the one-pager for Gopalan. Complete the `REVIEW.md` §6 open items (Semantic Scholar sweep, Thoppe citation, Qwen2.5 vs Qwen3-0.6B decision) before writing related work.

---

## 6. Research judgement of each hypothesis

### H1: length is absorbed. Prior: will be "confirmed", and that tells you little.

- The effect exists (R-DPO, Singhal et al.). The threshold (+25% length) is easy to clear because the labels at γ ≥ 0.1 are nearly pure length labels (B6).
- What would make it a result: a **quantitative** check that the absorbed length coefficient matches γ. One epoch of LoRA is nowhere near the population optimum, so absolute levels are set by optimisation, not by the theory. Ratios survive early stopping much better than levels. Regress the held-out implicit reward `β·log(π/π_ref)` within prompt on `z(r*)` and token length; the theory predicts the ratio of the two coefficients tracks γ/s. Plot that ratio against γ with a y = x line. That is the calibration figure Gopalan will care about.
- Threats: the 256-token cap (ceiling), S1 (EOS on truncated text), B4 (repetition penalty), and the reward model's own length preference at γ=0. Report length at γ=0 against the reference so the baseline shift is visible.
- Possible embarrassing outcome: non-monotone length across {0.1, 0.3} because both are saturated and differ only by noise, which trips the "Spearman < 0.6" refutation clause for an uninteresting reason. Step 4 guards against it.

### H2: win-rate loss grows with ε. Prior: the stated mechanism is probably wrong; the test as written is under-powered.

- **The identification problem.** DPO's loss is linear in the label probability p*. So for a fully expressive policy, training on the mixture p* and training on its BT projection q (a well-specified, ε = 0 annotator) have the **same population minimiser**. Whatever win-rate is lost against the majority annotator comes from the projected reward tilting toward the minority's sentiment axis, roughly r* + c(m)·f. That is target shift inside the BT family. ε, the residual that no BT model can fit, changes nothing at the optimum. It can only matter through finite samples, optimisation dynamics, or parameter sharing across prompts.
- **The decisive control: a BT twin for every mixture cell.** `bt_projection_one_prompt` already returns the projected reward per prompt. Generate labels from σ(r_proj,i − r_proj,j) on the same pairs with the same uniforms. Same target, ε = 0. Then:
  - loss(mixture) ≈ loss(twin): non-BT-ness is harmless for the policy and all damage is target shift. This is the more likely outcome and it is a clean, publishable statement that sharpens the Gopalan contrast.
  - loss(mixture) > loss(twin): a real effect of leaving the BT family, and the first measurement of it.
  Either way the paper has a causal claim instead of a correlation with minority mass. Cost: one extra cell per mixture level. Needs an amendment (new secondary analysis) before E4 runs. **[OWNER]** approve.
- **ε is the wrong x-axis as configured** (B5): values around 10⁻³, non-separable from the control. Report loss against both minority mass and ε, and against the predicted tilt c(m).
- **Power.** 300 prompts gives roughly ±5.7 points on a single win-rate; an R² threshold on three aggregated points is decided by noise. Keep win-rate as the pre-registered primary, and add as secondary: paired mean r* gain (continuous), and held-out pairwise ranking accuracy of the implicit reward against the majority reward (1,800 pairs, no generation, far lower variance).
- **Margin compression.** Fix S2 first. Flip noise also compresses margins (p is capped at 0.9, so fitted gaps shrink), so compression is not specific to mixtures. Compare against the η control and the twin.
- **Mechanistic readout.** Same regression as H1 with `z(f)` as the second regressor: the sentiment coefficient relative to the r* coefficient, as a function of m, against the projection's prediction.
- **The "most interesting outcome" in the README** (win-rate flat while calibration collapses) needs S3 fixed to be measurable at all, since pooled ρ is dominated by per-prompt offsets and length.

### H3: AuxDPO separates the two kinds of misspecification. Prior: conceptually the best idea in the repo; as implemented it cannot be tested.

- The logic is right: AuxDPO assumes BT labels and repairs what the policy class cannot express. Under label misspecification it should faithfully fit the wrong target.
- **Three things must hold before the test means anything.**
  1. AuxDPO must be the paper's method and δ must move (B3, step 6).
  2. The policy-class cell must produce a gap. Rank-2 LoRA on q/v across 24 layers is probably *not* too small to express a reward tilt; low-rank LoRA often matches rank 16. If the gap is zero the cell is invalid. Stronger restrictions to try on the positive-control cell: LoRA on the last block only (the paper's own constrained baseline is r=4 on the last block), or a single layer.
  3. The gap must be an expressivity gap, not an optimisation gap. In one epoch a smaller adapter also just moves less. AuxDPO cannot fix slow optimisation. Check by training the restricted policy longer: an expressivity gap persists, an optimisation gap closes.
- **Metric mismatch with the paper.** Gopalan et al. report ranking accuracy (is the chosen response's implicit logit higher), over 20 seeds, mostly with full fine-tuning. This study uses generation win-rate over 3 seeds. Report ranking accuracy too so the result is comparable to theirs, and say plainly that 3 seeds is a much smaller sample.
- The mixture half is a predicted null. A null is only informative if the method demonstrably works somewhere in the same harness, which is what (1) and the Proposition 3 reproduction provide. Also report the twin cell here: AuxDPO should behave identically on mixture and twin.
- Keep the well-specified full-capacity AuxDPO cell: it shows the fix is free when nothing is wrong.

### η control. Prior: passes, with a small visible attenuation (see step 7). Do not describe it as "exactly BT"; for K ≥ 3 it is not, and by ε it is further out than the mixture.

### E6, online two-timescale. Recommendation: drop it, or redo it in the tabular testbed.

- `‖θ_n − θ_T‖²` is distance to the run's own last iterate. It is zero at n = T by construction, so the intercept of a fit against a_n is not a bias floor.
- LoRA parameters have a gauge freedom (B·A is what matters), so parameter-space distances are not meaningful. Use function-space distances (KL between policies on a probe set).
- 300 steps of 4 prompts is too short for any asymptotic statement, and the "bias" needs a reference point (the ε = 0 limit under common random numbers), which the design lacks.
- A stochastic-approximation claim belongs where the theory's assumptions hold. See §7.

---

## 7. Recommended addition: a tabular testbed (CPU, about a day)

Softmax policy over K responses per prompt, with either a free logit per response (expressive) or a low-dimensional linear parametrisation (restricted). Same annotator code (`src/prefgen/annotate.py`), exact population gradients or sampled labels.

It gives, at zero GPU cost:
- the exact population optimum under γ, mixtures, flips and the BT twin, so every H1/H2 prediction can be stated as a number before the LLM runs;
- the answer to the H2 identification question in the regime where theory is exact, and a direct view of whether parameter sharing makes mixture and twin differ;
- the Proposition 3 reproduction that validates the AuxDPO implementation;
- early-stopping trajectories, to check the claim that coefficient ratios are stable before convergence;
- a legitimate home for the stochastic-approximation analysis (bias floor against step-size ratio with a known fixed point).

It also changes the paper's shape for the better: theory figure from the tabular model, then "does a 0.5B LLM follow it". **[OWNER]** approve as an added secondary analysis.

---

## 8. Decisions waiting on the owner

1. Kaggle execution route and a push of the Step 0 fixes (step 1).
2. Reading of the H1 "4 of 5" clause (S5).
3. Dial recalibration amendment after the cache report (step 4).
4. BT-twin cells as a secondary analysis for H2 and H3 (§6).
5. AuxDPO: faithful null-space implementation, with the L2 version kept only as an ablation (B3).
6. Tabular testbed and the fate of E6 (§7).
7. Qwen2.5-0.5B vs Qwen3-0.6B. Qwen3-0.6B is the paper's small model, which would let you check your AuxDPO against their Table 1 direction; it has a thinking mode in its chat template that must be disabled.

8. H3 redesign before E5 runs (added 2026-12-02 from the tabular testbed). Choose one: measure recovery against the gap to the best policy in the restricted class, or add a cell where DPO's projection is distorted (imbalanced pair coverage, as in Proposition 3). Separately, fix the power problem: more eval prompts or seeds, or use `rank_acc_majority` as the recovery metric.

Until answered, proceed with everything in step 0, which depends on none of them. (Step 0 is done as of 2026-12-02; see §0.)

---

## 9. What a good final report contains

- Verdict per hypothesis against the frozen thresholds, with the numbers and paired CIs.
- For each verdict, the manipulation check that makes it interpretable (positive control, restricted-policy gap, δ norm, real ε range).
- Mixture vs BT-twin table.
- Coefficient-ratio calibration plots for γ and for m.
- A list of every deviation from the pre-registration, each with its dated amendment.
- What failed and what is now believed instead.
