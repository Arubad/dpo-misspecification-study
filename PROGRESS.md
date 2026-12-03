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
