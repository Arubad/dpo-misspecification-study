# Lab notebook

Running record of what was run, what came back and what was decided, newest entry last. Decisions that change the protocol are also logged as dated amendments in `PREREGISTRATION.md` §8 before the runs they affect. Kaggle kernels are private, under `arushb/dpo-misspec-*`.

## 2026-12-04 (night): the owner delegates the run

The owner asked for the study to be run end to end overnight: take the recommended steps in `HANDOFF.md` §8 (previously owner decisions), keep GPU sessions for generation and training only, aim for theory-backed conclusions with a small novel contribution that does not restate published work, keep reports, and commit often. Decisions taken under this delegation are marked **[delegated]** here and in the amendments, so the owner can review them.

**Kaggle, first runs (CPU sessions, no GPU quota):**
- `00_smoke_test` v1: 24/24 unit tests pass on Kaggle; cache build and ε work (single annotator ε ≈ 3e-17, mixture ε ≈ 4e-4). Training then crashed: the Kaggle image's `torchao` 0.10 is rejected by PEFT's LoRA dispatcher. Fixed in `5e5bfd5` (setup cell uninstalls torchao, which the project does not use); the HF model cache also moved to `/tmp` so it is no longer saved as notebook output. v2 running.
- `01_pilot_cache` (150 prompts, real decoding settings): running.

**Research agents started:** a literature novelty audit (`paper/notes/literature_audit.md`) and a theory write-up with proofs and LLM predictions (`paper/notes/theory.md`).

**Tooling:** `tools/kaggle_push.py` pushes a generated notebook as a committed run, takes the accelerator from the notebook's CPU/GPU tag, and attaches earlier notebooks' outputs as kernel sources.
