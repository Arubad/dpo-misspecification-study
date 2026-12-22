# arXiv submission metadata

Fill in at https://arxiv.org/submit. Plain text below is ready to paste.

**Title**
Distance from Bradley-Terry is invisible to DPO: separating $\epsilon$ from target shift

**Authors**
Arush Badhe

**Primary category:** cs.LG (Machine Learning). **Cross-list:** stat.ML; optionally cs.CL.

**Comments field** (suggested)
22 pages, 2 figures. Pre-registered study; code, pre-registration and run logs: https://github.com/Arubad/dpo-misspecification-study

**License:** your choice; arXiv's default non-exclusive licence keeps every option open for later workshop/TMLR submission.

**Abstract** (under arXiv's 1,920-character limit; condensed from the paper's abstract, same numbers)

Direct preference optimization (DPO) assumes Bradley-Terry (BT) labels, and a natural measure of misspecification is the distance epsilon from the labels to the BT family. For DPO, epsilon is a constant of the population objective: labels and their BT projection give the same gradient at every parameter value, for every policy class. What labels change is DPO's target, their weighted Borda vector, which can be computed before training. An organising result (Theorem A) delimits the losses this applies to: DPO, IPO, cDPO, R-DPO and AuxDPO are blind to non-BT structure; exponential, sigmoid and SimPO-type losses see it at cubic order. In pre-registered experiments (Qwen2.5-0.5B, LoRA), full-batch mixture and twin gradients agree to 2.6e-9 for the logistic loss against 1.6e-3 for the exponential; a Borda-matched BT twin (epsilon = 0, same target) learns a sentiment tilt equivalent to its mixture's; and across seven label cells the learned tilt is affine in the label-only Borda tilt (R^2 0.98). Our registered direction law, a label-only r*-gain deficit at fixed KL that predicts loss in an exact tabular testbed, is falsified in the LLM after one epoch (Spearman -0.77 over six cells), and epsilon does not order the damage either. After one epoch the labels' clearest effect is on how far the policy moves: the size of the Borda target, computed from labels alone, orders each cell's KL to the reference (Spearman 0.94).

**Before submitting**
1. Fill in the affiliation and e-mail on the title page (`[AFFILIATION ...]`, `[EMAIL ...]` in main.tex), then rebuild:
   `python tools/make_arxiv_package.py && tools/arxiv_build_check.sh && python tools/make_arxiv_package.py --tar`
   (the first command regenerates src/ from paper/latex/, so edit the author line in tools/make_arxiv_package.py or in paper/latex/main.tex).
2. Make the GitHub repository public if the Comments field links it.
3. If E7 (matched KL) has finished, update the draft, the LaTeX and this abstract first (one sentence on E7's verdict).
4. Upload `paper/arxiv/arxiv_submission.tar.gz` (main.tex, main.bbl, references.bib, figures/); arXiv compiles it with pdflatex.
5. First cs.LG submission from this account may need an endorsement (arXiv will say so and give an endorsement code to send to an established cs.LG author).
