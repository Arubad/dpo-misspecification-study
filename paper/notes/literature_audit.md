# Literature novelty audit

Date: 2026-12-04. Scope: candidate contributions C1–C4 of the DPO-under-BT-misspecification study.

**How this was checked.** Web search plus reading the arXiv abstract or HTML of each paper cited below. Statements marked "(read)" were checked against the paper's HTML text; "(abstract)" means only the abstract was read. Quotes are short because the fetch tool limits them; theorem numbers are as reported from the HTML and should be re-verified against the PDFs before they go into a paper. Two papers could only be partly read: Gölz et al. (HTML is 200k characters; I read the Borda statements and Appendix E.3) and Differential Voting (HTML read, PDF unreadable). This is not a Semantic Scholar sweep; REVIEW.md §6's open item still stands.

## Summary of verdicts

| | Verdict | Closest prior statement |
|---|---|---|
| C1 mathematics (loss depends on labels only through weighted Borda) | **Known** (classical; restated for RLHF/DPO in 2024–25) | Bühlmann & Huber 1963; Joe 1988; Siththaranjan et al. Thm 3.1; Procaccia et al. Thm 2.3/4.2; Shirali et al. Prop 4.2 + §4.3 |
| C1 consequences (ε invisible to the DPO gradient for any policy class; Borda-matched BT twin as a control) | **Partially known**; the explicit statement and the control appear to be new | Wills et al. 2610.25856 is the paper to position against |
| C2 (expressivity gap vs projection-distortion gap) | **Partially known**; implicit in Gopalan et al. Prop 9 and Shi et al. Prop 3 | Neither states the two-term decomposition or measures the shares |
| C3 (implied γ from the implicit reward) | **Partially known**; the calibration against a known γ appears to be new, and small | Park et al. §4.6; Dubois et al.; Shirali et al. §7.3; Dumoulin et al. §5.2 |
| C4 | Three angles listed below; two are cheap and appear open | |

One new paper matters for everything below: **Wills, Li, Ying, Zhou, "Statistical Learning Theory for Direct Preference Optimization", arXiv 2610.25856 (19 Oct 2026)**. It is the first learning-theory treatment of DPO under non-BT preferences and it was not in the project's references.

---

## C1. DPO sees the labels only through the weighted Borda vector

### What is already published

1. **Win counts are sufficient for BT; the MLE matches observed to expected wins; BT is the maximum-entropy model given the scores.** Classical. Hamilton, Tawn, Firth, "The many routes to the ubiquitous Bradley–Terry model", arXiv 2312.13619 (read): §2.4, citing Bühlmann & Huber (1963), "the wins vector 𝒘 … is a sufficient statistic for the strength vector"; §3.1–3.2, citing Henery (1986) and Joe (1988, *Ann. Statist.* 16:915–925, "Majorization, entropy and paired comparisons"), entropy is maximised subject to "the observed number of wins for each team is equal to the expected number of wins given the matches played", and the likelihood equations give the same condition. The "BT projection preserves weighted Borda" stationarity condition is this fact, with general match counts playing the role of w_ij.

2. **Siththaranjan, Laidlaw, Hadfield-Menell, arXiv 2312.08358 (ICLR 2024), Theorem 3.1 (read):** "BTL preference learning implicitly aggregates hidden context according to Borda count." Assumptions: population loss, optimisation over all utility functions, pairs chosen uniformly at random. Conclusion is ordinal only: û(a) > û(b) ⇔ BC(a) > BC(b). The proof (App. A.3, Eq. 8) uses the first-order condition λû(a) + Σ_c [σ(û(a) − û(c)) − p(a,c)] = 0, which shows the solution is a function of the Borda vector, but the paper does not say so, and does not treat non-uniform pairs, restricted classes, gradients or a BT projection.

3. **Procaccia, Schiffer, Zhang, "Clone-Robust AI Alignment", arXiv 2501.09254 (read):** Theorem 2.3: the regularised MLE reward solves a system of equations in the empirical average win rates, "conceptually similar to the Borda count score". Theorem 4.2 / Corollary 4.3 extend this to **weighted** average win rates under a weighted MLE. Theorem 3.1: the standard MLE "is not robust to approximate clones", i.e. it depends on how alternatives are distributed. This is the cardinal, weighted version of the Borda statement for an unrestricted reward class. No DPO or policy statement.

4. **Shirali, Nasr-Esfahany, Alomar, Mirtaheri, Abebe, Procaccia, "Direct Alignment with Heterogeneous Preferences", arXiv 2502.16320 (read):** Proposition 4.2: in the many-data limit **DPO's** induced reward has the same ordering as the normalised Borda count (stated as an adaptation of Siththaranjan et al.); IPO likewise. §4.3 "Sensitivity to Preference Dataset Distribution": the Borda optimum depends on the pair-sampling distribution even with infinite data. Proposition 5.1: the average-reward ranking is not learnable from anonymous data. §7.3 fine-tunes Llama-3-8B with LoRA on HH-RLHF relabelled by three length-based synthetic user types. No restricted policy class, no gradient statement, no Borda-matched BT control.

5. **Gölz, Haghtalab, Yang, "Distortion of AI Alignment", arXiv 2505.23749 (partly read):** §3.1: "the Bradley-Terry MLE rewards are ordered by their alternatives' Borda score"; Borda is defined with the sampling distribution, BC(x) = Σ_y μ(y) p(x ≻ y); App. E.3 shows DPO ≡ MLE reward by change of variables and cites Shirali et al. for "DPO also aligns with the Borda count". Footnote 7 assumes a fully expressive policy. Theorem 9: distortion can be unbounded under correlated pair sampling.

6. Further statements that BT-style losses implement Borda: Ge et al., "Axioms for AI Alignment from Human Feedback", arXiv 2405.14758 (abstract; BTL "and its broad generalizations fail to meet basic axioms"); An, Nakshbandi, Du, "Differential Voting", arXiv 2601.18824 (read; Table 1 labels BTL, exponential and hinge losses "Borda-like scoring", by citation, without a derivation or a condition on the loss); Xiao et al., "Theoretical Tensions in RLHF", arXiv 2506.12350 (abstract).

7. **Dumoulin, Johnson, Castro, Larochelle, Dauphin, "A density estimation perspective on learning from pairwise human preferences", arXiv 2311.14115 (read):** names "annotator misspecification"; §5.1–5.2 train on a two-annotator mixture (short-preferring and long-preferring) and report that the model matches neither ("lukewarm coffee"). Small Transformers and MLPs, not LLM alignment. No Borda analysis.

8. **Wills et al., arXiv 2610.25856 (read):** defines a "triangle-curl" of the preference log-odds that "vanishes exactly when preferences admit a Bradley–Terry representation"; Theorem 9 bounds the excess **logistic risk** above by score-approximation error plus (1/24)·I(f*) and, under boundedness, below by a multiple of the curl; non-zero curl "creates an irreducible excess-risk floor, regardless of network capacity". It does **not** characterise the restricted minimiser, does not discuss gradients, Borda, heterogeneous annotators or the learned policy, assumes pairs are i.i.d. from one distribution, and has no experiments. It describes itself as complementary to Gopalan et al.

### What I did not find stated anywhere

- That the **population DPO loss and gradient, for an arbitrary policy parametrisation and arbitrary symmetric pair weights**, depend on the label distribution only through b_i = Σ_j w_ij P(i ≻ j). Every paper above assumes an unrestricted reward or policy class and argues through the first-order condition at the optimum.
- That, consequently, a non-BT label distribution and its (weight-matched) BT projection give **identical gradients at every parameter value**, so the non-BT residual ε, or Wills et al.'s curl, changes the loss by a constant and cannot change the trained policy in expectation.
- The **Borda-matched BT twin as an experimental control** that separates "left the BT family" from "target moved".

### Verdict: mathematics known, the stated consequence and the control partially new

The derivation is two lines: −p log σ(d) − (1−p) log σ(−d) = softplus(d) − p·d, so the label term is Σ_i h_i b_i plus a label-free constant. It is the sufficiency of win counts in an exponential family. A referee from statistics or social choice will call it folklore, and Siththaranjan's Eq. 8 and Procaccia's Thm 2.3 already contain it at the optimum. It cannot be a headline theorem.

What is defensible:
- as a **stated observation** ("to our knowledge not written down for DPO with a restricted policy class"), credited to the classical sufficiency result and to Siththaranjan / Procaccia / Shirali;
- as a **direct complement to Wills et al.**: their floor is on logistic risk; the observation says that floor is a θ-independent constant in the population objective, so it has no effect on the policy. That is a clear, checkable sentence that the October 2026 paper does not contain;
- as the **justification for the twin control**, which is the empirical contribution.

### Caveats that must be in the text

- The identity is for the **population** loss with **label-independent, symmetric** pair weights. It holds for any loss whose label-dependent part is linear in the margin: DPO, R-DPO, AuxDPO, cDPO-style smoothing, and IPO (squared loss). It is not a property of preference optimisation in general (see C4.1).
- The twin must be the projection **under the same w** as training. In this repo the projection uses all 6 pairs uniformly while training uses a random 3 of 6 (`src/tabular/experiments.py` line 136, `src/README.md` line 15), so the identity holds in expectation over the subsample, not for the realised pairs. T4's null result is consistent with that, but the write-up should say "in expectation over pair subsampling".
- Do not write "ε is invisible to BT reward modelling" without the same qualifier: it is invisible to BT **MLE with logistic loss** at fixed weights.
- Shirali §7.3 already runs synthetic length-typed annotators through LoRA DPO on an LLM, and Dumoulin §5.2 already trains on annotator mixtures. "First synthetic-annotator misspecification study" would be an overclaim.

---

## C2. Expressivity gap versus projection-distortion gap

### Prior statements

- **Gopalan, Ray Chowdhury, Banerjee, arXiv 2510.20413 (read, HTML):** Proposition 1: the DPO solution's implicit reward is argmin over the realisable reward set of Σ n_{s,a,a'} · KL(p^BTL(r*) ‖ p^BTL(r)), a pair-count-weighted reverse-KL projection. Proposition 3: preference reversal and reward decrease, "making DPO sensitive to preference data sampling distribution". Proposition 9 ("Auxiliary variables bypass misspecification"): the AuxDPO objective "is minimized at θ=θ* up to error" O(ε) for large β, where θ* is the KL-regularised RLHF optimum **within the parametric class** (Eq. 1). So the paper's own claim is that AuxDPO returns the best in-class policy. It contains no sentence that the best in-class policy still differs from the unrestricted optimum, no split of the total gap, and no limitations section. Experiments: UltraFeedback and MMLU-Pro with deterministic labels, ranking accuracy, Llama-3.1-8B / 3.2-1B / Qwen3-0.6B.
- **Shi et al., "Understanding the Performance Gap in Preference Learning: A Dichotomy of RLHF and DPO", arXiv 2505.19770 (read):** Proposition 3: under policy-class misspecification V^Π = V(π_RLHF) ≥ V(π_DPO), strict in some environment; i.e. two-stage RLHF attains the best in-class value and DPO can fall short. Proposition 4: online DPO does not close it. The abstract's "explicit / implicit representation gap" is a different split (exact optimisation versus finite samples). Cites Gopalan et al. as concurrent.
- **Wills et al., arXiv 2610.25856:** Theorem 12 "separates the capacity-dependent approximation term, the structural triangle-curl term, and finite-sample estimation error", for logistic risk.
- Approximation error plus a second term is the standard textbook decomposition of excess risk.

### Verdict: partially known

The decomposition gap(DPO, unrestricted) = [unrestricted − best in class] + [best in class − DPO in class] is an identity. Its second term is exactly what Gopalan Prop 9 says AuxDPO removes and what Shi Prop 3 says can be strictly positive. Neither paper writes the two-term form, and neither measures the shares.

What appears new is **empirical**: the measurement that, in a natural restricted-capacity cell with balanced coverage, the recoverable term is a few percent of the total gap (T6: 2–3%), and that it becomes large only when pair coverage is imbalanced (T5). I found no paper that reports how much of a capacity gap AuxDPO can recover in principle.

Phrase it as a clarification of AuxDPO's scope, "AuxDPO's guarantee (their Prop 9) is recovery of the in-class RLHF optimum; we measure how much of the capacity gap that is", not as a new theoretical decomposition, and not as a criticism. Caveat: T6 is tabular with hand-built feature restrictions; whether rank-2 LoRA behaves the same way is untested, and HANDOFF §6 already doubts that rank-2 LoRA produces any gap at all.

---

## C3. Implied γ from a within-prompt regression of the implicit reward

### Prior statements

- **Park, Rafailov, Ermon, Finn, "Disentangling Length from Quality in DPO", arXiv 2403.19159 (read):** §4.6 runs "a linear regression of the implicit DPO reward on answer length"; in distribution "weak to no length correlation", out of distribution length explains "30-46% of the reward variance". Real datasets, no known coefficient. Their finding that in-distribution implicit reward shows little length dependence is in mild tension with this project's regression on cached reference responses, and should be discussed.
- **Dubois, Galambosi, Liang, Hashimoto, "Length-Controlled AlpacaEval", arXiv 2404.04475:** fits a logistic preference model with a length-difference term and sets it to zero. Same functional form as the γ annotator, applied to an LLM judge, not to a trained policy. (From memory; not re-read for this audit.)
- **Singhal, Goyal, Xu, Durrett, "A Long Way to Go: Investigating Length Correlations in RLHF", arXiv 2310.03716:** much of RLHF's reward gain is attributable to length. (From memory.)
- **Huang et al., "Post-hoc Reward Calibration: A Case Study on Length Bias", arXiv 2409.17407 (search summary only):** estimates and removes a length-dependent bias term from reward models, including DPO implicit ones.
- **SimPO, arXiv 2405.14734; LD-DPO, arXiv 2409.06411; SamPO, arXiv 2406.10957:** attribute part of DPO's length reliance to the algorithm (sum of token log-ratios), not only to label bias. (Search summaries.) This matters: implied γ at γ = 0 need not be zero.
- **Shirali et al. §7.3** and **Dumoulin et al. §5.2**: synthetic annotators whose preferences depend on length; neither recovers a coefficient.
- The closed-form optimum π ∝ π_ref · exp((r* + γ|y|)/β) is a corollary of Rafailov et al. (2023). The CoDPO reference in PREREGISTRATION.md could not be located by search and should be verified before it is cited.

### Verdict: partially known; a modest calibration result

Regressing the implicit reward on length is in Park et al. Recovering a **known injected coefficient**, and showing the coefficient **ratio** is correct long before convergence, was not found. It is a correct-by-construction prediction for a tabular softmax policy (T2), so the tabular table alone is a sanity check. The publishable version is the LLM calibration plot: does a 0.5B LoRA policy after one epoch give implied γ on the y = x line, and what is the intercept at γ = 0 (the algorithmic length bias that SimPO / LD-DPO / SamPO describe)? Present it as a measurement tool and a validation of the harness, not as a finding about length bias.

---

## C4. Angles that appear open and fit in about 20 GPU-hours

### C4.1 Which losses are "Borda-sufficient" (cheap, mostly CPU)

For a pairwise loss f applied to the margin d, the expected loss is f(−d) + p·[f(d) − f(−d)]. The label enters only through weighted Borda exactly when the odd part of f is linear in d: true for logistic (DPO, R-DPO, AuxDPO, SimPO) and squared (IPO) losses, false for the exponential loss and for the hinge loss once |d| > 1. Prediction: mixture ≡ twin for DPO and IPO, mixture ≠ twin for an exponential-loss GPO variant, with a difference that grows with ε. This is my derivation; it has not been checked numerically.

Prior work: Tang et al., "Generalized Preference Optimization", arXiv 2402.05749, analyses the convex-f family under BT labels; Differential Voting (2601.18824) lists BTL, exponential and hinge all as "Borda-like" without a condition. I found no statement of the linear-odd-part condition. This turns C1 from a folklore identity into a falsifiable two-sided prediction, and gives the first setting where ε does matter. Cost: one tabular experiment plus about 6 LLM runs.

### C4.2 Coverage makes the BT target move only when labels are non-BT (CPU first)

For BT labels and an expressive policy the optimum is the same for every connected weighting w. For non-BT labels the weighted-Borda target r_proj(w) depends on w. So non-BT-ness is invisible at fixed coverage (C1) and shows up as **coverage-dependence of the target**. This joins two published sensitivities that are currently separate: Gopalan Prop 3 (BT labels, restricted class, imbalanced n_ij) and Shirali §4.3 / Procaccia Thm 3.1 / Gölz Thm 9 (non-BT labels, full class, sampling-dependent Borda). A 2 × 2 × 2 design (labels BT twin / mixture; class full / restricted; coverage uniform / skewed), with the twin recomputed per w, would show which sensitivity is which, and whether AuxDPO removes only the first. Partially known piecewise; the joint experiment and the per-w twin are not published as far as I found. It also answers HANDOFF §8 item 8 (a cell where DPO's projection is distorted). Risk: Shirali §4.3 already states the non-BT half in words, so the claim must be the factorial separation, not the existence of either effect.

### C4.3 Finite-sample differences between mixture and twin

T4 says none appear at 2,000 prompts. A deliberately small-data or high-ε cell could show one, but the expected result is a null and the theory gives no predicted size. Low priority.

### Not recommended

- **Recovering the minority's preferences from the implicit reward.** Chidambaram, Seetharaman, Syrgkanis, "DPO with Unobserved Preference Heterogeneity: The Necessity of Ternary Preferences", arXiv 2510.15716 / 2405.15065 (abstract): "binary comparisons are insufficient for identifying latent user preferences"; Shirali Prop 5.1 says the same for the average reward. C1 itself implies the implicit reward carries only the Borda aggregate. Reporting the sentiment tilt coef_f / coef_r* against m (T3) is a fine secondary readout, not a contribution.
- **Flip noise.** Chowdhury, Kini, Natarajan, "Provably Robust DPO", arXiv 2403.00409, covers random flips. (From memory.)
- **Social-choice critique of Borda aggregation, distortion, pluralistic fixes.** Heavily covered (Ge et al.; Gölz et al.; Shirali et al.; Xiao et al. 2506.12350; Chakraborty et al., MaxMin-RLHF, arXiv 2402.08925; Park et al., arXiv 2405.00254; Munos et al., arXiv 2312.00886; Swamy et al., arXiv 2401.04056).

---

## Recommended framings

**Framing A (primary): "Distance from Bradley–Terry does not by itself harm DPO; what harms it is where the Borda aggregate points."**
Claim, in words that do not overclaim: "Because the logistic loss is linear in the label, population DPO depends on the label distribution only through pair-weighted Borda scores; this is the classical sufficiency of win counts for Bradley–Terry (Bühlmann & Huber 1963; Joe 1988) and underlies the Borda results of Siththaranjan et al., Procaccia et al. and Shirali et al. We note that it holds at every parameter value and for any policy class, so the irreducible logistic-risk floor of Wills et al. is a constant with respect to the policy. We test this with a Borda-matched BT twin of each mixture annotator: same aggregate, zero distance from BT." Add C4.1 as the counter-case (a loss for which the twin does differ) so the result is a two-sided test, and C4.2 if budget allows. The contribution is the control and the measurement on an LLM, not the identity.

**Framing B (secondary): "What AuxDPO can and cannot recover."**
"Gopalan et al.'s guarantee is recovery of the in-class RLHF optimum. We split the loss from restricting the policy class into the part due to DPO's weighted projection and the part due to capacity, and measure both: with balanced pair coverage the projection part is a few percent of the gap; with imbalanced coverage (their Proposition 3 regime) it dominates. Under annotator mixtures AuxDPO fits the same Borda target as DPO." State that the decomposition is the standard approximation / in-class split and that the tabular numbers come from hand-built feature restrictions.

C3 belongs in either paper as the harness-validation figure.

**Claims to avoid:** "we prove DPO performs Borda count" (Siththaranjan; Shirali Prop 4.2); "first study of DPO under non-BT preferences" (Wills et al.; Shirali et al.; Dumoulin et al.); "first synthetic annotator with length bias" (Shirali §7.3; Dumoulin §5.2); "AuxDPO fails under policy-class misspecification" (it does what Prop 9 says); "DPO absorbs length" as a finding (Park et al.; Singhal et al.).

**Before writing related work:** read Wills et al. in full; re-verify theorem numbers from PDFs; confirm the three from-memory citations (Dubois, Singhal, Chowdhury); locate or drop CoDPO; run the Semantic Scholar sweep in REVIEW.md §6.

---

## Follow-up: Theorem A

Date: 2026-12-04. Scope: `paper/notes/theory.md`, Theorem A (which pairwise losses see non-BT structure) and its loss catalogue. Same method and same limits as above: HTML reads through a summarising fetch tool, short quotes, equation numbers to be re-verified against PDFs. Rajkumar & Agarwal (ICML 2014), Calauzènes et al., Ravikumar–Tewari–Yang and Shah–Wainwright were searched for but not opened; nothing in the search results pointed to the characterisation, which is weaker evidence than a read.

### 1. Is the characterisation published?

**Verdict: partially known. Sufficiency is known in three separate forms; the "if and only if" and the cubic-order statement were not found.**

Known pieces:

- **Squared loss depends only on the weighted Borda vector.** Azar et al., arXiv 2310.12036 (read): setting Ψ to the identity gives Eq. (8), "direct regularized optimisation of *total preferences*", where p*(y ≻ μ) = E_{y′∼μ} p*(y ≻ y′). That is the μ-weighted Borda score under another name. Tang et al., arXiv 2402.05749 (read): for the squared loss the optimal reward is a constant away from "p(y ≻ μ) = E_{y′∼μ}[p(y ≻ y′)]" with no assumption on the preference structure, while the logistic result is stated only when "the ground truth preference satisfies a BT model". Tang et al. also say "we do not make any assumption on the preference structure", so the GPO family is already posed for non-BT labels; they do not ask which f see the non-BT part.
- **Cycle flows are orthogonal to score differences.** Jiang, Lim, Yao, Ye, "Statistical ranking and combinatorial Hodge theory", arXiv 0811.1067 (search summary only): the least-squares global ranking is the gradient-flow part of the pairwise edge flow, the cyclic part (curl plus harmonic) is orthogonal to it, and the solution generalises Borda count to incomplete data. Theorem A(ii) is this orthogonality: with linear g the label term is the inner product of the flow w·(P − ½) with a gradient flow d, so only its divergence, the weighted Borda vector, survives. The triangle flow in A(iii) is a curl basis element, and A(iv) is "a forest carries no cycles". Wills et al.'s triangle-curl (2610.25856) is the same object.
- **Logistic loss: win counts are sufficient.** Bühlmann & Huber 1963 and Joe 1988, as in C1.
- **Borda as row sums of a skew-symmetric aggregate.** Duchi, Mackey, Jordan, "The asymptotics of ranking algorithms", arXiv 1204.1688 (read): §5.1, "the Borda count assigns the scores s = A1". Theorems 2–3 show convex pairwise surrogates Σ h(Y_ij)ϕ(α_i − α_j) are not consistent even under low noise. That is a consistency result for a ranking loss, not a statement about which ϕ reduce to row sums, and no "iff" on ϕ is given.
- **Differential Voting**, arXiv 2601.18824 (read): Table 1 labels logistic, exponential and hinge all "Borda-like scoring", by citation. Its Proposition 1 is per pair only, and the paper says it "does not characterize the multi-alternative aggregation rule". It gives no condition on the loss.

Not found anywhere:

- the statement that a margin loss is Borda-sufficient for every model class **iff** g(x) = f(x) − f(−x) is linear on attained margins;
- the necessity argument (a covered triangle forces g(a) + g(b) = g(a + b));
- the observation that g is odd, so every smooth loss is Borda-sufficient to second order and sees non-BT structure only at cubic order in the margins;
- any numerical or LLM test of mixture versus twin across loss families.

Assessment. The proof is elementary (Hodge orthogonality plus Cauchy's functional equation) and a referee who knows HodgeRank will say sufficiency is immediate. The necessity direction and the cubic-order remark are small, and they are the part I could not find. Defensible wording: "we characterise, within the GPO family, the losses whose population objective is blind to the cyclic (non-BT) part of the preferences", citing Azar et al. and Tang et al. for the squared-loss case, Jiang et al. for the orthogonality, and Differential Voting's Table 1 as the claim being refined. Do not call it a new theorem about Borda count. The practical corollary that corrects a published table (exponential and hinge are Borda-like only at small margins) is the most citable part, and theory.md's own numbers show the effect on win-rate is under one point, which should be stated alongside.

### 2. Loss forms checked against the papers

| theory.md row | Published form | g(x) in theory.md | Status |
|---|---|---|---|
| DPO logistic | Tang Table 1: log(1 + exp(−βρ_θ)), ρ_θ = log-ratio difference to π_ref | −x | correct |
| R-DPO | Park et al. Eq. 9: logistic of margin + α\|y_w\| − α\|y_l\| | −x (shift is antisymmetric, so it is a shift of h) | correct |
| cDPO | Chowdhury et al. Eq. (11), attributed to Mitchell: (1−ε)·L(w,l) + ε·L(l,w) | −(1−2e)x | correct |
| robust DPO | Chowdhury et al., arXiv 2403.00409, Eq. (12): [(1−ε)L(w,l) − εL(l,w)]/(1−2ε) | −x/(1−2e) | correct |
| IPO | Azar et al. Eq. (17): (h_π − τ⁻¹/2)², h_π the log-ratio difference. Tang writes (βρ_θ − 1)²; Chowdhury writes (βh − ½)² | −4c·x | correct; c depends on which scaling is used (1/(2τ), 1 or ½) |
| hinge "SLiC-HF" | Zhao et al., arXiv 2305.10425, Eq. 4: max(0, δ − log P_θ(y⁺\|x) + log P_θ(y⁻\|x)) − λ log P_θ(y_ref\|x), δ = 1. Tang's "SLiC" row is max(0, 1 − βρ_θ) | formula correct | **label needs a fix**, see below |
| truncated quadratic | Tang Table 1: (max(0, 1 − βρ_θ))² | −4x for \|x\| ≤ 1 | correct |
| exponential | Tang Table 1: exp(−βρ_θ) | −2 sinh x | correct |
| savage | Tang Table 1: 1/(1 + exp(βρ_θ))² | −tanh(x/2) | correct |
| sigmoid "ROPO-type" | Liang et al., arXiv 2404.04102, Eq. 11: ℓ_ropo = [4α/(1+α)²]·ℓ_dpo + [4α²/(1+α)²]·σ(−m) | −tanh(x/2) for the σ(−m) term alone | **incomplete**, see below |
| SimPO | Meng et al., arXiv 2405.14734, Eq. (6): −log σ((β/\|y_w\|) log π_θ(y_w\|x) − (β/\|y_l\|) log π_θ(y_l\|x) − γ), no reference model | sp(γ−x) − sp(γ+x) | correct |

I re-derived every g(x) and every entry of the last column by hand; the algebra is right, including 1/6, 1/12 and 0.015 at γ = 0.5.

Rows to change:

1. **SLiC-HF.** The original loss has **no reference policy**: the margin is the raw log-probability difference, and the regulariser is a label-free cross-entropy term (which does not affect Borda-sufficiency). Two consequences. (a) The reference-relative hinge is Tang et al.'s GPO rendering; label the row "hinge: GPO's SLiC; original SLiC-HF uses raw log-probabilities". (b) For original SLiC-HF the margin at initialisation is a difference of whole-sequence log-probabilities, which is usually far above δ = 1, so it starts outside the linear region. "Borda-sufficient while all margins are below δ" then never applies. This is my inference from the formula, not something the paper states.
2. **ROPO.** The full loss mixes the logistic and sigmoid terms, so g(x) = −[4α/(1+α)²]·(x + α·tanh(x/2)), and \|g‴(0)/(6g′(0))\| = α/(24 + 12α): 0.073 at the paper's recommended α = 14, not 1/12. ROPO also filters out the largest-loss samples ("we filter out the N−Nρ samples with the largest losses"), which is a label-dependent weight and puts the full method outside Theorem A's class. The row should say "sigmoid term of ROPO" or give the combined g.
3. **SimPO.** Add that typical values are β = 2.0–2.5 and γ = 0.5–1.5 on a length-normalised margin, so the catalogue's "0.015 at γ = 0.5" is the low end; at γ = 1.5 the ratio is \|σ″(1.5)\|/(6σ(1.5)) ≈ 0.019. SimPO's margin also has no reference, so (0,0) ∈ 𝒜 is not automatic at initialisation; necessity then needs the "constant on 𝒜" form of A(iii).

### 3. The SimPO conflict with C4.1

theory.md is right and C4.1 above is wrong on this point. SimPO's γ sits inside the sigmoid and does not change sign when the label flips, so the two label outcomes cost sp(γ − x) and sp(γ + x), and g is not linear for γ ≠ 0. R-DPO's length term does flip sign with the label, so it is a shift of h and stays linear. Corrected C4.1 list: exactly Borda-sufficient are DPO, R-DPO, AuxDPO, cDPO, robust DPO and IPO; not Borda-sufficient are exponential, savage, ROPO and SimPO with γ ≠ 0; hinge and truncated quadratic are sufficient only while every margin is inside the kink. C4.1's hinge statement ("false once \|d\| > 1") agrees with theory.md.

## Addendum (2026-12-04, after an internal review of theory.md)

Prior art that narrows Theorem A (to be checked against the PDFs before the paper cites them):

- **Bühlmann & Huber (1963), Ann. Math. Statist. 34:501–510, and Huber (1963), same volume 511–520.** Secondary sources (Hamilton, Tawn & Firth, arXiv 2312.13619) list Bühlmann–Huber among the axiomatic derivations of Bradley–Terry; Huber's companion abstract says the row-sum statistic is not sufficient when the outcome distributions are not of the BT form. So, for **likelihood** losses, "labels enter only through win counts iff BT" is classical, in both directions. Theorem A must be presented as extending this to non-likelihood surrogates (hinge, exponential, savage, SimPO-type margins, IPO's squared loss) and to arbitrary policy classes, with the cycle condition.
- **Tang et al., GPO (ICML 2024, arXiv 2402.05749).** They Taylor-expand convex offline losses f around a zero margin: the linear term is the preference term and the quadratic term acts as a regulariser towards the reference. In our language, that already says every smooth loss is Borda-sufficient to second order. What is ours: the exact characterisation, the statement that the first label-sensitive correction is cubic with coefficient g‴(0)/(6g′(0)), and the measured sizes.
- To check: Rajkumar & Agarwal (ICML 2014) on which ranking surrogates are consistent under BT versus other pairwise models, and Duchi, Mackey & Jordan (ICML 2010) on the consistency of ranking surrogates. Both may contain a "surrogate depends only on win counts" statement.

Sources: https://arxiv.org/html/2312.13619v2 ; https://www.projecteuclid.org/euclid.aoms/1177704162 ; https://arxiv.org/abs/2402.05749
