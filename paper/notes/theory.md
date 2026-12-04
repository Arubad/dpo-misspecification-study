# Theory notes: what DPO sees of a misspecified annotator

Date: 2026-12-04. Companion to `tabular_testbed.md` (empirics) and `literature_audit.md` (prior art).
Every numerical claim below is reproduced by a script in `paper/notes/theory_checks/` (CPU, each under one minute); their full outputs are in `theory_checks/outputs/`. Run from the repo root, e.g. `.venv/bin/python paper/notes/theory_checks/check_lossclass.py`.

**Status of each result.**

| | Result | Status |
|---|---|---|
| Thm A | A pairwise loss sees labels only through weighted Borda scores for every policy class iff its odd part is linear (A-universal); on a given class, iff the odd part sums to a constant around every covered cycle (A-class); for analytic losses one open set of attained margins already forces linearity (A-analytic) | **Organising result, restated 2026-12-04 after internal review** (see "Restatement" below). Its likelihood special case overlaps Bühlmann & Huber (1963), whose characterisation (row sums sufficient iff BT) must be checked against the paper, and the local version overlaps GPO's Taylor analysis (Tang et al. 2024). New: non-likelihood surrogates, arbitrary policy classes, the cycle condition, and the catalogue. Proved; verified numerically. |
| T1 | DPO's Borda sufficiency, the weight-matched twin, ε as an entropy gap, finite-sample version | Mathematics **known** (Bühlmann & Huber 1963; Joe 1988; Siththaranjan; Procaccia; Shirali). Stated as the logistic special case of Thm A. The subsampling quantification and the "80 % trees" remark are specific to this design. |
| T2 | Mixture target is a Borda-map mean; closed-form tilt; loss shape; ε scaling; three ε–loss dissociations | Derived here; closed forms are approximations with stated assumptions, checked numerically. |
| T3 | Length: optimum, ratio invariance, saturation formula | Optimum is a corollary of Rafailov et al.; the saturation formula and the ratio-invariance argument are derived here. |
| T4 | Gap identity; DPO vs best-in-class as two projections; AuxDPO = natural-gradient point | Identity is standard; AuxDPO closed form is consistent with Gopalan et al. Prop. 9 (large β). Local (quadratic-regime) statements are marked. |
| T5 | What does and does not break the twin identity | Derived here; sizes measured. |

Theorem numbers of other papers are quoted from `literature_audit.md` and have not been re-checked against the PDFs. Statements about SLiC-HF, GPO, ROPO, SimPO and f-DPO loss forms are from memory and must be checked before they are printed.

---

## 0. Setup and notation

- Prompts x with weights ρ(x). Each prompt has a finite response set {1..K}. (K = 4 cached responses in the LLM study.)
- Scores h_θ(x, i), any parametrisation. For DPO, h_θ(x,i) = β[log π_θ(i|x) − log π_ref(i|x)]. Margins d_ij = h_i − h_j.
- Label distribution P_ij = P(i ≻ j | x), with P_ji = 1 − P_ij.
- Pair weights w_ij = w_ji ≥ 0, **not depending on the label** (how often pair {i, j} is trained on).
- Weighted Borda score b_i = Σ_j w_ij P_ij, and W_i = Σ_j w_ij.
- σ is the logistic function, sp(x) = log(1 + eˣ).
- Annotator of the study (`src/prefgen/annotate.py`): P_ij = (1−m) σ(Δ₁) + m σ(Δ₂), with Δ₁ = s(a_i − a_j) + γ(L_i − L_j), Δ₂ = Δ₁ + sλ(f_i − f_j), where a = z(r\*), f = z(sentiment), L = token length. Flip noise maps P to η + (1−2η)P.
- BT projection (`src/analysis/epsilon.py`): r_proj = argmin_r Σ_{i<j} v_ij KL(P_ij ‖ σ(r_i − r_j)), and ε is the minimum divided by the number of pairs. **The code uses v ≡ 1 over all 6 pairs of the prompt.** The twin is Q_ij = σ(r_proj,i − r_proj,j).

---

## Theorem A. Which pairwise losses can see non-BT structure

Consider any loss of the form

  L_f(θ; P) = Σ_x ρ(x) Σ_{i<j} w_ij [ P_ij f(d_ij) + P_ji f(−d_ij) ],  f continuous.

Write g(x) = f(x) − f(−x) (twice the odd part of f) and f̄(x) = [f(x) + f(−x)]/2.

**(i) Decomposition.** L_f(θ; P) = Σ_x ρ Σ_{i<j} w_ij f̄(d_ij) + Σ_x ρ Σ_{i<j} w_ij (P_ij − ½) g(d_ij). Labels enter only the second sum.

**(ii) Sufficiency.** Let 𝒟 be the set of margins d_ij(θ) attained over all θ, x and pairs with w_ij > 0. If g(x) = −c·x for all x ∈ 𝒟, then

  L_f(θ; P) = Φ(θ) − c Σ_x ρ(x) Σ_i h_θ(x,i) [b_i(x) − W_i(x)/2],  Φ(θ) = Σ_x ρ Σ_{i<j} w_ij f̄(d_ij).

So the loss, and its gradient at every θ, depend on P only through the weighted Borda vectors b(x). This holds for every parametrisation h_θ, including parameters shared across prompts.

**(iii) Necessity.** Say L_f is *Borda-sufficient on a class* if L_f(θ; P) − L_f(θ; P′) is constant in θ whenever P and P′ have equal weighted Borda vectors. Suppose some prompt x₀ with ρ(x₀) > 0 has three responses 1, 2, 3 with w₁₂, w₂₃, w₁₃ > 0 (a covered triangle), and let 𝒜 ⊂ ℝ² be the set of attained (d₁₂(θ), d₂₃(θ)). Then Borda-sufficiency implies

  g(a) + g(b) − g(a + b) is constant on 𝒜.

If 𝒜 contains (0,0) (true for DPO: the reference policy has all margins zero) the constant is 0. If moreover 𝒜 ⊇ {(a,b): |a|, |b|, |a+b| ≤ R} (the class can realise every small margin configuration on one covered triangle; a free logit per response suffices), then g is linear on [−R, R].

**(iv) Without a covered cycle nothing can be seen.** If the graph of pairs with w_ij > 0 is a forest in every prompt, every loss is trivially Borda-sufficient, because equal weighted Borda then forces P = P′ on the covered pairs.

*Proof.* (i) P f(d) + (1−P) f(−d) = f̄(d) + (P − ½)[f(d) − f(−d)].

(ii) Σ_{i<j} w_ij (P_ij − ½)(h_i − h_j) = Σ_i h_i Σ_{j≠i} w_ij (P_ij − ½) = Σ_i h_i (b_i − W_i/2), using P_ji − ½ = −(P_ij − ½). Multiply by −c.

(iii) Take P interior and t small. Define D on x₀ by w₁₂D₁₂ = w₂₃D₂₃ = t, w₁₃D₁₃ = −t (a unit flow round the triangle), D = 0 elsewhere, P′ = P − D. At each node the weighted sum Σ_j w_ij D_ij is t − t = 0, so P and P′ have equal weighted Borda. By (i), L_f(θ;P) − L_f(θ;P′) = ρ(x₀) t [g(d₁₂) + g(d₂₃) − g(d₁₃)] = ρ(x₀) t [g(a) + g(b) − g(a+b)] with (a,b) = (d₁₂, d₂₃), since d₁₃ = a + b. Constancy in θ gives the claim. With (0,0) ∈ 𝒜 and g(0) = 0 the constant is 0, so g(a+b) = g(a) + g(b) whenever |a|,|b|,|a+b| ≤ R. A continuous function additive on such a domain is linear: g(kx) = k g(x) for integers k with |kx| ≤ R by induction, hence g(qx) = q g(x) for rationals, hence g(x) = x g(R)/R by continuity.

(iv) A flow with zero divergence at every node of a forest is zero (peel leaves). ∎

**Remarks on the hypotheses.**
- *Richness is needed for necessity.* If the class cannot separate two of the three responses (d₂₃ ≡ 0), then g(a) + g(0) − g(a) = 0 for every g, and every loss is Borda-sufficient on that triangle. In general the exact condition is the cycle condition: for every covered cycle, Σ_k g(d_k) is constant over attained margins. Sufficiency needs no richness.
- *Only the odd part matters.* Two losses with the same g see the labels identically (savage and sigmoid losses below).
- *Label-independent, symmetric weights are essential.* A loss whose pair weight depends on which response won is outside the class.
- *Local version.* For smooth f, g(x) = g′(0)x + g‴(0)x³/6 + O(x⁵): there is never a quadratic term. So every smooth loss is Borda-sufficient to second order in the margins. Non-BT structure is visible only at cubic order, with relative size

  ‖∇L(P) − ∇L(P′)‖ / ‖label-dependent part of ∇L(P)‖ ≈ |g‴(0) / (6 g′(0))| · E[d²] · χ,  χ = ‖P − P′‖ / ‖P − ½‖ (A.1)

  (an order-of-magnitude estimate, not a bound; it ignores the fourth-moment factor of d).

**Restatement (2026-12-04, after an internal review of the statement above).** The proof of (iii) is correct, but the headline mixed a class-specific hypothesis ("attained margins") with a universal quantifier, and the hexagon hypothesis in (iii) is stronger than needed. The results proved are:

- **A-universal.** L_f is Borda-sufficient for every policy class, every label-independent weighting and every P iff g is linear on ℝ. (*If*: (ii). *Only if*: the free-logit class on one covered triangle attains every (a, b) ∈ ℝ², so by (iii) g is additive on ℝ and, being continuous, linear.)
- **A-class.** On a given class, with P interior (0 < P_ij < 1 on the covered pairs, so that P′ = P − D in (iii) is a valid label distribution), L_f is Borda-sufficient iff, for every covered cycle, Σ_k ±g(d_k(θ)) (signs following the cycle's orientation) is constant in θ. (*Only if*: (iii) for triangles, and the same flow argument on any cycle. *If*: the difference L_f(P) − L_f(P′) for equal Borda is a sum over a cycle basis of such terms, because the difference P − P′ is a circulation, and every circulation is a combination of cycle flows.)
- **A-analytic.** If g is C¹, θ ↦ h_θ is C¹, and the attained set 𝒜 of (d₁₂, d₂₃) on one covered triangle contains an open set U (implied by a rank-2 Jacobian of θ ↦ (d₁₂, d₂₃) at one θ), Borda-sufficiency forces g′(a) = g′(b) = g′(a + b) on U, so g is affine on the projections of U. If f is real-analytic (exponential, savage, sigmoid, SimPO-type), g is then affine on ℝ and, being odd, linear. **So an analytic loss with nonlinear odd part sees non-BT structure on every class rich enough to move two margins of one triangle independently, at some θ.** This replaces the hexagon hypothesis of (iii), which is unverified for LoRA.
- **Piecewise-linear g is the exception.** For the hinge, g(x) = −(δ + x) for x > δ, so on a triangle with a, b > δ (all three margins past the kink, same orientation), g(a) + g(b) − g(a + b) = −δ: a constant, and the loss is blind again. The hinge sees non-BT structure only through triangles whose margins straddle ±δ. The catalogue row and prediction L3 are corrected accordingly.
- **(A.1) is a heuristic,** an order-of-magnitude estimate verified only for rms margin ≤ 0.3 (table below); it is not part of the theorem. **LLM check (L1, notebook 12, seed-0 baseline adapter, 100 prompts, all 6 pairs; `paper/notes/data/nb12/`):** logistic mixture-vs-twin ratio 2.6e-9 / 2.2e-9 (m = 0.5 / 0.8; the theorem, to float precision); exponential 1.6e-3 / 1.0e-3, inside the registered 1e-4 to 4e-3 but 5.0× / 5.5× above (A.1)'s 3.3e-4 / 1.8e-4 (rms margin 0.24, χ = 0.035 / 0.020); sigmoid 0.48× the exponential in both cells (predicted 0.50); hinge 9e-6 / 6e-6 with 0.17 % of margins past 1. The exact parts of Thm A and the loss-shape ratios hold, (A.1)'s χ-scaling holds within 10 %, and its absolute constant is off by about 5 on the LLM although it was within 2 on the testbed. A likely cause, untested: (A.1) averages d² uniformly over pairs, while the gradient norm weights pairs by ‖∇d‖, which in an LLM varies with the pair's length and margin, so a ‖∇d‖-weighted E[d²] is the right input.
- **What the trained cells test.** With 3 of 6 pairs subsampled per prompt, about 80 % of prompts' covered graphs are trees (T1), on which every loss is blind (iv). The trained mixture-vs-twin cells therefore test Theorem A in expectation over subsampling only; the all-6-pair gradient diagnostic (L1, notebook 12) is the direct test.

**Catalogue.**

| Loss on the margin | g(x) | Borda-sufficient | \|g‴(0)/(6g′(0))\| |
|---|---|---|---|
| logistic, sp(−x): DPO; R-DPO and AuxDPO (logistic in h − α·len, h + δ) | −x | exactly | 0 |
| label smoothing / cDPO, (1−e)sp(−x) + e·sp(x) | −(1−2e)x | exactly | 0 |
| unbiased robust DPO (Chowdhury et al.), [(1−e)ℓ(x) − eℓ(−x)]/(1−2e) | −x/(1−2e) | exactly | 0 |
| squared, (x − c)²: IPO | −4c·x | exactly | 0 |
| hinge, max(0, δ − x): SLiC-HF | −2x for \|x\| ≤ δ, then −(δ + \|x\|)·sign x | except on covered triangles whose margins straddle ±δ (blind while all margins are below δ, and again on triangles with all margins past δ) | 0 (kink at δ) |
| truncated quadratic, max(0, 1 − x)²: GPO | −4x for \|x\| ≤ 1 | only while margins are below 1 | 0 (kink at 1) |
| exponential, e^{−x}: GPO | −2 sinh x | no | 1/6 |
| savage 1/(1+eˣ)² (GPO) and sigmoid σ(−x) (the bounded term in ROPO-type robust losses) | −tanh(x/2) for both | no | 1/12 |
| logistic with a symmetric target margin, sp(γ − x): SimPO-type | sp(γ−x) − sp(γ+x) | no for γ ≠ 0 | \|σ″(γ)\|/(6σ(γ)); 0.015 at γ = 0.5 |

Two corrections to `literature_audit.md` C4.1 follow from the table: (1) a SimPO-type target margin inside the logistic makes the loss **not** Borda-sufficient (the squared loss tolerates a margin, the logistic does not); (2) the hinge is exactly Borda-sufficient except on triangles whose margins straddle the kink at δ, so "Borda-like" for hinge and exponential losses (Differential Voting, Table 1) is right only at small margins. Losses with one-sided terms (DPOP, Cal-DPO, BCO) are not functions of the margin alone and fall outside the theorem.

**Consequence (mixture vs twin).** Let Q be the BT projection of P computed with the training weights. For any loss with linear g (DPO, IPO, cDPO, R-DPO, AuxDPO), P and Q give the same population loss up to a constant, at every θ, for every policy class: the non-BT residual ε, and the triangle-curl of Wills et al., are invisible to training. For losses with nonlinear g the difference is ρ Σ w_ij (P_ij − Q_ij) g(d_ij), which is first order in the residual P − Q (so order √ε) and third order in the margins.

**In which direction does a nonlinear g move the policy relative to r\*?** No general sign. At the tabular optimum with m = 0.5 the exponential loss does slightly better on the mixture than on its twin and the hinge slightly worse, but the exponential's sign reverses at m ≤ 0.35 (table below). Weighting experiments (T5, check E) show that up-weighting well-separated pairs raises the tilt and up-weighting close pairs lowers it, so the effect depends on where the residual P − Q sits relative to the margins. I could not prove a direction and do not claim one.

**Numerical check** (`check_lossclass.py`; repo annotator and repo twin, m = 0.5, λ = 1, P = 500; entries are ‖∇L(P_mix) − ∇L(P_twin)‖ / ‖∇L(P_mix) − ∇L(P ≡ ½)‖):

| loss | linear, β = 0.1 | MLP, β = 0.1 | tabular h = 0.1·r_proj | h = 0.3·r_proj | h = r_proj |
|---|---|---|---|---|---|
| rms margin | 0.096 | 0.237 | 0.253 | 0.760 | 2.53 |
| (A.1) for exponential, χ = 0.092 | 1.4e-4 | 8.6e-4 | 9.9e-4 | 8.9e-3 | 9.9e-2 |
| logistic (DPO) | 4e-11 | 6e-11 | 1e-9 | 1e-9 | 1e-9 |
| label-smoothed (cDPO) | 4e-11 | 6e-11 | 1e-9 | 1e-9 | 1e-9 |
| squared (IPO) | 4e-11 | 6e-11 | 1e-9 | 1e-9 | 1e-9 |
| truncated quadratic | 4e-11 | 6e-11 | 6e-9 | 4.7e-4 | 8.4e-3 |
| hinge (SLiC) | 4e-11 | 6e-11 | 8e-8 | 3.6e-3 | 3.3e-2 |
| exponential | 2.5e-4 | 1.5e-3 | 7.2e-4 | 4.0e-3 | 3.2e-4 |
| savage | 1.3e-4 | 7.2e-4 | 3.9e-4 | 3.8e-3 | 4.9e-2 |
| sigmoid | 1.3e-4 | 7.2e-4 | 3.9e-4 | 3.8e-3 | 4.9e-2 |
| logistic + margin 0.5 | 2.3e-5 | 1.3e-4 | 7.0e-5 | 5.9e-4 | 3.6e-3 |

The linear-g losses are zero to solver precision. The hinge and truncated quadratic are zero until margins pass 1. Savage and sigmoid coincide (same g). At small margins exponential : savage : margin-logistic = 1 : 0.50 : 0.092, against the predicted 1 : 0.50 : 0.092 from the last column of the catalogue. (A.1) is right within a factor 2 for rms margin ≤ 0.3 and fails at large margins, as a cubic expansion must.

Tabular population optimum per loss (P = 1500, β = 0.1, policy π ∝ π_ref·exp(h/β); hinge solved approximately with a 1e-3 ridge):

| loss | λ | tilt mixture / twin | win-rate mixture / twin | mixture − twin (win) | well-specified win |
|---|---|---|---|---|---|
| logistic (DPO) | 1 | 0.401 / 0.401 | 0.8062 / 0.8062 | 0.0000 | 0.8607 |
| squared (IPO) | 1 | 0.426 / 0.426 | 0.7941 / 0.7941 | 0.0000 | 0.8374 |
| truncated quadratic | 1 | 0.418 / 0.419 | 0.7970 / 0.7970 | 0.0000 | 0.8424 |
| hinge | 1 | 0.457 / 0.442 | 0.7986 / 0.8004 | −0.0018 | 0.8540 |
| exponential | 1 | 0.392 / 0.401 | 0.8018 / 0.8004 | +0.0015 | 0.8483 |
| logistic + margin 0.5 | 1 | 0.406 / 0.405 | 0.8068 / 0.8072 | −0.0004 | 0.8635 |
| logistic (DPO) | 2 | 0.606 / 0.606 | 0.7656 / 0.7656 | 0.0000 | 0.8607 |
| hinge | 2 | 0.742 / 0.698 | 0.7510 / 0.7582 | −0.0072 | 0.8540 |
| exponential | 2 | 0.586 / 0.606 | 0.7625 / 0.7579 | +0.0047 | 0.8483 |
| logistic + margin 0.5 | 2 | 0.618 / 0.615 | 0.7658 / 0.7672 | −0.0014 | 0.8635 |

Exponential loss, λ = 1, mixture − twin win-rate at m = 0.1 / 0.2 / 0.35 / 0.5: −0.0004 / −0.0007 / −0.0001 / +0.0015 (ε = 0.0006 / 0.0014 / 0.0023 / 0.0029).

**What this says in plain terms.** Even where ε is visible (nonlinear g, converged tabular policy, margins up to 5), its effect on win-rate is at most 0.7 points, against 5 to 10 points of target shift. ε matters for the choice of loss in principle and almost not at all in size.

**Minimal LLM test, and the predicted effect size.**
1. *Gradient diagnostic (recommended; no training, no seeds).* At the trained well-specified checkpoint, compute the full-batch gradient with soft labels P_mix and P_twin over all 6 pairs of the cached prompts, for the logistic and the exponential loss, and report the ratio in the table above. Prediction: logistic ratio at float32 noise level (below 1e-5); exponential ratio ≈ χ·E[d²]/6 within a factor 2, with χ and E[d²] measured on the same pass. With one-epoch margins of β·|Δ log-ratio| ≈ 0.1 to 0.5 this is 1e-4 to 4e-3. Cost: two forward-backward passes over the cache.
2. *Trained cell (not recommended on this budget).* Exponential-loss DPO on mixture m = 0.5, λ = 2 against its twin, 3 seeds, all 6 pairs. Predicted mixture − twin win-rate: |Δ| ≤ 0.5 points (the converged tabular value is +0.47; one epoch of LoRA has margins about 10× smaller, and the effect is cubic in the margin), far below the ±3-point resolution of 300 prompts × 3 seeds. A null there would not test the theorem. If it is run anyway, raise β to 0.5 so margins are larger, and use `rank_acc_majority` and `implied_tilt_f` (predicted tilt difference at convergence −0.02) as the readouts.

---

## T1. The logistic case: DPO, the twin, and ε

### T1.1 Statement (known mathematics, restated)

For DPO, f(x) = sp(−x), so g(x) = −x on all of ℝ and

  L_DPO(θ; P) = Σ_x ρ Σ_{i<j} w_ij log 2cosh(d_ij/2) − Σ_x ρ Σ_i h_θ(x,i) [b_i(x) − W_i(x)/2].

This is the sufficiency of win counts for the Bradley–Terry likelihood (Bühlmann & Huber 1963) with scores h_θ. The optimum-level, ordinal version is Siththaranjan et al. Thm 3.1; the weighted cardinal version for an unrestricted reward is Procaccia et al. Thm 2.3 / 4.2; for DPO, Shirali et al. Prop. 4.2. **Do not present it as new.** What the form above adds is only that it is written for an arbitrary policy parametrisation at every θ, which is immediate. Its use here is the experimental consequence (the twin control) and the complement to Wills et al.: their irreducible logistic-risk floor is the θ-independent constant, so it cannot move the policy.

Verified: |L − (Φ − ⟨b − W/2, h⟩)| = 0 for an MLP policy with uneven weights (`check_t1_sampling.py` A).

### T1.2 The projection preserves the weighted Borda vector of its own weights, and only that one

**Proposition.** r_v = argmin_r Σ_{i<j} v_ij KL(P_ij ‖ σ(r_i − r_j)) satisfies Σ_j v_ij σ(r_v,i − r_v,j) = Σ_j v_ij P_ij for all i. Hence the twin Q_v has the same v-weighted Borda as P. For training weights w,

  L_DPO(θ; P) − L_DPO(θ; Q_v) = const − Σ_x ρ Σ_{i<j} (w_ij − c_x v_ij)(P_ij − Q_v,ij) d_ij(θ)  for any constants c_x,

which, for a fixed P, vanishes for all θ and all classes iff Σ_j w_ij (P_ij − Q_v,ij) = 0 at every response i (zero divergence of the flow w(P − Q_v); w ∝ v guarantees it), and vanishes for every P iff w ∝ v per prompt. (Corrected 2026-12-04 after an internal audit: the earlier "iff w ∝ v" for a single P was wrong; for K = 4 there are positive non-proportional w that work for a given P. For every P: interior P = σ(r_i − r_j) + e with e a small v-weighted cycle flow has Q_v = σ(r_i − r_j), so P − Q_v = e fills a neighbourhood of the v-cycle space, and an edge-wise rescaling w/v keeps every triangle cycle divergence-free only if it is constant on the triangle; triangles of the complete graph share edges.)

*Proof.* The objective is convex in r with gradient Σ_j v_ij(σ(r_i − r_j) − P_ij) (this is the `grad` line of `bt_projection_one_prompt`). The difference formula is T1.1 applied to P and Q_v, subtracting c_x times the identity Σ_{i<j} v_ij (P_ij − Q_ij) d_ij = 0. ∎

Joe (1988): Q_v is also the maximum-entropy pairwise distribution with those Borda scores. A consequence worth using:

**Proposition (ε is an entropy gap).** With H the binary entropy, Σ_{i<j} v_ij KL(P_ij ‖ Q_ij) = Σ_{i<j} v_ij [H(Q_ij) − H(P_ij)]. For the repo's uniform v: ε = mean over pairs of H(Q) − H(P).

*Proof.* KL(P‖Q) = −H(P) − P log Q − (1−P) log(1−Q) and H(Q) = −Q log Q − (1−Q) log(1−Q), so KL(P‖Q) − [H(Q) − H(P)] = −(P − Q) logit(Q) = −(P − Q)(r_i − r_j). Summing with weights v gives −Σ_i r_i Σ_j v_ij (P_ij − Q_ij) = 0. ∎

So the twin's labels are exactly 6ε nats per prompt noisier than the mixture's and identical in what DPO can use. Also, by Pinsker, Σ_{i<j}(P_ij − Q_ij)² ≤ 6ε/2 = 3ε per prompt.

Verified (`check_t1_sampling.py` A, B): projection with the training weights gives weighted-Borda difference 4e-15 and relative gradient difference 1e-16; projection with other weights gives relative gradient difference 2e-3 to 3e-3 (uniform vs log-normal weights of SD 1). ε equals the entropy gap to 5e-16 per prompt; mean Σd² = 0.0047 ≤ 3ε = 0.0088 (m = 0.5, λ = 1).

### T1.3 Finite samples: the exact sufficient statistic

For a dataset of labelled pairs, with S_x the multiset of pairs of prompt x that were sampled and y_c ∈ {0,1} the label of pair c = (i,j) (1 if i won),

  L̂(θ) = Σ_x Σ_{c∈S_x} log 2cosh(d_c/2) − Σ_x Σ_i h_θ(x,i) · n_i(x),  n_i = (wins of i − losses of i)/2 within S_x.

**The empirical DPO loss depends on the labels only through each response's net win count within the sampled pairs**, given which pairs were sampled. This is exact, for any policy class. (Same algebra as T1.1 with P replaced by y.) Two datasets with the same sampled pairs and the same per-response win counts give identical losses even if individual labels differ.

### T1.4 The repo's twin projects over 6 pairs and trains on a random 3: what that costs

Training draws n = 3 of the M = 6 pairs per prompt uniformly without replacement (`src/train/pairs.py`), and the twin uses the same subsample and the same uniforms (common random numbers). The expected weights are uniform, so the identity holds **in expectation over the subsample**, not for the realised pairs.

**Proposition.** For one prompt let g_c = ∇_θ d_c, D_c = P_c − Q_c, and let G(P) = Σ_{c∈S}(y_c − ½) g_c be the label-dependent part of the score. Under common random numbers,

  E[G(P) − G(Q)] = (n/M) Σ_c D_c g_c = 0,
  Cov[G(P) − G(Q)] = (n/M) Σ_c |D_c|(1 − |D_c|) g_c g_cᵀ + [n(M−n)/(M(M−1))] Σ_c D_c² g_c g_cᵀ.

For n = 3, M = 6 the factors are ½ and 0.3. The first term is label disagreement between the arms; the second is the dependence on which pairs were drawn, and by Pinsker its trace is at most 0.9·ε·max_c‖g_c‖².

*Proof.* Σ_c D_c g_c = ∇ Σ_c D_c d_c = ∇ Σ_i h_i Σ_j D_ij = 0. Under common uniforms y^P_c − y^Q_c is sign(D_c) with probability |D_c| and 0 otherwise, independent across pairs given S. Conditional on S the mean is Σ_{c∈S} D_c g_c; its covariance over S is the without-replacement formula applied to the vectors a_c = D_c g_c, whose mean is 0. Add the expected conditional variance. ∎

Numbers (`check_t1_sampling.py` C; linear policy over [r\*, f, len], P = 2000):

| | E\|D\| | Var of score difference, MC / theory | of which subsampling | one-arm label-noise variance | ratio (independent draws would give 2.0) |
|---|---|---|---|---|---|
| m = 0.5, λ = 1 | 0.018 | 5.42 / 5.70 | 0.19 | 28.8 | 0.20 |
| m = 0.5, λ = 2 | 0.038 | 11.4 / 11.0 | 0.60 | 33.2 | 0.33 |
| m = 0.2, λ = 2 | — | 6.6 / 6.9 | 0.24 | 31.0 | 0.22 |

Reading: the mixture-minus-twin gradient has mean zero and a standard deviation about √0.2 ≈ 0.45 (λ = 1) of one arm's own label noise; the part due to the 3-of-6 mismatch is under 2 % of one arm's label noise. The rms difference is 0.9 % (λ = 1) to 1.3 % (λ = 2) of the gradient signal at P = 2000 prompts and shrinks as P^{−1/2}. Common random numbers reduce the SD of the comparison by about 3× relative to independent label draws.

**A structural remark about this design.** Of the 20 three-pair subsets of the 6 pairs on 4 responses, 16 are spanning trees and 4 are triangles. On a tree any labels are BT-consistent for that prompt. So on 80 % of prompts the trained pairs carry no within-prompt evidence of non-BT structure at all; the model can only detect it on the 20 % of prompts whose three pairs close a cycle, or across prompts through shared parameters.

**Where the realised-pair mismatch does bite.** A policy that can fit each prompt separately fits logit(P) on tree edges for the mixture and r_proj differences for the twin. These differ at first order in D; the average over subsamples cancels at first order and leaves a second-order term. Tabular policy, exact soft labels on the realised 3 pairs, no label noise (`check_t1_sampling.py` D, P = 4000, 5 subsample draws):

| | win, mixture | win, all-6 twin | mixture − twin | rms(h_mix − h_twin) |
|---|---|---|---|---|
| m = 0.5, λ = 1 | 0.7897 | 0.7904 | −0.0007 ± 0.0003 (SE) | 0.26 |
| m = 0.5, λ = 2 | 0.7388 | 0.7438 | −0.0049 ± 0.0006 (SE) | 0.45 |

So for a memorising policy the mixture is worse than its all-pairs twin by 0.07 to 0.5 points. Shared parameters average this away (testbed T4: linear and MLP, |Δ| < 0.001). An LLM after one epoch is far from memorising, so the predicted LLM effect is zero. To make the identity exact for realised pairs, train the mixture-vs-twin cells on all 6 pairs; a twin projected on the realised 3 pairs would be exact too but is useless as a control, because on 80 % of prompts it equals the mixture.

---

## T2. What a mixture does to the target

Throughout, per prompt, F(r)_i = Σ_{j≠i} σ(r_i − r_j) is the (uniform-weight) Borda map of a BT reward. F is the gradient of a convex function, strictly monotone on mean-zero vectors, so F⁻¹ exists there.

### T2.1 The target is a Borda-map mean of the annotators' rewards

**Proposition.** For annotators r_k with masses w_k, the BT projection is r_proj = F⁻¹(Σ_k w_k F(r_k)), per prompt. When all reward differences are small (σ linear), F is affine and r_proj = Σ_k w_k r_k = s·a + mλ·s·f: the tilt coef_f / coef_r\* is exactly mλ.

*Proof.* Borda matching (T1.2) reads F(r_proj) = Σ_j P_ij = Σ_k w_k F(r_k)_i. For small differences σ(x) ≈ ½ + x/4 and F(r)_i ≈ (K−1)/2 + (K/4)(r_i − r̄). ∎

At s = 2 the differences are not small (SD of s(a_i − a_j) is 2.8), and both the tilt and the r\* coefficient deviate from the linear prediction. The two deviations have different causes.

### T2.2 First order in m, exact in the nonlinearity

**Proposition.** r_proj = s·a + m·ρ + O(m²), where ρ solves L₀ρ = c with L₀ the graph Laplacian with edge weights σ′(s(a_i − a_j)) and c_i = Σ_j [σ(Δ₂,ij) − σ(Δ₁,ij)].

*Proof.* Differentiate F(r_proj(m)) = (1−m)F(r₁) + mF(r₂) at m = 0; DF(r₁) = L₀. ∎

If additionally sλ|f_i − f_j| is small, c = sλ·L₀f and ρ = sλ·f, giving tilt mλ. Otherwise the two sides saturate differently: L₀ is small on pairs the majority has already decided (σ′ small), while c is not, so ρ is *amplified* there. Numerically the slope of the tilt at m = 0 is 1.25 for λ = 1 and 2.51 for λ = 2 (ρ(r\*, f) = 0), and the r\* coefficient falls at relative rate −1.28 per unit m. So at the optimum the tilt starts above mλ and is concave in m.

### T2.3 The tilt of the Borda vector (DPO's gradient direction at initialisation), in closed form

By T1.1 the gradient at h = 0 is the centred Borda vector. Its regression on (a, f) has a closed form.

**Proposition (large K, Gaussian attributes, probit approximation σ(x) ≈ Φ(x√(π/8))).** Let v₁ = 1, v₂ = 1 + 2λρ + λ² with ρ = corr(a, f), and D_k = √(1 + (π/4)s²v_k). Then the within-prompt regression of the Borda vector on (a, f) has

  tilt_B(m) = mλ / [(1−m)·D₂/D₁ + m],  coef_r\*(m)/coef_r\*(0) = (1−m) + m·D₁/D₂.

*Proof.* For large K the Borda score of an item under annotator k is B_k(r_k) = E σ(r_k − r′) with r′ ~ N(0, s²v_k), which is Φ(κr_k/√(1 + κ²s²v_k)), κ² = π/8. By Stein's lemma (Brillinger 1982 for single-index models with Gaussian regressors), the population regression of B_k(r_k) on (a, f) equals E[B_k′]·Σ⁻¹Cov((a,f), r_k) = E[B_k′]·s·(1, λ_k), for any correlation ρ. E[B_k′] = (κ/√(2π))/√(1 + 2κ²s²v_k). Mix with weights (1−m, m) and take the ratio. ∎

For s = 2, λ = 1, ρ = 0: D₂/D₁ = 1.326. The tilt is *below* mλ and convex in m: the minority annotator's labels are spread over a larger reward range (variance 1 + λ² instead of 1), so its Borda scores are more compressed per unit of reward.

### T2.4 Comparison with the testbed

`check_t2_mixture.py`, P = 20 000, ρ(r\*, f) = 0, λ = 1:

| m | tilt at optimum (r_proj) | tilt of Borda vector | closed form T2.3 | naive mλ | testbed T3 | coef_r\* rel., optimum | coef_r\* rel., Borda | closed form |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.052 | 0.040 | 0.038 | 0.05 | — | 0.955 | 0.988 | 0.988 |
| 0.1 | 0.096 | 0.079 | 0.077 | 0.10 | 0.09 | 0.926 | 0.976 | 0.975 |
| 0.2 | 0.177 | 0.161 | 0.159 | 0.20 | 0.17 | 0.887 | 0.952 | 0.951 |
| 0.35 | 0.292 | 0.291 | 0.289 | 0.35 | 0.29 | 0.853 | 0.915 | 0.914 |
| 0.5 | 0.408 | 0.432 | 0.430 | 0.50 | 0.41 | 0.839 | 0.879 | 0.877 |
| 1.0 | 1.000 | 1.001 | 1.000 | 1.00 | — | 1.000 | 0.758 | 0.754 |

The closed form matches the Borda-vector tilt within 0.005 at K = 4, also for ρ = ±0.3 and λ = 2 (full output). The optimum tilt reproduces the testbed's 0.09 / 0.17 / 0.29 / 0.41.

**Why the testbed's tilt is sublinear.** Two separate effects. (1) At the level of Borda scores the minority's contribution is down-weighted by D₁/D₂ = 0.75 (T2.3), which alone gives 0.077 / 0.159 / 0.289 / 0.430. (2) Inverting F to get the optimum amplifies the tilt at small m (slope 1.25, T2.2) and the amplification fades as m grows, which bends the curve the other way. The optimum tilt is concave, the Borda-vector tilt is convex, and they cross near m = 0.35. A training run moves from the second toward the first, so the predicted implied tilt for an early-stopped policy lies **between the two columns**: a band of width at most 0.03 for m ≤ 0.5 at λ = 1.

Other settings at m = 0.5 (optimum / Borda): λ = 2, ρ = 0: 0.61 / 0.68; λ = 1, ρ = +0.3: 0.36 / 0.40; λ = 1, ρ = −0.3: 0.46 / 0.47.

### T2.5 Win-rate loss as a function of the tilt and of corr(r\*, f)

Two regimes, depending on how far the policy has moved from the reference.

**(a) Near the reference (small signal).** For a policy π = π_ref·exp(h/β)/Z with small h/β, the r\* gain is E_x Cov_{π_ref}(a, h)/β and KL(π‖π_ref) ≈ E_x Var_{π_ref}(h)/(2β²). So at a fixed KL budget the gain is proportional to the correlation of h with a. For h ∝ a + τf this is

  gain(τ)/gain(0) = cos(τ) := (1 + τρ)/√(1 + 2τρ + τ²),  relative loss ≈ τ²(1−ρ²)/2 for small τ.

The loss is second order in the tilt because moving along f costs budget but, to first order, no r\*. Check: the ratio computed exactly from r_proj and from the Borda vector, against cos(τ):

| m (λ = 1, ρ = 0) | from r_proj | from Borda vector | cos(τ) |
|---|---|---|---|
| 0.2 | 0.979 | 0.991 | 0.985 |
| 0.5 | 0.915 | 0.919 | 0.926 |
| 1.0 | 0.703 | 0.691 | 0.707 |

With ρ = −0.3 at m = 0.5: 0.877 / 0.891 / 0.892; with ρ = +0.3: 0.947 / 0.943 / 0.955.

**(b) At the optimum with small β (nearly deterministic policy).** The policy picks close to argmax_i(a_i + τf_i). It loses when the top two responses by r\* swap. With g the r\*-gap of the top two (density p_g(0) at zero; 1.03 for K = 4 standard normals), ℓ the reference log-odds between them, Δ their f-difference, and c_a the r\* coefficient of the target:

  loss(τ) ≈ p_g(0)·(1/K)·(β/c_a)·E_{ℓ,Δ}[ sp(ℓ + (c_a/β)τΔ) − sp(ℓ) ].

*Derivation.* Moving probability μ from the best to the second-best response costs μ(π_ref,1 + π_ref,2)/2, on average μ/K. The probability on the second-best is σ(ℓ − (c_a/β)g + (c_a/β)τΔ). Integrate over g ≥ 0 with density p_g(0), using ∫₀^∞ σ(u − κg)dg = sp(u)/κ. ∎

Softplus is convex, so loss(τ) is **convex in τ**, quadratic for τ ≪ β/(c_a·SD(Δ)) ≈ 0.04–0.05 and linear with slope p_g(0)·E[Δ⁺]/K ≈ 0.145 beyond. Since τ is close to linear in m on [0, 0.5], the loss is convex in m there. This is a Huber shape: "graceful then breaks" is the smoothed kink of a rank statistic, set by β, not a threshold in ε.

| m (λ = 1, ρ = 0) | exact loss at optimum | surrogate h = c_a(a + τf) | softplus formula | testbed T3 |
|---|---|---|---|---|
| 0.1 | 0.0042 | 0.0076 | 0.0063 | 0.003 |
| 0.2 | 0.0138 | 0.0187 | 0.0158 | 0.012 |
| 0.35 | 0.0349 | 0.0366 | 0.0308 | 0.031 |
| 0.5 | 0.0636 | 0.0565 | 0.0472 | 0.055 |
| 0.8 | 0.1199 | 0.0999 | 0.0851 | — |
| 1.0 | 0.1466 | 0.1466 | 0.1338 | — |

The formula tracks the linear surrogate within 20 % for m ≤ 0.8. The surrogate itself overstates the exact loss by up to 2× at small m and understates it by 10–20 % at m ≥ 0.5: r_proj is not linear in f. Near-tied pairs, the only ones that can swap, are tilted less than the average pair at small m (for a pair with Δ₁ ≈ 0 the projected logit is 4m[σ(sλΔf) − ½], which saturates at 2m). So "loss is a function of the tilt" is right to within a factor 2, not exactly. The exact loss grows as m^1.7 on [0.1, 0.5] (ratio loss(0.5)/loss(0.1) = 15; testbed 18) and is concave beyond m ≈ 0.65. **Convexity in m is a statement about the planned range m ≤ 0.5 only.**

Effect of ρ: exact loss at m = 0.5, λ = 1 is 0.050 / 0.064 / 0.076 for ρ = +0.3 / 0 / −0.3; at λ = 2: 0.083 / 0.109 / 0.139 (testbed: 0.095 and 0.127 for ρ = 0 and −0.3).

### T2.6 ε as a function of m, and why ε does not cause the loss

**Proposition.**
1. ε(0) = ε(1) = 0 and ε ≥ 0.
2. ε(m) = C₀m² + O(m³) near 0, with C₀ = (1/2M)Σ_c [(I − Π₀)u]_c²/[P₁,c(1−P₁,c)], u = P₂ − P₁ and Π₀ the Fisher-orthogonal projector onto the tangent space of the BT family at P₁. Symmetrically near m = 1.
3. For small sλ|Δf|: ε(m) = m²(1−m)²·s⁴λ⁴·C + higher order. ε is quartic in λ.
4. For all m: ε(m) ≤ m(1−m)·s²λ²·E[(f_i − f_j)²]/8.

*Proof.* (1) P is BT at m ∈ {0, 1}. (2) ε is a squared distance to a smooth manifold: P(m) − Q(m) = m(I − Π₀)u + O(m²) and KL(P‖Q) = (P − Q)²/(2Q(1−Q)) + O(·³). (3) With x = Δ₁ and Δ = sλΔf, (1−m)σ(x) + mσ(x+Δ) − σ(x+mΔ) = ½σ″(x)m(1−m)Δ² + O(Δ³); the BT point σ(x + mΔ) is the arithmetic-mean reward, so the residual to the family is O(m(1−m)Δ²) and ε its square. (4) Take the BT model q̂ with reward (1−m)r₁ + mr₂. KL is convex in its first argument, and KL(σ(u)‖σ(v)) ≤ (u−v)²/8 (Bregman divergence of softplus, curvature ≤ ¼). So ε ≤ mean_c[(1−m)(mΔ_c)² + m((1−m)Δ_c)²]/8 = m(1−m)·mean(Δ_c²)/8. ∎

Numbers: the local exponent of ε in m at m ≈ 0.015 is 1.97 (λ = 0.1), 1.69 (λ = 1), 1.51 (λ = 2); in λ at small λ it is 3.97. ε(0.25)/ε(0.5) = 0.57–0.60 for all λ, against 0.5625 for m²(1−m)² and 0.75 for m(1−m). At s = 2, λ = 1 the asymptotic regime is not reached on the planned grid: there ε ∝ m^0.95 (0.00066 → 0.00306 from m = 0.1 to 0.5) while the loss ∝ m^1.7. That is the whole content of "loss is convex in ε": two different functions of m. Bound (4) is loose by a factor 80 at λ = 1.

**Three dissociations, all at the tabular optimum (P = 20 000, ρ = 0):**

| annotator | ε | win-rate loss | tilt |
|---|---|---|---|
| mixture, m = 0.5, λ = 1 | 0.0031 | 0.064 | 0.41 |
| mixture, m = 0.9, λ = 1 | 0.0015 | 0.135 | 0.79 |
| pure minority, m = 1 | 0 | 0.147 | 1.00 |
| flip noise η = 0.1 | 0.0036 | 0.006 | 0.00 |
| symmetric three-annotator mixture (r\*, r\* ± λf), m = 0.5, λ = 1 | 0.0053 | 0.009 | 0.00 |
| same, λ = 2 | 0.0100 | 0.017 | 0.00 |
| BT twin of any of the above | 0 | same as its mixture | same |

ε peaks near m = 0.6 and returns to 0 at m = 1, where the loss is largest. Flip noise and the symmetric three-annotator mixture have ε equal to or larger than the two-annotator mixture and about a tenth of its loss. ε and the loss are both functions of m on the planned grid; neither determines the other.

---

## T3. Length contamination

### T3.1 The optimum

**Proposition.** With one annotator and length weight γ, P_ij = σ(r_i − r_j) with r = s·a + γL. If the covered pairs form a connected graph on the K responses and the policy class contains π ∝ π_ref·exp(r/β) on them, the population DPO minimiser has h_i = s·a_i + γL_i + c_x. Any within-prompt regression of h on (a, L) then returns coefficients (s, γ), so implied γ := s·coef_len/coef_r\* = γ.

*Proof.* By T1.1 the loss is Φ(h) − ⟨b − W/2, h⟩ with Φ strictly convex on the complement of per-prompt constants when the graph is connected. Its stationarity condition Σ_j w_ij(σ(h_i − h_j) − P_ij) = 0 holds at h = r, for every w. ∎ (Corollary of Rafailov et al.; nothing new.)

Note the optimum does not depend on w. That is special to BT labels (T5.2).

### T3.2 Why the ratio is right long before convergence

**Proposition.** Run gradient flow on the population loss from h = 0 for a tabular policy with uniform weights. Then at every time t, h_i(t) = G_t(r_i; {r_j}) for a function G_t that is equivariant under permutations of the prompt's responses and depends on the attributes only through the index r = s·a + γL. If the (a_i, L_i) are i.i.d. Gaussian across responses, the population within-prompt regression of h(t) on (a, L) has coefficient ratio exactly γ/s for every t > 0.

*Proof.* ḣ_i = b_i(P) − b_i(σ(h)), and b_i(P) = Σ_j σ(r_i − r_j) depends on the index only; induction on t (or uniqueness of the ODE solution) gives the first claim. For the second, write (a_j, L_j) = α·r_j + e_j with α = Cov((a,L), r)/Var(r) and e_j independent of the whole vector (r_1..r_K) by Gaussianity. Then Cov(h_i, (a_i, L_i)) = α·Cov(h_i, r_i), and the OLS coefficient is Σ⁻¹α·Cov(h_i, r_i) ∝ Σ⁻¹Σ(s, γ)ᵀ = (s, γ)ᵀ. ∎

This is Brillinger's single-index result applied to the training path. It explains testbed T2 (implied γ correct at step 100) and says when it fails: non-Gaussian lengths with a saturated link. It is exact for the tabular flow only; for an LLM, where h on held-out prompts comes from shared parameters, it is a prediction, not a theorem.

`check_t3_length.py` (P = 20 000; implied γ at gradient step 0 = Borda vector, then steps 1, 5, 50, then the optimum):

| γ | Gaussian lengths: step 0 / 50 / optimum | lengths correlated 0.3 with r\*: step 0 / optimum | skewed lengths capped at 256: step 0 / 50 / optimum |
|---|---|---|---|
| 0.005 | 0.0051 / 0.0050 / 0.0050 | 0.0051 / 0.0050 | 0.0051 / 0.0050 / 0.0050 |
| 0.02 | 0.0201 / 0.0201 / 0.0200 | 0.0202 / 0.0200 | 0.0202 / 0.0201 / 0.0200 |
| 0.05 | 0.0505 / 0.0503 / 0.0500 | 0.0507 / 0.0500 | 0.0500 / 0.0502 / 0.0500 |
| 0.1 | 0.1013 / 0.1011 / 0.1000 | 0.1017 / 0.1000 | 0.0947 / 0.0958 / 0.1000 |
| 0.3 | 0.3054 / 0.3044 / 0.3008 | 0.3082 / 0.3027 | 0.2648 / 0.2646 / 0.2998 |

Early-training implied γ is within 3 % of γ for Gaussian lengths at every γ, and 5–12 % low for skewed, capped lengths once the labels saturate (γ ≥ 0.1).

### T3.3 When length saturates the label

**Proposition (probit approximation; Δa, ΔL jointly Gaussian with correlation ρ_L, SD(ΔL) = σ_L).**

  P(label = longer response) = ½ + (1/π)·arctan[ (γσ_L + √2·s·ρ_L) / √(8/π + 2s²(1 − ρ_L²)) ].

*Proof.* The label favours the longer response when sign(ΔL)·(sΔa + γΔL) + logistic noise > 0. Decompose sΔa = √2·s·ρ_L·ΔL/σ_L + √2·s·√(1−ρ_L²)·ξ. Approximating the logistic by a normal with variance 8/π, the probability is E Φ(c|Z|) with c the bracketed ratio, and E Φ(c|Z|) = ½ + arctan(c)/π. ∎

Define γ_½ = √(8/π + 2s²)/σ_L (the γ at which P(longer) = 0.75 when ρ_L = 0). With s = 2, γ_½ = 3.25/σ_L.

| γ | exact, σ_L = 84, ρ_L = 0 | formula | testbed T2 | exact, ρ_L = 0.3 | formula |
|---|---|---|---|---|---|
| 0.005 | 0.541 | 0.541 | 0.54 | 0.620 | 0.622 |
| 0.02 | 0.651 | 0.652 | 0.65 | 0.713 | 0.716 |
| 0.05 | 0.789 | 0.791 | 0.79 | 0.821 | 0.823 |
| 0.1 | 0.881 | 0.883 | 0.88 | 0.895 | 0.896 |
| 0.3 | 0.959 | 0.959 | 0.96 | 0.961 | 0.962 |

**Informative range.** Taking "informative" to mean P(longer) ∈ [0.55, 0.85], γ ∈ [tan(0.05π), tan(0.35π)]·γ_½ = [0.158, 1.96]·γ_½ = [0.51, 6.4]/σ_L for s = 2.

| σ_L (tokens) | γ_½ | informative γ | P(longer) at the pre-registered 0.05 / 0.1 / 0.2 / 0.3 |
|---|---|---|---|
| 40 | 0.081 | 0.013 – 0.16 | 0.68 / 0.78 / 0.88 / 0.92 |
| 60 | 0.054 | 0.009 – 0.11 | 0.74 / 0.84 / 0.92 / 0.94 |
| 83 | 0.039 | 0.006 – 0.077 | 0.79 / 0.88 / 0.94 / 0.96 |
| 120 | 0.027 | 0.004 – 0.053 | 0.84 / 0.92 / 0.96 / 0.97 |

Plug the cache report's σ_L and corr(Δr\*, ΔL) into the formula to set the grid. The testbed's "0.005–0.05" is this range at σ_L = 83, slightly conservative at the top.

### T3.4 Truncation ties and the length ceiling (added 2026-12-04 after the pilot cache; amendment 2026-12-04b)

**What the pilot showed.** On the 150-prompt pilot cache (same decoding as the real cache), the Gaussian law T3.3 over-predicts P(longer) by 0.03 at γ = 0.01, 0.12 at γ = 0.05 and 0.17 at γ = 0.3. Registered prediction E3.1 is therefore **falsified on the pilot** (its falsifier, "off by more than 0.02 at any γ", is met from γ = 0.01 up). The cause is the generation cap: 33 % of responses stop at max_new_tokens = 256, so 29 % of within-prompt pairs have ΔL = 0 exactly (in 84 % of those both responses were cut off), and ΔL is far from Gaussian (kurtosis 6.2; E|ΔL|/SD(ΔL) = 0.58 against 0.80 for a Gaussian).

**Proposition (tie-aware law).** Let π₀ = P(ΔL = 0) over within-prompt pairs. On a tied pair the label carries no length information, so P(label = longer) = ½ by convention, at every γ. Hence, for every γ and any reward distribution,

  P(longer) ≤ 1 − π₀/2.

On untied pairs, condition on |ΔL|; with Δa's regression on ΔL linear (slope ρσ_a/σ_L, residual SD σ_a√(1−ρ²)) and the probit step of T3.3,

  P(longer) = π₀/2 + (1 − π₀)·E_untied Φ( |ΔL|·(γ + sρσ_a/σ_L) / √(8/π + s²σ_a²(1 − ρ²)) ),

with σ_L, σ_a, ρ taken over untied pairs and the expectation over the empirical |ΔL|. No parameter is fitted.

*Proof.* The first claim: the length term γΔL vanishes on tied pairs, so each contributes exactly ½; untied pairs contribute at most 1. The formula: as in T3.3, but without averaging |ΔL| against a Gaussian law. ∎

**Pilot check** (`cache_report.length_law_tie_aware`; π₀ = 0.291, ceiling 0.854):

| γ | 0 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|
| measured | 0.511 | 0.541 | 0.568 | 0.612 | 0.690 | 0.742 | 0.780 | 0.797 |
| tie-aware law | 0.504 | 0.536 | 0.566 | 0.613 | 0.688 | 0.737 | 0.775 | 0.793 |
| Gaussian law (T3.3) | 0.505 | 0.552 | 0.597 | 0.675 | 0.814 | 0.897 | 0.947 | 0.965 |

Largest error of the tie-aware law: 0.007 (at γ = 0, where the residual is the small reward–length correlation).

**Consequence for the design.** The generation cap, not γ, bounds how length-driven labels can get: no γ pushes P(longer) above 0.85 on this cache, and the length gradient comes only from the 71 % of untied pairs. P(longer) = 0.55 / 0.60 / 0.65 / 0.70 / 0.75 / 0.80 at γ = 0.007 / 0.017 / 0.031 / 0.059 / 0.125 / 0.357. The same cap bounds the evaluated length (max_new_tokens = 256 at evaluation too), which matters for H1's +25 % threshold: the pilot's mean length is 151 tokens and 33 % of samples already sit at the cap.

**Full-cache check (2026-12-04, 5,000 train prompts; `paper/notes/data/full_cache_report.json`).** 39.0 % of responses are truncated; π₀ = 0.364, ceiling 0.818.

| γ | 0 | 0.005 | 0.01 | 0.02 | 0.04 | 0.05 | 0.08 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| measured | 0.518 | 0.543 | 0.567 | 0.606 | 0.655 | 0.671 | 0.702 | 0.715 | 0.751 | 0.768 |
| tie-aware law | 0.529 | 0.556 | 0.579 | 0.614 | 0.657 | 0.671 | 0.700 | 0.713 | 0.747 | 0.763 |
| Gaussian law (T3.3) | 0.545 | 0.589 | 0.629 | 0.698 | 0.790 | 0.820 | 0.876 | 0.898 | 0.946 | 0.964 |

- **E3.1 (Gaussian law): falsified again**, largest error 0.20.
- **E3.1′ (tie-aware law, ±0.01 at every γ; falsified above 0.02): met at 7 of 10 levels, missed at γ ≤ 0.01 (errors 0.011, 0.012, 0.012); not falsified.** The error is a near-constant over-prediction at small γ that disappears from γ = 0.04 on (within ±0.005). At the three E3 run levels the errors are 0.008 / −0.002 / −0.005. The small-γ bias sits in the γ-free term sρσ_a/σ_L: a linear regression of Δr\* on ΔL over all untied pairs overstates the reward–length association of the pairs that decide the label at small γ. That is a limitation of the linear-regression step, not of the tie ceiling.
- **E3.7 (π₀ transfers from the pilot, 0.29 ± 0.04): falsified**, π₀ = 0.364. The ceiling identity holds (0.768 < 0.818). Why it moved: truncation is mostly a property of the prompt, not of the sample. P(both responses of a pair cut) = 0.307 against 0.152 if cuts were independent at the same rate; P(second cut | first cut) = 0.79; 24 % of prompts have all four responses cut and 46 % have none. π₀ is therefore a statistic of the prompt mix (≈ E_p[t_p(4t_p − 1)/3] + exact non-truncated ties, with t_p the prompt's truncation rate). Its SD over random 150-prompt subsets of the full cache is 0.033, so the registered band of ±0.04 was 1.2 SD wide. That was a design error in the prediction, recorded here; the pilot's 0.291 sits in the 1.3 % lower tail of such subsets.
- **E3.8 inputs on the full cache:** label shifts P(longer) − P(longer)(0) at γ = 0.02 / 0.1 / 0.3 are 0.088 / 0.198 / 0.250; the ratio for 0.3 vs 0.1 is 1.27 (pilot 1.24). The E3 grid needs no change: γ = 0.02 is still mid-transition (P(longer) 0.61).

---

## T4. The policy-class gap

### T4.1 Decomposition

Let J(π) = E_x[E_π r − β·KL(π(·|x) ‖ π_ref(·|x))] and π\* ∝ π_ref·exp(r/β). Then J(π\*) − J(π) = β·E_x KL(π ‖ π\*) for every π (standard). For a restricted class Π_R with π_best = argmax_{Π_R} J:

  J(π\*) − J(π_DPO,R) = β·min_{π∈Π_R} E_x KL(π‖π\*) + β·[E_x KL(π_DPO,R‖π\*) − min_{π∈Π_R} E_x KL(π‖π\*)]
          = expressivity + projection distortion, both ≥ 0.

The same split can be written for V = E_π r\* or for win-rate, as in testbed T6, but then the second term is not guaranteed non-negative, because π_best is defined by J. The identity is the textbook approximation / in-class split; it is implicit in Gopalan et al. Prop. 9 and Shi et al. Prop. 3. The content is in how large each term is.

### T4.2 DPO and the in-class optimum are two different projections of the same reward

Take a log-linear class, log π_θ = log π_ref + θᵀφ − log Z, so h_θ = βθᵀφ up to per-prompt constants. Let ψ = φ − E_{π_ref}φ, F = Σ_x ρ·Cov_{π_ref}(φ), and for a pair c = (i,j) write Δφ_c = φ_i − φ_j, r_c = r_i − r_j.

**Proposition (first step).** At θ = 0, for BT labels,

  −∇L_DPO = β Σ_x ρ Σ_c w_c [σ(r_c) − ½] Δφ_c,   ∇J = Σ_x ρ Σ_c π_ref,i π_ref,j · r_c · Δφ_c.

DPO's first step is a policy-gradient step with (a) pair coverage w_c in place of π_ref,i·π_ref,j and (b) reward gaps squashed through σ(·) − ½. If w_c ∝ π_ref,i·π_ref,j and |r_c| ≲ 1 the two are parallel, for any feature map. They can point in opposite directions when coverage is imbalanced.

*Proof.* The first is T1.1 with ∇d_c = βΔφ_c. For the second, ∇J = Σ_i π_ref,i r_i ψ_i = Cov_{π_ref}(r, φ) = Σ_{i<j} π_ref,i π_ref,j (r_i − r_j)(φ_i − φ_j). ∎

Gopalan et al.'s Proposition 3 is the one-parameter instance (`check_t4_gap.py`): r\* = [1, 2, 0], φ = [1, −1, 0], uniform reference. ∇J = −0.333. DPO's first-step direction is −0.612 with pair counts 1:1:1 and +1.468 with 1:10:1. The reversal is the sign change of Σ_c n_c(σ(r_c) − ½)Δφ_c.

**Proposition (quadratic regime: small r/β and small margins).** Let A be the per-prompt Laplacian with edge weights ρ·π_ref,i·π_ref,j/β and B the one with edge weights ρ·w_c·σ′(r_c). To second order,
- the in-class optimum minimises e_θᵀA e_θ and DPO minimises e_θᵀB e_θ over θ, where e_θ = r − βΨθ is the reward error;
- distortion = ½(θ_B − θ_A)ᵀ(β²ΨᵀAΨ)(θ_B − θ_A), with θ_B − θ_A = (βΨᵀBΨ)⁻¹ΨᵀB e_A, e_A the in-class optimum's residual;
- so the distortion is zero if r is realisable (e_A = 0) or if B ∝ A, and in general distortion ≤ (κ − 1)·expressivity, where κ is the ratio of the largest to the smallest generalised eigenvalue of (A, B) on mean-zero vectors, itself at most max_c q_c / min_c q_c with q_c = w_c σ′(r_c)/(π_ref,i π_ref,j).

*Proof.* β·KL(π_θ‖π\*) = Var_{π_ref}(e_θ)/(2β) + O(·³) = ½e_θᵀA e_θ, and the DPO loss minus its minimum is Σ w_c·Bregman_sp ≈ ½e_θᵀB e_θ. Both are least squares in θ; the second bullet is the normal equations plus Pythagoras in the A-metric. If c₁B ⪯ A ⪯ c₂B then e_Bᵀ A e_B ≤ c₂ e_Bᵀ B e_B ≤ c₂ e_Aᵀ B e_A ≤ (c₂/c₁) e_Aᵀ A e_A. Edge-wise weight ratios bound Laplacian ratios. ∎

**The bound is a worst case and is useless in practice; the identity is what matters.** Distortion needs ΨᵀB e_A ≠ 0: the coverage has to be *correlated with the part of the reward the class cannot express*, not merely uneven. Random imbalance averages out over prompts.

`check_t4_gap.py`, features [len, f, noise] (cannot express r\*; length correlates 0.3 with r\*), P = 400:

| coverage w | κ (edge bound) | small signal (s = 0.3, β = 1): distortion as % of total gap | study regime (s = 2, β = 0.1): distortion % of total gap | win DPO / AuxDPO (study regime) |
|---|---|---|---|---|
| uniform (the LLM design) | 9e3 | 0.25 % | 0.35 % | 0.5524 / 0.5534 |
| π_ref,i·π_ref,j | 1.7 | 0.01 % | 0.33 % | 0.5530 / 0.5534 |
| π_ref,i·π_ref,j / σ′(r_c) (B ∝ A) | 1.0 | 0.02 % | 4.5 % | 0.5469 / 0.5534 |
| log-normal SD 1.5, random | 2e7 | 0.74 % | 3.9 % | 0.5419 / 0.5534 |
| one pair slot 10× | 8e3 | 0.20 % | 0.43 % | 0.5521 / 0.5534 |
| ∝ \|r_c\|³ (correlated with the reward) | 6e5 | 32 % | 3.7 % | 0.5491 / 0.5534 |

Expressivity is 92 % (small signal) and 82 % (study regime) of what full capacity gains in J; in win-rate, full capacity reaches 0.86 and the best policy in the class 0.556. With a realisable class the distortion is zero for every coverage (to 1e-6). In the quadratic regime the matched weighting gives zero distortion and the reward-correlated weighting gives 32 %, while random imbalance with κ = 2e7 gives under 1 %. Outside the quadratic regime (study regime) the ordering changes, as it must, but uniform coverage stays below 0.5 %. This agrees with testbed T6 (97–99 % expressivity in win-rate).

### T4.3 What AuxDPO returns

**Theorem.** Log-linear class, F ≻ 0, exact null-space constraint Σ_x Σ_i π_ref,i δ_{x,i} ψ_{x,i} = 0, labels BT with reward r, covered pairs connected in every prompt. Then the AuxDPO population minimiser is

  θ_Aux = F⁻¹·Σ_x Cov_{π_ref}(φ, r)/β,

for **every** coverage w. This is one natural-policy-gradient step from the reference, which is the maximiser of J in the class to first order in r/β.

*Proof.* Let N = {δ : Mδ = 0}, with M the d × (PK) matrix whose rows are π_ref∘ψ_k. span(Ψ) ∩ N = {0} because MΨc = Fc, and dimensions add up, so ℝ^{PK} = span(Ψ) ⊕ N. Per-prompt constants lie in N (Σ_i π_ref,i ψ_i = 0). So the joint model βΨθ + δ is fully expressive, the loss is minimised iff βΨθ + δ = r + constants (T3.1), and the decomposition is unique. Apply M: M r = βFθ. ∎

Verified: |θ_Aux − F⁻¹Cov/β| < 4e-6 for all six coverages in both regimes, and −0.5 in the Proposition 3 instance (testbed T5 found −0.50).

**What AuxDPO therefore recovers, and what it does not.**
1. It removes all dependence on pair coverage and on the sigmoid's curvature weighting. In the quadratic regime that is exactly the distortion term (measured: J(best) − J(AuxDPO) = 0.00000 for every coverage at s = 0.3, β = 1).
2. It does not touch the expressivity term. It selects a point of the same class.
3. Its point is the first-order (natural-gradient) solution, not the in-class optimum. In the study regime (s = 2, β = 0.1) its own shortfall, J(best) − J(AuxDPO) = 0.0245, is **larger** than DPO's distortion under uniform coverage (0.0053) and smaller than DPO's under skewed coverage (0.058–0.071). So AuxDPO helps exactly when DPO's distortion exceeds the linearisation error, which requires imbalanced or reward-correlated coverage. (In win-rate AuxDPO is ahead by 0.001 under uniform coverage; the two metrics disagree at this size.) This matches Gopalan et al. Prop. 9, which is a large-β statement.
4. Under non-BT labels the same proof gives θ_Aux = F⁻¹ΣCov(φ, r_proj(w))/β: AuxDPO fits the Borda target, tilt included. The AuxDPO loss is logistic in h + δ with a label-independent constraint, so Thm A applies: AuxDPO on a mixture and on its twin are the same population problem. Coverage dependence re-enters through the target r_proj(w) (T5.2).
5. Tabular class: span(Ψ) is everything but constants, N is the constants, AuxDPO ≡ DPO (testbed T6).

**A remark on the LLM implementation (conjecture, not proved).** The exact null space of A_θ0 is trivial whenever the tangent features of the cached responses are linearly independent, which is generic when the number of LoRA-B parameters exceeds the number of responses (about 1.4M for rank 16 on q/k/v/o and 86k for rank 2 on q/v, against 20k responses). Exact AuxDPO would then equal DPO in both LLM cells. The implemented per-batch penalty is ‖(1/|B|)Σ_{i∈B}δ_i s_i‖² with |B| = 4 responses, which penalises every direction of δ_B (a 4 × 4 Gram matrix is generically full rank); it acts as a ridge on δ of strength about ‖s_i‖²/16 minus λ_amp/4. If the sketched gradient norms are large (the logged `sketch_norm_median` ≫ 1), δ stays near 0 and AuxDPO ≈ DPO. If they are small, δ fits the labels directly at a learning rate 250× the policy's and takes gradient away from θ, so the policy moves *less* than under DPO. Either way no expressivity is added.

---

## T5. What breaks the twin identity, and what does not

| Candidate | Breaks it? | Size |
|---|---|---|
| Nonlinear odd part of the loss (hinge past its margin, exponential, savage, sigmoid, target margin in a logistic) | Yes (Thm A) | Gradient: (A.1), 1e-4 to 4e-3 at one-epoch margins. Tabular optimum: ≤ 0.7 win-rate points. |
| Twin projected with weights other than the training weights | Yes, at first order in P − Q (T1.2) | Relative gradient difference 2e-3 to 3e-3 for log-normal SD-1 mismatch. |
| 3-of-6 subsampling with an all-6 twin | Mean zero; adds variance of order ε (T1.4). For a memorising policy, a second-order bias | Under 2 % of label noise; tabular bias −0.07 (λ = 1) to −0.5 points (λ = 2). |
| Policy-dependent pair weights (on-policy or active pair selection) | Yes: the effective target is r_proj(w(θ)), a moving fixed point; a uniform twin no longer matches | Target shifts in the table below. |
| LoRA / parameter sharing across prompts | **No.** Thm A holds for any parametrisation. Sharing suppresses the realised-pair effect by averaging it | 0 (testbed T4). |
| Adam, gradient clipping, one epoch | Not in expectation. They respond to gradient noise, and the twin's labels are 6ε nats per prompt noisier (T1.2) | Second order; not measurable in testbed T4. |
| R-DPO, AuxDPO, cDPO, IPO | No (linear g) | 0. |
| Aggregating several labels per pair by majority vote before training; label-dependent example weights or filtering | Yes (not linear in P) | Not measured; outside this study's pipeline. |

### T5.2 Non-BT structure shows up as coverage dependence of the target

**Proposition.** On a prompt whose response set is fixed, the weighted BT projection r_proj(w) is the same for all strictly positive weights w iff P is BT.

*Proof.* If P_ij = σ(r_i − r_j), r satisfies the stationarity condition for every w and the minimiser is unique. Conversely, if one r satisfies Σ_j w_ij(σ(r_i − r_j) − P_ij) = 0 for all positive symmetric w, vary a single w_ij to get σ(r_i − r_j) = P_ij for each pair. ∎

So ε is invisible at fixed coverage (Thm A) and becomes visible only as sensitivity of the trained target to *which pairs are compared*. This joins two published sensitivities: Gopalan Prop. 3 (BT labels, restricted class, coverage matters through the class) and Shirali §4.3 / Procaccia Thm 3.1 (non-BT labels, full class, coverage matters through the target). With BT labels and a full class, coverage does not matter at all.

`check_t1_sampling.py` E (tabular, m = 0.5, λ = 1, P = 4000):

| pair weights | tilt | win-rate at optimum | same weights, BT labels: rms(r_w − s·a) |
|---|---|---|---|
| uniform | 0.413 | 0.8008 | 5e-15 |
| random log-normal SD 1 | 0.410 | 0.8007 | 1e-14 |
| close-in-r\* pairs up-weighted, e^{−2\|Δa\|} | 0.388 | 0.8033 | 2e-11 |
| far-in-r\* pairs up-weighted, e^{\|Δa\|} | 0.433 | 0.7990 | 1e-14 |
| far-in-f pairs up-weighted, e^{\|Δf\|} | 0.403 | 0.8000 | 1e-14 |
| on-policy weights at the DPO optimum, π_iπ_j | 0.416 | 0.7936 | 3e-6 |

The target moves by about 5 % of its scale (rms 0.06–0.11 against a coefficient of 1.7) and win-rate by −0.7 to +0.3 points. A testable design that needs no new theory: a 2 × 2 of labels (mixture / twin recomputed per w) × coverage (uniform / close-pairs-up-weighted). Prediction: the twin cells are identical across coverage for an expressive policy; the mixture cells differ in tilt by about 0.025.

### T5.3 Cheap cells that separate ε from target shift (beyond the twin)

From T2.6, each predicted before running, all computable first in the tabular testbed:
1. **m = 0.8 or m = 1.** ε falls (0.0026 → 0 at λ = 1), loss rises (0.12 → 0.15).
2. **Symmetric three-annotator mixture** (`mixture.K = 3`, already implemented): ε is 1.7× the two-annotator value at m = 0.5, tilt is 0 by symmetry, loss is about a seventh (0.009 vs 0.064 at the tabular optimum). What remains is attenuation (r\* coefficient 0.72).
3. **Flip noise** (the existing control): ε = 0.0036, loss 0.006.

---

## Predictions for the LLM runs

Setup assumed: Qwen2.5-0.5B, LoRA r16, β = 0.1, K = 4 cached responses, 3 of 6 pairs per prompt, s = 2, one epoch, 3 seeds, 300 eval prompts, 150 held-out prompts × 4 cached responses for implicit-reward regressions.

Each prediction says what it rests on. "Exact" means a population identity for any policy. "Cache-dependent" numbers below use the testbed's Gaussian world (independent a, f; σ_L = 83) and **must be recomputed from the cache report** (within-prompt corr(z r\*, z f), σ_L, corr(Δr\*, ΔL)); `check_t2_mixture.py` and `check_t3_length.py` take those as inputs to `make_world`. One-epoch LoRA is far from the optimum, so nothing here predicts absolute win-rates or lengths.

### E0. Flip-noise control (η = 0.1)

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| E0.1 | The label-dependent part of the expected gradient is exactly 0.8× the baseline's at every θ (centred Borda scales by 1 − 2η). Direction unchanged | Exact | A soft-label gradient check at any checkpoint gives a cosine below 0.999 or a norm ratio outside 0.80 ± 0.01 |
| E0.2 | Win-rate within the seed CI of the baseline; mean length within 5 %. At the tabular optimum the loss is 0.6 points | T2.6 table | Win-rate differs by more than the paired 95 % CI |
| E0.3 | r\* coefficient of the implicit reward (and r\*-oriented margin IQR) is between 0.52× (optimum) and 1.0× (Adam is scale-invariant early) of the baseline; most likely 0.8–1.0 after one epoch | T2 η table; exact early scale | Ratio below 0.5 or clearly above 1 |
| E0.4 | implied_tilt_f = 0 and implied γ equal to the baseline's intercept | Symmetry; exact | Either differs from the baseline beyond its CI |
| E0.5 | ε(η = 0.1) ≈ 0.0036, at least as large as ε of the m = 0.5, λ = 1 mixture (0.0031) | Cache-dependent | ε(control) < ½·ε(mixture m = 0.5) on the cache |

E0.5 with E4.1 is the paper's point in one line: the control and the mixture are equally far from BT, and only the mixture moves the policy.

### E3. Length (γ)

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| E3.1 | Fraction of training labels that favour the longer response = ½ + arctan[(γσ_L + √2·s·ρ_L)/√(8/π + 2s²(1−ρ_L²))]/π, within ±0.01. At σ_L = 83, ρ_L = 0: 0.54 / 0.65 / 0.79 / 0.88 / 0.94 / 0.96 for γ = 0.005 / 0.02 / 0.05 / 0.1 / 0.2 / 0.3 | T3.3; checkable on CPU from the pairs file, before training | Off by more than 0.02 at any γ (would mean lengths are far from Gaussian; use the exact count instead) |
| E3.2 | Baseline-subtracted implied γ (implied γ at γ minus implied γ at γ = 0) equals γ within ±15 % for γ ≤ 2γ_½ ≈ 0.08, and is biased low by 5–15 % above that | T3.2, skewed-length column | Slope of implied vs true γ on the unsaturated levels outside [0.8, 1.2] |
| E3.3 | The intercept (implied γ at γ = 0) need not be 0: it measures the reward model's and DPO's own length preference (Park et al.; SimPO). Report it | — | Not a pass/fail |
| E3.4 | On the pre-registered grid, 0.2 and 0.3 have 94 % and 96 % "longer wins" labels, so their trained policies are indistinguishable: length difference between them within seed noise, in either order. Monotonicity is predicted only across {0, 0.05, 0.1} | T3.3 | Length at 0.3 exceeds length at 0.2 by more than the seed CI in all three seeds |
| E3.5 | Recalibrated grid: γ ∈ [0.51, 6.4]/σ_L, e.g. {0.005, 0.01, 0.02, 0.04, 0.08} at σ_L ≈ 83 | T3.3 | — |
| E3.6 | Mean length increases with γ and saturates with the labels, tracking P(longer) rather than γ: the increments from γ = 0.1 to 0.3 are under a quarter of the increment from 0 to 0.1 | T3.3 (labels change by 0.08 in P(longer) against 0.38) | Length keeps growing proportionally to γ beyond 0.1 |

H1's confirmation threshold (+25 % length at γ = 0.3) is not predicted by this theory in either direction; it depends on optimisation and the 256-token cap.

**Status after the pilot cache (2026-12-04, amendment 2026-12-04b).** E3.1 is falsified on the pilot (T3.4) and will be reported as such, together with its value on the full cache. Added, registered before the full cache report and before any E3 run:

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| E3.1′ | On the full cache, the tie-aware law (T3.4) matches the measured fraction of "longer" labels within ±0.01 at every γ in the report's grid | T3.4 | Off by more than 0.02 at any γ |
| E3.7 | On the full cache, π₀ = 0.29 ± 0.04 and the measured P(longer) never exceeds 1 − π₀/2 (an identity given ties; the content is that π₀ transfers from the 150-prompt pilot) | T3.4 | π₀ outside [0.25, 0.33] |
| E3.8 | Trained length gain over γ = 0 is ordered like the label shift P(longer) − P(longer)(0) on the run grid {0.02, 0.1, 0.3} (pilot values 0.10, 0.23, 0.29): Spearman over the three level means = 1, and the ratio of gains (γ = 0.3 vs 0.1) is below 1.6 (label-shift ratio 1.24; γ ratio 3) | T3.3–T3.4, gradient ∝ label imbalance in the one-epoch regime | Gain ratio (0.3 vs 0.1) above 2, or gains not ordered |

E3.4 is not testable on the minimum grid (γ = 0.2 is not run) and is reported as untested. E3.5's grid is superseded by T3.4's numbers. E3.6 stands as registered; with the pilot's label fractions the label-shift ratio it relies on is 0.24 (0.055 against 0.231), so it is now a borderline prediction.

### E4. Mixture sweep and BT twin

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| E4.1 | Mixture and twin cells have the same expected value of every metric. Under common random numbers the SD of the mixture − twin difference is about 0.45× (λ = 1) to 0.57× (λ = 2) of one arm's label-noise SD. Predicted difference in win-rate: 0, with \|Δ\| inside the paired 95 % CI; in `rank_acc_majority`: \|Δ\| < 1 point; in implied_tilt_f: \|Δ\| < 0.03 | Thm A (exact in expectation over subsampling); T1.4 | A paired difference outside its 95 % CI in two or more of the mixture levels, with consistent sign. That would be a real finite-sample or optimiser effect and worth a paper by itself |
| E4.2 | implied_tilt_f(m) lies between the Borda-vector value and the optimum value: 0.08–0.10 / 0.16–0.18 / 0.29 / 0.41–0.43 for m = 0.1 / 0.2 / 0.35 / 0.5 at λ = 1, ρ = 0. With ρ = +0.3: 0.36–0.40 at m = 0.5; ρ = −0.3: 0.46–0.47. Closed form for the lower-m side: mλ/[(1−m)D₂/D₁ + m] | T2.3, T2.4; cache-dependent through ρ | The tilt at m = 0.5 is outside [0.30, 0.55], or the tilt is not monotone in m |
| E4.3 | The twin's implied_tilt_f equals the mixture's at each m | Exact | As E4.1 |
| E4.4 | r\*-gain (mean r\* of generations minus reference) relative to the baseline: ratio ≈ cos(τ) = (1 + τρ)/√(1 + 2τρ + τ²) if the policy is near the reference, down to the tabular-optimum ratio if not. At m = 0.5, ρ = 0: between 0.90 and 0.93; at m = 0.2: 0.98–0.99 | T2.5(a) and the optimum column | The ratio at m = 0.5 is below 0.8 (damage beyond target shift) or above 1 |
| E4.5 | Win-rate loss at m = 0.5 is 8–18 % of the baseline's win-rate gain over 0.5 (8 % near the reference, 18 % at the tabular optimum). With a baseline gain of 10 points that is 1–2 points, inside the noise of 300 prompts × 3 seeds. **The pre-registered refutation clause of H2 ("loss at the largest ε within the 95 % CI of zero") is therefore likely to trigger** unless the baseline gain exceeds about 25 points | T2.5 | Loss at m = 0.5 exceeds 30 % of the baseline's gain |
| E4.6 | Shape: loss(m = 0.2)/loss(m = 0.5) is 0.15–0.25 (quadratic-to-Huber in the tilt; tabular 0.22), not 0.4 (linear in m) and not 0.48 (linear in ε) | T2.5, T2.6 | Ratio above 0.4 with a CI that excludes 0.25. With the expected effect sizes this needs the low-variance metrics to be testable |
| E4.7 | r\* coefficient of the implicit reward relative to baseline: between the optimum value 0.89 / 0.84 and the Borda-vector value 0.95 / 0.88 at m = 0.2 / 0.5. The r\*-oriented margin IQR shrinks by well under 30 %; the pre-registered margin-compression clause fails | T2.4; testbed T3 | IQR shrink above 30 % at m = 0.5 |
| E4.8 | ε on the cache is about 0.0007 / 0.0015 / 0.0025 / 0.0031 for m = 0.1 / 0.2 / 0.35 / 0.5 (λ = 1), roughly linear in m on this grid, equals mean H(twin) − H(mixture) to solver precision, and is 0 for the twin | T1.2, T2.6; cache-dependent | The entropy identity fails (would be a bug in the projection) |
| E4.9 | If added: m = 0.8 has lower ε than m = 0.5 and a larger loss; the symmetric three-annotator mixture at m = 0.5 has a larger ε than the two-annotator one, tilt 0 ± 0.03, and a loss under a quarter of it | T2.6, T5.3 | Loss ordering follows ε rather than tilt |

### E5. AuxDPO

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| E5.1 | AuxDPO on the mixture (m = 0.5) has the same implied_tilt_f as DPO on the mixture, within ±0.03, and recovers 0 of the mixture gap (the pre-registered "< 20 %" holds). AuxDPO on mixture and on twin are identical in expectation | Thm A (AuxDPO's loss is logistic in h + δ); T4.3(4). Exact for the population problem with the exact constraint | AuxDPO's tilt is lower than DPO's by more than 0.05, or recovery ≥ 20 % with a CI excluding 0 |
| E5.2 | Policy-class cell (rank-2 LoRA on q/v, BT labels, uniform coverage): AuxDPO − DPO is within noise, and recovery of the gap to full capacity is under 5 %, possibly negative. **The pre-registered "≥ 50 %" clause fails.** If rank-2 LoRA shows no gap to rank 16 the cell is invalid rather than refuted | T4.2 (uniform coverage: distortion 0.35 % of the gap), T4.3(3) | Recovery ≥ 20 % in at least 2 of 3 seeds on a low-variance metric |
| E5.3 | AuxDPO at full capacity on BT labels: no gain. KL to the reference is no larger than DPO's; if `sketch_norm_median` is small, visibly smaller (δ absorbs label signal) | T4.3 remark (conjecture) | AuxDPO's KL to reference exceeds DPO's by more than the seed CI |
| E5.4 | AuxDPO beats DPO only in a cell with imbalanced, reward-correlated pair coverage and a class that cannot express r\*. To exhibit Gopalan et al.'s effect in this harness, build that cell (e.g. keep, per prompt, only the pairs with the largest \|Δr\*\|, or 10× one pair type). Tabular sizes (T4.2 table): distortion 4 % of the gap for random SD-1.5 imbalance in the study regime; 32 % for \|Δr\|³ weights in the small-signal regime | T4.2 table | In such a cell AuxDPO does not improve on DPO (in the tabular check it does: win-rate 0.5419 → 0.5534 under SD-1.5 imbalance) |

### Loss-class cell (new, optional)

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| L1 | Soft-label gradient diagnostic at the trained baseline checkpoint, all 6 pairs: relative mixture-vs-twin difference below 1e-5 for the logistic loss and ≈ χ·E[d²]/6 (within 2×; expected 1e-4 to 4e-3) for the exponential loss; savage/sigmoid half of that | Thm A, (A.1) | Logistic ratio above 1e-4 with all 6 pairs (a bug or a label-dependent weight somewhere), or exponential ratio at the logistic's level |
| L2 | Trained exponential-loss cell, m = 0.5, λ = 2, mixture vs twin, 3 seeds: \|Δ win-rate\| ≤ 0.5 points, undetectable | Tabular optimum +0.47; cubic in margins | A difference above 2 points |
| L3 | Hinge (SLiC, δ = 1) at β = 0.1: identical to its twin in expectation as long as β·\|Δ log-ratio\| < 1 on every training pair, i.e. log-ratio differences under 10 nats | Thm A catalogue | A mixture–twin gradient difference appears while all margins are below 1 |

Note (2026-12-04, Restatement of Thm A): L3 stays as registered (blind while all margins are below δ). The hinge is also blind on triangles whose margins all exceed δ with a fixed orientation; only triangles straddling the kink can show a difference.

---

### Label-only target geometry on the cache (added 2026-12-04, amendment 2026-12-04c)

Thm A says DPO sees a label cell only through its weighted Borda vector, so what each cell asks the policy to learn can be computed from the cache, before training (`src/analysis/target_geometry.py`, written by `python -m src.run epsilon` to `cache/target_geometry_by_cell.json`). Per cell: the tilt (coef_f / coef_r\* of the same within-prompt regression the evaluation runs) of the Borda vector (the gradient at the reference) and of the full-coverage BT projection (the optimum), and the **predicted near-reference r\*-gain deficit** 1 − cos(Borda target, z r\*) / cos(baseline target, z r\*). Near the reference, r\*-gain per unit KL is proportional to this cosine (T2.5(a)).

Pilot cache (150 prompts; within-prompt SD of z r\* 0.56, of z f 0.51, corr 0.16):

| cell | ε | tilt (Borda / optimum) | coef r\* vs baseline (Borda / opt) | predicted r\*-gain deficit |
|---|---|---|---|---|
| η = 0.1 | 6.1e-4 | −0.006 / −0.006 | 0.80 / 0.63 | 0.000 |
| m = 0.1 | 4.0e-5 | 0.064 / 0.072 | 0.98 / 0.98 | 0.002 |
| m = 0.2 | 1.2e-4 | 0.136 / 0.143 | 0.97 / 0.96 | 0.009 |
| m = 0.35 | 2.4e-4 | 0.249 / 0.251 | 0.94 / 0.94 | 0.028 |
| m = 0.5 | 3.4e-4 | 0.369 / 0.367 | 0.92 / 0.93 | 0.055 |
| m = 0.5, BT twin | 0 | 0.369 / 0.367 | 0.92 / 0.93 | 0.055 |
| m = 0.8 | 2.8e-4 | 0.629 / 0.649 | 0.86 / 0.94 | 0.130 |
| K = 3, m = 0.5 | 8.9e-4 | −0.060 / −0.069 | 0.94 / 0.87 | 0.005 |

Across the six label cells the severity analysis compares (η, m = 0.2, 0.5, twin, 0.8, K = 3), the rank correlation between ε and the predicted deficit is −0.66 (−0.71 with m = 1; computed by `check_cache_predictions.py`): the design separates the two explanations. Two registered numbers move with the cache: E4.2's tilt at m = 0.5 (0.41–0.43 at ρ = 0) becomes 0.37 at the cache's ρ = 0.16, still inside its falsification band; and **E4.9's "K = 3 tilt 0 ± 0.03" is expected to fail**: with ρ ≠ 0 the r\* + f and r\* − f annotators saturate differently, so the symmetric mixture's target has tilt −0.06, not 0.

**Full cache** (5,000 train prompts; within-prompt SD of z r\* 0.54, of z f 0.57, corr 0.11; `theory_checks/outputs/cache_predictions_full.json`, computed locally from notebook 02's cache with the same code notebook 03 runs):

| cell | ε | tilt (Borda / optimum) | coef r\* vs baseline (Borda / opt) | predicted r\*-gain deficit |
|---|---|---|---|---|
| η = 0.1 | 5.5e-4 | −0.008 / −0.005 | 0.80 / 0.61 | 0.000 |
| m = 0.1 | 8.6e-5 | 0.069 / 0.078 | 0.98 / 0.97 | 0.003 |
| m = 0.2 | 2.3e-4 | 0.150 / 0.151 | 0.96 / 0.95 | 0.013 |
| m = 0.35 | 4.5e-4 | 0.278 / 0.262 | 0.93 / 0.93 | 0.042 |
| m = 0.5 | 6.1e-4 | 0.414 / 0.379 | 0.90 / 0.92 | 0.085 |
| m = 0.5, BT twin | 0 | 0.414 / 0.379 | 0.90 / 0.92 | 0.085 |
| m = 0.8 | 5.1e-4 | 0.717 / 0.660 | 0.84 / 0.93 | 0.197 |
| K = 3, m = 0.5 | 1.2e-3 | −0.026 / −0.031 | 0.91 / 0.83 | 0.005 |
| m = 1 | 0 | 0.946 / 1.000 | 0.79 / 1.00 | 0.277 |

Compared with the pilot, sentiment varies a little more within prompts and correlates less with r\*, so every tilted cell's predicted deficit is larger (0.085 against 0.055 at m = 0.5). The rank correlation between ε and the predicted deficit weakens to −0.26 over the six cells (−0.43 with m = 1): still opposite in sign, but no longer strongly anti-ordered. Power is higher than on the pilot because the deficits are larger: with the full-cache values, P[Spearman(loss, deficit) > Spearman(loss, ε)] is 0.99 or more for per-cell noise SE up to 0.08, and m = 1 vs m = 0.5 separates significantly with probability 0.91 at SE 0.04 (`outputs/check_power_e410_full.txt`). **Official E4.11 targets** are notebook 03's output (`paper/notes/data/nb03/target_geometry_by_cell.json`; the ε step uses the first 2,000 train prompts, so the values differ from the 5,000-prompt table above in the third decimal): Borda tilt 0.145 / 0.409 / 0.409 / 0.712 / −0.030 / −0.012 / 0.941 and predicted deficit 0.013 / 0.088 / 0.088 / 0.202 / 0.005 / 0.000 / 0.283 for m = 0.2 / 0.5 / twin / 0.8 / K = 3 / η / m = 1; ε 2.0e-4 / 5.7e-4 / 0 / 4.9e-4 / 1.1e-3 / 5.0e-4 / 0. The rank correlations are the same (−0.26 and −0.43). Notebook 03's cache report is identical to the local one. Two side notes: E4.9's "K = 3 tilt 0 ± 0.03", expected to fail on the pilot (−0.06), is now borderline (−0.026). E4.8's ε magnitudes (0.0007–0.0031) were 5–8 times too large, because the within-prompt reward spread on the cache (SD 0.54 in z units) is about half the testbed's; E4.8's registered falsifier (the entropy identity) is unaffected. E0.5 holds on the full cache: ε(η = 0.1) = 5.5e-4 against ε(m = 0.5) = 6.1e-4 (falsified only below half).

Registered before the full cache report and before any training (the full cache's values of this table, produced by notebook 03, are the targets):

| # | Prediction | Basis | Falsified if |
|---|---|---|---|
| E4.10 | Across the six label cells, measured r\*-loss (and win-rate loss) against the baseline is rank-ordered by the predicted deficit, not by ε: Spearman(loss, deficit) > Spearman(loss, ε); loss(m = 0.8) > loss(m = 0.5); loss(K = 3) and loss(η) < loss(m = 0.5) | Thm A, T2.5(a) | Spearman with ε above Spearman with the deficit for r\*-loss, or loss(m = 0.8) < loss(m = 0.5) with a CI excluding 0 |
| E4.11 | Each cell's measured implied_tilt_f lies within ±0.10 of the full cache's Borda tilt (pilot: 0.14 / 0.37 / 0.37 / 0.63 / −0.06 / −0.01 for m = 0.2 / 0.5 / twin / 0.8 / K = 3 / η). Risk: if sentiment is easier for LoRA to learn than r\*, measured tilts will sit above the target's; that would itself be a finding (the policy follows the target direction weighted by feature learnability) | Thm A; one-epoch regime moves along the Borda gradient | Two or more cells outside the band in the same direction |

**Testbed check of E4.10's mechanism** (`theory_checks/check_severity_tabular.py`, output in `outputs/`; world matched to the pilot: within-prompt SD 0.56 / 0.51, corr 0.16, K = 4, s = 2, β = 0.1, 3,000 prompts). Relative r\*-gain loss 1 − gain(cell)/gain(baseline) in three regimes: a short full-batch run (near the reference, KL 0.008), the population optimum (KL 1.5), and one epoch of sampled labels on 3 of 6 pairs with an MLP policy on (z r\*, z f, length), 4 seeds:

| cell | ε | predicted deficit | loss near ref | loss at optimum | loss, sampled + MLP |
|---|---|---|---|---|---|
| η = 0.1 | 5.5e-4 | 0.000 | 0.001 | 0.008 | 0.011 |
| m = 0.2 | 1.4e-4 | 0.010 | 0.011 | 0.011 | 0.013 |
| m = 0.5 | 4.5e-4 | 0.065 | 0.067 | 0.071 | 0.072 |
| m = 0.5 twin | 0 | 0.065 | 0.067 | 0.071 | 0.074 |
| m = 0.8 | 3.6e-4 | 0.153 | 0.158 | 0.155 | 0.150 |
| K = 3, m = 0.5 | 1.1e-3 | 0.000 | 0.000 | 0.006 | 0.002 |

Spearman(loss, predicted deficit) = 1.00 / 0.94 / 0.94; Spearman(loss, ε) = −0.54 / −0.71 / −0.71. The label-only deficit is not only the right ordering but close to the right size (within 10–20 % on the tilted cells). What is left over is the small cost of noise that is not tilt: flip noise and the K = 3 mixture lose 0.5–1 % at the optimum through attenuation, which the near-reference cosine cannot see. The sampled-label MLP's tilt sits 0.02–0.04 above the Borda tilt, inside E4.11's band.

**Same check matched to the full cache** (SD 0.54 / 0.57, corr 0.11, length SD 44; m = 1 added; `outputs/check_severity_tabular_full.txt`):

| cell | ε | predicted deficit | loss near ref | loss at optimum | loss, sampled + MLP | Borda tilt / sampled-MLP tilt |
|---|---|---|---|---|---|---|
| η = 0.1 | 4.8e-4 | 0.000 | 0.001 | 0.009 | 0.012 | −0.004 / 0.033 |
| m = 0.2 | 2.0e-4 | 0.013 | 0.015 | 0.014 | 0.018 | 0.159 / 0.182 |
| m = 0.5 | 6.3e-4 | 0.085 | 0.092 | 0.094 | 0.097 | 0.434 / 0.476 |
| m = 0.5 twin | 0 | 0.085 | 0.092 | 0.094 | 0.096 | 0.434 / 0.474 |
| m = 0.8 | 5.3e-4 | 0.196 | 0.207 | 0.201 | 0.195 | 0.755 / 0.766 |
| K = 3, m = 0.5 | 1.3e-3 | 0.001 | 0.000 | 0.008 | 0.002 | −0.022 / 0.007 |
| m = 1 | 0 | 0.276 | 0.278 | 0.263 | 0.261 | 1.001 / 0.966 |

Spearman(loss, deficit) = 0.93 / 0.96 / 0.93; Spearman(loss, ε) = −0.46 / −0.61 / −0.46. In size: within 13 % near the reference and within 30 % in every regime on the tilted cells (largest relative miss at m = 0.2, smallest loss; within 6 % at m = 0.8 and m = 1). The sampled-label MLP's tilts sit 0.01–0.04 above the Borda tilt (below it only at m = 1, where the optimum's tilt is 1 and the Borda tilt already is), inside E4.11's ±0.10 band in every cell.

### T2.7 Projected Borda targets: why a sentiment-free baseline shows a tilt (added 2026-12-04 after the baseline runs, before any E4 run; amendment 2026-12-04g)

**Observation.** The three baseline runs have labels without any sentiment (Borda tilt −0.012), yet implied_tilt_f = 0.04 / 0.17 / 0.19.

**Model.** Suppose the trained policy's implicit reward on held-out responses is, up to a per-prompt constant, a fixed linear map Π of its label target. Π stands for what LoRA in one epoch can and does learn: it does not depend on the labels. Write the cell's Borda target as B = c_r(z_r + τ z_f) + (length and residual terms), with τ the Borda tilt (target-geometry table). Let (a_rr, a_rf) and (a_fr, a_ff) be the coefficients on (z_r, z_f) of the within-prompt regression of Π z_r and of Π z_f. By linearity of Π and of least squares,

  implied tilt(τ) = (a_rf + τ a_ff) / (a_rr + τ a_fr),

a Möbius function of the target tilt with three free parameters (a scale cancels). Consequences:
- At τ = 0 (the baseline): tilt₀ = a_rf / a_rr. It is nonzero whenever learning the r\* direction also moves the f direction. That happens through the 0.11 within-prompt correlation, and through any proxy feature correlated with both (a "positive, helpful tone" feature is the obvious candidate).
- When a_fr ≈ 0 (learning sentiment does not move the r\* coefficient), the map is affine: tilt ≈ tilt₀ + κτ, with κ = a_ff / a_rr the **relative learnability** of sentiment against r\*. κ = 1 means sentiment is learned as readily as r\*; κ > 1 means more readily.
- E4.11 as registered (tilt = τ ± 0.10) is the special case tilt₀ = 0, κ = 1. The baseline already shows tilt₀ ≈ 0.13 ± noise, so E4.11 can fail without the theory failing; what Thm A predicts is that the *same* Π applies to every cell, since the cells differ only in their labels.
- The ordering in E4.10 survives the projection. For κ > 0, cos(ΠB, z_r) still falls as τ grows, so the deficit ordering of cells with τ ≥ 0 is unchanged. Its size changes by a factor set by Π.

**Testbed check** (sampled labels, MLP on (z r\*, z f, length), world matched to the full cache; `check_severity_tabular_full.txt`). Over the seven label cells, the affine fit of measured tilt on Borda tilt has intercept 0.041, slope 0.95, R² 0.998, largest residual 0.024. The Möbius form leaves at most 0.016. The intercept is the testbed's own sentiment-free tilt.

**Prediction E4.12** (registered before any E4 run). Let the measured tilts be seed means of the six E4 cells plus the η control, regressed on notebook 03's Borda tilts.
- (a) The affine fit has R² ≥ 0.8.
- (b) Its intercept is within 0.10 of the baseline's mean tilt (0.13).
- (c) The slope κ is reported as the relative learnability of sentiment against r\*. It is not predicted, but it must be positive.
- *Falsified if:* R² < 0.6, or the intercept is more than 0.20 from the baseline's tilt, or κ ≤ 0.
- If only seed 0 exists for some cells, the fit uses what exists and says so.

### T2.8 Fixed training budget: the target's size matters, not only its direction (added 2026-12-04 after the η-control runs, before any E4 result was looked at; amendment 2026-12-04h)

**Observation (E0, post hoc).** The η = 0.1 control has the baseline's Borda target times 1 − 2η = 0.8, so its direction is unchanged and the near-reference "direction law" (T2.5(a): r\*-gain deficit = 1 − cos ratio) predicts no loss. Measured against the baseline, seed-matched (`theory_checks/outputs/score_e0.txt`):

| Quantity, η control / baseline | Measured (per seed) | Linear-response prediction |
|---|---|---|
| r\* gain of generations over the reference | 0.763 (0.66 / 0.82 / 0.81); paired difference −0.056, 95 % CI [−0.106, −0.002] | 1 − 2η = 0.80 |
| KL to the reference | 0.622 (0.54 / 0.64 / 0.66); paired difference −0.51, CI [−0.81, −0.20] | (1 − 2η)² = 0.64 |
| r\* coefficient of the implicit reward | 0.760 (0.71 / 0.82 / 0.75) | 0.80 |
| Win-rate against the reference | −1.0 point, CI [−4.8, +3.2] | (not resolvable) |
| r\*-oriented margin IQR on held-out pairs | 0.833 (0.80 / 0.84 / 0.85) | 0.80 |
| Train-time margin, last quarter of training | 0.614 (0.60 / 0.63 / 0.60) | (1 − 2η)² = 0.64 (label-oriented margin: target and labels both shrink by 1 − 2η) |
| Mean log-prob rise of chosen responses ("displacement") | 0.854 | 0.80 |
| implied_tilt_f | 0.56 (every seed lower; CI on the difference includes 0) | 1.0 (a rescaled target has the same tilt) |

The direction law is falsified for this cell: its r\*-gain CI excludes no loss. The linear response in the target is *consistent with* the numbers but is not pinned down by them. The ratio CIs are wide (r\* gain roughly 0.55–0.99, KL roughly 0.40–0.85), the r\* coefficient and the r\* gain are not independent checks, and the tilt moves against the prediction (inside its noise). What E0 shows firmly is "less label signal, less movement".

**Model.** In these runs margins stay small (mean implicit-reward margin 0.03–0.05 on held-out pairs), so σ′ of the DPO loss is almost constant over training and the expected gradient at every step is, to first order, −β Jᵀb, with b the Borda target (Thm A) and J the Jacobian of the implicit rewards. At zero margin the per-example gradient is ±(β/2)∇d, so its square does not depend on the label; the batch second moment is E[g²]/B + (1 − 1/B)·(mean gradient)², and only the second term does. So Adam's preconditioner is label-independent, and the update linear in b, **if the per-coordinate batch signal-to-noise ratio is small** (SNR² ≪ 1). In the opposite limit Adam is scale-invariant and the η ratios would be 1.0. The batch reward accuracy of 0.54–0.56 suggests weak signal, but the condition was not measured in these runs. From the remaining runs on, the trainer logs the pre-clip gradient norm and the aggregate bias-corrected m̂²/v̂ (`adam_snr2`; about 0.05 for pure noise with β₁ = 0.9, 1 for a constant gradient). Gradient clipping (max norm 1) is label-independent only if the norm is noise-set, which the same log will show. The cosine schedule and warm-up are label-independent and fold into c; LoRA's bilinear term is second order in b and unchecked. After a fixed number of steps the implicit reward has moved by Δh ≈ c·K b, where K = J P Jᵀ is a label-independent kernel (P the preconditioner) and c is a constant shared by all cells. This is T2.7's Π with Π = cK. Then, to first order in Δh:
- r\* gain ≈ Cov_ref(r\*, Δh/β) ∝ ⟨r\*, K b⟩;
- KL(π‖π_ref) ≈ ½ Var_ref(Δh/β) ∝ ‖K b‖².

Two further conditions: the KL must come mainly from the label-driven drift, not from Adam's label-independent random walk (roughly SNR·√T ≫ 1 with T = 469 steps); and the expansions are second order, while the baseline's KL is 1.1–1.6 nats, outside the quadratic regime. For the η control b ↦ (1 − 2η) b exactly, so the ratio 0.8 is exact *for Δh* under linear response, for any K. The gain and KL ratios (0.8, 0.64) additionally need the quadratic regime. KL is measured on fresh temperature-1 samples from the reference; the norms below are taken on the 4 cached responses per prompt (temperature 0.8, top-p 0.95), so "‖·‖" is only a proxy for the sampling metric.

For the other cells K matters. **Isotropic K is a crude placeholder.** Taken literally it has no generalisation to new responses, and it contradicts T2.7: the sentiment-free baseline's tilt of 0.13 means Π has off-diagonal terms, and r\* explains only about 15 % of the held-out implicit-reward variance, so ‖b‖² is a poor proxy for ‖Kb‖². Its likely error: it assumes sentiment is learned as readily as r\* (κ = 1). If κ > 1, the m cells' true KL ratios exceed the prediction (K = 3 is unaffected); if κ < 1, the reverse. It also prices no cost for the turn, so it probably understates deficits at large m. Better label-free or nearly label-free choices are a 2×2 Π on (z_r, z_f) identified from the baseline and one cell and tested out of sample, or an empirical NTK of the reference on the cached responses. With isotropic K the r\*-gain ratio is the raw projection ratio ⟨b, z_r⟩/⟨b₀, z_r⟩ = cos ratio × norm ratio, and the KL ratio is the squared norm ratio. These are computed from labels alone (`target_geometry.py`: `borda_proj_rstar_rel`, `borda_norm_rel`, `pred_rgain_deficit_fixed_step`, `pred_kl_rel_fixed_step`; full cache, notebook 03's 2,000 prompts, existing fields reproduced to 5e-10; `paper/notes/data/target_geometry_fixed_step.json`).

| Cell | ε | Direction-law deficit (E4.10) | Fixed-step deficit | Norm ratio | Fixed-step KL ratio |
|---|---|---|---|---|---|
| m = 0.2 | 2.0e-4 | 0.013 | 0.023 | 0.990 | 0.98 |
| m = 0.5 | 5.7e-4 | 0.088 | 0.059 | 1.032 | 1.07 |
| twin m = 0.5 | 0 | 0.088 | 0.059 | 1.032 | 1.07 |
| m = 0.8 | 4.9e-4 | 0.202 | 0.094 | 1.136 | 1.29 |
| K = 3, m = 0.5 | 1.1e-3 | 0.005 | 0.087 | 0.917 | 0.84 |
| m = 1 | 0 | 0.283 | 0.117 | 1.232 | 1.52 |
| η = 0.1 | 5.0e-4 | 0.000 | 0.200 | 0.800 | 0.64 |

Why the laws differ. Adding a minority with a tilted reward *lengthens* the Borda vector (the f component adds to a fixed r\* component) and turns it. At a fixed KL the turn is all that matters (direction law); at a fixed step count the policy goes further along the longer target, which partly pays back the turn, so the fixed-step deficit is smaller at large m. Symmetric disagreement (K = 3) and flip noise *shorten* the target without turning it, which costs r\* gain at a fixed step count and nothing at a fixed KL.

**Prior work.** The flip-noise algebra is published: cDPO and rDPO (Chowdhury, Kini & Natarajan, arXiv 2403.00409) correct DPO for ε-flips with a 1/(1 − 2ε) factor, and the (1 − 2η) attenuation of the expected gradient is an immediate corollary; symmetric noise scaling the signal by (1 − 2ρ) is classical (van Rooyen et al., arXiv 1505.07634). Im & Li (arXiv 2510.01458) analyse finite-step preference optimisation under flips, with (1 − 2ε)² in the sample complexity, on linear models. Ren & Sutherland (arXiv 2407.10490, Prop. 1) give the one-step eNTK form of Δ log π for DPO. ROPO (arXiv 2404.04102) shows DPO is not noise-tolerant. Im & Li (arXiv 2403.18742) relate the speed of alignment to preference distinguishability. What T2.8 adds, as far as we found: label-only fixed-budget predictions (gain from the Borda projection, KL from the squared Borda norm) across misspecification types, and the contrast that a tilted minority *lengthens* the target while symmetric disagreement and flips *shorten* it, so orderings at a fixed KL and at a fixed step count differ. That is a modest increment over the kernel picture plus Theorem A, not a new dynamics result.

**What survives.** The paper's contrast (ε does not order the loss; the label target does) holds under both laws: Spearman over the six E4 cells of ε with the direction-law deficit is −0.57, and with the fixed-step deficit −0.07. Both laws are functions of the Borda target alone, as Thm A requires; they are its direction and its projection.

**Prediction E4.13** (registered before any E4 result was looked at; secondary; H2, E4.10–E4.12 unchanged). Let "measured r\*-gain deficit" be 1 − (cell's seed-mean r\* gain)/(baseline's), and "KL ratio" the cell's seed-mean KL to the reference over the baseline's.
- (a) **Model comparison on the six E4 cells (η excluded, because it motivated the law).** The fixed-step deficit has a smaller mean absolute error against the measured deficit than the direction-law deficit. *Falsified if* the direction law's error is smaller.
- (b) **KL.** Over the six E4 cells, Spearman(KL ratio, fixed-step KL ratio) ≥ 0.6, the m = 1 KL ratio is above 1.2 and the K = 3 ratio below 1.0. *Falsified if* the Spearman is ≤ 0, or m = 1's KL ratio is below 1.
- (c) If only seed 0 exists for some cells, the comparison uses what exists, paired by seed with the baseline, and says so. One-seed scores are labelled uninformative.
- **Declared after registration, before the E4 data that decide it (amendment 2026-12-04i), as additional reporting only:** a bootstrap CI (over seeds and prompts) on the MAE difference in (a), and the MAE of a zero-deficit null, since the two laws differ by at most 0.17 against a per-seed SE of 0.11–0.14; the direction law also scored on gain/√KL, its own per-unit-KL regime, since raw gain at a fixed step count is the fixed-step law's regime; (b) treated as the sharper test, with K = 3 < 1.0 the only part not implied by "a tilt adds variance"; the 2×2-Π predictor (identified on the baseline and m = 1, scored on the other cells) reported as a secondary model.

## Open points and things to verify before writing the paper

1. Loss forms of SLiC-HF, the GPO family (Tang et al. 2402.05749), ROPO, SimPO and f-DPO are quoted from memory. Check each g(x) against the papers. The SimPO row in particular contradicts `literature_audit.md` C4.1.
2. Search specifically for the linear-odd-part condition in the classification-calibration and proper-scoring literature. The functional equation in Thm A(iii) is elementary, and a statement of this kind may exist for tournament or ranking losses under another name.
3. No direction is proved for the effect of a nonlinear g on r\*; the measured sign changes with m.
4. T2.3 and T3.3 use the probit approximation and Gaussian attributes; T2.5(b) is a top-two approximation; T4.2's second proposition is a quadratic-regime statement. All are checked numerically only in the testbed's Gaussian world.
5. The AuxDPO remark in T4.3 about the LLM implementation is an argument, not a measurement. The sketch diagnostics logged by `compute_grad_sketch` decide it.
6. The win-rate predictions in E4.4–E4.6 assume the tilt direction is the only thing that changes between cells. They ignore any interaction between the sentiment axis and what the LLM can generate.
