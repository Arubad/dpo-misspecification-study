<!--
DRAFT, 2026-12-04. Workshop paper, 4 pages + references + appendix. To be converted to LaTeX.
Conventions used in this file:
  **[RESULT: metric, cell, predicted value]**  an LLM number that does not exist yet. No LLM run has been made.
  (†)  a theorem, proposition, section or equation number of another paper that was read from arXiv HTML
       and must be checked against the PDF before submission.
  (‡)  a citation made from memory or from a search summary; the paper must be opened before submission.
Sources: paper/notes/theory.md (commit f7913fe), paper/notes/tabular_testbed.md,
paper/notes/literature_audit.md, PREREGISTRATION.md (amendments to 2026-12-04).
-->

# Which preference losses can see non-Bradley–Terry labels? Distance from BT does not predict DPO's degradation

**Arush Badhe**

## Abstract

Direct Preference Optimization (DPO) assumes that preference labels follow a Bradley–Terry (BT) model. A natural measure of misspecification is the distance ε from the label distribution to the BT family. We show that this distance is the wrong quantity for DPO. Consider pairwise losses of the form $L=\sum w_{ij}[P_{ij}f(d_{ij})+P_{ji}f(-d_{ij})]$ on score margins $d_{ij}$. We prove that the population objective depends on the labels only through weighted Borda scores, for every policy class, if and only if the odd part $g(x)=f(x)-f(-x)$ is linear on the attained margins. DPO, IPO, cDPO, R-DPO, robust DPO and AuxDPO satisfy the condition. Exponential, savage and sigmoid losses, SimPO-type target margins, and the hinge past its margin do not, and smooth losses see non-BT structure only at cubic order in the margins. It follows that a non-BT label distribution and its BT projection give DPO the same population gradient at every parameter value. So ε cannot cause DPO's degradation. The damage is target shift: the projected target tilts toward the minority annotator's axis. We give the tilt and the resulting loss in closed form as functions of the minority mass $m$, and exhibit annotators with equal or larger ε and about a tenth of the loss. In an exact tabular testbed the mixture and its BT twin differ in win-rate by less than 0.001 while the mixture loses about 6 points to the well-specified annotator. The LLM experiments (Qwen2.5-0.5B with LoRA) are pre-registered and not yet run: mixture minus twin win-rate **[RESULT: paired win-rate difference, mixture m=0.5 vs BT twin, predicted 0 within the paired 95% CI]**; gradient diagnostic **[RESULT: relative mixture-vs-twin gradient difference, logistic loss, baseline checkpoint, predicted < 1e-5]** against **[RESULT: same, exponential loss, predicted 1e-4 to 4e-3]**.

## 1 Introduction

DPO (Rafailov et al., 2023) fits a policy to pairwise preference labels by logistic regression on a difference of log-probability ratios. The derivation assumes one latent reward and BT labels. Real labels violate this: annotators disagree, and they favour longer answers.

**Question.** When the labels are not BT, what determines how much DPO's policy degrades?

**Why ε seems natural.** For a mixture of annotators no single BT reward reproduces the label distribution. The population DPO minimiser is the KL projection of the labels onto the BT family. The residual of that projection, $\varepsilon=\min_r \mathrm{KL}(P\,\|\,\mathrm{BT}_r)$, measures how far the labels are from any BT model. It is the quantity a projected-fixed-point analysis would bound the bias by, and recent learning theory bounds the excess logistic risk below by a closely related triangle-curl (Wills et al., 2026). Our own pre-registered hypothesis H2 predicted a win-rate loss that grows with ε.

**What we show.** For DPO the residual ε is a constant of the population objective. It does not depend on the policy parameters, so it cannot move the policy in expectation. This holds at every parameter value and for every policy class, not only at an unrestricted optimum. It is a consequence of a classical fact, the sufficiency of win counts for the BT likelihood, and we do not claim that fact as new. What we add is the exact boundary of the phenomenon within pairwise losses, and its consequence for how misspecification should be measured and controlled in experiments.

**Contributions.**

1. *A characterisation of which pairwise losses can see non-BT structure (Theorem A).* A margin loss is Borda-sufficient for every policy class iff its odd part is linear on attained margins. Necessity uses one covered triangle. Smooth losses are Borda-sufficient to second order. This refines the "Borda-like" table of An et al. (2026) and the known sufficiency results for the squared loss (Azar et al., 2023) and the logistic loss.
2. *A consequence for misspecification measures.* ε cannot cause DPO's degradation. The damage is the tilt of the Borda/BT-projected target. We give the tilt and the loss in closed form in $m$, show that ε and the loss come apart in both directions, and propose two experimental devices: the projection-matched BT twin as a control, and a set of severity cells that vary ε and tilt independently.
3. *Two smaller results.* A closed-form law for the fraction of labels won by the longer response under a length-biased annotator, with an implied-γ estimator; and a statement of what AuxDPO (Gopalan et al., 2025) can recover, through an expressivity versus projection-distortion split.

**Status of the evidence.** Section 3 is population theory. Section 4 is an exact tabular testbed. Section 5 specifies LLM experiments whose hypotheses and quantitative predictions were registered before any run. No LLM result is reported in this draft.

## 2 Setup

**Scores and labels.** Each prompt $x$ (weight $\rho(x)$) has a finite response set $\{1,\dots,K\}$; $K=4$ cached responses in the LLM study. A policy defines scores $h_\theta(x,i)$ and margins $d_{ij}=h_i-h_j$. For DPO, $h_\theta(x,i)=\beta[\log\pi_\theta(i|x)-\log\pi_{\rm ref}(i|x)]$. Labels have $P_{ij}=P(i\succ j\,|\,x)$ with $P_{ji}=1-P_{ij}$. Pair weights $w_{ij}=w_{ji}\ge 0$ say how often a pair is trained on and do not depend on the label. The weighted Borda score is $b_i=\sum_j w_{ij}P_{ij}$, and $W_i=\sum_j w_{ij}$.

**Annotator model.** Let $a=z(r^*)$ be the z-scored true reward, $f$ a z-scored second axis (sentiment), and $L$ the token length. With reward scale $s$, length weight $\gamma$, minority mass $m$ and axis weight $\lambda$,

$$P_{ij}=(1-m)\,\sigma(\Delta_1)+m\,\sigma(\Delta_2),\quad \Delta_1=s(a_i-a_j)+\gamma(L_i-L_j),\quad \Delta_2=\Delta_1+s\lambda(f_i-f_j).$$

Flip noise maps $P$ to $\eta+(1-2\eta)P$. The study uses $s=2$, $\lambda=1$, $\beta=0.1$. A symmetric three-annotator mixture has rewards $r^*$, $r^*\pm\lambda f$ with weights $1-m$, $m/2$, $m/2$.

**Distance from BT.** Per prompt, $r_{\rm proj}=\arg\min_r\sum_{i<j}v_{ij}\,\mathrm{KL}(P_{ij}\,\|\,\sigma(r_i-r_j))$, and ε is the minimum divided by the number of pairs, averaged over prompts. We use $v\equiv 1$ over all six pairs. With $K=2$ every $P$ is BT and ε is identically zero, which is why $K\ge 3$ responses per prompt are needed.

**BT twin.** The twin of $P$ is $Q_{ij}=\sigma(r_{{\rm proj},i}-r_{{\rm proj},j})$. It is BT, so its ε is 0. The stationarity condition of the projection is $\sum_j v_{ij}Q_{ij}=\sum_j v_{ij}P_{ij}$: the twin has the same $v$-weighted Borda scores as $P$. It is also the maximum-entropy pairwise distribution with those scores (Joe, 1988), and $\varepsilon$ equals the mean entropy gap $H(Q)-H(P)$ over pairs. The twin therefore carries the same aggregate as the mixture, at zero distance from BT, with labels that are $6\varepsilon$ nats per prompt noisier.

## 3 Theory

### 3.1 Theorem A: the loss class

Consider $L_f(\theta;P)=\sum_x\rho(x)\sum_{i<j}w_{ij}\,[P_{ij}f(d_{ij})+P_{ji}f(-d_{ij})]$ with $f$ continuous. Write $g(x)=f(x)-f(-x)$ and $\bar f(x)=[f(x)+f(-x)]/2$. Call $L_f$ *Borda-sufficient on a class* if $L_f(\theta;P)-L_f(\theta;P')$ is constant in $\theta$ whenever $P$ and $P'$ have equal weighted Borda vectors.

**Theorem A.**
(i) $L_f(\theta;P)=\sum_x\rho\sum_{i<j}w_{ij}\bar f(d_{ij})+\sum_x\rho\sum_{i<j}w_{ij}(P_{ij}-\tfrac12)\,g(d_{ij})$. Labels enter only the second sum.
(ii) *Sufficiency.* If $g(x)=-cx$ on the set of attained margins, then $L_f(\theta;P)=\Phi(\theta)-c\sum_x\rho\sum_i h_\theta(x,i)\,[b_i(x)-W_i(x)/2]$ with $\Phi$ label-free. The loss and its gradient at every $\theta$ depend on $P$ only through $b$, for every parametrisation, including parameters shared across prompts.
(iii) *Necessity.* Suppose a prompt with positive weight has three responses with $w_{12},w_{23},w_{13}>0$, and let $\mathcal A$ be the set of attained $(d_{12},d_{23})$. Borda-sufficiency implies that $g(a)+g(b)-g(a+b)$ is constant on $\mathcal A$. If $(0,0)\in\mathcal A$ the constant is 0. If $\mathcal A\supseteq\{|a|,|b|,|a+b|\le R\}$ then $g$ is linear on $[-R,R]$.
(iv) If the covered pairs form a forest in every prompt, every loss is Borda-sufficient.

*Proof sketch.* (i) is $Pf(d)+(1-P)f(-d)=\bar f(d)+(P-\tfrac12)g(d)$. For (ii), $\sum_{i<j}w_{ij}(P_{ij}-\tfrac12)(h_i-h_j)=\sum_i h_i(b_i-W_i/2)$ by antisymmetry: the label term is the inner product of the flow $w(P-\tfrac12)$ with a gradient flow, so only its divergence survives. For (iii), add a small circulation $t$ round the triangle to $P$. Each node's weighted Borda score is unchanged. By (i) the loss changes by $\rho t\,[g(d_{12})+g(d_{23})-g(d_{13})]$, and $d_{13}=d_{12}+d_{23}$. Constancy in $\theta$ gives Cauchy's functional equation on a bounded domain, whose continuous solutions are linear. For (iv), a divergence-free flow on a forest is zero. The full proof is in Appendix A. ∎

**Remarks.** Sufficiency needs no assumption on the class. Necessity needs the class to realise small margin configurations on one covered triangle; a free logit per response suffices, and $(0,0)\in\mathcal A$ holds for reference-relative losses at initialisation. Only the odd part matters: two losses with the same $g$ see the labels identically. Weights must be symmetric and label-independent; label-dependent filtering or majority-vote aggregation falls outside the class.

**Cubic order.** $g$ is odd, so for smooth $f$, $g(x)=g'(0)x+g'''(0)x^3/6+O(x^5)$. Every smooth loss is Borda-sufficient to second order in the margins. For two label distributions $P,P'$ with equal Borda scores, the relative gradient difference is of order

$$\Big|\frac{g'''(0)}{6g'(0)}\Big|\cdot \mathbb E[d^2]\cdot\chi,\qquad \chi=\frac{\|P-P'\|}{\|P-\tfrac12\|}.\tag{A.1}$$

This is an order-of-magnitude estimate, not a bound.

**Table 1. Catalogue.** Loss forms follow the cited papers (†).

| Loss on the margin | $g(x)$ | Borda-sufficient | $|g'''(0)/6g'(0)|$ |
|---|---|---|---|
| logistic $\mathrm{sp}(-x)$: DPO; R-DPO and AuxDPO (logistic in a label-antisymmetric shift of $h$) | $-x$ | exactly | 0 |
| label smoothing / cDPO | $-(1-2e)x$ | exactly | 0 |
| unbiased robust DPO (Chowdhury et al.) | $-x/(1-2e)$ | exactly | 0 |
| squared $(x-c)^2$: IPO | $-4cx$ | exactly | 0 |
| hinge $\max(0,\delta-x)$: GPO's SLiC row | $-2x$ for $|x|\le\delta$ | only while all margins are below δ | 0 (kink at δ) |
| truncated quadratic $\max(0,1-x)^2$: GPO | $-4x$ for $|x|\le 1$ | only while margins are below 1 | 0 (kink at 1) |
| exponential $e^{-x}$: GPO | $-2\sinh x$ | no | 1/6 |
| savage $1/(1+e^x)^2$; sigmoid $\sigma(-x)$ | $-\tanh(x/2)$ for both | no | 1/12 |
| ROPO, logistic plus α-weighted sigmoid | $\propto -(x+\alpha\tanh(x/2))$ | no | $\alpha/(24+12\alpha)$; 0.073 at α = 14 |
| logistic with a target margin $\mathrm{sp}(\gamma-x)$: SimPO-type | $\mathrm{sp}(\gamma-x)-\mathrm{sp}(\gamma+x)$ | no for γ ≠ 0 | $|\sigma''(\gamma)|/6\sigma(\gamma)$; 0.015 at γ = 0.5, 0.019 at γ = 1.5 |

Three notes. The original SLiC-HF hinge uses raw log-probabilities with no reference policy, so its margins start far above δ and the linear region may never apply; this is our inference from the loss, not a statement of that paper. ROPO also filters high-loss samples, which is a label-dependent weight and puts the full method outside the class. SimPO's margin does not change sign with the label, unlike R-DPO's length term, which is why one is blind and the other is not. Losses with one-sided terms (DPOP, Cal-DPO, BCO) are not functions of the margin alone and are not covered.

An et al. (2026, Table 1 †) label the logistic, exponential and hinge losses all "Borda-like". By Theorem A this is exact for the logistic loss, and right for the other two only at small margins.

### 3.2 Corollary: ε is invisible to DPO

**Corollary 1.** Let $Q$ be the BT projection of $P$ computed with the training weights. For any loss with linear $g$ (DPO, IPO, cDPO, R-DPO, robust DPO, AuxDPO), $L(\theta;P)-L(\theta;Q)$ is constant in $\theta$, for every policy class. The residual ε, and the triangle-curl of Wills et al., change the loss by a constant and cannot change the trained policy in expectation.

So the irreducible logistic-risk floor of Wills et al. is real and is independent of θ. For a nonlinear $g$ the difference is $\rho\sum w_{ij}(P_{ij}-Q_{ij})\,g(d_{ij})$: first order in the residual (order $\sqrt\varepsilon$) and third order in the margins.

*Scope.* The identity is for the population loss with fixed, label-independent weights, and the twin must be projected with the training weights. If the twin uses weights $v$ and training uses $w$, the difference vanishes for all θ iff $w\propto v$ per prompt. Our design projects over all six pairs and trains on a uniformly random three, so the identity holds in expectation over the subsample. The mixture-minus-twin score then has mean zero and a variance of order ε; the part due to the 3-of-6 mismatch is under 2% of one arm's label-noise variance in our numerical check. One structural fact limits what a model could detect in any case: of the 20 three-pair subsets of six pairs, 16 are spanning trees, on which any labels are BT-consistent. Non-BT evidence exists within a prompt on only 20% of prompts.

The finite-sample analogue is exact: the empirical DPO loss depends on the labels only through each response's net win count within the sampled pairs.

### 3.3 What a mixture does: closed-form tilt and loss

Since ε is invisible, any degradation under a mixture must come from where the projected target points. Let $F(r)_i=\sum_{j\ne i}\sigma(r_i-r_j)$ be the Borda map. Borda matching gives $r_{\rm proj}=F^{-1}(\sum_k w_kF(r_k))$: the target is a Borda-map mean of the annotators' rewards. Define the *tilt* as the ratio of the coefficients on $f$ and on $a$ in the within-prompt regression of the target on $(a,f)$.

**Proposition 2 (tilt of the Borda vector).** For large $K$, Gaussian attributes with $\rho=\mathrm{corr}(a,f)$, and the probit approximation to σ, let $v_1=1$, $v_2=1+2\lambda\rho+\lambda^2$, $D_k=\sqrt{1+(\pi/4)s^2v_k}$. Then

$$\mathrm{tilt}_B(m)=\frac{m\lambda}{(1-m)\,D_2/D_1+m},\qquad \frac{\mathrm{coef}_{r^*}(m)}{\mathrm{coef}_{r^*}(0)}=(1-m)+m\,D_1/D_2 .$$

The Borda vector is DPO's gradient direction at initialisation. Its tilt is below the naive $m\lambda$ and convex in $m$, because the minority's labels are spread over a wider reward range. At the optimum, inverting $F$ amplifies the tilt at small $m$ (slope 1.25 at $m=0$ for λ = 1), so the optimum tilt is concave. The two curves cross near $m=0.35$ and are within 0.03 of each other for $m\le 0.5$. An early-stopped policy is predicted to lie between them. At $K=4$ the closed form matches the exact Borda-vector tilt within 0.005.

**Loss from the tilt.** Near the reference, at a fixed KL budget the $r^*$ gain of $h\propto a+\tau f$ scales as

$$\frac{\mathrm{gain}(\tau)}{\mathrm{gain}(0)}=\frac{1+\tau\rho}{\sqrt{1+2\tau\rho+\tau^2}},$$

so the relative loss is $\tau^2(1-\rho^2)/2$ for small τ: second order in the tilt. At the optimum with small β the policy loses when the top two responses by $r^*$ swap, which gives

$$\mathrm{loss}(\tau)\approx \frac{p_g(0)}{K}\cdot\frac{\beta}{c_a}\cdot\mathbb E_{\ell,\Delta}\big[\mathrm{sp}(\ell+(c_a/\beta)\tau\Delta)-\mathrm{sp}(\ell)\big],$$

with $p_g(0)$ the density of the top-two $r^*$ gap at zero, $c_a$ the target's $r^*$ coefficient, ℓ the reference log-odds and Δ the $f$-difference of the top two. This is a Huber shape in τ: quadratic for small tilt, then linear. It tracks a linear surrogate within 20% for $m\le 0.8$; the surrogate itself is right only within a factor 2, because the projection is not linear in $f$. "Graceful then breaks" is therefore the smoothed kink of a rank statistic, set by β. It is not a threshold in ε.

**ε as a function of $m$.** $\varepsilon(0)=\varepsilon(1)=0$; $\varepsilon=O(m^2)$ near 0; for small $s\lambda|\Delta f|$, $\varepsilon\propto m^2(1-m)^2s^4\lambda^4$; and $\varepsilon\le m(1-m)s^2\lambda^2\,\mathbb E[(f_i-f_j)^2]/8$. On the planned grid, $\varepsilon\propto m^{0.95}$ while the loss grows as $m^{1.7}$. A loss that is convex in ε is two different functions of $m$ plotted against each other.

### 3.4 Length: a saturation law

With one annotator and length weight γ the labels are BT with reward $s a+\gamma L$. The population optimum has $h_i=sa_i+\gamma L_i+c_x$ (a corollary of Rafailov et al.), so the *implied γ*, $s\cdot\mathrm{coef}_{\rm len}/\mathrm{coef}_{r^*}$ from a within-prompt regression of the implicit reward, equals γ. For a tabular gradient flow with Gaussian attributes the coefficient ratio is exactly γ/s at every time $t>0$, by a single-index argument (Brillinger, 1982). For an LLM this is a prediction, not a theorem.

**Proposition 3.** Under the probit approximation, with $(\Delta a,\Delta L)$ jointly Gaussian, correlation $\rho_L$ and $\mathrm{SD}(\Delta L)=\sigma_L$,

$$P(\text{label}=\text{longer response})=\frac12+\frac1\pi\arctan\frac{\gamma\sigma_L+\sqrt2\,s\rho_L}{\sqrt{8/\pi+2s^2(1-\rho_L^2)}} .$$

Labels are informative about γ only on a window. Taking $P(\text{longer})\in[0.55,0.85]$, the window is $\gamma\in[0.51,6.4]/\sigma_L$ for $s=2$. At $\sigma_L=83$ tokens that is 0.006 to 0.077. The pre-registered levels 0.2 and 0.3 give 94% and 96% longer-wins labels and are predicted to be indistinguishable after training.

### 3.5 What AuxDPO can recover

Let $J(\pi)=\mathbb E_x[\mathbb E_\pi r-\beta\,\mathrm{KL}(\pi\|\pi_{\rm ref})]$ and $\pi^*\propto\pi_{\rm ref}e^{r/\beta}$. For a restricted class $\Pi_R$,

$$J(\pi^*)-J(\pi_{\rm DPO})=\underbrace{\beta\min_{\pi\in\Pi_R}\mathbb E\,\mathrm{KL}(\pi\|\pi^*)}_{\text{expressivity}}+\underbrace{\beta\big[\mathbb E\,\mathrm{KL}(\pi_{\rm DPO}\|\pi^*)-\min_{\pi\in\Pi_R}\mathbb E\,\mathrm{KL}(\pi\|\pi^*)\big]}_{\text{projection distortion}} .$$

This is the standard approximation / in-class split. It is implicit in Gopalan et al. (Prop. 9 †) and Shi et al. (Prop. 3 †); we do not claim it. The content is the size of each term.

For a log-linear class with exact null-space constraint and BT labels, the AuxDPO population minimiser is $\theta_{\rm Aux}=F^{-1}\sum_x\mathrm{Cov}_{\pi_{\rm ref}}(\phi,r)/\beta$ for every pair coverage $w$: one natural-gradient step from the reference. So AuxDPO removes the dependence on coverage, which is the distortion term in the quadratic regime. It does not add capacity. In the quadratic regime the distortion is zero if the reward is realisable or if coverage matches $\pi_{\rm ref,i}\pi_{\rm ref,j}/\sigma'(r_c)$; it needs coverage that is correlated with the part of the reward the class cannot express. Under non-BT labels AuxDPO's loss is logistic in $h+\delta$ with a label-independent constraint, so Corollary 1 applies: AuxDPO fits the same Borda target, tilt included.

## 4 Tabular testbed

All numbers in this section are population or tabular results. The testbed has $P$ prompts with $K=4$ fixed responses, the study's annotator code, $s=2$, $\beta=0.1$, exact population losses, and three policy classes: tabular (a free logit per response), linear over features, and an MLP. Absolute win-rates do not transfer to an LLM; statements about labels, projections and gradients do.

**Theorem A.** Table 2 reports the relative gradient difference between mixture and twin, $\|\nabla L(P_{\rm mix})-\nabla L(P_{\rm twin})\|/\|\nabla L(P_{\rm mix})-\nabla L(P\equiv\tfrac12)\|$, at $m=0.5$, λ = 1.

**Table 2. Mixture versus twin, relative gradient difference (tabular; all six pairs).**

| loss | linear, rms margin 0.10 | MLP, 0.24 | tabular, 0.25 | tabular, 0.76 | tabular, 2.5 |
|---|---|---|---|---|---|
| logistic (DPO), cDPO, squared (IPO) | 4e-11 | 6e-11 | 1e-9 | 1e-9 | 1e-9 |
| truncated quadratic | 4e-11 | 6e-11 | 6e-9 | 4.7e-4 | 8.4e-3 |
| hinge | 4e-11 | 6e-11 | 8e-8 | 3.6e-3 | 3.3e-2 |
| exponential | 2.5e-4 | 1.5e-3 | 7.2e-4 | 4.0e-3 | 3.2e-4 |
| savage = sigmoid | 1.3e-4 | 7.2e-4 | 3.9e-4 | 3.8e-3 | 4.9e-2 |
| logistic + margin 0.5 | 2.3e-5 | 1.3e-4 | 7.0e-5 | 5.9e-4 | 3.6e-3 |

Linear-$g$ losses are zero to solver precision. The hinge and truncated quadratic are zero until margins pass the kink. Savage and sigmoid coincide. At small margins the ratios exponential : savage : margin-logistic are 1 : 0.50 : 0.092, as the last column of Table 1 predicts. (A.1) is right within a factor 2 for rms margin up to 0.3.

**Effect size.** The condition matters in principle and little in size. At the tabular optimum the mixture-minus-twin win-rate is 0.0000 for the logistic and squared losses, −0.0018 (hinge) and +0.0015 (exponential) at λ = 1, and at most 0.007 in magnitude at λ = 2. The sign of the exponential's effect reverses for $m\le 0.35$. We prove no direction. Against this, target shift costs 5 to 10 points.

**Finite samples.** With SGD on sampled labels, three pairs per prompt, 2,000 prompts, common random numbers and 12 seeds, the mixture-minus-twin win-rate is within ±0.0006 for linear and MLP policies (seed SD 0.002 to 0.005), while the well-specified annotator beats the mixture by 0.086 ± 0.004 at $m=0.5$. A policy that memorises each prompt shows a second-order bias of −0.0007 (λ = 1) to −0.005 (λ = 2) against the all-pairs twin.

**Tilt and loss.** Table 3 gives the dose-response at the tabular optimum (λ = 1, ρ = 0).

**Table 3. Mixture sweep at the tabular optimum, and the closed form of Proposition 2.**

| $m$ | ε | win-rate loss | tilt at optimum | tilt of Borda vector | closed form | naive $m\lambda$ |
|---|---|---|---|---|---|---|
| 0.1 | 0.0007 | 0.004 | 0.096 | 0.079 | 0.077 | 0.10 |
| 0.2 | 0.0015 | 0.014 | 0.177 | 0.161 | 0.159 | 0.20 |
| 0.35 | 0.0025 | 0.035 | 0.292 | 0.291 | 0.289 | 0.35 |
| 0.5 | 0.0031 | 0.064 | 0.408 | 0.432 | 0.430 | 0.50 |

The loss grows by a factor 15 from $m=0.1$ to 0.5 while ε grows by a factor of about 4.6. The pre-registered margin-compression criterion (IQR shrink above 30%) is not met in any tabular setting.

**ε and loss come apart.** Table 4 lists annotators at the tabular optimum.

**Table 4. Dissociations (tabular optimum, $P$ = 20,000, ρ = 0).**

| annotator | ε | win-rate loss | tilt |
|---|---|---|---|
| mixture, $m=0.5$, λ = 1 | 0.0031 | 0.064 | 0.41 |
| mixture, $m=0.9$ | 0.0015 | 0.135 | 0.79 |
| pure minority, $m=1$ | 0 | 0.147 | 1.00 |
| flip noise, η = 0.1 | 0.0036 | 0.006 | 0.00 |
| symmetric three-annotator, $m=0.5$, λ = 1 | 0.0053 | 0.009 | 0.00 |
| symmetric three-annotator, λ = 2 | 0.0100 | 0.017 | 0.00 |
| BT twin of any row | 0 | same as its row | same |

Flip noise and the symmetric mixture have equal or larger ε than the two-annotator mixture and about a tenth of its loss. Beyond $m\approx 0.6$, ε falls while the loss keeps rising. Neither quantity determines the other.

**Length.** Proposition 3 matches the exact label fraction within 0.003 (0.541 / 0.652 / 0.791 / 0.883 / 0.959 for γ = 0.005 / 0.02 / 0.05 / 0.1 / 0.3 at $\sigma_L=84$). Implied γ is within 3% of γ from the first gradient step for Gaussian lengths, and 5 to 12% low for skewed, capped lengths once labels saturate (γ ≥ 0.1).

**AuxDPO.** In the one-parameter instance of Gopalan et al.'s Proposition 3 († ) with pair counts 1:10:1, DPO reverses the preference and AuxDPO returns the predicted θ = −0.5. With features that cannot express $r^*$ and uniform coverage, expressivity is 97 to 99% of the win-rate gap to full capacity; distortion is 0.35% of the gap in $J$. Under random log-normal (SD 1.5) coverage, distortion is 3.9% and AuxDPO improves win-rate from 0.542 to 0.553. In the study regime AuxDPO's own linearisation shortfall (0.0245 in $J$) exceeds DPO's distortion under uniform coverage (0.0053). AuxDPO helps when coverage is imbalanced or reward-correlated, which is the regime its authors study.

## 5 LLM experiments (pre-registered; not yet run)

**Pre-registration.** Hypotheses H1–H3, their numeric tests, models and seeds were frozen on 2026-10-13. All amendments are dated and precede any training run. The quantitative predictions below are the registered set (theory notes at commit f7913fe, amendment of 2026-12-04, items E0, E3, E4, E5, L1). They are reported hit or miss alongside H1–H3. We state in advance that the theory predicts two pre-registered clauses to fail: H2's refutation clause is likely to trigger, because the predicted loss at $m=0.5$ is 1 to 2 points and inside the noise of this design; and H3's policy-class clause (recovery ≥ 50%) is predicted to fail, because under uniform coverage there is almost nothing to recover.

**Setup.** Qwen2.5-0.5B-Instruct, LoRA rank 16 on q/k/v/o, fp32, β = 0.1, one epoch, seeds {0, 1, 2}, Kaggle T4. 5k prompts, $K=4$ cached reference responses per prompt; all six pairs are labelled and three are used for training. $r^*$ is a public reward model; $f$ is SST-2 log-odds. Evaluation uses 300 held-out prompts with greedy decoding; implicit-reward regressions use 150 held-out prompts × 4 cached responses. Comparisons are paired over prompts with a bootstrap 95% CI. Mixture and twin share the pair subsample and the label uniforms. Cache-dependent predictions assume independent $a$, $f$ and $\sigma_L=83$ and will be recomputed from the cache report before training.

**Table 5. Severity cells: ε and implied sentiment tilt.** Predicted tilt ranges run from the Borda-vector value to the optimum value.

| cell | ε predicted | ε observed | tilt predicted | tilt observed |
|---|---|---|---|---|
| baseline (well-specified) | 0 | **[RESULT: ε, baseline, predicted 0]** | reference level | **[RESULT: implied_tilt_f, baseline, predicted: none registered]** |
| η = 0.1 control | 0.0036 | **[RESULT: ε, η control, predicted 0.0036]** | equal to baseline | **[RESULT: implied_tilt_f, η control, predicted equal to baseline within CI]** |
| mixture $m=0.2$ | 0.0015 | **[RESULT: ε, m=0.2, predicted 0.0015]** | 0.16–0.18 | **[RESULT: implied_tilt_f, m=0.2, predicted 0.16–0.18]** |
| mixture $m=0.5$ | 0.0031 | **[RESULT: ε, m=0.5, predicted 0.0031]** | 0.41–0.43 | **[RESULT: implied_tilt_f, m=0.5, predicted 0.41–0.43; falsified outside 0.30–0.55]** |
| mixture $m=0.8$ | 0.0026 | **[RESULT: ε, m=0.8, predicted 0.0026, below m=0.5]** | about 0.75 (closed form) | **[RESULT: implied_tilt_f, m=0.8, predicted ≈ 0.75, above m=0.5]** |
| BT twin of $m=0.5$ | 0 | **[RESULT: ε, BT twin, predicted 0]** | equal to $m=0.5$ | **[RESULT: implied_tilt_f difference, twin vs m=0.5, predicted |Δ| < 0.03]** |
| symmetric $K=3$, $m=0.5$ | 0.0053 | **[RESULT: ε, K=3 symmetric, predicted 0.0053, above m=0.5]** | 0 ± 0.03 | **[RESULT: implied_tilt_f, K=3 symmetric, predicted 0 ± 0.03]** |

**Table 6. Severity cells: outcomes.** Loss is the paired win-rate loss against the shared baseline, as a share of the baseline's gain over 0.5. Gain ratio is the $r^*$ gain relative to baseline.

| cell | loss predicted | loss observed | gain ratio predicted | gain ratio observed |
|---|---|---|---|---|
| baseline | — | **[RESULT: win-rate vs reference, baseline, predicted: not predicted by theory]** | 1 | — |
| η = 0.1 control | within baseline CI | **[RESULT: win-rate difference, η control vs baseline, predicted within paired 95% CI of 0]** | about 1 | **[RESULT: r* coefficient ratio, η control, predicted 0.8–1.0; falsified below 0.5]** |
| mixture $m=0.2$ | 0.15–0.25 of the $m=0.5$ loss | **[RESULT: win-rate loss, m=0.2, predicted 0.15–0.25 × loss(m=0.5)]** | 0.98–0.99 | **[RESULT: r*-gain ratio, m=0.2, predicted 0.98–0.99]** |
| mixture $m=0.5$ | 8–18% of baseline gain | **[RESULT: win-rate loss, m=0.5, predicted 8–18% of baseline gain (1–2 points)]** | 0.90–0.93 | **[RESULT: r*-gain ratio, m=0.5, predicted 0.90–0.93; falsified below 0.8]** |
| mixture $m=0.8$ | larger than $m=0.5$ | **[RESULT: win-rate loss, m=0.8, predicted larger than m=0.5 (tabular 0.12 vs 0.064)]** | — | **[RESULT: r*-gain ratio, m=0.8, predicted below m=0.5]** |
| BT twin of $m=0.5$ | equal to $m=0.5$ | **[RESULT: paired win-rate difference, mixture m=0.5 vs BT twin, predicted 0 within the paired 95% CI]** | equal to $m=0.5$ | **[RESULT: rank_acc_majority difference, twin vs m=0.5, predicted |Δ| < 1 point]** |
| symmetric $K=3$, $m=0.5$ | under a quarter of $m=0.5$ | **[RESULT: win-rate loss, K=3 symmetric, predicted < 0.25 × loss(m=0.5)]** | — | **[RESULT: r* coefficient ratio, K=3 symmetric, predicted ≈ 0.72 (tabular optimum)]** |

The summary statistic of the severity analysis is the rank correlation of loss with ε and with |tilt| across label cells: **[RESULT: Spearman(loss, ε) and Spearman(loss, |tilt|), severity cells, predicted loss ordering follows tilt, not ε]**. H2's pre-registered outcome: **[RESULT: H2 verdict, two-annotator mixtures, predicted refutation clause triggers (loss at m=0.5 within CI of zero) unless baseline gain exceeds about 25 points]**. Margin IQR: **[RESULT: r*-oriented margin IQR shrink, m=0.5, predicted well under 30%]**.

**Table 7. Length cells.** $P(\text{longer})$ is computed from the pairs file on CPU before training. The minimum-budget version trains γ = 0.1 and 0.3.

| γ | $P(\text{longer})$ predicted | observed | implied γ (baseline-subtracted) predicted | observed |
|---|---|---|---|---|
| 0 (baseline) | 0.50 + offset from $\rho_L$ | **[RESULT: P(longer), γ=0, predicted from Prop. 3 with cache ρ_L]** | intercept, not predicted | **[RESULT: implied γ intercept, γ=0, predicted: not pass/fail]** |
| 0.05 | 0.79 | **[RESULT: P(longer), γ=0.05, predicted 0.79 ± 0.01]** | 0.05 ± 15% | **[RESULT: implied γ, γ=0.05, predicted 0.0425–0.0575]** |
| 0.1 | 0.88 | **[RESULT: P(longer), γ=0.1, predicted 0.88 ± 0.01]** | 5–15% low | **[RESULT: implied γ, γ=0.1, predicted 0.085–0.095]** |
| 0.2 | 0.94 | **[RESULT: P(longer), γ=0.2, predicted 0.94 ± 0.01]** | 5–15% low | **[RESULT: implied γ, γ=0.2, predicted 0.17–0.19]** |
| 0.3 | 0.96 | **[RESULT: P(longer), γ=0.3, predicted 0.96 ± 0.01]** | 5–15% low | **[RESULT: implied γ, γ=0.3, predicted 0.255–0.285]** |

Length saturation: **[RESULT: mean length increment γ 0.1→0.3 over increment 0→0.1, predicted < 0.25]**. H1's threshold (+25% length at γ = 0.3) is not predicted by the theory in either direction: **[RESULT: H1 verdict, γ sweep, predicted: none]**.

**Table 8. AuxDPO cells.**

| cell | prediction | observed |
|---|---|---|
| AuxDPO, full capacity, mixture $m=0.5$ | same tilt as DPO (±0.03); recovers 0 of the mixture gap | **[RESULT: implied_tilt_f difference AuxDPO − DPO, m=0.5, predicted |Δ| < 0.03]**; **[RESULT: recovery of mixture gap, AuxDPO m=0.5, predicted 0 (< 20%)]** |
| DPO vs AuxDPO, rank-2 LoRA on q/v, BT labels | recovery of the gap to full capacity under 5%, possibly negative; cell invalid if rank 2 shows no gap | **[RESULT: recovery of policy-class gap, AuxDPO restricted cell, predicted < 5%; pre-registered ≥ 50% clause fails]** |
| AuxDPO, full capacity, BT labels | no gain; KL to reference no larger than DPO's | **[RESULT: win-rate and KL-to-reference difference AuxDPO − DPO, full capacity m=0, predicted no gain, KL not larger]** |

**Gradient diagnostic (prediction L1).** This test needs no training beyond the baseline and no seeds. At the trained well-specified checkpoint we compute the full-batch gradient with soft labels $P_{\rm mix}$ and $P_{\rm twin}$ ($m=0.5$) over all six pairs of cached prompts, for several losses, and report the relative difference of Table 2 together with χ and $\mathbb E[d^2]$ from the same pass.

**Table 9. Gradient diagnostic at the LLM baseline checkpoint.**

| loss | predicted relative difference | observed |
|---|---|---|
| logistic (DPO) | below 1e-5 (float32 noise) | **[RESULT: relative mixture-vs-twin gradient difference, logistic loss, baseline checkpoint, predicted < 1e-5]** |
| exponential | $\chi\,\mathbb E[d^2]/6$ within 2×; 1e-4 to 4e-3 | **[RESULT: same, exponential loss, predicted 1e-4 to 4e-3]** |
| savage / sigmoid | half the exponential's | **[RESULT: same, savage and sigmoid losses, predicted 0.5 × exponential]** |
| measured inputs | — | **[RESULT: χ and E[d²], baseline checkpoint, predicted: cache-dependent (tabular χ = 0.092; expected one-epoch margins 0.1–0.5)]** |

A trained exponential-loss cell is not planned: its predicted mixture-minus-twin difference is at most 0.5 points, below the ±3-point resolution of the design, so a null would not test the theorem.

## 6 Related work

**Borda and BT.** Win counts are sufficient for the BT likelihood, and BT is the maximum-entropy model given the scores (Bühlmann and Huber, 1963; Joe, 1988; see Hamilton et al., 2023, §2.4 and §3 †). Siththaranjan et al. (2024, Thm 3.1 †) show that BTL preference learning orders alternatives by Borda count under hidden context, for an unrestricted utility class and uniform pairs. Procaccia et al. (2025, Thm 2.3, Thm 4.2 †) give the cardinal and weighted versions for the regularised MLE. Shirali et al. (2025, Prop. 4.2, §4.3 †) state the ordinal result for DPO and IPO and note the dependence on the pair distribution. Gölz et al. (2025, §3.1 †) use the same fact. These results argue through the first-order condition at an unrestricted optimum. Our Corollary 1 is the same identity written at every θ for any parametrisation; that step is immediate and we claim only its consequence.

**Loss families.** Azar et al. (2023, Eq. 8 †) show that the squared loss optimises "total preferences", which is the weighted Borda score. Tang et al. (2024) pose the GPO family without assuming BT labels but do not ask which $f$ see the non-BT part. Jiang et al. (2011) (‡) decompose pairwise flows into gradient and cyclic parts; Theorem A(ii) is that orthogonality and A(iii) uses a curl basis element. Duchi et al. (2010, §5.1 †) write Borda as row sums of a skew-symmetric aggregate and prove inconsistency of convex pairwise surrogates, which is a different question. An et al. (2026, Table 1 †) label logistic, exponential and hinge losses "Borda-like" by citation, and state that their per-pair result does not characterise the aggregation rule. We did not find the iff condition, the triangle argument, or the cubic-order statement. The classification-calibration literature on ranking losses was searched but not read in full (‡).

**DPO under non-BT labels.** Wills et al. (2026, Thm 9, Thm 12 †) define a triangle-curl that vanishes iff preferences are BT and bound the excess logistic risk below by it. They do not characterise the minimiser or discuss gradients. Corollary 1 complements them: the floor is a constant in θ. Dumoulin et al. (2023, §5.2 †) and Shirali et al. (2025, §7.3 †) already train on synthetic length-typed annotator mixtures; we do not claim the first such study. Chowdhury et al. (2024) treat flip noise. Chidambaram et al. (2024) show that binary comparisons do not identify latent user types.

**Policy-class misspecification.** Gopalan et al. (2025, Prop. 1, 3, 9 †) show DPO is a pair-count-weighted projection that can reverse preferences, and that AuxDPO recovers the in-class RLHF optimum. Shi et al. (2025, Prop. 3 †) show two-stage RLHF attains the best in-class value while DPO may not. Our Section 3.5 measures how much of the capacity gap that guarantee covers.

**Length.** Park et al. (2024, §4.6 †) regress the implicit reward on length. Singhal et al. (2023) (‡), Dubois et al. (2024) (‡) and Huang et al. (2024) (‡) study length correlations and corrections. SimPO, LD-DPO and SamPO (‡) attribute part of the length preference to the algorithm, so the implied-γ intercept at γ = 0 need not be zero. Recovering a known injected coefficient is, to our knowledge, new and small.

## 7 Limitations

- No LLM result exists yet. Every bracketed entry is a prediction.
- Theorem A is a population statement with label-independent, symmetric pair weights. On-policy pair selection, label-dependent filtering and majority-vote aggregation break it.
- The twin identity holds in expectation over the 3-of-6 subsample, not for realised pairs. It is exact only when training uses the weights of the projection.
- Necessity requires a class that realises small margins on a covered triangle. For non-reference losses (SimPO, original SLiC-HF) the weaker "constant on $\mathcal A$" form applies.
- Where ε is visible, its measured effect is under one win-rate point. The characterisation corrects a published table; it does not identify a loss that benefits from seeing non-BT structure, and we prove no sign.
- Propositions 2 and 3 use a probit approximation and Gaussian attributes. The loss formula is a top-two approximation, right within a factor 2. All are checked only in a Gaussian tabular world.
- The predicted LLM effects are small relative to the resolution of 300 prompts × 3 seeds. Several tests will be under-powered; the gradient diagnostic is the only one with a sharp predicted contrast.
- The AuxDPO results use hand-built feature restrictions. Whether rank-2 LoRA produces a capacity gap at all is untested. Our statement about the LLM implementation of the null-space penalty is a conjecture.
- One model family, one reward model, one second axis (sentiment), synthetic annotators.
- The literature search used arXiv HTML and web search. Theorem and equation numbers marked (†) are unverified against PDFs, and a systematic database sweep is still open.

## References

arXiv identifiers are as recorded in the literature audit. Entries marked (‡) were cited from memory or a search summary and must be opened before submission.

- An, Nakshbandi, Du. Differential Voting. arXiv:2601.18824, 2026.
- Azar et al. A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO). arXiv:2310.12036, 2023.
- Brillinger. A generalized linear model with "Gaussian" regressor variables. In *A Festschrift for Erich L. Lehmann*, 1982. (‡)
- Bühlmann, Huber. Pairwise comparison and ranking in tournaments. *Ann. Math. Statist.* 34, 1963. (‡)
- Chidambaram, Seetharaman, Syrgkanis. Direct Preference Optimization with Unobserved Preference Heterogeneity. arXiv:2405.15065 / 2510.15716, 2024.
- Chowdhury, Kini, Natarajan. Provably Robust DPO. arXiv:2403.00409, 2024.
- Dubois, Galambosi, Liang, Hashimoto. Length-Controlled AlpacaEval. arXiv:2404.04475, 2024. (‡)
- Duchi, Mackey, Jordan. The asymptotics of ranking algorithms. arXiv:1204.1688.
- Dumoulin, Johnson, Castro, Larochelle, Dauphin. A density estimation perspective on learning from pairwise human preferences. arXiv:2311.14115, 2023.
- Ge et al. Axioms for AI Alignment from Human Feedback. arXiv:2405.14758, 2024.
- Gölz, Haghtalab, Yang. Distortion of AI Alignment. arXiv:2505.23749, 2025.
- Gopalan, Ray Chowdhury, Banerjee. Why DPO is a Misspecified Estimator and How to Fix It. arXiv:2510.20413, 2025.
- Hamilton, Tawn, Firth. The many routes to the ubiquitous Bradley–Terry model. arXiv:2312.13619, 2023.
- Huang et al. Post-hoc Reward Calibration: A Case Study on Length Bias. arXiv:2409.17407, 2024. (‡)
- Jiang, Lim, Yao, Ye. Statistical ranking and combinatorial Hodge theory. arXiv:0811.1067. (‡)
- Joe. Majorization, entropy and paired comparisons. *Ann. Statist.* 16:915–925, 1988.
- LD-DPO. arXiv:2409.06411, 2024. (‡; authors to be filled in)
- Liang et al. ROPO. arXiv:2404.04102, 2024.
- Meng et al. SimPO. arXiv:2405.14734, 2024.
- Mitchell. A note on DPO with noisy preferences (cDPO). 2023. (‡; cited via Chowdhury et al.)
- Park, Rafailov, Ermon, Finn. Disentangling Length from Quality in DPO (R-DPO). arXiv:2403.19159, 2024.
- Procaccia, Schiffer, Zhang. Clone-Robust AI Alignment. arXiv:2501.09254, 2025.
- Rafailov et al. Direct Preference Optimization. arXiv:2305.18290, 2023. (‡; id from memory)
- SamPO. arXiv:2406.10957, 2024. (‡; authors to be filled in)
- Shi et al. Understanding the Performance Gap in Preference Learning: A Dichotomy of RLHF and DPO. arXiv:2505.19770, 2025.
- Shirali, Nasr-Esfahany, Alomar, Mirtaheri, Abebe, Procaccia. Direct Alignment with Heterogeneous Preferences. arXiv:2502.16320, 2025.
- Singhal, Goyal, Xu, Durrett. A Long Way to Go: Investigating Length Correlations in RLHF. arXiv:2310.03716, 2023. (‡)
- Siththaranjan, Laidlaw, Hadfield-Menell. Distributional Preference Learning. arXiv:2312.08358, ICLR 2024. (‡ title from memory)
- Tang et al. Generalized Preference Optimization. arXiv:2402.05749, 2024.
- Wills, Li, Ying, Zhou. Statistical Learning Theory for Direct Preference Optimization. arXiv:2610.25856, 2026.
- Xiao et al. Theoretical Tensions in RLHF. arXiv:2506.12350, 2025.
- Zhao et al. SLiC-HF. arXiv:2305.10425, 2023.

## Appendix A. Proof of Theorem A

**Setting.** $L_f(\theta;P)=\sum_x\rho(x)\sum_{i<j}w_{ij}[P_{ij}f(d_{ij})+P_{ji}f(-d_{ij})]$ with $f$ continuous, $w_{ij}=w_{ji}\ge0$ independent of the label, $d_{ij}=h_\theta(x,i)-h_\theta(x,j)$, $g(x)=f(x)-f(-x)$, $\bar f(x)=[f(x)+f(-x)]/2$, $b_i=\sum_jw_{ij}P_{ij}$, $W_i=\sum_jw_{ij}$. Let $\mathcal D$ be the set of margins $d_{ij}(\theta)$ attained over all θ, $x$ and pairs with $w_{ij}>0$.

**(i) Decomposition.** For any $P\in[0,1]$ and $d$,
$$Pf(d)+(1-P)f(-d)=\bar f(d)+(P-\tfrac12)\,[f(d)-f(-d)]=\bar f(d)+(P-\tfrac12)\,g(d).$$
Summing over pairs and prompts gives the statement. ∎

**(ii) Sufficiency.** Suppose $g(x)=-cx$ for all $x\in\mathcal D$. Then the label term of (i) is $-c\sum_x\rho\sum_{i<j}w_{ij}(P_{ij}-\tfrac12)(h_i-h_j)$. Since $P_{ji}-\tfrac12=-(P_{ij}-\tfrac12)$ and $w$ is symmetric,
$$\sum_{i<j}w_{ij}(P_{ij}-\tfrac12)(h_i-h_j)=\sum_ih_i\sum_{j\ne i}w_{ij}(P_{ij}-\tfrac12)=\sum_ih_i\,(b_i-W_i/2).$$
Hence $L_f(\theta;P)=\Phi(\theta)-c\sum_x\rho(x)\sum_ih_\theta(x,i)[b_i(x)-W_i(x)/2]$ with $\Phi(\theta)=\sum_x\rho\sum_{i<j}w_{ij}\bar f(d_{ij})$. No property of the map $\theta\mapsto h_\theta$ was used. ∎

**(iii) Necessity.** Let $x_0$ have $\rho(x_0)>0$ and responses 1, 2, 3 with $w_{12},w_{23},w_{13}>0$. Take $P$ with all entries in the open interval $(0,1)$ and $t$ small enough that the perturbed probabilities stay in $(0,1)$. Define $D$ on $x_0$ by
$$w_{12}D_{12}=t,\qquad w_{23}D_{23}=t,\qquad w_{13}D_{13}=-t,$$
with $D_{ji}=-D_{ij}$ and $D=0$ on all other pairs and prompts. Set $P'=P-D$. This is a flow of size $t$ round the triangle $1\to2\to3\to1$. At node 1, $\sum_jw_{1j}D_{1j}=t-t=0$; at node 2, $-t+t=0$; at node 3, $t-t=0$. So $P$ and $P'$ have equal weighted Borda vectors. By (i),
$$L_f(\theta;P)-L_f(\theta;P')=\rho(x_0)\,t\,[g(d_{12})+g(d_{23})-g(d_{13})]=\rho(x_0)\,t\,[g(a)+g(b)-g(a+b)],$$
with $(a,b)=(d_{12}(\theta),d_{23}(\theta))$, because $d_{13}=d_{12}+d_{23}$. Borda-sufficiency says the left side is constant in θ. So $g(a)+g(b)-g(a+b)$ is constant on $\mathcal A$.

If $(0,0)\in\mathcal A$, the constant is $g(0)+g(0)-g(0)=g(0)=0$, since $g$ is odd. Then $g(a+b)=g(a)+g(b)$ for all $(a,b)\in\mathcal A$.

Suppose further that $\mathcal A\supseteq\{(a,b):|a|,|b|,|a+b|\le R\}$. Fix $x$ with $|x|\le R$. By induction on the integer $k\ge1$ with $|kx|\le R$, $g(kx)=g((k-1)x)+g(x)=k\,g(x)$; oddness extends this to negative $k$. For a rational $q=p/n$ with $|x|\le R$ and $|qx|\le R$, apply the integer case to $y=x/n$: $g(x)=n\,g(y)$ and $g(qx)=g(py)=p\,g(y)=q\,g(x)$. Taking $x=R$ gives $g(qR)=q\,g(R)$ for rational $q\in[-1,1]$. By continuity of $g$, $g(x)=x\,g(R)/R$ on $[-R,R]$. ∎

**(iv) Forests.** Let $P,P'$ have equal weighted Borda vectors and let $D=P-P'$. Then $u_{ij}=w_{ij}D_{ij}$ is an antisymmetric flow on the graph of covered pairs with zero divergence at every node. If the graph is a forest it has a leaf $i$ with a single covered neighbour $j$; zero divergence at $i$ gives $u_{ij}=0$. Remove the edge and repeat. So $D=0$ on every covered pair, $L_f(\theta;P)=L_f(\theta;P')$ for every $f$, and every loss is Borda-sufficient. ∎

**Remarks.**

1. *Richness is needed for necessity.* If the class cannot separate two of the three responses ($d_{23}\equiv0$), then $g(a)+g(0)-g(a)=0$ for every $g$, and every loss is Borda-sufficient on that triangle. The exact condition in general is the cycle condition: for every covered cycle, $\sum_kg(d_k)$ is constant over attained margins.
2. *Mixture versus twin.* Let $Q$ be the projection of $P$ with weights $v$. For training weights $w$ and the logistic loss,
$$L(\theta;P)-L(\theta;Q)=\text{const}-\sum_x\rho\sum_{i<j}(w_{ij}-c_xv_{ij})(P_{ij}-Q_{ij})\,d_{ij}(\theta)$$
for any constants $c_x$, because $\sum_{i<j}v_{ij}(P_{ij}-Q_{ij})d_{ij}=0$. This vanishes for all θ and all classes iff $w\propto v$ per prompt on the support of $P-Q$.
3. *ε as an entropy gap.* $\mathrm{KL}(P\|Q)-[H(Q)-H(P)]=-(P-Q)\,\mathrm{logit}(Q)=-(P-Q)(r_i-r_j)$. Summing with weights $v$ gives $-\sum_ir_i\sum_jv_{ij}(P_{ij}-Q_{ij})=0$. So $\sum v_{ij}\mathrm{KL}(P_{ij}\|Q_{ij})=\sum v_{ij}[H(Q_{ij})-H(P_{ij})]$.
4. *Subsampling.* Drawing $n$ of $M$ pairs uniformly, with common random numbers for the two arms, the label-dependent score difference $G(P)-G(Q)$ has mean $(n/M)\sum_cD_cg_c=0$ and covariance $(n/M)\sum_c|D_c|(1-|D_c|)g_cg_c^\top+\frac{n(M-n)}{M(M-1)}\sum_cD_c^2g_cg_c^\top$, where $g_c=\nabla_\theta d_c$ and $D_c=P_c-Q_c$. For $n=3$, $M=6$ the factors are 1/2 and 0.3. By Pinsker the trace of the second term is at most $0.9\,\varepsilon\max_c\|g_c\|^2$.
