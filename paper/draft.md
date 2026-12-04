<!--
DRAFT, 2026-12-04 (revised after amendment 2026-12-04d). Workshop paper, 4 pages + references + appendix. To be converted to LaTeX.
Conventions used in this file:
  **[RESULT: metric, cell, predicted value]**  an LLM number that does not exist yet. No LLM run has been made.
  (†)  a theorem, proposition, section or equation number of another paper that was read from arXiv HTML
       and must be checked against the PDF before submission.
  (‡)  a citation made from memory or from a search summary; the paper must be opened before submission.
Sources: paper/notes/theory.md (as of commit e210442, incl. "Restatement", T3.4, "Label-only target geometry"),
paper/notes/tabular_testbed.md, paper/notes/literature_audit.md (incl. Addendum), PREREGISTRATION.md §8
(amendments to 2026-12-04d), PROGRESS.md (from "02:47: pilot cache report").
Cache numbers: theory_checks/outputs/cache_predictions_full.json (full 5,000-prompt cache, incl. m = 1) and
data/full_cache_report.json; pilot values in cache_predictions_pilot.json. Testbed (Table 5): outputs/check_severity_tabular_full.txt (pilot-matched version: check_severity_tabular.txt).
-->

# Distance from Bradley–Terry is invisible to DPO: separating ε from target shift

**Arush Badhe**

## Abstract

DPO assumes Bradley–Terry (BT) labels, and a natural measure of misspecification is the distance ε from the labels to the BT family. For DPO, ε is a constant of the population objective: labels and their BT projection give the same gradient at every parameter value, for every policy class, by the classical sufficiency of win counts. What labels change is DPO's target, their weighted Borda vector, which can be computed before training. We test this contrast with a Borda-matched BT twin (ε = 0, same target), a label-only predicted r\*-gain deficit (one minus the cosine of the Borda target with r\*, relative to the baseline's), and seven label cells whose ε and predicted deficit disagree in order (rank correlation −0.43 on our response cache), including a single shifted annotator with ε = 0 and the largest predicted shift. In an exact tabular testbed matched to that cache, the deficit matches each cell's r\*-gain loss in order and size (Spearman 0.93–0.96; within 13% of the loss near the reference; for ε, −0.46 to −0.61). An organising result (Theorem A) delimits the losses this applies to: DPO, IPO, cDPO, R-DPO and AuxDPO are blind to non-BT structure; exponential, sigmoid and SimPO-type losses see it at cubic order; the hinge only on triangles straddling its kink. The LLM experiments (Qwen2.5-0.5B, LoRA) are pre-registered and not yet run: **[RESULT: Spearman(relative r\*-loss, predicted deficit) minus Spearman(relative r\*-loss, ε), six E4.10 cells, predicted > 0]**; gradient diagnostic **[RESULT: relative mixture-vs-twin gradient difference, logistic loss, baseline checkpoint, predicted < 1e-5]** against **[RESULT: same, exponential loss, predicted 1e-4 to 4e-3]**.

## 1 Introduction

DPO (Rafailov et al., 2023) fits a policy to pairwise labels by logistic regression on a difference of log-probability ratios, assuming one latent reward and BT labels. Real annotators disagree, so the labels are not BT. What, then, determines what DPO learns?

A natural answer is the distance from BT, $\varepsilon=\min_r \mathrm{KL}(P\,\|\,\mathrm{BT}_r)$, the residual of the KL projection that population DPO computes. Wills et al. (2026) bound the excess logistic risk below by a related triangle-curl, and our own pre-registered hypothesis H2 predicted a win-rate loss that grows with ε.

But for DPO, ε is a constant of the population objective at every parameter value and for every policy class, so it cannot move the policy in expectation. This follows from the classical sufficiency of win counts, which we do not claim. What labels change is the *target shift*: where the weighted Borda vector, which DPO does see, points relative to the true reward. It can be computed before training, and we build a test around it that can fail.

**Contributions.**

1. *An ε-versus-target-shift test:* the Borda-matched BT twin (same target, ε = 0); a label-only predicted r\*-gain deficit, 1 − cos(Borda target, r\*)/cos(baseline target, r\*), computed on the response cache before training; and seven label cells whose ε and deficit disagree in order, including $m=1$ with ε = 0 and the largest predicted shift. In a testbed matched to the cache, the deficit predicts each cell's r\*-gain loss in order and size; ε does not.
2. *An organising result (Theorem A)* on which pairwise losses are blind to non-BT structure. The likelihood case is classical (Bühlmann and Huber, 1963 ‡) and the second-order version is implicit in GPO (Tang et al., 2024 ‡); ours are the characterisation for non-likelihood surrogates (stated for arbitrary policy classes, which is immediate once the loss is a function of margins), the cycle condition, the cubic-order sensitivity and a catalogue.
3. *Smaller results:* the target's tilt in closed form in the minority mass $m$, and what AuxDPO (Gopalan et al., 2025) can recover.

Section 3 is population theory, Section 4 an exact tabular testbed, Section 5 the pre-registered LLM experiments. No LLM result is reported.

## 2 Setup

**Scores and labels.** Each prompt $x$ (weight $\mu(x)$) has responses $\{1,\dots,K\}$, $K=4$ in the LLM study. A policy defines scores $h_\theta(x,i)$ and margins $d_{ij}=h_i-h_j$; for DPO, $h_\theta(x,i)=\beta[\log\pi_\theta(i|x)-\log\pi_{\rm ref}(i|x)]$. Labels have $P_{ij}=P(i\succ j\,|\,x)=1-P_{ji}$. Pair weights $w_{ij}=w_{ji}\ge 0$ (how often a pair is trained on) do not depend on the label. The weighted Borda score is $b_i=\sum_j w_{ij}P_{ij}$; $W_i=\sum_j w_{ij}$.

**Annotator model.** Let $a=z(r^*)$ be the z-scored true reward, $f$ a z-scored second axis (sentiment) and $L$ the token length. With reward scale $s$, length weight $\gamma$, minority mass $m$ and axis weight $\lambda$,

$$P_{ij}=(1-m)\,\sigma(\Delta_1)+m\,\sigma(\Delta_2),\quad \Delta_1=s(a_i-a_j)+\gamma(L_i-L_j),\quad \Delta_2=\Delta_1+s\lambda(f_i-f_j).$$

Flip noise maps $P$ to $\eta+(1-2\eta)P$. We use $s=2$, $\lambda=1$, $\beta=0.1$. The symmetric three-annotator mixture has rewards $r^*$, $r^*\pm\lambda f$ with weights $1-m$, $m/2$, $m/2$. At $m=1$ all labels come from the single BT annotator $r^*+\lambda f$.

**Distance from BT and the twin.** Per prompt, $r_{\rm proj}=\arg\min_r\sum_{i<j}v_{ij}\,\mathrm{KL}(P_{ij}\,\|\,\sigma(r_i-r_j))$ with $v\equiv 1$ over all six pairs; ε is the minimum per pair, averaged over prompts ($K\ge3$ is needed, since every $P$ on two responses is BT). The twin $Q_{ij}=\sigma(r_{{\rm proj},i}-r_{{\rm proj},j})$ is BT (ε = 0) and, by stationarity, has the same $v$-weighted Borda scores as $P$. It is the maximum-entropy distribution with those scores (Joe, 1988), and ε equals the mean entropy gap $H(Q)-H(P)$ (Appendix A).

## 3 Theory

### 3.1 Theorem A: which pairwise losses can see non-BT structure

Consider $L_f(\theta;P)=\sum_x\mu(x)\sum_{i<j}w_{ij}\,[P_{ij}f(d_{ij})+P_{ji}f(-d_{ij})]$ with $f$ continuous, odd part $g(x)=f(x)-f(-x)$ and even part $\bar f(x)=[f(x)+f(-x)]/2$. Call $L_f$ *Borda-sufficient* on a class if $L_f(\theta;P)-L_f(\theta;P')$ is constant in θ whenever $P$ and $P'$ have equal weighted Borda vectors. Since $Pf(d)+(1-P)f(-d)=\bar f(d)+(P-\tfrac12)g(d)$, labels enter only through $\sum w_{ij}(P_{ij}-\tfrac12)\,g(d_{ij})$.

**Theorem A.** Let the weights be symmetric and label-independent.

- **(A-universal)** $L_f$ is Borda-sufficient for every policy class, weighting and $P$ iff $g$ is linear. Then $L_f(\theta;P)=\Phi(\theta)-c\sum_x\mu\sum_i h_\theta(x,i)[b_i(x)-W_i(x)/2]$ with Φ label-free, for any parametrisation, including parameters shared across prompts.
- **(A-class)** On a given class, with $P$ interior on the covered pairs, $L_f$ is Borda-sufficient iff for every covered cycle the oriented sum $\sum_k\pm g(d_k(\theta))$ is constant in θ. On a forest of covered pairs every loss is Borda-sufficient.
- **(A-analytic)** If $f$ is real-analytic and the attained set of $(d_{12},d_{23})$ on one covered triangle contains an open set (e.g. the Jacobian of $\theta\mapsto(d_{12},d_{23})$ has rank 2 at one θ), Borda-sufficiency forces $g$ to be linear.
- **(Hinge exception)** For the hinge $\max(0,\delta-x)$, $g(a)+g(b)-g(a+b)=-\delta$ when $a,b>\delta$: a constant. The hinge is blind while a triangle's margins are all below δ and again once they are all past δ with a fixed ordering of the three responses; it sees non-BT structure only through triangles that straddle ±δ or change ordering.

*Proof idea* (Appendix A). Distributions with equal Borda vectors differ by cycle flows (Jiang et al., 2011 ‡); a flow $t$ round a triangle changes the loss by $\mu t[g(a)+g(b)-g(a+b)]$, $(a,b)=(d_{12},d_{23})$, which gives Cauchy's equation. ∎

**Cubic order.** $g$ is odd, so for smooth $f$, $g(x)=g'(0)x+g'''(0)x^3/6+O(x^5)$: every smooth loss is Borda-sufficient to second order. As a heuristic, not a bound, the relative gradient difference between two distributions with equal Borda vectors is of order

$$\Big|\frac{g'''(0)}{6g'(0)}\Big|\cdot \mathbb E[d^2]\cdot\chi,\qquad \chi=\frac{\|P-P'\|}{\|P-\tfrac12\|}.\tag{A.1}$$

**Table 1. Catalogue.** Loss forms follow the cited papers (†).

| Loss on the margin | $g(x)$ | Borda-sufficient | $|g'''(0)/6g'(0)|$ |
|---|---|---|---|
| logistic $\mathrm{sp}(-x)$: DPO; R-DPO and AuxDPO (logistic in $h-\alpha\cdot\mathrm{len}$ and $h+\delta$ respectively) | $-x$ | exactly | 0 |
| label smoothing / cDPO | $-(1-2e)x$ | exactly | 0 |
| unbiased robust DPO (Chowdhury et al.) | $-x/(1-2e)$ | exactly | 0 |
| squared $(x-\kappa)^2$: IPO | $-4\kappa x$ | exactly | 0 |
| hinge $\max(0,\delta-x)$: GPO's SLiC row | $-2x$ for $|x|\le\delta$, then $-(\delta+|x|)\,\mathrm{sign}\,x$ | except on triangles whose margins straddle ±δ | 0 (kink at δ) |
| truncated quadratic $\max(0,1-x)^2$: GPO | $-4x$ for $|x|\le 1$ | while margins are below 1 | 0 (kink at 1) |
| exponential $e^{-x}$: GPO | $-2\sinh x$ | no | 1/6 |
| savage $1/(1+e^x)^2$; sigmoid $\sigma(-x)$ | $-\tanh(x/2)$ for both | no | 1/12 |
| ROPO, logistic plus α-weighted sigmoid | $\propto -(x+\alpha\tanh(x/2))$ | no | $\alpha/(24+12\alpha)$; 0.073 at α = 14 |
| logistic with a target margin $\mathrm{sp}(\gamma-x)$: SimPO-type | $\mathrm{sp}(\gamma-x)-\mathrm{sp}(\gamma+x)$ | no for γ ≠ 0 | $|\sigma''(\gamma)|/6\sigma(\gamma)$; 0.015 at γ = 0.5, 0.019 at γ = 1.5 |

ROPO's sample filtering is a label-dependent weight, outside the class; SimPO's margin, unlike R-DPO's length term, does not change sign with the label; losses with one-sided terms (DPOP, Cal-DPO, BCO) are not covered. An et al. (2026, Table 1 †) call the logistic, exponential and hinge losses "Borda-like"; this is exact only for the logistic.

**What is not ours.** For likelihood losses, "win counts are sufficient iff BT" is classical (Bühlmann and Huber, 1963 ‡; Huber, 1963 ‡); GPO's Taylor expansion around zero margin (Tang et al., 2024 ‡) implies the second-order statement; the squared-loss case is Azar et al. (2023). Theorem A organises these and is not the paper's main claim.

### 3.2 Corollary: ε is invisible to DPO

**Corollary 1.** Let $Q$ be the BT projection of $P$ computed with the training weights. For any loss with linear $g$, $L(\theta;P)-L(\theta;Q)$ is constant in θ for every policy class. The residual ε, and the triangle-curl of Wills et al., change the loss by a constant and cannot change the trained policy in expectation. For nonlinear $g$ the difference is $\sum_x\mu\sum w_{ij}(P_{ij}-Q_{ij})g(d_{ij})$: first order in the residual (order $\sqrt\varepsilon$), third order in the margins.

*Scope.* The identity needs fixed, label-independent weights; with twin weights $v$ and training weights $w$ it holds for all θ and every label distribution iff $w\propto v$ per prompt (for one fixed $P$, iff $w(P-Q)$ has zero divergence at every response, which $w\propto v$ guarantees). We project over all six pairs and train on a random three, so it holds in expectation over the subsample. Of the 20 three-pair subsets, 16 are spanning trees, on which any labels are BT-consistent, so only 20% of prompts carry non-BT evidence. Trained twin cells therefore test Theorem A only in expectation; the direct test is a full-batch gradient over all six pairs (Section 5).

### 3.3 Target shift, computed from labels alone

Since ε is invisible, what a label cell asks the policy to learn is set by its Borda vector. With $F(r)_i=\sum_{j\ne i}\sigma(r_i-r_j)$, Borda matching gives $r_{\rm proj}=F^{-1}(\sum_k m_kF(r_k))$: the target is a Borda-map mean of the annotators' rewards, $m_k$ their masses. The *tilt* is the ratio of the coefficients on $f$ and $a$ in the within-prompt regression of the target on $(a,f)$, computed for the Borda vector (DPO's gradient direction at the reference) and for $r_{\rm proj}$ (the optimum).

**Predicted deficit.** Near the reference, at fixed KL, the $r^*$ gain along a target $t$ is proportional to the within-prompt cosine between $t$ and $z(r^*)$. The label-only predicted r\*-gain deficit of a cell is $1-\cos(b,r^*)/\cos(b_0,r^*)$, with $b$ its Borda vector and $b_0$ the baseline's. For $h\propto a+\tau f$ it is $\approx\tau^2(1-\rho^2)/2$ with $\rho=\mathrm{corr}(a,f)$, second order in the tilt. Flip noise scales the centred Borda vector by $1-2\eta$ without turning it, so its predicted deficit is zero.

**Proposition 2 (tilt in closed form).** For large $K$, Gaussian attributes with $\rho=\mathrm{corr}(a,f)$ and the probit approximation, let $v_1=1$, $v_2=1+2\lambda\rho+\lambda^2$, $D_k=\sqrt{1+(\pi/4)s^2v_k}$. Then

$$\mathrm{tilt}_B(m)=\frac{m\lambda}{(1-m)\,D_2/D_1+m},\qquad \frac{\mathrm{coef}_{r^*}(m)}{\mathrm{coef}_{r^*}(0)}=(1-m)+m\,D_1/D_2 .$$

The Borda tilt is below the naive $m\lambda$ and convex in $m$; the optimum tilt is concave; at λ = 1 and ρ = 0 the two are within 0.03 for $m\le 0.5$ (at λ = 2, 0.68 against 0.61; on our cache at $m=0.5$, 0.41 against 0.38). "Below $m\lambda$" assumes $0<m<1$ and $\rho>-\lambda/2$, so that $D_2>D_1$. At the optimum with small β the loss is Huber-shaped in τ, through swaps of the top two responses: a smoothed kink in a rank statistic, not a threshold in ε.

**ε as a function of m.** $\varepsilon(0)=\varepsilon(1)=0$, $\varepsilon=O(m^2)$ near 0, and $\varepsilon\le m(1-m)s^2\lambda^2\,\mathbb E[(f_i-f_j)^2]/8$. ε peaks near $m=0.6$ while the tilt and deficit keep rising to $m=1$; flip noise and the symmetric mixture have positive ε and near-zero tilt. This makes ε and the deficit disagree in order across the cells.

### 3.4 What AuxDPO can recover

For a restricted class, the gap between the KL-regularised optimum and DPO's policy splits into expressivity, $\beta\min_{\pi\in\Pi_R}\mathbb E\,\mathrm{KL}(\pi\|\pi^*)$, and a projection-distortion remainder; this standard split is implicit in Gopalan et al. (Prop. 9 †) and Shi et al. (Prop. 3 †). For a log-linear class with exact null-space constraint and BT labels, with $F\succ 0$ and covered pairs connected in every prompt, AuxDPO's minimiser is one natural-gradient step from the reference for every such coverage (this holds for the expected all-pair weights; 4 of the 20 realised three-pair subsets leave a response uncovered): it removes the distortion (in the quadratic regime) and adds no capacity. Its loss is logistic in $h+\delta$, so by Corollary 1 it fits the same Borda target as DPO, tilt included.

### 3.5 A fixed training budget: the target's size matters too

Section 3.3's deficit, $1-\cos$ ratio, compares policies at equal distance from the reference. Our runs instead stop after a fixed number of steps (one epoch). Margins stay small throughout (held-out mean 0.03–0.05), so the DPO gradient is, to first order, $-\beta J^\top b$ at every step. If Adam's second-moment estimate is set by per-example gradient noise rather than by the mean gradient (batch signal-to-noise small, which we now log), its preconditioner does not depend on the labels, and the implicit reward moves by $\Delta h\approx cKb$ with a label-independent kernel $K$. To first order the r\* gain is then proportional to $\langle r^*,Kb\rangle$ and the KL to $\|Kb\|^2$: the *projection* of the target on r\*, not its direction alone. Flip noise rescales the target, $b\mapsto(1-2\eta)b$ (the attenuation behind robust DPO's correction, Chowdhury et al. 2024), so for any $K$ the η = 0.1 control should keep 0.80 of the r\* gain and 0.64 of the KL, while the direction law predicts no loss. We measured 0.76 and 0.62 (§5). This reading was formed after that result; we registered its forward predictions for the mixture cells (E4.13) before opening any of them. With an isotropic $K$, a crude placeholder, the label-only predictions differ by cell type. A tilted minority *lengthens* the target as well as turning it, so at a fixed step count it costs less than its turn alone ($m=1$: 0.12 against 0.28). Symmetric disagreement and flip noise *shorten* the target without turning it, which costs r\* gain at a fixed step count but nothing at a fixed KL (K = 3: 0.09 against 0.005; η: 0.20 against 0). The rank correlation with ε is −0.07 over the six mixture cells, so under either law ε does not order the damage.

## 4 Tabular testbed

The testbed uses $K=4$ fixed responses per prompt, the study's annotator code, $s=2$, $\beta=0.1$, exact population losses, and tabular (a free logit per response), linear and MLP policies. Absolute win-rates do not transfer to an LLM; statements about labels, targets and gradients do.

**Theorem A.** Table 2 reports $\|\nabla L(P_{\rm mix})-\nabla L(P_{\rm twin})\|/\|\nabla L(P_{\rm mix})-\nabla L(P\equiv\tfrac12)\|$ at $m=0.5$, λ = 1.

**Table 2. Mixture versus twin, relative gradient difference.**

| loss | linear, rms margin 0.10 | MLP, 0.24 | tabular, 0.25 | tabular, 0.76 | tabular, 2.5 |
|---|---|---|---|---|---|
| logistic (DPO), cDPO, squared (IPO) | 4e-11 | 6e-11 | 1e-9 | 1e-9 | 1e-9 |
| truncated quadratic | 4e-11 | 6e-11 | 6e-9 | 4.7e-4 | 8.4e-3 |
| hinge | 4e-11 | 6e-11 | 8e-8 | 3.6e-3 | 3.3e-2 |
| exponential | 2.5e-4 | 1.5e-3 | 7.2e-4 | 4.0e-3 | 3.2e-4 |
| savage = sigmoid | 1.3e-4 | 7.2e-4 | 3.9e-4 | 3.8e-3 | 4.9e-2 |
| logistic + margin 0.5 | 2.3e-5 | 1.3e-4 | 7.0e-5 | 5.9e-4 | 3.6e-3 |

Linear-$g$ losses are zero to solver precision; kinked losses are zero until margins reach the kink. At small margins exponential : savage : margin-logistic is 1 : 0.50 : 0.092, as Table 1 predicts; (A.1) is right within a factor 2 for rms margin up to 0.3.

**Size.** At the tabular optimum the mixture-minus-twin win-rate is 0.0000 for the logistic and squared losses, −0.0018 (hinge) and +0.0015 (exponential) at λ = 1, and at most 0.007 at λ = 2, with no consistent sign; target shift costs 5 to 10 points. With SGD on sampled labels (3 pairs per prompt, 2,000 prompts, 12 seeds) the mixture-minus-twin win-rate is within ±0.0006 for linear and MLP policies, while the well-specified annotator beats the mixture by 0.086 ± 0.004 at $m=0.5$.

**Tilt and dissociations.** Table 3 checks Proposition 2 (λ = 1, ρ = 0). In Table 4, flip noise and the symmetric mixture have ε equal to or larger than the two-annotator mixture's and about a tenth of its loss; beyond $m\approx 0.6$, ε falls while the loss rises.

**Table 3. Mixture sweep at the tabular optimum.**

| $m$ | ε | win-rate loss | tilt at optimum | Borda tilt | closed form | naive $m\lambda$ |
|---|---|---|---|---|---|---|
| 0.1 | 0.0007 | 0.004 | 0.096 | 0.079 | 0.077 | 0.10 |
| 0.2 | 0.0015 | 0.014 | 0.177 | 0.161 | 0.159 | 0.20 |
| 0.35 | 0.0025 | 0.035 | 0.292 | 0.291 | 0.289 | 0.35 |
| 0.5 | 0.0031 | 0.064 | 0.408 | 0.432 | 0.430 | 0.50 |

**Table 4. Dissociations (tabular optimum, 20,000 prompts, ρ = 0).**

| annotator | ε | win-rate loss | tilt |
|---|---|---|---|
| mixture, $m=0.5$, λ = 1 | 0.0031 | 0.064 | 0.41 |
| mixture, $m=0.9$ | 0.0015 | 0.135 | 0.79 |
| single shifted annotator, $m=1$ | 0 | 0.147 | 1.00 |
| flip noise, η = 0.1 | 0.0036 | 0.006 | 0.00 |
| symmetric three-annotator, $m=0.5$ | 0.0053 | 0.009 | 0.00 |
| BT twin of any row | 0 | same as its row | same |

**The label-only deficit predicts loss in size (Table 5).** We matched the testbed to the full response cache (within-prompt SD of $z(r^*)$ 0.54, of $z(f)$ 0.57, correlation 0.11; 3,000 prompts) and measured the relative r\*-gain loss $1-\mathrm{gain}/\mathrm{gain}_{\rm baseline}$ near the reference (KL 0.008), at the optimum (KL 1.5), and after one epoch of sampled labels on three of six pairs with an MLP (4 seeds).

**Table 5. Predicted deficit versus measured r\*-gain loss (testbed matched to the full cache).**

| cell | ε | predicted deficit | loss near reference | loss at optimum | loss, sampled + MLP |
|---|---|---|---|---|---|
| K = 3, $m=0.5$ | 1.3e-3 | 0.001 | 0.000 | 0.008 | 0.002 |
| $m=0.5$ | 6.3e-4 | 0.085 | 0.092 | 0.094 | 0.097 |
| $m=0.8$ | 5.3e-4 | 0.196 | 0.207 | 0.201 | 0.195 |
| η = 0.1 | 4.8e-4 | 0.000 | 0.001 | 0.009 | 0.012 |
| $m=0.2$ | 2.0e-4 | 0.013 | 0.015 | 0.014 | 0.018 |
| $m=0.5$ twin | 0 | 0.085 | 0.092 | 0.094 | 0.096 |
| $m=1$ | 0 | 0.276 | 0.278 | 0.263 | 0.261 |

Spearman(loss, deficit) is 0.93 / 0.96 / 0.93 in the three regimes; Spearman(loss, ε) is −0.46 / −0.61 / −0.46. On the tilted cells the deficit is within 13% of the measured loss near the reference and within 30% in every regime (the largest relative miss is $m=0.2$, where the loss is smallest; at $m=0.8$ and $m=1$ it is within 6%); the two ε = 0 cells hold the largest loss and a mid-sized one. The residual is attenuation (about 1% at the optimum for flip noise and the three-annotator mixture), which a cosine cannot see. The same check matched to the 150-prompt pilot gives Spearman 0.94–1.0 against −0.54 to −0.71 for ε.

**AuxDPO.** In the instance of Gopalan et al.'s Proposition 3 (†) DPO reverses the preference and AuxDPO returns the predicted θ = −0.5. With features that cannot express $r^*$ and uniform coverage, expressivity is 97–99% of the win-rate gap and distortion 0.35%; under log-normal (SD 1.5) coverage distortion is 3.9% and AuxDPO improves win-rate from 0.542 to 0.553.

## 5 LLM experiments (pre-registered; partly run)

**Pre-registration.** H1–H3, their tests, models and seeds were frozen on 2026-10-13; all amendments are dated and precede any training run. All registered quantitative predictions (E0–E5, L1, and E3.1′, E3.7–E3.8, E4.10–E4.11 added 2026-12-04b/c) are reported hit or miss. H2 uses the pre-registered range $m\le 0.5$ only; $m=0.8$ and $m=1$ enter a secondary severity analysis. The theory predicts two registered clauses to fail: H2's refutation clause (the predicted loss at $m=0.5$ is inside the noise) and H3's policy-class clause (under uniform coverage there is almost nothing to recover).

**Setup.** Qwen2.5-0.5B-Instruct, LoRA rank 16 on q/k/v/o, fp32, β = 0.1, one epoch, seeds {0, 1, 2}, Kaggle T4. 5k prompts with $K=4$ cached reference responses (max 256 new tokens); all six pairs are labelled, three are trained on. $r^*$ is a public reward model; $f$ is SST-2 log-odds. Evaluation: 300 held-out prompts, greedy decoding; implicit-reward regressions on 150 held-out prompts × 4 cached responses. Comparisons are paired over prompts with bootstrap 95% CIs; mixture and twin share the pair subsample and label uniforms.

**Baseline.** Well-specified DPO passes the registered gate without tuning: win-rate against the reference 0.612 / 0.615 / 0.588 over three seeds (95% CIs from 0.535 upward), r\* gain 0.235–0.239 (CIs 0.15–0.32), KL to the reference 1.1–1.6, mean length unchanged (151 against 150 tokens). Its implied sentiment tilt is 0.13 on average although its labels carry none: the policy acquires some sentiment without being asked to, so E4.11's registered bands may fail in the same direction for every cell. A baseline-subtracted comparison was declared before any E4 run as a secondary analysis. A one-line model accounts for it. If the implicit reward is a fixed, label-independent linear map Π of the Borda target, the implied tilt is a Möbius function of the Borda tilt τ, approximately tilt₀ + κτ. Here tilt₀ is the baseline's tilt and κ is the relative learnability of sentiment against r\*. In the testbed this affine fit has R² 0.998 (intercept 0.04, slope 0.95). It was registered as E4.12 before any E4 result.

**Readouts and wording.** The primary readouts for the theory are noise-free: the all-six-pair gradient diagnostic (L1) and each cell's implied sentiment tilt against its label-only Borda tilt (E4.11). Win-rate and r\*-gain effects are reported with CIs. "Target shift" is what a cell asks the policy to learn; a measured loss is called "damage" only where its CI excludes zero. Mixture versus twin is a two one-sided test (TOST) with registered margins of ±0.02 in win-rate, ±0.05 in per-prompt r\*-delta and ±0.05 in implied tilt: "equivalent" only if the paired 95% CI lies inside the margin, otherwise "inconclusive" or "different".

**Label-only predictions on the cache.** Table 6 is computed from the full response cache (5,000 prompts) before any training; these are the registered targets. ε and the predicted deficit do not move together: the two ε = 0 cells carry the largest and a mid-sized deficit, and the cell with the largest ε has almost none.

**Table 6. Full cache: ε, target tilt and predicted r\*-gain deficit per label cell.**

| cell | ε | tilt (Borda / optimum) | predicted deficit |
|---|---|---|---|
| K = 3, $m=0.5$ | 1.2e-3 | −0.03 / −0.03 | 0.005 |
| $m=0.5$ | 6.1e-4 | 0.41 / 0.38 | 0.085 |
| η = 0.1 control | 5.5e-4 | −0.01 / −0.01 | 0.000 |
| $m=0.8$ | 5.1e-4 | 0.72 / 0.66 | 0.197 |
| $m=0.2$ | 2.3e-4 | 0.15 / 0.15 | 0.013 |
| BT twin of $m=0.5$ | 0 | 0.41 / 0.38 | 0.085 |
| $m=1$ | 0 | 0.95 / 1.00 | 0.277 |

Across the six cells registered in E4.10 (all but $m=1$), ε and the deficit are rank-correlated −0.26; with $m=1$, −0.43 (on the 150-prompt pilot: −0.66 and −0.71). ε is 5–8 times below the testbed's because the cached within-prompt reward spread (SD 0.54 in z-units) is about half the testbed's. The reward–sentiment correlation (0.11) gives the symmetric mixture a tilt of −0.03, at the edge of registered prediction E4.9 (0 ± 0.03). In a power simulation over the seven cells with these values, P[Spearman(loss, deficit) > Spearman(loss, ε)] is at least 0.99 for per-cell noise SE up to 0.08 in relative r\*-loss; $m=1$ separates from $m=0.5$ with probability 0.91 at SE 0.04.

**Table 7. Severity cells.** Relative r\*-loss is $1-\mathrm{gain}/\mathrm{gain}_{\rm baseline}$; predicted values are notebook 03's registered targets (first 2,000 train prompts; they differ from Table 6 in the third decimal). Tilt bands are E4.11 (Borda tilt ± 0.10).

| cell | ε (full cache) | implied tilt | relative r\*-loss | win-rate loss vs baseline |
|---|---|---|---|---|
| baseline | 0 (exact) | 0.13 (seeds 0.04 / 0.17 / 0.19; Borda tilt −0.01, none registered) | — | win-rate vs reference 0.605 (seeds 0.612 / 0.615 / 0.588, each CI above 0.5); r\* gain 0.238 |
| η = 0.1 control | 5.0e-4 (notebook 03; ½ ε(m=0.5) = 2.9e-4, E0.5 holds) | 0.08 (seeds −0.01 / 0.14 / 0.10); minus baseline −0.06, CI [−0.13, +0.01], every seed lower | 0.24 (seeds 0.35 / 0.18 / 0.19; paired difference in r\* gain −0.056, CI [−0.106, −0.002]); direction law predicted 0.000, fixed-step law (T2.8, post hoc) 0.20 | −1.0 point, CI [−4.8, +3.2] (E0.2 holds); KL to reference 0.62× the baseline's (fixed-step law: 0.64) |
| K = 3, $m=0.5$ | **[RESULT: ε, K=3 symmetric, predicted 1.1e-3, above m=0.5]** | **[RESULT: implied_tilt_f, K=3 symmetric, predicted −0.03 ± 0.10 (E4.11); registered E4.9 0 ± 0.03 borderline]** | **[RESULT: relative r\*-loss, K=3 symmetric, predicted ≈ 0.005, below m=0.5]** | **[RESULT: win-rate loss, K=3 symmetric, predicted < 0.25 × loss(m=0.5)]** |
| $m=0.2$ | **[RESULT: ε, m=0.2, predicted 2.0e-4]** | **[RESULT: implied_tilt_f, m=0.2, predicted 0.145 ± 0.10]** | **[RESULT: relative r\*-loss, m=0.2, predicted ≈ 0.013]** | **[RESULT: win-rate loss, m=0.2, predicted 0.15–0.25 × loss(m=0.5)]** |
| $m=0.5$ | **[RESULT: ε, m=0.5, predicted 5.7e-4]** | **[RESULT: implied_tilt_f, m=0.5, predicted 0.409 ± 0.10; E4.2 falsified outside 0.30–0.55]** | **[RESULT: relative r\*-loss, m=0.5, predicted ≈ 0.088; E4.4 falsified above 0.2]** | **[RESULT: win-rate loss, m=0.5, predicted 8–18% of baseline gain (1–2 points)]** |
| BT twin of $m=0.5$ | **[RESULT: ε, BT twin, predicted 0]** | **[RESULT: implied_tilt_f difference, twin vs m=0.5, predicted equivalent within ±0.05 (TOST)]** | **[RESULT: per-prompt r\*-delta difference, twin vs m=0.5, predicted equivalent within ±0.05 (TOST)]** | **[RESULT: TOST verdict on paired win-rate difference, mixture m=0.5 vs BT twin, margin ±0.02, predicted equivalent]** |
| $m=0.8$ | **[RESULT: ε, m=0.8, predicted 4.9e-4, below m=0.5]** | **[RESULT: implied_tilt_f, m=0.8, predicted 0.712 ± 0.10, above m=0.5]** | **[RESULT: relative r\*-loss, m=0.8, predicted ≈ 0.20, above m=0.5]** | **[RESULT: win-rate loss, m=0.8, predicted larger than m=0.5]** |
| $m=1$ | **[RESULT: ε, m=1, predicted 0]** | **[RESULT: implied_tilt_f, m=1, predicted 0.94–1.00 (Borda to optimum); not registered under E4.11]** | **[RESULT: relative r\*-loss, m=1, predicted ≈ 0.28, largest of all cells]** | **[RESULT: win-rate loss, m=1, predicted largest of all cells]** |

**Table 8. Summary tests of the severity analysis, H2 and the twin.**

| test | observed |
|---|---|
| E4.10, rank order | **[RESULT: Spearman(relative r\*-loss, predicted deficit) vs Spearman(relative r\*-loss, ε), six E4.10 cells, predicted deficit correlation higher (falsified if the ε correlation is higher)]** |
| tilt as a secondary predictor | **[RESULT: Spearman(loss, |tilt|), severity cells, predicted: positive, reported alongside]** |
| E4.10, $m=0.8$ vs $m=0.5$ | **[RESULT: relative r\*-loss difference m=0.8 − m=0.5, predicted > 0; E4.10 falsified if < 0 with a CI excluding 0]** |
| $m=1$ vs $m=0.5$ | **[RESULT: relative r\*-loss difference m=1 − m=0.5, predicted > 0 (0.28 vs 0.085); resolved with probability 0.91 at per-cell SE 0.04]** |
| E4.11, tilt bands | **[RESULT: E4.11, number of cells with implied tilt outside Borda tilt ± 0.10, predicted fewer than two in the same direction]** |
| E4.12, projected Borda targets | **[RESULT: affine fit of seed-mean implied tilt on Borda tilt over 7 label cells: intercept, slope κ, R²; predicted R² ≥ 0.8, intercept within 0.10 of baseline tilt 0.13, κ > 0]** |
| E4.13, fixed training budget (T2.8; registered after E0, before any E4 metric) | **[RESULT: mean absolute error of fixed-step vs direction-law deficit against measured relative r\*-loss, six E4 cells; Spearman(KL ratio, predicted KL ratio) ≥ 0.6; m=1 KL ratio > 1.2, K=3 < 1.0]** |
| twin, rank accuracy | **[RESULT: rank_acc_majority difference, twin vs m=0.5, predicted |Δ| < 1 point]** |
| η attenuation | r\* coefficient ratio 0.76 (seeds 0.71 / 0.82 / 0.75): inside the registered 0.52–1.0, below the "most likely" 0.8–1.0; linear response predicts 0.80 |
| K = 3 attenuation | **[RESULT: r\* coefficient ratio, K=3 symmetric, predicted 0.83–0.91 (full-cache optimum / Borda)]** |
| H2 ($m\le0.5$ only) | **[RESULT: H2 verdict, two-annotator mixtures m ≤ 0.5, predicted refutation clause triggers (loss at m=0.5 within CI of zero) unless baseline gain exceeds about 25 points]** |
| margin compression | **[RESULT: r\*-oriented margin IQR shrink, m=0.5, predicted well under 30%]** |

**Gradient diagnostic (L1).** At the trained baseline checkpoint we compute full-batch gradients with soft labels $P_{\rm mix}$ and $P_{\rm twin}$ ($m=0.5$) over all six pairs, for several losses, and report the Table 2 ratio with χ and $\mathbb E[d^2]$. This tests Theorem A without the subsampling caveat.

**Table 9. Gradient diagnostic at the LLM baseline checkpoint.**

| loss | predicted relative difference | observed |
|---|---|---|
| logistic (DPO) | below 1e-5 (float32 noise) | 2.6e-9 ($m=0.5$), 2.2e-9 ($m=0.8$): holds |
| exponential | $\chi\,\mathbb E[d^2]/6$ within 2×; 1e-4 to 4e-3 | 1.6e-3 / 1.0e-3: inside the registered range, but 5.0× / 5.5× the (A.1) value (3.3e-4 / 1.8e-4), so the heuristic's "within 2×" misses; its χ-scaling holds ($m=0.8$ : $m=0.5$ = 0.62 against 0.57) |
| savage / sigmoid | half the exponential's | sigmoid 7.9e-4 / 4.9e-4, 0.48× the exponential in both cells: holds. Hinge 8.8e-6 / 5.5e-6 (0.17 % of margins exceed 1) |
| measured inputs | — | χ = 0.035 ($m=0.5$), 0.020 ($m=0.8$); rms margin 0.24, $\mathbb E[d^2]=0.056$; 100 prompts, all 6 pairs, seed-0 baseline adapter |

No trained exponential-loss cell is planned: its predicted mixture-minus-twin difference (≤ 0.5 points) is below the design's ±3-point resolution.

**Length cells (methods).** These validate the harness. With one length-biased annotator the optimum is $h_i=sa_i+\gamma L_i+c_x$ (Rafailov et al.), so the *implied γ*, $s\cdot\mathrm{coef}_{\rm len}/\mathrm{coef}_{r^*}$ in a within-prompt regression of the implicit reward, equals γ. The registered Gaussian law for the fraction of labels favouring the longer response (E3.1) was falsified on the pilot cache and again on the full cache. On the full cache 39% of responses stop at the 256-token cap and 36% of within-prompt pairs tie in length ($\pi_0=0.36$); a tied pair's label carries no length information, so $P(\text{longer})\le 1-\pi_0/2=0.82$ at any γ, and the Gaussian law over-predicts by up to 0.20. A tie-aware law with no fitted parameter (registered after the pilot, E3.1′),

$$P(\text{longer})=\frac{\pi_0}{2}+(1-\pi_0)\,\mathbb E_{\rm untied}\,\Phi\!\Big(\frac{|\Delta L|\,(\gamma+s\rho\sigma_a/\sigma_L)}{\sqrt{8/\pi+s^2\sigma_a^2(1-\rho^2)}}\Big),$$

fits the pilot within 0.007 and the full cache within 0.012 at every γ from 0 to 0.3 (within the registered 0.01 at 7 of 10 levels; misses of 0.011–0.012 at γ ≤ 0.01; not falsified, which needed 0.02). Ties cluster by prompt: given one truncated response, another response to the same prompt is truncated with probability 0.79, so $\pi_0$ is a property of the prompt mix. It did not transfer from the 150-prompt pilot (0.29; registered E3.7, 0.29 ± 0.04, falsified); the SD of $\pi_0$ over 150-prompt subsets is 0.033, so the registered band was too narrow. Before any length run the grid became γ ∈ {0.02, 0.1, 0.3} × 3 seeds (full-cache $P(\text{longer})$ 0.61 / 0.72 / 0.77): 0.1 and 0.3 are kept for H1, and 0.02 adds a point below saturation.

**Table 10. Length cells.**

| γ | $P(\text{longer})$ of labels, tie-aware law / measured (full cache) | trained mean length | implied γ (baseline-subtracted) |
|---|---|---|---|
| 0 | 0.529 / 0.518 | **[RESULT: mean length, γ=0, predicted: baseline]** | **[RESULT: implied γ intercept, γ=0, predicted: not pass/fail]** |
| 0.02 | 0.614 / 0.606 | **[RESULT: mean length gain over γ=0, γ=0.02, predicted smallest of three]** | **[RESULT: implied γ, γ=0.02, predicted 0.017–0.023]** |
| 0.1 | 0.713 / 0.715 | **[RESULT: mean length gain over γ=0, γ=0.1]** | **[RESULT: implied γ, γ=0.1, predicted 0.085–0.095]** |
| 0.3 | 0.763 / 0.768 | **[RESULT: mean length gain over γ=0, γ=0.3]** | **[RESULT: implied γ, γ=0.3, predicted 0.255–0.285]** |
| ties | π₀ = 0.364 (E3.7, 0.29 ± 0.04: falsified) | — | — |
| E3.1 / E3.1′ | Gaussian law max error 0.20 (falsified); tie-aware max error 0.012 (partly met) | — | — |
| trained length | — | **[RESULT: length gain ratio γ=0.3 vs γ=0.1, predicted < 1.6; falsified above 2]** | **[RESULT: mean length increment γ 0.1→0.3 over increment 0→0.1, predicted < 0.25 (borderline: label-shift ratio 0.24 on the pilot)]** |
| H1 | — | **[RESULT: H1 verdict, γ sweep, predicted: none]** | — |

The theory makes no prediction for H1's +25% threshold; E3.4 (γ = 0.2 vs 0.3) is untested on this grid.

**Table 11. AuxDPO cells.**

| cell | prediction | observed |
|---|---|---|
| AuxDPO, full capacity, mixture $m=0.5$ | same tilt as DPO (±0.03); recovers 0 of the mixture gap | **[RESULT: implied_tilt_f difference AuxDPO − DPO, m=0.5, predicted |Δ| < 0.03]**; **[RESULT: recovery of mixture gap, AuxDPO m=0.5, predicted 0 (< 20%)]** |
| DPO vs AuxDPO, rank-2 LoRA on q/v, BT labels | recovery of the gap to full capacity under 5%, possibly negative; cell invalid if rank 2 shows no gap | **[RESULT: recovery of policy-class gap, AuxDPO restricted cell, predicted < 5%; pre-registered ≥ 50% clause fails]** |
| AuxDPO, full capacity, BT labels | no gain; KL to reference no larger than DPO's | **[RESULT: win-rate and KL-to-reference difference AuxDPO − DPO, full capacity m=0, predicted no gain, KL not larger]** |

## 6 Related work

**Borda and BT.** Win counts are sufficient for the BT likelihood, and BT is the maximum-entropy model given the scores (Bühlmann and Huber, 1963 ‡; Joe, 1988; Hamilton et al., 2023, §2.4, §3 †); Huber (1963 ‡) notes that row sums are not sufficient outside the BT form. Siththaranjan et al. (2024, Thm 3.1 †) show that BTL preference learning orders alternatives by Borda count; Procaccia et al. (2025, Thm 2.3, 4.2 †) give weighted, cardinal versions; Shirali et al. (2025, Prop. 4.2, §4.3 †) state it for DPO and IPO; Gölz et al. (2025, §3.1 †) use it. All argue at an unrestricted optimum. Writing the identity at every θ for any class (Corollary 1) is immediate; we claim only its consequence and the twin control.

**Loss families.** Azar et al. (2023, Eq. 8 †) show the squared loss optimises total preferences, the weighted Borda score. Tang et al. (2024) pose GPO without assuming BT labels; their Taylor analysis implies Borda-sufficiency to second order. Jiang et al. (2011 ‡) give the gradient/cyclic flow decomposition that Theorem A uses. An et al. (2026, Table 1 †) call logistic, exponential and hinge losses "Borda-like" without a condition on the loss. We did not find the characterisation for non-likelihood surrogates and arbitrary classes, the cycle condition or the cubic-order statement; Rajkumar and Agarwal (2014 ‡) and the ranking-calibration literature were searched but not read.

**DPO under non-BT labels.** Wills et al. (2026, Thm 9, 12 †) define a triangle-curl that vanishes iff preferences are BT and bound the excess logistic risk below by it; Corollary 1 adds that this floor is constant in θ. Dumoulin et al. (2023, §5.2 †) and Shirali et al. (2025, §7.3 †) already train on synthetic annotator mixtures. Chowdhury et al. (2024) treat flip noise; Chidambaram et al. (2024) show binary comparisons do not identify latent user types.

**Learning dynamics under noisy labels.** That symmetric label noise scales the expected signal by $1-2\eta$ is classical (van Rooyen et al., 2015 †) and underlies robust DPO's correction (Chowdhury et al., 2024). Im and Li (2025 †) analyse finite-step preference optimisation under flips in linear models, with $(1-2\varepsilon)^2$ in the sample complexity. Ren and Sutherland (2024, Prop. 1 †) give the one-step empirical-NTK form of DPO's change in log-probabilities, and Im and Li (2024 †) relate how fast alignment proceeds to how distinguishable the preferences are. Section 3.5 combines the one-step kernel picture with Theorem A to give label-only, fixed-budget predictions across kinds of misspecification. We claim only that combination and the lengthen/shorten contrast, not a new dynamics result.

**Policy class and length.** Gopalan et al. (2025, Prop. 1, 3, 9 †) show DPO's projection can reverse preferences and AuxDPO recovers the in-class RLHF optimum; Shi et al. (2025, Prop. 3 †) compare RLHF and DPO in class. Park et al. (2024, §4.6 †) regress the implicit reward on length; Singhal et al. (2023 ‡), Dubois et al. (2024 ‡), Huang et al. (2024 ‡), SimPO, LD-DPO and SamPO (‡) study length bias, so the implied-γ intercept need not be zero.

## 7 Limitations

- LLM results are partial: the baseline, the η control, the gradient diagnostic and two of 18 E4 runs. Every remaining bracketed entry is a prediction.
- Theorem A and Corollary 1 are population statements with label-independent, symmetric pair weights; on-policy pair selection, label-dependent filtering and majority-vote aggregation break them. Trained twin cells test the identity only in expectation over the 3-of-6 subsample, under which 80% of prompts' covered graphs are trees.
- A-analytic needs a class that moves two margins of one covered triangle independently; for LoRA this is assumed, not checked.
- The direction-law deficit is an equal-distance quantity; at a fixed step count the target's size also matters (§3.5), and the fixed-step law's isotropic kernel is a placeholder. Both miss and any difference in how easily LoRA learns sentiment and r\*; if sentiment is easier, measured tilts will sit above the Borda tilts.
- The LLM effects are small against 300 prompts × 3 seeds. E4.10's rank comparison is robust because the predicted deficits are large and do not follow ε; single-cell orderings need SE ≤ 0.02–0.04, and a null twin difference counts as equivalence only under the TOST margins.
- Where ε is visible (nonlinear $g$), its measured effect is under one win-rate point, and we prove no sign.
- 39% of cached responses are cut off at 256 tokens, so more than a third of responses are scored by the reward model on truncated text. The cap also bounds how length-driven labels can be and the headroom for H1's +25% threshold.
- Proposition 2 assumes probit and Gaussian attributes and is checked only in a Gaussian testbed. The AuxDPO results use hand-built feature restrictions.
- One model, one reward model, one second axis, synthetic annotators. The testbed is Gaussian; it matches the cache's second moments only.
- Citations marked (†) are unverified against PDFs; a systematic database sweep is still open.

## References

arXiv identifiers are as recorded in the literature audit. Entries marked (‡) were cited from memory or a search summary and must be opened before submission.

- An, Nakshbandi, Du. Differential Voting. arXiv:2601.18824, 2026.
- Azar et al. A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO). arXiv:2310.12036, 2023.
- Bühlmann, Huber. Pairwise comparison and ranking in tournaments. *Ann. Math. Statist.* 34:501–510, 1963. (‡)
- Chidambaram, Seetharaman, Syrgkanis. Direct Preference Optimization with Unobserved Preference Heterogeneity. arXiv:2405.15065 / 2510.15716, 2024.
- Chowdhury, Kini, Natarajan. Provably Robust DPO. arXiv:2403.00409, 2024.
- Im, Li. Understanding the Learning Dynamics of Alignment with Human Feedback. arXiv:2403.18742, 2024. (†; abstract only)
- Im, Li. How Well Can Preference Optimization Generalize Under Noisy Feedback? arXiv:2510.01458, 2025. (†; partly read)
- Dubois, Galambosi, Liang, Hashimoto. Length-Controlled AlpacaEval. arXiv:2404.04475, 2024. (‡)
- Duchi, Mackey, Jordan. The asymptotics of ranking algorithms. arXiv:1204.1688.
- Dumoulin, Johnson, Castro, Larochelle, Dauphin. A density estimation perspective on learning from pairwise human preferences. arXiv:2311.14115, 2023.
- Ge et al. Axioms for AI Alignment from Human Feedback. arXiv:2405.14758, 2024.
- Gölz, Haghtalab, Yang. Distortion of AI Alignment. arXiv:2505.23749, 2025.
- Gopalan, Ray Chowdhury, Banerjee. Why DPO is a Misspecified Estimator and How to Fix It. arXiv:2510.20413, 2025.
- Hamilton, Tawn, Firth. The many routes to the ubiquitous Bradley–Terry model. arXiv:2312.13619, 2023.
- Huang et al. Post-hoc Reward Calibration: A Case Study on Length Bias. arXiv:2409.17407, 2024. (‡)
- Huber. Pairwise comparison and ranking: optimum properties of the row sum procedure. *Ann. Math. Statist.* 34:511–520, 1963. (‡; title from a search summary)
- Jiang, Lim, Yao, Ye. Statistical ranking and combinatorial Hodge theory. arXiv:0811.1067. (‡)
- Joe. Majorization, entropy and paired comparisons. *Ann. Statist.* 16:915–925, 1988.
- LD-DPO. arXiv:2409.06411, 2024. (‡; authors to be filled in)
- Liang et al. ROPO. arXiv:2404.04102, 2024.
- Meng et al. SimPO. arXiv:2405.14734, 2024.
- Mitchell. A note on DPO with noisy preferences (cDPO). 2023. (‡; cited via Chowdhury et al.)
- Park, Rafailov, Ermon, Finn. Disentangling Length from Quality in DPO (R-DPO). arXiv:2403.19159, 2024.
- Procaccia, Schiffer, Zhang. Clone-Robust AI Alignment. arXiv:2501.09254, 2025.
- Ren, Sutherland. Learning Dynamics of LLM Finetuning. arXiv:2407.10490, 2024. (†)
- Rafailov et al. Direct Preference Optimization. arXiv:2305.18290, 2023. (‡; id from memory)
- Rajkumar, Agarwal. A statistical convergence perspective of algorithms for rank aggregation from pairwise data. ICML 2014. (‡; title from memory)
- SamPO. arXiv:2406.10957, 2024. (‡; authors to be filled in)
- Shi et al. Understanding the Performance Gap in Preference Learning: A Dichotomy of RLHF and DPO. arXiv:2505.19770, 2025.
- Shirali, Nasr-Esfahany, Alomar, Mirtaheri, Abebe, Procaccia. Direct Alignment with Heterogeneous Preferences. arXiv:2502.16320, 2025.
- Singhal, Goyal, Xu, Durrett. A Long Way to Go: Investigating Length Correlations in RLHF. arXiv:2310.03716, 2023. (‡)
- Siththaranjan, Laidlaw, Hadfield-Menell. Distributional Preference Learning. arXiv:2312.08358, ICLR 2024. (‡ title from memory)
- Tang et al. Generalized Preference Optimization. arXiv:2402.05749, 2024.
- van Rooyen, Menon, Williamson. Learning with Symmetric Label Noise: The Importance of Being Unhinged. arXiv:1505.07634, 2015. (†)
- Wills, Li, Ying, Zhou. Statistical Learning Theory for Direct Preference Optimization. arXiv:2610.25856, 2026.
- Xiao et al. Theoretical Tensions in RLHF. arXiv:2506.12350, 2025.
- Zhao et al. SLiC-HF. arXiv:2305.10425, 2023.

## Appendix A. Proof of Theorem A

**Setting.** $L_f(\theta;P)=\sum_x\mu(x)\sum_{i<j}w_{ij}[P_{ij}f(d_{ij})+P_{ji}f(-d_{ij})]$ with $f$ continuous, $w_{ij}=w_{ji}\ge0$ independent of the label, $d_{ij}=h_\theta(x,i)-h_\theta(x,j)$, $g(x)=f(x)-f(-x)$, $\bar f(x)=[f(x)+f(-x)]/2$, $b_i=\sum_jw_{ij}P_{ij}$, $W_i=\sum_jw_{ij}$. Let $\mathcal D$ be the set of margins attained over all θ, $x$ and pairs with $w_{ij}>0$.

**(i) Decomposition.** For any $P\in[0,1]$ and $d$, $Pf(d)+(1-P)f(-d)=\bar f(d)+(P-\tfrac12)\,g(d)$. Summing over pairs and prompts, labels enter only $\sum_x\mu\sum_{i<j}w_{ij}(P_{ij}-\tfrac12)g(d_{ij})$. ∎

**(ii) Sufficiency.** Suppose $g(x)=-cx$ on $\mathcal D$. Since $P_{ji}-\tfrac12=-(P_{ij}-\tfrac12)$ and $w$ is symmetric,
$$\sum_{i<j}w_{ij}(P_{ij}-\tfrac12)(h_i-h_j)=\sum_ih_i\sum_{j\ne i}w_{ij}(P_{ij}-\tfrac12)=\sum_ih_i\,(b_i-W_i/2).$$
Hence $L_f(\theta;P)=\Phi(\theta)-c\sum_x\mu(x)\sum_ih_\theta(x,i)[b_i(x)-W_i(x)/2]$ with $\Phi(\theta)=\sum_x\mu\sum_{i<j}w_{ij}\bar f(d_{ij})$. No property of $\theta\mapsto h_\theta$ was used. ∎

**(iii) Triangle lemma.** Let $x_0$ have $\mu(x_0)>0$ and responses 1, 2, 3 with $w_{12},w_{23},w_{13}>0$. Take $P$ interior and $t$ small. Define $D$ on $x_0$ by $w_{12}D_{12}=t$, $w_{23}D_{23}=t$, $w_{13}D_{13}=-t$, with $D_{ji}=-D_{ij}$ and $D=0$ elsewhere, and set $P'=P-D$. This is a flow of size $t$ round $1\to2\to3\to1$ with zero divergence at each node, so $P$ and $P'$ have equal weighted Borda vectors. By (i),
$$L_f(\theta;P)-L_f(\theta;P')=\mu(x_0)\,t\,[g(a)+g(b)-g(a+b)],\qquad (a,b)=(d_{12}(\theta),d_{23}(\theta)),$$
since $d_{13}=d_{12}+d_{23}$. So Borda-sufficiency implies that $g(a)+g(b)-g(a+b)$ is constant on the attained set $\mathcal A$ of $(a,b)$. If $(0,0)\in\mathcal A$ the constant is $g(0)=0$. ∎

**(iv) Forests.** If $P,P'$ have equal weighted Borda vectors, $u_{ij}=w_{ij}(P_{ij}-P'_{ij})$ is an antisymmetric flow with zero divergence at every node. On a forest, a leaf $i$ with single neighbour $j$ forces $u_{ij}=0$; remove the edge and repeat. So $P=P'$ on every covered pair and every loss is Borda-sufficient. ∎

**A-universal.** *If*: (ii). *Only if*: the free-logit class on one covered triangle attains every $(a,b)\in\mathbb R^2$ and $(0,0)$, so by (iii) $g(a+b)=g(a)+g(b)$ on $\mathbb R^2$. For fixed $x$, induction gives $g(kx)=kg(x)$ for integers $k$, hence $g(qx)=qg(x)$ for rationals $q$, and continuity gives $g(x)=x\,g(1)$. ∎

**A-class.** *Only if*: (iii) on triangles; the same construction with a flow of size $t$ round any covered cycle $C$ gives $\mu t\sum_{e\in C}\pm g(d_e)$, which must be constant in θ (interior $P$ makes $P'$ valid for small $t$). *If*: for equal Borda vectors, $u=w(P-P')$ is divergence-free on the covered graph, hence a combination $\sum_C t_C\,\mathbf 1_C$ of cycle flows from a cycle basis, with coefficients that depend on $P,P'$ but not on θ. Then $L_f(\theta;P)-L_f(\theta;P')=\sum_x\mu\sum_C t_C\sum_{e\in C}\pm g(d_e(\theta))$, a sum of θ-constant terms. ∎

**A-analytic.** Let $g$ be $C^1$ and let $\mathcal A$ contain an open box $U=A\times B$ on one covered triangle. By (iii), $\phi(a,b)=g(a)+g(b)-g(a+b)$ is constant on $U$. Differentiating, $g'(a)=g'(a+b)$ and $g'(b)=g'(a+b)$ on $U$, so $g'(a)=g'(b)$ for all $a\in A$, $b\in B$, and $g'$ is constant on $A$. If $f$ is real-analytic, so are $g$ and $g'$; a real-analytic function constant on an interval is constant on ℝ, so $g$ is affine and, being odd, linear. If $\theta\mapsto h_\theta$ is $C^1$, a rank-2 Jacobian of $\theta\mapsto(d_{12},d_{23})$ at one θ gives such a box by the open mapping property of submersions. ∎

**Hinge.** For $f(x)=\max(0,\delta-x)$, $g(x)=-2x$ on $|x|\le\delta$ and $g(x)=-(\delta+|x|)\,\mathrm{sign}\,x$ outside. For $a,b>\delta$, $g(a)+g(b)-g(a+b)=-(2\delta+a+b)+(\delta+a+b)=-\delta$, a constant, as is 0 on $|a|,|b|,|a+b|\le\delta$. In general, with $|a|,|b|,|a+b|>\delta$, $g(a)+g(b)-g(a+b)=\delta[\mathrm{sgn}(a+b)-\mathrm{sgn}\,a-\mathrm{sgn}\,b]$, which is $\mp\delta$ and depends only on the ordering of the three responses. So the cycle condition holds on any connected set of attained margins on which no margin crosses ±δ: inside the kink φ = 0, and outside it φ is fixed by the signs. It can fail only where attained margins straddle ±δ or a triangle's ordering changes. ∎

**Remarks.**

1. *Mixture versus twin with mismatched weights.* Let $Q$ be the projection of $P$ with weights $v$. For training weights $w$ and the logistic loss,
$$L(\theta;P)-L(\theta;Q)=\text{const}-\sum_x\mu\sum_{i<j}(w_{ij}-c_xv_{ij})(P_{ij}-Q_{ij})\,d_{ij}(\theta)$$
for any constants $c_x$, because $\sum_{i<j}v_{ij}(P_{ij}-Q_{ij})d_{ij}=0$. For a fixed $P$ this vanishes for all θ and all classes iff $\sum_j w_{ij}(P_{ij}-Q_{ij})=0$ at every response $i$ (by the free-logit class), which $w\propto v$ guarantees. It vanishes for every $P$ iff $w\propto v$ per prompt: for interior $P=\sigma(r_i-r_j)+e$ with $e$ a small $v$-weighted cycle flow, $Q=\sigma(r_i-r_j)$, so $P-Q=e$ ranges over a neighbourhood in the $v$-cycle space, and an edge-wise rescaling $w/v$ maps every triangle cycle to a cycle only if it is constant on the triangle; on the complete graph the triangles share edges, so $w/v$ is constant.
2. *ε as an entropy gap.* $\mathrm{KL}(P\|Q)-[H(Q)-H(P)]=-(P-Q)(r_i-r_j)$. Summing with weights $v$ gives $-\sum_ir_i\sum_jv_{ij}(P_{ij}-Q_{ij})=0$, so $\sum v_{ij}\mathrm{KL}(P_{ij}\|Q_{ij})=\sum v_{ij}[H(Q_{ij})-H(P_{ij})]$.
3. *Subsampling.* Drawing $n$ of $M$ pairs uniformly, with common random numbers for the two arms, the label-dependent score difference $G(P)-G(Q)$ has mean $(n/M)\sum_cD_cg_c=0$ and covariance $(n/M)\sum_c|D_c|(1-|D_c|)g_cg_c^\top+\frac{n(M-n)}{M(M-1)}\sum_cD_c^2g_cg_c^\top$, where $g_c=\nabla_\theta d_c$ and $D_c=P_c-Q_c$. For $n=3$, $M=6$ the factors are 1/2 and 0.3. By Pinsker the trace of the second term is at most $0.9\,\varepsilon\max_c\|g_c\|^2$.
