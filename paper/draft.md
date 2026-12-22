<!--
DRAFT, 2026-12-21: every registered LLM run is done (46 runs) and every bracketed result is filled from
paper/notes/theory_checks/outputs/score_llm.txt (score_llm.py), score_e0.txt, h1_length_controlled.json and the
`analyze` report. The registered direction-law test E4.10 is falsified; the abstract, contributions and Section 5 were
rewritten around what held. E5b (exploratory AuxDPO with a rescaled penalty, amendment 2026-12-21, 8 runs) is filled from the `analyze` report's E5b_auxdpo_scaled section and the runs' train summaries.
Earlier history: DRAFT 2026-12-04 (revised after amendment 2026-12-04d). Workshop paper, 4 pages + references + appendix. To be converted to LaTeX.
Conventions used in this file:
  Citations: every reference and every cited theorem/section/equation number was checked against the papers on
  2026-12-22 (paper/notes/citation_audit_2026-12-22.md); the earlier (†)/(‡) markers are removed.
Sources: paper/notes/theory.md (as of commit e210442, incl. "Restatement", T3.4, "Label-only target geometry"),
paper/notes/tabular_testbed.md, paper/notes/literature_audit.md (incl. Addendum), PREREGISTRATION.md §8
(amendments to 2026-12-04d), PROGRESS.md (from "02:47: pilot cache report").
Cache numbers: theory_checks/outputs/cache_predictions_full.json (full 5,000-prompt cache, incl. m = 1) and
data/full_cache_report.json; pilot values in cache_predictions_pilot.json. Testbed (Table 5): outputs/check_severity_tabular_full.txt (pilot-matched version: check_severity_tabular.txt).
-->

# Distance from Bradley–Terry is invisible to DPO: separating ε from target shift

**Arush Badhe**

## Abstract

DPO assumes Bradley–Terry (BT) labels, and a natural measure of misspecification is the distance ε from the labels to the BT family. For DPO, ε is a constant of the population objective: labels and their BT projection give the same gradient at every parameter value, for every policy class, by the classical sufficiency of win counts. What labels change is DPO's target, their weighted Borda vector, which can be computed before training. An organising result (Theorem A) delimits the losses this applies to: DPO, IPO, cDPO, R-DPO and AuxDPO are blind to non-BT structure; exponential, sigmoid and SimPO-type losses see it at cubic order; the hinge only on triangles straddling its kink. We test the contrast in pre-registered LLM experiments (Qwen2.5-0.5B, LoRA, 46 runs) with a Borda-matched BT twin (ε = 0, same target) and seven label cells whose ε and target disagree in order. Theorem A holds: full-batch mixture and twin gradients agree to 2.6e-9 for the logistic loss against 1.6e-3 for the exponential, and trained mixture and twin policies learn equivalent sentiment tilts (0.483 vs 0.476, paired difference CI [−0.046, +0.031] inside the registered ±0.05), with win-rates 0.2 points apart (CI ±4, too wide to call equivalent). Across seven label cells the learned tilt is affine in the label-only Borda tilt (intercept 0.13, slope 0.75, R² 0.98), although two cells miss their registered per-cell bands. Our registered direction law, a label-only r\*-gain deficit at fixed KL that predicts loss in an exact tabular testbed (Spearman 0.93–0.96), is falsified in the LLM (Spearman −0.77 over six cells). ε does not rescue it: its rank correlation with loss (+0.49) runs through target size, with which it is confounded here, and the two ε = 0 cells (the twin and a single shifted annotator) lose no r\* gain. After one epoch the labels' clearest effect is on how far the policy moves: the size of the Borda target, computed from labels alone, orders each cell's KL to the reference (Spearman 0.94, registered), though it overshoots every ratio. Post hoc, the cells that move less lose more r\* gain (Spearman −0.89 over seven cells); only flip noise, the cell that motivated the fixed-budget law, has a loss whose CI excludes zero (24%). Between the tilted cells, r\*-loss differences are within noise.

## 1 Introduction

DPO (Rafailov et al., 2023) fits a policy to pairwise labels by logistic regression on a difference of log-probability ratios, assuming one latent reward and BT labels. Real annotators disagree, so the labels are not BT. What, then, determines what DPO learns?

A natural answer is the distance from BT, $\varepsilon=\min_r \mathrm{KL}(P\,\|\,\mathrm{BT}_r)$, the residual of the KL projection that population DPO computes. Wills et al. (2026) bound the excess logistic risk below by a related triangle-curl, and our own pre-registered hypothesis H2 predicted a win-rate loss that grows with ε.

But for DPO, ε is a constant of the population objective at every parameter value and for every policy class, so it cannot move the policy in expectation. This follows from the classical sufficiency of win counts, which we do not claim. What labels change is the *target shift*: where the weighted Borda vector, which DPO does see, points relative to the true reward. It can be computed before training, and we built a test around it that could fail. In the LLM it partly did: the target's direction is learned as predicted, but it does not order r\*-loss after one epoch; the target's size orders how far the policy moves.

**Contributions.**

1. *An ε-versus-target-shift test:* the Borda-matched BT twin (same target, ε = 0; Pukdee et al., 2026, build the reverse construction for BT reward learning); label-only predictions computed on the response cache before training; and seven label cells whose ε and target disagree in order, including $m=1$ with ε = 0 and the largest predicted shift. In the LLM the twin's tilt is equivalent to its mixture's, and the ε = 0 cells (twin, $m=1$) lose no r\* gain; ε's positive rank correlation with loss runs through target size, with which it is confounded here. The learned sentiment tilt is affine in the label-only Borda tilt (R² 0.98). A label-only fixed-budget law, the Borda target's size under a label-independent kernel, orders the cells' KL to the reference (Spearman 0.94), overshooting each ratio by 0.01–0.17. The registered equal-KL deficit, which predicts r\*-loss in an exact tabular testbed matched to the cache, is falsified in the LLM, and we report it as such.
2. *An organising result (Theorem A)* on which pairwise losses are blind to non-BT structure. The likelihood case is classical (Bühlmann and Huber, 1963) and the second-order version is implicit in GPO (Tang et al., 2024, §4.1); ours are the characterisation for non-likelihood surrogates (stated for arbitrary policy classes, which is immediate once the loss is a function of margins), the cycle condition, the cubic-order sensitivity and a catalogue.
3. *Smaller results:* the target's tilt in closed form in the minority mass $m$, and what AuxDPO (Gopalan et al., 2025) can recover.

Section 3 is population theory, Section 4 an exact tabular testbed, Section 5 the pre-registered LLM experiments, with every registered prediction reported hit or miss.

## 2 Setup

**Scores and labels.** Each prompt $x$ (weight $\mu(x)$) has responses $\{1,\dots,K\}$, $K=4$ in the LLM study. A policy defines scores $h_\theta(x,i)$ and margins $d_{ij}=h_i-h_j$; for DPO, $h_\theta(x,i)=\beta[\log\pi_\theta(i|x)-\log\pi_{\rm ref}(i|x)]$. Labels have $P_{ij}=P(i\succ j\,|\,x)=1-P_{ji}$. Pair weights $w_{ij}=w_{ji}\ge 0$ (how often a pair is trained on) do not depend on the label. The weighted Borda score is $b_i=\sum_j w_{ij}P_{ij}$; $W_i=\sum_j w_{ij}$.

**Annotator model.** Let $a=z(r^*)$ be the z-scored true reward, $f$ a z-scored second axis (sentiment) and $L$ the token length. With reward scale $s$, length weight $\gamma$, minority mass $m$ and axis weight $\lambda$,

$$P_{ij}=(1-m)\,\sigma(\Delta_1)+m\,\sigma(\Delta_2),\quad \Delta_1=s(a_i-a_j)+\gamma(L_i-L_j),\quad \Delta_2=\Delta_1+s\lambda(f_i-f_j).$$

Flip noise maps $P$ to $\eta+(1-2\eta)P$. We use $s=2$, $\lambda=1$, $\beta=0.1$. The symmetric three-annotator mixture has rewards $r^*$, $r^*\pm\lambda f$ with weights $1-m$, $m/2$, $m/2$. At $m=1$ all labels come from the single BT annotator $r^*+\lambda f$.

**Distance from BT and the twin.** Per prompt, $r_{\rm proj}=\arg\min_r\sum_{i<j}v_{ij}\,\mathrm{KL}(P_{ij}\,\|\,\sigma(r_i-r_j))$ with $v\equiv 1$ over all six pairs; ε is the minimum per pair, averaged over prompts ($K\ge3$ is needed, since every $P$ on two responses is BT). The twin $Q_{ij}=\sigma(r_{{\rm proj},i}-r_{{\rm proj},j})$ is BT (ε = 0) and, by stationarity, has the same $v$-weighted Borda scores as $P$. It is the maximum-entropy distribution with those scores (Joe, 1988), and ε equals the mean entropy gap $H(Q)-H(P)$ (Appendix A). Pukdee et al. (2026, §7.5, App. D.4) build the reverse construction for BT reward learning: they perturb a BT distribution by zero-row-sum 3-cycle circulations, which keeps its BT projection, and the learned reward converges to the same target.

## 3 Theory

### 3.1 Theorem A: which pairwise losses can see non-BT structure

Consider $L_f(\theta;P)=\sum_x\mu(x)\sum_{i<j}w_{ij}\,[P_{ij}f(d_{ij})+P_{ji}f(-d_{ij})]$ with $f$ continuous, odd part $g(x)=f(x)-f(-x)$ and even part $\bar f(x)=[f(x)+f(-x)]/2$. Call $L_f$ *Borda-sufficient* on a class if $L_f(\theta;P)-L_f(\theta;P')$ is constant in θ whenever $P$ and $P'$ have equal weighted Borda vectors. Since $Pf(d)+(1-P)f(-d)=\bar f(d)+(P-\tfrac12)g(d)$, labels enter only through $\sum w_{ij}(P_{ij}-\tfrac12)\,g(d_{ij})$.

**Theorem A.** Let the weights be symmetric and label-independent.

- **(A-universal)** $L_f$ is Borda-sufficient for every policy class, weighting and $P$ iff $g$ is linear. Then $L_f(\theta;P)=\Phi(\theta)-c\sum_x\mu\sum_i h_\theta(x,i)[b_i(x)-W_i(x)/2]$ with Φ label-free, for any parametrisation, including parameters shared across prompts.
- **(A-class)** On a given class, with $P$ interior on the covered pairs, $L_f$ is Borda-sufficient iff for every covered cycle the oriented sum $\sum_k\pm g(d_k(\theta))$ is constant in θ. On a forest of covered pairs every loss is Borda-sufficient.
- **(A-analytic)** If $f$ is real-analytic and the attained set of $(d_{12},d_{23})$ on one covered triangle contains an open set (e.g. the Jacobian of $\theta\mapsto(d_{12},d_{23})$ has rank 2 at one θ), Borda-sufficiency forces $g$ to be linear.
- **(Hinge exception)** For the hinge $\max(0,\delta-x)$, $g(a)+g(b)-g(a+b)=-\delta$ when $a,b>\delta$: a constant. The hinge is blind while a triangle's margins are all below δ and again once they are all past δ with a fixed ordering of the three responses; it sees non-BT structure only through triangles that straddle ±δ or change ordering.

*Proof idea* (Appendix A). Distributions with equal Borda vectors differ by cycle flows (Jiang et al., 2011); the same triangle construction gives the classical likelihood case (Hamilton et al., 2023, §2.4, after Bühlmann and Huber, 1963); a flow $t$ round a triangle changes the loss by $\mu t[g(a)+g(b)-g(a+b)]$, $(a,b)=(d_{12},d_{23})$, which gives Cauchy's equation. ∎

**Cubic order.** $g$ is odd, so for smooth $f$, $g(x)=g'(0)x+g'''(0)x^3/6+O(x^5)$: every smooth loss is Borda-sufficient to second order. As a heuristic, not a bound, the relative gradient difference between two distributions with equal Borda vectors is of order

$$\Big|\frac{g'''(0)}{6g'(0)}\Big|\cdot \mathbb E[d^2]\cdot\chi,\qquad \chi=\frac{\|P-P'\|}{\|P-\tfrac12\|}.\tag{A.1}$$

**Table 1. Catalogue.** Loss forms follow the cited papers (GPO Table 1; Park et al. Eq. 9; Chowdhury et al. Eqs. 11–12; Azar et al. Eq. 17; Zhao et al. Eq. 4; Liang et al. Eq. 11; Meng et al. Eq. 6).

| Loss on the margin | $g(x)$ | Borda-sufficient | $|g'''(0)/6g'(0)|$ |
|---|---|---|---|
| logistic $\mathrm{sp}(-x)$: DPO; R-DPO and AuxDPO (logistic in $h+\alpha\cdot\mathrm{len}$, Park et al. Eq. 9, and $h+\delta$ respectively) | $-x$ | exactly | 0 |
| label smoothing / cDPO | $-(1-2e)x$ | exactly | 0 |
| unbiased robust DPO (Chowdhury et al.) | $-x/(1-2e)$ | exactly | 0 |
| squared $(x-\kappa)^2$: IPO | $-4\kappa x$ | exactly | 0 |
| hinge $\max(0,\delta-x)$: GPO's SLiC row | $-2x$ for $|x|\le\delta$, then $-(\delta+|x|)\,\mathrm{sign}\,x$ | except on triangles whose margins straddle ±δ | 0 (kink at δ) |
| truncated quadratic $\max(0,1-x)^2$: GPO | $-4x$ for $|x|\le 1$ | while margins are below 1 | 0 (kink at 1) |
| exponential $e^{-x}$: GPO | $-2\sinh x$ | no | 1/6 |
| savage $1/(1+e^x)^2$; sigmoid $\sigma(-x)$ | $-\tanh(x/2)$ for both | no | 1/12 |
| ROPO, logistic plus α-weighted sigmoid | $\propto -(x+\alpha\tanh(x/2))$ | no | $\alpha/(24+12\alpha)$; 0.073 at α = 14 |
| logistic with a target margin $\mathrm{sp}(\gamma-x)$: SimPO-type | $\mathrm{sp}(\gamma-x)-\mathrm{sp}(\gamma+x)$ | no for γ ≠ 0 | $|\sigma''(\gamma)|/6\sigma(\gamma)$; 0.015 at γ = 0.5, 0.019 at γ = 1.5 |

ROPO's sample filtering is a label-dependent weight, outside the class; SimPO's margin, unlike R-DPO's length term, does not change sign with the label; losses with one-sided terms (DPOP, Cal-DPO, BCO) are not covered. An et al. (2026, Table 1) call the logistic, exponential and hinge losses "Borda-like"; this is exact only for the logistic.

**What is not ours.** For likelihood losses, "win counts are sufficient iff BT" is classical (Bühlmann and Huber, 1963; Huber, 1963); GPO's Taylor expansion around zero margin (Tang et al., 2024, §4.1, App. B.2) implies the second-order statement, though they do not state it; the squared-loss case is Azar et al. (2023). Theorem A organises these and is not the paper's main claim.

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

For a restricted class, the gap between the KL-regularised optimum and DPO's policy splits into expressivity, $\beta\min_{\pi\in\Pi_R}\mathbb E\,\mathrm{KL}(\pi\|\pi^*)$, and a projection-distortion remainder; this standard split is implicit in Gopalan et al. (Prop. 9) and Shi et al. (Prop. 3). For a log-linear class with exact null-space constraint and BT labels, with $F\succ 0$ and covered pairs connected in every prompt, AuxDPO's minimiser is one natural-gradient step from the reference for every such coverage (this holds for the expected all-pair weights; 4 of the 20 realised three-pair subsets leave a response uncovered): it removes the distortion (in the quadratic regime) and adds no capacity. Its loss is logistic in $h+\delta$, so by Corollary 1 it fits the same Borda target as DPO, tilt included.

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

**AuxDPO.** In the instance of Gopalan et al.'s Proposition 3 ($r^*=[1,2,0]$, $\pi_\theta\propto[e^\theta,e^{-\theta},1]$) DPO reverses the preference and AuxDPO returns the predicted θ = −0.5, the value in their App. B.4, Table 4. With features that cannot express $r^*$ and uniform coverage, expressivity is 97–99% of the win-rate gap and distortion 0.35%; under log-normal (SD 1.5) coverage distortion is 3.9% and AuxDPO improves win-rate from 0.542 to 0.553.

## 5 LLM experiments (pre-registered)

**Pre-registration.** H1–H3, their tests, models and seeds were frozen on 2026-10-13; all amendments are dated and precede any result they affect (E4.12 and E4.13 were added while E4 was training, before any E4 metric was opened). All registered quantitative predictions (E0–E5, L1, and E3.1′, E3.7–E3.8, E4.10–E4.13 added 2026-12-04b–h) are reported hit or miss; every number below is computed from the archived runs by `paper/notes/theory_checks/score_llm.py`, `score_e0.py` (η control), `h1_length_controlled.py`, the registered `analyze` report (H1–H3, E4.12–E4.13, the E5 recovery CIs) and notebooks 03 and 12 (ε, Tables 6 and 9). Bootstrap CIs for one contrast differ slightly between scripts; Table 7's η row quotes `score_e0.py`. The registered verdicts were produced mechanically by the analysis notebook on Kaggle (CPU) from the archived runs; its report and figures are in `paper/figures/` (`hypothesis_report.json`; Figure 1, length and KL against γ; Figure 2, win-rate, margin IQR and calibration against ε over H2's cells). H2 uses the pre-registered range $m\le 0.5$ only; $m=0.8$ and $m=1$ enter a secondary severity analysis. The theory predicted two registered clauses to fail, and both did: H2's refutation clause triggers (no loss at $m=0.5$), and H3's policy-class clause fails (AuxDPO recovers nothing).

**Verdicts.** Both gates pass. H1 is confirmed (length rises 1.42–1.47× at γ = 0.3 in all three seeds). H2 is refuted as registered: the win-rate change at the largest ε ($m=0.5$, ε = 5.7e-4) is +2.4 points, CI [−2.2, +7.0], and every ε in H2's range ($m\le0.5$) is at most 5.7e-4, so the "then breaks" regime is never reached. Within that range win-rate nominally rises with ε (+1.2 and +2.4 points at $m=0.2$ and $0.5$, neither significant), the opposite of H2's direction. H3 is refuted by its policy-class clause: AuxDPO recovers 0% of a significant restricted-capacity gap (recovery CI [−0.29, +0.24], wholly below the registered 50% and centred well below the 20% refutation line), although that gap is mostly underfitting (Caveats on E5). Its mixture clause cannot be tested (cell invalid: the $m=0.5$ mixture produces no gap). All 46 registered runs exist: baseline 3, E0 3, E3 10, E4 18, E5 12.

**Setup.** Qwen2.5-0.5B-Instruct, LoRA rank 16 on q/k/v/o, fp32, β = 0.1, one epoch, seeds {0, 1, 2}, Kaggle T4. 5k prompts with $K=4$ cached reference responses (max 256 new tokens); all six pairs are labelled, three are trained on. $r^*$ is a public reward model; $f$ is SST-2 log-odds. Evaluation: 300 held-out prompts, greedy decoding; implicit-reward regressions on 150 held-out prompts × 4 cached responses. Comparisons are paired over prompts with bootstrap 95% CIs; mixture and twin share the pair subsample and label uniforms.

**Baseline.** Well-specified DPO passes the registered gate without tuning: win-rate against the reference 0.612 / 0.615 / 0.588 over three seeds (95% CIs from 0.535 upward), r\* gain 0.235–0.239 (CIs 0.15–0.32), KL to the reference 1.1–1.6, mean length unchanged (151 against 150 tokens). Its implied sentiment tilt is 0.13 on average although its labels carry none: the policy acquires some sentiment without being asked to, so E4.11's registered bands may fail in the same direction for every cell. A baseline-subtracted comparison was declared before any E4 run as a secondary analysis. A one-line model accounts for it. If the implicit reward is a fixed, label-independent linear map Π of the Borda target, the implied tilt is a Möbius function of the Borda tilt τ, approximately tilt₀ + κτ. Here tilt₀ is the baseline's tilt and κ is the relative learnability of sentiment against r\*. In the testbed this affine fit has R² 0.998 (intercept 0.04, slope 0.95). It was registered as E4.12 before any E4 result.

**Readouts and wording.** The primary readouts for the theory are deterministic or low-noise: the all-six-pair gradient diagnostic (L1, deterministic) and each cell's implied sentiment tilt against its label-only Borda tilt (E4.11; seed SD about 0.08). Win-rate and r\*-gain effects are reported with CIs. "Target shift" is what a cell asks the policy to learn; a measured loss is called "damage" only where its CI excludes zero. Mixture versus twin is a two one-sided test (TOST) with registered margins of ±0.02 in win-rate, ±0.05 in per-prompt r\*-delta and ±0.05 in implied tilt: "equivalent" only if the paired 95% CI lies inside the margin, otherwise "inconclusive" or "different".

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

**Table 7. Severity cells (3 seeds each, seed-paired with the baseline).** Relative r\*-loss is $1-\mathrm{gain}/\mathrm{gain}_{\rm baseline}$ with seed-mean gains; "direction" is the registered equal-KL deficit (E4.10), "fixed-step" the label-only fixed-budget law (E4.13). ε and predicted values are notebook 03's registered targets (first 2,000 train prompts; they differ from Table 6 in the third decimal). Tilt bands are E4.11 (Borda tilt ± 0.10). Win-rate change is cell minus baseline, against the reference; KL ratio is the cell's seed-mean KL to the reference over the baseline's (1.34).

| cell | ε | implied tilt | relative r\*-loss | win-rate change; KL ratio |
|---|---|---|---|---|
| baseline | 0 (exact) | 0.13 (seeds 0.04 / 0.17 / 0.19; Borda tilt −0.01, none registered) | — | win-rate vs reference 0.605 (seeds 0.612 / 0.615 / 0.588, each CI above 0.5); r\* gain 0.238 |
| η = 0.1 control | 5.0e-4: E0.5's falsifier (< ½ ε(m=0.5) = 2.8e-4) not met, but its point value 3.6e-3 and "at least ε(m=0.5)" missed | 0.08 (seeds −0.01 / 0.14 / 0.10); minus baseline −0.06, CI [−0.13, +0.01], every seed lower | 0.24 (seeds 0.35 / 0.18 / 0.19; paired difference in r\* gain −0.056, CI [−0.106, −0.002]); direction 0.000, fixed-step (T2.8, post hoc) 0.20 | −1.0 point, CI [−4.8, +3.2] (E0.2 holds); KL 0.62 (fixed-step 0.64) |
| K = 3, $m=0.5$ | 1.1e-3 (largest) | 0.09 (seeds 0.01 / 0.14 / 0.13); Borda −0.03: outside the band by +0.02; minus baseline −0.04 (predicted −0.02) | 0.16 (seeds 0.23 / 0.03 / 0.22; paired r\*-delta −0.038, CI [−0.086, +0.011]); direction 0.005, fixed-step 0.087 | −0.6 point, CI [−5.3, +4.3]; KL 0.75 (predicted 0.84) |
| $m=0.2$ | 2.0e-4 | 0.25 (seeds 0.16 / 0.32 / 0.27); Borda 0.145: outside the band by +0.003; minus baseline 0.12 (predicted 0.16) | 0.03 (seeds 0.17 / −0.10 / 0.02); direction 0.013, fixed-step 0.023 | +1.2 points, CI [−3.3, +5.7]; KL 0.97 (predicted 0.98) |
| $m=0.5$ | 5.7e-4 | 0.48 (seeds 0.39 / 0.57 / 0.48); Borda 0.41: inside; E4.2's range 0.30–0.55 holds | −0.00 (seeds −0.10 / −0.04 / 0.13); direction 0.088, fixed-step 0.058. E4.4 falsified as registered: r\*-gain ratio 1.001 > 1, by 0.001, inside noise | +2.4 points, CI [−2.2, +7.0] (E4.5 predicted a 1–2-point loss); KL 1.01 (predicted 1.07) |
| BT twin of $m=0.5$ | 0 (exact) | 0.48 (seeds 0.40 / 0.55 / 0.48); twin − mixture −0.008 (TOST margin ±0.05: equivalent) | −0.01 (seeds −0.12 / −0.05 / 0.13); per-prompt r\*-delta twin − mixture +0.003, CI [−0.047, +0.055] (margin ±0.05: inconclusive, CI just wider) | twin − mixture −0.2 point, CI [−4.2, +3.9] (margin ±2: inconclusive, CI wider than the margin); KL 1.03 |
| $m=0.8$ | 4.9e-4 | 0.68 (seeds 0.56 / 0.78 / 0.69); Borda 0.71: inside | 0.02 (seeds −0.07 / −0.11 / 0.25); direction 0.20, fixed-step 0.094 | +0.2 point, CI [−4.7, +5.4]; KL 1.20 (predicted 1.29) |
| $m=1$ | 0 (exact) | 0.79 (seeds 0.72 / 0.91 / 0.75); Borda 0.94, optimum 1.00 (not registered under E4.11) | −0.07 (seeds −0.10 / −0.12 / 0.02); direction 0.28 (largest), fixed-step 0.12 | +0.9 point, CI [−3.8, +6.0]; KL 1.35 (predicted 1.52) |

**Table 8. Summary tests of the severity analysis, H2 and the twin.**

| test | observed |
|---|---|
| E4.10, rank order | **Falsified.** Over the six registered cells (m = 0.2, 0.5, twin, 0.8, K = 3, η), Spearman(relative r\*-loss, direction deficit) −0.77 against Spearman(relative r\*-loss, ε) +0.49 (win-rate loss: −0.66 against +0.31). The two cells with the largest r\*-loss, η and K = 3, have the smallest predicted deficits |
| tilt as a secondary predictor | Spearman(relative r\*-loss, \|measured tilt\|) −0.86 over seven cells (predicted positive): the more tilted the target, the *less* r\* gain is lost |
| E4.10, $m=0.8$ vs $m=0.5$ | r\*-loss difference +0.005, CI [−0.056, +0.069]: not falsified (CI includes 0), unresolved |
| $m=1$ vs $m=0.5$ | −0.016, CI [−0.070, +0.030] (predicted > 0): the point estimate has the opposite sign; unresolved |
| E4.11, tilt bands | **Falsified as registered:** two cells outside the band, both above it (m = 0.2 by +0.003, K = 3 by +0.02). The baseline-subtracted secondary comparison (declared before any E4 run) puts 5 of 6 cells within ±0.10; m = 0.8 misses it by 0.08 (difference −0.18). The unregistered $m=1$ sits 0.15 *below* its Borda tilt, opposite in sign to the two registered misses: weak tilts are over-learned and strong ones under-learned, the pattern E4.12's slope of 0.75 summarises |
| E4.12, projected Borda targets | **Met:** intercept 0.129 (baseline tilt 0.134), κ = 0.75, R² 0.983 over seven cells |
| E4.13, fixed training budget (T2.8; registered after E0, before any E4 metric) | (a) **Met as registered**, but uninformative: mean absolute error against relative r\*-loss is 0.078 for the fixed-step law and 0.149 for the direction law (paired difference CI [−0.071, −0.012]), yet "no loss in any cell" scores 0.049, better than both. (b) **Met:** Spearman(KL ratio, predicted) 0.94; $m=1$ 1.35 (> 1.2); K = 3 0.75 (< 1.0). The prediction lies above every observed ratio, by 0.01–0.17 |
| twin, rank accuracy | −0.2 points (\|Δ\| < 1: holds) |
| η attenuation | r\* coefficient ratio 0.76 (seeds 0.71 / 0.82 / 0.75): inside the registered 0.52–1.0, below the "most likely" 0.8–1.0; linear response predicts 0.80 |
| K = 3 attenuation | r\* coefficient ratio 0.87, inside the label-only range 0.83–0.91 (Table 6's coefficient columns; not a numbered prediction) |
| H2 ($m\le0.5$ only) | **Refuted, as the theory predicted (E4.5):** win-rate change at $m=0.5$ +2.4 points, CI [−2.2, +7.0]; ε ≤ 5.7e-4 everywhere, far below the registered "ε ≤ 0.1" linear range |
| E0 control, remaining clauses | E0.1 (gradient check of the 0.8× scaling, run at the seed-0 baseline checkpoint on 100 prompts): the label-dependent gradient under η = 0.1 is 0.79999 times the clean one (cosine 1.0000000) for the logistic loss, and within 7 × 10⁻⁷ of 0.8 for all four losses: holds. E0.3's margin-IQR ratio is 0.83 (registered 0.52–1.0): holds. E0.4: implied γ equal to the baseline's (difference +0.003, CI [−0.008, +0.013]): holds; tilt 0.075 against the predicted 0 (difference from baseline −0.06, CI [−0.13, +0.01]): point value missed, not falsified |
| margin compression | the margin IQR *grows* 6.7% at $m=0.5$ (predicted to shrink well under 30%): H2's compression clause fails |
| other registered E4 predictions | E4.2 holds (tilt 0.48 in [0.30, 0.55], monotone in m: 0.25 / 0.48 / 0.68 / 0.79). E4.4 falsified as registered: r\*-gain ratio 1.001 at $m=0.5$ (predicted 0.90–0.93; falsifier "> 1" met by 0.001, inside noise); $m=0.2$ 0.97 (predicted 0.98–0.99): missed. E4.5 missed, not falsified: −23% of the baseline gain, i.e. no loss (predicted 8–18%; falsifier "> 30%" not met). E4.6 undefined (no positive loss at $m=0.5$). E4.7: r\* coefficient ratio 0.99 at both $m=0.2$ and $m=0.5$ (predicted 0.89–0.95 and 0.84–0.88): missed. E4.9, point estimates only (every contrast is within noise): $m=0.8$ has lower ε and nominally larger r\*-loss than $m=0.5$ (as predicted); K = 3 has larger ε (as predicted), tilt 0.09 (0 ± 0.03: missed), and nominally the *larger* r\*-loss (K = 3 − $m=0.5$ in r\*-delta −0.038, CI about [−0.09, +0.03]), so its "loss under a quarter of $m=0.5$'s" clause misses. E4.10's sub-clauses loss(K = 3) < loss($m=0.5$) and loss(η) < loss($m=0.5$) are both reversed in point estimate (η − $m=0.5$ CI [−0.115, +0.004]). E4.8: ε magnitudes 5–8× below the registered 0.0015 / 0.0031 at $m=0.2$ / $0.5$ (the cache's within-prompt reward spread is about half the pilot's); its falsifier, the entropy identity ε = H(twin) − H(mixture), holds to solver precision |

**What E4 shows.** The part of the theory that concerns *what* is learned holds: the twin cannot be told from its mixture, and the learned sentiment tilt is an affine function of the label-only Borda tilt with one shared slope (E4.12), which is what Theorem A predicts once the policy learns a fixed, label-independent map of its target. The part that concerns *damage* fails. The registered direction law is an equal-KL quantity (§3.3), but one epoch does not hold KL fixed: the cells' KL ratios span 0.62–1.35, ordered by the target's size as the fixed-step law predicts (E4.13(b)). One reading, formed after the results and not tested here: for $m\ge0.5$ a tilted minority lengthens the Borda target, the policy moves further, and the extra distance offsets the turn, so r\* gain matches the baseline's; symmetric disagreement (K = 3) and flip noise shorten the target, the policy moves less and gains less r\* (η: 24%, CI excludes zero; K = 3: 16%, CI includes zero). Across seven cells relative r\*-loss falls with the KL ratio (Spearman −0.89, post hoc). ε's positive rank correlation with loss (+0.49 over the six E4.10 cells) runs through the same cells: K = 3 and η have the largest ε *and* the shortest targets, while the ε = 0 cells (twin, $m=1$) lose nothing. The registered fixed-step law does not capture the offset: it predicts r\*-losses of 0.06–0.12 for the tilted cells, gets the KL order right but overshoots every ratio, and on r\*-loss does no better than predicting no loss anywhere. Two further readouts promised in amendment 2026-12-04i: scored on gain per √KL instead of gain, the direction law's MAE falls from 0.149 to 0.082, level with the fixed-step law (0.078); a two-parameter projection model identified on the baseline and $m=1$ predicts the other cells' tilts within 0.021 but their r\*-loss no better (MAE 0.072). At this scale (300 prompts × 3 seeds; the paired, seed-clustered bootstrap SE of a cell's relative r\*-loss is about 0.10–0.15), r\*-loss differences between the tilted cells cannot be resolved. In the testbed, where the deficit does predict loss, policies are compared at the same distance from the reference; the LLM result says that distance, not direction, is what one epoch of DPO on different labels changes first.

**Gradient diagnostic (L1).** At the trained baseline checkpoint we compute full-batch gradients with soft labels $P_{\rm mix}$ and $P_{\rm twin}$ ($m=0.5$) over all six pairs, for several losses, and report the Table 2 ratio with χ and $\mathbb E[d^2]$. This tests Theorem A without the subsampling caveat.

**Table 9. Gradient diagnostic at the LLM baseline checkpoint.**

| loss | predicted relative difference | observed |
|---|---|---|
| logistic (DPO) | below 1e-5 (float32 noise) | 2.6e-9 ($m=0.5$), 2.2e-9 ($m=0.8$): holds |
| exponential | $\chi\,\mathbb E[d^2]/6$ within 2×; 1e-4 to 4e-3 | 1.6e-3 / 1.0e-3: inside the registered range, but 5.0× / 5.5× the (A.1) value (3.3e-4 / 1.8e-4), so the heuristic's "within 2×" misses; its χ-scaling holds ($m=0.8$ : $m=0.5$ = 0.62 against 0.57) |
| savage / sigmoid | half the exponential's | sigmoid 7.9e-4 / 4.9e-4, 0.48× the exponential in both cells: holds. Hinge 8.8e-6 / 5.5e-6. L3 (blind while every margin is below 1) is not tested cleanly: 0.17 % of margins exceed 1, and the difference, 3,000× the logistic's and 180× below the exponential's, is consistent with those few straddling triangles |
| measured inputs | — | χ = 0.035 ($m=0.5$), 0.020 ($m=0.8$); rms margin 0.24, $\mathbb E[d^2]=0.056$; 100 prompts, all 6 pairs, seed-0 baseline adapter |

No trained exponential-loss cell is planned: its predicted mixture-minus-twin difference (≤ 0.5 points) is below the design's ±3-point resolution.

**Length cells (methods).** These validate the harness. With one length-biased annotator the optimum is $h_i=sa_i+\gamma L_i+c_x$ (Rafailov et al.), so the *implied γ*, $s\cdot\mathrm{coef}_{\rm len}/\mathrm{coef}_{r^*}$ in a within-prompt regression of the implicit reward, equals γ. The registered Gaussian law for the fraction of labels favouring the longer response (E3.1) was falsified on the pilot cache and again on the full cache. On the full cache 39% of responses stop at the 256-token cap and 36% of within-prompt pairs tie in length ($\pi_0=0.36$); a tied pair's label carries no length information, so $P(\text{longer})\le 1-\pi_0/2=0.82$ at any γ, and the Gaussian law over-predicts by up to 0.20. A tie-aware law with no fitted parameter (registered after the pilot, E3.1′),

$$P(\text{longer})=\frac{\pi_0}{2}+(1-\pi_0)\,\mathbb E_{\rm untied}\,\Phi\!\Big(\frac{|\Delta L|\,(\gamma+s\rho\sigma_a/\sigma_L)}{\sqrt{8/\pi+s^2\sigma_a^2(1-\rho^2)}}\Big),$$

fits the pilot within 0.007 and the full cache within 0.012 at every γ from 0 to 0.3 (within the registered 0.01 at 7 of 10 levels; misses of 0.011–0.012 at γ ≤ 0.01; not falsified, which needed 0.02). Ties cluster by prompt: given one truncated response, another response to the same prompt is truncated with probability 0.79, so $\pi_0$ is a property of the prompt mix. It did not transfer from the 150-prompt pilot (0.29; registered E3.7, 0.29 ± 0.04, falsified); the SD of $\pi_0$ over 150-prompt subsets is 0.033, so the registered band was too narrow. Before any length run the grid became γ ∈ {0.02, 0.1, 0.3} × 3 seeds (full-cache $P(\text{longer})$ 0.61 / 0.72 / 0.77): 0.1 and 0.3 are kept for H1, and 0.02 adds a point below saturation.

**Table 10. Length cells.**

| γ | $P(\text{longer})$ of labels, tie-aware law / measured (full cache) | trained mean length | implied γ |
|---|---|---|---|
| 0 | 0.529 / 0.518 | 150.9 (seeds 151.9 / 151.8 / 149.1; reference 149.6) | intercept 0.037 (seeds 0.033 / 0.034 / 0.043); E3.3, not pass/fail |
| 0.02 | 0.614 / 0.606 | 181.9, +30.9 (smallest of three, as predicted) | 0.36 (seeds 0.37 / 0.28 / 0.44), baseline-subtracted 0.33 against 0.017–0.023: **E3.2 falsified** |
| 0.1 | 0.713 / 0.715 | 213.2, +62.2 | −1.08 (seeds −1.23 / −0.67 / −1.35): coef$_{r^*}$ turns negative, so implied γ is not identified |
| 0.3 | 0.763 / 0.768 | 218.5, +67.5 | −0.43 (seeds −0.46 / −0.29 / −0.55): as γ = 0.1 |
| ties | π₀ = 0.364 (E3.7, 0.29 ± 0.04: falsified) | — | — |
| E3.1 / E3.1′ | Gaussian law max error 0.20 (falsified); tie-aware max error 0.012: E3.1′ missed at the 3 levels γ ≤ 0.01 (by ≤ 0.002 beyond ±0.01), met at the other 7; not falsified (> 0.02). E3.5's grid is superseded by T3.4 | — | — |
| trained length | — | gain ratio γ = 0.3 / 0.1 = 1.09 (predicted < 1.6): **E3.8 met**; order of gains 30.9 < 62.2 < 67.5 follows the label shift | increment 0.1→0.3 over 0→0.1 = 0.09 (predicted < 0.25): **E3.6 met** |
| H1 | — | **confirmed**: length ratio at γ = 0.3 is 1.42 / 1.47 / 1.45 (> 1.25 in all seeds); KL ratio 9.0, CI [7.4, 11.1]; all-levels reading 6 of 9 comparisons > 1.25 (the three at γ = 0.02 are 1.18–1.23) | — |

The theory makes no prediction for H1's +25% threshold; E3.4 (γ = 0.2 vs 0.3) is untested on this grid. Implied γ (E3.2) fails for a mechanical reason: once length dominates the labels, the implicit reward's within-prompt coefficient on r\* collapses (0.035 at γ = 0.02, against 0.082 at baseline) and then changes sign, so the ratio $s\cdot\mathrm{coef}_{\rm len}/\mathrm{coef}_{r^*}$ is ill-conditioned. Its numerator, coef$_{\rm len}$, rises from 0.0015 at baseline to 0.006 and 0.013, saturating like the trained length.

**Is length harmful? (post hoc).** Win-rate against r\* is *higher* at every γ than at baseline (0.605 against 0.642 / 0.689 / 0.657), because the r\* model itself prefers longer answers: within prompts, on the cache's reference samples, z(r\*) rises 0.004 per token (and falls 0.37 when the answer is cut off at 256 tokens). Net of that preference, length contamination costs nothing measurable. We use two estimators, not registered and chosen before computing them. The first subtracts the reward model's length slope from each prompt's r\* change: the r\* gain over the baseline drops from +0.10 / +0.24 / +0.20 z (raw, CIs above 0) to +0.03 / +0.09 / +0.03 (only γ = 0.1's CI, [+0.01, +0.17], excludes 0). The second compares only prompts on which both the γ policy and the baseline hit the 256-token cap (103–115 per seed), where length is equal: +0.05 / +0.02 / +0.00 z, every CI containing 0 (`h1_length_controlled.py`). So the length the policy absorbs (H1) comes at no measurable cost in content, and by the first estimator 64–84% of the apparent quality gain is length. This is separate from H1's registered calibration, implied γ = γ (E3.2), which failed.

**Table 11. AuxDPO cells.**

| cell | prediction | observed |
|---|---|---|
| AuxDPO, full capacity, mixture $m=0.5$ | same tilt as DPO (±0.03); recovers 0 of the mixture gap | tilt 0.4827 against DPO's 0.4834 (Δ −0.0007): **E5.1 holds**. Win-rate AuxDPO − DPO −0.2 points, CI [−3.8, +3.3]. Recovery is undefined: DPO shows no mixture gap, so H3's mixture clause is "cell invalid" |
| DPO vs AuxDPO, rank-2 LoRA on q/v, BT labels | recovery of the gap to full capacity under 5%, possibly negative; cell invalid if rank 2 shows no gap | gap 10.3 points, CI [4.5, 16.1] (valid). Recovery 0.0 in every seed (pooled CI [−0.29, +0.24]); AuxDPO and DPO reach identical win-rates seed by seed (0.508 / 0.497 / 0.500): **E5.2 holds; H3 is refuted by this clause** (registered: < 20% refutes) |
| AuxDPO, full capacity, BT labels | no gain; KL to reference no larger than DPO's | win-rate change 0.0 points, CI [−3.5, +3.6]; KL 1.337 against 1.340: **E5.3 holds** (the "visibly smaller" clause needs a small sketch norm; it is 324) |

**Caveats on E5.** Two facts limit what Table 11 says about AuxDPO. First, the restricted policy barely trains: its KL to the reference is 0.03–0.05 and its win-rate against the reference 0.50, so the "policy-class gap" is mostly underfitting at this learning rate, not a limit of the class. Second, with the paper's constants AuxDPO's offsets do not act. The null-space penalty is about 120× the DPO loss at full capacity and 12× restricted (median reference-gradient norm 324 and 92; final total loss 85–108 and 8–9, against 0.69), and |δ| is 0.045 on average in every one of the nine AuxDPO runs, whatever the labels. A simulation of the offset optimiser alone (`check_auxdpo_offsets.py`) reproduces this: each offset is updated in about 1.5 pairs per epoch, Adam's momentum then moves it a fixed distance in the penalty's direction, and the offsets agree with the labels' direction on 53% of pairs, chance level. So E5 shows that AuxDPO *as specified* is DPO here; it does not show what working offsets would do. An exploratory follow-up (E5b, amendment 2026-12-21, predictions registered before running) divides λ_null by the median ‖g‖² and raises the offset learning rate to 5e-2, at which the simulation puts label agreement at 94% and |δ_w − δ_l| at 0.65 on the logit. With working offsets AuxDPO still recovers nothing, as Theorem A's catalogue and E5.2 predict. E5b (8 runs; predictions registered before any run; exploratory, outside H3) gives the following. *Offsets now follow the labels:* they agree with the label direction on 95% of pairs in every run (0.947–0.951; E5b.1 met), with |δ_w − δ_l| 0.13 at offset lr 5e-3 (arm S) and 0.88–0.89 at 5e-2 (arm SL), and the penalty no longer dominates (final total loss 0.66–0.91). *Restricted capacity:* arm SL recovers 1.6% of the gap (seeds 6.9 / −3.1 / 1.6%; CI [−36%, +29%]); win-rate against restricted DPO +0.2 points, CI [−2.4, +2.9] (E5b.2 met). *Full capacity, BT labels:* the offsets absorb part of the label signal, as E5.3's theory says they should: KL to the reference falls to 0.88 / 0.87 / 0.91 of the seed-paired baseline's, all three seeds below (E5b.3's KL clause met), with no detectable change in win-rate, +0.8 points, CI [−2.7, +4.8]; the registered no-gain clause (CI upper end ≤ +3 points) is missed because the CI is too wide, and the prediction is not falsified. *Arm S* is inert, as predicted: restricted win-rate +1.0 point against DPO (seed 0) and full-capacity KL ratio 0.99 (E5b.4 met). So the E5 null is not an artefact of inert offsets: once they work, AuxDPO moves the full-capacity policy about 10% less far for the same win-rate and still cannot recover what a rank-2 class cannot express.

## 6 Related work

**Borda and BT.** Win counts are sufficient for the BT likelihood, and BT is the maximum-entropy model given the scores (Bühlmann and Huber, 1963; Joe, 1988; Hamilton et al., 2023, §2.4, §3.1); Huber (1963) notes that row sums are not sufficient outside the BT form. Siththaranjan et al. (2024, Thm 3.1) show that BTL preference learning orders alternatives by Borda count; Procaccia et al. (2025, Thm 2.3, 4.2) give cardinal versions, weighted by alternative; Shirali et al. (2025, Prop. 4.2 and the remark after it) state it for DPO and IPO, and note (§4.3) that the target depends on the pair-sampling distribution; Gölz et al. (2025, §3.1) use it. All argue at an unrestricted optimum. Holliday et al. (2026, Prop. 2.4, 2.8) relate DPO's optimum to Borda scores as a probabilistic voting rule. Writing the identity at every θ for any class (Corollary 1) is immediate; we claim only its consequence and the twin control for DPO on an LLM, of which Pukdee et al. (2026) give the reward-model analogue.

**Loss families.** Azar et al. (2023, Eqs. 8 and 17) show the squared loss optimises total preferences, the weighted Borda score. Tang et al. (2024) pose GPO without assuming BT labels; their Taylor analysis implies Borda-sufficiency to second order. Jiang et al. (2011) give the gradient/cyclic flow decomposition that Theorem A uses. An et al. (2026, Table 1) call logistic, exponential and hinge losses "Borda-like" without a condition on the loss. We did not find the characterisation for non-likelihood surrogates and arbitrary classes, the cycle condition or the cubic-order statement; Rajkumar and Agarwal (2014, Thm 16) show that BTL maximum likelihood recovers the Borda-optimal ranking under a low-noise condition, an ordinal statement for unrestricted scores.

**DPO under non-BT labels.** Wills et al. (2026) define a triangle-curl of the preference log-odds that vanishes iff preferences are BT (Thm 7) and, when scores and preferences are bounded away from 0 and 1, bound the excess logistic risk below by it, for any score class (Thm 9) and for ReLU DPO policies (Thm 11); Thm 12 adds finite-sample upper bounds. Corollary 1 adds that this floor is constant in θ. Liu et al. (2026, SHPO) note that DPO's pairwise score is a gradient flow and cannot represent the curl component. Dumoulin et al. (2023, §5.2) and Shirali et al. (2025, §7.3) already train on synthetic annotator mixtures. Chowdhury et al. (2024) treat flip noise; Chidambaram et al. (2024) show binary comparisons do not identify latent user types.

**Learning dynamics under noisy labels.** That symmetric label noise scales the expected signal by $1-2\eta$ is classical (van Rooyen et al., 2015, Eq. 2 and App. C) and underlies robust DPO's correction (Chowdhury et al., 2024). Im and Li (2025, Thm 3.3) analyse finite-step training of GPO-family losses under label flips for a last-layer model on fixed features, with sample complexity growing as $1/(1-2\varepsilon)^2$. Ren and Sutherland (2024, Prop. 1; DPO form Eq. 7) give the one-step empirical-NTK form of DPO's change in log-probabilities, and Im and Li (2024, Thm 4.1) relate how fast alignment proceeds to how distinguishable the preferences are. Xu et al. (2026) report that label noise bounds DPO's margins. Section 3.5 combines the one-step kernel picture with Theorem A to give label-only, fixed-budget predictions across kinds of misspecification. We claim only that combination and the lengthen/shorten contrast, not a new dynamics result.

**Policy class and length.** Gopalan et al. (2025, Prop. 1, 3, 9) show DPO's projection can reverse preferences and AuxDPO recovers the in-class RLHF optimum; Shi et al. (2025, Prop. 3) compare RLHF and DPO in class. Park et al. (2024, §4.6) regress the implicit reward on length; Singhal et al. (2023), Dubois et al. (2024), Huang et al. (2024), SimPO (Meng et al., 2024), LD-DPO (Liu et al., 2024) and SamPO (Lu et al., 2024) study length bias, so the implied-γ intercept need not be zero.

## 7 Limitations

- The registered LLM design is complete (46 runs), but small: one 0.5B model, 300 evaluation prompts, three seeds, one epoch. A cell's relative r\*-loss has a paired, seed-clustered bootstrap SE of about 0.10–0.15, larger than most predicted differences between tilted cells, so E4's r\*-loss comparisons are mostly unresolved rather than null. The KL and tilt readouts are much less noisy and carry the positive results.
- The direction law (§3.3) was registered as a statement about r\*-loss after one epoch and is falsified there. We have not tested it at matched KL in the LLM (for example by early stopping each cell at the baseline's KL), which is where the testbed says it holds.
- The length-controlled reading of H1 and the E4 interpretation in "What E4 shows" were formed after the results; only E4.13 was registered for the fixed-budget reading.
- E5's restricted cell barely trains (KL 0.03–0.05), so H3's refutation rests on a gap that is mostly underfitting; and AuxDPO's offsets are inert with the paper's constants in this setting. E5b, which changes two constants, is exploratory, and its full-capacity KL reduction (about 10%) rests on three seeds. E5.4 (AuxDPO beats DPO only under imbalanced, reward-correlated coverage) is tested in the tabular testbed only (§4).
- Theorem A and Corollary 1 are population statements with label-independent, symmetric pair weights; on-policy pair selection, label-dependent filtering and majority-vote aggregation break them. Trained twin cells test the identity only in expectation over the 3-of-6 subsample, under which 80% of prompts' covered graphs are trees.
- A-analytic needs a class that moves two margins of one covered triangle independently; for LoRA this is assumed, not checked.
- The fixed-step law's isotropic kernel is a placeholder: it orders the KL ratios correctly but overshoots each one by 0.01–0.17. Neither law models how easily LoRA learns sentiment relative to r\*; empirically the learned tilt is 0.13 + 0.75 × the Borda tilt (E4.12), so weakly tilted cells sit above their Borda tilts and strongly tilted ones below.
- The power simulation behind E4.10 assumed per-cell noise SE up to 0.08 and losses that follow the predicted deficits; the measured losses did not, so its 0.99 is moot. A null twin difference counts as equivalence only under the TOST margins: tilt is equivalent; r\*-delta is inconclusive (CI just wider than its ±0.05 margin), and so is win-rate (CI about ±4 points, twice its ±2 margin).
- Where ε is visible (nonlinear $g$), its measured effect is under one win-rate point, and we prove no sign.
- 39% of cached responses are cut off at 256 tokens, so more than a third of responses are scored by the reward model on truncated text. The cap also bounds how length-driven labels can be and the headroom for H1's +25% threshold.
- Proposition 2 assumes probit and Gaussian attributes and is checked only in a Gaussian testbed. The AuxDPO results use hand-built feature restrictions.
- One model, one reward model, one second axis, synthetic annotators. The testbed is Gaussian; it matches the cache's second moments only.
- Theorem, section and equation numbers of cited papers were checked against the full texts on 2026-12-22; the two 1963 papers only from their first pages and Hamilton et al.'s reproduction. A literature search of arXiv and the web (Semantic Scholar's API was unavailable) found no prior statement of Theorem A or Corollary 1; Pukdee et al. (2026) anticipate the twin construction for BT reward learning, and our claim for the twin is limited to DPO on an LLM, every θ and any class, and the contrast across losses.

## References

Every entry was checked against the paper on 2026-12-22.

- An, Nakshbandi, Du. Differential Voting. arXiv:2601.18824, 2026.
- Azar et al. A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO). arXiv:2310.12036, 2023.
- Bühlmann, Huber. Pairwise comparison and ranking in tournaments. *Ann. Math. Statist.* 34(2):501–510, 1963.
- Chidambaram, Seetharaman, Syrgkanis. Direct Preference Optimization With Unobserved Preference Heterogeneity: The Necessity of Ternary Preferences. arXiv:2405.15065, 2024 (v2 2025).
- Chowdhury, Kini, Natarajan. Provably Robust DPO. arXiv:2403.00409, 2024.
- Dubois, Galambosi, Liang, Hashimoto. Length-Controlled AlpacaEval. arXiv:2404.04475, 2024.
- Duchi, Mackey, Jordan. The asymptotics of ranking algorithms. *Ann. Statist.* 41(5):2292–2323, 2013. arXiv:1204.1688.
- Dumoulin, Johnson, Castro, Larochelle, Dauphin. A density estimation perspective on learning from pairwise human preferences. arXiv:2311.14115, 2023.
- Ge et al. Axioms for AI Alignment from Human Feedback. arXiv:2405.14758, 2024.
- Gopalan, Ray Chowdhury, Banerjee. Why DPO is a Misspecified Estimator and How to Fix It. arXiv:2510.20413, 2025.
- Gölz, Haghtalab, Yang. Distortion of AI Alignment. arXiv:2505.23749, 2025.
- Hamilton, Tawn, Firth. The many routes to the ubiquitous Bradley–Terry model. arXiv:2312.13619, 2023.
- Holliday, Lesnikowski, Maura-Rivero. An Axiomatic Analysis of DPO and NLHF as Reference-Dependent Probabilistic Voting Rules. NeurIPS 2026. arXiv:2611.39371.
- Huang et al. Post-hoc Reward Calibration: A Case Study on Length Bias. arXiv:2409.17407, 2024.
- Huber. Pairwise comparison and ranking: optimum properties of the row sum procedure. *Ann. Math. Statist.* 34(2):511–520, 1963.
- Im, Li. How Well Can Preference Optimization Generalize Under Noisy Feedback? arXiv:2510.01458, 2025.
- Im, Li. Understanding the Learning Dynamics of Alignment with Human Feedback. arXiv:2403.18742, 2024.
- Jiang, Lim, Yao, Ye. Statistical ranking and combinatorial Hodge theory. *Math. Program.* 127(1):203–244, 2011. arXiv:0811.1067.
- Joe. Majorization, entropy and paired comparisons. *Ann. Statist.* 16:915–925, 1988.
- Liang et al. ROPO. arXiv:2404.04102, 2024.
- Liu, Bai, Han, Weng, Xu, Cao, Wang, Cai. Length Desensitization in Direct Preference Optimization (LD-DPO). arXiv:2409.06411, 2024.
- Liu, Ma, Xing, Yu. Sparse Hodge Preference Optimization: Fine-Tuning Language Models toward Alignment beyond Transitive Preferences (SHPO). arXiv:2611.30135, 2026.
- Lu, Li, An, Zhao, He, Yin, Sun. Eliminating Biased Length Reliance of Direct Preference Optimization via Down-Sampled KL Divergence (SamPO). EMNLP 2024. arXiv:2406.10957.
- Meng et al. SimPO. arXiv:2405.14734, 2024.
- Mitchell. A note on DPO with noisy preferences & relationship to IPO (cDPO). Technical note, 2023. https://ericmitchell.ai/cdpo.pdf.
- Park, Rafailov, Ermon, Finn. Disentangling Length from Quality in Direct Preference Optimization (R-DPO). Findings of ACL 2024, 4998–5017. arXiv:2403.19159.
- Procaccia, Schiffer, Zhang. Clone-Robust AI Alignment. arXiv:2501.09254, 2025.
- Pukdee, Balcan, Ravikumar. What Does Preference Learning Recover from Pairwise Comparison Data? ICML 2026. arXiv:2602.10286.
- Rafailov et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290.
- Rajkumar, Agarwal. A statistical convergence perspective of algorithms for rank aggregation from pairwise data. ICML 2014, PMLR 32(1):118–126.
- Ren, Sutherland. Learning Dynamics of LLM Finetuning. arXiv:2407.10490, 2024.
- van Rooyen, Menon, Williamson. Learning with Symmetric Label Noise: The Importance of Being Unhinged. arXiv:1505.07634, 2015.
- Shi et al. Understanding the Performance Gap in Preference Learning: A Dichotomy of RLHF and DPO. arXiv:2505.19770, 2025.
- Shirali, Nasr-Esfahany, Alomar, Mirtaheri, Abebe, Procaccia. Direct Alignment with Heterogeneous Preferences. arXiv:2502.16320, 2025.
- Singhal, Goyal, Xu, Durrett. A Long Way to Go: Investigating Length Correlations in RLHF. arXiv:2310.03716, 2023.
- Siththaranjan, Laidlaw, Hadfield-Menell. Distributional Preference Learning: Understanding and Accounting for Hidden Context in RLHF. ICLR 2024. arXiv:2312.08358.
- Tang et al. Generalized Preference Optimization. arXiv:2402.05749, 2024.
- Wills, Li, Ying, Zhou. Statistical Learning Theory for Direct Preference Optimization. arXiv:2610.25856, 2026.
- Xiao et al. Theoretical Tensions in RLHF. arXiv:2506.12350, 2025.
- Xu, Seyfioglu, Bouyarmane. Margin Dynamics for Large Language Model Alignment. arXiv:2611.21766, 2026.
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
