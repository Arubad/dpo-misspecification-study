# Tabular testbed: what DPO should do before any LLM run

Run on 2026-12-02 with `python -m src.run tabular` (CPU, about 10 minutes). The full numbers are in `results/tabular/tabular_report.json` and the figures are `T2_h1_calibration.png` and `T3_h2_dose_response.png` (results/ is git-ignored; the command regenerates them exactly). Code: `src/tabular/`.

**Setup.** P prompts with K = 4 fixed responses each. Each response has the LLM study's attributes: z(r*), the sentiment axis z(f), and a token length with SD of pairwise length differences ≈ 83 tokens. Labels come from the same annotator code as the LLM study, with β = 0.1 and reward_scale s = 2. Population losses are exact. Policies: tabular (a free logit per response), linear over features, and an MLP over features.

**What carries over to the LLM study and what does not.** The tabular policy can only choose among the fixed cached responses, so length saturates at the longest candidate instead of the 256-token cap. Everything about labels, projections and gradients is exact and transfers. Absolute win-rates do not.

## T1. The mixture and its BT twin give the same DPO gradient, for any policy

The DPO population gradient depends on the labels only through each response's **Borda score**, Σ_j P(i ≻ j). The per-prompt BT projection that defines ε preserves Borda scores exactly; that is its stationarity condition. So a mixture annotator and its BT twin (labels σ(r_proj,i − r_proj,j), same target, ε = 0) produce **the same expected gradient at every parameter value, for every model class**. This is Siththaranjan et al.'s Borda-count result in gradient form.

Measured at random parameters, with m = 0.5:

| | label-prob difference (max) | ε mixture / twin | gradient rel. diff, mixture vs twin | gradient rel. diff, mixture vs well-specified |
|---|---|---|---|---|
| λ = 1 | 0.17 | 0.0036 / 0 | tabular 1e-9, linear 5e-11, MLP 9e-11 | 0.45 / 0.45 / 0.76 |
| λ = 2 | 0.23 | 0.0108 / 0 | tabular 2e-9, linear 3e-11, MLP 7e-11 | 0.67 / 0.70 / 1.01 |

The η = 0.1 flip control has ε = 0.0035 in the same world, as far from BT as the λ = 1 mixture (HANDOFF.md B5).

**Consequence for H2.** ε, the part no BT model can fit, cannot affect population DPO. H2's stated mechanism ("DPO keeps pushing on pairs that no BT reward can explain") is wrong in expectation. Any win-rate loss under a mixture is target shift: the Borda/BT aggregate tilts toward the minority's axis.

## T4. The identity survives finite samples

SGD on sampled labels, 3 pairs per prompt (as in the LLM configs), 2,000 prompts, common random numbers, 12 seeds:

| | mixture − twin win-rate | well-specified − mixture win-rate |
|---|---|---|
| m = 0.2, linear | +0.0004 ± 0.0019 | 0.036 ± 0.005 |
| m = 0.2, MLP | −0.0004 ± 0.0050 | 0.026 ± 0.007 |
| m = 0.5, linear | −0.0001 ± 0.0023 | 0.086 ± 0.004 |
| m = 0.5, MLP | +0.0006 ± 0.0046 | 0.093 ± 0.011 |

(mean ± SD over seeds.) Up to 29% of pairs have label probabilities differing by more than 0.05 between the arms, and still no difference appears. **Prediction for the LLM BT-twin cells: mixture ≈ twin.** A significant difference there would be a genuinely new, finite-sample or parameter-sharing effect.

## T3. H2 dose-response at the optimum (tabular policy)

r* and f independent (ρ = 0), λ = 1:

| m | ε | win-rate loss | sentiment tilt coef_f / coef_r* | r* coefficient (relative) | margin IQR shrink |
|---|---|---|---|---|---|
| 0.1 | 0.0006 | 0.003 | 0.09 | 0.95 | +5% |
| 0.2 | 0.0015 | 0.012 | 0.17 | 0.91 | +7% |
| 0.35 | 0.0025 | 0.031 | 0.29 | 0.88 | +4% |
| 0.5 | 0.0031 | 0.055 | 0.41 | 0.86 | −3% |

With λ = 2 the loss at m = 0.5 is 0.095; with ρ(r*, f) = −0.3 it is 0.127. Across all six settings:
- loss is convex in m and convex in ε (loss(0.5)/loss(0.1) ≈ 16), so a "graceful then breaks" shape appears, but it is produced by the tilt, which grows linearly in m;
- every ε is below 0.013, so H2's "linear fit for ε ≤ 0.1" uses every level, as B5 predicted;
- **the pre-registered margin-compression criterion (> 30% IQR shrink at the largest ε) is not met in any setting**: the maximum is 28%, it is usually under 16%, and it turns negative at m = 0.5. Mixtures attenuate the r* coefficient by 14–32% but also add spread along f.

## T2. H1: implied γ is recovered early, so the calibration figure is feasible

The implied γ is s × (length coefficient / r* coefficient) from the within-prompt regression of the implicit reward:

| γ | P(label = longer) | implied γ at step 100 | at step 500 | at optimum |
|---|---|---|---|---|
| 0.005 | 0.54 | 0.0051 | 0.0051 | 0.0050 |
| 0.02 | 0.65 | 0.0197 | 0.0199 | 0.0200 |
| 0.05 | 0.79 | 0.0512 | 0.0505 | 0.0502 |
| 0.1 | 0.88 | 0.1008 | 0.0995 | 0.0994 |
| 0.3 | 0.96 | 0.263 | 0.274 | 0.277 |

The coefficient **ratio** is right long before convergence, as HANDOFF.md §6 conjectured, so `implied_gamma` (now computed by `evaluate_cell`) can test H1 quantitatively despite one epoch of LoRA. Length moves from 151 to 201 tokens by γ = 0.05 and saturates after; the informative γ range at this length spread is about 0.005–0.05, not the pre-registered 0.05–0.3.

## T5. Gopalan et al. Proposition 3 reproduced; AuxDPO repairs it

r* = [1, 2, 0], π ∝ [e^θ, e^−θ, 1], β = 1, pair counts (0,1) : (0,2) : (1,2) = 1 : 10 : 1.

| | θ | π | argmax | E_π[r*] |
|---|---|---|---|---|
| reference | 0 | [.33, .33, .33] | — | 1.00 |
| DPO | +0.40 | [.47, .21, .32] | response 0 (2nd best) | 0.90 |
| AuxDPO, exact null space | −0.50 (predicted −0.5) | [.19, .51, .31] | response 1 (best) | 1.20 |

DPO reverses the preference and lowers the best response's probability and the expected reward; AuxDPO recovers the predicted θ exactly. This validates the null-space construction the LLM implementation (`src/train/auxdpo.py`) approximates.

## T6. H3: almost all of a "policy-class gap" is expressivity, which no objective recovers

| | full capacity | best policy in the restricted class | DPO in class | AuxDPO in class | recovery of gap to full | share of gap that is expressivity |
|---|---|---|---|---|---|---|
| features [len, f, noise] | 0.863 | 0.586 | 0.579 | 0.586 | **2.5%** | 97% |
| features [noise, len] | 0.863 | 0.583 | 0.579 | 0.585 | 2.2% | 99% |

AuxDPO closes essentially all of the gap between DPO and the best policy the restricted class can represent, and that gap is tiny. The pre-registered H3 criterion asks for ≥ 50% of the gap **to full capacity**, which is mostly irreducible: AuxDPO changes *which* point in the class is chosen (a weighted least-squares instead of a reverse-KL projection), it does not add capacity. **As written, the policy-class half of H3 will almost surely be "refuted" for a reason the hypothesis did not intend.** Gopalan et al.'s effect is large only where DPO's projection is badly distorted, as with the imbalanced pair counts of T5.

Mixture cell: with a tabular policy the null space is only per-prompt constants, so AuxDPO is identical to DPO (recovery 0, exact). With a linear policy over [r*, f, len], recovery is 7%.

## T7. Power of the pre-registered H3 statistics

Monte Carlo at 300 eval prompts × 3 seeds, with a shared prompt effect, a 10-point true gap, and a seed effect on the logit of SD s_seed:

| s_seed | SD of mixture-recovery estimate when true recovery is 0 | P(estimate ≥ 0.2 \| true 0) | P(≥ 2 of 3 seeds ≥ 0.5 \| true recovery 0.6) |
|---|---|---|---|
| 0 | 0.33 | 0.24 | 0.68 |
| 0.1 | 0.47 | 0.25 | 0.65 |
| 0.2 | 2.2 | 0.34 | 0.59 |

Even if H3 were exactly true, it would come out "confirmed" less than half the time. Recovery ratios with a 10-point denominator are too noisy at this sample size. Options: more eval prompts (generation is the cost), more seeds, or the low-variance held-out metric `rank_acc_majority` (900 pairs, no generation) as the recovery numerator and denominator.

## What this means for the open decisions (HANDOFF.md §8)

1. **H2:** add the BT-twin cells. Their expected result is now known (mixture ≈ twin), which makes them a clean confirmation of the mechanism rather than a gamble. Report win-rate loss against the measured sentiment tilt (`implied_tilt_f`), not only against ε. Expect the margin-compression clause to fail.
2. **H3:** amend before E5 runs. (a) Make the policy-class denominator the recoverable gap, or construct a cell where DPO's projection is distorted (imbalanced pair coverage, as in T5), which is the regime AuxDPO targets. (b) Fix the power problem. The mixture half (recovery ≈ 0) is supported by T1 and T6: AuxDPO under a mixture fits the same Borda target.
3. **H1:** recalibrate γ to about 0.005–0.05 (confirm with the real cache report). Make implied γ vs true γ the headline H1 figure.
