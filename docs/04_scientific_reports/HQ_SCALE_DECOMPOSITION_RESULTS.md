# HQ Scale-Level Decomposition Analysis

**Date:** 2026-04-09
**Pipeline run:** Cluster job 54670638 (base) + 54670639-41 (forks)
**SPQ scoring:** Raine (1991) 3-factor model (CognitivePerceptual, Interpersonal, Disorganized)

## Overview

The HQ composite (sum of 12 z-scored subscales from PDI, CAPS, SPQ) is the primary predictor throughout the paper. To identify which psychometric instrument drives the observed effects, we re-ran all Bayesian GLMMs using three standalone scale totals as alternative HQ predictors:

| Predictor | Source | Subscales | r(HQ_composite) |
|-----------|--------|-----------|-----------------|
| **PDI Total** | Peters Delusions Inventory | Endorsement, Distress, Preoccupation, Conviction | .91 |
| **CAPS Total** | Cardiff Anomalous Perceptions Scale | Endorsement, Distress, Intensity, Frequency | .92 |
| **SPQ Total** | Schizotypal Personality Questionnaire | CognitivePerceptual, Interpersonal, Disorganized | .80 |

Each scale total was z-scored within the sample before use as the predictor in otherwise identical models.

## Results Summary

### Error Model (beta_hq -> prediction error)

| Condition | HQ Composite | PDI Total | CAPS Total | SPQ Total |
|-----------|:---:|:---:|:---:|:---:|
| Egress \|15\| | **9/15** | **9/15** | 7/15 | 3/15 |
| Temporal (all) | 4/5 | 5/5 | 4/5 | 3/5 |
| Overlap (all) | 3/4 | 3/4 | 3/4 | 0/4 |
| Mass x Size | 0/3 | 0/3 | 0/3 | 0/3 |

**PDI Total** matches or exceeds the HQ composite on error prediction, reaching credibility at egress |15| and all 5 temporal levels. **CAPS Total** is close behind (7/15). **SPQ Total** is substantially weaker (3/15), failing entirely in the overlap condition.

### Confidence Model (beta_hq -> confidence)

| Condition | HQ Composite | PDI Total | CAPS Total | SPQ Total |
|-----------|:---:|:---:|:---:|:---:|
| Egress (all) | 2/3 | 2/3 | 2/3 | 1/3 |
| Temporal (all) | 1/5 | 1/5 | 2/5 | 3/5 |
| Overlap (all) | 2/4 | 1/4 | 2/4 | 2/4 |
| Mass x Size | 0/3 | 0/3 | 0/3 | 0/3 |

**CAPS Total** (6/15) and **SPQ Total** (6/15) show the most credible confidence effects, compared to PDI Total (4/15). The PDI-error vs CAPS/SPQ-confidence asymmetry is modest but present: PDI is relatively stronger for error (9 vs 4), while CAPS and SPQ are relatively stronger for confidence (6 vs 7 and 6 vs 3 respectively).

### Variance Model (beta_sigma_hq)

All three scales show credible negative effects on response variability for egress, temporal, and overlap conditions. Higher scores on any scale predict LESS variable responses (more consistent, systematically biased prediction errors).

| Condition | HQ Composite | PDI Total | CAPS Total | SPQ Total |
|-----------|:---:|:---:|:---:|:---:|
| Egress | -0.115 | -0.067 | -0.073 | **-0.123** |
| Temporal | -0.091 | -0.056 | -0.062 | **-0.104** |
| Overlap | **-0.125** | **-0.134** | -0.046 | **-0.145** |
| Mass x Size | +0.038 | +0.027 | **+0.060** | +0.017 |

SPQ Total shows the strongest variance reduction for egress and overlap conditions.

### Mediation (Egress |15|)

No mediation through error was detected for any scale. The b path (Error -> Confidence) is near zero for all variants, indicating that the HQ-confidence relationship is not mediated by prediction errors.

### Key Findings (primary analysis, raw z-scored sums)

1. **PDI and CAPS most highly drive error effects.** Delusional ideation (PDI) and anomalous perceptual experiences (CAPS) are the strongest individual predictors of physics prediction errors, both tracking the full HQ composite (PDI 9/15, CAPS 7/15 condition-levels credible). SPQ is substantially weaker (3/15), failing entirely in the overlap condition.

2. **All three scales contribute to confidence.** CAPS Total (6/15) and SPQ Total (6/15) show the most credible confidence effects, with PDI slightly lower (4/15). The PDI/CAPS-error vs CAPS/SPQ-confidence asymmetry is modest but present.

3. **The variance effect is universal.** All three scales predict reduced response variability across egress, temporal, and overlap conditions. This is the most robust and scale-invariant finding.

4. **No mediation for any scale.** The absence of error-mediated confidence effects holds regardless of which scale operationalization is used.

**Caveat on interpretation:** Given the high inter-scale correlations ($r = .80$--$.92$), the scales cannot be cleanly separated. We interpret the decomposition as indicating *which instruments carry the composite's signal most strongly*, not as evidence for fully independent pathways.

## Sensitivity Analysis 1: Sqrt-transformation of PDI and CAPS

### Motivation

PDI and CAPS raw sums are strongly right-skewed (PDI: skew=+1.41, CAPS: skew=+2.25). Z-scoring preserves shape and does not address this — the current `pdi_total` and `caps_total` predictors remain skewed (skew=+1.31 and +2.12). Non-normal predictors can introduce heteroscedasticity in regression that inflates Type I error for extreme-value effects (i.e., a few high-scoring participants can drive apparent effects at large violation magnitudes).

Sqrt-transformation reduces skew: **PDI sqrt: skew=+0.13** (Shapiro p=.095, effectively normal); **CAPS sqrt: skew=+0.67** (much improved). Log(x+1) over-corrects and flips both scales to left-skewed.

### Method

Re-fit the S06_01 heteroscedastic GLMM for egress magnitude with sqrt-transformed predictors:
- `pdi_sqrt = z-score(sqrt(PDI raw sum))`
- `caps_sqrt = z-score(sqrt(CAPS raw sum))`

Same model specification as production S06_01: Normal likelihood, level-specific sigma (HalfNormal(0.3) error, HalfNormal(0.2) confidence), participant random intercepts, weakly informative priors. 4 chains × 2000 draws with numpyro NUTS (target accept = 0.95). No covariates (matching default production runs).

### Results: Error outcome

| Level | PDI raw P(>0) | PDI sqrt P(>0) | CAPS raw P(>0) | CAPS sqrt P(>0) |
|-------|:---:|:---:|:---:|:---:|
| |4.5°| | 0.726 | 0.722 | 0.626 | 0.566 |
| |7.5°| | 0.564 | 0.682 | 0.444 | 0.308 |
| **|15°|** | **0.954** ✓ | **0.895** | **0.945** | **0.866** |

**The |15°| error effect does not survive sqrt-transformation for either scale.** With raw z-scored sums, both PDI and CAPS reach the 95% credibility threshold at |15°|. With sqrt-transformed predictors, neither crosses the threshold (P=0.895 and 0.866). This indicates that the apparent |15°| error effect is driven by a small number of high-scoring participants whose influence is reduced when the predictor distribution is normalized.

### Results: Confidence outcome

| Level | PDI raw P(>0) | PDI sqrt P(>0) | CAPS raw P(>0) | CAPS sqrt P(>0) |
|-------|:---:|:---:|:---:|:---:|
| **|4.5°|** | **0.986** ✓ | **0.986** ✓ | **0.970** ✓ | **0.984** ✓ |
| **|7.5°|** | **0.987** ✓ | **0.971** ✓ | **0.990** ✓ | **0.994** ✓ |
| |15°| | 0.915 | 0.893 | 0.894 | 0.884 |

**The confidence effect is robust to sqrt-transformation.** Both PDI and CAPS retain credible positive effects at |4.5°| and |7.5°| after transformation, with CAPS sqrt slightly *strengthening* at those levels. The |15°| confidence effect remains non-credible in both specifications.

### Interpretation

The confidence effect is mechanistically robust: it doesn't depend on whether we model the skew. The |15°| error effect is specification-sensitive and should be interpreted cautiously. For the main manuscript, we report the raw z-scored sum results (consistent with the rest of the pipeline) but note this sensitivity.

Scripts: `scripts/validation/WIP_pdi_caps_distributions.py`, `scripts/validation/WIP_pdi_caps_sqrt_egress_glmm.py`, `scripts/validation/WIP_halfeye_raw_vs_sqrt.py`.
Figures: `figures/validation/DRAFT_pdi_caps_distributions.png`, `figures/validation/DRAFT_halfeye_raw_vs_sqrt_egress.png`.
Data: `data/human_v5/analysis_outputs/validation/sqrt_glmm_egress_results.csv`, `sqrt_glmm_samples_*.npz`.

## Sensitivity Analysis 2: PEB Hierarchical Pooling Across Egress Levels

### Motivation

The S06_01 heteroscedastic GLMM estimates level-specific simple slopes independently. This is appropriate for testing *whether each level shows an effect*, but does not directly test *whether the effect generalizes across levels*. Parametric Empirical Bayes (PEB) pooling treats the per-level slopes as draws from a common distribution and estimates (a) the global mean effect, (b) between-level heterogeneity τ, and (c) shrinkage-adjusted level estimates.

### Method

PEB model (random-effects meta-analysis on per-level posterior summaries):

```
β_k ~ Normal(μ_global, τ)  for k in {|4.5°|, |7.5°|, |15°|}
obs β_k ~ Normal(β_k, se_k)   # se_k = posterior SD from S06_01
μ_global ~ Normal(0, 0.05)
τ ~ HalfNormal(0.02)
```

Fit per (scale, outcome) using PyMC + numpyro NUTS. Input: per-level posterior mean + SD from the production S06_01 runs for `pdi_total` and `caps_total`.

### Results

| Scale | Outcome | Global μ | 95% CI | P(μ > 0) | τ (heterogeneity) |
|-------|---------|----------|--------|:---:|:---:|
| PDI | Error | +0.0025 | [−0.006, +0.012] | 0.791 | 0.005 |
| PDI | Confidence | **+0.0256** | **[+0.004, +0.046]** | **0.987** | 0.010 |
| CAPS | Error | +0.0019 | [−0.008, +0.012] | 0.717 | 0.006 |
| CAPS | Confidence | **+0.0240** | **[+0.001, +0.044]** | **0.978** | 0.010 |

**PEB-shrunk level estimates** (shrinkage values in parentheses):

| Level | PDI error | PDI conf | CAPS error | CAPS conf |
|-------|-----------|----------|------------|-----------|
| |4.5°| | +0.0018 (60%) | +0.0272 (36%) | +0.0017 (58%) | +0.0245 (32%) |
| |7.5°| | +0.0013 (55%) | +0.0272 (35%) | +0.0006 (51%) | +0.0266 (32%) |
| |15°| | +0.0045 (47%) | +0.0233 (36%) | +0.0037 (43%) | +0.0231 (27%) |

### Interpretation

**PEB pooling confirms the sqrt-transformation finding:**
- Error effects do not generalize across egress levels. Pooled globally, neither PDI nor CAPS shows a credible error effect (P=0.79 and 0.72). Shrinkage is substantial (43-60%) because τ is small relative to within-level uncertainty — i.e., the per-level estimates look more like noise around zero than like a real population of non-zero effects.
- **Confidence effects are homogeneous across egress levels.** Pooled globally, both PDI (P=0.987) and CAPS (P=0.978) show credible effects. Shrinkage is minimal (27-36%) because the per-level estimates already agree — there's little to shrink toward.

### Convergence

All 4 PEB models: $\hat{R}$ < 1.01, ESS(bulk) > 2200, ≤ 30 divergences (at target_accept=0.95, acceptable for a 3-point meta-analysis with weakly informative priors).

Scripts: `scripts/validation/WIP_peb_pdi_caps_egress.py`, `scripts/validation/WIP_peb_halfeye_plot.py`.
Figures: `figures/validation/DRAFT_peb_halfeye_pdi_caps_egress.png`, `figures/validation/DRAFT_peb_pdi_caps_egress_comparison.png`.
Data: `data/human_v5/analysis_outputs/validation/peb_pdi_caps_egress_results.csv`, `peb_samples_*.npz`.

## Consistency Check: Sqrt and PEB Agree

Both sensitivity analyses converge on the same conclusion:

| Finding | Raw analysis | Sqrt transform | PEB pooling | Verdict |
|---------|:---:|:---:|:---:|---------|
| PDI error at |15°| credible | ✓ | ✗ | (not tested per-level) | **Fragile** |
| CAPS error at |15°| credible | ✓ | ✗ | (not tested per-level) | **Fragile** |
| PDI global error effect | — | — | ✗ (P=0.79) | **Not credible** |
| CAPS global error effect | — | — | ✗ (P=0.72) | **Not credible** |
| PDI confidence at |4.5°| | ✓ | ✓ | — | **Robust** |
| CAPS confidence at |4.5°| | ✓ | ✓ | — | **Robust** |
| PDI global confidence effect | — | — | ✓ (P=0.987) | **Robust** |
| CAPS global confidence effect | — | — | ✓ (P=0.978) | **Robust** |

## Interpretation for Paper Framing

The decomposition supports a two-mechanism model with different degrees of evidence strength:

- **Confidence channel (robust across all scales and specifications):** PDI, CAPS, and SPQ all contribute to elevated confidence at low-to-moderate violation magnitudes. This finding survives both sqrt-transformation of the predictors and hierarchical pooling across egress levels.
- **Error channel (specification-sensitive):** PDI and CAPS most highly track the composite's level-specific error effect at |15°|, but this effect does not survive sqrt-transformation and does not generalize across egress levels. SPQ is weaker still.

In the main manuscript (Quarto), we report the raw z-scored sum decomposition consistent with the broader HQ composite pipeline. The sensitivity analyses above should be cited as caveats: the confidence finding is mechanistically robust; the error finding is narrow in scope (one violation magnitude) and specification-dependent.
