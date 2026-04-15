# Script CLI Reference

**Version:** V5 Pipeline
**Last Updated:** 2026-02-14
**Task Status:** Script reorganization complete. All scripts moved from `scripts/data_pipeline/` and `scripts/analysis/` into `scripts/pipeline/` with new S##_## naming scheme.

This document provides CLI usage for all paper-producing analysis scripts.

---

## Summary Table

| Script | Stage | Has CLI | --help | --dry-run | Status | Priority |
|--------|-------|---------|--------|-----------|--------|----------|
| `S02_03_plot_hq_visualizations.py` | S02 | Yes | Yes | Yes | Complete | High |
| `S07_01_subcondition_boxplots.py` | S07 | Yes | Yes | No | Partial | Low |
| `S07_02_sublevel_regression_panels.py` | S07 | Yes | Yes | Yes | Complete | High |
| `S07_03_subcondition_statistics.py` | S07 | No | No | No | **TODO** | Medium |
| `S05_05_comprehensive_statistics.py` | S05 | No | No | No | **TODO** | Medium |
| `S09_01_learning_curves.py` | S09 | No | No | No | **TODO** | Medium |
| `S09_02_baseline_pre_post.py` | S09 | No | No | No | **TODO** | Low |
| `S05_04_subscale_analysis.py` | S05 | Yes | Yes | Yes | Complete | High |
| `S05_02_glmm_assumption_checks.py` | S05 | Yes | Yes | Yes | Complete | High |
| `S05_03_glmm_hq_outcome.py` | S05 | Yes | Yes | Yes | Complete | High |
| `S06_01_bayesian_glmm_hq_outcome.py` | S06 | Yes | Yes | Yes | Complete | High |
| `S06_02_bayesian_metacognition.py` | S06 | Yes | Yes | Yes | Complete | High |
| `S06_03_bayesian_bivariate.py` | S06 | Yes | Yes | Yes | Complete | High |
| `S06_04_bayesian_latent_class.py` | S06 | Yes | Yes | Yes | Complete | High |
| `S06_05_bayesian_combined_glmm.py` | S06 | Yes | Yes | Yes | Complete | High |
| `S06_06_bayesian_mediation_egress.py` | S06 | Yes | Yes | Yes | Complete | High |

---

## Pipeline Stages Overview

| Stage | Description | Scripts |
|-------|-------------|---------|
| S01 | Data Extraction & Cleaning | `S01_01`, `S01_02`, `S01_03`, `S01_04` |
| S02 | Quality Control & HQ Scoring | `S02_01`, `S02_02`, `S02_03` |
| S03 | Mouse Tracking & Behavioral Metrics | `S03_01` through `S03_09` |
| S04 | Trial Selection & Condition Analysis | `S04_01` through `S04_05` |
| S05 | Frequentist GLMM & HQ Analysis | `S05_02` through `S05_05` |
| S06 | Bayesian Models | `S06_01` through `S06_06` |
| S07 | Subcondition Analysis | `S07_01` through `S07_03` |
| S08 | Slow Trials & Mouse Trajectories | `S08_04` through `S08_06` |
| S09 | Learning Curves & Baseline | `S09_01`, `S09_02` |
| S10 | Statistics & Reporting | `S10_01`, `S10_03` (S10_02 archived) |

Pipeline runner: `scripts/pipeline/00_run_pipeline.py`

---

## Detailed Script Usage

### S02_03_plot_hq_visualizations.py

**Purpose:** Generate HQ-related visualizations (histograms, boxplots, radar plots).

**Output Directory:** `figures/v5/hallucinatory_quotient/`

**CLI Options:**
```bash
# Default (median split only, includes quartile radar by default)
python scripts/pipeline/S02_03_plot_hq_visualizations.py

# Include cluster radar plots (k=2 and k=3 clustering)
python scripts/pipeline/S02_03_plot_hq_visualizations.py --include-cluster

# Include quartile-based plots (boxplots, contributions)
python scripts/pipeline/S02_03_plot_hq_visualizations.py --include-quartile

# Include behavioral metric distributions and Q-Q plots
python scripts/pipeline/S02_03_plot_hq_visualizations.py --include-behavioral

# Include CSV summaries
python scripts/pipeline/S02_03_plot_hq_visualizations.py --include-csv

# Preview without saving
python scripts/pipeline/S02_03_plot_hq_visualizations.py --dry-run
```

**Default Outputs:**
- `01_scale_distributions_by_median_split.png`
- `02_hq_composite_distribution.png`
- `03_scale_boxplots_by_hq.png`
- `04_radar_by_quartile.png` (always included by default)

**Optional Outputs:**
- `03_radar_combined.png` (with `--include-cluster`)
- `05_subscale_boxplots_by_quartile.png` (with `--include-quartile`)
- `06_subscale_contributions.png` (with `--include-quartile`)
- `07_behavioral_distributions.png` (with `--include-behavioral`)
- `08_qq_normality_plots.png` (with `--include-behavioral`)
- `02_summary_median_split.csv` (with `--include-csv`)

---

### S07_01_subcondition_boxplots.py

**Purpose:** Generate HQ-grouped boxplots at each manipulation level.

**CLI Options:**
```bash
# Include k=3 clustering
python scripts/pipeline/S07_01_subcondition_boxplots.py --include-k3
```

**Output:** `figures/v5/by_subcondition/{subcondition}/{metric}/{scale}.png`

---

### S07_02_sublevel_regression_panels.py

**Purpose:** Generate publication-ready sublevel regression panels (HQ x performance by level).

**Output Directory:** `figures/v5/by_subcondition/{subcondition}/regressions/`

**CLI Options:**
```bash
# Default (normalized confidence 0-1)
python scripts/pipeline/S07_02_sublevel_regression_panels.py

# Use raw confidence (1-5) instead of normalized
python scripts/pipeline/S07_02_sublevel_regression_panels.py --no-normalize-confidence

# Combine +/- egress into magnitudes
python scripts/pipeline/S07_02_sublevel_regression_panels.py --combine-egress-magnitudes

# Preview without saving
python scripts/pipeline/S07_02_sublevel_regression_panels.py --dry-run
```

**Output Files:**
- `sublevel_regression_panel.png` (error + confidence 2-panel)
- `sublevel_rt_regression.png` (reaction time standalone)

**Subconditions Analyzed:**
- `egress/` (signed levels: -15, -7.5, -4.5, +4.5, +7.5, +15)
- `overlap/` (4 levels: 0.75, 0.90, 1.10, 1.25)
- `temporal/` (5 levels: 1-5 frames)
- `mass+size_ratio/` (3 categories: Light, Balanced, Heavy)

**Special Output:**
- `egress_crossover/regressions/combined_regression_panel.png` (egress+overlap vs egress+temporal)

---

### S07_03_subcondition_statistics.py

**Purpose:** Run HQ group comparisons at each level of each subcondition.

**Output Directory:** `figures/v5/by_subcondition/`

**Status:** **Needs CLI implementation**

**Current Usage:**
```bash
# Runs directly without arguments
python scripts/pipeline/S07_03_subcondition_statistics.py
```

**Output Files:**
- `statistical_summary.csv`
- `hq_comparisons_by_level.csv`

**HQ Variants Analyzed:**
- HQ (cluster_label)
- HQ-Median (median split)
- HQ-K2 (k-means k=2)
- HQ-K3 (k-means k=3)

---

### S05_01_hq_magnitude_trajectory.py

**Archived** to `scripts/pipeline/_archive/` (2026-02-12). Superseded by S05_03/S06_01 continuous HQ analysis.

---

### S05_05_comprehensive_statistics.py

**Purpose:** Run statistical tests and generate summary tables.

**Output Directories:**
- Data: `data/human_v5/analysis_outputs/`

**Status:** **Needs CLI implementation**

**Current Usage:**
```bash
# Runs directly without arguments
python scripts/pipeline/S05_05_comprehensive_statistics.py
```

**Tests Performed:**
1. HQ group comparisons (High vs Low HQ)
2. Scale correlations (CAPS, PDI, SPQ vs performance)
3. Condition effects (egress, overlap, temporal)
4. Interaction effects (HQ x Condition)

**Output Files:**
- Annotated figures with asterisks, brackets, p-values
- Statistical summary tables (CSV and markdown)
- Detailed test results (JSON)

---

### S09_01_learning_curves.py

**Purpose:** Analyze performance metrics across trial progression (learning curves).

**Output Directory:** `figures/v5/learning_curves/`

**Status:** **Needs CLI implementation**

**Current Usage:**
```bash
# Runs directly without arguments
python scripts/pipeline/S09_01_learning_curves.py
```

**Analysis Types:**
1. Overall learning curves (error, confidence, RT by trial bin)
2. Learning curves by HQ group
3. Pre-post baseline comparison
4. Learning by subcondition

**Trial Bins:** 10-trial blocks (0-9, 10-19, ...)

---

### S09_02_baseline_pre_post.py

**Purpose:** Compare baseline control trials before (pre) and after (post) exposure to physics violations.

**Output Directories:**
- Main: `figures/v5/by_subcondition/control_pre_post/`
- Appendix: `figures/v5/by_subcondition/control_pre_post/appendix/`

**Status:** **Needs CLI implementation**

**Current Usage:**
```bash
# Runs directly without arguments
python scripts/pipeline/S09_02_baseline_pre_post.py
```

**Baseline Trials:**
- **Pre:** `control_natural_physics_start` (paths 0-5, 6 trials/participant)
- **Post:** `control_natural_physics_end` (paths 70-73, 4 trials/participant)

**Output Files:**
- Main figures: absolute error, confidence
- Appendix figures: reaction time
- `pre_post_statistics.csv`

---

### S08_01_analyze_slow_trials.py

**Archived** to `scripts/pipeline/_archive/` (2026-02-12). Figures deleted.

---

### S05_04_subscale_analysis.py

**Purpose:** Subscale-level analysis: correlations (13 subscales x 15 conditions) and combined PCA.

**Output Directories:**
- Figures: `figures/v5/subscale_analysis/`
- Data: `data/human_v5/analysis_outputs/`

**CLI Options:**
```bash
# Full analysis (default)
python scripts/pipeline/S05_04_subscale_analysis.py

# Correlations only
python scripts/pipeline/S05_04_subscale_analysis.py --correlations

# PCA only
python scripts/pipeline/S05_04_subscale_analysis.py --pca

# Preview without saving
python scripts/pipeline/S05_04_subscale_analysis.py --dry-run
```

**Output Files:**
- `subscale_correlations_heatmap.png` (R-value matrix)
- `subscale_correlations_top_effects.png` (forest plot, top 20)
- `pca_scree.png` (variance explained)
- `pca_loadings_heatmap.png` (variable loadings)
- `pca_biplot.png` (PC1 vs PC2)
- `subscale_correlations_summary.csv`
- `pca_loadings.csv`

**Key Findings:**
- PDI_Preoccupation: 80% condition coverage (vs 47% for HQ composite)
- Temporal 3f: strongest effects (r up to +.39)
- SPQ_Negative: 0 significant correlations
- PC2: shared subscale-error variance

---

### S01_04_compute_trial_covariates.py

**Purpose:** Compute trial-level covariate columns for Bayesian GLMM nuisance regressors. Reads `human_data_filtered.csv` and `batch_data.npy`, writes covariate columns back to filtered CSV.

**Columns Computed:**
- `ball_B_speed` / `ball_B_speed_z`: Average pre-catch velocity of ball B (global z-score)
- `trial_number_z`: Within-participant z-scored trial number
- `lag1_error_z`: Previous trial's z-scored error (within participant)
- `lag1_confidence_z`: Previous trial's z-scored confidence (within participant)

**CLI Options:**
```bash
python scripts/pipeline/S01_04_compute_trial_covariates.py              # Compute and save
python scripts/pipeline/S01_04_compute_trial_covariates.py --dry-run    # Preview without saving
```

**Notes:**
- Idempotent: drops existing covariate columns before recomputing
- Lag columns produce ~121 NaN rows (first trial per participant)
- Must run before `S06_01 --covariates`

---

### S05_02_glmm_assumption_checks.py

**Purpose:** Heteroscedasticity diagnostics for GLMM models (Levene's test, variance ratios, residual plots).

**Output Directories:**
- Figures: `figures/v5/by_subcondition/{condition}/glmm_diagnostics/`
- Data: `data/human_v5/analysis_outputs/glmm_diagnostics/`

**CLI Options:**
```bash
# Run all conditions
python scripts/pipeline/S05_02_glmm_assumption_checks.py

# Run specific conditions
python scripts/pipeline/S05_02_glmm_assumption_checks.py --egress-mag    # Egress magnitude (|4.5|, |7.5|, |15|)
python scripts/pipeline/S05_02_glmm_assumption_checks.py --egress-signed # Egress signed (-15 to +15)
python scripts/pipeline/S05_02_glmm_assumption_checks.py --mass-size     # Mass+Size
python scripts/pipeline/S05_02_glmm_assumption_checks.py --temporal      # Temporal
python scripts/pipeline/S05_02_glmm_assumption_checks.py --overlap       # Overlap

# Preview mode
python scripts/pipeline/S05_02_glmm_assumption_checks.py --dry-run
```

**Output Files:**
- `variance_by_level.png` - SD by level with variance ratio
- `levene_bartlett.png` - Variance equality test results table
- `residual_qq.png` - Q-Q plots and residual vs fitted by level
- `error_distributions.png` - Violin plots and KDE overlays
- `zscore_comparison.png` - Pooled vs within-level z-scoring comparison
- `glmm_variance_diagnostics.csv` - Summary statistics

---

### S05_03_glmm_hq_outcome.py

**Purpose:** Combined GLMM: standard + weighted approaches for testing HQ x Level interaction on an outcome variable (error or confidence). Merged from former 12.2 (standard GLMM) and 12.4 (weighted approaches). Generalized with `--outcome` flag.

**Models:**
- **Standard:** `outcome_z ~ HQ_z * C(level) + (1 | participant)` (random intercept only)
- **Weighted:** Four heteroscedasticity-correction methods (inverse-variance weighting, separate GLMMs, WLS, robust SEs)

**Outcome Selection:**
- `--outcome error` (default): Predict error (z-scored directional error)
- `--outcome confidence`: Predict confidence (z-scored slider response)
- `--outcome both`: Run error then confidence sequentially

**Output Directories (error):**
- Figures: `figures/v5/by_subcondition/{condition}/glmm_hq_error/` (standard), `.../glmm_weighted/` (weighted)
- Data: `data/human_v5/analysis_outputs/glmm_hq_error/` (standard), `.../glmm_weighted/` (weighted)

**Output Directories (confidence):**
- Figures: `figures/v5/by_subcondition/{condition}/glmm_hq_confidence/` (standard), `.../glmm_weighted_confidence/` (weighted)
- Data: `data/human_v5/analysis_outputs/glmm_hq_confidence/` (standard), `.../glmm_weighted_confidence/` (weighted)

**CLI Options:**
```bash
# Outcome selection
python scripts/pipeline/S05_03_glmm_hq_outcome.py                              # Error (default)
python scripts/pipeline/S05_03_glmm_hq_outcome.py --outcome confidence         # Confidence
python scripts/pipeline/S05_03_glmm_hq_outcome.py --outcome both               # Both sequentially

# Standard GLMM
python scripts/pipeline/S05_03_glmm_hq_outcome.py --egress-mag
python scripts/pipeline/S05_03_glmm_hq_outcome.py --within-level               # Within-level z-scoring
python scripts/pipeline/S05_03_glmm_hq_outcome.py --both-methods               # Compare z-score methods

# Weighted GLMM approaches
python scripts/pipeline/S05_03_glmm_hq_outcome.py --weighted --all             # Weighted only
python scripts/pipeline/S05_03_glmm_hq_outcome.py --both-approaches            # Standard + weighted

# Combined
python scripts/pipeline/S05_03_glmm_hq_outcome.py --outcome confidence --weighted --egress-mag

# Preview mode
python scripts/pipeline/S05_03_glmm_hq_outcome.py --dry-run
```

**Output Files (standard):**
- `hq_level_interaction.png` - HQ x Level interaction visualization
- `method_comparison.png` - Comparison of z-score methods (with --both-methods)
- `glmm_{condition}.csv` - Model coefficients
- `glmm_simple_slopes_{condition}.csv` - Simple slopes at each level

**Output Files (weighted):**
- `method_comparison.png` - Forest plot comparing 4 methods
- `individual_regression_{condition}.csv` - Baseline individual regressions
- `weighted_participant_means_{condition}.csv` - Weighted participant means
- `separate_glmm_{condition}.csv` - Separate GLMM per level
- `wls_aggregated_{condition}.csv` - WLS aggregated results
- `ols_robust_hc3_{condition}.csv` - OLS with robust SEs

---

### S06_01_bayesian_glmm_hq_outcome.py

**Purpose:** Bayesian GLMM predicting outcomes (error or confidence) from HQ, with level-specific or HQ-dependent residual variance. Includes cross-condition forest plot (absorbed from former 12.8). Consolidates former 12.5, 12.6, 12.10 (HQ-dependent variance), and 12.8 (forest plot).

**Output Directories:**
- Figures: `figures/v5/by_subcondition/{condition}/bayesian_glmm/magnitude/` (egress) or `figures/v5/by_subcondition/{condition}/bayesian_glmm/` (others)
- Data: `data/human_v5/analysis_outputs/bayesian_glmm/`

**CLI Options:**
```bash
# Outcome selection
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --outcome error        # HQ -> Error mean (default)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --outcome confidence   # HQ -> Confidence mean
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --outcome both         # Run both sequentially

# Variance modeling
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --hq-variance          # Also model HQ-dependent variance

# Likelihood options
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --beta-likelihood      # Use Beta regression for confidence

# Condition selection
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --egress-mag           # Egress magnitude (default)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --temporal             # Temporal only
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --overlap              # Overlap only
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --mass-size            # Mass+Size only
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --egress-temporal      # Crossover: egress+temporal
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --egress-overlap       # Crossover: egress+overlap
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --all                  # All conditions

# Forest plot (auto-generated with --outcome both --all, or explicitly)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --forest-plot           # Generate cross-condition forest plot

# Prior sensitivity
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --wide-priors          # Double all prior SDs (sensitivity check)

# Trial-level covariates (requires S01_04 first)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --covariates           # Add ball speed, trial order, lag as main effects

# Additional options
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --regression-panels    # Add OLS-style regression panels
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --samples 4000         # More samples (default: 2000)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --tune 2000            # More tuning (default: 1000)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --chains 4             # MCMC chains (default: 4)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --dry-run              # Preview mode
```

**Output Files:**
- `bayesian_summary.png` - Posterior summary table + diagnostics
- `hq_error_scatter.png` / `hq_confidence_scatter.png` - HQ vs outcome pooled across levels
- `hq_error_scatter_by_level.png` - HQ vs outcome faceted by level
- `hq_effect_forest_plot.png` - Forest plot of HQ effect at each level
- `trace_plot.png` - MCMC trace plots for convergence diagnostics
- `posterior_predictive.png` - Posterior predictive checks
- `posterior_sigma_by_level.png` - Level-specific residual variance
- `method_comparison_summary.png` - OLS vs GLMM vs Bayesian comparison
- `frequentist_vs_bayesian.png` - Frequentist vs Bayesian estimates comparison
- `bayesian_regression_panel.png` - Regression panel with Bayesian CIs (with --regression-panels)
- `hq_variance_posterior.png` - Posterior of beta_sigma_hq (with --hq-variance)
- `hq_variance_sigma_by_hq.png` - Predicted sigma vs HQ (with --hq-variance)
- `bayesian_all_conditions_summary.csv` - Cross-condition summary table
- `bayesian_posterior_summary_{condition}.csv` - Per-condition posterior summary
- `bayesian_diagnostics_{condition}.csv` - Convergence diagnostics (R-hat, ESS)
- `bayesian_sigma_by_level_{condition}.csv` - Level-specific variance estimates
- `bayesian_simple_slopes_{condition}.csv` - Simple slopes with credible intervals
- `bayesian_covariates_{condition}.csv` - Covariate coefficient posteriors (with --covariates)
- `bayesian_forest_plot_all_analyses.png` - Cross-condition 3-panel forest plot (with --forest-plot or --outcome both --all)

**Prior Specifications (error outcome):**
- `sigma ~ HalfNormal(0.3)` - Level-specific residual SD (accommodates empirical range 0.05-0.16)
- `tau ~ HalfNormal(0.3)` - Random intercept SD
- `beta_hq ~ Normal(0, 0.2)` - HQ slope prior
- With `--wide-priors`: all SDs doubled (sensitivity analysis)

**Runtime:** ~5-10 min per condition, ~30-60 min for --all

---

### S06_02_bayesian_metacognition.py

**Purpose:** Bayesian models of metacognitive calibration: Error x HQ -> Confidence. Consolidates former 12.7 (per-level Error x HQ -> Confidence) and 12.9 (hierarchical cross-level metacognition) into a single script with mode selection.

**Output Directories:**
- Figures: `figures/v5/by_subcondition/{condition}/bayesian_glmm/magnitude/` (egress) or `figures/v5/by_subcondition/{condition}/bayesian_glmm/` (others)
- Data: `data/human_v5/analysis_outputs/bayesian_glmm/`

**CLI Options:**
```bash
# Model type selection
python scripts/pipeline/S06_02_bayesian_metacognition.py --per-level              # Separate model per level
python scripts/pipeline/S06_02_bayesian_metacognition.py --hierarchical           # Single model with partial pooling (default)

# Condition selection
python scripts/pipeline/S06_02_bayesian_metacognition.py --egress-mag             # Egress magnitude (default)
python scripts/pipeline/S06_02_bayesian_metacognition.py --temporal               # Temporal only
python scripts/pipeline/S06_02_bayesian_metacognition.py --overlap                # Overlap only
python scripts/pipeline/S06_02_bayesian_metacognition.py --mass-size              # Mass+Size only
python scripts/pipeline/S06_02_bayesian_metacognition.py --egress-temporal        # Crossover: egress+temporal
python scripts/pipeline/S06_02_bayesian_metacognition.py --egress-overlap         # Crossover: egress+overlap
python scripts/pipeline/S06_02_bayesian_metacognition.py --all                    # All conditions

# Additional options
python scripts/pipeline/S06_02_bayesian_metacognition.py --regression-panels      # Add OLS-style regression panels
python scripts/pipeline/S06_02_bayesian_metacognition.py --samples 4000           # More samples (default: 2000)
python scripts/pipeline/S06_02_bayesian_metacognition.py --tune 2000              # More tuning (default: 1000)
python scripts/pipeline/S06_02_bayesian_metacognition.py --chains 4               # MCMC chains (default: 4)
python scripts/pipeline/S06_02_bayesian_metacognition.py --dry-run                # Preview mode
```

**Output Files (per-level mode):**
- `bayesian_metacog_summary.png` - Forest plot of Error x HQ interaction across all levels
- `bayesian_metacog_regression_panel.png` - Per-level regression panels (with --regression-panels)
- `trace_plot.png` - MCMC trace plots for convergence diagnostics
- `bayesian_metacog_summary_{condition}.csv` - Per-level interaction summary
- `bayesian_diagnostics_{condition}.csv` - Convergence diagnostics (R-hat, ESS)

**Output Files (hierarchical mode):**
- `hierarchical_metacog_forest.png` - Forest plot comparing per-level vs hierarchical estimates
- `hierarchical_metacog_shrinkage.png` - Shrinkage plot showing movement toward global mean
- `hierarchical_metacog_trace.png` - MCMC trace plots for convergence diagnostics
- `hierarchical_metacog_summary_{condition}.csv` - Posterior summary with shrinkage statistics
- `hierarchical_metacog_diagnostics_{condition}.csv` - Convergence diagnostics (R-hat, ESS)

**Runtime:** ~5-10 min per condition, ~30-60 min for --all

---

### S06_03_bayesian_bivariate.py

**Purpose:** Joint MvNormal model estimating residual error-confidence correlation (rho). Per-level models matching S06_02 per-level structure. Negative rho indicates good metacognition (high error -> low confidence).

**Output Directories:**
- Figures: `figures/v5/by_subcondition/{condition}/bayesian_glmm/bivariate/`
- Data: `data/human_v5/analysis_outputs/bayesian_glmm/`

**CLI Options:**
```bash
# Run specific conditions
python scripts/pipeline/S06_03_bayesian_bivariate.py                    # Default: egress_magnitude
python scripts/pipeline/S06_03_bayesian_bivariate.py --temporal        # Temporal only
python scripts/pipeline/S06_03_bayesian_bivariate.py --overlap         # Overlap only
python scripts/pipeline/S06_03_bayesian_bivariate.py --mass-size       # Mass+Size only

# Run all 4 main conditions
python scripts/pipeline/S06_03_bayesian_bivariate.py --all             # All conditions (~3-4 hours)

# Additional options
python scripts/pipeline/S06_03_bayesian_bivariate.py --samples 4000    # More samples (default: 2000)
python scripts/pipeline/S06_03_bayesian_bivariate.py --tune 2000       # More tuning (default: 1000)
python scripts/pipeline/S06_03_bayesian_bivariate.py --chains 4        # MCMC chains (default: 4)
python scripts/pipeline/S06_03_bayesian_bivariate.py --dry-run         # Preview mode
```

**Output Files:**
- `bivariate_correlation_forest.png` - Forest plot of rho across all levels
- `bivariate_scatter.png` - Error vs confidence with Bayesian regression line
- `bivariate_trace.png` - MCMC trace plots for convergence diagnostics
- `bivariate_summary_{condition}.csv` - Per-level rho estimates with credible intervals
- `bivariate_diagnostics_{condition}.csv` - Convergence diagnostics (R-hat, ESS)

**Runtime:** ~45-60 min per condition (15 per-level MvNormal models), ~3-4 hours for --all

---

### S06_04_bayesian_latent_class.py

**Purpose:** Bayesian latent class mixture models for identifying discrete subgroups. Consolidates former 12.12 (error-confidence classes), 12.15 (HQ-error classes), and 12.16 (HQ-confidence classes) into a single script with model type selection.

**Output Directories:**
- Figures: `figures/v5/by_subcondition/{condition}/bayesian_glmm/latent_class/`
- Data: `data/human_v5/analysis_outputs/bayesian_glmm/`

**CLI Options:**
```bash
# Model type selection
python scripts/pipeline/S06_04_bayesian_latent_class.py --model-type error-confidence   # Classes by error->confidence slope (default)
python scripts/pipeline/S06_04_bayesian_latent_class.py --model-type hq-error           # Classes by HQ->error slope
python scripts/pipeline/S06_04_bayesian_latent_class.py --model-type hq-confidence      # Classes by HQ->confidence slope

# Condition selection
python scripts/pipeline/S06_04_bayesian_latent_class.py --egress-mag                    # Egress magnitude (default)
python scripts/pipeline/S06_04_bayesian_latent_class.py --temporal                      # Temporal only
python scripts/pipeline/S06_04_bayesian_latent_class.py --overlap                       # Overlap only
python scripts/pipeline/S06_04_bayesian_latent_class.py --all                           # All conditions

# Additional options
python scripts/pipeline/S06_04_bayesian_latent_class.py --max-classes 5                 # Test up to K=5 (default: K=4)
python scripts/pipeline/S06_04_bayesian_latent_class.py --samples 4000                  # More samples (default: 2000)
python scripts/pipeline/S06_04_bayesian_latent_class.py --tune 2000                     # More tuning (default: 1500)
python scripts/pipeline/S06_04_bayesian_latent_class.py --chains 4                      # MCMC chains (default: 4)
python scripts/pipeline/S06_04_bayesian_latent_class.py --dry-run                       # Preview mode
```

**Output Files:**
- `latent_class_model_comparison.png` - WAIC comparison across K values
- `latent_class_scatter.png` - Outcome vs predictor colored by class assignment
- `latent_class_hq_distribution.png` - HQ distribution by class membership
- `latent_class_subscale_profile.png` - Subscale means by class (identifies which traits predict class)
- `bayesian_latent_class_{model_type}_{condition}_K{k}_summary.csv` - Class-specific slope estimates
- `bayesian_latent_class_{model_type}_{condition}_model_comparison.csv` - WAIC values
- `bayesian_latent_class_{model_type}_{condition}_K{k}_membership.csv` - Participant assignments

**Runtime:** ~15-20 min per condition (multiple models), ~30-45 min for --all

---

### S06_05_bayesian_combined_glmm.py

**Purpose:** Combined hierarchical Bayesian GLMM that pools condition-level HQ slopes across conditions via partial pooling (shrinkage). Answers: (1) Is there an overall HQ effect on physics performance? (2) How heterogeneous is the HQ effect across conditions? (3) Is the HQ effect stronger for error vs confidence?

**Model Groups:**
- **Deviating** (10 condition-levels): egress_magnitude (3), mass_size (3), egress_temporal (2), egress_overlap (2) — uses `error_raw_directional`
- **Non-deviating** (9 condition-levels): temporal (5), overlap (4) — uses `abs_error_raw_directional`

**Output Directories:**
- Figures: `figures/v5/bayesian_summary/`
- Data: `data/human_v5/analysis_outputs/bayesian_glmm/`

**CLI Usage:**
```bash
# Quick test
python scripts/pipeline/S06_05_bayesian_combined_glmm.py --group deviating --outcome error --samples 500 --chains 2 --dry-run

# Single group/outcome
python scripts/pipeline/S06_05_bayesian_combined_glmm.py --group deviating --outcome error

# Full run (both groups, both outcomes, with comparison)
python scripts/pipeline/S06_05_bayesian_combined_glmm.py --outcome both --compare

# With covariates and sensitivity analysis
python scripts/pipeline/S06_05_bayesian_combined_glmm.py --outcome both --compare --covariates
python scripts/pipeline/S06_05_bayesian_combined_glmm.py --wide-priors --outcome both

# Sampler options
python scripts/pipeline/S06_05_bayesian_combined_glmm.py --nuts-sampler numpyro --samples 4000
```

**CLI Flags:**
| Flag | Description |
|------|-------------|
| `--group {deviating,non_deviating,both}` | Model group (default: both) |
| `--outcome {error,confidence,both}` | Outcome (default: both) |
| `--compare` | Error vs confidence comparison per group |
| `--covariates` | Include trial-level covariates (ball speed, trial order, lag) |
| `--wide-priors` | Double all prior SDs for sensitivity analysis |
| `--samples N` | Posterior draws (default: 2000) |
| `--tune N` | Warmup iterations (default: 2000) |
| `--chains N` | MCMC chains (default: 4) |
| `--nuts-sampler {pymc,numpyro,blackjax}` | Sampler backend |
| `--dry-run` | Preview mode |

**Figure Outputs:**
| File | Description |
|------|-------------|
| `bayesian_combined_shrinkage_{group}_{outcome}.png` | Forest: unshrunken vs shrunk with connecting lines |
| `bayesian_combined_global_posterior_{group}.png` | 2-panel: mu_global density (error vs confidence) + tau density |
| `bayesian_combined_comparison_{group}.png` | Difference density (error - confidence) with CI |

**CSV Outputs:**
| File | Description |
|------|-------------|
| `bayesian_combined_{group}_{outcome}_global.csv` | mu_global posterior summary |
| `bayesian_combined_{group}_{outcome}_heterogeneity.csv` | tau_theta, I² |
| `bayesian_combined_{group}_{outcome}_shrunk_slopes.csv` | Per-cl theta with unshrunken comparison |
| `bayesian_combined_{group}_{outcome}_condition_means.csv` | Per-condition average |
| `bayesian_combined_{group}_{outcome}_diagnostics.csv` | MCMC diagnostics |
| `bayesian_combined_{group}_comparison.csv` | delta posterior (error vs confidence) |

**Runtime:** ~20-40 min per group+outcome, ~2-3 hours for full run (both groups, both outcomes, comparison)

**Dependencies:** Requires S06_01 to have been run first (for unshrunken simple slopes CSVs used in shrinkage comparison).

---

### S06_06_bayesian_mediation_egress.py

**Purpose:** Bayesian 1-1-1 mediation analysis testing whether error mediates the HQ→confidence link at each egress magnitude level. Fits separate mediation models per level (|4.5|, |7.5|, |15|).

**Model:**
- **Path a:** HQ → Error (error_z ~ a0 + a_hq × HQ_z + random intercept)
- **Path b + c':** Error + HQ → Confidence (conf_norm ~ b0 + b_error × error_z + c' × HQ_z + random intercept)
- **Indirect effect:** a_hq × b_error (mediated pathway)
- **Direct effect:** c' (HQ→confidence bypassing error)

**Output Directories:**
- Figures: `figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/`
- Data: `data/human_v5/analysis_outputs/bayesian_glmm/`

**CLI Options:**
```bash
# Default run
python scripts/pipeline/S06_06_bayesian_mediation_egress.py

# Custom sampling
python scripts/pipeline/S06_06_bayesian_mediation_egress.py --samples 2000 --chains 4 --tune 1500

# Preview mode
python scripts/pipeline/S06_06_bayesian_mediation_egress.py --dry-run
```

**CLI Flags:**
| Flag | Description |
|------|-------------|
| `--samples N` | Posterior draws per chain (default: 1000) |
| `--tune N` | Warmup iterations (default: 1000) |
| `--chains N` | MCMC chains (default: 4) |
| `--dry-run` | Preview output paths without running models |

**Output Files:**
| File | Description |
|------|-------------|
| `mediation_path_diagram.png` | 3-panel path diagram with coefficients on arrows (one per level) |
| `mediation_forest.png` | Forest plot: indirect vs direct effects across levels |
| `bayesian_mediation_egress_magnitude.csv` | Per-level mediation results (a, b, c', indirect, total, prop_mediated) |

**Runtime:** ~5-10 min (3 levels × 2 equations each)

---

## Reorganization Notes (2026-02-10)

**Full reorganization:** All scripts moved from `scripts/data_pipeline/` and `scripts/analysis/` into `scripts/pipeline/` with new S##_## naming scheme organized by analysis stage:

| Stage | Old Location | New Prefix |
|-------|-------------|------------|
| S01 Data Extraction & Cleaning | `scripts/data_pipeline/01_*, 02_*, 03_*` | `S01_01` through `S01_03` |
| S02 Quality Control & HQ Scoring | `scripts/data_pipeline/01.4_*`, `scripts/analysis/04.5_*`, `scripts/analysis/01.7_*` | `S02_01` through `S02_03` |
| S03 Mouse Tracking & Behavioral Metrics | `scripts/analysis/02.2_*` through `02.12_*`, `scripts/data_pipeline/02.3_*` | `S03_01` through `S03_09` |
| S04 Trial Selection & Condition Analysis | `scripts/analysis/03_*`, `04.1_*`, `04.2_*`, `04.4_*`, `04.6_*` | `S04_01` through `S04_05` |
| S05 Frequentist GLMM & HQ Analysis | `scripts/analysis/13_*`, `12.1_*`, `12.2_*`, `14_*`, `05_*` | `S05_02` through `S05_05` (S05_01 archived) |
| S06 Bayesian Models | `scripts/analysis/12.5_*`, `12.6_*`, `12.7_*`, `12.9_*` | `S06_01` through `S06_05` |
| S07 Subcondition Analysis | `scripts/analysis/02_subcondition_*`, `02_sublevel_*` | `S07_01` through `S07_03` |
| S08 Slow Trials & Mouse Trajectories | `scripts/analysis/08_*`, `08b_*`, `08c_*`, `08d_*` | `S08_04` through `S08_06` (S08_01-03 archived) |
| S09 Learning Curves & Baseline | `scripts/analysis/10_*`, `09_*` | `S09_01`, `S09_02` |
| S10 Statistics & Reporting | `scripts/analysis/06_*`, `07_*`, `15_*` | `S10_01`, `S10_03` (S10_02 archived 2026-02-14) |

Pipeline runner: `scripts/data_pipeline/00_run_full_pipeline_v5.py` -> `scripts/pipeline/00_run_pipeline.py`

**Previous consolidation (2026-02-08):** Bayesian scripts consolidated from 16 to 6 active scripts:
- **S05_03 (was 12.2)**: Merged standard GLMM + weighted approaches (absorbed former 12.4)
- **S06_01 (was 12.5)**: Added forest plot utility (absorbed former 12.8), fixed priors, added `--wide-priors`
- **Archived**: 12.3, 12.4, 12.8, 12.10 (in `scripts/archive/`)

**Final active Bayesian inventory (6 scripts):** S06_01 (HQ->outcome), S06_02 (metacognition), S06_03 (bivariate), S06_04 (latent class), S06_05 (combined hierarchical), S06_06 (mediation)

---

## Common Patterns

### Standard CLI Arguments

Most scripts that have CLI support use these conventions:

- `--help`: Show usage help
- `--dry-run`: Preview output paths without generating files
- `--include-k3`: Include k=3 clustering (exploratory, small n)
- `--verbose`: Enable verbose output (usually default)

### Bayesian GLMM CLI Patterns (Scripts S06_01, S06_02, S06_03, S06_04, S06_05)

The active Bayesian scripts share common CLI patterns:

**Condition Selection:**
- `--egress-mag`: Egress magnitude (|4.5|, |7.5|, |15|)
- `--temporal`: Temporal (1-5 frames)
- `--overlap`: Overlap (0.75, 0.90, 1.10, 1.25)
- `--mass-size`: Mass+Size (Light, Balanced, Heavy)
- `--egress-temporal`: Crossover egress+temporal
- `--egress-overlap`: Crossover egress+overlap
- `--all`: Run all 6 conditions sequentially

**MCMC Sampling Parameters:**
- `--samples N`: Posterior samples per chain (default: 2000)
- `--tune N`: Tuning iterations (default: 1000)
- `--chains N`: Number of MCMC chains (default: 4)

**Output Options:**
- `--regression-panels`: Generate OLS-style regression panels with Bayesian credible intervals
- `--dry-run`: Preview output paths without running models

**Runtime Estimates:**
- Single condition: ~5-10 minutes
- All 6 conditions (--all): ~30-60 minutes
- More samples (--samples 4000): 2x runtime

**Example Usage:**
```bash
# Quick run (default settings)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --temporal

# High-quality run (more samples)
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py --all --samples 4000

# With regression panels
python scripts/pipeline/S06_02_bayesian_metacognition.py --all --regression-panels

# Preview mode
python scripts/pipeline/S06_03_bayesian_bivariate.py --all --dry-run
```

### Typical Invocation

```bash
# Change to project root
cd C:\Users\aman0087\Documents\Github\physics_dev

# Run with default conda environment
C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/pipeline/{script}.py
```

### Output Path Discovery

For scripts with `--dry-run`:
```bash
python scripts/pipeline/{script}.py --dry-run
```

This shows all output paths without generating files.

---

## Scripts That Need CLI

The following scripts need CLI support added:

1. `S07_03_subcondition_statistics.py` - Statistical summaries
2. `S05_05_comprehensive_statistics.py` - Comprehensive statistics
3. `S09_01_learning_curves.py` - Learning curves
4. `S09_02_baseline_pre_post.py` - Pre/post baseline comparison

**Recommended CLI additions:**
- `--help`: Show usage
- `--dry-run`: Preview output paths
- `--verbose`: Control verbosity (optional)

---

## Implementation Pattern for Future Work

### Minimal CLI Template

For scripts that currently lack CLI, follow this pattern:

```python
import argparse

# ... existing imports ...

# Replace global print("===...") with conditional in main()

def main(dry_run=False, verbose=True):
    """Main analysis pipeline."""
    if dry_run:
        print("=" * 80)
        print("DRY RUN MODE - Preview output paths")
        print("=" * 80)
        print(f"Output directory: {OUTPUT_DIR}")
        print("\nWould generate:")
        print(f"  - {OUTPUT_DIR / 'output_file.png'}")
        return

    if verbose:
        print("\n" + "=" * 80)
        print("SCRIPT NAME")
        print("=" * 80)
        print(f"Output directory: {OUTPUT_DIR}\n")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ... existing analysis code with verbose guards ...

    if verbose:
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE")
        print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Script description',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run analysis
    python scripts/pipeline/script_name.py

    # Preview output paths
    python scripts/pipeline/script_name.py --dry-run

Output directory: figures/v5/output_dir/
"""
    )
    parser.add_argument('--dry-run', action='store_true',
                        help='Preview output paths without generating files')

    args = parser.parse_args()
    main(dry_run=args.dry_run)
```

### Key Changes Required

1. **Add argparse import** at top
2. **Wrap main execution** in `main()` function with `dry_run` and `verbose` parameters
3. **Add conditional prints**: Guard all `print()` statements with `if verbose:`
4. **Add dry-run mode**: Preview output paths without executing
5. **Add argparse block**: At bottom with `if __name__ == '__main__':`
6. **Test both modes**:
   - `python script.py --help` (shows usage)
   - `python script.py --dry-run` (shows output paths)
   - `python script.py` (runs normally)

---

## Related Documentation

- **Figure Output Mapping:** `docs/02_pipeline_guide/FIGURE_OUTPUT_MAPPING.md` - Exact file paths for all outputs
- **Pipeline Architecture:** `docs/02_pipeline_guide/DATA_PIPELINE_ARCHITECTURE.md` - Pipeline architecture, data flow
- **CLAUDE.md:** Project-specific instructions for script usage

---

**Last audit:** 2026-02-14
**Audited by:** Claude Code (full script reorganization to S##_## naming scheme)
