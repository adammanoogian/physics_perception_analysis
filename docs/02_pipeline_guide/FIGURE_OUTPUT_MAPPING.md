# Figure Output Mapping

**Last Updated:** 2026-02-14

This document maps each script to its exact output files and directories.

---

## Stage 01: Data/QC Scripts

### S01_03_apply_quality_filters.py
**Data Output:** `data/human_v5/`
| File | Description |
|------|-------------|
| `human_data_cleaned.csv` | Filtered data (updated in place) |
| `human_data_cleaned_backup.csv` | Backup before filtering |
| `quality_filter_log.csv` | Filter exclusion log |

**Data Output:** `data/human_v5/analysis_outputs/`
| File | Description |
|------|-------------|
| `participant_quality_metrics.csv` | Participant-level quality metrics and QC flags |

### S02_03_plot_hq_visualizations.py
**Output Directory:** `figures/v5/hallucinatory_quotient/`

**Default Outputs (median split):**
| File | Description |
|------|-------------|
| `01_scale_distributions_by_median_split.png` | Scale histograms by HQ median split |
| `02_hq_composite_distribution.png` | HQ composite score distribution |
| `03_scale_boxplots_by_hq.png` | Scale boxplots by HQ group |

**Optional Outputs (--include-cluster):**
| File | Description |
|------|-------------|
| `03_radar_combined.png` | Combined radar visualization |

**Optional Outputs (--include-csv):**
| File | Description |
|------|-------------|
| `02_summary_median_split.csv` | Summary statistics by HQ group |

**CLI Usage:**
```bash
python S02_03_plot_hq_visualizations.py                    # Default (median split only)
python S02_03_plot_hq_visualizations.py --include-cluster  # Add radar plots
python S02_03_plot_hq_visualizations.py --include-csv      # Add CSV summaries
python S02_03_plot_hq_visualizations.py --dry-run          # Preview without saving
```

---

## Stage 02: Mouse Tracking Scripts

### S03_01_extract_mouse_trajectories.py
**Output Directory:** `validation/outputs/data/`
| File | Description |
|------|-------------|
| `prediction_trajectories_summary.csv` | Summary of extracted trajectories |
| `prediction_trajectories.npy` | Raw trajectory data (numpy) |

### 02.4b_regression_analysis.py
**Output Directory:** `validation/outputs/statistics/`
| File | Description |
|------|-------------|
| `transformations_applied.csv` | Applied data transformations |
| `vif_analysis.csv` | Variance inflation factor analysis |
| `aic_selection_path_{dv}.csv` | AIC model selection paths |
| `regression_coefficients_{dv}.csv` | Regression coefficients |

### S03_03_pca_analysis.py
**Output Directory:** `validation/outputs/statistics/`
| File | Description |
|------|-------------|
| `pca_loadings.csv` | PCA loadings matrix |
| `pca_variance_explained.csv` | Variance explained by components |
| `mouse_metrics_with_pcs.csv` | Metrics with PC scores merged |
| `pca_performance_correlations.csv` | PC-performance correlations |

### S03_04_pc_regression.py
**Output Directory:** `validation/outputs/statistics/`
| File | Description |
|------|-------------|
| `pc_selection_path_{dv}.csv` | PC selection paths |
| `pc_regression_coefficients_{dv}.csv` | PC regression coefficients |
| `pc_model_comparison_{dv}.csv` | Model comparison results |
| `pc_regression_summary.csv` | Overall regression summary |

### S03_07_plot_mouse_metrics.py
**Output Directory:** `figures/v5/mouse_metrics/`
| File | Description |
|------|-------------|
| `correlation_matrix.png` | Mouse metric correlation matrix |
| `speed_profiles.png` | Speed profile visualizations |
| `decision_style/*.png` | Decision style cluster plots |
| `scale_regressions/scale_regressions_{scale}.png` | Scale regression plots (caps, pdi, spq) |

### 02.9_create_heatmaps.py
**Output Directory:** `validation/outputs/figures/`
| File | Description |
|------|-------------|
| `mouse_heatmap_prediction_phase.png` | Overall prediction heatmap |
| `mouse_heatmaps_prediction_by_participant.png` | Per-participant heatmaps |
| `mouse_sample_prediction_trajectories.png` | Sample trajectory visualizations |

---

## Stage 04: V5-Specific Scripts

### S02_02_hq_pca_clustering.py
**Output Directory:** `figures/v5/hallucinatory_quotient/`
| File | Description |
|------|-------------|
| `pca_analysis.png` | PCA scree plot and loadings |
| `optimal_clusters.png` | Elbow plot for cluster selection |
| `cluster_radar_plot.png` | Cluster profiles radar plot |
| `cluster_comparison_bars.png` | Cluster comparison bar charts |

**Data Output:** `data/hallucinatory_quotient_scores.csv`
| Column | Description |
|--------|-------------|
| `HQ_composite` | Composite HQ score |
| `cluster_label` | K-means cluster assignment |

---

## Stage 05: HQ Magnitude Scripts

### 11_hq_by_egress_magnitude.py
**Archived** to `scripts/archive/` (2026-02-08). Superseded by continuous analysis in S06_01.

### S05_01_hq_magnitude_trajectory.py
**Archived** to `scripts/pipeline/_archive/` (2026-02-12). Superseded by continuous HQ analysis in S05_03/S06_01.

### S05_05_comprehensive_statistics.py
**Data Output:** `data/human_v5/analysis_outputs/`
| File | Description |
|------|-------------|
| `statistical_tests_results.json` | All test results (JSON) |
| `statistical_tests_summary.csv` | Summary CSV |
| `statistical_tests_summary.md` | Markdown summary |

### S05_04_subscale_analysis.py
**Output Directory:** `figures/v5/subscale_analysis/`
| File | Description |
|------|-------------|
| `subscale_correlations_heatmap.png` | Subscale × condition r-value matrix |
| `subscale_correlations_top_effects.png` | Forest plot of top 20 effects with 95% CI |
| `pca_scree.png` | Variance explained by PCs |
| `pca_loadings_heatmap.png` | Variable loadings on 6 PCs |
| `pca_biplot.png` | PC1 vs PC2 biplot |

**Data Output:** `data/human_v5/analysis_outputs/`
| File | Description |
|------|-------------|
| `subscale_correlations_summary.csv` | All correlation statistics |
| `pca_loadings.csv` | PCA loadings matrix |
| `pca_feature_matrix.csv` | Participant-level feature matrix |

**CLI Usage:**
```bash
python S05_04_subscale_analysis.py           # Full analysis
python S05_04_subscale_analysis.py --correlations  # Correlations only
python S05_04_subscale_analysis.py --pca     # PCA only
python S05_04_subscale_analysis.py --dry-run # Preview mode
```

### GLMM/MLM Analysis Suite

#### S05_02_glmm_assumption_checks.py
**Output Directory:** `figures/v5/by_subcondition/{condition}/glmm_diagnostics/`
**Data Output:** `data/human_v5/analysis_outputs/glmm_diagnostics/`

| File Pattern | Description |
|--------------|-------------|
| `variance_by_level.png` | SD by level with variance ratio |
| `levene_bartlett.png` | Variance equality test results |
| `residual_qq.png` | Q-Q plots by level |
| `error_distributions.png` | Violin plots + KDE |
| `zscore_comparison.png` | Pooled vs within-level comparison |
| `glmm_variance_diagnostics.csv` | Summary statistics |

**Conditions:** egress/magnitude/, egress/signed/, mass+size/, temporal/, overlap/

**CLI Usage:**
```bash
python S05_02_glmm_assumption_checks.py                  # All conditions
python S05_02_glmm_assumption_checks.py --egress-mag    # Egress magnitude only
python S05_02_glmm_assumption_checks.py --egress-signed # Egress signed only
python S05_02_glmm_assumption_checks.py --mass-size     # Mass+Size only
python S05_02_glmm_assumption_checks.py --temporal      # Temporal only
python S05_02_glmm_assumption_checks.py --overlap       # Overlap only
python S05_02_glmm_assumption_checks.py --dry-run       # Preview
```

#### S05_03_glmm_hq_outcome.py
**Output Directory (standard, error):** `figures/v5/by_subcondition/{condition}/glmm_hq_error/`
**Output Directory (standard, confidence):** `figures/v5/by_subcondition/{condition}/glmm_hq_confidence/`
**Output Directory (weighted, error):** `figures/v5/by_subcondition/{condition}/glmm_weighted/`
**Output Directory (weighted, confidence):** `figures/v5/by_subcondition/{condition}/glmm_weighted_confidence/`
**Data Output (standard, error):** `data/human_v5/analysis_outputs/glmm_hq_error/`
**Data Output (standard, confidence):** `data/human_v5/analysis_outputs/glmm_hq_confidence/`
**Data Output (weighted, error):** `data/human_v5/analysis_outputs/glmm_weighted/`
**Data Output (weighted, confidence):** `data/human_v5/analysis_outputs/glmm_weighted_confidence/`

| File Pattern | Description |
|--------------|-------------|
| `hq_level_interaction.png` | HQ × Level interaction plot |
| `hq_level_interaction_pooled.png` | Pooled z-scoring (with --both-methods) |
| `hq_level_interaction_within.png` | Within-level z-scoring (with --both-methods) |
| `method_comparison.png` | Comparison of z-score methods (standard) or 4 weighted methods (weighted) |
| `glmm_{condition}.csv` | Model coefficients |
| `glmm_simple_slopes_{condition}.csv` | Simple slopes at each level |
| `glmm_method_comparison_{condition}.csv` | Method comparison (with --both-methods) |
| `individual_regression_{condition}.csv` | Baseline individual regressions (weighted) |
| `weighted_participant_means_{condition}.csv` | Weighted participant means (weighted) |
| `separate_glmm_{condition}.csv` | Separate GLMM per level (weighted) |
| `wls_aggregated_{condition}.csv` | WLS aggregated results (weighted) |
| `ols_robust_hc3_{condition}.csv` | OLS with robust SEs (weighted) |

**CLI Usage:**
```bash
python S05_03_glmm_hq_outcome.py                              # All conditions, error (default)
python S05_03_glmm_hq_outcome.py --outcome confidence         # Predict confidence
python S05_03_glmm_hq_outcome.py --outcome both               # Run error then confidence
python S05_03_glmm_hq_outcome.py --egress-mag                 # Egress magnitude only
python S05_03_glmm_hq_outcome.py --within-level               # Within-level z-scoring
python S05_03_glmm_hq_outcome.py --both-methods               # Run both z-score methods
python S05_03_glmm_hq_outcome.py --weighted --all             # Weighted approaches only
python S05_03_glmm_hq_outcome.py --both-approaches            # Standard + weighted
python S05_03_glmm_hq_outcome.py --dry-run                    # Preview
```

#### 12.3_mlm_error_predicting_confidence.py
**Archived** to `scripts/archive/` (2026-02-08). Superseded by Bayesian metacognition in S06_02.

---

## Stage 05b: Bayesian GLMM Analysis (Optional)

**Note:** These scripts are gated by the `--bayesian` flag in the pipeline. Runtime: ~5-8 hours for all 6 scripts (S06_01, S06_02, S06_03, S06_04, S06_05, S06_06).

### S06_01_bayesian_glmm_hq_outcome.py
**Output Directory:** `figures/v5/by_subcondition/{condition}/bayesian_glmm/magnitude/` (egress) or `.../bayesian_glmm/` (others)
**Data Output:** `data/human_v5/analysis_outputs/bayesian_glmm/`

**Purpose:** Combined Bayesian GLMM predicting error or confidence from HQ, with optional HQ-dependent variance model. Includes cross-condition forest plot.

**Conditions:** egress_magnitude, temporal, overlap, mass+size, egress+temporal, egress+overlap (6 total; 4 for --hq-variance)

| File Pattern | Description |
|--------------|-------------|
| `bayesian_summary.png` | Posterior summary table + diagnostics (error) |
| `hq_error_scatter.png` | HQ vs error scatter |
| `hq_confidence_scatter.png` | HQ vs confidence scatter (--outcome confidence) |
| `bayesian_regression_panel.png` | Regression panel (with --regression-panels) |
| `hq_variance_posterior.png` | HQ-dependent variance posterior (with --hq-variance) |
| `hq_variance_sigma_by_hq.png` | Sigma vs HQ (with --hq-variance) |
| `bayesian_all_conditions_summary.csv` | Cross-condition error summary |
| `bayesian_confidence_all_conditions_summary.csv` | Cross-condition confidence summary |
| `bayesian_simple_slopes_{condition}.csv` | Simple slopes with CIs |
| `bayesian_sigma_by_level_{condition}.csv` | Level-specific variance |
| `bayesian_diagnostics_{condition}.csv` | Convergence diagnostics |
| `bayesian_hq_variance_{condition}.csv` | HQ variance results (with --hq-variance) |
| `bayesian_covariates_{condition}.csv` | Covariate coefficient posteriors (with --covariates) |
| `bayesian_forest_plot_all_analyses.png` | 3-panel cross-condition forest plot (with --forest-plot) |

**CLI Usage:**
```bash
python S06_01_bayesian_glmm_hq_outcome.py --outcome error --egress-mag        # Error model
python S06_01_bayesian_glmm_hq_outcome.py --outcome confidence --all           # Confidence model
python S06_01_bayesian_glmm_hq_outcome.py --outcome both --hq-variance --all   # Full pipeline
python S06_01_bayesian_glmm_hq_outcome.py --forest-plot                        # Forest plot only
python S06_01_bayesian_glmm_hq_outcome.py --wide-priors --egress-mag           # Prior sensitivity
python S06_01_bayesian_glmm_hq_outcome.py --covariates --egress-mag            # With trial-level covariates
python S06_01_bayesian_glmm_hq_outcome.py --dry-run                            # Preview
```

**Runtime:** ~5-10 min per condition per outcome, ~60-120 min for --outcome both --all

---

### S06_02_bayesian_metacognition.py
**Output Directory:** `figures/v5/by_subcondition/{condition}/bayesian_glmm/`
**Data Output:** `data/human_v5/analysis_outputs/bayesian_glmm/`

**Purpose:** Bayesian metacognition models: Error x HQ -> Confidence (per-level or hierarchical).

**Conditions:** 6 for --per-level, 4 for --hierarchical (no crossovers)

| File Pattern | Description |
|--------------|-------------|
| `bayesian_metacog_summary.png` | Per-level metacognition forest plot (--per-level) |
| `hierarchical_metacog_forest.png` | Hierarchical forest plot (--hierarchical) |
| `hierarchical_metacog_shrinkage.png` | Shrinkage plot (--hierarchical) |
| `bayesian_metacog_summary_{condition}.csv` | Per-level results |
| `hierarchical_metacog_summary_{condition}.csv` | Hierarchical results |

**CLI Usage:**
```bash
python S06_02_bayesian_metacognition.py --hierarchical --all                    # Default hierarchical
python S06_02_bayesian_metacognition.py --per-level --egress-mag               # Per-level mode
python S06_02_bayesian_metacognition.py --dry-run                               # Preview
```

**Runtime:** ~5-10 min per condition

---

### S06_03_bayesian_bivariate.py
**Output Directory:** `figures/v5/by_subcondition/{condition}/bayesian_glmm/bivariate/`
**Data Output:** `data/human_v5/analysis_outputs/bayesian_glmm/`

**Purpose:** Joint MvNormal model estimating residual error-confidence correlation (rho). Per-level models (15 total across 4 conditions).

**Conditions:** egress_magnitude (3 levels), temporal (5 levels), overlap (4 levels), mass+size (3 levels) = 15 total per-level models

| File Pattern | Description |
|--------------|-------------|
| `bivariate_correlation_forest.png` | Forest plot of rho across all levels |
| `bivariate_scatter.png` | Error vs confidence with Bayesian regression line |
| `bivariate_trace.png` | MCMC trace plots for convergence diagnostics |
| `bivariate_summary_{condition}.csv` | Per-level rho estimates with credible intervals |
| `bivariate_diagnostics_{condition}.csv` | Convergence diagnostics (R-hat, ESS) |

**CLI Usage:**
```bash
python S06_03_bayesian_bivariate.py --all             # All 4 conditions (~3-4 hours)
python S06_03_bayesian_bivariate.py --temporal        # Temporal only
python S06_03_bayesian_bivariate.py --mass-size       # Mass+Size only
python S06_03_bayesian_bivariate.py --dry-run         # Preview mode
```

**Runtime:** ~45-60 min per condition (15 per-level MvNormal models), ~3-4 hours for --all

---

### 12.8_bayesian_cross_condition_forest_plot.py
**Archived** to `scripts/archive/` (2026-02-08). Forest plot absorbed into S06_01 (`--forest-plot`). Output now at `figures/v5/bayesian_summary/bayesian_forest_plot_all_analyses.png`.

---

### S06_04_bayesian_latent_class.py
**Output Directory:** `figures/v5/by_subcondition/{condition}/bayesian_glmm/`
**Data Output:** `data/human_v5/analysis_outputs/bayesian_glmm/`

**Purpose:** Bayesian latent class mixture models identifying discrete subgroups (3 model types).

**Model Types:**
- error-confidence: temporal, egress_magnitude conditions
- hq-error: temporal, overlap conditions
- hq-confidence: egress_magnitude condition

| File Pattern | Description |
|--------------|-------------|
| `latent_class_model_comparison.png` | WAIC comparison across K values |
| `latent_class_scatter.png` | Outcome scatter colored by class |
| `latent_class_hq_distribution.png` | HQ distribution by class |
| `latent_class_subscale_profile.png` | Subscale means by class |
| `bayesian_latent_class_{type}_{condition}_K{k}_summary.csv` | Class-specific estimates |
| `bayesian_latent_class_{type}_{condition}_model_comparison.csv` | WAIC values |
| `bayesian_latent_class_{type}_{condition}_K{k}_membership.csv` | Assignments |

**CLI Usage:**
```bash
python S06_04_bayesian_latent_class.py --model-type error-confidence --temporal
python S06_04_bayesian_latent_class.py --model-type hq-error --all
python S06_04_bayesian_latent_class.py --dry-run
```

**Runtime:** ~15-20 min per condition per model type

---

### S06_05_bayesian_combined_glmm.py
**Output Directory:** `figures/v5/bayesian_summary/`
**Data Output:** `data/human_v5/analysis_outputs/bayesian_glmm/`

**Purpose:** Combined hierarchical Bayesian GLMM pooling condition-level HQ slopes across conditions via partial pooling. Two model groups (deviating/non-deviating), two outcomes (error/confidence), plus error vs confidence comparison.

**Figure Outputs (per group):**
| File | Description |
|------|-------------|
| `bayesian_combined_shrinkage_{group}_{outcome}.png` | Forest: unshrunken (S06_01) vs shrunk estimates with connecting lines |
| `bayesian_combined_global_posterior_{group}.png` | 2-panel: mu_global density (error vs confidence) + tau_theta density |
| `bayesian_combined_comparison_{group}.png` | Difference density (error - confidence) with CI |

**CSV Outputs (per group+outcome):**
| File | Description |
|------|-------------|
| `bayesian_combined_{group}_{outcome}_global.csv` | mu_global posterior summary |
| `bayesian_combined_{group}_{outcome}_heterogeneity.csv` | tau_theta, I² analog |
| `bayesian_combined_{group}_{outcome}_shrunk_slopes.csv` | Per-cl theta with unshrunken comparison and shrinkage % |
| `bayesian_combined_{group}_{outcome}_condition_means.csv` | Per-condition average HQ slopes |
| `bayesian_combined_{group}_{outcome}_diagnostics.csv` | MCMC diagnostics (R-hat, ESS, divergences) |
| `bayesian_combined_{group}_comparison.csv` | delta = mu_global_error - mu_global_confidence |

Where `{group}` is `deviating` or `non_deviating` and `{outcome}` is `error` or `confidence`.

**CLI Usage:**
```bash
python S06_05_bayesian_combined_glmm.py --outcome both --compare --covariates
python S06_05_bayesian_combined_glmm.py --group deviating --outcome error --dry-run
```

**Runtime:** ~20-40 min per group+outcome, ~2-3 hours for full run

**Dependencies:** Requires S06_01 simple slopes CSVs for shrinkage comparison.

---

### S06_06_bayesian_mediation_egress.py
**Output Directory:** `figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/`
**Data Output:** `data/human_v5/analysis_outputs/bayesian_glmm/`

**Purpose:** Bayesian 1-1-1 mediation analysis: does error mediate the HQ→confidence link at each egress magnitude level?

| File | Description |
|------|-------------|
| `mediation_path_diagram.png` | 3-panel path diagram with coefficients on arrows |
| `mediation_forest.png` | Forest plot: indirect vs direct effects across levels |
| `bayesian_mediation_egress_magnitude.csv` | Per-level mediation results (a, b, c', indirect, total, prop_mediated) |

**CLI Usage:**
```bash
python S06_06_bayesian_mediation_egress.py                              # Default run
python S06_06_bayesian_mediation_egress.py --samples 2000 --chains 4   # Custom sampling
python S06_06_bayesian_mediation_egress.py --dry-run                    # Preview
```

**Runtime:** ~5-10 min

---

### 12.10_bayesian_v21_comparison_table.py
**Archived** to `scripts/archive/` (2026-02-08). One-time comparison; outputs preserved in `figures/v5/bayesian_summary/` and `data/human_v5/analysis_outputs/bayesian_glmm/`.

---

## Stage 07: Subcondition Analysis

### S07_01_subcondition_boxplots.py
**Output Directory:** `figures/v5/by_subcondition/{subcondition}/{metric}/`

**Subconditions:** egress, overlap, temporal, egress+overlap, egress+temporal, mass+size, slow_trials, control_pre_post

**Metrics:** abs_error, error_raw, error_zscore, confidence, reaction_time_zscore

| File Pattern | Description |
|--------------|-------------|
| `{scale_prefix}.png` | Scale plot (01_caps, 02_pdi, 03_spq, 04_hq) |

### 02_scale_regressions.py
**Output Directory:** `figures/v5/regressions/{scale}/` and `figures/v5/by_subcondition/`

| File Pattern | Description |
|--------------|-------------|
| `{scale}_{metric}_overall.png` | All conditions pooled |
| `{scale}_{metric}_by_condition.png` | Grid by condition |
| `{scale}_{metric}_by_is_deviating.png` | Deviating vs non-deviating |
| `{scale}_{metric}_by_level.png` | By manipulation level |

**Summary:** `figures/v5/regressions/regression_summary.csv`

### S07_02_sublevel_regression_panels.py
**Output Directory:** `figures/v5/by_subcondition/{subcondition}/regressions/`
| File | Description |
|------|-------------|
| `sublevel_regression_panel.png` | HQ × error (left) + confidence (right) 2-panel |
| `sublevel_rt_regression.png` | HQ × RT by manipulation level |

**Egress Crossover:** `figures/v5/by_subcondition/egress_crossover/regressions/`
| File | Description |
|------|-------------|
| `combined_regression_panel.png` | Egress+overlap & egress+temporal combined |

### S07_03_subcondition_statistics.py
**Data Output:** `data/human_v5/analysis_outputs/`
| File | Description |
|------|-------------|
| `hq_comparisons_by_level.csv` | HQ comparison statistics by level |
| `statistical_summary.csv` | Full statistical summary |

**Archived Scripts (superseded):**
- `02.a_generate_scale_regressions.py` → superseded
- `02.b_generate_panel_figures.py` → functionality merged
- `02.d_generate_v5_scale_regressions.py` → superseded
- `02.f_generate_performance_confidence_panels.py` → functionality merged

---

## Stage 08: Slow Trial Scripts

### S08_01_analyze_slow_trials.py
**Archived** to `scripts/pipeline/_archive/` (2026-02-12). Figures deleted from `figures/v5/slow_trials/`.

### S08_02_slow_trial_velocities.py
**Archived** to `scripts/pipeline/_archive/` (2026-02-12). Figures deleted from `figures/v5/slow_trials/`.

### S08_03_slow_trial_ddm.py
**Archived** to `scripts/pipeline/_archive/` (2026-02-12). Figures deleted from `figures/v5/slow_trials/`.

---

## Stage 08b: Mouse Trajectory Scripts

### S08_05_mouse_trajectory_pipeline.py
**Individual Plots:** `figures/v5/mouse_trajectories/individual/`
| File Pattern | Description |
|--------------|-------------|
| `path{N}_by_hq.png` | Mouse trajectory for path N by HQ |

**Summary Plots:** `figures/v5/by_subcondition/{subcondition}/mouse_trajectory/`
| File Pattern | Description |
|--------------|-------------|
| `{level_col}_{level}_by_hq.png` | Trajectory by level and HQ group |

---

## Stage 09: Learning/Baseline Scripts

### S09_01_learning_curves.py
**Output Directory:** `figures/v5/learning_curves/`
| File | Description |
|------|-------------|
| `01_overall_learning_curves.png` | Overall learning trajectories |
| `02_learning_curves_by_{hq_method}.png` | Learning by HQ grouping method |
| `03_baseline_pre_post_comparison.png` | Baseline comparison |
| `04_{metric}_by_subcondition.png` | Learning by subcondition |
| `05_learning_rate_by_hq.png` | Learning rate differences by HQ |
| `06_learning_rate_vs_hq.png` | Correlation of learning rate and HQ |

### S09_02_baseline_pre_post.py
**Output Directory:** `figures/v5/by_subcondition/control_pre_post/`
| File | Description |
|------|-------------|
| `pre_post_hq_regressions.png` | Combined pre/post HQ regressions |
| `hq_abs_error_pre_post.png` | Absolute error pre vs post |
| `hq_confidence_pre_post.png` | Confidence pre vs post |

**Data Output:** `data/human_v5/analysis_outputs/`
| File | Description |
|------|-------------|
| `pre_post_statistics.csv` | Statistics summary |
| `phase_hq_interaction.csv` | Phase × HQ interaction tests |

### 09_pyddm_analysis.py
**Location:** `scripts/pipeline/_manual/` (excluded from pipeline, run manually)
**Figure Output:** `figures/v5/ddm/` (deleted 2026-02-12; regenerate by running script manually)

**Data Output:** `data/human_v5/ddm_outputs/`
| File | Description |
|------|-------------|
| `ddm_prepared_data.csv` | DDM-ready data file |
| `ddm_model_results.csv` | Model fit results |
| `ddm_comparison.csv` | Model comparison summary |

---

## Stage 10: Statistics & Reporting

### S10_02_prepare_report_input.py
**Archived** to `scripts/pipeline/_archive/` (2026-02-14). Report generation pipeline removed.

---

## Publication Scripts

### 06b_publication_figures_annotated.py
**Output Directory:** `figures/v5/publication_annotated/`
| File | Description |
|------|-------------|
| `egress_effects_anova_annotated.png` | Egress ANOVA results |
| `hq_comparison_panel_3x4.png` | HQ comparison 3×4 panel |
| `hq_confidence_all_conditions.png` | HQ × confidence all conditions |

---

## Validation Scripts (WIP)

**Script Location:** `scripts/validation/WIP_*.py`
**Output Directory:** `figures/validation/` (DRAFT_ prefix)

These are exploratory analyses not yet promoted to production. See individual scripts for specific outputs.

---

## Data Pipeline Scripts

These scripts modify data files but don't produce figures. All located in `scripts/pipeline/`.

| Script | Output |
|--------|--------|
| `S01_01_extract_raw_data.py` | `human_data_raw.csv`, `*_scale_FULL.csv`, `participant_summary.csv` |
| `S01_02_prepare_cleaned_data.py` | `human_data_cleaned.csv` (physics alignment, errors, HQ) |
| `S01_03_apply_quality_filters.py` | `human_data_cleaned.csv`, `quality_filter_log.csv` |

---

## See Also

- `docs/02_pipeline_guide/V5_PIPELINE_GUIDE.md` - Full pipeline documentation
- `scripts/pipeline/00_run_pipeline.py` - Pipeline runner
- `.claude/CLAUDE.md` - Quick reference
