# Paper Figures

**Last Updated:** 2026-01-29

This document lists all figures intended for publication and their generating scripts. Use this as the authoritative reference for which figures appear in the paper and how to regenerate them.

## Quick Reference

| Figure | Script | Description |
|--------|--------|-------------|
| `figures/v5/hallucinatory_quotient/01_scale_distributions_by_median_split.png` | `01.7_plot_hq_visualizations.py` | Scale distributions by HQ median split |
| `figures/v5/hallucinatory_quotient/02_hq_composite_distribution.png` | `01.7_plot_hq_visualizations.py` | HQ composite score distribution |
| `figures/v5/hallucinatory_quotient/03_scale_boxplots_by_hq.png` | `01.7_plot_hq_visualizations.py` | Scale boxplots by HQ group |
| `figures/v5/statistics_annotated/hq_comparisons_annotated.png` | `05_comprehensive_statistics_annotated.py` | HQ comparison panel with statistical annotations |
| `figures/v5/subscale_analysis/subscale_correlations_heatmap.png` | `14_subscale_analysis.py` | Subscale x condition r-value matrix |
| `figures/v5/subscale_analysis/subscale_correlations_top_effects.png` | `14_subscale_analysis.py` | Forest plot of top 20 subscale effects |
| `figures/v5/learning_curves/01_overall_learning_curves.png` | `10_learning_curves_analysis.py` | Overall learning trajectories |
| `figures/v5/learning_curves/02_learning_curves_by_median.png` | `10_learning_curves_analysis.py` | Learning curves by HQ median split |
| `figures/v5/metacognition/mlm_egress_error_confidence.png` | `12_mlm_error_confidence_calibration.py` | Egress error-confidence calibration MLM |
| `figures/v5/ddm/parameter_forest.png` | `09_pyddm_analysis.py` | DDM parameter forest plot |

*See detailed sections below for complete figure lists.*

---

## By Category

### HQ Visualizations (6 figures)

**Script:** `scripts/analysis/01.7_plot_hq_visualizations.py`

| Figure | Description |
|--------|-------------|
| `hallucinatory_quotient/01_scale_distributions_by_median_split.png` | Scale distributions by HQ median split |
| `hallucinatory_quotient/02_hq_composite_distribution.png` | HQ composite score distribution |
| `hallucinatory_quotient/03_scale_boxplots_by_hq.png` | Scale boxplots by HQ group |

**Script:** `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py`

| Figure | Description |
|--------|-------------|
| `hallucinatory_quotient/cluster_comparison_bars.png` | Cluster comparison bar charts |
| `hallucinatory_quotient/cluster_radar_plot.png` | Cluster profiles radar plot |
| `hallucinatory_quotient/optimal_clusters.png` | Elbow plot for cluster selection |

---

### Subcondition Performance (26 figures)

**Script:** `scripts/analysis/02_subcondition_boxplots.py`

All HQ-scale boxplots (`04_hq.png`) for each subcondition and metric:

**Egress (5 metrics):**
- `by_subcondition/egress/abs_error/04_hq.png`
- `by_subcondition/egress/confidence/04_hq.png`
- `by_subcondition/egress/error_raw/04_hq.png`
- `by_subcondition/egress/error_zscore/04_hq.png`
- `by_subcondition/egress/reaction_time_zscore/04_hq.png`

**Overlap (4 metrics):**
- `by_subcondition/overlap/abs_error/04_hq.png`
- `by_subcondition/overlap/confidence/04_hq.png`
- `by_subcondition/overlap/error_raw/04_hq.png`
- `by_subcondition/overlap/reaction_time_zscore/04_hq.png`

**Temporal (4 metrics):**
- `by_subcondition/temporal/abs_error/04_hq.png`
- `by_subcondition/temporal/confidence/04_hq.png`
- `by_subcondition/temporal/error_raw/04_hq.png`
- `by_subcondition/temporal/reaction_time_zscore/04_hq.png`

**Egress+Overlap (3 metrics):**
- `by_subcondition/egress+overlap/abs_error/04_hq.png`
- `by_subcondition/egress+overlap/confidence/04_hq.png`
- `by_subcondition/egress+overlap/error_raw/04_hq.png`

**Egress+Temporal (3 metrics):**
- `by_subcondition/egress+temporal/abs_error/04_hq.png`
- `by_subcondition/egress+temporal/confidence/04_hq.png`
- `by_subcondition/egress+temporal/error_raw/04_hq.png`

**Mass+Size (3 metrics):**
- `by_subcondition/mass+size/abs_error/04_hq.png`
- `by_subcondition/mass+size/confidence/04_hq.png`
- `by_subcondition/mass+size/error_raw/04_hq.png`

**Slow Trials (2 metrics):**
- `by_subcondition/slow_trials/abs_error/04_hq.png`
- `by_subcondition/slow_trials/confidence/04_hq.png`

**Control Pre-Post (2 metrics):**
- `by_subcondition/control_pre_post/abs_error/04_hq.png`
- `by_subcondition/control_pre_post/confidence/04_hq.png`

---

### Baseline Analysis (3 figures)

**Script:** `scripts/analysis/09_baseline_pre_post_analysis.py`

| Figure | Description |
|--------|-------------|
| `by_subcondition/control_pre_post/pre_post_hq_regressions.png` | Control pre-post HQ regressions |
| `by_subcondition/control_pre_post/hq_abs_error_pre_post.png` | Control pre vs post absolute error |
| `by_subcondition/control_pre_post/hq_confidence_pre_post.png` | Control pre vs post confidence |

---

### Mouse Trajectories (6 figures)

**Script:** `scripts/analysis/08d_mouse_trajectory_pipeline.py`

Summary plots (`mouse_trajectory_all_levels.png`) for each subcondition:

| Figure | Description |
|--------|-------------|
| `by_subcondition/egress/mouse_trajectory/mouse_trajectory_all_levels.png` | Egress mouse trajectories all levels |
| `by_subcondition/overlap/mouse_trajectory/mouse_trajectory_all_levels.png` | Overlap mouse trajectories all levels |
| `by_subcondition/temporal/mouse_trajectory/mouse_trajectory_all_levels.png` | Temporal mouse trajectories all levels |
| `by_subcondition/egress+overlap/mouse_trajectory/mouse_trajectory_all_levels.png` | Egress+overlap mouse trajectories all levels |
| `by_subcondition/egress+temporal/mouse_trajectory/mouse_trajectory_all_levels.png` | Egress+temporal mouse trajectories all levels |
| `by_subcondition/mass+size/mouse_trajectory/mouse_trajectory_all_levels.png` | Mass+size mouse trajectories all levels |

---

### Statistics (1 figure)

**Script:** `scripts/analysis/05_comprehensive_statistics_annotated.py`

| Figure | Description |
|--------|-------------|
| `statistics_annotated/hq_comparisons_annotated.png` | HQ comparison panel with statistical annotations |

---

### Learning Curves (5 figures)

**Script:** `scripts/analysis/10_learning_curves_analysis.py`

| Figure | Description |
|--------|-------------|
| `learning_curves/01_overall_learning_curves.png` | Overall learning trajectories across trial blocks |
| `learning_curves/02_learning_curves_by_median.png` | Learning curves by HQ median split |
| `learning_curves/03_baseline_pre_post_comparison.png` | Baseline pre-post comparison |
| `learning_curves/05_learning_rate_by_hq.png` | Learning rate differences by HQ group |
| `learning_curves/06_learning_rate_vs_hq.png` | Correlation of learning rate and HQ |

---

### Subscale Analysis (5 figures)

**Script:** `scripts/analysis/14_subscale_analysis.py`

| Figure | Description |
|--------|-------------|
| `subscale_analysis/subscale_correlations_heatmap.png` | Subscale x condition r-value matrix |
| `subscale_analysis/subscale_correlations_top_effects.png` | Forest plot of top 20 subscale effects |
| `subscale_analysis/pca_scree.png` | PCA variance explained scree plot |
| `subscale_analysis/pca_loadings_heatmap.png` | PCA loadings heatmap |
| `subscale_analysis/pca_biplot.png` | PCA PC1 vs PC2 biplot |

---

### Slow Trials (4 figures)

**Script:** `scripts/analysis/08_analyze_slow_trials.py`

| Figure | Description |
|--------|-------------|
| `slow_trials/slow_vs_regular_performance.png` | Slow vs regular trial performance comparison |
| `slow_trials/slow_trials_by_egress.png` | Slow trials performance by egress level |
| `slow_trials/slow_egress_by_hq.png` | Slow egress trials by HQ group |

**Script:** `scripts/analysis/08b_slow_trial_velocity_trajectories.py`

| Figure | Description |
|--------|-------------|
| `slow_trials/slow_trials_velocity_trajectories_combined.png` | Velocity trajectories all slow conditions |

---

### Mouse Metrics (2 figures)

**Script:** `scripts/analysis/02.7_plot_mouse_metrics.py`

| Figure | Description |
|--------|-------------|
| `mouse_metrics/correlation_matrix.png` | Mouse metric correlation matrix |
| `mouse_metrics/speed_profiles.png` | Mouse speed profile visualizations |

---

### Metacognition (2 figures)

**Script:** `scripts/analysis/12_mlm_error_confidence_calibration.py`

| Figure | Description |
|--------|-------------|
| `metacognition/mlm_egress_error_confidence.png` | Egress error-confidence calibration MLM |
| `metacognition/mlm_masssize_error_confidence.png` | Mass+size error-confidence calibration MLM |

---

### DDM Analysis (2 figures)

**Script:** `scripts/analysis/09_pyddm_analysis.py`

| Figure | Description |
|--------|-------------|
| `ddm/parameter_forest.png` | DDM parameter forest plot |
| `ddm/model_comparison_bic.png` | DDM model comparison by BIC |

---

## Regenerating Figures

### Full Pipeline (All Paper Figures)

To regenerate all paper figures in one command:

```bash
python scripts/data_pipeline/00_run_full_pipeline_v5.py --paper-only
```

**Note:** The `--paper-only` flag will be implemented in Plan 02-02.

### By Category

To regenerate specific categories, run the corresponding script:

```bash
# HQ visualizations
python scripts/analysis/01.7_plot_hq_visualizations.py
python scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py

# Subcondition performance
python scripts/analysis/02_subcondition_analysis.py --boxplots

# Mouse trajectories
python scripts/analysis/08d_mouse_trajectory_pipeline.py

# Statistics
python scripts/analysis/05_comprehensive_statistics_annotated.py

# Learning curves
python scripts/analysis/10_learning_curves_analysis.py

# Subscale analysis
python scripts/analysis/14_subscale_analysis.py

# Slow trials
python scripts/analysis/08_analyze_slow_trials.py
python scripts/analysis/08b_slow_trial_velocity_trajectories.py

# Mouse metrics
python scripts/analysis/02.7_plot_mouse_metrics.py

# Metacognition
python scripts/analysis/12_mlm_error_confidence_calibration.py

# DDM (long runtime ~30 min)
python scripts/analysis/09_pyddm_analysis.py
```

### Individual Scripts

All scripts are located in `scripts/analysis/` and can be run individually. Most scripts accept CLI arguments for customization:

```bash
# Example: Generate only HQ visualizations with cluster plots
python scripts/analysis/01.7_plot_hq_visualizations.py --include-cluster

# Example: Run only subcondition boxplots
python scripts/analysis/02_subcondition_analysis.py --boxplots

# Example: Run only subscale correlations
python scripts/analysis/14_subscale_analysis.py --correlations
```

---

## Figure-Script Mapping

Complete mapping of all 62 paper figures to their generating scripts:

| Category | Figures | Scripts |
|----------|---------|---------|
| HQ Visualizations | 6 | `01.7_plot_hq_visualizations.py`, `04.5_hallucinatory_quotient_pca_clustering.py` |
| Subcondition Performance | 26 | `02_subcondition_boxplots.py` |
| Baseline Analysis | 3 | `09_baseline_pre_post_analysis.py` |
| Mouse Trajectories | 6 | `08d_mouse_trajectory_pipeline.py` |
| Statistics | 1 | `05_comprehensive_statistics_annotated.py` |
| Learning Curves | 5 | `10_learning_curves_analysis.py` |
| Subscale Analysis | 5 | `14_subscale_analysis.py` |
| Slow Trials | 4 | `08_analyze_slow_trials.py`, `08b_slow_trial_velocity_trajectories.py` |
| Mouse Metrics | 2 | `02.7_plot_mouse_metrics.py` |
| Metacognition | 2 | `12_mlm_error_confidence_calibration.py` |
| DDM Analysis | 2 | `09_pyddm_analysis.py` |
| **Total** | **62** | **11 unique scripts** |

---

## Data Source

This documentation is generated from the authoritative manifest:
`data/human_v5/analysis_outputs/paper_figures_manifest.csv`

The manifest contains:
- `figure_path`: Relative path from project root
- `script`: Generating script name
- `description`: Brief description
- `paper_location`: Paper section/figure number (to be filled by user)
- `category`: Figure category

---

## Notes

- All figure paths are relative to project root
- All scripts are in `scripts/analysis/`
- DDM analysis (`09_pyddm_analysis.py`) has long runtime (~30 min)
- Some scripts accept CLI flags for customization (see script headers)
- The `--paper-only` flag for the master pipeline is under development (Plan 02-02)

---

**For questions or updates, see:**
- Main pipeline guide: `docs/02_pipeline_guide/V5_PIPELINE_GUIDE.md`
- Figure output mapping: `docs/02_pipeline_guide/FIGURE_OUTPUT_MAPPING.md`
- Claude instructions: `.claude/CLAUDE.md`
