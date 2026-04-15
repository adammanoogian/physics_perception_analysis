# Task V5 Analysis Pipeline Guide

**Last Updated:** 2026-01-08
**Status:** Active - Full pipeline with quality filtering
**Sample:** N = 124 participants, 14,663 trials (after quality filtering)

---

## Overview

This pipeline processes raw participant data from task_v5 configuration, extracts complete psychometric scale data (PDI, CAPS, SPQ with all subscales), applies quality filtering, and generates analysis outputs.

**Main Data Files:**
- `data/human_v5/human_data_cleaned.csv` - Trial-level data with all scale scores (filtered)
- `data/human_v5/human_data_cleaned_backup.csv` - Backup before quality filtering
- `data/human_v5/participant_summary.csv` - Participant-level summary
- `data/hallucinatory_quotient_scores.csv` - HQ scores and cluster labels

**Key Directories:**
- `scripts/data_pipeline/` - Data extraction and preprocessing scripts
- `scripts/analysis/` - Analysis and visualization scripts
- `figures/v5/` - All analysis outputs organized by type

---

## Pipeline Stages

Run the full pipeline with:
```bash
C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/data_pipeline/00_run_full_pipeline_v5.py
```

### Stage 01: Data Extraction & Quality Control (Consolidated 2026-01-08)

| Script | Location | Purpose |
|--------|----------|---------|
| `01_extract_raw_data.py` | data_pipeline | **Extract raw data, scales, fix IDs** → human_data_raw.csv |
| `02_prepare_cleaned_data.py` | data_pipeline | **Physics alignment, errors, derived columns** → human_data_cleaned.csv |
| `03_apply_quality_filters.py` | data_pipeline | **Apply FrameRate, error SD, and RT SD filters** |
| `01.4_participant_timing_quality.py` | data_pipeline | Check completion times and quality flags |
| `01.6_plot_metric_distributions.py` | analysis | Generate distribution plots for all metrics |
| `01.7_collate_publication_data.py` | data_pipeline | Collate data into publication-ready file |

**Note:** Stage 01 was consolidated on 2026-01-08. Old scripts archived to `_archive/consolidated_2026-01-08/`.

### Stage 02: Mouse Tracking & Behavioral Metrics

| Script | Purpose |
|--------|---------|
| `02.2_extract_mouse_trajectories.py` | Extract mouse position trajectories |
| `02.3_compute_mouse_metrics.py` | Compute behavioral metrics from trajectories |
| `02.4b_regression_analysis.py` | Regression: mouse metrics predict performance |
| `02.4c_pca_analysis.py` | PCA on mouse metrics |
| `02.4d_pc_regression.py` | Regression using principal components |
| `02.5_analyze_decision_style.py` | Cluster participants by decision style |
| `02.6_dissect_decision_style.py` | Analyze decision style clusters |
| `02.7_plot_mouse_metrics.py` | Visualize mouse metrics |
| `02.9_create_heatmaps.py` | Create spatial heatmaps |
| `02.10_plot_directional_bias_by_egress.py` | Plot directional bias by egress level |
| `02.11_plot_directional_bias_by_scale_and_style.py` | Plot directional bias by scale groups |
| `02.12_plot_confidence_curves_by_subcondition.py` | Plot confidence curves with inflection points |

### Stage 03: Trial Selection

| Script | Purpose |
|--------|---------|
| `03_select_representative_trials.py` | Select exemplar trials for visualization |

### Stage 04: V5-Specific Analyses

| Script | Purpose |
|--------|---------|
| `04.1_analyze_control_directional_error.py` | Control trial directional errors |
| `04.2_analyze_egress_trajectory_shift.py` | Egress x launch angle interaction |
| `04.4_subcondition_performance_panel.py` | Performance by subcondition panels |
| `04.5_hallucinatory_quotient_pca_clustering.py` | HQ analysis and clustering |
| `04.6_confidence_threshold_by_manipulation.py` | Confidence calibration by scales |

### Stage 05: HQ by Magnitude Analyses

| Script | Purpose |
|--------|---------|
| `11_hq_by_egress_magnitude.py` | HQ effects by egress magnitude (15 deg finding) |
| `13_hq_magnitude_trajectory_analysis.py` | HQ x trajectory category x magnitude analysis |
| `05_comprehensive_statistics_annotated.py` | Comprehensive statistics with Tables 7a-7m |

### Stage 06: Subcondition Analysis (Consolidated 2026-01-08)

| Script | Purpose |
|--------|---------|
| `02_subcondition_analysis.py` | Consolidated entry point (runs all below) |
| `02_subcondition_boxplots.py` | HQ-grouped boxplots by subcondition |
| `02_scale_regressions.py` | Scale × performance regressions |
| `02_sublevel_regression_panels.py` | HQ sublevel regression panels |
| `02_subcondition_statistics.py` | Statistical summaries |

### Stage 07: Slow Trial Analyses

| Script | Purpose |
|--------|---------|
| `08_analyze_slow_trials.py` | Analyze slow trial performance metrics |
| `08b_slow_trial_velocity_trajectories.py` | Velocity trajectories for slow trials |
| `08c_slow_trial_drift_diffusion.py` | Drift diffusion analysis |
| `08d_slow_trials_scale_correlations.py` | Scale correlations for slow trials |

### Stage 08: Mouse Trajectory Analyses

| Script | Purpose |
|--------|---------|
| `08d_mouse_trajectory_pipeline.py` | Mouse trajectory visualization pipeline |
| `08d_mouse_trajectory_by_subcondition.py` | Mouse trajectories by subcondition |

### Stage 09: Learning Curves & Baseline

| Script | Purpose |
|--------|---------|
| `10_learning_curves_analysis.py` | Learning curves and trial progression |
| `09_baseline_pre_post_analysis.py` | Control condition pre vs post analysis |

### Stage 10: Analysis Summary

| Script | Purpose |
|--------|---------|
| `06_collate_analysis_summary.py` | Collate all analysis results |

### Stage 11: Report Preparation

| Script | Purpose |
|--------|---------|
| `07_prepare_claude_report_input.py` | Prepare structured input for report |

---

## Quality Filtering

### Three-Stage Filtering (03_apply_quality_filters.py)

```bash
# Default settings
C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/data_pipeline/03_apply_quality_filters.py

# Preview changes (dry run)
python scripts/data_pipeline/03_apply_quality_filters.py --dry-run

# Custom thresholds
python scripts/data_pipeline/03_apply_quality_filters.py --min-framerate 30 --threshold 2.5 --rt-threshold 3.0
```

| Filter | Threshold | Trials Excluded |
|--------|-----------|-----------------|
| FrameRate | <= 30 Hz | Participants excluded |
| Error outliers | 2.5 SD (level-specific) | ~350 trials (2.3%) |
| RT outliers | 3.0 SD (level-specific) | ~180 trials (1.2%) |

**Level-specific filtering:** Z-scores computed within each manipulation level (e.g., egress=-15 deg filtered separately from egress=-4.5 deg) to prevent disproportionate exclusion of high-magnitude trials.

---

## Data Files

### Primary Data (`data/human_v5/`)

| File | Description |
|------|-------------|
| `human_data_raw.csv` | Raw extracted data (before processing) |
| `human_data_cleaned.csv` | **Main analysis file** (filtered, with all columns) |
| `human_data_cleaned_backup.csv` | Backup before quality filtering |
| `participant_summary.csv` | Participant-level aggregates |
| `participant_framerate_timing.csv` | FrameRate data per participant |
| `quality_filter_log.csv` | Filter exclusion log |
| `pdi_scale.csv`, `caps_scale.csv`, `spq_scale.csv` | Scale data (also integrated into cleaned) |
| `*_scale_FULL.csv` | Full scale data with all subscales |

### Analysis Outputs (`data/human_v5/analysis_outputs/`)

| File | Description |
|------|-------------|
| `statistical_tests_results.json` | All statistical test results |
| `statistical_tests_summary.csv` | Summary of key findings |
| `decision_style_clusters.csv` | Decision style cluster assignments |
| `mouse_movement_metrics.csv` | Mouse trajectory metrics |

### HQ Scores (`data/hallucinatory_quotient_scores.csv`)

Authoritative source for HQ composite scores and cluster labels:
- `HQ_composite` - Composite hallucinatory quotient score
- `cluster_label` - K-means cluster assignment (k=2: "High HQ" / "Low HQ")

---

## Figure Outputs

All figures saved to `figures/v5/` organized by analysis type:

| Directory | Contents |
|-----------|----------|
| `by_subcondition/{subcondition}/` | Plots for each manipulation type |
| `hallucinatory_quotient/` | HQ clustering and scale visualizations |
| `hq_egress_magnitude/` | HQ x egress magnitude analysis |
| `mouse_metrics/` | Mouse trajectory visualizations |
| `slow_trials/` | Slow trial analysis outputs |
| `statistics_annotated/` | Statistical tables and summaries |
| `regressions/` | Scale regression plots |
| `quality_control/` | QC metrics and exclusion summaries |

---

## Key Columns in human_data_cleaned.csv

### Trial Identifiers
- `participant` - Unique participant ID
- `trial_index` - Trial number (0-80)
- `path_number` - Physics path index

### Condition Information
- `condition_group` - Experimental block (e.g., egress_only, overlap_x_egress)
- `subcondition` - Analysis-level condition (e.g., egress, overlap, temporal)
- `is_deviating` - Whether trial has distinct physics endpoints

### Manipulation Values
- `egress` - Egress angle (-15, -7.5, -4.5, 0, 4.5, 7.5, 15)
- `overlap` - Spatial overlap (0.75, 0.9, 1.0, 1.1, 1.25)
- `temporal` - Temporal delay (-2, -1, 0, 1, 2)
- `mass` - Mass ratio (0.6, 1.0, 1.4)
- `size` - Size ratio (0.6, 1.0, 1.4)

### Performance Metrics
- `error_raw_directional` - Raw directional error (normalized units)
- `abs_error_raw_directional` - Absolute error
- `error_raw_directional_zscore` - Z-scored error within egress levels
- `slider_response` - Confidence rating (1-100)
- `reaction_time` - Time from stimulus to response
- `reaction_time_zscore` - Z-scored RT within levels

### Scale Scores (per participant, repeated per trial)
- `PDI_Endorsement`, `PDI_Distress`, `PDI_Preoccupation`, `PDI_Conviction`
- `CAPS_Endorsement`, `CAPS_Distress`, `CAPS_Intensity`, `CAPS_Frequency`
- `SPQ_Paranoid`, `SPQ_Negative`, `SPQ_Disorganized`, `SPQ_CognitivePerceptual`
- `HQ_composite` - Hallucinatory quotient composite
- `HQ_group` - "High HQ" or "Low HQ"
- `cluster_label` - Cluster assignment from k-means

---

## Running Individual Scripts

```bash
# Activate environment
conda activate ds_env

# Run any script
C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/analysis/{script_name}.py

# Example: Generate subcondition plots (consolidated)
python scripts/analysis/02_subcondition_analysis.py

# Example: Run HQ magnitude analysis
python scripts/analysis/11_hq_by_egress_magnitude.py
```

---

## Troubleshooting

**Issue:** Quality filter shows different numbers than expected
- Check `quality_filter_log.csv` for exact exclusion counts
- Verify `human_data_cleaned_backup.csv` exists for comparison

**Issue:** HQ_group column missing
- Run `02_prepare_cleaned_data.py` to merge HQ scores
- Verify `hallucinatory_quotient_scores.csv` has cluster_label column

**Issue:** Subcondition plots not generating
- Check that `subcondition` column exists in data
- Verify filter to appropriate subcondition values

---

## See Also

- `DATA_PIPELINE_ARCHITECTURE.md` - Detailed data flow documentation
- `docs/03_methods_reference/DATA_ORGANIZATION_REFERENCE.md` - Column naming conventions
- `.claude/CLAUDE.md` - Quick reference for Claude Code
- `docs/04_scientific_reports/V5_SCIENTIFIC_METHODS_RESULTS.md` - Scientific results

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 5.3 | 2026-01-08 | Added RT filtering, updated sample sizes, reorganized stages |
| 5.2 | 2025-12-31 | Added physics correction scripts, HQ magnitude analyses |
| 5.1 | 2025-12-18 | Added quality filtering pipeline |
| 5.0 | 2025-11-11 | Initial V5 pipeline implementation |
