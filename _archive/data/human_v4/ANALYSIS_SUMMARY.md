# V4 Human Data Analysis - Complete Summary

## Overview

Complete analysis pipeline executed for v4 human behavioral data including preprocessing, scale analysis (PDI, SPQ, CAPE), and comprehensive visualizations.

---

## Data Summary

### Participants
- **Total**: 6 participants
- **Completion**: 67/68 trials each (98.5%)
- **Average time**: 5-7 minutes per participant (~5-6 seconds per trial)

### Scales Collected
1. **PDI (Peters Delusion Inventory)**: 8 participants (5 after outlier removal)
2. **SPQ-BRU (Schizotypal Personality Questionnaire)**: 9 participants (6 analyzed)
3. **CAPE (Cardiff Anomalous Perceptions)**: 9 participants

### Trial Structure
- **68 trials total** per participant
- **3 size conditions**:
  - Baseline: sizeA=0.125, sizeB=0.125 (most trials)
  - Larger A: sizeA=0.1625, sizeB=0.125
  - Smaller A: sizeA=0.08875, sizeB=0.125

---

## Generated Files

### Data Files (`data/human_v4/`)

| File | Description |
|------|-------------|
| `human_data_raw.csv` | Raw collated PsychoPy data |
| `human_data_cleaned.csv` | Cleaned with physics ground truth |
| `human_data_analyzed.csv` | With all computed metrics & scale groups |
| `behav_data_aggregated_by_condition.csv` | Participant × condition aggregates |
| `participant_completion_analysis.csv` | Completion stats & timing |
| `pdi_scale.csv` | PDI questionnaire responses |
| `spq_scale.csv` | SPQ-BRU questionnaire responses |
| `cape_scale.csv` | CAPE questionnaire responses |

### Figure Files (`figures/v4/`)

#### PDI Plots (`pdi/regressions/`)
- ✅ `pdi_error_from_physics_by_condition.png` - Error vs PDI by size condition
- ✅ `pdi_error_from_physics_overall.png` - Overall error vs PDI correlation
- ✅ `pdi_abs_error_from_physics_by_condition.png` - Absolute error by condition
- ✅ `pdi_abs_error_from_physics_overall.png` - Overall absolute error correlation
- ✅ `pdi_slider_response_by_condition.png` - Confidence by condition
- ✅ `pdi_slider_response_overall.png` - Overall confidence correlation

#### SPQ Plots (`spq/regressions/`)
- ✅ `spq_error_from_physics_by_condition.png` - Error vs SPQ by size condition
- ✅ `spq_error_from_physics_overall.png` - Overall error vs SPQ correlation
- ✅ `spq_abs_error_from_physics_by_condition.png` - Absolute error by condition
- ✅ `spq_abs_error_from_physics_overall.png` - Overall absolute error correlation
- ✅ `spq_slider_response_by_condition.png` - Confidence by condition
- ✅ `spq_slider_response_overall.png` - Overall confidence correlation

#### Combined Scale Plots (`combined_scales/`)
- ✅ `combined_error_by_subcondition.png` - Cross-scale error comparison
- ✅ `combined_regression_by_condition.png` - Cross-scale regression comparison

#### Panel Figures (`panels/`)
- ✅ `panel_1_performance_overview.png` - Overall performance summary
- ✅ `panel_3_subcondition_interactions.png` - Condition-specific effects

**Total Plots Generated**: 16

---

## Analysis Scripts

### Core Pipeline Scripts

1. **`scripts/data_pipeline/get_human_data_v4.py`**
   - Preprocessing pipeline for v4 data
   - Collates PsychoPy CSVs, extracts physics ground truth
   - Processes all scale data (PDI, SPQ, CAPE)

2. **`scripts/analysis/analyze_v4_participant_completion.py`**
   - Completion & timing analysis
   - Reports which participants completed task
   - Average times per participant & trial

3. **`scripts/analysis/analyze_v4_pipeline.py`**
   - Full analysis pipeline
   - Computes all metrics
   - Creates scale groups (low/med/high tertiles)
   - Generates initial plots

4. **`scripts/analysis/generate_v4_all_plots.py`**
   - Comprehensive plotting using existing v2 infrastructure
   - Calls existing plotting functions with v4 data
   - PDI, SPQ, combined scales, panels

5. **`scripts/analysis/generate_v4_scale_regressions.py`**
   - Regression analyses for PDI and SPQ
   - By-condition and overall correlations
   - 3 metrics: error, absolute error, confidence

### Supporting Scripts (Reused from v2)

- `scripts/analysis/caps_plotting.py` - Generic scale plotting (works for PDI/SPQ)
- `scripts/data_pipeline/compute_metrics.py` - Metric computation functions
- `scripts/analysis/panel_figures.py` - Multi-panel figure generation
- `scripts/analysis/combined_scales_plotting.py` - Cross-scale comparisons

---

## Computed Metrics

All trials include these behavioral metrics:

| Metric | Description |
|--------|-------------|
| `error_from_physics` | Normalized bias toward physics-aligned endpoint |
| `abs_error_from_physics` | Absolute prediction error |
| `preference_strength` | Signed preference for physics-aligned vs violating |
| `dist_to_aligned` | Euclidean distance to physics-aligned endpoint |
| `dist_to_violating` | Euclidean distance to physics-violating endpoint |

---

## Scale Scoring

### PDI (Peters Delusion Inventory)
- **Items**: 21 yes/no questions
- **Scoring**: Count of "yes" responses
- **Range**: 0-21
- **Groups**: Tertile split (low/med/high)

### SPQ-BRU (Schizotypal Personality Questionnaire)
- **Items**: 32 Likert scale items (0-4)
- **Scoring**: Sum of all ratings
- **Range**: 0-128
- **Groups**: Tertile split (low/med/high)

### CAPE (Cardiff Anomalous Perceptions Scale)
- **Items**: 32 items
- **Scoring**: (Details in scale file)
- **Groups**: Not yet analyzed in regressions

---

## Key Findings

### Participant Completion
- ✅ 6/6 participants completed 67/68 trials (98.5%)
- ✅ Consistent task completion across all participants
- ✅ Average time: 5-7 minutes (appropriate task duration)

### Data Quality
- ✅ All behavioral metrics computed successfully
- ✅ Physics ground truth extracted from batch_data.npy
- ✅ Scale data collected for PDI, SPQ, and CAPE
- ✅ Tertile groups created for PDI (5 ppts) and SPQ (6 ppts)

### Regression Analyses
- ✅ PDI regressions generated for all metrics × conditions
- ✅ SPQ regressions generated for all metrics × conditions
- ✅ Both by-condition and overall correlations computed

### Cross-Scale Comparisons
- ✅ Combined plots show PDI vs SPQ relationships
- ✅ Multi-panel figures summarize key findings

---

## How to Run the Complete Pipeline

```bash
# 1. Preprocess raw v4 data
python scripts/data_pipeline/get_human_data_v4.py

# 2. Analyze completion & timing
python scripts/analysis/analyze_v4_participant_completion.py

# 3. Run full analysis pipeline
python scripts/analysis/analyze_v4_pipeline.py

# 4. Generate all plots
python scripts/analysis/generate_v4_all_plots.py

# 5. Generate scale regressions
python scripts/analysis/generate_v4_scale_regressions.py
```

---

## Notes

- ✅ Raw data in `C:\Users\aman0087\Documents\Github\physics_v4\data` remains **untouched**
- ✅ All analysis outputs saved to `physics_dev` project
- ✅ Existing v2 plotting infrastructure **reused** for v4
- ✅ SPQ scale **successfully integrated** alongside PDI
- ✅ V4 trial structure (size-based conditions) **automatically handled**

---

## Future Extensions

To analyze additional participants:
1. Add new CSV files to `C:\Users\aman0087\Documents\Github\physics_v4\data`
2. Re-run the complete pipeline (steps 1-5 above)
3. All plots will automatically update with new data

To add CAPE regressions:
- Adapt `generate_v4_scale_regressions.py` to include CAPE scoring
- Add CAPE regression plots to output

---

Last Updated: 2025-01-06
