# V4 Human Data Figures

Complete visualization suite for v4 human behavioral data analysis.

## Directory Structure

```
figures/v4/
├── pdi/                    # PDI (Peters Delusion Inventory) scale plots
│   └── regressions/        # PDI regression analyses
├── spq/                    # SPQ-BRU (Schizotypal Personality Questionnaire) plots
│   └── regressions/        # SPQ regression analyses
├── cape/                   # CAPE (Cardiff Anomalous Perceptions) scale plots
│   └── regressions/        # CAPE regression analyses (if generated)
├── combined_scales/        # Cross-scale comparison plots
├── panels/                 # Multi-panel summary figures
└── README.md              # This file
```

## Generated Plots

### 1. PDI Scale Plots (`pdi/`)

**Scale-specific visualizations:**
- Group comparisons (low/med/high tertiles)
- By-condition performance
- Confidence ratings by PDI group

**Regressions (`pdi/regressions/`):**
- Error from Physics vs PDI score (by condition & overall)
- Absolute Error vs PDI score (by condition & overall)
- Confidence vs PDI score (by condition & overall)

### 2. SPQ Scale Plots (`spq/`)

**Scale-specific visualizations:**
- Group comparisons (low/med/high tertiles)
- By-condition performance
- Confidence ratings by SPQ group

**Regressions (`spq/regressions/`):**
- Error from Physics vs SPQ score (by condition & overall)
- Absolute Error vs SPQ score (by condition & overall)
- Confidence vs SPQ score (by condition & overall)

### 3. Combined Scale Plots (`combined_scales/`)

- Cross-scale correlations (PDI vs SPQ)
- Combined error by subcondition
- Combined regression by condition

### 4. Multi-Panel Figures (`panels/`)

- `panel_1_performance_overview.png` - Overall performance summary
- `panel_3_subcondition_interactions.png` - Condition-specific effects
- `comprehensive_panel_figure.png` - Complete analysis summary

## V4 Data Characteristics

### Trial Structure
- **68 trials per participant** (67 completed by most)
- **3 size conditions** based on cue sizes:
  - Standard: sizeA=0.125, sizeB=0.125 (baseline)
  - Larger A: sizeA=0.1625, sizeB=0.125
  - Smaller A: sizeA=0.08875, sizeB=0.125

### Participants
- **6 participants total**
- **PDI scale**: 5 participants (after outlier removal)
- **SPQ scale**: 6 participants
- **CAPE scale**: 6 participants

### Scales Used

1. **PDI (Peters Delusion Inventory)**
   - 21-item yes/no questionnaire
   - Measures delusional ideation
   - Scoring: sum of "yes" responses (0-21)

2. **SPQ-BRU (Schizotypal Personality Questionnaire - Brief Revised)**
   - 32-item Likert scale (0-4: strongly disagree to strongly agree)
   - Measures schizotypal personality traits
   - Scoring: sum of all items (0-128)

3. **CAPE (Cardiff Anomalous Perceptions Scale)**
   - 32-item scale
   - Measures anomalous perceptual experiences

## Key Metrics

- **error_from_physics**: Normalized bias toward physics-aligned endpoint
- **abs_error_from_physics**: Absolute distance error
- **slider.response**: Confidence rating (0-100)
- **preference_strength**: Signed preference for physics-aligned over violating

## Regression Analyses

All regression plots include:
- Scatter plot with individual participant data points
- Linear regression line (red)
- Correlation coefficient (R) and p-value
- Separate analyses for each size condition
- Overall (collapsed across conditions) analyses

## Notes

- V4 uses size-based cue manipulations instead of v2's physics condition manipulations
- Subcondition plots from v2 (overlap, egress, temporal, mass, size) are not directly applicable
- All regression analyses control for individual differences by aggregating to participant level
- Scale groups (low/med/high) created using tertile splits

---

Generated: 2025-01-06
Analysis Pipeline: scripts/analysis/analyze_v4_pipeline.py
Regression Script: scripts/analysis/generate_v4_scale_regressions.py
