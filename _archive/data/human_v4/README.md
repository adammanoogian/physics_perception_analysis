# V4 Human Data Analysis Pipeline

This directory contains the processed v4 human behavioral data and analysis results.

## Configuration Linkage

The V4 pipeline is **linked to the task configuration file** for clear traceability:

- **Task Config**: `physicsTask/config/config_v4.json`
- **Analysis Config**: `scripts/analysis/analysis_config_v4.py`

This linkage ensures that:
- Subconditions are loaded from the original task config
- Trial structure matches the actual experiment design
- Analysis parameters are clearly documented
- Pipeline is reusable with different configurations via command-line arguments

## Data Pipeline

The v4 analysis pipeline consists of five main scripts that should be run in sequence:

### 1. Preprocessing: `get_human_data_v4.py`

**Purpose**: Collates raw PsychoPy CSV files from `physics_v4` project and generates cleaned behavioral dataset.

**Location**: `scripts/data_pipeline/get_human_data_v4.py`

**Input**:
- Raw CSV files from `C:\Users\aman0087\Documents\Github\physics_v4\data`
- Batch data from `data/task_v4/batch_data.npy` (or physics_v4 project)
- Trial metadata from `data/task_v4/trial_metadata.csv`
- Task config from `physicsTask/config/config_v4.json`

**Output** (saved to `data/human_v4/`):
- `human_data_raw.csv` - Raw collated data
- `human_data_cleaned.csv` - Cleaned behavioral data with physics ground truth
- `caps_scale.csv` - Cardiff Anomalous Perceptual Scale data
- `pdi_scale.csv` - Peters Delusion Inventory questionnaire data
- `spq_scale.csv` - Schizotypal Personality Questionnaire data (SPQ-BRU)

**Run** (with default paths):
```bash
python scripts/data_pipeline/get_human_data_v4.py
```

**Run** (with custom paths):
```bash
python scripts/data_pipeline/get_human_data_v4.py \
    --raw-data-dir "C:/Users/.../physics_v4/data" \
    --output-dir "data/human_v4" \
    --task-config "physicsTask/config/config_v4.json"
```

---

### 2. Participant Completion Analysis: `analyze_v4_participant_completion.py`

**Purpose**: Analyzes which participants completed the full task and their timing statistics.

**Location**: `scripts/analysis/analyze_v4_participant_completion.py`

**Input**:
- Raw CSV files from `C:\Users\aman0087\Documents\Github\physics_v4\data`

**Output** (saved to `data/human_v4/`):
- `participant_completion_analysis.csv` - Detailed completion stats per participant
- Console output showing:
  - List of participants who completed the task (68/68 trials)
  - List of participants who did not complete
  - Average time per participant (minutes)
  - Average time per trial (seconds)

**Run**:
```bash
python scripts/analysis/analyze_v4_participant_completion.py
```

---

### 3. Full Analysis Pipeline: `analyze_v4_pipeline.py`

**Purpose**: Complete behavioral analysis including metrics computation, scale analysis, and figure generation.

**Location**: `scripts/analysis/analyze_v4_pipeline.py`

**Input**:
- `data/human_v4/human_data_cleaned.csv` (from step 1)
- `data/human_v4/pdi_scale.csv` (from step 1)
- Other scale data files (from step 1)

**Output**:
- `data/human_v4/human_data_analyzed.csv` - Enhanced trial-level data with all computed metrics
- `data/human_v4/behav_data_aggregated_by_condition.csv` - Participant × condition aggregated data
- Initial plots (basic visualizations)

**Run**:
```bash
python scripts/analysis/analyze_v4_pipeline.py
```

---

### 4. Generate All Plots: `generate_all_plots_v4.py`

**Purpose**: Generate complete plot suite with proper folder structure (~79 plots).

**Location**: `scripts/analysis/generate_all_plots_v4.py`

**Input**:
- `data/human_v4/human_data_analyzed.csv`
- `data/human_v4/behav_data_aggregated_by_condition.csv`

**Output**:
- `figures/v4/caps/` - CAPS scale plots (25 plots)
- `figures/v4/pdi/` - PDI scale plots (25 plots)
- `figures/v4/spq/` - SPQ scale plots (25 plots)
- `figures/v4/combined_scales/` - Cross-scale comparisons (4 plots)

**Run**:
```bash
python scripts/analysis/generate_all_plots_v4.py
```

---

### 5. Generate Panel Figures: `generate_panel_figures_v4.py`

**Purpose**: Generate multi-panel publication-ready figures.

**Location**: `scripts/analysis/generate_panel_figures_v4.py`

**Input**:
- `data/human_v4/human_data_analyzed.csv`
- Scale data files

**Output**:
- `figures/v4/panels/` - Multi-panel summary figures

**Run**:
```bash
python scripts/analysis/generate_panel_figures_v4.py
```

---

## Quick Start

To run the complete pipeline:

```bash
# Step 1: Preprocess raw data
python scripts/data_pipeline/get_human_data_v4.py

# Step 2: Analyze completion status
python scripts/analysis/analyze_v4_participant_completion.py

# Step 3: Run full analysis and compute metrics
python scripts/analysis/analyze_v4_pipeline.py

# Step 4: Generate all plots (~79 plots)
python scripts/analysis/generate_all_plots_v4.py

# Step 5: Generate panel figures
python scripts/analysis/generate_panel_figures_v4.py
```

---

## Data Structure

### Raw Data Location
- **physics_v4 project**: `C:\Users\aman0087\Documents\Github\physics_v4\data`
- PsychoPy CSV files with participant behavioral responses
- **MUST remain untouched** (raw data)

### Processed Data Location
- **physics_dev project**: `data/human_v4/`
- All cleaned, analyzed, and aggregated data
- All analysis outputs

### Expected Trials
- V4 task has **68 trials** per participant
- Trials are based on reduced stimulus set (from original 120 trials)

---

## Computed Metrics

The analysis pipeline computes several unified behavioral metrics:

1. **error_from_physics**: Normalized bias toward physics-aligned endpoint
2. **preference_strength**: Signed preference for physics-aligned over physics-violating
3. **endpoint_error**: Absolute distance from physics-violating
4. **dist_to_aligned**: Euclidean distance to physics-aligned endpoint
5. **dist_to_violating**: Euclidean distance to physics-violating endpoint

See `scripts/data_pipeline/compute_metrics.py` for implementation details.

---

## Scales

V4 includes three questionnaire scales:

1. **CAPS (Cardiff Anomalous Perceptual Scale)**: 32-item scale measuring anomalous perceptual experiences
2. **PDI (Peters Delusion Inventory)**: 21-item yes/no questionnaire measuring delusional ideation
3. **SPQ (Schizotypal Personality Questionnaire - Brief Revised / SPQ-BRU)**: 32-item Likert scale (0-4) measuring schizotypal personality traits

All scales are analyzed separately with:
- Tertile grouping (Low/Med/High)
- By-subcondition performance (4 plots per scale)
- Regression analyses (21 plots per scale: 3 metrics × 7 conditions)

---

## Key Differences from V2

- **3 scales** instead of 2: Added SPQ alongside CAPS and PDI
- **No RT plots**: V4 uses pre-collision occlusion (incompatible with v2's post-collision timing)
- **Config linkage**: Analysis parameters loaded from `physicsTask/config/config_v4.json`
- **Participant ID**: Extracted from CSV data column (not filename) to support Prolific IDs
- **Configurable paths**: Scripts accept command-line arguments for reusability

---

## Notes

- **Raw data location**: `C:\Users\aman0087\Documents\Github\physics_v4\data` (UNTOUCHED)
- **Processed data**: All outputs saved to `physics_dev/data/human_v4`
- **Task configuration**: Linked to `physicsTask/config/config_v4.json`
- The preprocessing script (`get_human_data_v4.py`) uses participant IDs from CSV data, not filenames
- All scripts reuse existing utility functions and plotting modules from the main codebase
- For detailed documentation, see `docs/ANALYSIS_PIPELINE_PLOTS.md`

---

Last Updated: 2025-01-06
