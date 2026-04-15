# Data Pipeline Architecture - Config to Trial Data to Human Data

**Last Updated:** 2026-02-10
**Status:** Authoritative Reference
**Sample:** N = 121 participants, 9,077 trials (after quality filtering)

---

## Overview

This document describes the complete data flow from experimental configuration files through physics simulation data to final human behavioral data. Understanding this pipeline is critical for avoiding data integrity issues.

---

## Pipeline Architecture

```
physicsTask/config/config_v5.json    <-- Experiment design specification
           |
           v
data/task_v5/experiment_design.xlsx  <-- Design matrix (97 rows)
           |
           v
data/task_v5/batch_data.npy          <-- Physics trajectories (81 paths)
           |                              Contains: run_index, physics_conditions
           v
data/human_v5/human_data_raw.csv     <-- Raw behavioral data from PsychoPy
           |                              Contains: path_number per trial
           v
data/human_v5/human_data_cleaned.csv <-- Final analysis data
                                          Physics assigned via: path_number -> run_index -> design
```

---

## Key Data Linkages

### 1. Path Number -> Run Index (batch_data.npy)

Each trial in human_data has a `path_number` (0-80) that indexes into `batch_data.npy`. Each path contains a `run_index` that maps to `experiment_design.xlsx`.

```python
# Example mapping
batch_data[path_number]['run_index'] -> experiment_design['run_index']
```

**Critical:** The same manipulation values (egress, mass, size) can appear in multiple rows of experiment_design with different `condition_group` values. Therefore, merging on manipulation values alone loses information.

### 2. Run Index -> Condition Group (experiment_design.xlsx)

The `run_index` column in experiment_design uniquely identifies each trial type, including:
- `condition_group`: The experimental condition
- `michotte_angle`: Starting angle of trajectories
- `fixed_speed_factor`: Animation speed (1.0 = normal, 0.5 = slow)

### 3. Correct Assignment Method

**Always use path_number -> run_index -> design columns**, not manipulation value matching.

```python
# CORRECT: Use path_number mapping
path_to_run_index = {i: batch_data[i]['run_index'] for i in range(len(batch_data))}
run_index_to_condition_group = dict(zip(design['run_index'], design['condition_group']))
df['condition_group'] = df['path_number'].map(path_to_run_index).map(run_index_to_condition_group)

# INCORRECT: Merge on manipulation values (loses condition distinctions)
df = df.merge(design, on=['egress', 'mass', 'size', 'overlap', 'temporal'])  # DON'T DO THIS
```

---

## Condition Groups (Authoritative List)

The following condition_group values are defined in `experiment_design.xlsx` and should be used consistently throughout the codebase:

| condition_group | Description | Path Numbers | Count |
|-----------------|-------------|--------------|-------|
| `control_natural_physics_start` | Baseline at experiment start | 0-5 | 6 |
| `control_natural_physics_end` | Baseline at experiment end | 70-73 | 4 |
| `egress_only` | Pure egress manipulation | 8, 11, 16-18, 24, 33, 35, 37, 40, 50-53, 56, 60, 63, 65-66, 69 | ~21 |
| `egress_only_slow` | Slow-motion egress trials | 74-79 | 6 |
| `temporal_only` | Pure temporal manipulation | 10, 13, 20, 22-23, 30, 41, 45, 57, 59 | ~10 |
| `overlap_only` | Pure overlap manipulation | 6, 9, 17, 19, 27, 39, 42, 44, 61, 64 | ~10 |
| `overlap_x_egress` | Combined overlap + egress | 14, 25-26, 29, 48, 54 | ~6 |
| `temporal_x_egress` | Combined temporal + egress | 15, 31-32, 38, 47, 62 | ~6 |
| `size_x_mass` | Combined size + mass | 7, 12, 21, 28, 34, 36, 43, 46, 49, 55, 58, 67-68 | ~13 |
| `size_x_mass_slow` | Slow-motion size+mass trials | 80 | 1 |

**Total:** 81 unique paths (0-80)

---

## Subconditions (Derived from Condition Groups)

The `subcondition` column is derived from `condition_group` for analysis purposes:

| subcondition | Derived from condition_group(s) | Description |
|--------------|--------------------------------|-------------|
| `baseline` | control_natural_physics_start | No manipulation (start of experiment) |
| `baseline_end` | control_natural_physics_end | No manipulation (end of experiment) |
| `egress` | egress_only | Egress angle manipulation only |
| `egress_slow` | egress_only_slow | Slow-motion egress trials |
| `temporal` | temporal_only | Temporal delay manipulation only |
| `overlap` | overlap_only | Spatial overlap manipulation only |
| `egress+overlap` | overlap_x_egress | Combined egress + overlap |
| `egress+temporal` | temporal_x_egress | Combined egress + temporal |
| `mass+size` | size_x_mass | Combined mass + size (no egress) |
| `mass+size_slow` | size_x_mass_slow | Slow-motion mass+size |
| `mass` | (derived from mass != 1.0 in size_x_mass) | Pure mass manipulation subset |
| `size` | (derived from size != 1.0 in size_x_mass) | Pure size manipulation subset |

---

## Slow Trial Identification

Slow trials have `fixed_speed_factor = 0.5` (half-speed animation). They are identified by:

- **By condition_group:** `egress_only_slow`, `size_x_mass_slow`
- **By path_number:** 74-80
- **By run_index:** 87-96

**Purpose:** Slow trials test whether slowing animation changes prediction accuracy or confidence.

---

## Control Trial Types

### control_natural_physics_start (Baseline)
- **Path numbers:** 0-5
- **Run indices:** 0-5
- **Purpose:** Baseline physics (no manipulations) at experiment start
- **Position:** First 6 trials per participant

### control_natural_physics_end (Baseline End)
- **Path numbers:** 70-73
- **Run indices:** 81-84
- **Purpose:** Baseline physics at experiment end
- **Position:** Near end of experiment (for learning effect comparison)

---

## Michotte Angle

The `michotte_angle` column specifies the starting trajectory angle (in degrees):

| Angle | Description |
|-------|-------------|
| 90 | Vertical approach |
| 75 | 15° from vertical (right) |
| 60 | 30° from vertical (right) |
| -60 | 30° from vertical (left) |
| -75 | 15° from vertical (left) |

**Important:** All 5 angles are sampled across egress_only trials via the `sample_without_replacement` strategy in config_v5.json.

---

## Missing Stimuli Limitation

The experiment_design.xlsx has 97 rows, but batch_data.npy only has 81 paths. **16 run_indices were never generated as stimuli.**

### Missing run_indices

| run_index | condition_group | michotte_angle | Impact |
|-----------|-----------------|----------------|--------|
| 57 | overlap_x_egress | -60° | Missing -60° for this condition |
| 59 | overlap_x_egress | 60° | (duplicate 60° still available) |
| 24 | temporal_x_egress | 60° | (duplicate 60° still available) |
| 80 | temporal_x_egress | -60° | Missing -60° for this condition |
| 13, 31 | egress_only | -60°, 60° | (other -60°, 60° still available) |
| 11, 14, 63, 66, 67 | size_x_mass | NaN | 5 fewer mass+size trials |
| 85, 86 | control_natural_physics_end | 75° | 2 fewer end-baseline trials |
| 93 | egress_only_slow | 60° | 1 fewer slow egress trial |
| 94, 95 | size_x_mass_slow | NaN | 2 fewer slow mass+size trials |

### Consequence

- `overlap_x_egress` and `temporal_x_egress` have only 4 michotte angles (-75°, 60°, 75°, 90°)
- Other conditions have all 5 angles (-75°, -60°, 60°, 75°, 90°)
- **This is a stimulus generation limitation, not a data pipeline bug**



## Current Data State (2026-01-08, Post Quality Filtering)

### human_data_cleaned.csv

| Metric | Value |
|--------|-------|
| Participants | 124 |
| Total Trials | 14,663 |
| Path Numbers | 0-80 (81 unique) |
| Condition Groups | 10 distinct values |
| Subconditions | 7 distinct values (analysis level) |

### Subcondition Distribution (After Quality Filtering)

| subcondition | Trial Count |
|--------------|-------------|
| control_start | 3,141 |
| egress | 3,817 |
| egress+overlap | 1,106 |
| egress+temporal | 1,084 |
| mass+size | 2,252 |
| overlap | 1,439 |
| temporal | 1,824 |
| **Total** | **14,663** |

### Quality Filtering Applied

| Filter | Threshold | Trials Excluded |
|--------|-----------|-----------------|
| FrameRate | ≤30 Hz | 0 (already filtered) |
| Error outliers | 2.5 SD (level-specific) | 353 (2.3%) |
| RT outliers | 3.0 SD (level-specific) | 184 (1.2%) |
| **Total excluded** | | **537 (3.5%)** |

---

## Quality Filtering (S01_03_apply_quality_filters.py)

### Overview

Three-stage quality filtering removes participants with technical issues and extreme trial responses:

1. **Participant-level (FrameRate)**: Exclude participants with low display refresh rates (choppy animations)
2. **Trial-level Error (Outliers)**: Remove extreme error responses using level-specific z-score filtering
3. **Trial-level RT (Outliers)**: Remove extreme reaction time responses using level-specific z-score filtering

### FrameRate Filtering

Participants with display frameRate ≤30 Hz are excluded because:
- Low frameRate causes choppy/stuttering animations
- Smooth physics perception requires adequate refresh rates
- Median frameRate is ~60 Hz; exclusions are at 3.8-30 Hz (5 participants typically)

FrameRate data is extracted from raw PsychoPy files and stored in `participant_framerate_timing.csv`.

### Why Level-Specific Trial Filtering?

**Problem with subcondition-pooled filtering:**
- Error variance naturally increases with manipulation magnitude (|egress|=15° has higher SD than |egress|=4.5°)
- Pooling all levels into one z-score distribution disproportionately excludes high-magnitude trials
- This selectively removes "counter-example" trials (high HQ participants with negative errors at 15°)
- Result: Artificially inflated positive correlations

**Level-specific filtering solves this:**
- Z-scores computed within each level (e.g., egress=-15° filtered separately from egress=-4.5°)
- Each level's distribution is treated fairly based on its own variance
- Balanced exclusion rates across magnitude levels

### Usage

```bash
# Default: 30 Hz frameRate filter + 2.5 SD trial filter
python scripts/pipeline/S01_03_apply_quality_filters.py

# Preview changes (dry run)
python scripts/pipeline/S01_03_apply_quality_filters.py --dry-run

# Custom thresholds
python scripts/pipeline/S01_03_apply_quality_filters.py --min-framerate 30 --threshold 2.5

# Disable frameRate filter
python scripts/pipeline/S01_03_apply_quality_filters.py --min-framerate 0
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--min-framerate` | 30 | Exclude participants with frameRate ≤ this value (Hz) |
| `--threshold` | 2.5 | SD threshold for error outlier exclusion |
| `--rt-threshold` | 3.0 | SD threshold for RT outlier exclusion (0 to disable) |
| `--dry-run` | False | Preview changes without modifying files |

### Default Settings

- **FrameRate threshold:** 30 Hz
- **Error outlier threshold:** 2.5 SD (level-specific, pooled egress)
- **RT outlier threshold:** 3.0 SD (level-specific, pooled egress)
- **Expected exclusions:** ~350 error outliers (2.3%), ~180 RT outliers (1.2%)

### Output Files

| File | Description |
|------|-------------|
| `human_data_cleaned.csv` | Updated with filtered data |
| `human_data_cleaned_backup.csv` | Backup of original data |
| `quality_filter_log.csv` | Log of exclusions with metadata |
| `participant_framerate_timing.csv` | FrameRate and timing data per participant |

---

## Scripts Reference (Consolidated 2026-02-10)

All scripts reside in `scripts/pipeline/` with stage-based naming: `S{stage:02d}_{seq:02d}_{name}.py`.

| Script | Purpose | Key Operations |
|--------|---------|----------------|
| `S01_01_extract_raw_data.py` | Extract raw data, scales | Raw CSVs -> human_data_raw.csv |
| `S01_02_prepare_cleaned_data.py` | Data preparation | Physics merge, errors, HQ -> human_data_cleaned.csv |
| `S01_03_apply_quality_filters.py` | Quality filtering | Level-specific outlier removal |
| `S02_02_hq_pca_clustering.py` | HQ generation | Raw scales -> HQ composite + clusters |

### GLMM/MLM Analysis Scripts (Stage 5)

#### Frequentist GLMM

| Script | Purpose | Key Operations |
|--------|---------|----------------|
| `S05_02_glmm_assumption_checks.py` | Heteroscedasticity diagnostics | Levene's test, Bartlett's test, variance ratios |
| `S05_03_glmm_hq_outcome.py` | Frequentist GLMM: HQ x Level -> Error/Confidence | Simple slopes at each level |

#### Bayesian GLMM (Stage 6) - Optional Stage

**Pipeline Integration:** Gated by `--bayesian` flag in `00_run_pipeline.py`

| Script | Purpose | Runtime | Conditions |
|--------|---------|---------|------------|
| `S06_01_bayesian_glmm_hq_outcome.py` | Bayesian GLMM: HQ x Level -> Error | ~30-60 min | 6 conditions |
| `S06_02_bayesian_metacognition.py` | Bayesian GLMM: HQ x Level -> Confidence | ~30-60 min | 6 conditions |
| `S06_03_bayesian_bivariate.py` | Bayesian per-level: Error x HQ -> Confidence | ~30-60 min | 19 models |
| `S06_04_bayesian_latent_class.py` | Bayesian latent class mixture | ~30-60 min | Selected conditions |

**Total Bayesian Runtime:** ~2-3 hours for all Stage 6 scripts

**Key Features:**
- Models level-specific residual variance directly using PyMC
- Provides posterior credible intervals (not just p-values)
- Addresses discrepancy between OLS and frequentist GLMM
- Confirms effects at specific levels (e.g., egress |15| P(b>0) = 95.7%)
- Output: `figures/v5/by_subcondition/{condition}/bayesian_glmm/`, `data/human_v5/analysis_outputs/bayesian_glmm/`

**Pipeline Usage:**
```bash
# Run full pipeline with Bayesian analyses
python scripts/pipeline/00_run_pipeline.py --bayesian

# Run paper figures + Bayesian
python scripts/pipeline/00_run_pipeline.py --paper-only --bayesian
```

---

## HQ (Hallucinatory Quotient) Pipeline

**IMPORTANT:** The HQ pipeline is designed to avoid circular dependencies.

### Data Flow

```
Raw scale files (from S01_01_extract_raw_data.py):
  pdi_scale_FULL.csv  --|
  caps_scale_FULL.csv --|---> S02_02_hq_pca_clustering.py
  spq_scale_FULL.csv  --|                |
                                         v
                        hallucinatory_quotient_scores.csv
                                         |
                                         v
                        S01_02_prepare_cleaned_data.py (merges HQ into cleaned data)
                                         |
                                         v
                        human_data_cleaned.csv (with HQ columns)
```

### Key Design Principle

The HQ script (`S02_02_hq_pca_clustering.py`) **ALWAYS** computes HQ scores from the raw `*_scale_FULL.csv` files, never from `human_data_cleaned.csv`. This prevents circular dependencies where:

1. HQ scores would be read from cleaned data
2. But cleaned data was created by merging HQ scores
3. Leading to potential data integrity issues

### HQ Output Columns

| Column | Description |
|--------|-------------|
| `HQ_composite` | Sum of 12 z-scored subscales (continuous measure) |
| `HQ_median_split` | Median split: "High HQ" / "Low HQ" |
| `cluster_k2` | K=2 cluster assignment (0 or 1) |
| `cluster_k2_label` | K=2 label: "High HQ" / "Low HQ" (based on mean HQ) |
| `cluster_k3` | K=3 cluster assignment (0, 1, or 2) |
| `cluster_k3_label` | K=3 label: "High HQ" / "Medium HQ" / "Low HQ" |
| `cluster_label` | Default cluster label (same as cluster_k2_label) |

### Cluster Assignment Logic

Cluster labels are assigned based on the mean `HQ_composite` score of each cluster:
- The cluster with higher mean HQ_composite -> "High HQ"
- The cluster with lower mean HQ_composite -> "Low HQ"

This ensures consistent labeling regardless of the arbitrary cluster number assigned by k-means.

---

## Validation Checklist

Before analysis, verify:

- [ ] condition_group has 10 distinct values (including slow/end)
- [ ] subcondition has 12 distinct values
- [ ] Paths 70-73 have condition_group = control_natural_physics_end
- [ ] Paths 74-79 have condition_group = egress_only_slow
- [ ] Path 80 has condition_group = size_x_mass_slow
- [ ] michotte_angle has 5 values for egress subcondition

```python
# Quick validation check
assert df['condition_group'].nunique() >= 10
assert df['subcondition'].nunique() >= 10
assert len(df[df['condition_group'] == 'egress_only_slow']) > 0
assert len(df[df['condition_group'] == 'control_natural_physics_end']) > 0
```

---

## Pipeline Runtime Estimates

Pipeline execution time varies based on mode and included stages:

### Default Pipeline (No Bayesian)

```bash
python scripts/pipeline/00_run_pipeline.py
```

- **Total Runtime:** ~15-30 minutes
- **Scripts:** All analysis scripts except Bayesian (Stage 6)
- **Use case:** Standard analysis, figure regeneration

### Paper-Only Pipeline (No Bayesian)

```bash
python scripts/pipeline/00_run_pipeline.py --paper-only
```

- **Total Runtime:** ~10-20 minutes
- **Scripts:** Subset of paper-critical scripts only
- **Use case:** Quick paper figure regeneration

### Full Pipeline + Bayesian

```bash
python scripts/pipeline/00_run_pipeline.py --bayesian
```

- **Total Runtime:** ~2.5-3.5 hours
- **Breakdown:**
  - Standard analysis: ~15-30 minutes
  - Bayesian stage (Stage 6): ~2-3 hours
- **Use case:** Full reproducibility with Bayesian inference

### Paper-Only + Bayesian

```bash
python scripts/pipeline/00_run_pipeline.py --paper-only --bayesian
```

- **Total Runtime:** ~2-3 hours
- **Breakdown:**
  - Paper figures: ~10-20 minutes
  - Bayesian stage (Stage 6): ~2-3 hours
- **Use case:** Paper figures + rigorous Bayesian inference

### Per-Script Bayesian Estimates

| Script | Runtime | Notes |
|--------|---------|-------|
| `S06_01_bayesian_glmm_hq_outcome.py --all` | 30-60 min | 6 conditions, 2000 samples/chain |
| `S06_02_bayesian_metacognition.py --all` | 30-60 min | 6 conditions, 2000 samples/chain |
| `S06_03_bayesian_bivariate.py --all` | 30-60 min | 19 per-level models |
| `S06_04_bayesian_latent_class.py --all` | 30-60 min | Selected conditions |

**Note:** Bayesian scripts have extended timeout (2 hours per script) in pipeline to handle MCMC sampling.

### Factors Affecting Runtime

- **MCMC samples:** `--samples 4000` doubles runtime vs default 2000
- **Hardware:** Multi-core CPU improves PyMC sampling (4 chains in parallel)
- **Condition selection:** Single condition (~5-10 min) vs --all (~30-60 min)

---

## See Also

- `CLAUDE.md` - Quick reference for condition filtering
- `V5_PIPELINE_GUIDE.md` - Full pipeline documentation
- `TECHNICAL_DEEP_DIVE_PHYSICS_CONDITIONS_BUG.md` - Historical bug details
