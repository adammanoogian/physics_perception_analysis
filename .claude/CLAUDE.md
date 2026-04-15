# Claude Code Instructions - Physics Dev

**Project**: Physics Intuition Study Analysis Pipeline
**Version**: V5 (human behavioral data)

---

## Running Code

```bash
cd "C:\Users\aman0087\Documents\Github\physics_dev"
C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/pipeline/{script}.py
```

Full pipeline: `C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/pipeline/00_run_pipeline.py`

Quality filters (run BEFORE analysis): `C:/Users/aman0087/AppData/Local/miniforge3/envs/ds_env/python.exe scripts/pipeline/S01_03_apply_quality_filters.py`

---

## Key Paths

| Purpose | Path |
|---------|------|
| Main data (filtered) | `data/human_v5/human_data_filtered.csv` |
| Main data (unfiltered) | `data/human_v5/human_data_cleaned.csv` |
| HQ scores | `data/hallucinatory_quotient_scores.csv` |
| Stimulus config | `data/task_v5/config_v5.json` |
| Pipeline scripts | `scripts/pipeline/` |
| Validation scripts | `scripts/validation/` |
| Production figures | `figures/v5/` |
| Validation figures | `figures/validation/` |
| Config | `scripts/utils/analysis_config.py` |
| Utilities | `scripts/utils/analysis_utils.py` |

**External dependency**: `physicsTask` is a separate pip-installable package ([GitHub](https://github.com/adammanoogian/physicsTask)). Install with `pip install -e ../physicsTask` for development.

---

## Reference Docs

For detailed information beyond what's in this file, consult:

| Doc | Contents |
|-----|----------|
| `docs/02_pipeline_guide/SCRIPT_CLI_REFERENCE.md` | CLI usage for all scripts |
| `docs/02_pipeline_guide/FIGURE_OUTPUT_MAPPING.md` | Script → output file mapping |
| `docs/02_pipeline_guide/DATA_PIPELINE_ARCHITECTURE.md` | Pipeline architecture, data flow, condition groups |
| `docs/03_methods_reference/DATA_ORGANIZATION_REFERENCE.md` | Data files, column names, directory structure |

---

## Manuscript Rules

- **NEVER add or modify entries in `manuscript/references.bib`**. Bibliography management is done manually by the authors.
- The Quarto manuscript (`manuscript/manuscript.qmd`) should read statistics from analysis output CSVs, not hardcode values. This is the point of using Quarto.

---

## Validation Workflow

### Development Stage
1. Create scripts in `scripts/validation/` with `WIP_` prefix
2. Output figures to `figures/validation/` with `DRAFT_` prefix
3. Output data to `data/human_v5/analysis_outputs/validation/`

### Naming Conventions
- Scripts: `WIP_{description}_{date}.py`
- Figures: `DRAFT_{description}.png`

### Promotion to Production
When told "promote to production":
1. Remove `WIP_` prefix from script name
2. Move script to `scripts/pipeline/` with stage-based prefix (e.g., `S05_04_new_analysis.py`)
3. Move figures to `figures/v5/` with final names
4. Add to pipeline in `00_run_pipeline.py`
5. Update `FIGURE_OUTPUT_MAPPING.md` and `SCRIPT_CLI_REFERENCE.md`
6. Commit with descriptive message

---

## Critical Data Notes

**ALWAYS USE**: `data/human_v5/human_data_filtered.csv` for all analysis scripts (S02+). This file is produced by S01_03 from `human_data_cleaned.csv`. The unfiltered `human_data_cleaned.csv` is only read by S01_03.

**Sample Sizes** (after quality filtering):
- Full dataset: 121 participants, 9,077 trials
- HQ subset: 111 participants, 8,547 trials

**Participant Filter**: `S01_01_extract_raw_data.py` extracts only Prolific participants (24-char hex IDs) by default. Use `--include-test` to include test/pilot participants.

---

## Condition Groups (Authoritative)

The `condition_group` column is assigned via path_number -> run_index mapping from batch_data.npy. **Never merge on manipulation values alone** - this loses distinctions between normal/slow trials and start/end controls.

| condition_group | Description | Subcondition Mapping |
|-----------------|-------------|---------------------|
| `control_natural_physics_start` | Control at experiment start | → `control_start` |
| `control_natural_physics_end` | Control at experiment end | → `control_end` |
| `egress_only` | Egress manipulation block | → `egress` or `no_manipulation` |
| `egress_only_slow` | Slow-motion egress (0.5x speed) | → `egress_slow` or `no_manipulation` |
| `temporal_only` | Temporal manipulation block | → `temporal` |
| `overlap_only` | Overlap manipulation block | → `overlap` or `no_manipulation` |
| `overlap_x_egress` | Combined overlap + egress | → `egress+overlap` |
| `temporal_x_egress` | Combined temporal + egress | → `egress+temporal` |
| `size_x_mass` | Combined size + mass | → `mass+size` |
| `size_x_mass_slow` | Slow-motion size+mass | → `mass+size_slow` |

`condition_group` = which experimental block; `subcondition` = which manipulation was active. Catch trials within manipulation blocks get `no_manipulation` subcondition.

---

## Subcondition Filtering Standard

**ALWAYS filter by `subcondition` column** when analyzing specific manipulation dimensions.

**DO NOT use** `!= 0` or `!= 1` filtering on manipulation columns.

Baseline values are non-zero for some manipulations:
- `overlap=1.0`, `mass=1.0`, `size=1.0` = no manipulation (baseline)
- `temporal=0`, `egress=0` = no manipulation (baseline)

```python
# CORRECT
df_overlap = df[df['subcondition'] == 'overlap']
df_egress_overlap = df[df['subcondition'] == 'egress+overlap']

# WRONG - includes baseline trials from other conditions
df_overlap = df[df['overlap'] != 0]
```

---

## Trial Type Classification

**is_deviating column**: Boolean indicating whether trial has distinct physics endpoints.

```python
is_deviating = (egress != 0) or (mass != 1.0) or (size != 1.0)
```

| is_deviating | Subconditions | DDM Applicable |
|--------------|---------------|----------------|
| True | egress, egress_slow, mass, size, egress+overlap, egress+temporal, mass+size, mass+size_slow | Yes |
| False | temporal, overlap, no_manipulation, control_start, control_end | No |

For DDM analysis, always filter to `is_deviating == True`.

---

## HQ Scoring

**Authoritative Source**: `data/hallucinatory_quotient_scores.csv`

- `HQ_composite`: Continuous sum of z-scored subscale scores (primary measure)
- k-means clustering on 12 psychometric subscales (4 PDI + 4 CAPS + 4 SPQ)
- **k=3 is exploratory** (use `--include-k3` CLI arg where supported)
- Binary HQ grouping (k=2, High/Low HQ) has been removed; use continuous HQ_composite instead

**Subscale Column Names (CRITICAL)**:
- **PDI**: PDI_Endorsement, PDI_Distress, PDI_Preoccupation, PDI_Conviction
- **CAPS**: CAPS_Endorsement, CAPS_Distress, **CAPS_Intensity**, CAPS_Frequency
  - **IMPORTANT**: Use `CAPS_Intensity` (NOT `CAPS_Intrusiveness`)
- **SPQ**: SPQ_Paranoid, SPQ_Negative, SPQ_Disorganized, SPQ_CognitivePerceptual

---

## Figure Standards

Use configurations from `analysis_config.py`:
- `PLOT_CONFIG` for standard styling
- Error metrics should include endpoint reference lines (violating at y=0, aligned at computed position)
- Always include HQ grouping for scale comparisons
- Use `add_endpoint_reference_lines()` from `analysis_utils.py` for error metric plots

**HQ Axis Z-Scoring**: When plotting HQ composite on the x-axis, always z-score it first:
```python
hq_mean = df['HQ_composite'].mean()
hq_std = df['HQ_composite'].std()
df['HQ_z'] = (df['HQ_composite'] - hq_mean) / hq_std
```
Label axis as "HQ Composite (z-scored)".

---

## Analysis Pipeline Order

Scripts use stage-based naming: `S{stage:02d}_{seq:02d}_{name}.py`

0. **S00** - Stimulus Generation (physicsTask simulation, config in `data/task_v5/`)
1. **S01** - Data Extraction & Cleaning (raw data extraction, cleaning, quality filters, trial covariates)
2. **S02** - Quality Control & HQ Scoring (HQ PCA clustering, attention checks)
3. **S03** - Mouse Tracking (trajectory analysis, metrics)
4. **S04** - Trial Selection (subcondition filtering, correlation analyses)
5. **S05** - Frequentist GLMM (diagnostics, standard+weighted GLMM, summary stats)
6. **S06** - Bayesian (HQ-outcome, metacognition, bivariate, latent class)
7. **S07** - Subcondition (per-subcondition breakdowns)
8. **S08** - Slow Trials & Mouse Trajectories (slow-motion analyses, path plots)
9. **S09** - Learning & Baseline (learning curves, pre/post comparisons)
10. **S10** - Reporting (publication figures, summary tables)

Manual/interactive scripts: `scripts/pipeline/_manual/`
Archived scripts: `scripts/pipeline/_archive/`

**HQ Score Dependency**: `S02_02_hq_pca_clustering.py` must run before any HQ-dependent script (creates `hallucinatory_quotient_scores.csv`).

---

## GLMM/Bayesian Condition Flags

Frequentist GLMM scripts (`S05_02`, `S05_03`) and Bayesian scripts (`S06_01`-`S06_04`) share these CLI condition flags:
- `--egress-mag` / `--egress-signed` / `--mass-size` / `--temporal` / `--overlap`
- `--egress-temporal` / `--egress-overlap` (crossovers, Bayesian S06 scripts only)
- `--all` (run all conditions)
- `--dry-run` (preview mode)
- `--samples N` / `--chains N` (Bayesian S06 scripts)
- `--regression-panels` (add OLS-style panels, Bayesian S06 scripts)
- `--covariates` (add trial-level covariates: `ball_B_speed_z` + trajectory dummies for egress; S06_01 only; requires S01_04 first)

All scripts support `--help` for full usage.
