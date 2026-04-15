# Physics Dev - Documentation Index

**Last Updated:** 2025-01-19

Welcome to the physics_dev project documentation. This folder contains all documentation organized into thematic subfolders for easy navigation.


## Documentation Structure

Documentation is organized into 5 main folders:

### [00_current_todos/](00_current_todos/)
**Active project tracking and critical bug documentation**

Critical reading:
- `PROJECT_TODOS.md` - Current work items and project status
- `VALIDATION_PROTOCOL.md` - Data validation checklist
- `UPDATING_SCRIPTS_TO_CORRECTED_DATA.md` - Script update guide
- `METHODS_SECTION_TEMPLATE.md` - Ready-to-use methods tex
---

### [01_project_protocol/](01_project_protocol/)
**Setup, configuration, and technical implementation**

Contents:
- `CONFIG_SYSTEM_GUIDE.md` - How to configure experiments
- `SCALE_SCORING_REFERENCE.md` - PDI, CAPS, SPQ scoring methodology
- `INTEGRATION_SUMMARY.md` - System architecture and integrations

**Use when:**
- Setting up the project
- Configuring new experiments
- Understanding system architecture
- Implementing scale scoring
- Debugging technical issues

---

### [02_pipeline_guide/](02_pipeline_guide/)
**How to run analyses and reproduce results**

Contents:
- `V5_PIPELINE_GUIDE.md` - Main pipeline documentation (START HERE for analysis)
- `QUICK_REFERENCE.md` - Common tasks and commands
- `README.md` - Pipeline overview and navigation

**Use when:**
- Running the analysis pipeline
- Reproducing results
- Understanding data processing workflow
- Troubleshooting pipeline errors

---

### [03_methods_reference/](03_methods_reference/)
**Formulas, statistical methods, and technical details**

Contents:
- `metric_interpretation.md` - **CRITICAL** Error metric formulas and warnings
- `SLOW_TRIALS_SEPARATION.md` - Slow trial handling methodology
- `README.md` - Complete methods index

**Use when:**
- Calculating error metrics
- Writing methods sections
- Interpreting statistical results
- Validating calculations
- Understanding formulas

**WARNING:** Read `metric_interpretation.md` before analyzing error data!

---

### [04_scientific_reports/](04_scientific_reports/)
**Results, findings, and publication materials**

Contents:
- `V5_SCIENTIFIC_REPORT.md` - Main scientific report (Markdown)
- `V5_SCIENTIFIC_REPORT.tex` - LaTeX version for publication
- `V5_RESULTS_REPORT.md` - Concise results summary
- `FINAL_DATA_REPORT.md` - Data quality report
- `references.bib` - Bibliography

**Use when:**
- Preparing manuscripts
- Presenting results
- Writing progress reports
- Checking statistics

**NOTE:** All reports need updating with corrected physics data (as of 2025-01-19)

---

## Quick Start Guide

### New to the Project?
1. Read `00_current_todos/README_PHYSICS_CORRECTION.md` - Understand the critical data fix
2. Read `02_pipeline_guide/V5_PIPELINE_GUIDE.md` - Understand the analysis workflow
3. Read `03_methods_reference/metric_interpretation.md` - Understand error metrics
4. Check `00_current_todos/PROJECT_TODOS.md` - See current status

### Running Analyses?
1. Verify you have corrected data: `data/human_v5/human_data_cleaned.csv`
2. Follow `02_pipeline_guide/V5_PIPELINE_GUIDE.md`
3. Use `02_pipeline_guide/QUICK_REFERENCE.md` for common commands
4. Validate results with `00_current_todos/VALIDATION_PROTOCOL.md`

### Writing Methods?
1. Use `00_current_todos/METHODS_SECTION_TEMPLATE.md` as starting point
2. Reference formulas from `03_methods_reference/metric_interpretation.md`
3. Cite scales from `01_project_protocol/SCALE_SCORING_REFERENCE.md`

### Understanding Results?
1. See `04_scientific_reports/V5_SCIENTIFIC_REPORT.md` for complete findings
2. See `04_scientific_reports/V5_RESULTS_REPORT.md` for quick summary
3. Figures are in `figures/v5/` (organized by analysis type)
4. Note: Statistics need updating with corrected physics data

---

## Key Data Files

### Primary Data (Use These)
- **`data/human_v5/human_data_cleaned.csv`** - Main analysis dataset
  - Contains actual physics conditions (egress, temporal, overlap, mass, size)
  - Contains design conditions (design_egress, design_temporal, etc.)
  - Contains all scale scores (PDI, CAPS, SPQ)
  - Contains error metrics

- **`data/human_v5/publication_data.csv`** - Publication-ready dataset
  - Subset of cleaned data
  - Formatted for data sharing
  - Includes data dictionary

### Scale Data
- `data/human_v5/pdi_scale_FULL.csv` - PDI raw responses
- `data/human_v5/caps_scale_FULL.csv` - CAPS raw responses
- `data/human_v5/spq_scale_FULL.csv` - SPQ raw responses

### Task Data
- `data/task_v5/batch_data.npy` - Ground-truth physics conditions
- `data/task_v5/experiment_design.xlsx` - Original experimental design

### Reference Data
- `data/hallucinatory_quotient_scores.csv` - HQ cluster assignments

---

See `03_methods_reference/metric_interpretation.md` for complete details.

### Physics Conditions
- **Baseline:** No violations (egress=0, temporal=0, overlap=0)
- **Egress:** Deflection angle (0°, ±4.5°, ±7.5°, ±15°)
- **Temporal:** Timing manipulations
- **Overlap:** Spatial overlap manipulations
- **Mass:** Mass ratio manipulations
- **Size:** Size ratio manipulations

**CRITICAL:** Use actual physics conditions, not design conditions!

### Psychometric Scales
- **PDI (Peters Delusion Inventory):** Delusion proneness
- **CAPS (Creative Achievement and Productive Schizotypy):** Positive schizotypy
- **SPQ (Schizotypal Personality Questionnaire):** Schizotypal traits

See `01_project_protocol/SCALE_SCORING_REFERENCE.md` for scoring details.

### Hallucinatory Quotient (HQ)
Composite measure based on clustering across 12 subscales (PDI, CAPS, SPQ).
- High HQ cluster (n=9 participants)
- Low HQ cluster (n=9 participants)

---

## Directory Structure

```
docs/
├── README.md                    (this file)
│
├── 00_current_todos/            Physics bug docs & active work
│   ├── README_PHYSICS_CORRECTION.md
│   ├── TECHNICAL_DEEP_DIVE_PHYSICS_CONDITIONS_BUG.md
│   ├── PROJECT_TODOS.md
│   ├── VALIDATION_PROTOCOL.md
│   ├── UPDATING_SCRIPTS_TO_CORRECTED_DATA.md
│   └── METHODS_SECTION_TEMPLATE.md
│
├── 01_project_protocol/         Setup & configuration
│   ├── README.md
│   ├── CONFIG_SYSTEM_GUIDE.md
│   ├── SCALE_SCORING_REFERENCE.md
│   └── INTEGRATION_SUMMARY.md
│
├── 02_pipeline_guide/           How to run analyses
│   ├── README.md
│   ├── V5_PIPELINE_GUIDE.md
│   └── QUICK_REFERENCE.md
│
├── 03_methods_reference/        Formulas & methods
│   ├── README.md
│   ├── metric_interpretation.md
│   └── SLOW_TRIALS_SEPARATION.md
│
├── 04_scientific_reports/       Results & findings
│   ├── README.md
│   ├── V5_SCIENTIFIC_REPORT.md
│   ├── V5_SCIENTIFIC_REPORT.tex
│   ├── V5_RESULTS_REPORT.md
│   ├── FINAL_DATA_REPORT.md
│   └── references.bib
│
└── legacy/                      Old/deprecated docs
    ├── V4_* documentation
    ├── Deprecated analysis docs
    └── Historical files
```

---

## Output Locations

### Figures
```
figures/v5/
├── by_subcondition/        By-condition performance plots
│   ├── egress/
│   ├── overlap/
│   ├── temporal/
│   ├── mass/
│   └── size/
├── regressions/            Scale regression plots
│   ├── caps/
│   ├── pdi/
│   └── spq/
├── panels/                 Multi-panel publication figures
└── mouse_metrics/          Mouse tracking analyses
```

### Data Outputs
- Processed data: `data/human_v5/`
- Analysis outputs: `data/human_v5/analysis_outputs/`

---

## Common Workflows

### Complete Analysis Pipeline
```bash
# 1. Verify data
ls data/human_v5/human_data_cleaned.csv

# 2. Run pipeline (see 02_pipeline_guide/V5_PIPELINE_GUIDE.md)
python scripts/pipeline/00_run_pipeline.py
# Or run individual stages: python scripts/pipeline/S01_01_extract_raw_data.py

# 3. Validate results
# Follow docs/00_current_todos/VALIDATION_PROTOCOL.md
```

### Quick Results Check
```bash
# See V5_RESULTS_REPORT.md for summary statistics
# Check figures/v5/panels/ for key visualizations
```

### Manuscript Preparation
```bash
# 1. Use 00_current_todos/METHODS_SECTION_TEMPLATE.md
# 2. Update with corrected data statistics
# 3. Export figures from figures/v5/
# 4. Use references from 04_scientific_reports/references.bib
```

---

## Important Warnings

**Data Integrity:**
- ALWAYS use `human_data_cleaned.csv` (corrected physics conditions)
- NEVER use pre-2025-01-19 results without verification
- READ physics correction docs before analyzing

**Error Metrics:**
- Use `error_from_physics_winsorized` for primary analyses
- DO NOT use `error_raw_directional` (deprecated)
- READ `metric_interpretation.md` before calculating

**Validation:**
- Run validation protocol on all new analyses
- Check physics condition correctness
- Verify metric calculations

---

## Getting Help

### Documentation Questions
1. Check the README in the relevant subfolder
2. Search for keywords in TECHNICAL_DEEP_DIVE or PIPELINE_GUIDE
3. Check PROJECT_TODOS.md for known issues

### Analysis Questions
1. See 02_pipeline_guide/V5_PIPELINE_GUIDE.md
2. Check 02_pipeline_guide/QUICK_REFERENCE.md
3. Review 03_methods_reference/

### Technical Questions
1. See 01_project_protocol/ for setup/configuration
2. Check INTEGRATION_SUMMARY.md for architecture
3. Review validation scripts in validation/

---

## Legacy Documentation

Older documentation is archived in `legacy/`:
- V4-specific pipelines and analyses
- Deprecated methods and scripts
- Historical todo lists and notes
- Old plot inventories

Most legacy content is superseded by current V5 documentation.


## Citation

When publishing results from this project, please cite:
- Psychometric scales (PDI, CAPS, SPQ) - see references.bib
- Physics simulation framework
- This repository (DOI pending)

---

## Contact

For questions about this project, contact project PIs (see main repository README).
