# Scientific Reports - Results & Findings

This folder contains the final outputs of the physics_dev project: scientific reports, results summaries, and publication materials.

---

## Current Contents

### [V5_RESULTS_REPORT.md](V5_RESULTS_REPORT.md) - PRIMARY REPORT

**Comprehensive scientific report with complete analysis pipeline results**

**Contents:**
- Executive Summary
- Sample Characteristics (93 participants after quality filtering)
- Data Quality Filtering Methods
- Experimental Design
- Performance Metrics
- Analysis Domains (17 domains, 275+ visualizations)
- Key Findings
- Technical Notes
- Data Availability
- Analysis Pipeline
- Future Directions
- References

**Last Updated:** 2025-12-17

**Audience:** PIs, collaborators, manuscript preparation

**Use when:**
- Preparing manuscripts
- Presenting results to collaborators
- Understanding complete project findings
- Checking statistical results

---

### [references.bib](references.bib)

**BibTeX bibliography**

Contains citations for:
- Psychometric scales (PDI, CAPS, SPQ)
- Statistical methods
- Prior intuitive physics literature
- Methodological references

**Use with:** LaTeX documents, reference managers

---

### [archive/](archive/)

**Archived/outdated reports**

Contains 10 archived files from earlier versions of the analysis:
- V5_SCIENTIFIC_REPORT.md/tex (superseded by V5_RESULTS_REPORT.md)
- FINAL_DATA_REPORT.md (data quality now in main report)
- LaTeX templates and examples
- Quick reference guides

**Note:** These files are retained for reference but may contain outdated statistics.

---

## Data Quality Filtering Summary

The current analysis uses quality-filtered data:

| Metric | Before Filtering | After Filtering |
|--------|-----------------|-----------------|
| Participants | 117 | 93 |
| Trials | 9,407 | 7,267 |
| Error SD | 0.087 | 0.036 |

**Filtering Method:**
1. **Participant-level:** Remove participants with SD > 2x median (24 excluded)
2. **Trial-level:** Remove outliers > 2.5 SD per subcondition (266 trials excluded)

**Script:** `scripts/data_pipeline/01.6_apply_quality_filters.py`

---

## Report Status

### V5_RESULTS_REPORT.md
- **Status:** Current, complete with quality-filtered data
- **Sections:** Complete (11 sections)
- **Figures:** Generated with corrected physics data
- **Statistics:** Current with quality-filtered dataset (N=93)

---

## Using This Report

### For Manuscript Preparation
1. Use V5_RESULTS_REPORT.md as primary reference
2. Statistics reflect quality-filtered dataset
3. Generate publication figures from `figures/v5/`
4. Export citations from references.bib

### For Progress Reports
1. Use V5_RESULTS_REPORT.md Executive Summary
2. Reference key figures from `figures/v5/panels/`

### For Collaborator Updates
1. Share V5_RESULTS_REPORT.md
2. Include relevant figures
3. Note N=93 after quality filtering

---

## Relationship to Other Documentation

| Documentation | Purpose |
|---------------|---------|
| **Scientific Reports (this folder)** | What we found (results) |
| **Methods Reference** (`docs/03_methods_reference/`) | How we analyzed (formulas, procedures) |
| **Pipeline Guide** (`docs/02_pipeline_guide/`) | How to reproduce analyses |
| **Project Protocol** (`docs/01_project_protocol/`) | Technical implementation |

---

## Figure Integration

All figures referenced in reports are located in:
- `figures/v5/` - All V5 analyses
- Organized by analysis type (by_subcondition, regressions, panels, etc.)

**Figure Status:** Current with quality-filtered dataset

---

## See Also

- **Analysis Config:** `scripts/utils/analysis_config.py`
- **Quality Filtering:** `scripts/data_pipeline/01.6_apply_quality_filters.py`
- **Analysis Pipeline:** `docs/02_pipeline_guide/V5_PIPELINE_GUIDE.md`
- **Current Work:** `docs/00_current_todos/PROJECT_TODOS.md`

---

## Contact

For questions about reports or results, contact project PIs (see main README).
