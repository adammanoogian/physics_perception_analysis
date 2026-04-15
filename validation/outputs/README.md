# Validation Outputs Directory

## Purpose

This directory is an **isolated workspace** for all testing, validation, and exploratory analysis work. All experimental outputs MUST go here first before affecting the main analysis pipeline.

## Directory Structure

```
outputs/
├── data/       # Test data outputs, intermediate analyses, validation datasets
├── figures/    # Test plots, exploratory visualizations, diagnostic figures
└── reports/    # Analysis reports, validation summaries, test documentation
```

## Critical Workflow Rules

### ✅ DO: Use validation/outputs/ for

- Testing coordinate transformations
- Debugging data quality issues
- Exploring alternative error metrics
- Validating statistical assumptions
- Prototyping new visualizations
- Investigating participant outliers
- Testing preprocessing changes
- Any exploratory or experimental work

### ❌ DON'T: Write directly to main pipeline directories

- `data/human_v2/` - Only finalized V2 data
- `data/human_v4/` - Only finalized V4 data
- `figures/v2/` - Only finalized V2 plots
- `figures/v4/` - Only finalized V4 plots

## Example Workflow

```bash
# GOOD: Testing in validation/outputs/
python validation/check_coordinates_v4.py \
  --output validation/outputs/figures/coordinate_check.png \
  --data-output validation/outputs/data/coordinate_analysis.csv

# BAD: Directly writing to main pipeline
python validation/check_coordinates_v4.py \
  --output figures/v4/coordinate_check.png  # NEVER DO THIS!
```

## Promotion to Main Pipeline

To move outputs from validation to main pipeline:

1. **Complete testing and validation** in `validation/outputs/`
2. **Document findings** with clear rationale
3. **Wait for explicit approval** to update main directories
4. **Never assume** testing outputs should automatically go to production

Only modify main `data/` or `figures/` directories when **explicitly instructed**.

## File Naming Conventions

Use descriptive names with timestamps or test identifiers:

```
outputs/data/
  ├── coordinate_transform_test_2025-01-15.csv
  ├── error_metric_comparison_v1_v2.csv
  └── participant_outlier_analysis.csv

outputs/figures/
  ├── coordinate_validation_scatter_2025-01-15.png
  ├── error_distribution_comparison.png
  └── outlier_identification_boxplot.png

outputs/reports/
  ├── coordinate_transformation_validation_report.md
  ├── data_quality_assessment_2025-01-15.md
  └── metric_comparison_summary.txt
```

## Cleaning Up

Periodically review and clean up old test outputs:
- Archive successful validations that led to production changes
- Remove obsolete test files
- Keep documentation of important findings

---

**Remember: This directory exists to keep the main analysis pipeline clean and production-ready. When in doubt, output to `validation/outputs/` first!**
