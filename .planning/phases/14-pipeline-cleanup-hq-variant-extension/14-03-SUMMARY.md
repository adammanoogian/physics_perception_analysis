---
phase: 14-pipeline-cleanup-hq-variant-extension
plan: 03
subsystem: analysis-pipeline
tags: [bayesian, hq-variant, argparse, cli, matplotlib, pymc]

# Dependency graph
requires:
  - phase: 14-pipeline-cleanup-hq-variant-extension
    provides: S06_01 through S06_06 hq-variant support; HQ_VARIANTS list pattern

provides:
  - S06_07_bayesian_halfeye_plots --hq-variant with variant-aware input/output paths
  - S06_07_bayesian_mouse_metrics --hq-variant with variant-aware data loading and outputs
  - S07_02_sublevel_regression_panels --hq-variant with variant-aware output paths
  - S07_04_speed_regression_plots --hq-variant with variant-aware output paths
  - 00_run_pipeline.py without S05 frequentist GLMM stage

affects:
  - phase 15 manuscript preparation (variant runs)
  - any sensitivity analysis using S06_07 or S07 scripts

# Tech tracking
tech-stack:
  added: []
  patterns: [variant-aware path construction (BAYESIAN_DIR / hq_variant if non-default)]

key-files:
  created: []
  modified:
    - scripts/pipeline/S06_07_bayesian_halfeye_plots.py
    - scripts/pipeline/S06_07_bayesian_mouse_metrics.py
    - scripts/pipeline/S07_02_sublevel_regression_panels.py
    - scripts/pipeline/S07_04_speed_regression_plots.py
    - scripts/pipeline/00_run_pipeline.py

key-decisions:
  - "HQ_VARIANTS list placement must be before argparse block in module-level scripts (Python executes top to bottom)"
  - "S05 scripts preserved on disk, only removed from pipeline runner PIPELINE_STAGES"
  - "formula SVG CSV reads use same variant-aware bayesian_dir as sample files"

patterns-established:
  - "Variant-aware paths: X / hq_variant if hq_variant != HQ_composite else X"
  - "HQ_VARIANTS list defined before argparse to enable choices= constraint"

# Metrics
duration: 15min
completed: 2026-04-08
---

# Phase 14 Plan 03: HQ-Variant Extension (S06_07, S07_02, S07_04) + Pipeline Cleanup Summary

**--hq-variant added to S06_07 halfeye plots, S06_07 mouse metrics, S07_02 sublevel regressions, and S07_04 speed plots; all scripts route outputs to variant subdirectories; S05 removed from pipeline runner**

## Performance

- **Duration:** 15 min
- **Started:** 2026-04-08T00:02:43Z
- **Completed:** 2026-04-08T00:17:52Z
- **Tasks:** 3/3
- **Files modified:** 5

## Accomplishments

- S06_07_bayesian_halfeye_plots reads from BAYESIAN_DIR/hq_variant/ for input .npz/.csv files and writes figures to fig_dir/hq_variant/ when variant is non-default
- Formula SVG CSV reads also use variant-aware bayesian_dir path
- S06_07_bayesian_mouse_metrics threads hq_variant through load_data(), z-scores the correct column, routes output CSV and forest plot to variant subdirectories
- S07_02 and S07_04 both accept --hq-variant, merge variant column from HQ_PATH when needed, and route output figures to variant subdirectories
- S05 frequentist GLMM stage removed from PIPELINE_STAGES in 00_run_pipeline.py (scripts preserved on disk)

## Task Commits

1. **Task 1: Add --hq-variant to S06_07 halfeye plots and remove S05 from pipeline** - `f50dcd3` (feat)
2. **Task 2: Add --hq-variant to S07_02 and S07_04** - `3fdc6a8` (feat)
3. **Task 3: Add --hq-variant to S06_07 bayesian mouse metrics** - `aa7d0ee` (feat)

## Files Created/Modified

- `scripts/pipeline/S06_07_bayesian_halfeye_plots.py` - Added HQ_VARIANTS, --hq-variant CLI arg, variant-aware input/output paths in generate_condition() and formula SVG section
- `scripts/pipeline/S06_07_bayesian_mouse_metrics.py` - Added HQ_VARIANTS, --hq-variant CLI arg, load_data(hq_variant) parameter, variant-aware output_dir/figure_dir
- `scripts/pipeline/S07_02_sublevel_regression_panels.py` - Added HQ_VARIANTS (before argparse), --hq-variant arg, HQ_PATH import, merge logic, variant-aware output dirs for panel/RT/crossover figures
- `scripts/pipeline/S07_04_speed_regression_plots.py` - Added HQ_VARIANTS, --hq-variant arg, HQ_PATH import, merge logic, variant-aware output dir
- `scripts/pipeline/00_run_pipeline.py` - Removed S05 FREQUENTIST GLMM stage from PIPELINE_STAGES

## Decisions Made

- HQ_VARIANTS list must be defined before the argparse block in module-level scripts (S07_02, S07_04) because Python evaluates `choices=HQ_VARIANTS` at parse time, not lazily. Fixed ordering issue discovered during testing.
- S05 scripts (S05_02-S05_05) preserved on disk; only the PIPELINE_STAGES entry removed. They remain available for manual analysis runs.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] HQ_VARIANTS defined after argparse block in S07_02**
- **Found during:** Task 2 (S07_02 variant support)
- **Issue:** `NameError: name 'HQ_VARIANTS' is not defined` because argparse block referenced `choices=HQ_VARIANTS` before the list was defined
- **Fix:** Moved HQ_VARIANTS list to above the argparse block
- **Files modified:** scripts/pipeline/S07_02_sublevel_regression_panels.py
- **Verification:** `--hq-variant spq_total` ran successfully
- **Committed in:** 3fdc6a8 (Task 2 commit)

---

**Total deviations:** 1 auto-fixed (1 bug - ordering)
**Impact on plan:** Single ordering fix required; no scope creep.

## Issues Encountered

None beyond the HQ_VARIANTS ordering bug noted above.

## Next Phase Readiness

- All S06 scripts (S06_01 through S06_07) and S07_02/S07_04 now accept --hq-variant
- Ready to run variant sensitivity sweeps (pdi_caps_composite, spq_total, etc.)
- Pipeline runner is streamlined without S05 frequentist GLMM
- Phase 14 is now complete (all PIPE tasks addressed)

---
*Phase: 14-pipeline-cleanup-hq-variant-extension*
*Completed: 2026-04-08*
