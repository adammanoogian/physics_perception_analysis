---
phase: 09-pipeline-integration
plan: 01
subsystem: data-pipeline
tags: [python, pipeline, bayesian, glmm, pymc, argparse, subprocess]

# Dependency graph
requires:
  - phase: 08-summary-visualization-documentation
    provides: Bayesian scripts 12.5-12.8 complete and tested
provides:
  - Pipeline --bayesian flag that gates Bayesian GLMM stage execution
  - Extended run_script() supporting CLI args and custom timeouts
  - Paper manifest including all Bayesian scripts
  - Two-level filtering (stage gating + paper filtering)
affects: [future-pipeline-maintenance, reproducibility, paper-publication]

# Tech tracking
tech-stack:
  added: []
  patterns: [two-level-filtering, optional-stage-gating, CLI-args-passthrough]

key-files:
  created: []
  modified:
    - scripts/data_pipeline/00_run_full_pipeline_v5.py
    - scripts/utils/paper_figures.py

key-decisions:
  - "Stage gating at Level 1 prevents entire Bayesian stage when --bayesian=False"
  - "Paper filtering at Level 2 checks is_paper_script() within executed stages"
  - "Extended timeout (2 hours) for Bayesian scripts to handle PyMC sampling"
  - "Fixed Unicode characters (→, ×) to ASCII for Windows console compatibility"

patterns-established:
  - "Two-level filtering: Stage gating (Level 1) controls which stages run, paper filtering (Level 2) controls which scripts within stages run"
  - "Extra args dict pattern: BAYESIAN_SCRIPT_ARGS maps script names to CLI arguments"
  - "Extended timeout pattern: Scripts can override default TIMEOUT via timeout parameter"

# Metrics
duration: 12min
completed: 2026-02-05
---

# Phase 09 Plan 01: Pipeline Integration Summary

**Pipeline --bayesian flag enables 2-3 hour Bayesian GLMM analyses (12.5-12.8) with --all --regression-panels args, while default pipeline remains fast (~15-30 min)**

## Performance

- **Duration:** 12 min
- **Started:** 2026-02-05T17:17:20Z
- **Completed:** 2026-02-05T17:29:08Z
- **Tasks:** 2
- **Files modified:** 2

## Accomplishments
- Added --bayesian flag to pipeline with two-level filtering (stage gating + paper filtering)
- Extended run_script() to accept extra CLI args and custom timeouts
- Integrated all 4 Bayesian scripts (12.5, 12.6, 12.7, 12.8) into paper manifest
- Created Stage 05b (BAYESIAN GLMM ANALYSES) with correct CLI args and 2-hour timeout

## Task Commits

Each task was committed atomically:

1. **Task 1: Extend run_script() and add --bayesian flag to pipeline** - `bf9f029` (feat)
2. **Task 2: Add Bayesian scripts to paper figures manifest** - `bcb9691` (feat)

## Files Created/Modified
- `scripts/data_pipeline/00_run_full_pipeline_v5.py` - Added --bayesian flag, Stage 05b, extended run_script()
- `scripts/utils/paper_figures.py` - Added 4 Bayesian scripts to PAPER_SCRIPTS list (21 → 25 total)

## Decisions Made

1. **Two-level filtering architecture**
   - Level 1 (stage gating): Entire Bayesian stage skipped when --bayesian=False
   - Level 2 (paper filtering): is_paper_script() filters within executed stages
   - Result: --paper-only alone skips Bayesian stage entirely (Level 1 blocks it)
   - Result: --paper-only --bayesian includes all 4 Bayesian scripts (Level 1 allows, Level 2 passes)

2. **Extended timeout for Bayesian scripts**
   - Default TIMEOUT: 600s (10 min)
   - BAYESIAN_TIMEOUT: 7200s (2 hours)
   - PyMC sampling can take 1-2 minutes per level (19 levels in 12.7 = ~30-40 min)

3. **Fixed Unicode to ASCII**
   - Changed → to "to" and × to "x" in script descriptions
   - Windows console doesn't support Unicode in subprocess output
   - Prevents 'charmap' codec errors during pipeline execution

4. **Extra args dict pattern**
   - BAYESIAN_SCRIPT_ARGS maps script names to their CLI arguments
   - Cleaner than tuples, allows lookup in main loop
   - Only 12.5/12.6/12.7 get --all --regression-panels (12.8 has no CLI args)

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

**Unicode encoding error in Windows console**
- **Issue:** Original script descriptions used → and × characters, causing 'charmap' codec errors
- **Root cause:** Windows console uses cp1252 encoding, can't display Unicode arrows
- **Fix:** Changed all → to "to" and × to "x" in pipeline stage descriptions
- **Verification:** Pipeline --dry-run completes without encoding errors

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

Pipeline integration complete. Bayesian analyses now reproducible via:
- `python 00_run_full_pipeline_v5.py --bayesian` (full pipeline + Bayesian, ~2-3 hours)
- `python 00_run_full_pipeline_v5.py --paper-only --bayesian` (paper figures + Bayesian)

Default pipeline unchanged (~15-30 min) for fast iteration.

All paper figures (25 scripts) reproducible with single command.

Ready for Phase 09 Plan 02 (if exists) or completion of Phase 09.

---
*Phase: 09-pipeline-integration*
*Completed: 2026-02-05*
