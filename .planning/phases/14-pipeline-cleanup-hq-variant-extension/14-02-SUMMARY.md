---
phase: 14-pipeline-cleanup-hq-variant-extension
plan: 02
subsystem: bayesian-analysis
tags: [pymc, hq-variant, sensitivity-analysis, mediation, combined-glmm]

# Dependency graph
requires:
  - phase: 11-hq-variant-computation
    provides: HQ variant columns in hallucinatory_quotient_scores.csv
  - phase: 14-01
    provides: HQ_VARIANTS list in S06_01 (imported by S06_05 and S06_06)
provides:
  - S06_05 --hq-variant CLI flag with variant-aware output routing
  - S06_06 --hq-variant CLI flag with variant-aware output routing
affects: [15-hq-variant-sensitivity-runs, 16-multi-variant-comparison-figures]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "HQ_VARIANTS imported from S06_01 (single source of truth for variant list)"
    - "Variant-aware output routing: OUTPUT_DIR/{variant}/ and FIG_DIR/{variant}/ subdirectories"
    - "hq_col = hq_variant pattern: single variable used throughout data prep functions"
    - "main() accepts hq_variant parameter; argparse in __main__ block passes to main()"

key-files:
  created: []
  modified:
    - scripts/pipeline/S06_05_bayesian_combined_glmm.py
    - scripts/pipeline/S06_06_bayesian_mediation_egress.py

key-decisions:
  - "Import HQ_VARIANTS from S06_01 rather than redefining (DRY, single source of truth)"
  - "S06_06 main() refactored to accept explicit parameters (samples, tune, chains, dry_run, hq_variant) matching S06_05 pattern"
  - "Variant subdirectory routing applies to both CSV outputs and figures"

patterns-established:
  - "HQ variant threading: argparse -> main(hq_variant) -> analyze/prepare functions -> output routing"
  - "Variant-aware output dir constructed once in main() and passed to all save/figure calls"

# Metrics
duration: 6min
completed: 2026-04-07
---

# Phase 14 Plan 02: HQ-Variant Extension for S06_05 and S06_06 Summary

**--hq-variant CLI flag added to combined GLMM (S06_05) and mediation (S06_06), with full call-chain threading and {variant}/ subdirectory output routing**

## Performance

- **Duration:** 6 min
- **Started:** 2026-04-07T21:49:26Z
- **Completed:** 2026-04-07T21:55:22Z
- **Tasks:** 2
- **Files modified:** 2

## Accomplishments
- S06_05 accepts `--hq-variant` with 11-variant choices, threads it to `prepare_combined_data`, routes all CSV and figure outputs to `OUTPUT_DIR/{variant}/` and `FIG_DIR/{variant}/`
- S06_06 accepts `--hq-variant`, threads it to `load_and_prepare_data`, refactored `main()` to accept explicit parameters and routes outputs to variant subdirectories
- Both scripts log "HQ VARIANT: {name}" at startup when non-default variant used; log correlation with HQ_composite for traceability
- Both scripts fully backward compatible (default behavior unchanged when `--hq-variant` omitted)

## Task Commits

Each task was committed atomically:

1. **Task 1: Add --hq-variant to S06_05 (combined GLMM)** - `4e819f0` (feat)
2. **Task 2: Add --hq-variant to S06_06 (mediation)** - `09c4084` (feat)

**Plan metadata:** (docs commit follows)

## Files Created/Modified
- `scripts/pipeline/S06_05_bayesian_combined_glmm.py` - Added HQ_VARIANTS import, hq_variant parameter to prepare_combined_data/analyze_group_outcome/main, variant-aware output routing, --hq-variant argparse
- `scripts/pipeline/S06_06_bayesian_mediation_egress.py` - Added HQ_VARIANTS import, hq_variant to load_and_prepare_data, refactored main() signature, variant-aware output routing, --hq-variant argparse

## Decisions Made
- Imported `HQ_VARIANTS` from `S06_01` in both scripts rather than redefining the list. Keeps the variant list as a single source of truth.
- S06_06's `main()` was refactored from no-parameter (calling `parse_args()` internally) to explicit-parameter signature (`main(samples, tune, chains, dry_run, hq_variant)`), with argparse moved to the `__main__` block. This aligns it with S06_05's pattern and makes the function callable programmatically.
- Variant output subdirectory is constructed once in `main()` (not in every save function), reducing duplication.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None.

## Next Phase Readiness
- S06_03, S06_04, S06_07 still lack `--hq-variant` (Phase 14 remaining plans)
- S06_05 and S06_06 are ready for sensitivity runs with all 11 HQ variants
- Variant outputs will land in `bayesian_glmm/{variant}/` subdirectories, consistent with S06_01 and S06_02

---
*Phase: 14-pipeline-cleanup-hq-variant-extension*
*Completed: 2026-04-07*
