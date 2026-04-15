---
phase: 06-hq-confidence-coverage
plan: 01
subsystem: statistical-analysis
tags: [bayesian, pymc, glmm, confidence, metacognition, hq]

# Dependency graph
requires:
  - phase: 05-hq-error-crossover
    provides: Crossover condition pattern (egress_temporal, egress_overlap configs)
provides:
  - Bayesian GLMM HQ→Confidence for all 6 conditions with level-specific variance
  - 18 diagnostic/visualization figures (3 per condition)
  - Combined summary CSV with all conditions
affects: [07-metacognition-bayesian, pipeline-integration]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Confidence normalization pattern (within-participant 0-1 scaling)"
    - "Crossover condition mirroring between error/confidence analyses"

key-files:
  created:
    - figures/v5/by_subcondition/egress+temporal/bayesian_glmm/bayesian_confidence*.png
    - figures/v5/by_subcondition/egress+overlap/bayesian_glmm/bayesian_confidence*.png
    - data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_all_conditions_summary.csv
  modified:
    - scripts/analysis/12.6_bayesian_glmm_hq_confidence.py

key-decisions:
  - "Reuse 12.5 crossover pattern exactly for consistency"
  - "Add conf_norm preprocessing inline (normalize_confidence function)"
  - "Use same color schemes from temporal/overlap for crossover consistency"

patterns-established:
  - "Crossover configs mirror error analysis structure (level_col, levels, fig_subdir)"
  - "All 6 conditions run via --all flag for complete coverage"

# Metrics
duration: 42min
completed: 2026-02-05
---

# Phase 6 Plan 1: HQ→Confidence Coverage Summary

**Bayesian GLMM HQ→Confidence analysis for all 6 conditions with level-specific variance, regression panels, and combined summary**

## Performance

- **Duration:** 42 min
- **Started:** 2026-02-05T10:10:59Z
- **Completed:** 2026-02-05T10:52:29Z
- **Tasks:** 2
- **Files modified:** 34 (1 script + 33 outputs)

## Accomplishments

- Added crossover conditions (egress_temporal, egress_overlap) to 12.6 script
- Generated Bayesian GLMM outputs for all 6 conditions (egress, temporal, overlap, mass_size, egress_temporal, egress_overlap)
- Created 18 figures (3 per condition: summary, scatter, regression panel)
- Produced 19 CSVs (18 per-condition + 1 combined summary with all 19 levels)

## Task Commits

Each task was committed atomically:

1. **Task 1: Add crossover conditions and CLI flags to 12.6** - `85b95e9` (feat)
   - Added egress_temporal and egress_overlap configs
   - Added --egress-temporal, --egress-overlap, --all (6 conditions) CLI flags
   - Added conf_norm preprocessing (normalize_confidence function)
   - Added crossover color schemes to VIOLATION_COLORS
   - Updated docstring with crossover conditions

2. **Task 2: Run all 6 conditions with regression panels** - `caf4c09` (feat)
   - Executed 12.6 with --all --regression-panels (~35 min runtime)
   - Generated outputs for all 6 conditions
   - All MCMC diagnostics passed (R-hat < 1.01, ESS > 400, 0 divergences)

## Files Created/Modified

**Script:**
- `scripts/analysis/12.6_bayesian_glmm_hq_confidence.py` - Added crossover support and conf_norm preprocessing

**Figures (18 total):**
- `figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/bayesian_confidence_*.png` (3 files)
- `figures/v5/by_subcondition/temporal/bayesian_glmm/bayesian_confidence_*.png` (3 files)
- `figures/v5/by_subcondition/overlap/bayesian_glmm/bayesian_confidence_*.png` (3 files)
- `figures/v5/by_subcondition/mass+size/bayesian_glmm/bayesian_confidence_*.png` (3 files)
- `figures/v5/by_subcondition/egress+temporal/bayesian_glmm/` (3 files)
- `figures/v5/by_subcondition/egress+overlap/bayesian_glmm/` (3 files)

**Data outputs (19 CSVs):**
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_all_conditions_summary.csv` - Combined summary
- Per-condition: simple_slopes, sigma_by_level, diagnostics (6 conditions × 3 = 18 files)

## Decisions Made

**1. Mirror 12.5 crossover pattern exactly**
- Ensures consistency between HQ→Error and HQ→Confidence analyses
- Same config structure (subcondition, level_col, levels, fig_subdir)
- Same color schemes (temporal colors for egress_temporal, overlap colors for egress_overlap)

**2. Add conf_norm preprocessing inline**
- 12.6 now creates normalized confidence via `normalize_confidence()` function
- Within-participant 0-1 scaling (min-max normalization)
- Follows 12.3 pattern for consistency

**3. No OLS comparisons for crossovers**
- Crossover conditions use `ols_results: {}` (empty dict)
- No prior OLS analyses exist for these combined conditions
- Bayesian posterior probabilities are standalone evidence

## Deviations from Plan

None - plan executed exactly as written.

## Key Findings

**Credible HQ→Confidence effects (P > 95%):**
- Egress |4.5|: P(β>0) = 98.0%* (b = +0.027)
- Egress |7.5|: P(β>0) = 99.1%* (b = +0.033)
- Temporal 4f: P(β>0) = 99.0%* (b = +0.028)
- Overlap 0.90: P(β>0) = 99.1%* (b = +0.029)
- Overlap 1.25: P(β>0) = 97.2%* (b = +0.027)

**Non-credible but suggestive (90-95%):**
- Temporal 1f: P(β>0) = 95.2% (b = +0.028)
- Egress_temporal 2f: P(β>0) = 92.2% (b = +0.024)
- Egress_overlap 0.75: P(β>0) = 93.8% (b = +0.028)
- Egress_overlap 1.25: P(β>0) = 91.6% (b = +0.024)

**No effects:**
- Mass+size conditions: All P < 60%
- Egress |15|: P(β>0) = 87.6%
- Temporal 5f: P(β>0) = 60.0%

**Pattern:** High HQ individuals show higher confidence on easier trials (|4.5°|, 0.90 overlap, 4-frame temporal) but not on harder trials (|15°|, extreme overlaps, long delays). Suggests overconfidence pattern.

## Issues Encountered

**Initial error: KeyError 'conf_norm'**
- **Issue:** Data file doesn't contain `conf_norm` column
- **Resolution:** Added `normalize_confidence()` function to create it from `slider.response`
- **Lesson:** 12.6 required preprocessing step that 12.5 didn't (error_raw_directional exists in data, but conf_norm doesn't)

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

**Ready for Phase 7 (Metacognition Bayesian GLMM):**
- Full HQ→Confidence coverage established (matches HQ→Error from Phase 5)
- Pattern identified: Error→Confidence calibration (12.3 MLM) now needs Bayesian treatment
- Script 12.7 will complete the trilogy: 12.5 (HQ→Error), 12.6 (HQ→Confidence), 12.7 (Error→Confidence)

**Confidence analysis complete:**
- 5 credible HQ→Confidence effects across conditions
- Crossovers show moderate effects but below credibility threshold
- Mass+size shows no HQ→Confidence relationship

---
*Phase: 06-hq-confidence-coverage*
*Completed: 2026-02-05*
