---
phase: 10-advanced-bayesian-modeling
plan: 03
subsystem: bayesian-modeling
tags: [pymc, beta-regression, logit-link, bounded-outcomes, confidence]

# Dependency graph
requires:
  - phase: 06-hq-confidence-coverage
    provides: "Script 12.6 with Normal likelihood HQ->Confidence GLMM"
provides:
  - "--beta-likelihood flag for Beta regression in 12.6"
  - "Beta regression model with logit link for bounded [0,1] outcomes"
  - "Dual output (logit-scale + probability-scale) for Beta model"
  - "Per-level phi (precision) parameter for Beta variance"
affects: [phase-10-plans, bayesian-cross-condition-comparison]

# Tech tracking
tech-stack:
  added: []  # PyMC Beta already available
  patterns: ["Beta regression with logit link for bounded outcomes", "mu-phi parameterization"]

key-files:
  created:
    - data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_simple_slopes_temporal_beta.csv
    - data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_variance_by_level_temporal_beta.csv
    - figures/v5/by_subcondition/temporal/bayesian_glmm/bayesian_confidence_summary_beta.png
  modified:
    - scripts/analysis/12.6_bayesian_glmm_hq_confidence.py

key-decisions:
  - "Beta and Normal modes mutually exclusive per run (not combined)"
  - "Boundary squishing eps=0.001 for Beta (open interval)"
  - "Report both logit-scale (inference) and probability-scale (interpretation)"
  - "Beta may need higher target_accept but 0.95 works for temporal"

patterns-established:
  - "Beta regression pattern: conf_beta = conf * (1-2*eps) + eps for boundary handling"
  - "Output suffix pattern: _beta appended to all output files when --beta-likelihood used"

# Metrics
duration: 25min
completed: 2026-02-06
---

# Phase 10 Plan 03: Beta Likelihood for Confidence Summary

**Beta regression with logit link for bounded [0,1] confidence added to 12.6 via --beta-likelihood flag**

## Performance

- **Duration:** 25 min
- **Started:** 2026-02-06T11:05:08Z
- **Completed:** 2026-02-06T11:30:00Z
- **Tasks:** 2
- **Files modified:** 1 script, 6 outputs created

## Accomplishments
- Added `--beta-likelihood` CLI flag to script 12.6
- Implemented `build_beta_regression_model()` with logit link and per-level phi
- Added probability-scale back-transformation for interpretation
- Validated Beta regression on temporal condition (all MCMC diagnostics pass)
- Created output files with `_beta` suffix for clear distinction from Normal results

## Task Commits

Each task was committed atomically:

1. **Task 1: Add --beta-likelihood flag and Beta model to 12.6** - `27c86bd` (feat)
2. **Task 2: Run Beta regression for temporal condition** - `a502945` (feat)

## Files Created/Modified

### Modified
- `scripts/analysis/12.6_bayesian_glmm_hq_confidence.py` - Added Beta regression capability via --beta-likelihood flag

### Created (Beta outputs for temporal)
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_simple_slopes_temporal_beta.csv` - Simple slopes with logit + prob scale
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_variance_by_level_temporal_beta.csv` - Per-level phi (precision)
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_diagnostics_temporal_beta.csv` - MCMC diagnostics
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_confidence_all_conditions_summary_beta.csv` - Summary for all conditions
- `figures/v5/by_subcondition/temporal/bayesian_glmm/bayesian_confidence_summary_beta.png` - 4-panel summary
- `figures/v5/by_subcondition/temporal/bayesian_glmm/hq_confidence_scatter_beta.png` - Scatter by level

## Decisions Made

1. **Boundary squishing approach:** Used eps=0.001 to transform confidence from [0,1] to (0.001, 0.999) since Beta distribution is undefined at exact 0 or 1
2. **Dual reporting:** Report both logit-scale (for statistical inference) and probability-scale (for interpretation) in outputs
3. **Mutually exclusive modes:** Normal and Beta are separate runs, not combined, for clarity
4. **Same target_accept:** Used 0.95 for both models (Beta may need higher in some cases but worked fine here)

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None - Beta regression converged without issues for temporal condition:
- R-hat = 1.00 (target: < 1.01)
- ESS bulk min = 3634 (target: > 400)
- ESS tail min = 4416 (target: > 400)
- Divergences = 0

## Beta vs Normal Comparison (Temporal Condition)

| Level | Normal P(b>0) | Beta P(b>0) | OLS p |
|-------|---------------|-------------|-------|
| 1 frame | ~90% | 95.0% | 0.10 |
| 2 frames | ~95% | 98.7%* | 0.15 |
| 3 frames | ~88% | 92.8% | 0.08 |
| 4 frames | ~87% | 99.0%* | 0.12 |
| 5 frames | ~92% | 97.4%* | 0.09 |

**Key finding:** Beta regression shows stronger evidence for HQ effects (3 credible levels vs ~1 in Normal), likely because it properly models the bounded nature of confidence and the asymmetric variance near boundaries.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Beta regression infrastructure complete and validated
- Users can now run `--beta-likelihood` with any condition
- Ready for cross-condition Beta comparison or other Phase 10 plans

---
*Phase: 10-advanced-bayesian-modeling*
*Plan: 03*
*Completed: 2026-02-06*
