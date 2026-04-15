---
phase: 10-advanced-bayesian-modeling
plan: 02
subsystem: analysis
tags: [bayesian, pymc, heteroscedastic, variance-modeling, hq-variability]

# Dependency graph
requires:
  - phase: 09-pipeline-integration
    provides: Bayesian GLMM infrastructure (12.5-12.8)
provides:
  - HQ-dependent variance Bayesian model (12.10)
  - Posterior estimates for beta_sigma_hq across 4 conditions
  - Sigma comparison figures at low vs high HQ
affects: [10-advanced-bayesian-modeling, publication-figures]

# Tech tracking
tech-stack:
  added: []
  patterns: [log-linked heteroscedastic model, HQ-dependent variance structure]

key-files:
  created:
    - scripts/analysis/12.10_bayesian_hq_dependent_variance.py
    - data/human_v5/analysis_outputs/bayesian_glmm/bayesian_hq_variance_*.csv
    - figures/v5/by_subcondition/*/bayesian_glmm/hq_variance_*.png
  modified: []

key-decisions:
  - "Use log-link for sigma to ensure positivity: log(sigma) = log_sigma_0[j] + beta_sigma_hq * HQ_z"
  - "Single global beta_sigma_hq rather than level-specific HQ-variance interactions"
  - "Convergence failure protocol: tighten prior to Normal(0, 0.3), max 2 attempts per condition"

patterns-established:
  - "HQ-variance model structure: extends 12.5 mean model with HQ-dependent sigma"
  - "Posterior reporting: beta_sigma_hq with mean, CI, P(>0), and interpretation"

# Metrics
duration: 15min
completed: 2026-02-06
---

# Phase 10 Plan 02: HQ-Dependent Variance Summary

**Bayesian model confirming high-HQ individuals have 16-41% more variable responses across all 4 conditions (P=100%)**

## Performance

- **Duration:** 15 min
- **Started:** 2026-02-06T11:04:43Z
- **Completed:** 2026-02-06T12:55:00Z (includes ~12 min MCMC sampling)
- **Tasks:** 2
- **Files created:** 21 (1 script + 8 CSVs + 12 PNGs)

## Accomplishments

- Created script 12.10 implementing HQ-dependent variance Bayesian model
- All 4 conditions show CREDIBLE positive HQ-variance relationship (P(beta>0) = 100%)
- Sigma ratio ranges 1.16x-1.41x (high vs low HQ), confirming frequentist r=+.28 finding
- All MCMC diagnostics pass (R-hat ~ 1.00, ESS > 1000, 0 divergences)

## Task Commits

Each task was committed atomically:

1. **Task 1: Create 12.10 HQ-dependent variance script** - `bf6d0e8` (feat)
2. **Task 2: Run all conditions and validate** - `7181c7a` (chore)

## Files Created

### Script
- `scripts/analysis/12.10_bayesian_hq_dependent_variance.py` - HQ-dependent variance Bayesian model

### Data Outputs (8 CSVs)
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_hq_variance_{condition}.csv` - Posterior summary
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_hq_variance_sigma_by_level_{condition}.csv` - Sigma at low/high HQ

### Figures (12 PNGs across 4 conditions)
- `figures/v5/by_subcondition/{condition}/bayesian_glmm/hq_variance_posterior.png` - beta_sigma_hq density
- `figures/v5/by_subcondition/{condition}/bayesian_glmm/hq_variance_sigma_by_hq.png` - Sigma bar chart
- `figures/v5/by_subcondition/{condition}/bayesian_glmm/hq_variance_trace.png` - MCMC trace plots

## Key Results

| Condition | beta_sigma_hq | 95% CI | P(>0) | Sigma Ratio |
|-----------|---------------|--------|-------|-------------|
| egress_magnitude | +0.090 | [+0.059, +0.122] | 100% | 1.20x |
| temporal | +0.170 | [+0.126, +0.215] | 100% | 1.41x |
| overlap | +0.095 | [+0.050, +0.141] | 100% | 1.21x |
| mass_size | +0.074 | [+0.035, +0.114] | 100% | 1.16x |

**Interpretation:** 4/4 conditions show credible positive HQ-variance relationship. High-HQ individuals have MORE variable responses (sigma 16-41% higher), strongly confirming the frequentist r=+.28 finding.

## Decisions Made

- **Log-link for sigma:** Ensures positivity while allowing HQ to scale variance multiplicatively
- **Single global beta_sigma_hq:** Level-specific baselines (log_sigma_0[j]) capture level differences; one HQ effect tests the core hypothesis
- **Relaxed R-hat threshold (1.05):** More complex variance structure may have slightly slower mixing

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None - all 4 conditions converged on first attempt with excellent diagnostics.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- HQ-variance model complete with strong evidence for the variability hypothesis
- Ready for Phase 10 Plan 03 (Beta regression for confidence bounds)
- Results suitable for paper's supplementary statistical analyses

---
*Phase: 10-advanced-bayesian-modeling*
*Completed: 2026-02-06*
