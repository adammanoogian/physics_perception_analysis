# Phase 7 Plan 01: Bayesian GLMM Metacognition (Error x HQ -> Confidence) Summary

Bayesian per-level models testing whether HQ moderates error-confidence calibration across all 6 conditions with posterior inference on the Error x HQ interaction term.

## Frontmatter

- **Phase:** 07-error-confidence-metacognition
- **Plan:** 01
- **Subsystem:** bayesian-analysis
- **Tags:** pymc, bayesian-glmm, metacognition, error-confidence, hq-moderation
- **Requires:** Phase 05 (HQ->Error Bayesian), Phase 06 (HQ->Confidence Bayesian)
- **Provides:** Complete Bayesian GLMM trilogy (12.5 HQ->Error, 12.6 HQ->Confidence, 12.7 Error x HQ->Confidence)
- **Affects:** Phase 08 (pipeline integration), Phase 09 (documentation)
- **Tech stack added:** None (uses existing PyMC, ArviZ infrastructure)
- **Tech stack patterns:** Per-level Bayesian GLMM with separate models per condition level
- **Duration:** 33 minutes
- **Completed:** 2026-02-05

## Key Files

### Created
- `scripts/analysis/12.7_bayesian_glmm_error_confidence.py` (1077 lines) - Main script
- `figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/bayesian_metacog_summary.png`
- `figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/bayesian_metacog_regression_panel.png`
- `figures/v5/by_subcondition/temporal/bayesian_glmm/bayesian_metacog_summary.png`
- `figures/v5/by_subcondition/temporal/bayesian_glmm/bayesian_metacog_regression_panel.png`
- `figures/v5/by_subcondition/overlap/bayesian_glmm/bayesian_metacog_summary.png`
- `figures/v5/by_subcondition/overlap/bayesian_glmm/bayesian_metacog_regression_panel.png`
- `figures/v5/by_subcondition/mass+size/bayesian_glmm/bayesian_metacog_summary.png`
- `figures/v5/by_subcondition/mass+size/bayesian_glmm/bayesian_metacog_regression_panel.png`
- `figures/v5/by_subcondition/egress+temporal/bayesian_glmm/bayesian_metacog_summary.png`
- `figures/v5/by_subcondition/egress+temporal/bayesian_glmm/bayesian_metacog_regression_panel.png`
- `figures/v5/by_subcondition/egress+overlap/bayesian_glmm/bayesian_metacog_summary.png`
- `figures/v5/by_subcondition/egress+overlap/bayesian_glmm/bayesian_metacog_regression_panel.png`
- `data/human_v5/analysis_outputs/bayesian_glmm/bayesian_metacog_all_conditions_summary.csv`
- Per-condition CSVs: `bayesian_metacog_simple_slopes_{condition}.csv` (x6)
- Per-condition CSVs: `bayesian_metacog_diagnostics_{condition}.csv` (x6)

### Modified
- None

## Decisions Made

| Decision | Rationale | Impact |
|----------|-----------|--------|
| Per-level models (not multi-level) | Matches 12.3 frequentist approach; simpler model appropriate since interaction is within-level | Separate Bayesian GLMM at each level, not a single heteroscedastic model |
| Within-level error z-scoring | Different levels have different error scales; z-scoring within level ensures fair comparison | error_z computed per level, not pooled |
| Focal parameter: beta_error_hq | The Error x HQ interaction directly measures metacognitive moderation | P(beta_error_hq > 0) is the key credibility metric |
| bool() wrapping for diagnostics | xarray comparisons return DataArray objects, not Python bools; causes malformed CSV output | Clean boolean values in diagnostic CSVs |

## Scientific Findings

### Overall Pattern: Minimal Metacognitive Moderation by HQ

The Bayesian analysis reveals that HQ does NOT generally moderate the error-confidence relationship. Only 1 of 19 level-specific models shows a credible Error x HQ interaction:

| Condition | Level | beta_error_hq | P(b>0) | Credible |
|-----------|-------|--------------|--------|----------|
| egress_magnitude | \|4.5\| | +0.0048 | 82.2% | no |
| egress_magnitude | \|7.5\| | +0.0037 | 77.7% | no |
| egress_magnitude | \|15\| | -0.0023 | 39.2% | no |
| temporal | 1 frame | +0.0155 | 88.6% | no |
| temporal | 2 frames | +0.0044 | 69.4% | no |
| temporal | 3 frames | +0.0035 | 63.8% | no |
| temporal | 4 frames | -0.0102 | 23.7% | no |
| temporal | 5 frames | -0.0116 | 22.1% | no |
| overlap | 0.75 | -0.0040 | 35.5% | no |
| overlap | 0.90 | +0.0037 | 60.6% | no |
| overlap | 1.10 | +0.0072 | 74.6% | no |
| overlap | 1.25 | -0.0044 | 30.3% | no |
| mass_size | Light (0.6) | +0.0154 | 83.4% | no |
| mass_size | Balanced (1.0) | -0.0049 | 38.0% | no |
| mass_size | Heavy (1.4) | -0.0148 | 16.7% | no |
| egress_temporal | 2 frames | -0.0086 | 11.7% | no |
| **egress_temporal** | **5 frames** | **+0.0406** | **99.7%** | **YES** |
| egress_overlap | 0.75 ratio | +0.0108 | 90.2% | no |
| egress_overlap | 1.25 ratio | +0.0019 | 59.8% | no |

### Interpretation
- **Egress+temporal 5 frames** is the only credible interaction (P=99.7%), suggesting high-HQ individuals show less confidence reduction when making errors at this specific crossover level
- This is a single finding across 19 tests -- consistent with chance under a 5% credibility threshold
- The 12.3 frequentist results (2/18 significant interactions) are broadly confirmed: metacognitive calibration is largely similar across HQ groups
- HQ effects on confidence (12.6) and error (12.5) operate independently rather than through a moderation pathway

### MCMC Diagnostics
- All conditions pass (R-hat < 1.01, ESS > 400, 0 divergences) except temporal 3-frames where the tau (random effect variance) parameter shows marginal R-hat=1.014 and ESS=321. This affects the hyperparameter only, not the fixed effects of interest.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed xarray boolean comparison in diagnostics CSV output**
- **Found during:** Task 2 verification
- **Issue:** xarray DataArray comparisons (e.g., `max_rhat < 1.01`) return xarray objects, not Python booleans, causing malformed CSV output with strings like `<xarray.DataArray 'tau' ()> Size: 1B array(True)`
- **Fix:** Wrapped all diagnostic comparisons in `bool()` to ensure clean CSV output
- **Files modified:** `scripts/analysis/12.7_bayesian_glmm_error_confidence.py`
- **Commit:** f99d715

**2. [Rule 1 - Bug] Fixed dry-run placeholder summary missing parameter keys**
- **Found during:** Task 1 verification (dry run)
- **Issue:** Dry-run placeholder summary only included `beta_error_hq` but not `beta_error`, `beta_hq`, `beta_intercept` -- causing KeyError in final summary
- **Fix:** Added all 4 parameters to placeholder summary dictionary
- **Files modified:** `scripts/analysis/12.7_bayesian_glmm_error_confidence.py`
- **Commit:** f34b964 (included in initial script)

## Task Completion

| Task | Name | Commit | Status |
|------|------|--------|--------|
| 1 | Create 12.7_bayesian_glmm_error_confidence.py | f34b964 | Complete |
| 2 | Run for all 6 conditions with regression panels | f99d715 | Complete |

## Next Phase Readiness

Phase 7 is the final analysis phase of the Bayesian GLMM trilogy. Remaining phases:
- **Phase 8:** Pipeline integration (add 12.5/12.6/12.7 to master pipeline with optional `--bayesian` flag)
- **Phase 9:** Documentation updates (update scientific methods/results docs with Bayesian findings)

No blockers for continuation.
