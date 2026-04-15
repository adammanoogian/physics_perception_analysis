---
phase: 07-error-confidence-metacognition
verified: 2026-02-05T14:30:00Z
status: gaps_found
score: 3/4 must-haves verified
gaps:
  - truth: All MCMC diagnostics pass (R-hat < 1.01, ESS > 400, 0 divergences) for standard conditions
    status: partial
    reason: Diagnostic CSVs contain malformed xarray DataArray strings instead of clean booleans. Code fix exists but CSVs were not regenerated.
    artifacts:
      - path: data/human_v5/analysis_outputs/bayesian_glmm/bayesian_metacog_diagnostics_egress_magnitude.csv
        issue: Boolean columns contain raw xarray DataArray strings making CSV unparseable
      - path: data/human_v5/analysis_outputs/bayesian_glmm/bayesian_metacog_diagnostics_temporal.csv
        issue: Same xarray bug plus temporal 3-frames R-hat=1.014 exceeds 1.01 threshold (tau only)
    missing:
      - Re-run script to regenerate diagnostic CSVs with the bool() fix already in the code
      - All 6 diagnostic CSVs need regeneration
---

# Phase 7: Error->Confidence Metacognition Analysis Verification Report

**Phase Goal:** New Bayesian GLMM Error->Confidence analysis covers all conditions
**Verified:** 2026-02-05
**Status:** gaps_found
**Re-verification:** No -- initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | Script 12.7 runs all 6 conditions via --all flag without errors | VERIFIED | Script exists (1077 lines), get_condition_configs() returns 6 conditions, CLI has --all flag, combined summary CSV has all 6 conditions with 19 level-rows |
| 2 | Each condition produces posterior probabilities for error x HQ interaction | VERIFIED | bayesian_metacog_all_conditions_summary.csv contains beta_error_hq_prob_positive for all 19 levels; values range 0.117 to 0.997 |
| 3 | Regression panels show error->confidence slopes with separate High/Low HQ lines at each level | VERIFIED | Visual inspection of 6 regression panels confirms: X=Error(z-scored), Y=Confidence(normalized), red=High HQ, blue=Low HQ lines with CI bands, P(b_int>0) annotations, scatter of participant means |
| 4 | All MCMC diagnostics pass (R-hat < 1.01, ESS > 400, 0 divergences) for standard conditions | PARTIAL | 18/19 levels pass R-hat < 1.01, temporal 3-frames has R-hat=1.014 (tau only). Diagnostic CSVs are MALFORMED with xarray strings in boolean columns. |

**Score:** 3/4 truths verified (1 partial due to malformed diagnostic CSV output)

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| scripts/analysis/12.7_bayesian_glmm_error_confidence.py | Bayesian GLMM metacognition (min 500 lines) | VERIFIED | 1077 lines, 12 functions, full PyMC model, CLI, no stubs |
| bayesian_metacog_all_conditions_summary.csv | Combined summary | VERIFIED | 20 lines, correct columns with beta_error_hq_prob_positive |
| 12 figure PNGs (2 per condition) | Summary + regression panels | VERIFIED | All exist, 161-351 KB, substantive content confirmed visually |
| 6 simple_slopes CSVs | Per-level posterior estimates | VERIFIED | All exist with correct columns |
| 6 diagnostics CSVs | MCMC diagnostic results | PARTIAL | Exist but contain malformed xarray strings in boolean columns |

### Key Link Verification

| From | To | Via | Status | Details |
|------|-----|-----|--------|---------|
| 12.7 script | human_data_cleaned.csv | pd.read_csv(DATA_PATH) line 934 | WIRED | Correct path |
| 12.7 script | hallucinatory_quotient_scores.csv | pd.read_csv(HQ_PATH) line 935 | WIRED | Correct path |
| 12.7 script | PyMC model | build_metacog_model() line 254 | WIRED | beta_error_hq interaction |
| 12.7 script | Figure output | plt.savefig lines 734, 861 | WIRED | Correct paths |
| 12.7 script | CSV output | save_results() line 589 | WIRED | OUTPUT_DIR correct |

### Requirements Coverage

| Requirement | Status | Blocking Issue |
|-------------|--------|----------------|
| BAYES-09: Create 12.7 script | SATISFIED | None |
| BAYES-10: Run for all 6 conditions | SATISFIED | All 6 conditions in combined summary |
| FIG-03: Generate Bayesian regression panels | SATISFIED | All 12 figures exist with correct content |

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| 12.7 script | 503-508 | Dry-run placeholder | Info | Only in dry-run code path |
| Diagnostic CSVs | All | xarray DataArray strings | Warning | CSVs unparseable |

### Human Verification Required

#### 1. Visual Quality of Regression Panels
**Test:** Open each of the 6 regression panel PNGs and confirm axes, labels, CI bands
**Expected:** Clear separation of High HQ (red) and Low HQ (blue) regression lines
**Why human:** Cannot assess aesthetic quality programmatically

#### 2. Scientific Interpretation Accuracy
**Test:** Compare posterior probabilities in CSV with figure annotations
**Expected:** P(b_int>0) values match beta_error_hq_prob_positive to within rounding
**Why human:** Requires cross-referencing visual annotations with numeric data

### Gaps Summary

One gap identified (partial, not blocking):

**Malformed Diagnostic CSVs:** All 6 per-condition diagnostic CSVs contain raw xarray DataArray string representations in boolean columns (rhat_pass, ess_bulk_pass, ess_tail_pass). The code has the bool() fix at lines 345-357, but CSVs were generated before the fix. Re-running with --all would regenerate clean CSVs. The numeric values are present but multi-line xarray strings corrupt CSV structure.

Additionally, temporal 3-frames shows R-hat=1.014 (tau hyperparameter only, not fixed effects).

The core goal is substantially achieved. The script exists, runs all 6 conditions, produces posterior probabilities, and generates publication-quality regression panels. The diagnostic CSV formatting requires only re-running the existing fixed script.

---

_Verified: 2026-02-05_
_Verifier: Claude (gsd-verifier)_
