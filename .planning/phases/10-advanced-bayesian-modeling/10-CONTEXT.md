# Phase 10 Context: Design Decisions

This document captures design decisions made during Phase 10 planning that downstream executor agents should follow.

## Decision 1: Beta Regression as Flag in 12.6 (not new script)

**Date**: 2026-02-06
**Plan affected**: 10-03-PLAN.md

**Decision**: Implement beta regression for bounded [0,1] confidence as a `--beta-likelihood` flag in the existing 12.6 script, rather than creating a new standalone script 12.11.

**Rationale**:
- Keeps related functionality together (both Normal and Beta are likelihood choices for the same model)
- Allows direct comparison by running the same script with/without the flag
- Reduces script proliferation

**Implementation details**:
- `--beta-likelihood` flag: mutually exclusive with default Normal likelihood
- Output paths: same directory, suffix `_beta` (e.g., `bayesian_summary_beta.png`)
- Edge case handling: squish transformation [0,1] → [ε, 1-ε] where ε=0.001 (Beta undefined at exact 0 or 1)

---

## Decision 2: Subscale-Level Analysis in Latent Class Model

**Date**: 2026-02-06
**Plan affected**: 10-04-PLAN.md

**Decision**: After identifying latent classes based on error-confidence patterns, add analysis of which specific psychometric subscales predict class membership.

**Rationale**:
- HQ composite is derived from 12 subscales (4 PDI + 4 CAPS + 4 SPQ)
- The composite loses granular information about which specific dimensions distinguish individuals
- Different latent classes may be characterized by specific subscales (e.g., CAPS_Intensity vs PDI_Distress) rather than overall HQ level

**Subscales to analyze**:
- **PDI**: PDI_Endorsement, PDI_Distress, PDI_Preoccupation, PDI_Conviction
- **CAPS**: CAPS_Endorsement, CAPS_Distress, CAPS_Intensity, CAPS_Frequency
- **SPQ**: SPQ_Paranoid, SPQ_Negative, SPQ_Disorganized, SPQ_CognitivePerceptual

**Approach**: After latent class identification, compute effect sizes (Cohen's d) for each subscale between classes, and generate subscale profile figures.

---

## Decision 3: Keep Bivariate Model Separate from 12.7

**Date**: 2026-02-06
**Plan affected**: 10-05-PLAN.md

**Decision**: Keep the bivariate error-confidence model (12.13) as a separate script, not integrated into 12.7.

**Rationale**:
- 12.7 models `confidence ~ error × HQ` (error is a **predictor**)
- Bivariate model treats error and confidence as **joint outcomes** with correlated residuals
- These are fundamentally different model structures that would be confusing to combine
- The univariate scripts (12.5, 12.6, 12.7) remain as "standard" analyses; bivariate is an "advanced" extension

**Alternative considered**: Consolidating 12.5/12.6/12.7 into a single script with CLI model selection. Decided against for Phase 10 to avoid scope creep; may revisit in future refactoring.

---

## Script Number Mapping (Updated)

| Script | Purpose | Notes |
|--------|---------|-------|
| 12.5 | HQ → Error (Bayesian) | Existing |
| 12.6 | HQ → Confidence (Bayesian) | Enhanced with `--beta-likelihood` flag |
| 12.7 | Error → Confidence × HQ (Bayesian) | Existing |
| 12.9 | Hierarchical cross-level metacognition | New (10-01) |
| 12.10 | HQ-dependent variance | New (10-02) |
| 12.11 | **Not used** | Beta regression moved to 12.6 flag |
| 12.12 | Latent class mixture + subscale analysis | New (10-04) |
| 12.13 | Bivariate error-confidence | New (10-05) |

---

*Created: 2026-02-06*
