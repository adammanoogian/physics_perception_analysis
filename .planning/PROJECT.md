# Physics Dev Publication Preparation

## What This Is

Preparing the `physics_dev` analysis codebase for publication as journal supplementary code. The goal is a clean, reproducible repository where reviewers and researchers can regenerate all paper figures from the published data (v5) with minimal friction.

## Core Value

Reviewers and readers can reproduce all paper figures from the published data with a single command or targeted script runs.

## Current Milestone: v3.0 HQ Sensitivity Analysis

**Goal:** Explore more principled HQ composite definitions and quantify each subscale/scale's contribution to key Bayesian findings, addressing reviewer concerns about the 12-subscale sum composite.

**Target features:**
- PDI+CAPS-only composite (8 subscales, sum of z-scores) — directly addresses reviewer concern
- PC1 scores as HQ predictor — handles collinearity, weights by variance contribution
- Per-scale composites (PDI total, CAPS total, SPQ total as separate predictors)
- Run S06_01 (HQ→Error, HQ→Confidence) with each variant for main conditions (egress, temporal)
- Cross-variant comparison table showing which effects are robust to predictor definition

## Requirements

### Validated

- ✓ Archive v2-v4 data and figures locally — Phase 1
- ✓ Implement `--paper-only` pipeline flag — Phase 2
- ✓ CLI support for standalone script execution — Phase 2
- ✓ Full pipeline runs end-to-end — Phase 2

### Active (Milestone v3.0)

- [ ] Create HQ variant computation script (PDI+CAPS, PC1, per-scale composites)
- [ ] Run S06_01 HQ→Error with PDI+CAPS composite for egress + temporal
- [ ] Run S06_01 HQ→Error with PC1 scores for egress + temporal
- [ ] Run S06_01 HQ→Error with per-scale composites (PDI, CAPS, SPQ) for egress + temporal
- [ ] Run S06_01 HQ→Confidence with each variant for egress + temporal
- [ ] Generate cross-variant comparison table/figure
- [ ] Document sensitivity analysis results and reviewer response

### Deferred (from v1.0)

- [ ] Create concise public-facing README with quick start
- [ ] Clean up CLAUDE.md for internal development reference
- [ ] Set up public release workflow (clean branch for GitHub/OSF)

### Out of Scope

- Modifying `physics-perception-paper` repo — it just copies figures from here
- Maintaining v1-v4 functionality — archive only, not supported
- JOSS-level documentation — targeting journal supplementary code standard

## Context

- **Two repos:** `physics_dev` (this one, analysis) and `physics-perception-paper` (manuscript, copies figures)
- **Data hosting:** OSF and GitHub for data, GitHub for code
- **Version of record:** v5 only (human_v5, task_v5, figures/v5)
- **Bayesian analysis status:** 12.5 (HQ→Error) exists for main conditions; need crossovers and confidence models
- **PyMC environment:** Installed in ds_env, working with 4 chains × 2000 samples

**Conditions requiring Bayesian coverage:**
- egress_magnitude: |4.5°|, |7.5°|, |15°| (✓ Error done)
- temporal: 1-5 frames (✓ Error done)
- overlap: 0.75, 0.9, 1.1, 1.25 (✓ Error done)
- mass_size: Light, Balanced, Heavy (✓ Error done)
- egress+temporal: Combined crossover (NEW)
- egress+overlap: Combined crossover (NEW)

## Constraints

- **Separation:** Keep `physics_dev` and `physics-perception-paper` as separate repos
- **No paper modifications:** Do not touch the paper repo
- **Python environment:** Existing conda env (`ds_env`) must continue to work
- **Runtime:** Bayesian models are slow (~5-10 min per condition); consider pipeline impact

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Archive locally, exclude from public | Preserves history while keeping public release clean | ✓ Good |
| v5 as version of record | Matches paper submission data | ✓ Good |
| Journal supplementary code standard | Balances effort vs. value for publication | ✓ Good |
| 19 scripts for paper-only mode | Reduces pipeline execution for faster regeneration | ✓ Good |
| Full Bayesian coverage | Provides rigorous statistical inference for all paper findings | — Pending |
| Add Bayesian to main pipeline | Ensures reproducibility; may increase runtime | — Pending |

---
*Last updated: 2026-04-07 after milestone v3.0 initialization*
