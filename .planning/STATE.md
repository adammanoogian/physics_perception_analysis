# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-04-07)

**Core value:** Run full Bayesian analysis with theoretically-motivated HQ decompositions, produce multi-variant comparison figures, and create Quarto manuscript.
**Current focus:** Milestone v3.1 - Phase 14 complete, ready for Phase 15

## Current Position

Phase: 15 of 17 (Cluster Execution)
Plan: 1 of N in current phase
Status: In progress
Last activity: 2026-04-09 -- Completed quick task 002 (manuscript expansion + overleaf cleanup)

Progress: █████░░░░░ 27%

## Performance Metrics

**Velocity:**
- Total plans completed: 26
- Average duration: 24 min
- Total execution time: 11.87 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| 01-archive-cleanup | 1 | 25min | 25min |
| 02-pipeline-enhancement | 4 | 87min | 22min |
| 03-documentation | 2 | 19min | 10min |
| 05-hq-error-crossover | 1 | 26min | 26min |
| 06-hq-confidence-coverage | 1 | 42min | 42min |
| 07-error-confidence-metacognition | 1 | 33min | 33min |
| 08-summary-visualization-documentation | 2 | 35min | 18min |
| 09-pipeline-integration | 2 | 23min | 12min |
| 10-advanced-bayesian-modeling | 7 | 370min | 53min |
| 11-hq-variant-computation | 2 | 23min | 12min |
| 14-pipeline-cleanup-hq-variant-extension | 3 | 30min | 10min |
| 15-cluster-execution | 1 | 4min | 4min |

**Recent Trend:**
- Last 5 plans: 19, 9, 6, 15 min
- Trend: Stable (pipeline extension plans fast ~10min avg)

*Updated after each plan completion*

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- HQ-variance most robust finding (4/4 conditions credible, P=100%) -- primary target for sensitivity
- 10 HQ variant columns exist in hallucinatory_quotient_scores.csv (11-01)
- All S06 scripts (S06_01 through S06_07) and S07_02/S07_04 accept --hq-variant CLI flag
- S05 frequentist GLMM removed from pipeline runner (scripts preserved on disk for manual use)
- S06_04 uses column aliasing (data["HQ_composite"] = data[hq_col]) for backward compat with scattered downstream HQ_composite refs
- Variant output routing uses subdirectories (e.g., bayesian_glmm/pdi_caps_composite/) not filename suffixes
- v3.1 Fork 1: pdi_caps_composite + spq_total (clinical vs schizotypy)
- v3.1 Fork 2: pdi_total + perceptual_composite + spq_disorganized (decomposed components)
- run_full_variant.slurm: 12h limit, per-step FAIL counter (no set -e), verifies all S06 stages
- launch_fork.sh: --fork 1/2 selects variant list; submits via run_full_variant.slurm
- Phase 13 (v3.0 comparison/reporting) superseded by v3.1 VIZ requirements

### Pending Todos

None.

### Blockers/Concerns

None.

### Quick Tasks Completed

| # | Description | Date | Commit | Directory |
|---|-------------|------|--------|-----------|
| 002 | Update docs with HQ fork analyses, remove overleaf_figures, complete Quarto manuscript from LaTeX template, add forked figures/stats | 2026-04-09 | 3985c14 | [002-docs-overleaf-cleanup-quarto-manuscript](./quick/002-docs-overleaf-cleanup-quarto-manuscript/) |

## Session Continuity

Last session: 2026-04-09
Stopped at: Completed quick task 002 (manuscript expansion + overleaf cleanup)
Resume file: None

**Next:** Continue Phase 15 (Cluster Execution) - remaining plans.
