---
phase: 02-pipeline-enhancement
plan: 01
subsystem: documentation
tags: [paper-figures, manifest, pipeline, reproducibility]

# Dependency graph
requires:
  - phase: 01-archive-cleanup
    provides: Clean figure directory structure
provides:
  - Paper figures manifest (CSV) with 62 figures mapped to scripts
  - PAPER_FIGURES.md documentation with regeneration instructions
  - Foundation for --paper-only pipeline flag
affects: [02-02, 02-03, publication-reproducibility]

# Tech tracking
tech-stack:
  added: []
  patterns: [Paper figure manifest pattern for reproducibility]

key-files:
  created:
    - data/human_v5/analysis_outputs/paper_figures_manifest.csv
    - docs/02_pipeline_guide/PAPER_FIGURES.md
  modified: []

key-decisions:
  - "Identified 62 paper figures across 10 categories"
  - "Manifest uses CSV format for machine-readability"
  - "Documentation organized by category with regeneration instructions"

patterns-established:
  - "Paper figure manifest tracks figure → script mappings"
  - "Category-based organization (hq, subcondition, mouse, etc.)"
  - "TBD placeholder for paper_location field (user to fill)"

# Metrics
duration: 8min
completed: 2026-01-29
---

# Phase 2 Plan 1: Paper Figures Documentation Summary

**Paper figures manifest and documentation: 62 figures mapped to 11 scripts across 10 categories, ready for --paper-only implementation**

## Performance

- **Duration:** 8 min
- **Started:** 2026-01-29T19:00:43Z
- **Completed:** 2026-01-29T19:08:32Z
- **Tasks:** 2
- **Files modified:** 2

## Accomplishments

- Created machine-readable manifest with 62 paper figures mapped to generating scripts
- Comprehensive PAPER_FIGURES.md documentation with regeneration instructions
- Category-based organization across 10 figure categories
- Foundation ready for --paper-only pipeline flag implementation

## Task Commits

Each task was committed atomically:

1. **Task 1: Audit figures/v5/ to identify likely paper figures** - `55112a8` (feat)
2. **Task 2: Create PAPER_FIGURES.md documentation** - `49a86d3` (docs)

## Files Created/Modified

- `data/human_v5/analysis_outputs/paper_figures_manifest.csv` - Machine-readable manifest with 62 paper figures
- `docs/02_pipeline_guide/PAPER_FIGURES.md` - Human-readable documentation with regeneration instructions

## Decisions Made

**Figure Selection Criteria:**
- Included HQ-scale boxplots (04_hq.png) for all subconditions
- Included summary plots (mouse_trajectory_all_levels.png) but excluded per-level trajectory plots
- Included key slow trials summaries but excluded exploratory velocity plots
- Excluded per-participant plots and debug/validation outputs
- Excluded regression plots by non-HQ scales (caps, pdi, spq individually)

**Manifest Structure:**
- CSV format for machine-readability and future pipeline integration
- Categories: hq, subcondition, baseline, mouse, statistics, learning, subscale, slow_trials, mouse_metrics, metacognition, ddm
- paper_location column with "TBD" placeholder for user to fill as figures are placed in paper
- figure_path relative to project root for portability

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## Next Phase Readiness

**Ready for Plan 02-02:**
- Manifest provides authoritative list of paper figures
- All 62 figures mapped to their generating scripts
- Documentation provides clear regeneration instructions

**Ready for Plan 02-03:**
- CSV format enables programmatic filtering
- Category column supports category-based pipeline modes

**Blockers:** None

---
*Phase: 02-pipeline-enhancement*
*Completed: 2026-01-29*
