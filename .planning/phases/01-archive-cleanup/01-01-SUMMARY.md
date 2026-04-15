---
phase: 01-archive-cleanup
plan: 01
subsystem: infra
tags: [repository-cleanup, archival, publication-prep]

# Dependency graph
requires:
  - phase: 00-initialization
    provides: Project structure and roadmap
provides:
  - Clean repository with only v5 production artifacts
  - _archive/ directory preserving historical data
  - Publication-ready file structure
affects: [02-documentation, 03-data-packaging, 04-reproducibility]

# Tech tracking
tech-stack:
  added: []
  patterns: [Archive locally, keep public release minimal]

key-files:
  created:
    - _archive/data/ (6 legacy data folders)
    - _archive/figures/ (v2-v4 figure folders + validation)
    - _archive/scripts/validation/ (27 WIP scripts)
  modified: []

key-decisions:
  - "Archive entire figures/validation/ directory (157 files) for clean publication state"
  - "Use mv operations instead of copy to save disk space"

patterns-established:
  - "Legacy versions archived locally, excluded from public release via .gitignore"

# Metrics
duration: 25min
completed: 2026-01-29
---

# Phase 01 Plan 01: Archive Cleanup Summary

**Archived all v2-v4 data (6 folders, 184 files), v2-v4 figures (330 files), and validation artifacts (27 WIP scripts, 157 figures) to _archive/ directory**

## Performance

- **Duration:** 25 min
- **Started:** 2026-01-29T13:54:52Z
- **Completed:** 2026-01-29T14:19:20Z
- **Tasks:** 3
- **Files modified:** 698

## Accomplishments
- Archived 6 legacy data folders (human_v2, human_v4, task_v2-v5_vel_reduced) to _archive/data/
- Archived 4 legacy figure folders (v2, v3, v4, validation) to _archive/figures/
- Archived 27 WIP validation scripts to _archive/scripts/validation/
- Repository now contains only v5 production artifacts suitable for publication

## Task Commits

Each task was committed atomically:

1. **Task 1: Archive v2-v4 data folders** - `b4c7edd` (chore)
2. **Task 2: Archive v2-v4 figure folders** - `2dfcd44` (chore)
3. **Task 3: Archive WIP scripts and validation figures** - `dee1c3a` (chore)

## Files Created/Modified

### Created
- `_archive/data/human_v2/` - V2 human behavioral data (13 files)
- `_archive/data/human_v4/` - V4 human behavioral data (11 files)
- `_archive/data/task_v2/` - V2 task design files (5 files)
- `_archive/data/task_v3/` - V3 task design + trial GIFs (79 files)
- `_archive/data/task_v4/` - V4 task design + trial GIFs (72 files)
- `_archive/data/task_v5_vel_reduced/` - V5 reduced velocity variant (5 files)
- `_archive/figures/v2/` - V2 analysis figures (330 files)
- `_archive/figures/v3/` - V3 analysis figures
- `_archive/figures/v4/` - V4 analysis figures
- `_archive/figures/validation/` - DRAFT figures and debug outputs (157 files)
- `_archive/scripts/validation/` - WIP validation scripts (27 files)

### Removed from active repository
- `data/human_v2/`, `data/human_v4/`, `data/task_v2-v4/`, `data/task_v5_vel_reduced/`
- `figures/v2/`, `figures/v3/`, `figures/v4/`, `figures/validation/`
- `scripts/validation/WIP_*.py`

### Remaining in active repository
- `data/human_v5/` - Production behavioral data
- `data/task_v5/` - Production task design
- `data/hallucinatory_quotient_scores.csv` - HQ composite scores
- `data/human_data_analyzed.npy` - Analyzed data cache
- `figures/v5/` - Production analysis figures
- `figures/project-images/` - Documentation images
- `figures/trial_gifs/` - Trial visualization GIFs

## Decisions Made

**Archive entire validation directory:** Decided to move entire `figures/validation/` (157 files including subdirectories) rather than just DRAFT files. Rationale: For publication release, no validation artifacts should remain in active repository. All exploratory/draft work preserved in _archive/.

**Use mv instead of cp:** Chose move operations to save disk space rather than duplicating content. Git history preserves full lineage.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

Repository is now publication-ready:
- Only v5 production data and figures remain in active directories
- All historical versions preserved in _archive/
- Clean structure suitable for journal supplementary code submission

**Ready for Phase 2:** Documentation updates to reflect v5-only scope and add reproduction instructions.

**No blockers.**

---
*Phase: 01-archive-cleanup*
*Completed: 2026-01-29*
