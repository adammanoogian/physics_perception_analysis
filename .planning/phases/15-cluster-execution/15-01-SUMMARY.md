---
phase: 15-cluster-execution
plan: 01
subsystem: infra
tags: [slurm, bash, cluster, bayesian, hq-variants, S06]

# Dependency graph
requires:
  - phase: 14-pipeline-cleanup-hq-variant-extension
    provides: All S06 scripts accept --hq-variant CLI flag; variant output routing to subdirectories
provides:
  - run_full_variant.slurm: SLURM job running full S06 suite (8 scripts) for any HQ variant
  - launch_fork.sh: Launcher submitting Fork 1 or Fork 2 variant jobs to SLURM
affects:
  - 15-cluster-execution (subsequent plans that submit or monitor these jobs)
  - 16-comparison-reporting (consumes bayesian_glmm/{variant}/ outputs)

# Tech tracking
tech-stack:
  added: []
  patterns:
    - Per-step FAIL counter (continue on failure, report at end) for multi-stage SLURM jobs
    - Fork-based variant submission (--fork 1/2) selecting from named variant lists

key-files:
  created:
    - cluster/S06_hq_sensitivity/run_full_variant.slurm
    - cluster/S06_hq_sensitivity/launch_fork.sh
  modified: []

key-decisions:
  - "run_full_variant.slurm has 12h wall time (4h for S06_01 alone; 4-8h expected for full suite)"
  - "Per-step error tracking: FAIL counter increments, execution continues; exit 1 only if FAIL>0 or MISSING>0"
  - "S06_05 gets --nuts-sampler numpyro (matching S06_01 treatment for combined mega-model)"
  - "Verification checks all S06 stage outputs (S06_02 through S06_06 CSV patterns), not just S06_01"

patterns-established:
  - "SLURM multi-step job: echo step header, run with || {FAIL++}, echo completion time"
  - "Fork launcher: named FORK1_VARIANTS / FORK2_VARIANTS arrays, --fork N CLI arg"

# Metrics
duration: 4min
completed: 2026-04-08
---

# Phase 15 Plan 01: Cluster Execution Scripts Summary

**SLURM scripts for full S06 Bayesian suite (8 script invocations, 12h limit) with fork-based launcher for 5 theoretically-motivated HQ variants**

## Performance

- **Duration:** 4 min
- **Started:** 2026-04-08T05:46:43Z
- **Completed:** 2026-04-08T05:50:42Z
- **Tasks:** 2
- **Files modified:** 2

## Accomplishments

- Created `run_full_variant.slurm` running S06_01 through S06_07 (8 total python invocations) for one HQ variant, with per-step error tracking, output verification for all 6 S06 sampling stages, and MCMC diagnostics reporting
- Created `launch_fork.sh` accepting `--fork 1` (pdi_caps_composite, spq_total) or `--fork 2` (pdi_total, perceptual_composite, spq_disorganized) with dry-run/no-push flags and push job dependency
- Preserved existing `run_variant.slurm` and `launch_all.sh` unmodified (v3.0 sensitivity scripts)

## Task Commits

Each task was committed atomically:

1. **Task 1: Create run_full_variant.slurm** - `7089e7d` (feat)
2. **Task 2: Create launch_fork.sh** - `0cecd33` (feat)

**Plan metadata:** (docs commit below)

## Files Created/Modified

- `cluster/S06_hq_sensitivity/run_full_variant.slurm` - Full S06 suite SLURM job (8 scripts, 12h limit, per-step error tracking)
- `cluster/S06_hq_sensitivity/launch_fork.sh` - Fork launcher submitting variant jobs via run_full_variant.slurm

## Decisions Made

- 12-hour wall time chosen (S06_01 alone takes ~4h; full suite estimated 4-8h; 12h provides 50% headroom)
- S06_05 also gets `--nuts-sampler numpyro` since it is a combined mega-model comparable in scale to S06_01
- Per-step FAIL counter pattern (not `set -e`) ensures all 8 steps run even if one fails, allowing partial output recovery
- Output verification uses glob-count approach (matching plan spec) rather than checking individual files

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Cluster scripts are ready to submit: `bash cluster/S06_hq_sensitivity/launch_fork.sh --fork 1`
- Prerequisites remain: ds_env conda environment on cluster, HQ variant columns in hallucinatory_quotient_scores.csv (S02_02 output), SSH keys for git push
- Subsequent plans in Phase 15 can reference outputs at `data/human_v5/analysis_outputs/bayesian_glmm/{variant}/`

---
*Phase: 15-cluster-execution*
*Completed: 2026-04-08*
