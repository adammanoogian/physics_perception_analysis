#!/bin/bash
# =============================================================================
# Full Pipeline Launcher — SLURM Dependency Chain
# =============================================================================
# Submits the complete pipeline as a chain of dependent SLURM jobs:
#
#   Job 1: Base pipeline (S02-S10 + default Bayesian)        ~8-10h
#           ↓ afterok
#   Jobs 2-4: Fork variants (3 parallel: PDI, CAPS, SPQ)    ~8h each (wall ~8h)
#           ↓ afterok on all 3
#   Job 5: S06_08 comparison + S10_02 diagram                ~5min
#           ↓ afterany
#   Job 6: Git push results                                  ~2min
#
# Usage:
#   bash cluster/launch_full_pipeline.sh                # Full clean run
#   bash cluster/launch_full_pipeline.sh --skip-clean   # Skip clean step
#   bash cluster/launch_full_pipeline.sh --no-push      # Skip git push
#   bash cluster/launch_full_pipeline.sh --forks-only   # Skip base pipeline, run forks only
#   bash cluster/launch_full_pipeline.sh --dry-run      # Show commands only
#
# Prerequisites:
#   - ds_env conda environment (run cluster/00_setup_env.sh first)
#   - hallucinatory_quotient_scores.csv has variant columns
#   - human_data_filtered.csv committed (S01 extraction runs locally, not on cluster)
# =============================================================================

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SCRIPT_DIR="cluster"
DRY_RUN=false
SKIP_CLEAN=false
NO_PUSH=false
FORKS_ONLY=false

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=true ;;
        --skip-clean) SKIP_CLEAN=true ;;
        --no-push) NO_PUSH=true ;;
        --forks-only) FORKS_ONLY=true ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

# Fix line endings (Windows git may add CRLF)
for f in "${SCRIPT_DIR}"/*.slurm "${SCRIPT_DIR}"/S06_hq_sensitivity/*.slurm "${SCRIPT_DIR}"/*.sh "${SCRIPT_DIR}"/S06_hq_sensitivity/*.sh; do
    [[ -f "$f" ]] && sed -i 's/\r$//' "$f"
done

# Validate
if [[ "$DRY_RUN" == "false" ]] && ! command -v sbatch &>/dev/null; then
    echo "ERROR: sbatch not found. Are you on a SLURM cluster?"
    exit 1
fi

mkdir -p cluster/logs

# Fork variants
VARIANTS=(pdi_total caps_total spq_total)

echo "============================================================"
echo "Physics Dev — Full Pipeline SLURM Launcher"
echo "============================================================"
echo "Skip clean: $SKIP_CLEAN"
echo "Forks only: $FORKS_ONLY"
echo "Push results: $([ "$NO_PUSH" == "true" ] && echo "no" || echo "yes")"
echo "Dry run: $DRY_RUN"
echo "Fork variants: ${#VARIANTS[@]}"
echo "============================================================"
echo ""

# =============================================================================
# Job 1: Base Pipeline
# =============================================================================
BASE_JOB_ID=""

if [[ "$FORKS_ONLY" == "false" ]]; then
    EXPORT_VARS="ALL"
    if [[ "$SKIP_CLEAN" == "true" ]]; then
        EXPORT_VARS="ALL,SKIP_CLEAN=1"
    fi

    CMD="sbatch --export=${EXPORT_VARS} --parsable ${SCRIPT_DIR}/run_full_pipeline.slurm"

    if [[ "$DRY_RUN" == "true" ]]; then
        echo "[DRY RUN] $CMD"
        BASE_JOB_ID="DRY_BASE"
    else
        BASE_JOB_ID=$(eval "$CMD")
        echo "Job 1 (base pipeline): $BASE_JOB_ID"
    fi
else
    echo "Skipping base pipeline (--forks-only)"
fi

# =============================================================================
# Jobs 2-6: Fork Variants (parallel, depend on base)
# =============================================================================
echo ""
echo "Submitting fork variant jobs..."
FORK_JOBIDS=()

for variant in "${VARIANTS[@]}"; do
    DEP_FLAG=""
    if [[ -n "$BASE_JOB_ID" && "$BASE_JOB_ID" != "DRY_BASE" ]]; then
        DEP_FLAG="--dependency=afterok:${BASE_JOB_ID}"
    fi

    CMD="sbatch ${DEP_FLAG} --export=ALL,VARIANT=${variant} --job-name=hq_full_${variant} ${SCRIPT_DIR}/S06_hq_sensitivity/run_full_variant.slurm"

    if [[ "$DRY_RUN" == "true" ]]; then
        echo "[DRY RUN] $CMD"
        FORK_JOBIDS+=("DRY_${variant}")
    else
        JOBID=$(eval "$CMD" --parsable)
        FORK_JOBIDS+=("$JOBID")
        echo "  ${variant}: Job $JOBID $([ -n "$DEP_FLAG" ] && echo "(after $BASE_JOB_ID)")"
    fi
done

echo "${#FORK_JOBIDS[@]} fork jobs submitted."

# =============================================================================
# Job 7: Comparison (after all forks complete)
# =============================================================================
echo ""
COMPARE_JOB_ID=""

if [[ ${#FORK_JOBIDS[@]} -gt 0 ]]; then
    # Build dependency string: afterok:id1:id2:id3:id4:id5
    if [[ "${FORK_JOBIDS[0]}" != DRY_* ]]; then
        DEP_STR=$(IFS=:; echo "afterok:${FORK_JOBIDS[*]}")
        CMD="sbatch --dependency=${DEP_STR} --parsable ${SCRIPT_DIR}/run_comparison.slurm"
    else
        CMD="sbatch --parsable ${SCRIPT_DIR}/run_comparison.slurm"
    fi

    if [[ "$DRY_RUN" == "true" ]]; then
        echo "[DRY RUN] $CMD"
        COMPARE_JOB_ID="DRY_CMP"
    else
        COMPARE_JOB_ID=$(eval "$CMD")
        echo "Job 7 (comparison): $COMPARE_JOB_ID (after all forks)"
    fi
fi

# =============================================================================
# Job 8: Push Results (after comparison)
# =============================================================================
if [[ "$NO_PUSH" == "false" && -n "$COMPARE_JOB_ID" ]]; then
    echo ""
    PUSH_SCRIPT="${SCRIPT_DIR}/S06_hq_sensitivity/push_results.slurm"

    if [[ -f "$PUSH_SCRIPT" ]]; then
        if [[ "$COMPARE_JOB_ID" != "DRY_CMP" ]]; then
            # Collect all job IDs for the commit message
            ALL_JOBS="${BASE_JOB_ID:-none} ${FORK_JOBIDS[*]} ${COMPARE_JOB_ID}"
            CMD="sbatch --dependency=afterany:${COMPARE_JOB_ID} --export=ALL,PARENT_JOBS=\"${ALL_JOBS}\" --parsable ${PUSH_SCRIPT}"

            if [[ "$DRY_RUN" == "true" ]]; then
                echo "[DRY RUN] $CMD"
            else
                PUSH_JOB_ID=$(eval "$CMD")
                echo "Job 8 (push): $PUSH_JOB_ID (after comparison)"
            fi
        else
            echo "[DRY RUN] sbatch --dependency=afterany:DRY_CMP ${PUSH_SCRIPT}"
        fi
    else
        echo "WARNING: Push script not found: $PUSH_SCRIPT"
    fi
elif [[ "$NO_PUSH" == "true" ]]; then
    echo ""
    echo "Push disabled (--no-push). Commit results manually."
fi

# =============================================================================
# Summary
# =============================================================================
echo ""
echo "============================================================"
echo "Pipeline Chain Summary"
echo "============================================================"
echo ""
if [[ "$FORKS_ONLY" == "false" ]]; then
    echo "  Job 1:   Base pipeline (S01-S10 + Bayesian)      ${BASE_JOB_ID}"
fi
for i in "${!VARIANTS[@]}"; do
    echo "  Job $((i+2)):   Fork: ${VARIANTS[$i]}  ${FORK_JOBIDS[$i]:-}"
done
echo "  Job 7:   Comparison figures                       ${COMPARE_JOB_ID}"
echo ""
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f cluster/logs/full_pipeline_*.out"
echo "  tail -f cluster/logs/hq_full_*.out"
echo ""
echo "Expected wall time: ~16h (base ~8h, then forks ~8h parallel)"
echo "============================================================"
