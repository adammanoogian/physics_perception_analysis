#!/bin/bash
# =============================================================================
# Launch All HQ Sensitivity Variants on SLURM
# =============================================================================
# Submits 10 parallel SLURM jobs (one per HQ variant) + optional push job.
#
# Usage:
#   bash cluster/hq_sensitivity/launch_all.sh              # Submit all 10
#   bash cluster/hq_sensitivity/launch_all.sh --auto-push   # + git push after
#   bash cluster/hq_sensitivity/launch_all.sh --dry-run     # Show commands only
#
# Each job runs S06_01 with --outcome both --hq-variance for all 4 conditions.
# Total runtime: ~45-60 min (all variants run in parallel).
#
# Prerequisites:
#   - ds_env conda environment with jax, numpyro, pymc installed
#   - hallucinatory_quotient_scores.csv has all variant columns (run S02_02 first)
#   - SSH keys configured for git push (if using --auto-push)
# =============================================================================

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SCRIPT_DIR="cluster/hq_sensitivity"
SLURM_SCRIPT="${SCRIPT_DIR}/run_variant.slurm"
AUTO_PUSH=false
DRY_RUN=false

for arg in "$@"; do
    case "$arg" in
        --auto-push) AUTO_PUSH=true ;;
        --dry-run) DRY_RUN=true ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

# =============================================================================
# Validate
# =============================================================================
if [[ ! -f "$SLURM_SCRIPT" ]]; then
    echo "ERROR: SLURM script not found: $SLURM_SCRIPT"
    exit 1
fi

if [[ "$DRY_RUN" == "false" ]] && ! command -v sbatch &>/dev/null; then
    echo "ERROR: sbatch not found. Are you on a SLURM cluster?"
    exit 1
fi

mkdir -p cluster/logs

# =============================================================================
# HQ Variants
# =============================================================================
VARIANTS=(
    pdi_caps_composite
    pc1_score
    pc2_score
    pdi_total
    caps_total
    spq_total
    spq_cogperceptual
    spq_disorganized
    perceptual_composite
    belief_composite
)

echo "============================================================"
echo "HQ Sensitivity Analysis — SLURM Batch Submission"
echo "============================================================"
echo "Variants: ${#VARIANTS[@]}"
echo "Script: $SLURM_SCRIPT"
echo "Auto-push: $AUTO_PUSH"
echo "Dry run: $DRY_RUN"
echo "============================================================"
echo ""

# =============================================================================
# Submit Jobs
# =============================================================================
ALL_JOBIDS=()

for variant in "${VARIANTS[@]}"; do
    CMD="sbatch --export=ALL,VARIANT=${variant} --job-name=hq_${variant} ${SLURM_SCRIPT}"

    if [[ "$DRY_RUN" == "true" ]]; then
        echo "[DRY RUN] $CMD"
    else
        JOBID=$(eval "$CMD" --parsable)
        ALL_JOBIDS+=("$JOBID")
        echo "Submitted: ${variant} (Job ${JOBID})"
    fi
done

echo ""
echo "${#VARIANTS[@]} variant jobs submitted."

# =============================================================================
# Optional: Push Results After All Jobs Complete
# =============================================================================
if [[ "$AUTO_PUSH" == "true" && "$DRY_RUN" == "false" && ${#ALL_JOBIDS[@]} -gt 0 ]]; then
    DEPENDENCY=$(IFS=:; echo "${ALL_JOBIDS[*]}")

    PUSH_SCRIPT="cluster/hq_sensitivity/push_results.slurm"
    if [[ -f "$PUSH_SCRIPT" ]]; then
        PUSH_JOBID=$(sbatch \
            --dependency=afterany:${DEPENDENCY} \
            --export=ALL,PARENT_JOBS="${ALL_JOBIDS[*]}" \
            --parsable \
            "$PUSH_SCRIPT")
        echo ""
        echo "Push job submitted: ${PUSH_JOBID} (depends on all variant jobs)"
    else
        echo ""
        echo "WARNING: Push script not found: $PUSH_SCRIPT"
        echo "Results will not be auto-pushed."
    fi
fi

# =============================================================================
# Summary
# =============================================================================
echo ""
echo "============================================================"
echo "Monitor progress:"
echo "  squeue -u \$USER"
echo "  tail -f cluster/logs/hq_sens_*.out"
echo ""
echo "After completion, check outputs:"
echo "  ls data/human_v5/analysis_outputs/bayesian_glmm/*/bayesian_*.csv"
echo "============================================================"
