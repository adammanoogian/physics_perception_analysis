#!/bin/bash
# =============================================================================
# S06 HQ Sensitivity — Launch All Variants on SLURM
# =============================================================================
# Submits 10 parallel SLURM jobs (one per HQ variant) + push job on completion.
#
# Usage:
#   bash cluster/S06_hq_sensitivity/launch_all.sh             # Submit all 10 + push
#   bash cluster/S06_hq_sensitivity/launch_all.sh --no-push   # Skip git push
#   bash cluster/S06_hq_sensitivity/launch_all.sh --dry-run   # Show commands only
#
# Each job runs S06_01 with --outcome both --hq-variance for all 4 conditions.
# Total runtime: ~45-60 min (all variants run in parallel).
#
# Prerequisites:
#   - ds_env conda environment (run cluster/00_setup_env.sh first)
#   - hallucinatory_quotient_scores.csv has variant columns (run S02_02 first)
#   - SSH keys configured for git push on compute nodes
# =============================================================================

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SCRIPT_DIR="cluster/S06_hq_sensitivity"
SLURM_SCRIPT="${SCRIPT_DIR}/run_variant.slurm"
PUSH_SCRIPT="${SCRIPT_DIR}/push_results.slurm"
PUSH=true
DRY_RUN=false

for arg in "$@"; do
    case "$arg" in
        --no-push) PUSH=false ;;
        --dry-run) DRY_RUN=true ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

# =============================================================================
# Fix line endings (Windows git may add CRLF)
# =============================================================================
for f in "${SCRIPT_DIR}"/*.slurm "${SCRIPT_DIR}"/*.sh; do
    [[ -f "$f" ]] && sed -i 's/\r$//' "$f"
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
echo "S06 HQ Sensitivity Analysis — SLURM Batch Submission"
echo "============================================================"
echo "Variants: ${#VARIANTS[@]}"
echo "Script: $SLURM_SCRIPT"
echo "Push results: $PUSH"
echo "Dry run: $DRY_RUN"
echo "============================================================"
echo ""

# =============================================================================
# Submit Variant Jobs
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
# Push Results (default: on)
# =============================================================================
if [[ "$PUSH" == "true" && "$DRY_RUN" == "false" && ${#ALL_JOBIDS[@]} -gt 0 ]]; then
    DEPENDENCY=$(IFS=:; echo "${ALL_JOBIDS[*]}")

    if [[ -f "$PUSH_SCRIPT" ]]; then
        PUSH_JOBID=$(sbatch \
            --dependency=afterany:${DEPENDENCY} \
            --export=ALL,PARENT_JOBS="${ALL_JOBIDS[*]}" \
            --parsable \
            "$PUSH_SCRIPT")
        echo ""
        echo "Push job: ${PUSH_JOBID} (runs after all variants complete)"
    else
        echo ""
        echo "WARNING: Push script not found: $PUSH_SCRIPT"
    fi
elif [[ "$PUSH" == "false" ]]; then
    echo ""
    echo "Push disabled (--no-push). Commit results manually after completion."
fi

# =============================================================================
# Summary
# =============================================================================
echo ""
echo "============================================================"
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f cluster/logs/hq_sens_*.out"
echo ""
echo "Outputs:"
echo "  ls data/human_v5/analysis_outputs/bayesian_glmm/*/bayesian_*.csv"
echo "============================================================"
