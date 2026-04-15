#!/bin/bash
# =============================================================================
# S06 HQ Full Suite — Launch Fork Variants on SLURM
# =============================================================================
# Submits SLURM jobs for a specified fork of theoretically-motivated HQ variants.
#
# Fork 1 (clinical vs schizotypy): pdi_caps_composite, spq_total
# Fork 2 (decomposed components):  pdi_total, perceptual_composite, spq_disorganized
#
# Each job runs the full S06 suite (S06_01–S06_07) for one HQ variant.
# Expected runtime per variant: 4-8 hours (12h wall limit).
#
# Usage:
#   bash cluster/S06_hq_sensitivity/launch_fork.sh --fork 1             # Fork 1: clinical vs schizotypy
#   bash cluster/S06_hq_sensitivity/launch_fork.sh --fork 2             # Fork 2: decomposed components
#   bash cluster/S06_hq_sensitivity/launch_fork.sh --fork 1 --dry-run   # Preview commands
#   bash cluster/S06_hq_sensitivity/launch_fork.sh --fork 1 --no-push   # Skip git push
#
# Prerequisites:
#   - ds_env conda environment (run cluster/00_setup_env.sh first)
#   - hallucinatory_quotient_scores.csv has variant columns (run S02_02 first)
#   - SSH keys configured for git push on compute nodes
# =============================================================================

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SCRIPT_DIR="cluster/S06_hq_sensitivity"
SLURM_SCRIPT="${SCRIPT_DIR}/run_full_variant.slurm"
PUSH_SCRIPT="${SCRIPT_DIR}/push_results.slurm"
FORK=""
PUSH=true
DRY_RUN=false

# =============================================================================
# Parse Arguments
# =============================================================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --fork)
            FORK="$2"
            shift 2
            ;;
        --no-push)
            PUSH=false
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            echo "Unknown flag: $1"
            echo "Usage: bash $0 --fork {1|2} [--dry-run] [--no-push]"
            exit 1
            ;;
    esac
done

if [[ -z "$FORK" ]]; then
    echo "ERROR: --fork is required. Specify --fork 1 or --fork 2."
    echo ""
    echo "  Fork 1 (clinical vs schizotypy): pdi_caps_composite, spq_total"
    echo "  Fork 2 (decomposed components):  pdi_total, perceptual_composite, spq_disorganized"
    exit 1
fi

# =============================================================================
# Fork Variant Lists
# =============================================================================
FORK1_VARIANTS=(pdi_caps_composite spq_total)
FORK2_VARIANTS=(pdi_total perceptual_composite spq_disorganized)

case "$FORK" in
    1) VARIANTS=("${FORK1_VARIANTS[@]}"); FORK_LABEL="Fork 1: clinical vs schizotypy" ;;
    2) VARIANTS=("${FORK2_VARIANTS[@]}"); FORK_LABEL="Fork 2: decomposed components" ;;
    *)
        echo "ERROR: Invalid fork '$FORK'. Must be 1 or 2."
        exit 1
        ;;
esac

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
# Summary Header
# =============================================================================
echo "============================================================"
echo "S06 HQ Full Suite — SLURM Batch Submission"
echo "============================================================"
echo "Fork:     $FORK ($FORK_LABEL)"
echo "Variants: ${#VARIANTS[@]} (${VARIANTS[*]})"
echo "Script:   $SLURM_SCRIPT"
echo "Push:     $PUSH"
echo "Dry run:  $DRY_RUN"
echo "============================================================"
echo ""

# =============================================================================
# Submit Variant Jobs
# =============================================================================
ALL_JOBIDS=()

for variant in "${VARIANTS[@]}"; do
    CMD="sbatch --export=ALL,VARIANT=${variant} --job-name=hq_full_${variant} ${SLURM_SCRIPT}"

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
# Monitor Summary
# =============================================================================
echo ""
echo "============================================================"
echo "Monitor:"
echo "  squeue -u \$USER"
echo "  tail -f cluster/logs/hq_full_*.out"
echo ""
echo "Outputs:"
echo "  ls data/human_v5/analysis_outputs/bayesian_glmm/*/bayesian_*.csv"
echo "============================================================"
