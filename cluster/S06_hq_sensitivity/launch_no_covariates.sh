#!/bin/bash
# =============================================================================
# S06 HQ No-Covariate Sensitivity — Launch All 6 Variants on SLURM
# =============================================================================
# Submits SLURM jobs to re-run the full S06 suite WITHOUT --covariates for all
# 6 HQ variants (5 fork variants + HQ_composite).
#
# Purpose: Investigate whether the beta_sigma_hq sign flip
#   Feb local (no-cov):    beta_sigma_hq = +0.090 (higher HQ = MORE variable)
#   April cluster (cov):   beta_sigma_hq = -0.108 (higher HQ = LESS variable)
# is caused by the covariate inclusion (ball_B_speed_z + trajectory dummies).
#
# Each job backs up existing with-covariate results to {VARIANT}_with_cov_backup/
# before overwriting with no-covariate results.
#
# Usage:
#   bash cluster/S06_hq_sensitivity/launch_no_covariates.sh
#   bash cluster/S06_hq_sensitivity/launch_no_covariates.sh --dry-run
#   bash cluster/S06_hq_sensitivity/launch_no_covariates.sh --no-push
#
# Prerequisites:
#   - ds_env conda environment (run cluster/00_setup_env.sh first)
#   - hallucinatory_quotient_scores.csv has variant columns (run S02_02 first)
#   - SSH keys configured for git push on compute nodes
# =============================================================================

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SCRIPT_DIR="cluster/S06_hq_sensitivity"
SLURM_SCRIPT="${SCRIPT_DIR}/run_full_variant_no_covariates.slurm"
PUSH_SCRIPT="${SCRIPT_DIR}/push_results.slurm"
PUSH=true
DRY_RUN=false

# All 6 variants: 5 fork + HQ_composite reference
ALL_VARIANTS=(
    HQ_composite
    pdi_caps_composite
    spq_total
    pdi_total
    perceptual_composite
    spq_disorganized
)

# =============================================================================
# Parse Arguments
# =============================================================================
while [[ $# -gt 0 ]]; do
    case "$1" in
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
            echo "Usage: bash $0 [--dry-run] [--no-push]"
            exit 1
            ;;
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
# Summary Header
# =============================================================================
echo "============================================================"
echo "S06 HQ No-Covariate Sensitivity — SLURM Batch Submission"
echo "============================================================"
echo "Variants: ${#ALL_VARIANTS[@]} (${ALL_VARIANTS[*]})"
echo "Script:   $SLURM_SCRIPT"
echo "Push:     $PUSH"
echo "Dry run:  $DRY_RUN"
echo ""
echo "Purpose: Covariate sensitivity check for beta_sigma_hq sign flip"
echo "  - Feb local (no-cov):   beta_sigma_hq ~ +0.090"
echo "  - April cluster (cov):  beta_sigma_hq ~ -0.108"
echo "============================================================"
echo ""

# =============================================================================
# Submit Variant Jobs
# =============================================================================
ALL_JOBIDS=()

for variant in "${ALL_VARIANTS[@]}"; do
    CMD="sbatch --export=ALL,VARIANT=${variant} --job-name=hq_no_cov_${variant} ${SLURM_SCRIPT}"

    if [[ "$DRY_RUN" == "true" ]]; then
        echo "[DRY RUN] $CMD"
    else
        JOBID=$(eval "$CMD" --parsable)
        ALL_JOBIDS+=("$JOBID")
        echo "Submitted: ${variant} (Job ${JOBID})"
    fi
done

echo ""
echo "${#ALL_VARIANTS[@]} variant jobs submitted."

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
echo "  tail -f cluster/logs/hq_no_cov_*.out"
echo ""
echo "After completion — compare beta_sigma_hq sign:"
echo "  No-cov:  data/human_v5/analysis_outputs/bayesian_glmm/{variant}/bayesian_hq_variance_*.csv"
echo "  With-cov: data/human_v5/analysis_outputs/bayesian_glmm/{variant}_with_cov_backup/bayesian_hq_variance_*.csv"
echo ""
echo "Then re-run multi-variant comparison:"
echo "  python scripts/pipeline/S06_08_multi_variant_halfeye.py --fork both --all"
echo "============================================================"
