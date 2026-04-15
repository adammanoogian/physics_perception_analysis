#!/bin/bash
# =============================================================================
# SLURM Job: Push HQ Sensitivity Results to Git
# =============================================================================
# Commits Bayesian output CSVs and pushes to a results branch.
# Submitted as dependent job after all variant jobs complete.
#
# Usage (auto-submitted by launch_all.sh --auto-push):
#   sbatch --dependency=afterany:123:456 cluster/hq_sensitivity/push_results.slurm
# =============================================================================

#SBATCH --job-name=push_hq_results
#SBATCH --output=cluster/logs/push_hq_results_%j.out
#SBATCH --error=cluster/logs/push_hq_results_%j.err
#SBATCH --time=00:15:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --partition=comp

BRANCH_NAME="${BRANCH_NAME:-results/hq-sensitivity-$(date +%Y%m%d-%H%M%S)}"
PARENT_JOBS="${PARENT_JOBS:-${SLURM_JOB_DEPENDENCY:-unknown}}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

echo "============================================================"
echo "Push HQ Sensitivity Results"
echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Branch: $BRANCH_NAME"
echo "Parent jobs: $PARENT_JOBS"
echo "============================================================"

# Verify git
if ! git ls-remote --exit-code origin HEAD &>/dev/null 2>&1; then
    echo "ERROR: Cannot reach origin. Check SSH keys."
    exit 1
fi

CURRENT_BRANCH=$(git branch --show-current)

# Stage variant output CSVs
echo "Staging results..."
STAGED=0

for variant_dir in data/human_v5/analysis_outputs/bayesian_glmm/*/; do
    variant=$(basename "$variant_dir")
    # Skip the default output dir (no variant subdirectory name)
    if [[ "$variant" == "bayesian_glmm" ]]; then continue; fi

    count=$(git add --dry-run -- "${variant_dir}"*.csv 2>/dev/null | wc -l)
    if [[ "$count" -gt 0 ]]; then
        git add -- "${variant_dir}"*.csv 2>/dev/null
        echo "  + ${variant} ($count files)"
        STAGED=$((STAGED + count))
    fi
done

if git diff --cached --quiet; then
    echo "No new results to push."
    exit 0
fi

echo "Total staged: $STAGED files"
echo ""

# Commit and push to branch
git checkout -b "$BRANCH_NAME"
git commit -m "results: HQ sensitivity analysis (10 variants × 4 conditions)

SLURM jobs: ${PARENT_JOBS}
Node: ${SLURMD_NODENAME:-$(hostname)}

Merge: git checkout main && git merge $BRANCH_NAME"

if git push -u origin "$BRANCH_NAME"; then
    echo "STATUS: PUSHED TO $BRANCH_NAME"
else
    echo "ERROR: git push failed"
    exit 1
fi

git checkout "$CURRENT_BRANCH"

echo ""
echo "============================================================"
echo "Merge locally: git fetch origin && git merge origin/$BRANCH_NAME"
echo "============================================================"
