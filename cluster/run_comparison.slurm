#!/bin/bash
# =============================================================================
# SLURM Job: Multi-Variant Comparison Figures
# =============================================================================
# Runs S06_08 (multi-variant halfeye) and S10_02 (HQ decomposition diagram)
# after all fork variant jobs complete.
#
# Submitted by launch_full_pipeline.sh with afterok dependency on fork jobs.
# =============================================================================

#SBATCH --job-name=hq_comparison
#SBATCH --output=cluster/logs/hq_comparison_%j.out
#SBATCH --error=cluster/logs/hq_comparison_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --partition=comp

_PROJECT="${PROJECT:-fc37}"

module load miniforge3
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "============================================================"
echo "Multi-Variant Comparison"
echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Start: $(date)"
echo "============================================================"

conda activate ds_env || { echo "ERROR: Failed to activate ds_env"; exit 1; }

FAIL=0

echo ""
echo "=== S06_08: Multi-variant halfeye comparison ==="
python scripts/pipeline/S06_08_multi_variant_halfeye.py --fork both --all --combined || {
    echo "FAILED: S06_08"; FAIL=$((FAIL + 1))
}

echo ""
echo "=== S10_02: HQ decomposition diagram ==="
python scripts/pipeline/S10_02_hq_decomposition_diagram.py || {
    echo "FAILED: S10_02"; FAIL=$((FAIL + 1))
}

echo ""
echo "============================================================"
echo "End: $(date)"
echo "Failures: $FAIL"

# Verify outputs
for f in \
    data/human_v5/analysis_outputs/bayesian_glmm/multi_variant_hq_variance_comparison.csv \
    figures/v5/hq_decomposition_diagram.png \
; do
    if [[ -f "$f" ]]; then echo "  OK: $f"; else echo "  MISSING: $f"; fi
done

HALFEYE_COUNT=$(find figures/v5 -name "multi_variant_halfeye_*" 2>/dev/null | wc -l)
echo "  Multi-variant halfeye figures: $HALFEYE_COUNT"

echo "============================================================"
exit $FAIL
