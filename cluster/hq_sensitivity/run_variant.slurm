#!/bin/bash
# =============================================================================
# SLURM Job: HQ Sensitivity — Single Variant
# =============================================================================
# Runs S06_01 Bayesian GLMM with one HQ variant across all 4 main conditions.
# Produces error, confidence, and HQ-dependent variance posteriors.
#
# Usage (submitted by launch_all.sh, not directly):
#   sbatch --export=VARIANT=pdi_caps_composite cluster/hq_sensitivity/run_variant.slurm
#
# Output:
#   data/human_v5/analysis_outputs/bayesian_glmm/{VARIANT}/
#   cluster/logs/hq_sens_{VARIANT}_{jobid}.out
# =============================================================================

#SBATCH --job-name=hq_sens
#SBATCH --output=cluster/logs/hq_sens_%x_%j.out
#SBATCH --error=cluster/logs/hq_sens_%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --partition=comp

# =============================================================================
# Configuration
# =============================================================================
VARIANT="${VARIANT:?ERROR: VARIANT not set. Use --export=VARIANT=pdi_caps_composite}"

# =============================================================================
# Environment Setup
# =============================================================================
_PROJECT="${PROJECT:-fc37}"

module load miniforge3
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
PROJECT_ROOT="$(pwd)"

START_TIME=$(date)
echo "============================================================"
echo "HQ Sensitivity: $VARIANT"
echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-4}"
echo "Variant: $VARIANT"
echo "Start: $START_TIME"
echo "============================================================"

conda activate ds_env || {
    echo "ERROR: Failed to activate ds_env"
    exit 1
}

mkdir -p cluster/logs

# =============================================================================
# Thread Control (4 CPUs for numpyro MCMC chains)
# =============================================================================
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_cpu_parallel_codegen_split_count=1"
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1

# =============================================================================
# JAX Cache (node-specific)
# =============================================================================
export JAX_COMPILATION_CACHE_DIR="/scratch/${_PROJECT}/${USER}/.jax_cache/${SLURMD_NODENAME:-$(hostname)}"
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
mkdir -p "$JAX_COMPILATION_CACHE_DIR" 2>/dev/null || unset JAX_COMPILATION_CACHE_DIR

# =============================================================================
# Environment Validation
# =============================================================================
python -c "
import sys
for pkg in ['jax', 'numpyro', 'pymc', 'arviz', 'pandas', 'numpy']:
    try:
        __import__(pkg)
    except ImportError:
        print(f'ERROR: Missing {pkg}')
        sys.exit(1)
print('Environment OK')
" || exit 1

# =============================================================================
# Run S06_01: Error + Confidence + HQ-Variance, all 4 conditions
# =============================================================================
echo ""
echo "Running S06_01 --outcome both --hq-variance --hq-variant $VARIANT"
echo "Conditions: egress_magnitude, temporal, overlap, mass_size"
echo "Started: $(date)"
echo ""

python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py \
    --outcome both \
    --hq-variance \
    --egress-mag --temporal --overlap --mass-size \
    --hq-variant "$VARIANT" \
    --nuts-sampler numpyro

EXIT_CODE=$?

# =============================================================================
# Verify Outputs
# =============================================================================
echo ""
echo "============================================================"
echo "Output Verification"
echo "============================================================"

OUT_DIR="data/human_v5/analysis_outputs/bayesian_glmm/${VARIANT}"
CONDITIONS="egress_magnitude temporal overlap mass_size"
MISSING=0

for cond in $CONDITIONS; do
    for type in error confidence; do
        pattern="${OUT_DIR}/bayesian_*_${type}_${cond}.csv"
        count=$(ls $pattern 2>/dev/null | wc -l)
        if [[ "$count" -eq 0 ]]; then
            echo "  MISSING: ${type} for ${cond}"
            MISSING=$((MISSING + 1))
        fi
    done
    # Check variance
    pattern="${OUT_DIR}/bayesian_hq_variance_${cond}.csv"
    if [[ ! -f "$pattern" ]]; then
        echo "  MISSING: variance for ${cond}"
        MISSING=$((MISSING + 1))
    fi
done

echo "  Output dir: $OUT_DIR"
echo "  Files found: $(ls ${OUT_DIR}/*.csv 2>/dev/null | wc -l)"
echo "  Missing: $MISSING"

# =============================================================================
# Job Metrics
# =============================================================================
echo ""
echo "============================================================"
echo "JOB METRICS"
echo "============================================================"
echo "Variant: $VARIANT"
echo "Start: $START_TIME"
echo "End: $(date)"
echo "Exit code: $EXIT_CODE"

if command -v sacct &>/dev/null && [[ -n "$SLURM_JOB_ID" ]]; then
    echo ""
    sacct -j "$SLURM_JOB_ID" \
        --format=JobID,Elapsed,MaxRSS,MaxVMSize,AllocCPUS,State%10 \
        2>/dev/null || true
fi

echo "============================================================"

if [[ "$EXIT_CODE" -eq 0 && "$MISSING" -eq 0 ]]; then
    echo "STATUS: $VARIANT COMPLETED SUCCESSFULLY"
    exit 0
else
    echo "STATUS: $VARIANT FAILED (exit=$EXIT_CODE, missing=$MISSING)"
    exit 1
fi
