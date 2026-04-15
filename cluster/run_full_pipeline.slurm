#!/bin/bash
# =============================================================================
# SLURM Job: Base Pipeline (S01-S10 + default Bayesian, no forks)
# =============================================================================
# Runs the core analysis pipeline. Fork variants are submitted separately
# by launch_full_pipeline.sh with SLURM dependency chaining.
#
# Usage (submitted by launch_full_pipeline.sh, not directly):
#   sbatch cluster/run_full_pipeline.slurm
#   sbatch --export=SKIP_CLEAN=1 cluster/run_full_pipeline.slurm
#
# Output:
#   All default pipeline outputs (data/, figures/)
#   cluster/logs/full_pipeline_{jobid}.out
# =============================================================================

#SBATCH --job-name=pipeline_base
#SBATCH --output=cluster/logs/full_pipeline_%j.out
#SBATCH --error=cluster/logs/full_pipeline_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --partition=comp

# =============================================================================
# Environment Setup
# =============================================================================
_PROJECT="${PROJECT:-fc37}"

module load miniforge3
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PROJECT_ROOT="$(pwd)"

START_TIME=$(date)
echo "============================================================"
echo "Physics Dev — Base Pipeline"
echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-4}"
echo "Skip clean: ${SKIP_CLEAN:-0}"
echo "Start: $START_TIME"
echo "============================================================"

conda activate ds_env || {
    echo "ERROR: Failed to activate ds_env"
    exit 1
}

mkdir -p cluster/logs

# Environment info for reproducibility
echo ""
echo "Environment:"
python -c "
import jax; print(f'  jax: {jax.__version__}')
import jaxlib; print(f'  jaxlib: {jaxlib.__version__}')
import numpyro; print(f'  numpyro: {numpyro.__version__}')
import pymc; print(f'  pymc: {pymc.__version__}')
import numpy; print(f'  numpy: {numpy.__version__}')
" || exit 1

# Thread control
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1

# JAX cache
export JAX_COMPILATION_CACHE_DIR="/scratch/${_PROJECT}/${USER}/.jax_cache/${SLURMD_NODENAME:-$(hostname)}"
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0
mkdir -p "$JAX_COMPILATION_CACHE_DIR" 2>/dev/null || unset JAX_COMPILATION_CACHE_DIR

# =============================================================================
# Run Base Pipeline (no forks — those run as separate parallel jobs)
# =============================================================================
PIPELINE_ARGS="--bayesian --skip-extraction"
if [[ "${SKIP_CLEAN:-0}" != "1" ]]; then
    PIPELINE_ARGS="--clean $PIPELINE_ARGS"
fi

echo ""
echo "Running: python 00_run_pipeline.py $PIPELINE_ARGS"
echo "Started: $(date)"
echo ""

python scripts/pipeline/00_run_pipeline.py $PIPELINE_ARGS

EXIT_CODE=$?

# =============================================================================
# Verification
# =============================================================================
echo ""
echo "============================================================"
echo "Base Pipeline Verification"
echo "============================================================"

MISSING=0
for f in \
    data/human_v5/human_data_filtered.csv \
    data/hallucinatory_quotient_scores.csv \
; do
    if [[ -f "$f" ]]; then
        echo "  OK: $f"
    else
        echo "  MISSING: $f"
        MISSING=$((MISSING + 1))
    fi
done

DEFAULT_CSV=$(ls data/human_v5/analysis_outputs/bayesian_glmm/bayesian_*.csv 2>/dev/null | wc -l)
echo "  Default Bayesian CSVs: $DEFAULT_CSV"
FIG_COUNT=$(find figures/v5 -name "*.png" 2>/dev/null | wc -l)
echo "  Figures: $FIG_COUNT PNGs"

# =============================================================================
# Job Metrics
# =============================================================================
echo ""
echo "============================================================"
echo "Start: $START_TIME"
echo "End: $(date)"
echo "Exit code: $EXIT_CODE"
echo "Missing: $MISSING"

if command -v sacct &>/dev/null && [[ -n "$SLURM_JOB_ID" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,AllocCPUS,State%10 2>/dev/null || true
fi
echo "============================================================"

if [[ "$EXIT_CODE" -eq 0 && "$MISSING" -eq 0 ]]; then
    echo "STATUS: BASE PIPELINE COMPLETED SUCCESSFULLY"
    exit 0
else
    echo "STATUS: BASE PIPELINE FAILED (exit=$EXIT_CODE, missing=$MISSING)"
    exit 1
fi
