#!/bin/bash
# =============================================================================
# SLURM Job: HQ Full Suite — Single Variant (NO COVARIATES)
# =============================================================================
# Identical to run_full_variant.slurm but WITHOUT --covariates in S06_01 and
# S06_05.  Used to investigate whether the beta_sigma_hq sign flip (positive
# in local Feb runs, negative in April cluster runs with --covariates) is
# caused by the covariate inclusion.
#
# Pre-run: backs up existing {VARIANT}/ outputs to {VARIANT}_with_cov_backup/
# to preserve both sets of results side-by-side.
#
# Usage (submitted by launch_no_covariates.sh, not directly):
#   sbatch --export=VARIANT=pdi_caps_composite \
#          cluster/S06_hq_sensitivity/run_full_variant_no_covariates.slurm
#
# Output:
#   data/human_v5/analysis_outputs/bayesian_glmm/{VARIANT}/   (no-cov results)
#   data/human_v5/analysis_outputs/bayesian_glmm/{VARIANT}_with_cov_backup/
#   cluster/logs/hq_no_cov_{VARIANT}_{jobid}.out
# =============================================================================

#SBATCH --job-name=hq_no_cov
#SBATCH --output=cluster/logs/hq_no_cov_%x_%j.out
#SBATCH --error=cluster/logs/hq_no_cov_%x_%j.err
#SBATCH --time=12:00:00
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
echo "HQ Full Suite (NO COVARIATES): $VARIANT"
echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-4}"
echo "Variant: $VARIANT"
echo "Start: $START_TIME"
echo "Note: --covariates REMOVED from S06_01 and S06_05"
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
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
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
# Pre-Step: Back up existing with-covariate results
# =============================================================================
echo ""
echo "=== Pre-Step: Backing up existing outputs ==="
echo "Started: $(date)"

OUT_BASE="data/human_v5/analysis_outputs/bayesian_glmm"

if [[ "$VARIANT" == "HQ_composite" ]]; then
    # HQ_composite outputs live in root dir; back up named CSV/NPZ files
    BACKUP_DIR="${OUT_BASE}/HQ_composite_with_cov_backup"
    mkdir -p "$BACKUP_DIR"
    # Copy (not move) all bayesian_* files from root to backup subdir
    # so downstream scripts that read the root dir still find something
    COUNT=$(ls "${OUT_BASE}"/bayesian_*.csv "${OUT_BASE}"/bayesian_*.npz 2>/dev/null | wc -l)
    if [[ "$COUNT" -gt 0 ]]; then
        cp "${OUT_BASE}"/bayesian_*.csv "$BACKUP_DIR/" 2>/dev/null || true
        cp "${OUT_BASE}"/bayesian_*.npz "$BACKUP_DIR/" 2>/dev/null || true
        echo "  Backed up $COUNT files to $BACKUP_DIR"
    else
        echo "  No existing HQ_composite outputs to back up"
    fi
else
    VARIANT_DIR="${OUT_BASE}/${VARIANT}"
    BACKUP_DIR="${OUT_BASE}/${VARIANT}_with_cov_backup"
    if [[ -d "$VARIANT_DIR" ]]; then
        if [[ -d "$BACKUP_DIR" ]]; then
            echo "  WARNING: backup dir already exists: $BACKUP_DIR"
            echo "  Skipping backup to avoid overwriting previous backup."
        else
            mv "$VARIANT_DIR" "$BACKUP_DIR"
            echo "  Moved $VARIANT_DIR -> $BACKUP_DIR"
        fi
    else
        echo "  No existing variant dir to back up: $VARIANT_DIR"
    fi
fi
echo "Completed: $(date)"

# =============================================================================
# Step Tracking
# =============================================================================
FAIL=0

# =============================================================================
# Step 1: S06_01 — Bayesian GLMM (NO --covariates)
# =============================================================================
echo ""
echo "=== Step 1: S06_01 - Bayesian GLMM (no covariates) ==="
echo "Started: $(date)"
python scripts/pipeline/S06_01_bayesian_glmm_hq_outcome.py \
    --outcome both \
    --hq-variance \
    --egress-mag --temporal --overlap --mass-size \
    --regression-panels --forest-plot \
    --hq-variant "$VARIANT" \
    --nuts-sampler numpyro \
    || { echo "FAILED: S06_01"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 2: S06_02 — Bayesian Metacognition (hierarchical, all conditions)
# =============================================================================
echo ""
echo "=== Step 2: S06_02 - Bayesian Metacognition ==="
echo "Started: $(date)"
python scripts/pipeline/S06_02_bayesian_metacognition.py \
    --hierarchical --all --regression-panels \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_02"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 3: S06_03 — Bayesian Bivariate (error-confidence, all conditions)
# =============================================================================
echo ""
echo "=== Step 3: S06_03 - Bayesian Bivariate ==="
echo "Started: $(date)"
python scripts/pipeline/S06_03_bayesian_bivariate.py \
    --all \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_03"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 4: S06_04 — Bayesian Latent Class (error-confidence model, all conditions)
# =============================================================================
echo ""
echo "=== Step 4: S06_04 - Bayesian Latent Class ==="
echo "Started: $(date)"
python scripts/pipeline/S06_04_bayesian_latent_class.py \
    --model-type error-confidence --all \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_04"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 5: S06_05 — Bayesian Combined GLMM (NO --covariates)
# =============================================================================
echo ""
echo "=== Step 5: S06_05 - Bayesian Combined GLMM (no covariates) ==="
echo "Started: $(date)"
python scripts/pipeline/S06_05_bayesian_combined_glmm.py \
    --outcome both --compare \
    --nuts-sampler numpyro \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_05"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 6: S06_06 — Bayesian Mediation (egress magnitude only)
# =============================================================================
echo ""
echo "=== Step 6: S06_06 - Bayesian Mediation (egress) ==="
echo "Started: $(date)"
python scripts/pipeline/S06_06_bayesian_mediation_egress.py \
    --samples 1000 --chains 4 \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_06"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 7: S06_07 — Halfeye Posterior Plots (visualization)
# =============================================================================
echo ""
echo "=== Step 7: S06_07 - Halfeye Posterior Plots ==="
echo "Started: $(date)"
python scripts/pipeline/S06_07_bayesian_halfeye_plots.py \
    --combined --all --formula \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_07 halfeye_plots"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Step 8: S06_07 — Bayesian Mouse Metrics
# =============================================================================
echo ""
echo "=== Step 8: S06_07 - Bayesian Mouse Metrics ==="
echo "Started: $(date)"
python scripts/pipeline/S06_07_bayesian_mouse_metrics.py \
    --hq-variant "$VARIANT" \
    || { echo "FAILED: S06_07 mouse_metrics"; FAIL=$((FAIL+1)); }
echo "Completed: $(date)"

# =============================================================================
# Verify Outputs
# =============================================================================
echo ""
echo "============================================================"
echo "Output Verification"
echo "============================================================"

if [[ "$VARIANT" == "HQ_composite" ]]; then
    OUT_DIR="$OUT_BASE"
else
    OUT_DIR="${OUT_BASE}/${VARIANT}"
fi
MISSING=0

# S06_01: error + confidence + variance for 4 conditions
CONDITIONS="egress_magnitude temporal overlap mass_size"
for cond in $CONDITIONS; do
    for type in error confidence; do
        count=$(ls ${OUT_DIR}/bayesian_*_${type}_${cond}.csv 2>/dev/null | wc -l)
        if [[ "$count" -eq 0 ]]; then
            echo "  MISSING: S06_01 ${type} for ${cond}"
            MISSING=$((MISSING + 1))
        fi
    done
    if [[ ! -f "${OUT_DIR}/bayesian_hq_variance_${cond}.csv" ]]; then
        echo "  MISSING: S06_01 variance for ${cond}"
        MISSING=$((MISSING + 1))
    fi
done

# S06_02: metacognition outputs
count=$(ls ${OUT_DIR}/bayesian_metacognition_*.csv 2>/dev/null | wc -l)
if [[ "$count" -eq 0 ]]; then
    echo "  MISSING: S06_02 metacognition outputs"
    MISSING=$((MISSING + 1))
fi

# S06_03: bivariate outputs
count=$(ls ${OUT_DIR}/bayesian_bivariate_*.csv 2>/dev/null | wc -l)
if [[ "$count" -eq 0 ]]; then
    echo "  MISSING: S06_03 bivariate outputs"
    MISSING=$((MISSING + 1))
fi

# S06_04: latent class outputs
count=$(ls ${OUT_DIR}/bayesian_latent_class_*.csv 2>/dev/null | wc -l)
if [[ "$count" -eq 0 ]]; then
    echo "  MISSING: S06_04 latent class outputs"
    MISSING=$((MISSING + 1))
fi

# S06_05: combined GLMM outputs
count=$(ls ${OUT_DIR}/bayesian_combined_*.csv 2>/dev/null | wc -l)
if [[ "$count" -eq 0 ]]; then
    echo "  MISSING: S06_05 combined GLMM outputs"
    MISSING=$((MISSING + 1))
fi

# S06_06: mediation outputs
count=$(ls ${OUT_DIR}/bayesian_mediation_*.csv 2>/dev/null | wc -l)
if [[ "$count" -eq 0 ]]; then
    echo "  MISSING: S06_06 mediation outputs"
    MISSING=$((MISSING + 1))
fi

TOTAL_CSV=$(ls ${OUT_DIR}/*.csv 2>/dev/null | wc -l)
echo "  Output dir: $OUT_DIR"
echo "  Backup dir: $BACKUP_DIR"
echo "  Total CSV files: $TOTAL_CSV"
echo "  Missing expected outputs: $MISSING"

# =============================================================================
# Post-run: beta_sigma_hq comparison hint
# =============================================================================
echo ""
echo "============================================================"
echo "Covariate Sensitivity Comparison"
echo "============================================================"
echo "Compare beta_sigma_hq between runs:"
echo ""
echo "  No-covariate results (this run):"
for cond in $CONDITIONS; do
    echo "    ${OUT_DIR}/bayesian_hq_variance_${cond}.csv"
done
echo ""
echo "  With-covariate results (backup):"
for cond in $CONDITIONS; do
    echo "    ${BACKUP_DIR}/bayesian_hq_variance_${cond}.csv"
done
echo ""
echo "  Quick comparison (after both runs):"
echo "    python scripts/pipeline/S06_08_multi_variant_halfeye.py --fork both --all"

# =============================================================================
# MCMC Diagnostics Summary
# =============================================================================
echo ""
echo "============================================================"
echo "MCMC Diagnostics Check"
echo "============================================================"
LOG_FILE="cluster/logs/hq_no_cov_${SLURM_JOB_NAME:-hq_no_cov}_${SLURM_JOB_ID:-local}.out"
if [[ -f "$LOG_FILE" ]]; then
    DIV_COUNT=$(grep -c "divergence" "$LOG_FILE" 2>/dev/null || echo 0)
    RHAT_COUNT=$(grep -c "Rhat" "$LOG_FILE" 2>/dev/null || echo 0)
    echo "  Divergence warnings: $DIV_COUNT"
    echo "  Rhat warnings:       $RHAT_COUNT"
else
    echo "  (Log file not available for self-check; check .out file manually)"
fi

# =============================================================================
# Job Metrics
# =============================================================================
echo ""
echo "============================================================"
echo "JOB METRICS"
echo "============================================================"
echo "Variant:   $VARIANT"
echo "Covariates: NONE (no-covariate sensitivity run)"
echo "Start:     $START_TIME"
echo "End:       $(date)"
echo "Steps failed: $FAIL"
echo "Outputs missing: $MISSING"

if command -v sacct &>/dev/null && [[ -n "$SLURM_JOB_ID" ]]; then
    echo ""
    sacct -j "$SLURM_JOB_ID" \
        --format=JobID,Elapsed,MaxRSS,MaxVMSize,AllocCPUS,State%10 \
        2>/dev/null || true
fi

echo "============================================================"

if [[ "$FAIL" -eq 0 && "$MISSING" -eq 0 ]]; then
    echo "STATUS: $VARIANT (no-cov) COMPLETED SUCCESSFULLY"
    exit 0
else
    echo "STATUS: $VARIANT (no-cov) FAILED (steps_failed=$FAIL, missing=$MISSING)"
    exit 1
fi
