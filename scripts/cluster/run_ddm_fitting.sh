#!/bin/bash
#SBATCH --job-name=ddm_physics
#SBATCH --output=logs/ddm_%j.out
#SBATCH --error=logs/ddm_%j.err
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=standard

# =============================================================================
# DDM Fitting Script for HPC Cluster
# =============================================================================
#
# Usage:
#   sbatch run_ddm_fitting.sh                    # Default: egress only, 3 models
#   sbatch run_ddm_fitting.sh --all-egress       # All egress conditions
#   sbatch run_ddm_fitting.sh --models all       # All 7 models
#
# Prerequisites:
#   - conda environment with pyddm, pathos installed
#   - pip install pyddm pathos
#
# Estimated runtime:
#   - 3 models, egress only: ~30-60 min
#   - 7 models, all egress: ~2-4 hours
# =============================================================================

# Load environment
source ~/.bashrc
conda activate ds_env  # Adjust to your environment name

# Navigate to project root
cd "${SLURM_SUBMIT_DIR}/.." || cd /path/to/physics_dev

# Create logs directory if it doesn't exist
mkdir -p logs

# Print job info
echo "=============================================="
echo "DDM Fitting Job Started"
echo "=============================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"
echo "Memory: ${SLURM_MEM_PER_NODE}"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo ""

# Parse arguments (passed through sbatch)
SUBCONDITIONS="${1:-egress}"
MODELS="${2:-null,phase,phase_hq}"
N_CPUS="${SLURM_CPUS_PER_TASK:-4}"

# Handle shortcuts
if [ "$SUBCONDITIONS" == "--all-egress" ]; then
    SUBCONDITIONS="egress,egress+temporal,egress+overlap"
fi

if [ "$MODELS" == "all" ]; then
    MODELS="null,phase,phase_hq,phase_hq_urgency,hq_bias,hq_phases,full"
fi

echo "Configuration:"
echo "  Subconditions: ${SUBCONDITIONS}"
echo "  Models: ${MODELS}"
echo "  CPUs: ${N_CPUS}"
echo ""

# Run the DDM analysis
python scripts/analysis/09_pyddm_analysis.py \
    --subconditions "${SUBCONDITIONS}" \
    --models "${MODELS}" \
    --n-cpus "${N_CPUS}"

# Capture exit code
EXIT_CODE=$?

echo ""
echo "=============================================="
echo "Job Completed"
echo "=============================================="
echo "End time: $(date)"
echo "Exit code: ${EXIT_CODE}"

exit ${EXIT_CODE}
