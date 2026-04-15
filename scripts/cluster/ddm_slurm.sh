#!/bin/bash
#SBATCH --job-name=ddm_analysis
#SBATCH --output=ddm_%j.out
#SBATCH --error=ddm_%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=standard

# =============================================================================
# DDM Analysis - SLURM Cluster Submission Script
# =============================================================================
#
# Usage:
#   sbatch ddm_slurm.sh                    # Default: subset preset
#   sbatch ddm_slurm.sh quick              # Quick test
#   sbatch ddm_slurm.sh standard           # Standard analysis
#   sbatch ddm_slurm.sh full               # Full analysis (update time/cpus!)
#
# For full analysis, consider:
#   sbatch --time=12:00:00 --cpus-per-task=8 ddm_slurm.sh full
#
# =============================================================================

# Get preset from command line argument (default: subset)
PRESET=${1:-subset}

echo "=============================================="
echo "DDM Analysis - SLURM Job"
echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Preset: $PRESET"
echo "Start time: $(date)"
echo "=============================================="

# Load modules (adjust for your cluster)
# module load python/3.9
# module load anaconda

# Activate conda environment (adjust path for your cluster)
# source /path/to/conda/bin/activate
# conda activate ds_env

# Navigate to project directory
cd $SLURM_SUBMIT_DIR
# Or use absolute path:
# cd /path/to/physics_dev

# Run DDM analysis with cluster-appropriate settings
python scripts/cluster/ddm_runner.py $PRESET --n-cpus $SLURM_CPUS_PER_TASK

echo "=============================================="
echo "End time: $(date)"
echo "=============================================="
