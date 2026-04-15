#!/bin/bash
# =============================================================================
# Physics Dev — M3 Cluster Environment Setup
# =============================================================================
# Sets up the shared ds_env conda environment on Monash M3 (MASSIVE).
# This env is shared with psilocybin_prl_analyses.
#
# Usage:
#   module load miniforge3
#   bash cluster/00_setup_env.sh
#
# Prerequisites:
#   - Must be on M3 login node
#   - Run 'module load miniforge3' first
#
# Reference: https://docs.erc.monash.edu/Compute/HPC/M3/Software/Conda/
# =============================================================================

set -e

echo "============================================================"
echo "Physics Dev — M3 Environment Setup (ds_env)"
echo "============================================================"

# =============================================================================
# Step 1: Check prerequisites
# =============================================================================
if [[ ! -d "/scratch" ]]; then
    echo "WARNING: /scratch not found. Are you on M3?"
fi

if ! command -v conda &>/dev/null; then
    echo "ERROR: conda not found!"
    echo ""
    echo "Run first:"
    echo "  module load miniforge3"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"
echo "Project root: $PROJECT_ROOT"
echo ""

# =============================================================================
# Step 2: Configure conda to use scratch (M3 requirement)
# =============================================================================
if [[ -z "$PROJECT" ]]; then
    if [[ "$PROJECT_ROOT" =~ /scratch/([^/]+)/ ]]; then
        PROJECT="${BASH_REMATCH[1]}"
        echo "Detected HPC project: $PROJECT"
    elif [[ "$PROJECT_ROOT" =~ /projects/([^/]+)/ ]]; then
        PROJECT="${BASH_REMATCH[1]}"
        echo "Detected HPC project: $PROJECT"
    else
        echo "Could not auto-detect HPC project ID."
        read -p "Enter your M3 project ID (e.g., fc37): " PROJECT
    fi
fi

if [[ -z "$PROJECT" ]]; then
    echo "ERROR: PROJECT ID is required for M3 scratch storage."
    exit 1
fi

CONDA_HOME="/scratch/$PROJECT/$USER/conda"
echo ""
echo "Configuring conda to use scratch storage..."
echo "  CONDA_HOME: $CONDA_HOME"

mkdir -p "$CONDA_HOME/pkgs" "$CONDA_HOME/envs"

if ! grep -q "$CONDA_HOME" ~/.condarc 2>/dev/null; then
    conda config --add pkgs_dirs "$CONDA_HOME/pkgs"
    conda config --add envs_dirs "$CONDA_HOME/envs"
    echo "  Updated ~/.condarc"
else
    echo "  Conda already configured for scratch"
fi

# =============================================================================
# Step 3: Create or update environment
# =============================================================================
echo ""

ENV_NAME="ds_env"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment '${ENV_NAME}' already exists."
    read -p "Remove and recreate? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing environment..."
        mamba env remove -n "$ENV_NAME" -y 2>/dev/null || conda env remove -n "$ENV_NAME" -y
    else
        echo "Updating existing environment..."
        mamba env update -f environment.yml --prune 2>/dev/null || conda env update -f environment.yml --prune
        echo "Done!"
        exit 0
    fi
fi

echo ""
echo "Creating conda environment '${ENV_NAME}'..."
echo "This may take a few minutes..."
echo ""

mamba env create -f environment.yml 2>/dev/null || conda env create -f environment.yml

# =============================================================================
# Step 4: Verify key packages
# =============================================================================
echo ""
echo "============================================================"
echo "Verifying installation..."
echo "============================================================"

conda run -n "$ENV_NAME" python -c "
import sys
checks = {}
try:
    import jax; checks['jax'] = jax.__version__
except ImportError: checks['jax'] = 'MISSING'
try:
    import numpyro; checks['numpyro'] = numpyro.__version__
except ImportError: checks['numpyro'] = 'MISSING'
try:
    import pymc; checks['pymc'] = pymc.__version__
except ImportError: checks['pymc'] = 'MISSING'
try:
    import arviz; checks['arviz'] = arviz.__version__
except ImportError: checks['arviz'] = 'MISSING'
try:
    import pyhgf; checks['pyhgf'] = pyhgf.__version__
except ImportError: checks['pyhgf'] = 'MISSING'
try:
    import pandas; checks['pandas'] = pandas.__version__
except ImportError: checks['pandas'] = 'MISSING'

failed = [k for k, v in checks.items() if v == 'MISSING']
for k, v in checks.items():
    mark = 'x' if v == 'MISSING' else '+'
    print(f'  [{mark}] {k}: {v}')

if failed:
    print(f'\nERROR: Missing packages: {failed}')
    sys.exit(1)
print('\nAll packages verified.')
"

JAX_VERSION=$(conda run -n "$ENV_NAME" python -c "import jax; print(jax.__version__)" 2>/dev/null)
if [[ "$JAX_VERSION" < "0.4.26" || "$JAX_VERSION" > "0.4.31" ]]; then
    echo "  WARNING: JAX $JAX_VERSION outside expected range (0.4.26-0.4.31)"
    echo "  pyhgf requires jax<0.4.32"
fi

echo ""
echo "============================================================"
echo "SUCCESS! Environment '${ENV_NAME}' ready."
echo "============================================================"
echo ""
echo "Location: $CONDA_HOME/envs/${ENV_NAME}"
echo ""
echo "Activate:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "Works with:"
echo "  - physics_dev (this project)"
echo "  - psilocybin_prl_analyses"
echo ""
echo "NOTE: Do NOT run 'conda init' - it breaks Strudel."
echo "============================================================"
