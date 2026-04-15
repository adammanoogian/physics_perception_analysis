# Technology Stack

**Analysis Date:** 2026-01-28

## Languages

**Primary:**
- Python 3.10 - All analysis scripts, data processing, and visualization

## Runtime

**Environment:**
- Conda (miniforge3)
- Environment name: `physics_dev`
- Python 3.10 (specified in `environment.yml`)

**Package Manager:**
- Conda (primary package management)
- pip (secondary, for packages unavailable on conda-forge)
- Lockfile: `environment.yml` (available, see below)

## Frameworks

**Core Analysis:**
- NumPy >= 1.24 - Numerical computation and array operations
- Pandas >= 2.0 - Data manipulation, CSV I/O, merging, aggregation
- Matplotlib >= 3.7 - Figure generation and plotting
- Seaborn >= 0.12 - Statistical data visualization, heatmaps, distributions
- SciPy >= 1.10 - Statistical functions, signal processing

**Statistics & Modeling:**
- scikit-learn >= 1.2 - Machine learning (K-means clustering, PCA), preprocessing
- statsmodels >= 0.14 - Statistical modeling (linear regression, mixed-effects models)
- PyDDM >= 0.9.0 - Drift diffusion modeling for decision-making analysis (pip-only)

**Physics Simulation:**
- Custom in-house physics engine: `physicsTask` package
  - Located: `physicsTask/core/engine.py`
  - 2D physics simulation with gravity, drag, elastic collisions
  - Supports manipulation parameters: egress, overlap, temporal, mass

**Build/Dev:**
- setuptools (implicit via conda)
- No explicit build system (pure Python scripts)

## Key Dependencies

**Critical:**
- numpy, pandas - Data ingestion and manipulation
- matplotlib, seaborn - All figure generation
- scikit-learn - Clustering (HQ grouping via k-means), PCA on subscales
- statsmodels - Regression analyses, mixed-effects modeling (MLM for error-confidence calibration)
- pyddm - Drift diffusion modeling (Stage 07 analysis, computationally intensive ~30 min)

**Infrastructure:**
- pathlib - File/directory path handling (all scripts)
- json - Configuration parsing (scales/, task config)
- argparse - CLI argument parsing (pipeline scripts)
- warnings - Suppression of deprecation messages
- datetime - Timestamp logging
- subprocess - Pipeline orchestration in `00_run_full_pipeline_v5.py`

**Physics/Geometry:**
- math (stdlib) - Trigonometry for angle calculations, vector math
- numpy.linalg - Matrix operations (PCA, regression matrices)

## Configuration

**Environment:**
- Stored in: `environment.yml`
- Created via: `conda env create -f environment.yml`
- Updated via: `conda env update -f environment.yml --prune`
- Export via: `conda env export > environment_lock.yml`

**Build:**
- Analysis config: `scripts/utils/analysis_config.py`
  - Metric definitions (error, confidence, RT)
  - Subcondition labels and grouping
  - Scale column naming conventions
  - Reference line specifications
  - Color palettes for HQ visualization

**Task Configuration:**
- Task design: `data/task_v5/batch_data.npy` (physics simulation conditions, pre-computed)
- Experiment metadata: `data/task_v5/actual_physics_conditions.csv` (manipulation parameters by trial)
- Example stimuli: `data/task_v5/example_gifs/` (GIF demonstrations of each condition)

**Data Definitions:**
- Scale column names: `scripts/utils/analysis_config.py` (CRITICAL: `CAPS_Intensity` not `CAPS_Intrusiveness`)
- Authoritative reference: `docs/03_methods_reference/DATA_ORGANIZATION_REFERENCE.md`

## Platform Requirements

**Development:**
- Windows (10+) or Linux with Python 3.10+
- Conda/Mamba for environment management
- ~2-4 GB disk space for data + figures (dependent on analysis outputs)
- RAM: 4GB minimum, 8GB recommended (for full pipeline)

**Execution Environment:**
- CPU: Multi-core recommended for parallel operations (numpy/pandas operations are parallelized)
- No GPU utilization in current pipeline
- No cloud/remote dependencies

**Production/Deployment:**
- Analysis outputs generated to local filesystem only
- No web server, API, or cloud infrastructure required
- Figures saved as PNG (matplotlib)
- Data saved as CSV (pandas)

## Dependency Versions

**Specified in `environment.yml`:**
```yaml
dependencies:
  - python=3.10
  - numpy>=1.24
  - pandas>=2.0
  - matplotlib>=3.7
  - scipy>=1.10
  - seaborn>=0.12
  - scikit-learn>=1.2
  - statsmodels>=0.14
  - pip
  - pip:
    - pyddm>=0.9.0
```

**Lock File:**
- Run `conda env export > environment_lock.yml` to generate frozen dependency versions
- Use `environment_lock.yml` for exact reproducibility in CI/HPC environments

## Optional Dependencies (Commented in `environment.yml`)

**Multimedia (for GIF generation):**
- pygame - Window rendering (commented)
- imageio - Image I/O for animation (commented)
- pillow - Image processing (commented)

**Jupyter:**
- ipykernel - Jupyter kernel (commented)
- jupyter - Interactive notebooks (commented)

## Custom Packages

**physicsTask:**
- Location: `physicsTask/` (in-tree package)
- Not distributed, used locally
- Modules:
  - `physicsTask.core.engine` - Physics simulation engine
  - `physicsTask.experiment.conditions` - Experimental design
  - `physicsTask.visualization.display` - Visualization utilities

**scripts utility modules:**
- `scripts.utils.analysis_config` - Configuration and constants
- `scripts.utils.analysis_utils` - Shared analysis functions
- `scripts.utils.statistical_tests` - Statistical test wrappers
- `scripts.utils.data_cleaning` - Data cleaning utilities
- `scripts.utils.scale_plotting` - Scale visualization helpers

---

*Stack analysis: 2026-01-28*
