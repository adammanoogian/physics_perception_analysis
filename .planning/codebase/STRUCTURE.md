# Codebase Structure

**Analysis Date:** 2026-01-28

## Directory Layout

```
physics_dev/
├── .claude/                          # Project instructions (CLAUDE.md)
├── .planning/                        # GSD planning outputs (this will be populated)
├── data/
│   ├── human_v2/                     # Archived v2 data
│   ├── human_v4/                     # Archived v4 data
│   ├── human_v5/                     # CURRENT: Primary analysis dataset
│   │   ├── human_data_cleaned.csv    # Authoritative: 50+ columns, 9,077 trials × 121 participants
│   │   ├── human_data_raw.csv        # Intermediate: Raw extraction output
│   │   ├── caps_scale_FULL.csv       # Participant-level CAPS with 4 subscales
│   │   ├── pdi_scale_FULL.csv        # Participant-level PDI with 4 subscales
│   │   ├── spq_scale_FULL.csv        # Participant-level SPQ with 4 subscales
│   │   ├── participant_summary.csv   # Participant-level aggregates
│   │   ├── quality_filter_log.csv    # QC filtering history
│   │   ├── analysis_outputs/         # Generated analysis outputs (CSV/metadata)
│   │   │   ├── stats/                # Statistical summaries (descriptive, inferential, effect_sizes)
│   │   │   ├── figures_metadata/     # Figure output tracking
│   │   │   ├── report_inputs/        # Data for final report generation
│   │   │   └── validation/           # Validation script outputs
│   │   ├── ddm_outputs/              # Drift Diffusion Model analysis outputs
│   │   └── archive/                  # Old/redundant files
│   ├── hallucinatory_quotient_scores.csv   # CRITICAL: HQ composite + cluster labels (computed in Layer 4)
│   ├── task_v5/                      # Physics task configuration
│   │   ├── batch_data.npy            # NumPy array of physics trajectories (path_number indexed)
│   │   ├── experiment_design.xlsx    # Condition group mappings (run_index → condition_group)
│   │   ├── gifs_restored/            # Example trial GIFs
│   │   └── example_gifs/
│   ├── task_v4/, task_v3/, task_v2/ # Archived versions
│   └── task_v5_vel_reduced/          # Variant data
│
├── scripts/
│   ├── analysis/                     # Numbered analysis scripts (Layer 4-8)
│   │   ├── 00_run_full_pipeline_v5.py        # MASTER ORCHESTRATOR (entry point)
│   │   ├── 01.7_plot_hq_visualizations.py    # HQ distribution plots + subscale comparisons
│   │   ├── 02.2_extract_mouse_trajectories.py
│   │   ├── 02.3_compute_mouse_metrics.py
│   │   ├── 02.4c_pca_analysis.py
│   │   ├── 02.4d_pc_regression.py
│   │   ├── 02.5_analyze_decision_style.py
│   │   ├── 02.6_dissect_decision_style.py
│   │   ├── 02.7_plot_mouse_metrics.py
│   │   ├── 02.10_plot_directional_bias_by_egress.py
│   │   ├── 02.12_plot_confidence_curves_by_subcondition.py
│   │   ├── 02_subcondition_analysis.py       # SUBCONDITION ORCHESTRATOR
│   │   ├── 02_subcondition_boxplots.py       # (called by orchestrator)
│   │   ├── 02_subcondition_statistics.py     # (called by orchestrator)
│   │   ├── 02_sublevel_regression_panels.py  # (called by orchestrator)
│   │   ├── 02_scale_regressions.py           # (excluded from pipeline; run manually)
│   │   ├── 03_select_representative_trials.py
│   │   ├── 04.1_analyze_control_directional_error.py
│   │   ├── 04.2_analyze_egress_trajectory_shift.py
│   │   ├── 04.4_subcondition_performance_panel.py
│   │   ├── 04.5_hallucinatory_quotient_pca_clustering.py  # HQ COMPUTATION (Layer 4)
│   │   ├── 04.6_confidence_threshold_by_manipulation.py
│   │   ├── 05_comprehensive_statistics_annotated.py
│   │   ├── 06_collate_analysis_summary.py
│   │   ├── 07_prepare_claude_report_input.py
│   │   ├── 08_analyze_slow_trials.py
│   │   ├── 08b_slow_trial_velocity_trajectories.py
│   │   ├── 08c_slow_trial_drift_diffusion.py
│   │   ├── 08d_mouse_trajectory_by_subcondition.py
│   │   ├── 08d_mouse_trajectory_pipeline.py
│   │   ├── 08d_slow_trials_scale_correlations.py
│   │   ├── 09_baseline_pre_post_analysis.py
│   │   ├── 09_pyddm_analysis.py               # EXCLUDED from pipeline (long runtime ~30 min)
│   │   ├── 10_learning_curves_analysis.py
│   │   ├── 11_hq_by_egress_magnitude.py
│   │   ├── 12_mlm_error_confidence_calibration.py
│   │   ├── 13_hq_magnitude_trajectory_analysis.py
│   │   ├── 14_subscale_analysis.py
│   │   ├── 15_export_document_statistics.py
│   │   ├── _archive/                  # Superseded scripts (consolidated_2026-01-08/)
│   │   └── __pycache__/
│   │
│   ├── data_pipeline/                # Numbered data processing scripts (Layer 1-3)
│   │   ├── 00_run_full_pipeline_v5.py        # Currently in analysis/ (symlink or copy?)
│   │   ├── 01_extract_raw_data.py            # LAYER 1: Raw data extraction
│   │   ├── 01.4_participant_timing_quality.py
│   │   ├── 02_prepare_cleaned_data.py        # LAYER 2: Data cleaning & enrichment
│   │   ├── 02.1_compute_metrics.py
│   │   ├── 02.3_compute_mouse_metrics.py
│   │   ├── 03_apply_quality_filters.py       # LAYER 3: Quality filtering (optional)
│   │   ├── 11_add_corrected_error_metrics.py
│   │   ├── add_catch_positions_to_batch.py
│   │   ├── compute_metrics.py
│   │   ├── config.py
│   │   ├── plotting.py
│   │   ├── README.md
│   │   ├── _archive/
│   │   └── __pycache__/
│   │
│   ├── utils/                        # Shared utilities and configuration
│   │   ├── analysis_config.py         # CRITICAL: Central config (metrics, paths, colors, reference lines)
│   │   ├── analysis_config_v4.py      # Legacy v4 config
│   │   ├── analysis_utils.py          # CRITICAL: Metric selection, reference lines, color palettes
│   │   ├── data_cleaning.py
│   │   ├── scale_plotting.py
│   │   ├── statistical_tests.py
│   │   ├── utils.py
│   │   ├── _archive/
│   │   └── __pycache__/
│   │
│   ├── validation/                   # Validation scripts (WIP_* prefix for work-in-progress)
│   │   ├── WIP_egress_analysis_*.py
│   │   ├── WIP_mouse_waiting_behavior.py
│   │   ├── WIP_waiting_behavior_figures.py
│   │   ├── _archive/
│   │   └── outputs/ (generated)
│   │
│   ├── reporting/                    # Report generation scripts
│   ├── visualization/                # Visualization utilities
│   ├── figures/                      # Figure generation utilities
│   └── cluster/                      # (Legacy)
│
├── figures/
│   ├── v2/, v4/                      # Archived output versions
│   ├── v5/                           # CURRENT: Generated figures (organized by analysis type)
│   │   ├── by_subcondition/          # Primary output: organized by subcondition
│   │   │   ├── egress/               # (one per subcondition: temporal, overlap, mass_size, egress+overlap, etc.)
│   │   │   │   ├── error/            # Error metric boxplots by level
│   │   │   │   ├── abs_error/        # Absolute error boxplots
│   │   │   │   ├── confidence/       # Confidence ratings
│   │   │   │   ├── rt/
│   │   │   │   ├── mouse_trajectory/ # Time-series trajectories by HQ
│   │   │   │   └── regressions/      # HQ regression panels
│   │   │   ├── temporal/
│   │   │   ├── overlap/
│   │   │   ├── mass_size/
│   │   │   ├── egress+overlap/
│   │   │   ├── egress+temporal/
│   │   │   ├── control_pre_post/     # Baseline control comparison
│   │   │   └── egress_crossover/     # Combined analysis (egress+overlap & egress+temporal)
│   │   ├── regressions/              # Scale regressions (02_scale_regressions.py output)
│   │   │   ├── caps/                 # CAPS scale vs metric regressions
│   │   │   ├── pdi/                  # PDI scale regressions
│   │   │   ├── spq/                  # SPQ scale regressions
│   │   │   └── hq/                   # HQ composite regressions
│   │   ├── hallucinatory_quotient/   # HQ distribution plots
│   │   ├── hq_egress_magnitude/      # HQ × egress magnitude interaction
│   │   ├── mouse_metrics/            # Mouse behavior summaries
│   │   ├── mouse_trajectories/       # Individual trajectories
│   │   ├── slow_trials/              # Slow (0.5×) trial analysis
│   │   ├── ddm/                      # Drift Diffusion Model output
│   │   ├── metacognition/            # HQ × error → confidence MLM
│   │   ├── subscale_analysis/        # Subscale correlations + PCA
│   │   ├── learning_curves/          # Learning over trials
│   │   ├── statistics_annotated/     # Table figures
│   │   ├── validation/               # WIP validation figures
│   │   ├── _archive_2026-01-13/      # Old figures (archived)
│   │   └── project-images/           # Non-analysis project images
│   └── trial_gifs/                   # Trial GIF exports
│
├── docs/
│   ├── 00_current_todos/
│   ├── 01_project_protocol/          # Study design documentation
│   ├── 02_pipeline_guide/            # CRITICAL REFERENCE DOCS
│   │   ├── FIGURE_OUTPUT_MAPPING.md  # Authoritative: Script → Figure path mapping
│   │   └── *.md files documenting pipeline stages
│   ├── 03_methods_reference/         # CRITICAL REFERENCE DOCS
│   │   ├── DATA_ORGANIZATION_REFERENCE.md    # Column naming (CRITICAL: CAPS_Intensity not Intrusiveness)
│   │   ├── DATA_PIPELINE_ARCHITECTURE.md     # Pipeline documentation
│   │   └── *.md files
│   ├── 04_scientific_reports/        # Manuscript drafts, results
│   │   └── archive/
│   └── legacy/                       # Old documentation
│
├── scales/                           # Questionnaire definitions (PDI, CAPS, SPQ)
├── physicsTask/                      # Physics simulation package
│   └── config/                       # Task configuration files (config_v5.json, etc.)
├── pyExps/                           # Legacy experiment code
├── lib/                              # Library code
│
├── .claude/                          # Project instructions (checked into git)
│   └── CLAUDE.md                     # CRITICAL: Read this for data/naming conventions
├── .git/                             # Git repository
├── .gitignore
├── environment.yml                   # Conda environment specification
├── requirements.txt                  # Python dependencies
├── README.md                         # Project overview
└── pipeline_run.log                  # Last pipeline execution log
```

## Directory Purposes

**data/human_v5/:**
- Purpose: Primary analysis-ready human behavioral data
- Contains: Trial-level CSV files, participant-level scales, analysis outputs
- Key files:
  - `human_data_cleaned.csv` - Authoritative dataset (use this for all analysis)
  - `quality_filter_log.csv` - What was filtered and why
  - `participant_summary.csv` - Aggregated participant-level data
- Generated by: Data pipeline (Layers 1-3)

**data/human_v5/analysis_outputs/:**
- Purpose: Generated analysis metadata, statistics, document info
- Contains: CSV summaries, figure metadata, report input data
- Subdirectories: `stats/` (descriptive, inferential, effect_sizes), `figures_metadata/`, `report_inputs/`, `validation/`

**data/task_v5/:**
- Purpose: Physics task configuration and batch data
- Key files:
  - `batch_data.npy` - Physics trajectories (indexed by path_number 0-N)
  - `experiment_design.xlsx` - Mapping of run_index to condition_group
- Used by: All analysis (physics alignment, endpoint computation)

**data/hallucinatory_quotient_scores.csv:**
- Purpose: CRITICAL: Authoritative source of HQ scores and cluster labels
- Location: Project root data/ directory
- Format: Participant × columns (HQ_composite, cluster_label, PDI_*, CAPS_*, SPQ_*)
- Generated by: `04.5_hallucinatory_quotient_pca_clustering.py` (Layer 4)
- Merged into: `human_data_cleaned.csv` by `02_prepare_cleaned_data.py` (Layer 2)

**scripts/analysis/:**
- Purpose: All post-data-preparation analysis
- Contains: Numbered scripts (01.7, 02.*, 03.*, ... 15_*) called by orchestrator or manually
- Entry points:
  - `00_run_full_pipeline_v5.py` - Master orchestrator
  - `02_subcondition_analysis.py` - Subcondition orchestrator
  - Individual numbered scripts for manual runs

**scripts/data_pipeline/:**
- Purpose: Data extraction, cleaning, quality filtering
- Contains: Numbered scripts (01_*, 02_*, 03_*, 11_*) run sequentially
- Entry point: `00_run_full_pipeline_v5.py` (calls these in Stage 01)

**scripts/utils/:**
- Purpose: Shared code and configuration
- Key files:
  - `analysis_config.py` - Metrics, paths, reference lines, colors (import this)
  - `analysis_utils.py` - Metric selection, reference lines, HQ grouping functions

**scripts/validation/:**
- Purpose: Development/testing scripts with WIP_ prefix
- Pattern: `WIP_{description}_{date}.py` while developing
- Location of outputs: `figures/validation/` (figures), `data/human_v5/analysis_outputs/validation/` (data)
- Promotion: Move to `scripts/analysis/` with numbered prefix after review

**figures/v5/:**
- Purpose: Generated publication figures
- Organization: By analysis type (by_subcondition/, regressions/, hallucinatory_quotient/, etc.)
- All files dated 2026-01-12 or later are current; older files in `_archive_2026-01-13/`

**docs/02_pipeline_guide/, docs/03_methods_reference/:**
- Purpose: Critical documentation for understanding data and methods
- Key files:
  - `DATA_ORGANIZATION_REFERENCE.md` - Column definitions, naming conventions
  - `DATA_PIPELINE_ARCHITECTURE.md` - Full pipeline documentation
  - `FIGURE_OUTPUT_MAPPING.md` - Script → output figure mapping

## Key File Locations

**Entry Points:**
- `scripts/data_pipeline/00_run_full_pipeline_v5.py` - Master orchestrator (runs entire pipeline)
- `scripts/analysis/00_run_full_pipeline_v5.py` - Alternative entry point location
- `scripts/analysis/02_subcondition_analysis.py` - Subcondition analysis orchestrator

**Configuration:**
- `scripts/utils/analysis_config.py` - Primary config (import this in all analysis scripts)
- `.claude/CLAUDE.md` - Project instructions and conventions

**Core Logic:**
- `scripts/data_pipeline/01_extract_raw_data.py` - Raw data extraction (Layer 1)
- `scripts/data_pipeline/02_prepare_cleaned_data.py` - Data cleaning & enrichment (Layer 2)
- `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py` - HQ score computation (Layer 4)
- `scripts/analysis/02_subcondition_analysis.py` - Consolidated subcondition analysis (Layer 6)

**Testing:**
- `scripts/validation/WIP_*.py` - Work-in-progress validation scripts

## Naming Conventions

**Files:**
- Data files: lowercase_with_underscores.csv
- Scripts: `{stage}_{description}.py` or `{stage}.{substage}_{description}.py`
  - Example: `01_extract_raw_data.py`, `02.7_plot_mouse_metrics.py`, `04.5_hallucinatory_quotient_pca_clustering.py`
- WIP scripts: `WIP_{description}_{date}.py` (e.g., `WIP_egress_analysis_20250125.py`)
- Promoted scripts: Move to numbered prefix without WIP_ prefix

**Directories:**
- Data: `{version}` prefix (v2, v4, v5)
- Analysis outputs: `{metric_type}` or `{analysis_stage}` (e.g., `by_subcondition/`, `regressions/`, `mouse_metrics/`)
- Archive: `_archive_{date}` prefix (e.g., `_archive_2026-01-13/`)

**Figures:**
- Naming: `{description}.png` or `{description}_{variation}.png`
- Draft figures: `DRAFT_{description}.png` (in validation/)
- Archive: Moved to `_archive_*` subdirectories when outdated

**CSV Data:**
- Raw output: `{stage}_{description}.csv` (e.g., `quality_filter_log.csv`)
- Scale data: `{scale}_scale_FULL.csv` (e.g., `caps_scale_FULL.csv`)
- Column names: UPPER_CASE or mixedCase depending on source (e.g., `CAPS_Intensity`, `HQ_composite`)
- CRITICAL: Use `CAPS_Intensity` NOT `CAPS_Intrusiveness` (see CLAUDE.md)

## Where to Add New Code

**New Feature (Analysis):**
- Primary code: `scripts/analysis/{NN}_{description}.py` (where NN is next number in sequence)
- Tests: `scripts/validation/WIP_{description}_{date}.py` (develop here first)
- After review: Move to `scripts/analysis/` with final numbering
- Call from: `00_run_full_pipeline_v5.py` in appropriate stage

**New Component/Module (Shared Utility):**
- Implementation: `scripts/utils/{module_name}.py` (follow existing pattern)
- Import in: Any analysis script via `from analysis_utils import function_name`
- Example: Functions like `select_metric_for_condition()`, `add_endpoint_reference_lines()` go here

**Utilities:**
- Shared helpers: `scripts/utils/` (avoid duplicating logic)
- Config: Update `scripts/utils/analysis_config.py` if adding new metrics or paths
- Don't create new config files; use AnalysisConfig class

**Data Processing Pipeline:**
- New extraction logic: `scripts/data_pipeline/{NN}_{description}.py`
- Call from: Stage 01-02 of `00_run_full_pipeline_v5.py`
- Output: `data/human_v5/{output_file}.csv`

**Figures & Visualizations:**
- Output directory: `figures/v5/{analysis_type}/` (create subdirectory if needed)
- Validation: Output to `figures/validation/DRAFT_*.png` during development
- Production: Move to `figures/v5/` with final naming after review

## Special Directories

**scripts/analysis/_archive/:**
- Purpose: Superseded analysis scripts (consolidated 2026-01-08)
- Generated: When multiple related scripts merged into one orchestrator
- Committed: Yes (for history)
- Content: Old versions like `02.d_generate_v5_scale_regressions.py` (functionality now in `02_scale_regressions.py`)

**figures/v5/_archive_2026-01-13/:**
- Purpose: Old/outdated figures (619 files, 230 MB)
- Committed: No (too large, tracked separately)
- When created: After pipeline run on 2026-01-13, identified files older than 2026-01-12
- Reason: Kept for reference; marked as archive to avoid confusion

**data/human_v5/archive/:**
- Purpose: Redundant or old data files
- Generated: During data cleaning and consolidation
- Committed: No (large files)
- Content: Duplicate CSVs, old versions

---

*Structure analysis: 2026-01-28*
