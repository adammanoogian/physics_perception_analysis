# Architecture

**Analysis Date:** 2026-01-28

## Pattern Overview

**Overall:** Data Pipeline to Analysis Pipeline (Sequential Processing)

**Key Characteristics:**
- Three-stage linear data processing: raw extraction → cleaning & enrichment → analysis & visualization
- Modular orchestration with consolidated entry points that call specialized sub-scripts
- Config-driven behavior via `analysis_config.py` and CLI arguments
- Heavy use of NumPy arrays for physics simulation data (batch_data.npy) merged with trial-level CSV data
- Hierarchical metric computation: raw error → z-scores → directional/midpoint modes → regression analysis

## Layers

**Layer 1: Data Extraction & Ingestion:**
- Purpose: Load raw participant data from multiple sources and consolidate into single trial-level dataset
- Location: `scripts/data_pipeline/01_extract_raw_data.py`
- Contains: Participant CSV parsing, Prolific ID validation, scale extraction (PDI, CAPS, SPQ with subscales)
- Depends on: Raw data files from experiment (`.data` directory), hardcoded raw data path in script
- Used by: Layer 2 cleaning pipeline
- Output: `data/human_v5/human_data_raw.csv` + scale CSV files (`*_scale_FULL.csv`)

**Layer 2: Data Cleaning & Enrichment:**
- Purpose: Fix physics alignment, merge experiment design metadata, compute error metrics, add trajectory categories, merge HQ scores
- Location: `scripts/data_pipeline/02_prepare_cleaned_data.py`
- Contains: Physics lookup generation from `batch_data.npy`, condition_group mapping, subcondition derivation, z-score computation, HQ merge
- Depends on: `human_data_raw.csv`, `batch_data.npy`, `experiment_design.xlsx`, `hallucinatory_quotient_scores.csv`
- Used by: All analysis scripts
- Output: `data/human_v5/human_data_cleaned.csv` (authoritative analysis-ready dataset with 50+ columns)

**Layer 3: Quality Filtering:**
- Purpose: Remove low-quality participants and outlier trials using multi-level filtering
- Location: `scripts/data_pipeline/03_apply_quality_filters.py`
- Contains: FrameRate filtering (participant-level), error SD filtering (trial & level-specific), RT SD filtering (trial & level-specific)
- Depends on: `human_data_cleaned.csv`, CLI thresholds
- Used by: Optional preprocessing before analysis (modifies cleaned data in-place)
- Output: Overwrites `human_data_cleaned.csv`, logs to `quality_filter_log.csv`

**Layer 4: HQ Score Computation & Visualization:**
- Purpose: Extract psychometric subscales, compute composite HQ scores, cluster into groups, visualize distributions
- Location: `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py` (computation), `scripts/analysis/01.7_plot_hq_visualizations.py` (visualization)
- Contains: PCA on 12 subscales (PDI, CAPS, SPQ), k-means clustering (k=2 default, k=3 optional), HQ composite scaling
- Depends on: `human_data_cleaned.csv`, subscale columns (PDI_Endorsement, CAPS_Intensity, etc.)
- Used by: Layer 5 analysis (HQ merge into cleaned data)
- Output: `data/hallucinatory_quotient_scores.csv` (authoritative HQ source)

**Layer 5: Mouse Trajectory & Behavioral Metrics:**
- Purpose: Extract time-series mouse trajectories, compute decision style and behavioral metrics
- Location: `scripts/analysis/02.2_extract_mouse_trajectories.py`, `scripts/analysis/02.3_compute_mouse_metrics.py`, `scripts/analysis/02.5_analyze_decision_style.py`
- Contains: Mouse position trajectory extraction from trial arrays, velocity/acceleration computation, PCA-based decision style clustering
- Depends on: `human_data_cleaned.csv`, mouse tracking data in columns
- Used by: Trajectory visualization, decision style analysis
- Output: Mouse trajectories (intermediate), behavioral metrics appended to cleaned data, decision style cluster labels

**Layer 6: Subcondition Analysis (Consolidated Orchestrator):**
- Purpose: Generate all subcondition-based analyses in single orchestrator with data reuse
- Location: `scripts/analysis/02_subcondition_analysis.py` (main), calls sub-modules via imports
- Contains: Calls to 02_subcondition_boxplots.py, 02_scale_regressions.py, 02_sublevel_regression_panels.py, 02_subcondition_statistics.py
- Depends on: `human_data_cleaned.csv`, `batch_data.npy` (endpoint lookup), CLI flags (--boxplots, --regressions, etc.)
- Used by: Master pipeline
- Output: `figures/v5/by_subcondition/` directory tree with PNG figures, CSV statistics

**Layer 7: HQ-Specific Analyses:**
- Purpose: Analyze relationships between psychometric scales and task performance, metacognitive calibration, PCA on subscales
- Location: `scripts/analysis/11_hq_by_egress_magnitude.py`, `scripts/analysis/12_mlm_error_confidence_calibration.py`, `scripts/analysis/14_subscale_analysis.py`
- Contains: Mixed-effects modeling (HQ × error on confidence), subscale correlation matrices, PCA biplot analysis
- Depends on: `human_data_cleaned.csv`, subscale columns, pre-computed HQ scores
- Used by: Publication figures, results reporting
- Output: `figures/v5/metacognition/`, `figures/v5/subscale_analysis/`, corresponding CSV summaries

**Layer 8: Specialized Analyses:**
- Purpose: Slow trial analysis, learning curves, DDM (Drift Diffusion Model), control trial analysis
- Location: `scripts/analysis/08_analyze_slow_trials.py`, `scripts/analysis/10_learning_curves_analysis.py`, `scripts/analysis/09_pyddm_analysis.py`, `scripts/analysis/09_baseline_pre_post_analysis.py`
- Contains: Subset filtering by speed/trial number, model fitting, trajectory plotting
- Depends on: `human_data_cleaned.csv`, `batch_data.npy`, trial-level metadata
- Used by: Publication figures, supplementary results
- Output: `figures/v5/slow_trials/`, `figures/v5/ddm/`, `figures/v5/by_subcondition/control_pre_post/`

**Layer 9: Reporting & Summary:**
- Purpose: Export analysis metadata, statistics tables, document structure information for publication
- Location: `scripts/analysis/06_collate_analysis_summary.py`, `scripts/analysis/07_prepare_claude_report_input.py`, `scripts/analysis/15_export_document_statistics.py`
- Contains: CSV summary generation, figure metadata extraction, document structure tables
- Depends on: All analysis outputs, `human_data_cleaned.csv`
- Used by: Final reports, Claude prompt context
- Output: `data/human_v5/analysis_outputs/` subdirectories

## Data Flow

**Primary Data Flow:**

1. **Raw Data Ingestion** → Load participant CSV files + scale CSV files (Layer 1)
2. **Physics Alignment Fix** → Merge correct physics from batch_data.npy by path_number lookup (Layer 2)
3. **Experiment Design Merge** → Add condition_group, block_type, manipulation levels (Layer 2)
4. **Error Metric Computation** → Compute error_raw_directional, z-scores (Layer 2)
5. **Trajectory Category** → Compute opposing/concordant/perpendicular classification (Layer 2)
6. **HQ Score Merge** → LEFT JOIN hallucinatory_quotient_scores.csv on participant (Layer 2)
7. **Quality Filtering** (Optional) → Remove low FrameRate participants, SD outliers (Layer 3)
8. **Analysis-Ready Data** → human_data_cleaned.csv with 50+ columns ready for all analyses
9. **Subcondition Filtering** → Filter to specific subcondition, is_deviating status (Layer 6)
10. **Metric Selection** → Choose error metric based on condition type (directional vs midpoint) (Layer 6)
11. **Visualization & Statistics** → Generate figures, compute statistics per subcondition (Layer 6)

**HQ Score Dependency Chain:**
- PDI/CAPS/SPQ subscales extracted in Layer 1 → Layer 4 computes HQ composite + cluster labels → Layer 2 merges HQ into cleaned data → Layers 6-7 use HQ for grouping/modeling

**State Management:**
- Minimal mutable state; primarily functional data transformations via pandas DataFrames
- Configuration via `analysis_config.py` read once at module import
- CLI arguments override defaults in orchestrator scripts
- Figure outputs written immediately to prevent loss; no multi-step state accumulation

## Key Abstractions

**AnalysisConfig Class:**
- Purpose: Centralized configuration for metrics, scales, file paths
- Location: `scripts/utils/analysis_config.py`
- Pattern: Class with class variables for all paths, metrics, colors, reference line specifications
- Example usage: `from analysis_config import AnalysisConfig; config = AnalysisConfig(); config.METRICS['error_from_physics']`
- Used by: All analysis scripts via import

**Metric Selection Functions:**
- Purpose: Choose appropriate error metric based on condition type
- Location: `scripts/utils/analysis_utils.py` (`select_metric_for_condition()`, `get_metric_mode()`)
- Pattern: Simple conditional logic based on condition name → directional vs midpoint mode
- Used by: Boxplot scripts, regression scripts to decide which metric to plot

**Reference Line Management:**
- Purpose: Add physicist-interpretable reference lines to error plots
- Location: `scripts/utils/analysis_utils.py` (`get_reference_lines()`, `add_endpoint_reference_lines()`)
- Pattern: Get reference specs from config → compute endpoint positions from batch_data → draw matplotlib lines
- Used by: All error metric plotting (boxplots, regressions)

**Subcondition Filter Lookup:**
- Purpose: Map condition_group + subcondition to filter condition
- Location: Embedded in analysis scripts
- Pattern: Create boolean mask `df[df['subcondition'] == 'egress']` (NOT `df[df['egress'] != 0]`)
- Rationale: Baseline values non-zero for some manipulations (overlap=1.0 = no manipulation)

**HQ Grouping Functions:**
- Purpose: Map cluster_label (from HQ scores) to HQ_group (Low/High/Medium)
- Location: `scripts/utils/analysis_utils.py` (`create_hq_group_column()`)
- Pattern: Binary split on HQ_composite median (k=2) or ternary split (k=3 optional)
- Color mapping: Low=#4292c6 (blue), High=#ef3b2c (red), Medium=#fd8d3c (orange)

## Entry Points

**Master Pipeline Orchestrator:**
- Location: `scripts/data_pipeline/00_run_full_pipeline_v5.py`
- Triggers: Manual execution, typically scheduled run
- Responsibilities: Define 9 pipeline stages, execute each script sequentially, log runtime, manage timing
- Flow: Data extraction → Cleaning → Quality filtering → HQ computation → Mouse metrics → Subcondition analysis → HQ-specific → Specialized → Reporting

**Individual Data Prep Scripts:**
- `scripts/data_pipeline/01_extract_raw_data.py`: Extract raw behavioral data and scales
- `scripts/data_pipeline/02_prepare_cleaned_data.py`: Merge physics, design, compute metrics
- `scripts/data_pipeline/03_apply_quality_filters.py`: Remove low-quality data (optional)

**Individual Analysis Orchestrators:**
- `scripts/analysis/02_subcondition_analysis.py`: Main subcondition analysis entry point (replaces individual scripts)
- `scripts/analysis/04.5_hallucinatory_quotient_pca_clustering.py`: Compute HQ scores
- `scripts/analysis/01.7_plot_hq_visualizations.py`: Visualize HQ distributions

**Manual/Specialized Analysis:**
- `scripts/analysis/09_pyddm_analysis.py`: Long-running DDM (excluded from auto-pipeline)
- `scripts/analysis/02_scale_regressions.py`: Scale regressions (excluded, data sufficiency issues)
- Various numbered scripts called by orchestrator or run manually

## Error Handling

**Strategy:** Fail-fast with informative console output, no silent failures

**Patterns:**
- Print section headers ("=" * 80) to mark progress boundaries
- Check for required input files before processing; raise FileNotFoundError if missing
- Validate data integrity (e.g., all participants in HQ file, no NaN in critical columns)
- Use argparse for CLI validation with helpful --help text
- Print row counts at each stage to detect unexpected data loss
- Save figures immediately after generation to catch I/O errors early
- Use `--dry-run` flags to preview changes without modifying data

**Example:** `02_prepare_cleaned_data.py` prints "Loaded: X trials, Y participants" at each stage

## Cross-Cutting Concerns

**Logging:**
- Approach: Print-based logging to console with descriptive section headers
- No formal logging framework; messages include stage name, row counts, file paths
- Quality filter log written to CSV: `quality_filter_log.csv`

**Validation:**
- Approach: Implicit via data merging; mismatched keys result in NaN columns (visible as errors downstream)
- No explicit schema validation; rely on pandas dtypes
- Participant filtering: Exclude test participants (physics_*, PARTICIPANT_*) unless --include-test flag set
- Trial filtering: Always filter to `is_deviating == True` for DDM/error analysis (non-deviating trials have coincident endpoints)

**Authentication:**
- Approach: Not applicable (local data pipeline)

**Performance Optimization:**
- Load data once, filter multiple times (Layer 6 orchestrator data reuse)
- Use `gc.collect()` to manage memory in long-running scripts
- NumPy array lookups (batch_data.npy) use direct indexing by path_number (O(1)) not linear search
- Matplotlib uses 'Agg' backend in scripts to avoid X11 display overhead

---

*Architecture analysis: 2026-01-28*
