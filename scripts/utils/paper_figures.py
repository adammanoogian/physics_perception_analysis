"""
Paper Figures Configuration
===========================

Defines scripts that produce publication figures vs exploratory analyses.
Used by 00_run_pipeline.py with --paper-only flag.

Based on paper_figures_manifest.csv (62 figures across 10 categories).

Note: Bayesian scripts (S06_*) require --bayesian flag in pipeline,
but are included in paper manifest for reproducibility.
"""

from __future__ import annotations

# Scripts that produce paper figures (run with --paper-only)
# Format: (script_name, description)
PAPER_SCRIPTS = [
    # S01: Data Extraction & Cleaning (all required)
    ("S01_01_extract_raw_data.py", "Extract raw behavioral data"),
    ("S01_02_prepare_cleaned_data.py", "Prepare cleaned data"),
    ("S01_03_apply_quality_filters.py", "Apply quality filters"),
    # S02: Quality Control & HQ Scoring
    ("S02_02_hq_pca_clustering.py", "HQ clustering and composite scores"),
    ("S02_03_plot_hq_visualizations.py", "HQ scale distributions and boxplots"),
    # S07: Subcondition Analysis (key figures)
    ("S07_01_subcondition_boxplots.py", "Subcondition boxplots by HQ"),
    ("S07_02_sublevel_regression_panels.py", "Sublevel regression panels"),
    ("S07_03_subcondition_statistics.py", "Statistical summaries"),
    # S05: Frequentist GLMM & HQ Analysis
    ("S05_05_comprehensive_statistics.py", "Comprehensive statistics with annotations"),
    ("S05_04_subscale_analysis.py", "Subscale correlations and PCA"),
    ("S05_02_glmm_assumption_checks.py", "GLMM heteroscedasticity diagnostics"),
    ("S05_03_glmm_hq_outcome.py", "GLMM: HQ x Level interaction on outcome"),
    # S06: Bayesian GLMM analyses (run with --bayesian flag)
    (
        "S06_01_bayesian_glmm_hq_outcome.py",
        "Bayesian GLMM: HQ to Error/Confidence + forest plot",
    ),
    (
        "S06_02_bayesian_metacognition.py",
        "Bayesian metacognition: Error x HQ to Confidence",
    ),
    ("S06_03_bayesian_bivariate.py", "Bayesian bivariate error-confidence model"),
    ("S06_04_bayesian_latent_class.py", "Bayesian latent class mixture model"),
    # S09: Learning & Baseline
    ("S09_01_learning_curves.py", "Learning curves analysis"),
    ("S09_02_baseline_pre_post.py", "Baseline pre/post analysis"),
    # S08: Mouse Trajectories
    ("S08_05_mouse_trajectory_pipeline.py", "Mouse trajectory visualization pipeline"),
    (
        "S08_06_mouse_trajectory_by_subcondition.py",
        "Mouse trajectories by subcondition",
    ),
    # S03: Mouse Metrics (selected)
    ("S03_07_plot_mouse_metrics.py", "Mouse metrics visualization"),
]

# Scripts excluded from --paper-only (exploratory/long-running/supplementary)
EXPLORATORY_SCRIPTS = [
    # Exploratory analyses
    "S04_02_control_directional_error.py",  # Control trial checks
    "S04_03_egress_trajectory_shift.py",  # Supplementary trajectory analysis
    # Supporting analyses (not direct figure output)
    "S03_01_extract_mouse_trajectories.py",  # Trajectory extraction (no figures)
    "S03_02_compute_mouse_metrics.py",  # Metric computation (no figures)
    "S03_03_pca_analysis.py",  # PCA computation (no figures)
    "S03_04_pc_regression.py",  # PC regression (covered by other analyses)
    "S03_05_analyze_decision_style.py",  # Decision style clustering
    "S03_06_dissect_decision_style.py",  # Decision style dissection
    "S03_08_plot_directional_bias_by_egress.py",  # Supplementary bias plots
    "S03_09_plot_confidence_curves.py",  # Supplementary confidence curves
    # QC and supplementary
    "S02_01_participant_timing_quality.py",  # QC checks
    "S04_01_select_representative_trials.py",  # Trial selection (no figures)
    "S04_05_confidence_threshold.py",  # Supplementary calibration
    "S08_04_slow_trial_scale_correlations.py",  # Supplementary slow trial correlations
    # Report generation (not analysis)
    "S10_01_collate_summary.py",  # Summary collation
    "S10_03_export_statistics.py",  # Statistics export
]


def get_paper_script_names():
    """Return set of script names for paper figures."""
    return {s[0] for s in PAPER_SCRIPTS}


def is_paper_script(script_name: str) -> bool:
    """
    Check if script produces paper figures.

    Parameters
    ----------
    script_name : str
        Name of the script file (e.g., 'S01_01_extract_raw_data.py')

    Returns
    -------
    bool
        True if script is in PAPER_SCRIPTS list
    """
    return script_name in get_paper_script_names()


def get_paper_script_count():
    """Return count of paper scripts."""
    return len(PAPER_SCRIPTS)


def get_exploratory_script_count():
    """Return count of exploratory scripts."""
    return len(EXPLORATORY_SCRIPTS)


if __name__ == "__main__":
    # Print summary for validation
    print("=" * 80)
    print("PAPER FIGURES CONFIGURATION")
    print("=" * 80)
    print(f"\nPaper scripts (--paper-only mode): {get_paper_script_count()}")
    print(f"Exploratory scripts (excluded): {get_exploratory_script_count()}")

    print("\n" + "-" * 80)
    print("PAPER SCRIPTS:")
    print("-" * 80)
    for i, (script, desc) in enumerate(PAPER_SCRIPTS, 1):
        print(f"{i:2}. {script:50} - {desc}")

    print("\n" + "-" * 80)
    print("EXPLORATORY SCRIPTS (excluded from --paper-only):")
    print("-" * 80)
    for i, script in enumerate(EXPLORATORY_SCRIPTS, 1):
        print(f"{i:2}. {script}")

    print("\n" + "=" * 80)
