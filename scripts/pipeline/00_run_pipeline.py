"""Master pipeline runner: executes the complete V5 analysis from raw data to final outputs.

Orchestrates all pipeline stages (S00-S10) with support for selective execution,
Bayesian analyses, and paper-only figure regeneration.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


from paper_figures import get_paper_script_count, is_paper_script

log.info("TASK V5 ANALYSIS PIPELINE - MASTER RUNNER")
log.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log.info("Project root: %s", PROJECT_ROOT)

# Define pipeline stages
PIPELINE_STAGES = [
    {
        "stage": "S00 - STIMULUS GENERATION",
        "scripts": [
            (
                "S00_01_generate_stimulus_data.py",
                "Generate physics stimuli using physicsTask package -> data/task_v5/batch_data.npy",
            ),
        ],
    },
    {
        "stage": "S01 - DATA EXTRACTION & CLEANING",
        "scripts": [
            (
                "S01_01_extract_raw_data.py",
                "Extract raw behavioral data and scales -> human_data_raw.csv",
            ),
            (
                "S01_02_prepare_cleaned_data.py",
                "Prepare cleaned data with physics alignment -> human_data_cleaned.csv",
            ),
            (
                "S01_03_apply_quality_filters.py",
                "Apply quality filters (FrameRate, error SD, RT SD) -> quality_filter_log.csv",
            ),
            (
                "S01_04_compute_trial_covariates.py",
                "Compute trial-level covariates (ball speed, trial order, lag)",
            ),
        ],
    },
    {
        "stage": "S02 - QUALITY CONTROL & HQ SCORING",
        "scripts": [
            (
                "S02_01_participant_timing_quality.py",
                "Check completion times and quality flags",
            ),
            # HQ clustering and composite score (MUST run before HQ visualizations)
            (
                "S02_02_hq_pca_clustering.py",
                "Compute HQ composite scores and cluster labels -> hallucinatory_quotient_scores.csv",
            ),
            # HQ visualizations (scale distributions, boxplots, radar plots)
            (
                "S02_03_plot_hq_visualizations.py",
                "Plot HQ score distributions and scale comparisons",
            ),
        ],
    },
    {
        "stage": "S03 - MOUSE TRACKING & BEHAVIORAL METRICS",
        "scripts": [
            (
                "S03_01_extract_mouse_trajectories.py",
                "Extract mouse position trajectories",
            ),
            (
                "S03_02_compute_mouse_metrics.py",
                "Compute behavioral metrics from trajectories",
            ),
            ("S03_07_plot_mouse_metrics.py", "Visualize mouse metrics"),
            (
                "S03_08_plot_directional_bias_by_egress.py",
                "Plot directional bias by egress level",
            ),
            (
                "S03_09_plot_confidence_curves.py",
                "Plot confidence curves across subconditions with inflection points",
            ),
        ],
    },
    {
        "stage": "S04 - TRIAL SELECTION & CONDITION ANALYSIS",
        "scripts": [
            (
                "S04_01_select_representative_trials.py",
                "Select exemplar trials for visualization",
            ),
            ("S04_02_control_directional_error.py", "Control trial directional errors"),
            ("S04_03_egress_trajectory_shift.py", "Egress x launch angle interaction"),
            ("S04_05_confidence_threshold.py", "Confidence calibration by scales"),
        ],
    },
    {
        "stage": "S06 - BAYESIAN GLMM ANALYSES",
        "scripts": [
            # Bayesian core models (consolidated 2026-02-08, round 2)
            (
                "S06_01_bayesian_glmm_hq_outcome.py",
                "Bayesian GLMM: HQ to Error/Confidence + cross-condition forest plot",
            ),
            (
                "S06_02_bayesian_metacognition.py",
                "Bayesian metacognition: Error x HQ to Confidence (per-level + hierarchical)",
            ),
            (
                "S06_03_bayesian_bivariate.py",
                "Bayesian bivariate error-confidence model (all conditions)",
            ),
            # Bayesian advanced models
            (
                "S06_04_bayesian_latent_class.py",
                "Bayesian latent class mixture (3 model types)",
            ),
            # Combined hierarchical mega-model (pools condition-level HQ slopes)
            (
                "S06_05_bayesian_combined_glmm.py",
                "Combined hierarchical GLMM across conditions (pooled HQ effect)",
            ),
            # Bayesian mediation: HQ -> Error -> Confidence (egress)
            (
                "S06_06_bayesian_mediation_egress.py",
                "Bayesian mediation analysis (egress: HQ->Error->Confidence)",
            ),
            # Half-eye posterior plots (depends on S06_01 outputs)
            (
                "S06_07_bayesian_halfeye_plots.py",
                "Half-eye posterior distribution plots for all conditions",
            ),
        ],
    },
    {
        "stage": "S07 - SUBCONDITION ANALYSIS",
        "scripts": [
            ("S07_01_subcondition_boxplots.py", "HQ-grouped boxplots by subcondition"),
            (
                "S07_02_sublevel_regression_panels.py",
                "Standardized HQ sublevel regression panels",
            ),
            (
                "S07_03_subcondition_statistics.py",
                "Statistical summaries by subcondition",
            ),
            (
                "S07_04_speed_regression_plots.py",
                "HQ × Error/Confidence regression by animation speed level",
            ),
        ],
    },
    {
        "stage": "S08 - SLOW TRIALS & MOUSE TRAJECTORIES",
        "scripts": [
            (
                "S08_04_slow_trial_scale_correlations.py",
                "Scale correlations for slow trials",
            ),
            (
                "S08_05_mouse_trajectory_pipeline.py",
                "Mouse trajectory visualization pipeline",
            ),
            (
                "S08_06_mouse_trajectory_by_subcondition.py",
                "Mouse trajectories by subcondition",
            ),
        ],
    },
    {
        "stage": "S09 - LEARNING CURVES & BASELINE",
        "scripts": [
            (
                "S09_01_learning_curves.py",
                "Learning curves and trial progression analysis",
            ),
            ("S09_02_baseline_pre_post.py", "Control condition pre vs post analysis"),
        ],
    },
    {
        "stage": "S10 - STATISTICS & REPORTING",
        "scripts": [
            ("S10_01_collate_summary.py", "Collate all analysis results into summary"),
            ("S10_03_export_statistics.py", "Export document-ready statistics"),
        ],
    },
]

# Execution settings
CONTINUE_ON_ERROR = True  # Continue if non-critical scripts fail
PYTHON_CMD = "conda"
CONDA_ENV = "ds_env"
TIMEOUT = 600  # 10 minutes per script (increased for mouse trajectory analyses)
BAYESIAN_TIMEOUT = 7200  # 2 hours per script for Bayesian GLMM analyses

# Bayesian script CLI arguments mapping (consolidated 2026-02-08, round 2)
BAYESIAN_SCRIPT_ARGS = {
    # Combined HQ->outcome: run error+confidence with variance model, regression panels, and forest plot
    "S06_01_bayesian_glmm_hq_outcome.py": [
        "--outcome",
        "both",
        "--hq-variance",
        "--all",
        "--regression-panels",
        "--forest-plot",
        "--covariates",
    ],
    # Combined metacognition: default hierarchical, run all conditions with regression panels
    "S06_02_bayesian_metacognition.py": [
        "--hierarchical",
        "--all",
        "--regression-panels",
    ],
    # Bivariate model
    "S06_03_bayesian_bivariate.py": ["--all"],
    # Combined latent class: run all 3 model types
    "S06_04_bayesian_latent_class.py": ["--model-type", "error-confidence", "--all"],
    # Combined hierarchical mega-model: both outcomes + comparison + covariates
    "S06_05_bayesian_combined_glmm.py": [
        "--outcome",
        "both",
        "--compare",
        "--covariates",
    ],
    # Bayesian mediation: HQ -> Error -> Confidence (egress magnitude)
    "S06_06_bayesian_mediation_egress.py": [
        "--samples",
        "1000",
        "--chains",
        "4",
    ],
    # Half-eye posterior plots (combined error|confidence panels)
    "S06_07_bayesian_halfeye_plots.py": [
        "--combined",
        "--all",
        "--formula",
    ],
}

# HQ decomposition fork variants (run S06 suite for each variant)
FORK_VARIANTS = ["pdi_total", "caps_total", "spq_total"]

# Scripts to run per variant (same as S06 stage but with --hq-variant prepended)
FORK_SCRIPTS = [
    ("S06_01_bayesian_glmm_hq_outcome.py", "Bayesian GLMM: HQ variant -> Error/Confidence"),
    ("S06_02_bayesian_metacognition.py", "Bayesian metacognition: variant"),
    ("S06_03_bayesian_bivariate.py", "Bayesian bivariate: variant"),
    ("S06_04_bayesian_latent_class.py", "Bayesian latent class: variant"),
    ("S06_05_bayesian_combined_glmm.py", "Bayesian combined GLMM: variant"),
    ("S06_06_bayesian_mediation_egress.py", "Bayesian mediation: variant"),
    ("S06_07_bayesian_halfeye_plots.py", "Halfeye posterior plots: variant"),
    ("S06_07_bayesian_mouse_metrics.py", "Bayesian mouse metrics: variant"),
    ("S06_08_multi_variant_halfeye.py", "Multi-variant halfeye comparison"),
]

# Note: PyDDM analysis (09_pyddm_analysis.py) is excluded from pipeline due to long runtime.
# Run it manually with: python scripts/pipeline/_manual/09_pyddm_analysis.py

# Track results
results = {"total": 0, "success": 0, "failed": 0, "skipped": 0, "errors": []}


def run_script(
    script_name, description, stage_num, dry_run=False, extra_args=None, timeout=None
):
    """Run a single analysis script

    Parameters
    ----------
    script_name : str
        Name of the script to run
    description : str
        Description of what the script does
    stage_num : str
        Stage number for display (e.g., "1.2")
    dry_run : bool
        If True, just show what would run without executing
    extra_args : list of str, optional
        Additional CLI arguments to pass to the script
    timeout : int, optional
        Timeout in seconds (defaults to TIMEOUT constant)
    """
    global results

    results["total"] += 1

    # All scripts live in scripts/pipeline/
    script_path = PROJECT_ROOT / "scripts" / "pipeline" / script_name

    if not script_path.exists():
        log.info("[SKIP] %s - File not found", script_name)
        results["skipped"] += 1
        return False

    log.info("[%s] Running: %s", stage_num, script_name)
    log.info("%s", description)
    if extra_args:
        log.info(f"CLI args: {' '.join(extra_args)}")
    log.info("" + "-" * 76)

    # Dry run mode - just show what would run
    if dry_run:
        cmd_display = f"{script_path}"
        if extra_args:
            cmd_display += f" {' '.join(extra_args)}"
        log.info("[DRY-RUN] Would execute: %s", cmd_display)
        results["success"] += 1
        return True

    start_time = time.time()

    try:
        # Use the same python that's running this script
        python_exe = Path(sys.executable)

        # Build command with optional extra args
        cmd = [str(python_exe), str(script_path)]
        if extra_args:
            cmd.extend(extra_args)

        # Use provided timeout or default
        script_timeout = timeout if timeout is not None else TIMEOUT

        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=script_timeout,
        )

        elapsed = time.time() - start_time

        if result.returncode == 0:
            log.info(f"[SUCCESS] Completed in {elapsed:.1f}s")
            results["success"] += 1
            return True
        else:
            log.info(f"[FAILED] Exit code {result.returncode}")
            if result.stderr:
                error_lines = result.stderr.split("\n")
                log.info(
                    f"Error: {error_lines[-3] if len(error_lines) > 3 else result.stderr[:200]}"
                )
            results["failed"] += 1
            results["errors"].append(
                {
                    "script": script_name,
                    "error": result.stderr[:500] if result.stderr else "Unknown error",
                }
            )
            return False

    except subprocess.TimeoutExpired:
        script_timeout = timeout if timeout is not None else TIMEOUT
        log.info("[TIMEOUT] Exceeded %ss limit", script_timeout)
        results["failed"] += 1
        results["errors"].append(
            {"script": script_name, "error": f"Timeout after {script_timeout}s"}
        )
        return False

    except Exception as e:
        log.info(f"[ERROR] {e!s}")
        results["failed"] += 1
        results["errors"].append({"script": script_name, "error": str(e)})
        return False


def main():
    """Execute the full pipeline"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Run V5 analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 00_run_pipeline.py                    # Run full pipeline
  python 00_run_pipeline.py --paper-only       # Generate only paper figures (faster)
  python 00_run_pipeline.py --bayesian         # Include Bayesian GLMM analyses (~2-3 hours additional)
  python 00_run_pipeline.py --regenerate-stimuli  # Regenerate physics stimuli (rarely needed)
  python 00_run_pipeline.py --paper-only --bayesian  # Paper figures + Bayesian analyses
  python 00_run_pipeline.py --dry-run          # Preview what would run
  python 00_run_pipeline.py --clean --bayesian  # Fresh re-run: delete all outputs, full pipeline + Bayesian
  python 00_run_pipeline.py --bayesian --forks  # Full pipeline + Bayesian + HQ decomposition forks
  python 00_run_pipeline.py --clean --bayesian --forks  # Nuclear option: clean everything, run everything
  python 00_run_pipeline.py --clean --dry-run   # Preview what --clean would delete
        """,
    )
    parser.add_argument(
        "--paper-only",
        action="store_true",
        help="Generate only publication figures (skip exploratory analyses)",
    )
    parser.add_argument(
        "--bayesian",
        action="store_true",
        help="Include Bayesian GLMM analyses (S06, ~5-7 hours additional runtime)",
    )
    parser.add_argument(
        "--regenerate-stimuli",
        action="store_true",
        help="Regenerate physics stimuli via physicsTask (S00, rarely needed)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would run without executing"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete all generated outputs before running (figures, analysis CSVs, intermediate data)",
    )
    parser.add_argument(
        "--forks",
        action="store_true",
        help="Run HQ decomposition forks (S06 suite for 5 variant HQ measures). Requires --bayesian.",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip S01 data extraction stage (use when human_data_filtered.csv already exists, "
        "e.g. on cluster where physics_v4 raw data is unavailable).",
    )
    args = parser.parse_args()

    # --- Clean generated outputs if requested ---
    if args.clean:
        import shutil

        clean_dirs = [
            PROJECT_ROOT / "figures" / "v5",
            PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs",
        ]
        # S01 data files are only cleaned if extraction will re-run
        # (skip-extraction means physics_v4 raw data is unavailable)
        clean_files = [
            PROJECT_ROOT / "data" / "human_v5" / "quality_filter_log.csv",
            PROJECT_ROOT / "data" / "human_v5" / "participant_summary.csv",
            PROJECT_ROOT / "data" / "human_v5" / "participant_slow_trial_effects.csv",
            PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv",
        ]
        if not args.skip_extraction:
            clean_files.extend([
                PROJECT_ROOT / "data" / "human_v5" / "human_data_raw.csv",
                PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv",
                PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv",
            ])

        if args.dry_run:
            log.info("[DRY-RUN] --clean would delete:")
            for d in clean_dirs:
                if d.exists():
                    log.info("  DIR:  %s", d)
            for f in clean_files:
                if f.exists():
                    log.info("  FILE: %s", f)
        else:
            log.info("Cleaning generated outputs...")
            for d in clean_dirs:
                if d.exists():
                    shutil.rmtree(d)
                    log.info("  Deleted: %s", d)
            for f in clean_files:
                if f.exists():
                    f.unlink()
                    log.info("  Deleted: %s", f)
            log.info("Clean complete. All generated outputs removed.")

    pipeline_start = time.time()

    # Build mode string
    mode_parts = []
    if args.paper_only:
        mode_parts.append("PAPER-ONLY")
    else:
        mode_parts.append("FULL")
    if args.clean:
        mode_parts.append("CLEAN")
    if args.regenerate_stimuli:
        mode_parts.append("STIMULI")
    if args.bayesian:
        mode_parts.append("BAYESIAN")
    if args.skip_extraction:
        mode_parts.append("SKIP-EXTRACTION")
    if args.forks:
        if not args.bayesian:
            log.warning("--forks requires --bayesian. Enabling --bayesian automatically.")
            args.bayesian = True
            if "BAYESIAN" not in mode_parts:
                mode_parts.append("BAYESIAN")
        mode_parts.append("FORKS")
    mode = "+".join(mode_parts)
    mode_suffix = " (DRY-RUN)" if args.dry_run else ""

    log.info("Mode: %s%s", mode, mode_suffix)

    if args.paper_only:
        log.info(f"Paper scripts to run: {get_paper_script_count()}")

    if args.regenerate_stimuli:
        log.info(
            "Note: Stimulus generation will regenerate batch_data.npy via physicsTask (Stage S00)"
        )

    if args.bayesian:
        log.info("Note: Bayesian analyses may take 5-7 hours (Stage S06)")
    if args.forks:
        log.info(
            "Note: Fork variants run sequentially here. "
            "For parallel execution on SLURM, use cluster/launch_full_pipeline.sh instead."
        )

    log.info("Starting pipeline execution...")
    if not args.dry_run:
        base_time = "15-30 minutes"
        if args.bayesian:
            base_time = "5-7 hours (with Bayesian analyses)"
        log.info("Note: This may take %s depending on data size", base_time)

    stage_counter = 0

    for stage_info in PIPELINE_STAGES:
        stage_counter += 1
        stage_name = stage_info["stage"]
        scripts = stage_info["scripts"]

        # Skip stimulus generation stage unless --regenerate-stimuli flag provided
        if "STIMULUS GENERATION" in stage_name and not args.regenerate_stimuli:
            log.info("STAGE %s: %s", stage_counter, stage_name)
            log.info(
                "[SKIP] Stimulus generation skipped (use --regenerate-stimuli flag to enable)"
            )
            continue

        # Skip S01 data extraction if --skip-extraction and filtered data exists
        if "DATA EXTRACTION" in stage_name and args.skip_extraction:
            filtered = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
            if filtered.exists():
                log.info("STAGE %s: %s", stage_counter, stage_name)
                log.info(
                    "[SKIP] Data extraction skipped (--skip-extraction, using existing %s)",
                    filtered.name,
                )
                continue
            else:
                log.warning(
                    "--skip-extraction set but %s not found — running extraction anyway",
                    filtered,
                )

        # Skip Bayesian stage if --bayesian flag not provided
        if "BAYESIAN" in stage_name and not args.bayesian:
            log.info("STAGE %s: %s", stage_counter, stage_name)
            log.info("[SKIP] Bayesian stage skipped (use --bayesian flag to enable)")
            continue

        log.info("STAGE %s: %s", stage_counter, stage_name)

        script_counter = 0
        stage_failed = False

        for script_name, description in scripts:
            # Skip non-paper scripts in paper-only mode
            if args.paper_only and not is_paper_script(script_name):
                if args.dry_run:
                    log.info("[SKIP] %s (not a paper script)", script_name)
                continue

            script_counter += 1
            script_id = f"{stage_counter}.{script_counter}"

            # Get extra args and timeout for Bayesian scripts
            extra_args = BAYESIAN_SCRIPT_ARGS.get(script_name)
            timeout = BAYESIAN_TIMEOUT if script_name in BAYESIAN_SCRIPT_ARGS else None

            success = run_script(
                script_name,
                description,
                script_id,
                dry_run=args.dry_run,
                extra_args=extra_args,
                timeout=timeout,
            )

            if not success and not CONTINUE_ON_ERROR:
                log.info("[ABORT] Critical failure in %s", script_name)
                stage_failed = True
                break

        if stage_failed:
            log.info("Stage %s aborted due to critical failure", stage_counter)
            if not CONTINUE_ON_ERROR:
                break

    # --- HQ Decomposition Forks ---
    if args.forks:
        log.info("=" * 76)
        log.info("HQ DECOMPOSITION FORKS")
        log.info("=" * 76)
        log.info(
            "Fork variants (PDI, CAPS, SPQ standalone): %s",
            ", ".join(FORK_VARIANTS),
        )
        log.info("Running S06 suite for %d variants...", len(FORK_VARIANTS))

        for vi, variant in enumerate(FORK_VARIANTS, 1):
            log.info("")
            log.info("-" * 76)
            log.info(
                "VARIANT %d/%d: %s",
                vi,
                len(FORK_VARIANTS),
                variant,
            )
            log.info("-" * 76)

            for si, (script_name, description) in enumerate(FORK_SCRIPTS, 1):
                script_id = f"F{vi}.{si}"

                # S06_08 runs once at the end, not per variant
                if script_name == "S06_08_multi_variant_halfeye.py":
                    continue

                # Build args: start with base args for this script, add --hq-variant
                base_args = BAYESIAN_SCRIPT_ARGS.get(script_name, [])
                variant_args = ["--hq-variant", variant] + list(base_args)

                # S06_07 mouse metrics has no base args in BAYESIAN_SCRIPT_ARGS
                if script_name == "S06_07_bayesian_mouse_metrics.py":
                    variant_args = ["--hq-variant", variant]

                success = run_script(
                    script_name,
                    f"{description} [--hq-variant {variant}]",
                    script_id,
                    dry_run=args.dry_run,
                    extra_args=variant_args,
                    timeout=BAYESIAN_TIMEOUT,
                )

                if not success and not CONTINUE_ON_ERROR:
                    break

        # Run multi-variant halfeye comparison after all variants complete
        log.info("")
        log.info("-" * 76)
        log.info("MULTI-VARIANT COMPARISON")
        log.info("-" * 76)
        run_script(
            "S06_08_multi_variant_halfeye.py",
            "Multi-variant halfeye comparison (all forks)",
            "F.cmp",
            dry_run=args.dry_run,
            extra_args=["--fork", "both", "--all", "--combined"],
            timeout=TIMEOUT,
        )

        # Run decomposition diagram
        run_script(
            "S10_02_hq_decomposition_diagram.py",
            "HQ decomposition diagram",
            "F.dia",
            dry_run=args.dry_run,
            timeout=TIMEOUT,
        )

    # Print final summary
    pipeline_end = time.time()
    total_time = pipeline_end - pipeline_start

    log.info("PIPELINE EXECUTION COMPLETE - %s%s", mode, mode_suffix)

    log.info(f"Total time: {total_time / 60:.1f} minutes")
    log.info("Results:")
    log.info(f"Total scripts: {results['total']}")
    log.info(
        f"Successful: {results['success']} ({results['success'] / results['total'] * 100:.1f}%)"
    )
    log.info(f"Failed:        {results['failed']}")
    log.info(f"Skipped:       {results['skipped']}")

    if results["errors"]:
        log.info("Errors encountered:")
        for i, err in enumerate(results["errors"][:5], 1):  # Show first 5 errors
            log.info(f"{i}. {err['script']}: {err['error'][:100]}")
        if len(results["errors"]) > 5:
            log.info(f"... and {len(results['errors']) - 5} more")

    log.info("Output locations:")
    log.info(
        f"- Filtered data: {PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_filtered.csv'}"
    )
    log.info(f"- Raw data: {PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_raw.csv'}")
    log.info(
        f"- Quality log: {PROJECT_ROOT / 'data' / 'human_v5' / 'quality_filter_log.csv'}"
    )
    log.info(f"- Figures: {PROJECT_ROOT / 'figures' / 'v5'}")

    log.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Return exit code based on critical failures
    if results["failed"] > 0 and not CONTINUE_ON_ERROR:
        sys.exit(1)

    return results


if __name__ == "__main__":
    try:
        results = main()
    except KeyboardInterrupt:
        log.info("[INTERRUPTED] Pipeline execution cancelled by user")
        sys.exit(130)
    except Exception as e:
        log.info("[FATAL ERROR] Pipeline failed: %s", e)
        import traceback

        traceback.print_exc()
        sys.exit(1)
