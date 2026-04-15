"""Generate V5 physics stimulus data using the physicsTask package.

Wraps physicsTask.run_from_config to produce batch_data.npy and associated
trial files from config_v5.json for all 84 experimental trials.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import argparse
import sys
from pathlib import Path


from physicsTask.scripts.run_from_config import (
    generate_trials_from_groups,
    load_config,
    run_experiment_from_config,
    run_quick_demo,
)

DEFAULT_CONFIG = PROJECT_ROOT / "data" / "task_v5" / "config_v5.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "task_v5"


def dry_run(config_path: Path):
    """Preview the trial design without running simulations."""
    log.info("DRY RUN - Previewing stimulus design (no simulations)")

    config = load_config(str(config_path))

    experiment_name = config.get("experiment_name", "unknown")
    log.info("Experiment: %s", experiment_name)
    log.info("Config: %s", config_path)

    # Generate trial design
    df_design = generate_trials_from_groups(config)

    # Summary
    log.info(f"{'=' * 70}")
    log.info("DESIGN SUMMARY")
    log.info(f"Total trials: {len(df_design)}")

    log.info("Condition groups:")
    for group, count in df_design["condition_group"].value_counts().items():
        log.info("%s: %s trials", group, count)

    log.info("Block types:")
    for block, count in df_design["block_type"].value_counts().sort_index().items():
        log.info("%s: %s trials", block, count)

    if "speed_factor" in df_design.columns:
        log.info("Speed factors:")
        for speed, count in (
            df_design["speed_factor"].value_counts().sort_index().items()
        ):
            log.info("%s: %s trials", speed, count)

    # Manipulation ranges
    log.info("Manipulation ranges:")
    for col in ["overlap", "egress", "temporal", "mass", "size"]:
        if col in df_design.columns:
            vals = sorted(df_design[col].unique())
            log.info("%s: %s", col, vals)

    # Simulation settings
    sim_config = config.get("simulation", {})
    log.info("Simulation settings:")
    log.info(f"frameN: {sim_config.get('frameN', 120)}")
    log.info(f"max_retries: {sim_config.get('max_retries', 3)}")
    log.info(f"seed: {sim_config.get('seed', 'None')}")
    log.info(f"reject_wall_bounces: {sim_config.get('reject_wall_bounces', False)}")

    log.info("First 10 trials:")
    cols_to_show = [
        "condition_group",
        "block_type",
        "overlap",
        "egress",
        "temporal",
        "mass",
        "size",
    ]
    cols_to_show = [c for c in cols_to_show if c in df_design.columns]
    log.info(df_design[cols_to_show].head(10).to_string(index=True))

    log.info("Last 10 trials:")
    log.info(df_design[cols_to_show].tail(10).to_string(index=True))

    log.info(f"{'=' * 70}")
    log.info("DRY RUN COMPLETE - No simulations were run")


def main():
    parser = argparse.ArgumentParser(
        description="Generate physics stimulus data using the physicsTask package",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script uses the physicsTask package to generate the batch_data.npy
file that defines the physics stimuli participants viewed in the experiment.

The physicsTask package is an independent simulation engine that handles:
  - Experimental design (condition groups, factorial designs)
  - Physics simulation (2D collisions with configurable manipulations)
  - Quality control (retry logic for failed trials)

Examples:
  # Preview design without running simulations
  python S00_01_generate_stimulus_data.py --dry-run

  # Regenerate v5 stimuli (takes ~5-10 minutes)
  python S00_01_generate_stimulus_data.py

  # Quick demo (5 trials, ~30 seconds)
  python S00_01_generate_stimulus_data.py --quick-demo

  # Custom output directory (for testing)
  python S00_01_generate_stimulus_data.py --output data/task_v5_test
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help=f"Path to experiment config (default: {DEFAULT_CONFIG.relative_to(PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=f"Output directory (default: {DEFAULT_OUTPUT.relative_to(PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview trial design without running simulations",
    )
    parser.add_argument(
        "--quick-demo",
        action="store_true",
        help="Run a 5-trial demo to test the physicsTask package",
    )
    parser.add_argument(
        "--gifs",
        action="store_true",
        help="Generate GIFs after simulation (use with --quick-demo)",
    )

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        log.info("Error: Config file not found: %s", config_path)
        sys.exit(1)

    if args.quick_demo:
        log.info("QUICK DEMO - Testing physicsTask package")
        output_dir = args.output or str(PROJECT_ROOT / "data" / "task_v5_demo")
        run_quick_demo(output_dir=output_dir, generate_gifs=args.gifs)
        return

    if args.dry_run:
        dry_run(config_path)
        return

    # Full generation
    output_dir = args.output or str(DEFAULT_OUTPUT)

    log.info("GENERATING STIMULUS DATA")
    log.info("Config: %s", config_path)
    log.info("Output: %s", output_dir)
    log.info("This will regenerate batch_data.npy and associated files.")
    log.info("The physicsTask package will run the full v5 experiment design.\n")

    results, df_design = run_experiment_from_config(
        config_path=str(config_path),
        output_dir=output_dir,
    )

    log.info(f"Generated {len(results)} trials successfully.")
    log.info("Output written to: %s", output_dir)


if __name__ == "__main__":
    main()
