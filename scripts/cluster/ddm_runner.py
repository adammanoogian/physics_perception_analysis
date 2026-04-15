#!/usr/bin/env python
"""
DDM Runner - Cross-platform script for running DDM analysis
============================================================

This script provides convenient presets for running the DDM analysis
with different configurations. Works locally or on a cluster.

Usage (Local):
    python ddm_runner.py quick          # Quick test (null + 2phase)
    python ddm_runner.py standard       # Standard analysis (4 models)
    python ddm_runner.py full           # Full analysis (all models)
    python ddm_runner.py list           # Show all presets

Usage (Cluster - SLURM):
    sbatch ddm_slurm.sh quick           # Submit quick job
    sbatch ddm_slurm.sh standard        # Submit standard job

Usage (Cluster - PBS/Torque):
    qsub ddm_pbs.sh quick               # Submit quick job
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Presets - Updated for 2-phase models
PRESETS = {
    "quick": {
        "description": "Quick test run (null + null_hq only)",
        "subconditions": ["egress"],
        "models": ["null", "null_hq"],
        "est_time": "5-10 min",
        "n_cpus": 1,
    },
    "subset": {
        "description": "Subset test (4 core models, quick validation)",
        "subconditions": ["egress"],
        "models": ["null", "null_hq", "2phase", "2phase_hq"],
        "est_time": "20-40 min",
        "n_cpus": 1,
    },
    "standard": {
        "description": "Standard analysis (egress only, all 2-phase models)",
        "subconditions": ["egress"],
        "models": [
            "null",
            "null_hq",
            "2phase",
            "2phase_hq",
            "2phase_speed",
            "2phase_hq_speed",
        ],
        "est_time": "1-2 hours",
        "n_cpus": 4,
    },
    "extended": {
        "description": "Extended analysis (all egress conditions)",
        "subconditions": ["egress", "egress+temporal", "egress+overlap"],
        "models": ["null", "null_hq", "2phase", "2phase_hq"],
        "est_time": "2-4 hours",
        "n_cpus": 4,
    },
    "full": {
        "description": "Full analysis (all conditions, all models)",
        "subconditions": ["egress", "egress+temporal", "egress+overlap"],
        "models": [
            "null",
            "null_hq",
            "null_hq_speed",
            "2phase",
            "2phase_hq",
            "2phase_speed",
            "2phase_hq_speed",
        ],
        "est_time": "4-8 hours",
        "n_cpus": 8,
    },
    "hq_focus": {
        "description": "HQ-focused comparison (null_hq vs 2phase_hq)",
        "subconditions": ["egress"],
        "models": ["null", "null_hq", "2phase", "2phase_hq"],
        "est_time": "30-60 min",
        "n_cpus": 2,
    },
}


def list_presets():
    """Print available presets."""
    print("\nAvailable presets:")
    print("-" * 70)
    for name, config in PRESETS.items():
        print(f"\n  {name}:")
        print(f"    {config['description']}")
        print(f"    Subconditions: {', '.join(config['subconditions'])}")
        print(f"    Models: {', '.join(config['models'])}")
        print(f"    Recommended CPUs: {config['n_cpus']}")
        print(f"    Estimated time: {config['est_time']}")
    print()


def run_ddm(
    subconditions, models, n_cpus=1, prepare_only=False, error_threshold="auto"
):
    """Run the DDM analysis script."""
    script_path = PROJECT_ROOT / "scripts" / "analysis" / "09_pyddm_analysis.py"

    cmd = [
        sys.executable,
        str(script_path),
        "--subconditions",
        ",".join(subconditions),
        "--models",
        ",".join(models),
        "--n-cpus",
        str(n_cpus),
        "--error-threshold",
        str(error_threshold),
    ]

    if prepare_only:
        cmd.append("--prepare-only")

    print("=" * 70)
    print("DDM RUNNER")
    print("=" * 70)
    print(f"Command: {' '.join(cmd)}")
    print(f"Subconditions: {subconditions}")
    print(f"Models: {models}")
    print(f"CPUs: {n_cpus}")
    print(f"Threshold: {error_threshold}")
    print("=" * 70)

    start_time = time.time()

    try:
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        elapsed = time.time() - start_time

        print("\n" + "=" * 70)
        print(f"Completed in {elapsed / 60:.1f} minutes")
        print(f"Exit code: {result.returncode}")
        print("=" * 70)

        return result.returncode

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="DDM Runner - Run DDM analysis with presets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ddm_runner.py quick              # Quick test (2 models)
  python ddm_runner.py subset             # Subset test (4 models)
  python ddm_runner.py standard --n-cpus 4  # Standard with parallelization
  python ddm_runner.py list               # Show all presets
  python ddm_runner.py custom --subconditions egress --models null,2phase_hq

Cluster submission:
  sbatch ddm_slurm.sh standard            # SLURM cluster
  qsub ddm_pbs.sh standard                # PBS/Torque cluster
        """,
    )

    parser.add_argument(
        "preset",
        nargs="?",
        default="subset",
        choices=list(PRESETS.keys()) + ["list", "custom"],
        help="Preset configuration to run (default: subset)",
    )
    parser.add_argument(
        "--subconditions", type=str, help="Custom subconditions (comma-separated)"
    )
    parser.add_argument("--models", type=str, help="Custom models (comma-separated)")
    parser.add_argument(
        "--n-cpus", type=int, default=None, help="Number of CPUs (default: from preset)"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare data, skip model fitting",
    )
    parser.add_argument(
        "--error-threshold",
        type=str,
        default="auto",
        help="Decision boundary threshold (default: auto)",
    )

    args = parser.parse_args()

    if args.preset == "list":
        list_presets()
        return 0

    if args.preset == "custom":
        if not args.subconditions or not args.models:
            print("Error: --subconditions and --models required for custom preset")
            return 1
        subconditions = [s.strip() for s in args.subconditions.split(",")]
        models = [m.strip() for m in args.models.split(",")]
        n_cpus = args.n_cpus or 1
    else:
        config = PRESETS[args.preset]
        subconditions = config["subconditions"]
        models = config["models"]
        n_cpus = args.n_cpus or config["n_cpus"]
        print(f"\nUsing preset: {args.preset}")
        print(f"  {config['description']}")
        print(f"  Estimated time: {config['est_time']}\n")

    return run_ddm(
        subconditions, models, n_cpus, args.prepare_only, args.error_threshold
    )


if __name__ == "__main__":
    sys.exit(main())
