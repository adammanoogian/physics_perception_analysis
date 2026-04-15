"""
Subcondition Analysis - Consolidated Pipeline
==============================================

Consolidated script for generating all subcondition-based analyses:
1. Boxplots: HQ-grouped boxplots at each manipulation level
2. Regressions: Scale vs metric continuous regressions
3. Sublevel panels: Publication-ready per-level HQ regressions
4. Statistics: Statistical tests and CSV summaries
5. Combined panels: Error + confidence side-by-side

This script orchestrates the full subcondition analysis pipeline with
optimal data reuse - loading and preprocessing data once.

Usage:
    # Run all analyses (default)
    python 02_subcondition_analysis.py

    # Run specific analyses
    python 02_subcondition_analysis.py --boxplots
    python 02_subcondition_analysis.py --regressions
    python 02_subcondition_analysis.py --sublevel-panels
    python 02_subcondition_analysis.py --statistics

    # Additional options
    python 02_subcondition_analysis.py --include-k3  # Include 3-cluster HQ
    python 02_subcondition_analysis.py --dry-run     # Preview without saving

Outputs:
    figures/v5/by_subcondition/{subcondition}/{metric}/*.png
    figures/v5/by_subcondition/regression_results.csv
    figures/v5/by_subcondition/hq_comparisons_by_level.csv

Calls modules:
- 02_subcondition_boxplots.py (boxplots)
- 02_scale_regressions.py (regressions)
- 02_sublevel_regression_panels.py (sublevel panels)
- 02_subcondition_statistics.py (statistics)

Archived (superseded):
- 02.d_generate_v5_scale_regressions.py → superseded by 02_scale_regressions.py
- 02.f_generate_performance_confidence_panels.py → functionality merged

Author: AM
Created: 2026-01-08
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import argparse
import gc
import warnings
from pathlib import Path

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)


# CONFIGURATION

V5_DATA_DIR = PROJECT_ROOT / "data" / "human_v5"
BY_SUBCONDITION_DIR = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"
BATCH_FILE = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"

# HQ Color palette (consistent across all figures)
HQ_COLORS = {
    "Low HQ": "#4292c6",  # Blue
    "High HQ": "#ef3b2c",  # Red
    "Medium HQ": "#fd8d3c",  # Orange (k=3 only)
}

# Subconditions to analyze
SUBCONDITIONS = [
    "overlap",
    "egress",
    "temporal",
    "egress+overlap",
    "egress+temporal",
    "mass+size",
]

# Metrics
METRIC_NAMES = [
    "error_raw",
    "error_zscore",
    "abs_error",
    "confidence",
    "reaction_time_zscore",
]

# Base scales (k=3 added optionally)
BASE_SCALES = [
    {"name": "CAPS", "group_col": "caps_group", "prefix": "01_caps"},
    {"name": "PDI", "group_col": "pdi_group", "prefix": "02_pdi"},
    {"name": "SPQ", "group_col": "spq_group", "prefix": "03_spq"},
    {"name": "HQ", "group_col": "HQ_group", "prefix": "04_hq"},
]

# Plot configuration
PLOT_CONFIG = {
    "font_size_title": 24,
    "font_size_label": 20,
    "font_size_tick": 16,
    "font_size_legend": 16,
    "axis_limit_sd": 2.5,
    "dpi": 300,
    "figsize": (12, 8),
}


# DATA LOADING (SHARED)


class SubconditionData:
    """Shared data container for all analyses."""

    def __init__(self, include_k3: bool = False, verbose: bool = True):
        self.include_k3 = include_k3
        self.verbose = verbose
        self.df = None
        self.batch_data = None
        self.scales = None
        self._loaded = False

    def load(self) -> pd.DataFrame:
        """Load and preprocess all data."""
        if self._loaded:
            return self.df

        if self.verbose:
            print("=" * 80)
            print("LOADING DATA")
            print("=" * 80)

        # Load main data
        self.df = pd.read_csv(V5_DATA_DIR / "human_data_cleaned.csv")
        if self.verbose:
            print(
                f"Loaded {len(self.df)} trials from {self.df['participant'].nunique()} participants"
            )

        # Load batch data for endpoint positions
        self.batch_data = np.load(BATCH_FILE, allow_pickle=True)
        self._add_endpoint_positions()

        # Compute derived columns
        self._compute_derived_columns()

        # Setup scales
        self.scales = BASE_SCALES.copy()
        if self.include_k3:
            self.scales.append(
                {"name": "HQ-K3", "group_col": "HQ_k3", "prefix": "07_hq_k3"}
            )
            if self.verbose:
                print("  Including HQ-K3 (3-cluster solution)")

        self._loaded = True
        if self.verbose:
            print()

        return self.df

    def _add_endpoint_positions(self):
        """Add physics endpoint positions from batch data."""
        path_to_endpoints = {}
        for path_num, path_dict in enumerate(self.batch_data):
            path_to_endpoints[path_num] = {
                "aligned_x": path_dict["D_catch_pos"][0],
                "violating_x": path_dict["B_catch_pos"][0],
            }

        self.df["physics_aligned_x"] = self.df["path_number"].map(
            lambda x: path_to_endpoints.get(x, {}).get("aligned_x", np.nan)
        )
        self.df["physics_violating_x"] = self.df["path_number"].map(
            lambda x: path_to_endpoints.get(x, {}).get("violating_x", np.nan)
        )

    def _compute_derived_columns(self):
        """Compute all derived columns."""
        # Import utilities
        from analysis_utils import create_hq_group_column

        # Z-scored reaction time
        if "reaction_time" in self.df.columns:
            self.df["reaction_time_zscore"] = self.df.groupby("participant")[
                "reaction_time"
            ].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)

        # HQ groups
        self.df = create_hq_group_column(self.df)
        if self.verbose and "HQ_group" in self.df.columns:
            print(f"HQ groups: {self.df['HQ_group'].value_counts().to_dict()}")

        # Slow trial flag
        if "path_number" in self.df.columns:
            slow_paths = list(range(74, 81))
            self.df["is_slow_trial"] = self.df["path_number"].isin(slow_paths)

        # Control position (pre/post)
        if "condition_group" in self.df.columns:
            control_mask = self.df["condition_group"].str.contains(
                "control", case=False, na=False
            )
            self.df.loc[control_mask, "control_position"] = self.df.loc[
                control_mask, "condition_group"
            ].apply(
                lambda x: (
                    "pre"
                    if "start" in str(x).lower()
                    else "post"
                    if "end" in str(x).lower()
                    else None
                )
            )

        # Speed category
        if "speed_factor" in self.df.columns:
            self.df["speed_category"] = self.df["speed_factor"].astype(str)


# ANALYSIS MODULES


def run_boxplots(data: SubconditionData, dry_run: bool = False):
    """Generate HQ-grouped boxplots for all subconditions."""
    print("\n" + "=" * 80)
    print("BOXPLOTS BY SUBCONDITION")
    print("=" * 80)

    if dry_run:
        print("[DRY RUN] Would generate boxplots for:")
        for subcond in SUBCONDITIONS:
            for metric in METRIC_NAMES:
                print(f"  - {subcond}/{metric}/ (4 scale plots)")
        return

    # Import the plotting functions from the existing module
    from analysis_utils import get_v5_metric_config

    df = data.df

    for subcond in SUBCONDITIONS:
        print(f"\n{subcond.upper()}")
        print("-" * 60)

        subcond_dir = BY_SUBCONDITION_DIR / subcond
        subcond_dir.mkdir(parents=True, exist_ok=True)

        for metric_name in METRIC_NAMES:
            metric_config = get_v5_metric_config(metric_name)
            metric_dir = subcond_dir / metric_name
            metric_dir.mkdir(parents=True, exist_ok=True)

            for scale_info in data.scales:
                output_path = metric_dir / f"{scale_info['prefix']}.png"

                try:
                    _generate_boxplot(
                        df, subcond, metric_name, metric_config, scale_info, output_path
                    )
                    print(f"  [OK] {metric_name}/{scale_info['prefix']}.png")
                except Exception as e:
                    print(f"  [ERROR] {metric_name}/{scale_info['prefix']}: {e}")

                plt.close("all")

            gc.collect()

    print("\nBoxplots complete!")


def run_regressions(data: SubconditionData, dry_run: bool = False):
    """Generate scale regression plots."""
    print("\n" + "=" * 80)
    print("SCALE REGRESSIONS")
    print("=" * 80)

    if dry_run:
        print("[DRY RUN] Would generate regressions for:")
        print("  - Overall regressions (all conditions pooled)")
        print("  - By-condition regressions (grid)")
        print("  - Deviating vs non-deviating comparisons")
        print("  - By-subcondition regressions")
        return

    print("Running scale regressions module...")
    exec(open(PROJECT_ROOT / "scripts" / "analysis" / "02_scale_regressions.py").read())


def run_sublevel_panels(data: SubconditionData, dry_run: bool = False):
    """Generate publication-ready sublevel regression panels."""
    print("\n" + "=" * 80)
    print("SUBLEVEL REGRESSION PANELS")
    print("=" * 80)

    if dry_run:
        print("[DRY RUN] Would generate sublevel panels for:")
        for subcond in ["egress", "overlap", "temporal", "mass+size"]:
            print(f"  - {subcond}/regressions/sublevel_*_regression.png")
        print("  - egress_crossover/regressions/combined_*_regression.png")
        return

    print("Running sublevel panels module...")
    exec(
        open(
            PROJECT_ROOT / "scripts" / "analysis" / "02_sublevel_regression_panels.py"
        ).read()
    )


def run_statistics(data: SubconditionData, dry_run: bool = False):
    """Generate statistical summaries."""
    print("\n" + "=" * 80)
    print("STATISTICAL ANALYSIS")
    print("=" * 80)

    if dry_run:
        print("[DRY RUN] Would generate:")
        print("  - hq_comparisons_by_level.csv")
        print("  - statistical_summary.csv")
        return

    print("Running statistics module...")
    exec(
        open(
            PROJECT_ROOT / "scripts" / "analysis" / "02_subcondition_statistics.py"
        ).read()
    )


def _generate_boxplot(
    df, subcondition, metric_name, metric_config, scale_info, output_path
):
    """Generate a single boxplot (simplified version)."""
    import seaborn as sns

    from analysis_utils import get_scale_palette

    # Filter data
    if "+" not in subcondition:
        df_sub = df[
            (df["subcondition"] == subcondition)
            | ((df["subcondition"] == "no_manipulation") & (df[subcondition] == 0))
        ].copy()
    else:
        df_sub = df[df["subcondition"] == subcondition].copy()

    if len(df_sub) == 0:
        return

    # Filter to scale group
    scale_col = scale_info["group_col"]
    if scale_col not in df_sub.columns:
        return

    df_sub = df_sub[df_sub[scale_col].notna()].copy()
    if len(df_sub) < 3:
        return

    # Get metric column
    metric_col = metric_config["column"]
    if metric_col not in df_sub.columns:
        return

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])

    # Box plot
    palette = get_scale_palette(scale_col)
    subcond_col = subcondition if "+" not in subcondition else "subcond_value"

    if "+" in subcondition:
        parts = subcondition.split("+")
        df_sub["subcond_value"] = df_sub.apply(
            lambda row: ", ".join(
                [f"{p}={row[p]:.1f}" for p in parts if pd.notna(row.get(p))]
            ),
            axis=1,
        )

    sns.boxplot(
        data=df_sub, x=subcond_col, y=metric_col, hue=scale_col, palette=palette, ax=ax
    )

    ax.set_xlabel(
        subcondition.replace("+", " + ").title(),
        fontsize=PLOT_CONFIG["font_size_label"],
    )
    ax.set_ylabel(metric_config["label"], fontsize=PLOT_CONFIG["font_size_label"])
    ax.set_title(
        f"{metric_config['label']} by {subcondition} ({scale_info['name']})",
        fontsize=PLOT_CONFIG["font_size_title"],
    )
    ax.legend(title=scale_info["name"], fontsize=PLOT_CONFIG["font_size_legend"])

    plt.tight_layout()
    plt.savefig(output_path, dpi=PLOT_CONFIG["dpi"], bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Consolidated subcondition analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run all analyses
    python 02_subcondition_analysis.py

    # Run specific analyses
    python 02_subcondition_analysis.py --boxplots --statistics

    # Include k=3 clustering
    python 02_subcondition_analysis.py --include-k3

    # Preview without generating files
    python 02_subcondition_analysis.py --dry-run
        """,
    )

    # Analysis selection
    parser.add_argument(
        "--boxplots", action="store_true", help="Generate HQ-grouped boxplots"
    )
    parser.add_argument(
        "--regressions", action="store_true", help="Generate scale regression plots"
    )
    parser.add_argument(
        "--sublevel-panels",
        action="store_true",
        help="Generate sublevel regression panels",
    )
    parser.add_argument(
        "--statistics", action="store_true", help="Generate statistical summaries"
    )

    # Options
    parser.add_argument(
        "--include-k3", action="store_true", help="Include HQ-K3 (3-cluster solution)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )

    args = parser.parse_args()

    # If no specific analyses selected, run all
    run_all = not any(
        [args.boxplots, args.regressions, args.sublevel_panels, args.statistics]
    )

    print("=" * 80)
    print("SUBCONDITION ANALYSIS - CONSOLIDATED PIPELINE")
    print("=" * 80)
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
    print(f"Include K3: {args.include_k3}")
    print(
        f"Analyses: {'ALL' if run_all else ', '.join([a for a in ['boxplots', 'regressions', 'sublevel-panels', 'statistics'] if getattr(args, a.replace('-', '_'), False)])}"
    )
    print()

    BY_SUBCONDITION_DIR.mkdir(parents=True, exist_ok=True)

    # Load data (shared across all analyses)
    data = SubconditionData(include_k3=args.include_k3)
    data.load()

    # Run selected analyses
    if run_all or args.boxplots:
        run_boxplots(data, dry_run=args.dry_run)

    if run_all or args.regressions:
        run_regressions(data, dry_run=args.dry_run)

    if run_all or args.sublevel_panels:
        run_sublevel_panels(data, dry_run=args.dry_run)

    if run_all or args.statistics:
        run_statistics(data, dry_run=args.dry_run)

    print("\n" + "=" * 80)
    print("SUBCONDITION ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {BY_SUBCONDITION_DIR}")


if __name__ == "__main__":
    main()
