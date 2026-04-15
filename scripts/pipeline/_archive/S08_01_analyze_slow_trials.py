"""
Slow Trial Analysis for V5
===========================

Analyzes the 7 slow trials (path_numbers 74-80) collected at the end of v5.
These trials use fixed_speed_factor=0.5 to test effects of slow motion on perception.

Slow trials breakdown:
- path 74-79: egress_only_slow (6 trials with egress manipulation)
- path 80: size_x_mass_slow (1 trial with mass manipulation)

This script:
1. Loads only slow trials from human_data_cleaned.csv
2. Computes mouse metrics specifically for slow trials
3. Compares slow trial performance to regular trials
4. Generates visualizations for slow trial behavior

Author: AM
Created: 2025-01-13
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


from analysis_utils import (
    SLOW_TRIAL_PATH_NUMBERS,
    filter_slow_trials,
    load_v5_human_data,
)

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "slow_trials"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_slow_trial_data():
    """Load slow trials from v5 data."""
    print("=" * 80)
    print("LOADING SLOW TRIAL DATA")
    print("=" * 80)

    # Load all v5 data
    df_all = load_v5_human_data(exclude_slow_trials=False)

    # Filter to slow trials only
    df_slow = filter_slow_trials(df_all, exclude_slow=False)

    print("\nSlow trial summary:")
    print(f"  Total slow trial rows: {len(df_slow)}")
    print(f"  Unique participants: {df_slow['participant'].nunique()}")
    print(f"  Path numbers: {sorted(df_slow['path_number'].unique())}")

    return df_slow, df_all


def summarize_slow_trials(df_slow):
    """Summarize slow trial characteristics."""
    print("\n" + "=" * 80)
    print("SLOW TRIAL SUMMARY")
    print("=" * 80)

    print("\n1. Slow trials by path_number:")
    print(
        df_slow.groupby("path_number")
        .agg(
            {
                "participant": "count",
                "egress": "first",
                "mass": "first",
                "subcondition": "first",
            }
        )
        .rename(columns={"participant": "n_observations"})
    )

    print("\n2. Slow trials by subcondition:")
    print(df_slow["subcondition"].value_counts())

    print("\n3. Performance metrics for slow trials:")
    # Use available column names
    perf_metrics = df_slow[
        ["error_raw_directional", "abs_error_raw_directional", "slider.response"]
    ].describe()
    print(perf_metrics)

    return


def compare_slow_vs_regular(df_slow, df_all):
    """Compare slow trials to regular trials."""
    print("\n" + "=" * 80)
    print("SLOW vs REGULAR TRIAL COMPARISON")
    print("=" * 80)

    # Get regular trials (excluding slow)
    df_regular = filter_slow_trials(df_all, exclude_slow=True)

    # Compare error metrics - using correct column names
    print("\n1. Error from physics (directional):")
    print(
        f"   Slow trials:    mean={df_slow['error_raw_directional'].mean():.4f}, "
        f"std={df_slow['error_raw_directional'].std():.4f}"
    )
    print(
        f"   Regular trials: mean={df_regular['error_raw_directional'].mean():.4f}, "
        f"std={df_regular['error_raw_directional'].std():.4f}"
    )

    print("\n2. Absolute error from physics:")
    print(
        f"   Slow trials:    mean={df_slow['abs_error_raw_directional'].mean():.4f}, "
        f"std={df_slow['abs_error_raw_directional'].std():.4f}"
    )
    print(
        f"   Regular trials: mean={df_regular['abs_error_raw_directional'].mean():.4f}, "
        f"std={df_regular['abs_error_raw_directional'].std():.4f}"
    )

    print("\n3. Confidence rating:")
    print(
        f"   Slow trials:    mean={df_slow['slider.response'].mean():.3f}, "
        f"std={df_slow['slider.response'].std():.3f}"
    )
    print(
        f"   Regular trials: mean={df_regular['slider.response'].mean():.3f}, "
        f"std={df_regular['slider.response'].std():.3f}"
    )

    return df_regular


def plot_slow_trial_performance(df_slow, df_regular, output_dir):
    """Create performance comparison plots."""
    print("\n" + "=" * 80)
    print("GENERATING PERFORMANCE PLOTS")
    print("=" * 80)

    # Create comparison dataframe
    df_slow_labeled = df_slow.copy()
    df_slow_labeled["trial_type"] = "Slow (0.5x speed)"

    df_regular_labeled = df_regular.copy()
    df_regular_labeled["trial_type"] = "Regular (1.25-2.25x speed)"

    df_combined = pd.concat([df_slow_labeled, df_regular_labeled], ignore_index=True)

    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot 1: Error from physics (directional)
    sns.violinplot(
        data=df_combined,
        x="trial_type",
        y="error_raw_directional",
        ax=axes[0],
        palette=["coral", "skyblue"],
    )
    axes[0].axhline(
        0, color="red", linestyle="--", alpha=0.5, label="Violating endpoint"
    )
    axes[0].set_title("Error (Directional)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Error (response_x - B_catch_x)", fontweight="bold")
    axes[0].legend()

    # Plot 2: Absolute error
    sns.violinplot(
        data=df_combined,
        x="trial_type",
        y="abs_error_raw_directional",
        ax=axes[1],
        palette=["coral", "skyblue"],
    )
    axes[1].axhline(
        0, color="green", linestyle="--", alpha=0.5, label="Perfect alignment"
    )
    axes[1].set_title("Absolute Error", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("|Error|", fontweight="bold")
    axes[1].legend()

    # Plot 3: Confidence
    sns.violinplot(
        data=df_combined,
        x="trial_type",
        y="slider.response",
        ax=axes[2],
        palette=["coral", "skyblue"],
    )
    axes[2].set_title("Confidence Rating", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Confidence (0-100)", fontweight="bold")

    plt.tight_layout()
    output_path = output_dir / "slow_vs_regular_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_slow_trial_by_egress(df_slow, output_dir):
    """Plot slow trial performance by egress level."""
    print("\n" + "=" * 80)
    print("GENERATING EGRESS-SPECIFIC PLOTS")
    print("=" * 80)

    # Filter to egress trials only (path 74-79)
    df_egress_slow = df_slow[
        df_slow["path_number"].isin([74, 75, 76, 77, 78, 79])
    ].copy()

    if len(df_egress_slow) == 0:
        print("No egress slow trials found!")
        return

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Error by egress level
    egress_summary = (
        df_egress_slow.groupby("egress")
        .agg(
            {
                "error_raw_directional": ["mean", "sem"],
                "abs_error_raw_directional": ["mean", "sem"],
            }
        )
        .reset_index()
    )

    egress_vals = egress_summary["egress"].values
    error_mean = egress_summary[("error_raw_directional", "mean")].values
    error_sem = egress_summary[("error_raw_directional", "sem")].values

    axes[0].errorbar(
        egress_vals,
        error_mean,
        yerr=error_sem,
        marker="o",
        linestyle="-",
        capsize=5,
        capthick=2,
        color="coral",
        markersize=8,
        linewidth=2,
    )
    axes[0].axhline(
        0, color="red", linestyle="--", alpha=0.5, label="Violating endpoint"
    )
    axes[0].set_xlabel("Egress Angle (degrees)", fontweight="bold")
    axes[0].set_ylabel("Error (response_x - B_catch_x)", fontweight="bold")
    axes[0].set_title(
        "Slow Trial Performance by Egress\n(Speed Factor = 0.5)", fontweight="bold"
    )
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Plot 2: Confidence by egress level
    conf_mean = df_egress_slow.groupby("egress")["slider.response"].mean().values
    conf_sem = df_egress_slow.groupby("egress")["slider.response"].sem().values

    axes[1].errorbar(
        egress_vals,
        conf_mean,
        yerr=conf_sem,
        marker="s",
        linestyle="-",
        capsize=5,
        capthick=2,
        color="steelblue",
        markersize=8,
        linewidth=2,
    )
    axes[1].set_xlabel("Egress Angle (degrees)", fontweight="bold")
    axes[1].set_ylabel("Confidence Rating", fontweight="bold")
    axes[1].set_title(
        "Slow Trial Confidence by Egress\n(Speed Factor = 0.5)", fontweight="bold"
    )
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "slow_trials_by_egress.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def analyze_slow_trial_mouse_metrics(df_slow, output_dir):
    """Analyze mouse tracking metrics for slow trials."""
    print("\n" + "=" * 80)
    print("ANALYZING MOUSE METRICS FOR SLOW TRIALS")
    print("=" * 80)

    # Check if mouse.x and mouse.y are available
    if "mouse.x" not in df_slow.columns or "mouse.y" not in df_slow.columns:
        print("Mouse tracking data not available in human_data_cleaned.csv")
        print("Mouse metrics should be computed separately using mouse_metrics.csv")
        return

    print("Note: Full mouse metric analysis requires mouse_metrics.csv")
    print("This is a basic summary from human_data_cleaned.csv")


def main():
    """Main analysis pipeline for slow trials."""
    print("\n" + "=" * 80)
    print("V5 SLOW TRIAL ANALYSIS")
    print("=" * 80)
    print("Analyzing trials with fixed_speed_factor = 0.5")
    print(f"Path numbers: {SLOW_TRIAL_PATH_NUMBERS}")
    print(f"Output directory: {OUTPUT_DIR}")

    df_slow, df_all = load_slow_trial_data()

    # Summarize slow trials
    summarize_slow_trials(df_slow)

    # Compare to regular trials
    df_regular = compare_slow_vs_regular(df_slow, df_all)

    # Generate plots
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    plot_slow_trial_performance(df_slow, df_regular, OUTPUT_DIR)
    plot_slow_trial_by_egress(df_slow, OUTPUT_DIR)
    analyze_slow_trial_mouse_metrics(df_slow, OUTPUT_DIR)

    print("\n" + "=" * 80)
    print("SLOW TRIAL ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
