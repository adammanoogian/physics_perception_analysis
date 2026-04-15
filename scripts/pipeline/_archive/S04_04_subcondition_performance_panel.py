"""
Subcondition Performance Panel Plot
====================================

Creates a 4×3 panel plot showing performance metrics across subconditions:
- Rows: 4 main subconditions (overlap, egress, temporal, mass_size)
- Columns: 3 metrics (error_from_physics, confidence, reaction_time)

Author: AM
Date: 2025-11-10
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from analysis_utils import sort_condition_values


def load_v5_data():
    """Load task v5 batch data."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"

    if not batch_data_path.exists():
        raise FileNotFoundError(f"Batch data not found at {batch_data_path}")

    batch_data = np.load(batch_data_path, allow_pickle=True)
    print(f"Loaded {len(batch_data)} trials from batch_data.npy")

    # Convert to DataFrame
    records = []
    for trial in batch_data:
        record = {
            "trial_number": trial.get("trial_number", np.nan),
            "block_type": trial.get("block_type", ""),
            "condition_group": trial.get("condition_group", ""),
            "overlap": trial.get("overlap", np.nan),
            "egress": trial.get("egress", np.nan),
            "temporal": trial.get("temporal", np.nan),
            "mass": trial.get("mass", np.nan),
            "size": trial.get("size", np.nan),
            "error_from_physics": trial.get("error_from_physics", np.nan),
            "abs_error_from_physics": trial.get("abs_error_from_physics", np.nan),
            "reaction_time": trial.get("reaction_time", np.nan),
            "confidence": trial.get("slider.response", np.nan),
        }
        records.append(record)

    df = pd.DataFrame(records)
    print(f"Converted to DataFrame: {len(df)} trials")
    return df


def categorize_subcondition(row):
    """
    Categorize each trial into a primary subcondition using condition_group.

    Uses the condition_group from experiment design to identify clean
    single-manipulation trials (e.g., egress_only includes egress=0 controls).
    This excludes combined manipulation trials like 'overlap_x_egress'.
    """
    condition_group = row.get("condition_group", "")

    # Map condition groups to subconditions
    if condition_group == "overlap_only":
        return "overlap"
    elif condition_group in ["egress_only", "egress_only_slow"]:
        return "egress"
    elif condition_group == "temporal_only":
        return "temporal"
    elif condition_group in ["size_x_mass", "size_x_mass_slow"]:
        return "mass_size"
    elif "control" in condition_group:
        return "control"
    else:
        # Combined manipulations or other - exclude from subcondition panels
        return "combined"


def create_subcondition_panel(df, output_dir):
    """
    Create 4×3 panel plot: subconditions × metrics.
    """
    # Categorize trials
    df["subcondition"] = df.apply(categorize_subcondition, axis=1)

    # Define subconditions to plot
    subconditions = ["overlap", "egress", "temporal", "mass_size"]
    subcondition_labels = {
        "overlap": "Overlap Manipulation",
        "egress": "Egress Manipulation",
        "temporal": "Temporal Manipulation",
        "mass_size": "Mass/Size Manipulation",
    }

    # Metrics to plot
    metrics = ["error_from_physics", "confidence", "reaction_time"]
    metric_labels = {
        "error_from_physics": "Directional Error",
        "confidence": "Confidence",
        "reaction_time": "Reaction Time (s)",
    }

    # Create figure
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))

    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for i, subcon in enumerate(subconditions):
        # Filter data for this subcondition
        df_sub = df[df["subcondition"] == subcon].copy()

        print(f"\n{subcondition_labels[subcon]}: {len(df_sub)} trials")

        # Determine grouping variable
        if subcon == "overlap":
            group_var = "overlap"
        elif subcon == "egress":
            group_var = "egress"
        elif subcon == "temporal":
            group_var = "temporal"
        elif subcon == "mass_size":
            # Combine mass and size into a single grouping variable
            df_sub["mass_size_group"] = df_sub.apply(
                lambda row: f"M{row['mass']:.1f}_S{row['size']:.1f}", axis=1
            )
            group_var = "mass_size_group"

        # Sort by condition values
        df_sub = sort_condition_values(df_sub, group_var)

        for j, metric in enumerate(metrics):
            ax = axes[i, j]

            # Plot data
            if group_var == "mass_size_group":
                # Bar plot for mass/size combinations
                grouped = df_sub.groupby(group_var)[metric].agg(["mean", "sem"])
                x_positions = range(len(grouped))
                ax.bar(
                    x_positions,
                    grouped["mean"],
                    yerr=grouped["sem"],
                    capsize=5,
                    color=colors[i],
                    alpha=0.7,
                    edgecolor="black",
                )
                ax.set_xticks(x_positions)
                ax.set_xticklabels(grouped.index, rotation=45, ha="right", fontsize=8)
            else:
                # Line plot for continuous manipulations
                grouped = df_sub.groupby(group_var)[metric].agg(["mean", "sem"])
                ax.errorbar(
                    grouped.index,
                    grouped["mean"],
                    yerr=grouped["sem"],
                    marker="o",
                    capsize=5,
                    linewidth=2,
                    markersize=8,
                    color=colors[i],
                )

            # Add reference line for error_from_physics
            if metric == "error_from_physics":
                ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

            # Labels
            if i == 0:
                ax.set_title(metric_labels[metric], fontsize=13, fontweight="bold")
            if j == 0:
                ax.set_ylabel(
                    subcondition_labels[subcon], fontsize=12, fontweight="bold"
                )

            # X-axis label only on bottom row
            if i == len(subconditions) - 1:
                if group_var == "mass_size_group":
                    ax.set_xlabel("Mass_Size Group", fontsize=10)
                else:
                    ax.set_xlabel(group_var.capitalize(), fontsize=10)

            ax.grid(alpha=0.3, axis="y")

    plt.suptitle(
        "Performance Across Subconditions and Metrics",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    # Save
    output_path = output_dir / "subcondition_performance_panel.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved panel plot to {output_path}")
    plt.close()


def create_individual_subcondition_plots(df, output_dir):
    """
    Create individual plots for each subcondition × metric combination.
    """
    # Categorize trials
    df["subcondition"] = df.apply(categorize_subcondition, axis=1)

    subconditions = ["overlap", "egress", "temporal", "mass_size"]
    subcondition_labels = {
        "overlap": "Overlap Manipulation",
        "egress": "Egress Manipulation",
        "temporal": "Temporal Manipulation",
        "mass_size": "Mass/Size Manipulation",
    }

    metrics = ["error_from_physics", "confidence", "reaction_time"]
    metric_labels = {
        "error_from_physics": "Directional Error",
        "confidence": "Confidence",
        "reaction_time": "Reaction Time (s)",
    }

    # Create subdirectory
    individual_dir = output_dir / "individual_subconditions"
    individual_dir.mkdir(exist_ok=True)

    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]

    print("\n" + "=" * 80)
    print("CREATING INDIVIDUAL SUBCONDITION PLOTS")
    print("=" * 80)

    for i, subcon in enumerate(subconditions):
        df_sub = df[df["subcondition"] == subcon].copy()

        # Determine grouping variable
        if subcon == "overlap":
            group_var = "overlap"
        elif subcon == "egress":
            group_var = "egress"
        elif subcon == "temporal":
            group_var = "temporal"
        elif subcon == "mass_size":
            df_sub["mass_size_group"] = df_sub.apply(
                lambda row: f"M{row['mass']:.1f}_S{row['size']:.1f}", axis=1
            )
            group_var = "mass_size_group"

        df_sub = sort_condition_values(df_sub, group_var)

        for metric in metrics:
            fig, ax = plt.subplots(figsize=(10, 7))

            # Plot data
            if group_var == "mass_size_group":
                grouped = df_sub.groupby(group_var)[metric].agg(["mean", "sem"])
                x_positions = range(len(grouped))
                ax.bar(
                    x_positions,
                    grouped["mean"],
                    yerr=grouped["sem"],
                    capsize=5,
                    color=colors[i],
                    alpha=0.7,
                    edgecolor="black",
                )
                ax.set_xticks(x_positions)
                ax.set_xticklabels(grouped.index, rotation=45, ha="right")
                ax.set_xlabel("Mass/Size Group", fontsize=12, fontweight="bold")
            else:
                grouped = df_sub.groupby(group_var)[metric].agg(["mean", "sem"])
                ax.errorbar(
                    grouped.index,
                    grouped["mean"],
                    yerr=grouped["sem"],
                    marker="o",
                    capsize=5,
                    linewidth=2,
                    markersize=10,
                    color=colors[i],
                )
                ax.set_xlabel(group_var.capitalize(), fontsize=12, fontweight="bold")

            if metric == "error_from_physics":
                ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

            ax.set_ylabel(metric_labels[metric], fontsize=12, fontweight="bold")
            ax.set_title(
                f"{subcondition_labels[subcon]}: {metric_labels[metric]}",
                fontsize=13,
                fontweight="bold",
            )
            ax.grid(alpha=0.3)

            plt.tight_layout()

            # Save
            filename = f"{subcon}_{metric}.png"
            output_path = individual_dir / filename
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            print(f"  Saved: {filename}")
            plt.close()


def main():
    """Main analysis pipeline."""
    print("=" * 80)
    print("SUBCONDITION PERFORMANCE PANEL ANALYSIS")
    print("=" * 80)

    print("\n1. Loading v5 data...")
    df = load_v5_data()

    output_dir = PROJECT_ROOT / "figures" / "v5" / "subcondition_performance"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n2. Output directory: {output_dir}")

    # Create panel plot
    print("\n3. Creating 4×3 panel plot...")
    create_subcondition_panel(df, output_dir)

    # Create individual plots
    print("\n4. Creating individual plots...")
    create_individual_subcondition_plots(df, output_dir)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
