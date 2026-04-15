"""
Enhanced Decision Style Dissection
====================================

Provides deeper analysis of decision style patterns:
1. Participant-level aggregation (what's each person's dominant style?)
2. Within-person consistency (do people stick to one style?)
3. Condition-specific patterns (do styles differ by trial type?)
4. Temporal dynamics (do styles change over time?)

Author: AM
Date: 2025-01-08
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def analyze_participant_level_styles(df):
    """
    Aggregate decision styles to participant level.

    Returns: DataFrame with participant-level dominant style and consistency metrics
    """
    participant_styles = []

    for participant in df["participant"].unique():
        df_p = df[df["participant"] == participant]

        # Count trials in each style
        style_counts = df_p["decision_style"].value_counts()
        total_trials = len(df_p)

        # Dominant style
        dominant_style = style_counts.idxmax() if len(style_counts) > 0 else None
        dominant_pct = (
            (style_counts.max() / total_trials * 100) if total_trials > 0 else 0
        )

        # Consistency: what % of trials match dominant style?
        tracker_pct = (
            (style_counts.get("tracker", 0) / total_trials * 100)
            if total_trials > 0
            else 0
        )
        waiter_pct = (
            (style_counts.get("waiter", 0) / total_trials * 100)
            if total_trials > 0
            else 0
        )

        # Average metrics for this participant
        mean_rt = df_p["post_collision_rt"].mean()
        mean_dwell = df_p["initial_pause_duration"].mean()
        mean_velocity = df_p["mean_velocity_post_dwell"].mean()

        # Performance metrics
        mean_error = (
            df_p["abs_error_from_physics"].mean()
            if "abs_error_from_physics" in df_p.columns
            else np.nan
        )
        mean_bias = (
            df_p["post_collision_directional_bias"].mean()
            if "post_collision_directional_bias" in df_p.columns
            else np.nan
        )

        participant_styles.append(
            {
                "participant": participant,
                "n_trials": total_trials,
                "dominant_style": dominant_style,
                "dominant_pct": dominant_pct,
                "tracker_pct": tracker_pct,
                "waiter_pct": waiter_pct,
                "consistency": dominant_pct,  # Same as dominant_pct
                "mean_rt": mean_rt,
                "mean_dwell": mean_dwell,
                "mean_velocity": mean_velocity,
                "mean_error": mean_error,
                "mean_bias": mean_bias,
            }
        )

    return pd.DataFrame(participant_styles)


def analyze_condition_specific_styles(df):
    """
    Check if decision styles differ by experimental condition.

    Returns: DataFrame with style distribution by condition
    """
    results = []

    # By block type
    if "block_type" in df.columns:
        for block_type in df["block_type"].dropna().unique():
            df_block = df[df["block_type"] == block_type]

            style_counts = df_block["decision_style"].value_counts()
            total = len(df_block)

            results.append(
                {
                    "condition_type": "block_type",
                    "condition_value": block_type,
                    "n_trials": total,
                    "tracker_pct": (style_counts.get("tracker", 0) / total * 100)
                    if total > 0
                    else 0,
                    "waiter_pct": (style_counts.get("waiter", 0) / total * 100)
                    if total > 0
                    else 0,
                }
            )

    # By occlusion type
    if "occlusion_type" in df.columns:
        for occ_type in df["occlusion_type"].dropna().unique():
            df_occ = df[df["occlusion_type"] == occ_type]

            style_counts = df_occ["decision_style"].value_counts()
            total = len(df_occ)

            results.append(
                {
                    "condition_type": "occlusion_type",
                    "condition_value": occ_type,
                    "n_trials": total,
                    "tracker_pct": (style_counts.get("tracker", 0) / total * 100)
                    if total > 0
                    else 0,
                    "waiter_pct": (style_counts.get("waiter", 0) / total * 100)
                    if total > 0
                    else 0,
                }
            )

    # By subcondition
    if "subcondition" in df.columns:
        for subcond in df["subcondition"].dropna().unique():
            df_sub = df[df["subcondition"] == subcond]

            style_counts = df_sub["decision_style"].value_counts()
            total = len(df_sub)

            results.append(
                {
                    "condition_type": "subcondition",
                    "condition_value": subcond,
                    "n_trials": total,
                    "tracker_pct": (style_counts.get("tracker", 0) / total * 100)
                    if total > 0
                    else 0,
                    "waiter_pct": (style_counts.get("waiter", 0) / total * 100)
                    if total > 0
                    else 0,
                }
            )

    return pd.DataFrame(results)


def analyze_temporal_dynamics(df):
    """
    Check if decision styles change over the course of the experiment.

    Returns: DataFrame with style distribution by trial quartile
    """
    results = []

    for participant in df["participant"].unique():
        df_p = df[df["participant"] == participant].sort_values("trial_num")

        n_trials = len(df_p)
        quartile_size = n_trials // 4

        if quartile_size == 0:
            continue

        for q in range(4):
            start_idx = q * quartile_size
            end_idx = (q + 1) * quartile_size if q < 3 else n_trials

            df_q = df_p.iloc[start_idx:end_idx]

            style_counts = df_q["decision_style"].value_counts()
            total = len(df_q)

            results.append(
                {
                    "participant": participant,
                    "quartile": q + 1,
                    "n_trials": total,
                    "tracker_pct": (style_counts.get("tracker", 0) / total * 100)
                    if total > 0
                    else 0,
                    "waiter_pct": (style_counts.get("waiter", 0) / total * 100)
                    if total > 0
                    else 0,
                }
            )

    return pd.DataFrame(results)


def plot_participant_level_analysis(df_participants, output_path):
    """Plot participant-level decision style analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    colors = {"tracker": "#2ecc71", "waiter": "#e74c3c"}

    # Plot 1: Style distribution per participant
    ax = axes[0, 0]
    participants_sorted = df_participants.sort_values("tracker_pct", ascending=False)

    x_pos = np.arange(len(participants_sorted))
    ax.bar(
        x_pos,
        participants_sorted["tracker_pct"],
        width=0.8,
        color=colors["tracker"],
        label="Tracker",
        alpha=0.8,
    )
    ax.bar(
        x_pos,
        participants_sorted["waiter_pct"],
        width=0.8,
        bottom=participants_sorted["tracker_pct"],
        color=colors["waiter"],
        label="Waiter",
        alpha=0.8,
    )

    ax.set_xlabel("Participant", fontsize=12)
    ax.set_ylabel("% of Trials", fontsize=12)
    ax.set_title(
        "Decision Style Distribution by Participant", fontsize=13, fontweight="bold"
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(participants_sorted["participant"], rotation=0)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 100])
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 2: Consistency histogram
    ax = axes[0, 1]
    ax.hist(
        df_participants["consistency"],
        bins=10,
        color="#3498db",
        alpha=0.7,
        edgecolor="black",
    )
    ax.axvline(
        df_participants["consistency"].mean(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {df_participants['consistency'].mean():.1f}%",
    )
    ax.set_xlabel("Consistency (%)", fontsize=12)
    ax.set_ylabel("Number of Participants", fontsize=12)
    ax.set_title("Within-Person Style Consistency", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Plot 3: Performance by dominant style
    ax = axes[1, 0]

    style_order = ["tracker", "waiter"]
    df_plot = df_participants.dropna(subset=["mean_error", "dominant_style"])

    sns.boxplot(
        data=df_plot,
        x="dominant_style",
        y="mean_error",
        order=style_order,
        palette=colors,
        ax=ax,
    )

    ax.set_xlabel("Dominant Decision Style", fontsize=12)
    ax.set_ylabel("Mean Absolute Error", fontsize=12)
    ax.set_title(
        "Performance by Dominant Style (Participant-Level)",
        fontsize=13,
        fontweight="bold",
    )
    ax.tick_params(axis="both", which="major", labelsize=11)

    # Plot 4: Style characteristics
    ax = axes[1, 1]

    metrics = ["mean_rt", "mean_dwell", "mean_velocity"]
    metric_labels = ["RT (s)", "Dwell (s)", "Velocity"]

    tracker_means = []
    waiter_means = []

    for metric in metrics:
        tracker_mean = df_participants[df_participants["dominant_style"] == "tracker"][
            metric
        ].mean()
        waiter_mean = df_participants[df_participants["dominant_style"] == "waiter"][
            metric
        ].mean()
        tracker_means.append(tracker_mean)
        waiter_means.append(waiter_mean)

    # Normalize for plotting
    tracker_norm = (tracker_means - np.min(tracker_means + waiter_means)) / (
        np.max(tracker_means + waiter_means) - np.min(tracker_means + waiter_means)
    )
    waiter_norm = (waiter_means - np.min(tracker_means + waiter_means)) / (
        np.max(tracker_means + waiter_means) - np.min(tracker_means + waiter_means)
    )

    x_pos = np.arange(len(metrics))
    width = 0.35

    ax.bar(
        x_pos - width / 2,
        tracker_norm,
        width,
        label="Tracker",
        color=colors["tracker"],
        alpha=0.8,
    )
    ax.bar(
        x_pos + width / 2,
        waiter_norm,
        width,
        label="Waiter",
        color=colors["waiter"],
        alpha=0.8,
    )

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Normalized Value", fontsize=12)
    ax.set_title(
        "Behavioral Characteristics (Normalized)", fontsize=13, fontweight="bold"
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metric_labels)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_condition_analysis(df_conditions, output_path):
    """Plot condition-specific decision style patterns."""
    # Separate by condition type
    condition_types = df_conditions["condition_type"].unique()

    n_types = len(condition_types)
    fig, axes = plt.subplots(1, n_types, figsize=(6 * n_types, 6))

    if n_types == 1:
        axes = [axes]

    colors = {"tracker": "#2ecc71", "waiter": "#e74c3c"}

    for idx, cond_type in enumerate(condition_types):
        ax = axes[idx]

        df_type = df_conditions[df_conditions["condition_type"] == cond_type]
        df_type = df_type.sort_values("condition_value")

        x_pos = np.arange(len(df_type))
        width = 0.35

        ax.bar(
            x_pos,
            df_type["tracker_pct"],
            width,
            label="Tracker",
            color=colors["tracker"],
            alpha=0.8,
        )
        ax.bar(
            x_pos,
            df_type["waiter_pct"],
            width,
            bottom=df_type["tracker_pct"],
            label="Waiter",
            color=colors["waiter"],
            alpha=0.8,
        )

        ax.set_xlabel("Condition", fontsize=12)
        ax.set_ylabel("% of Trials", fontsize=12)
        ax.set_title(
            f"Decision Style by {cond_type.replace('_', ' ').title()}",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(df_type["condition_value"], rotation=45, ha="right")
        ax.set_ylim([0, 100])
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_temporal_analysis(df_temporal, output_path):
    """Plot temporal dynamics of decision styles."""
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = {"tracker": "#2ecc71", "waiter": "#e74c3c"}

    # Aggregate across participants
    temporal_agg = (
        df_temporal.groupby("quartile")
        .agg({"tracker_pct": "mean", "waiter_pct": "mean", "n_trials": "sum"})
        .reset_index()
    )

    quartiles = temporal_agg["quartile"]

    ax.plot(
        quartiles,
        temporal_agg["tracker_pct"],
        marker="o",
        markersize=10,
        linewidth=2.5,
        color=colors["tracker"],
        label="Tracker",
    )
    ax.plot(
        quartiles,
        temporal_agg["waiter_pct"],
        marker="s",
        markersize=10,
        linewidth=2.5,
        color=colors["waiter"],
        label="Waiter",
    )

    ax.set_xlabel("Trial Quartile", fontsize=13)
    ax.set_ylabel("% of Trials", fontsize=13)
    ax.set_title(
        "Decision Style Over Time (Averaged Across Participants)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(quartiles)
    ax.set_xticklabels(["Q1 (Early)", "Q2", "Q3", "Q4 (Late)"])
    ax.legend(fontsize=12, loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 100])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 100)
    print("ENHANCED DECISION STYLE DISSECTION")
    print("=" * 100)

    print("\n1. Loading data...")
    metrics_path = PROJECT_ROOT / "validation/outputs/data/mouse_movement_metrics.csv"

    if not metrics_path.exists():
        print("   ERROR: Mouse metrics file not found")
        return

    try:
        df_metrics = pd.read_csv(metrics_path)
    except pd.errors.EmptyDataError:
        print("   ERROR: Mouse metrics file is empty - skipping analysis")
        return

    if len(df_metrics) == 0:
        print("   WARNING: No mouse tracking data - skipping analysis")
        return

    # Use v5 data
    behav_path = PROJECT_ROOT / "data/human_v5/human_data_cleaned.csv"
    df_behav = pd.read_csv(behav_path)

    # Merge on participant and trial number
    df = pd.merge(
        df_metrics,
        df_behav,
        left_on=["participant", "trial_num"],
        right_on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
    )

    # Subcondition should already be in v5 data, but ensure it exists
    if "subcondition" not in df.columns:

        def determine_subcondition(row):
            if pd.notna(row.get("overlap")) and row["overlap"] != 1.0:
                return "overlap"
            elif pd.notna(row.get("egress")) and row["egress"] != 0.0:
                return "egress"
            elif pd.notna(row.get("temporal")) and row["temporal"] != 0:
                return "temporal"
            elif pd.notna(row.get("mass")) and row["mass"] != 1.0:
                return "mass"
            elif pd.notna(row.get("size")) and row["size"] != 1.0:
                return "size"
            else:
                return "baseline"

        if all(
            col in df.columns
            for col in ["overlap", "egress", "temporal", "mass", "size"]
        ):
            df["subcondition"] = df.apply(determine_subcondition, axis=1)

    # Use existing error columns from cleaned data (already computed in pipeline)
    if "error_from_physics" not in df.columns and "error_raw_directional" in df.columns:
        df["error_from_physics"] = df["error_raw_directional"]
    if (
        "abs_error_from_physics" not in df.columns
        and "abs_error_raw_directional" in df.columns
    ):
        df["abs_error_from_physics"] = df["abs_error_raw_directional"]

    # Load decision styles
    cluster_path = PROJECT_ROOT / "validation/outputs/data/decision_style_clusters.csv"
    if not cluster_path.exists():
        print(f"   ERROR: Decision style clusters file not found: {cluster_path}")
        print("   Run 02.5_analyze_decision_style.py first to generate this file.")
        return

    try:
        df_clusters = pd.read_csv(cluster_path)
    except pd.errors.EmptyDataError:
        print("   ERROR: Decision style clusters file is empty")
        return

    if len(df_clusters) == 0:
        print("   WARNING: No decision style data available")
        return

    # Check required columns exist
    required_cols = ["participant", "trial_num", "decision_style"]
    missing_cols = [col for col in required_cols if col not in df_clusters.columns]
    if missing_cols:
        print(f"   ERROR: Missing columns in clusters file: {missing_cols}")
        print(f"   Available columns: {list(df_clusters.columns)}")
        return

    df = pd.merge(
        df,
        df_clusters[["participant", "trial_num", "decision_style"]],
        on=["participant", "trial_num"],
        how="left",
    )

    print(f"   Total trials: {len(df)}")
    print(f"   With decision style: {df['decision_style'].notna().sum()}")

    # Filter to trials with decision style
    df = df[df["decision_style"].notna()].copy()

    # ANALYSIS 1: PARTICIPANT-LEVEL
    print("\n" + "=" * 100)
    print("ANALYSIS 1: PARTICIPANT-LEVEL PATTERNS")
    print("=" * 100)

    df_participants = analyze_participant_level_styles(df)

    print("\nParticipant-Level Summary:")
    print(df_participants.to_string(index=False))

    print(f"\n  Mean consistency: {df_participants['consistency'].mean():.1f}%")
    print(f"  Median consistency: {df_participants['consistency'].median():.1f}%")

    # Count how many are predominantly each style
    n_tracker = (df_participants["dominant_style"] == "tracker").sum()
    n_waiter = (df_participants["dominant_style"] == "waiter").sum()

    print(f"\n  Predominantly Tracker: {n_tracker} participants")
    print(f"  Predominantly Waiter: {n_waiter} participants")

    # ANALYSIS 2: CONDITION-SPECIFIC
    print("\n" + "=" * 100)
    print("ANALYSIS 2: CONDITION-SPECIFIC PATTERNS")
    print("=" * 100)

    df_conditions = analyze_condition_specific_styles(df)

    print("\nCondition-Specific Summary:")
    print(df_conditions.to_string(index=False))

    # ANALYSIS 3: TEMPORAL DYNAMICS
    print("\n" + "=" * 100)
    print("ANALYSIS 3: TEMPORAL DYNAMICS")
    print("=" * 100)

    df_temporal = analyze_temporal_dynamics(df)

    temporal_agg = (
        df_temporal.groupby("quartile")
        .agg({"tracker_pct": "mean", "waiter_pct": "mean"})
        .reset_index()
    )

    print("\nTemporal Summary (Averaged Across Participants):")
    print(temporal_agg.to_string(index=False))

    output_dir = PROJECT_ROOT / "validation/outputs/data"
    output_dir.mkdir(parents=True, exist_ok=True)

    df_participants.to_csv(
        output_dir / "decision_style_participant_level.csv", index=False
    )
    df_conditions.to_csv(output_dir / "decision_style_by_condition.csv", index=False)
    df_temporal.to_csv(output_dir / "decision_style_temporal.csv", index=False)

    print("\n" + "=" * 100)
    print("SAVED RESULTS")
    print("=" * 100)
    print(f"  {output_dir / 'decision_style_participant_level.csv'}")
    print(f"  {output_dir / 'decision_style_by_condition.csv'}")
    print(f"  {output_dir / 'decision_style_temporal.csv'}")

    # CREATE PLOTS
    print("\n" + "=" * 100)
    print("CREATING VISUALIZATIONS")
    print("=" * 100)

    plot_dir = PROJECT_ROOT / "figures/v5/mouse_metrics/decision_style"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("\n  Creating participant-level analysis plot...")
    plot_participant_level_analysis(
        df_participants, plot_dir / "participant_level_analysis.png"
    )

    if len(df_conditions) > 0:
        print("  Creating condition-specific analysis plot...")
        plot_condition_analysis(df_conditions, plot_dir / "style_by_condition.png")

    if len(df_temporal) > 0:
        print("  Creating temporal dynamics plot...")
        plot_temporal_analysis(df_temporal, plot_dir / "temporal_dynamics.png")

    print("\n" + "=" * 100)
    print("COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()
