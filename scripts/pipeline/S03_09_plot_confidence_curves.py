"""Plot confidence curves by subcondition with 50% inflection points.

Shows mean confidence across manipulation levels with participant-normalized
inflection point markers for each dimension.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


log.info("PLOT CONFIDENCE CURVES BY SUBCONDITION")

log.info("Loading data...")

behavioral_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
df = pd.read_csv(behavioral_data_path)
log.info(f"Loaded {len(df)} trials")

# Standardize column names
if "total_pdi_score" in df.columns:
    df["pdi_total"] = df["total_pdi_score"]
if "total_spq_score" in df.columns:
    df["spq_total"] = df["total_spq_score"]
if "total_caps_score" in df.columns:
    df["caps_total"] = df["total_caps_score"]

# Create scale groups if they don't exist
if "pdi_total" in df.columns and "pdi_group" not in df.columns:
    df["pdi_group"] = pd.cut(df["pdi_total"], bins=2, labels=["Low PDI", "High PDI"])
    log.info("Created PDI groups from pdi_total")

if "spq_total" in df.columns and "spq_group" not in df.columns:
    df["spq_group"] = pd.cut(df["spq_total"], bins=2, labels=["Low SPQ", "High SPQ"])
    log.info("Created SPQ groups from spq_total")

if "caps_total" in df.columns and "caps_group" not in df.columns:
    df["caps_group"] = pd.cut(
        df["caps_total"], bins=2, labels=["Low CAPS", "High CAPS"]
    )
    log.info("Created CAPS groups from caps_total")

# Check required columns
if "slider.response" not in df.columns or "subcondition" not in df.columns:
    log.error("Missing required columns")
    sys.exit(1)

log.info(
    f"Confidence range: {df['slider.response'].min():.2f} to {df['slider.response'].max():.2f}"
)
log.info(f"Unique subconditions: {sorted(df['subcondition'].unique())}")

output_dir = PROJECT_ROOT / "figures" / "v5" / "confidence_curves"
output_dir.mkdir(parents=True, exist_ok=True)
log.info("Output directory: %s", output_dir)


def normalize_confidence_by_participant(df_sub):
    """
    Normalize confidence to 0-100 scale per participant based on their min/max.
    """
    df_normalized = df_sub.copy()

    for participant in df_sub["participant"].unique():
        mask = df_normalized["participant"] == participant
        participant_data = df_normalized.loc[mask, "slider.response"]

        p_min = participant_data.min()
        p_max = participant_data.max()

        if p_max > p_min:
            df_normalized.loc[mask, "confidence_normalized"] = (
                100 * (participant_data - p_min) / (p_max - p_min)
            )
        else:
            # Participant used same confidence for all trials
            df_normalized.loc[mask, "confidence_normalized"] = 50.0

    return df_normalized


def find_inflection_points(x_vals, y_vals, threshold=50.0):
    """
    Find x-coordinates where the curve crosses the threshold (50%).

    Returns list of inflection x-values.
    """
    if len(x_vals) < 2 or len(y_vals) < 2:
        return []

    inflections = []

    # Check for crossings
    for i in range(len(y_vals) - 1):
        y1, y2 = y_vals[i], y_vals[i + 1]
        x1, x2 = x_vals[i], x_vals[i + 1]

        # Check if crosses threshold
        if (y1 < threshold <= y2) or (y1 > threshold >= y2):
            # Linear interpolation to find exact crossing point
            if y2 != y1:
                x_cross = x1 + (threshold - y1) * (x2 - x1) / (y2 - y1)
                inflections.append(x_cross)

    return inflections


def plot_confidence_curve(df, condition_col, condition_name, filename):
    """
    Plot confidence curve for a single condition dimension.

    Args:
        df: DataFrame with confidence data
        condition_col: Column name for the condition (e.g., 'egress', 'overlap')
        condition_name: Display name for the condition
        filename: Output filename
    """
    # Filter to trials with this condition (non-zero values)
    df_cond = df[df[condition_col].notna() & (df[condition_col] != 0)].copy()

    if len(df_cond) == 0:
        log.info("[SKIP] No data for %s", condition_name)
        return

    log.info("Processing %s:", condition_name)
    log.info(f"Trials: {len(df_cond)}")
    log.info(f"Unique values: {sorted(df_cond[condition_col].unique())}")

    # Normalize confidence by participant
    df_cond = normalize_confidence_by_participant(df_cond)

    # Get unique condition values (sorted)
    condition_values = sorted(df_cond[condition_col].unique())

    # Aggregate by condition value
    means = []
    sems = []
    normalized_means = []
    normalized_sems = []

    for val in condition_values:
        df_val = df_cond[df_cond[condition_col] == val]

        # Raw confidence
        means.append(df_val["slider.response"].mean())
        sems.append(df_val["slider.response"].sem())

        # Normalized confidence
        normalized_means.append(df_val["confidence_normalized"].mean())
        normalized_sems.append(df_val["confidence_normalized"].sem())

    means = np.array(means)
    sems = np.array(sems)
    normalized_means = np.array(normalized_means)
    normalized_sems = np.array(normalized_sems)
    condition_values = np.array(condition_values)

    # Find inflection points (where normalized confidence crosses 50%)
    inflection_points = find_inflection_points(
        condition_values, normalized_means, threshold=50.0
    )

    log.info("Inflection points (50% normalized confidence): %s", inflection_points)

    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Raw Confidence
    ax1.plot(
        condition_values,
        means,
        "o-",
        linewidth=2.5,
        markersize=8,
        color="#2E86AB",
        label="Mean Confidence",
    )
    ax1.fill_between(
        condition_values,
        means - sems,
        means + sems,
        alpha=0.3,
        color="#2E86AB",
        label="SEM",
    )

    ax1.set_xlabel(f"{condition_name} Value", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Confidence (Slider Response)", fontsize=13, fontweight="bold")
    ax1.set_title(
        f"Raw Confidence by {condition_name}", fontsize=14, fontweight="bold", pad=15
    )
    ax1.legend(fontsize=11, loc="best", framealpha=0.95)
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.tick_params(labelsize=11)

    # Plot 2: Normalized Confidence with Inflection Points
    ax2.plot(
        condition_values,
        normalized_means,
        "o-",
        linewidth=2.5,
        markersize=8,
        color="#A23B72",
        label="Mean Normalized Confidence",
    )
    ax2.fill_between(
        condition_values,
        normalized_means - normalized_sems,
        normalized_means + normalized_sems,
        alpha=0.3,
        color="#A23B72",
        label="SEM",
    )

    # Mark 50% threshold line
    ax2.axhline(
        y=50,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        alpha=0.6,
        label="50% Threshold",
    )

    # Mark inflection points
    for i, x_inflect in enumerate(inflection_points):
        # Interpolate y-value at inflection
        y_inflect = 50.0  # By definition

        ax2.plot(
            x_inflect,
            y_inflect,
            "r*",
            markersize=20,
            markeredgecolor="black",
            markeredgewidth=1.5,
            label="Inflection Point" if i == 0 else "",
        )
        ax2.axvline(x=x_inflect, color="red", linestyle=":", linewidth=1.5, alpha=0.5)

        # Annotate inflection point
        ax2.annotate(
            f"x = {x_inflect:.2f}",
            xy=(x_inflect, y_inflect),
            xytext=(10, -20),
            textcoords="offset points",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.7),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0", lw=1.5),
        )

    ax2.set_xlabel(f"{condition_name} Value", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Normalized Confidence (%)", fontsize=13, fontweight="bold")
    ax2.set_title(
        f"Normalized Confidence by {condition_name}\n(Per-Participant Scaling)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=10, loc="best", framealpha=0.95)
    ax2.grid(alpha=0.3, linestyle=":")
    ax2.tick_params(labelsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()

    log.info("[OK] Saved: %s", filename)

    return {
        "condition": condition_name,
        "condition_col": condition_col,
        "values": condition_values.tolist(),
        "raw_means": means.tolist(),
        "normalized_means": normalized_means.tolist(),
        "inflection_points": inflection_points,
    }


def plot_confidence_curve_by_group(
    df, condition_col, condition_name, group_col, group_name, filename
):
    """
    Plot confidence curves split by a grouping variable (e.g., PDI_group, SPQ_group).

    Args:
        df: DataFrame with confidence data
        condition_col: Column name for the condition (e.g., 'egress', 'overlap')
        condition_name: Display name for the condition
        group_col: Column name for grouping variable
        group_name: Display name for grouping variable
        filename: Output filename
    """
    # Filter to trials with this condition
    df_cond = df[df[condition_col].notna() & (df[condition_col] != 0)].copy()

    # Filter to trials with group data
    df_cond = df_cond[df_cond[group_col].notna()].copy()

    if len(df_cond) == 0:
        log.info("[SKIP] No data for %s x %s", condition_name, group_name)
        return

    log.info("Processing %s x %s:", condition_name, group_name)
    log.info(f"Trials: {len(df_cond)}")
    log.info(f"Groups: {sorted(df_cond[group_col].unique())}")

    # Normalize confidence by participant
    df_cond = normalize_confidence_by_participant(df_cond)

    # Get unique condition values and groups
    condition_values = sorted(df_cond[condition_col].unique())
    groups = sorted(df_cond[group_col].unique())

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E"]

    for i, group in enumerate(groups):
        df_group = df_cond[df_cond[group_col] == group]

        means = []
        sems = []
        normalized_means = []
        normalized_sems = []

        for val in condition_values:
            df_val = df_group[df_group[condition_col] == val]

            if len(df_val) > 0:
                means.append(df_val["slider.response"].mean())
                sems.append(df_val["slider.response"].sem())
                normalized_means.append(df_val["confidence_normalized"].mean())
                normalized_sems.append(df_val["confidence_normalized"].sem())
            else:
                means.append(np.nan)
                sems.append(np.nan)
                normalized_means.append(np.nan)
                normalized_sems.append(np.nan)

        means = np.array(means)
        sems = np.array(sems)
        normalized_means = np.array(normalized_means)
        normalized_sems = np.array(normalized_sems)
        condition_values_arr = np.array(condition_values)

        # Remove NaN values
        valid = ~np.isnan(means)
        if not valid.any():
            continue

        color = colors[i % len(colors)]

        # Plot 1: Raw Confidence
        ax1.plot(
            condition_values_arr[valid],
            means[valid],
            "o-",
            linewidth=2.5,
            markersize=8,
            color=color,
            label=f"{group}",
        )
        ax1.fill_between(
            condition_values_arr[valid],
            means[valid] - sems[valid],
            means[valid] + sems[valid],
            alpha=0.2,
            color=color,
        )

        # Plot 2: Normalized Confidence
        ax2.plot(
            condition_values_arr[valid],
            normalized_means[valid],
            "o-",
            linewidth=2.5,
            markersize=8,
            color=color,
            label=f"{group}",
        )
        ax2.fill_between(
            condition_values_arr[valid],
            normalized_means[valid] - normalized_sems[valid],
            normalized_means[valid] + normalized_sems[valid],
            alpha=0.2,
            color=color,
        )

        # Find inflection points
        inflections = find_inflection_points(
            condition_values_arr[valid], normalized_means[valid], threshold=50.0
        )

        # Mark inflection points on plot 2
        for x_inflect in inflections:
            ax2.plot(
                x_inflect,
                50.0,
                "*",
                markersize=15,
                color=color,
                markeredgecolor="black",
                markeredgewidth=1,
            )

    # Format plot 1
    ax1.set_xlabel(f"{condition_name} Value", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Confidence (Slider Response)", fontsize=13, fontweight="bold")
    ax1.set_title(
        f"Raw Confidence by {condition_name}\nSplit by {group_name}",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax1.legend(fontsize=11, loc="best", framealpha=0.95)
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.tick_params(labelsize=11)

    # Format plot 2
    ax2.axhline(y=50, color="gray", linestyle="--", linewidth=1.5, alpha=0.6)
    ax2.set_xlabel(f"{condition_name} Value", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Normalized Confidence (%)", fontsize=13, fontweight="bold")
    ax2.set_title(
        f"Normalized Confidence by {condition_name}\nSplit by {group_name}",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=11, loc="best", framealpha=0.95)
    ax2.grid(alpha=0.3, linestyle=":")
    ax2.tick_params(labelsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()

    log.info("[OK] Saved: %s", filename)


log.info("GENERATING CONFIDENCE CURVES")

results = []

# 1. Egress
if "egress" in df.columns:
    log.info("1. Egress Condition")
    result = plot_confidence_curve(
        df, "egress", "Egress Angle", "01_confidence_curve_egress.png"
    )
    if result:
        results.append(result)

# 2. Overlap
if "overlap" in df.columns:
    log.info("2. Overlap Condition")
    result = plot_confidence_curve(
        df, "overlap", "Overlap", "02_confidence_curve_overlap.png"
    )
    if result:
        results.append(result)

# 3. Temporal
if "temporal" in df.columns:
    log.info("3. Temporal Condition")
    result = plot_confidence_curve(
        df, "temporal", "Temporal Offset", "03_confidence_curve_temporal.png"
    )
    if result:
        results.append(result)

# 4. Mass
if "mass" in df.columns:
    log.info("4. Mass Condition")
    result = plot_confidence_curve(df, "mass", "Mass", "04_confidence_curve_mass.png")
    if result:
        results.append(result)

# 5. Size
if "size" in df.columns:
    log.info("5. Size Condition")
    result = plot_confidence_curve(df, "size", "Size", "05_confidence_curve_size.png")
    if result:
        results.append(result)

log.info("GENERATING CONFIDENCE CURVES BY SCALE GROUPS")

# Define conditions to plot
conditions = [
    ("egress", "Egress Angle"),
    ("overlap", "Overlap"),
    ("temporal", "Temporal Offset"),
    ("mass", "Mass"),
    ("size", "Size"),
]

# Define scale groups
scale_groups = []

if "PDI_group" in df.columns and df["PDI_group"].notna().any():
    scale_groups.append(("PDI_group", "PDI"))
    log.info(f"PDI groups: {df['PDI_group'].value_counts().to_dict()}")

if "SPQ_group" in df.columns and df["SPQ_group"].notna().any():
    scale_groups.append(("SPQ_group", "SPQ"))
    log.info(f"SPQ groups: {df['SPQ_group'].value_counts().to_dict()}")

if "CAPS_group" in df.columns and df["CAPS_group"].notna().any():
    scale_groups.append(("CAPS_group", "CAPS"))
    log.info(f"CAPS groups: {df['CAPS_group'].value_counts().to_dict()}")

log.info(f"Found {len(scale_groups)} scale grouping variables")

# Generate plots for each combination
plot_counter = 6  # Start after the 5 main condition plots

for condition_col, condition_name in conditions:
    if condition_col not in df.columns:
        continue

    for group_col, group_name in scale_groups:
        filename = (
            f"{plot_counter:02d}_confidence_curve_{condition_col}_by_{group_col}.png"
        )
        plot_confidence_curve_by_group(
            df, condition_col, condition_name, group_col, group_name, filename
        )
        plot_counter += 1

log.info("SUMMARY")

for result in results:
    log.info(f"{result['condition']}:")
    log.info(f"Values: {result['values']}")
    log.info(f"Inflection points (50% normalized): {result['inflection_points']}")
    if len(result["inflection_points"]) == 0:
        log.info("Note: No 50% crossings found (curve may not span 50% threshold)")

log.info(f"[COMPLETE] Generated {len(results)} confidence curve plots")

log.info("GENERATING SUMMARY PLOTS: ALL SUBCONDITIONS BY SCALE")


def plot_all_subconditions_by_scale(df, scale_col, scale_name, group_col, filename):
    """
    Plot confidence across all subconditions, split by scale groups.

    One panel per scale group, showing all manipulation dimensions as separate lines.
    """
    if scale_col not in df.columns or group_col not in df.columns:
        log.info("[SKIP] Missing columns: %s or %s", scale_col, group_col)
        return

    # Filter to valid scale groups
    df_scale = df[df[group_col].notna()].copy()

    if len(df_scale) == 0:
        log.info("[SKIP] No data for %s", scale_name)
        return

    log.info("%s:", scale_name)
    log.info(f"Total trials: {len(df_scale)}")
    log.info(f"Groups: {sorted(df_scale[group_col].unique())}")

    # Normalize confidence by participant
    df_scale = normalize_confidence_by_participant(df_scale)

    # Get unique groups
    groups = sorted(df_scale[group_col].unique())

    # Create figure with subplots for each group
    fig, axes = plt.subplots(1, len(groups), figsize=(8 * len(groups), 6), sharey=True)
    if len(groups) == 1:
        axes = [axes]

    # Define manipulation columns and labels
    manipulations = [
        ("egress", "Egress Angle", "o-", "#2E86AB"),
        ("overlap", "Overlap", "s-", "#A23B72"),
        ("temporal", "Temporal", "^-", "#F18F01"),
        ("mass", "Mass", "d-", "#C73E1D"),
        ("size", "Size", "v-", "#6A994E"),
    ]

    for ax, group in zip(axes, groups):
        # Filter to this group
        df_group = df_scale[df_scale[group_col] == group]

        # Plot each manipulation dimension
        for manip_col, manip_label, marker, color in manipulations:
            if manip_col not in df.columns:
                continue

            # Filter to non-zero values for this manipulation
            df_manip = df_group[
                df_group[manip_col].notna() & (df_group[manip_col] != 0)
            ].copy()

            if len(df_manip) == 0:
                continue

            # Get unique values (sorted)
            manip_values = sorted(df_manip[manip_col].unique())

            # Aggregate by value
            means = []
            sems = []

            for val in manip_values:
                df_val = df_manip[df_manip[manip_col] == val]
                means.append(df_val["confidence_normalized"].mean())
                sems.append(df_val["confidence_normalized"].sem())

            means = np.array(means)
            sems = np.array(sems)

            # Plot with normalized x-axis (0 to 1 scale for each manipulation)
            x_norm = np.linspace(0, 1, len(manip_values))

            ax.plot(
                x_norm,
                means,
                marker,
                linewidth=2.5,
                markersize=8,
                color=color,
                label=manip_label,
                alpha=0.8,
            )
            ax.fill_between(x_norm, means - sems, means + sems, alpha=0.2, color=color)

        # Mark 50% threshold
        ax.axhline(
            y=50,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            alpha=0.6,
            label="50% Threshold",
        )

        ax.set_xlabel(
            "Normalized Manipulation Level\n(0 = min, 1 = max)",
            fontsize=12,
            fontweight="bold",
        )
        if ax == axes[0]:
            ax.set_ylabel("Normalized Confidence (%)", fontsize=12, fontweight="bold")
        ax.set_title(
            f"{scale_name}: {group}\n(n = {len(df_group[df_group['participant'].notna()].participant.unique())} participants)",
            fontsize=13,
            fontweight="bold",
            pad=15,
        )
        ax.set_ylim(-5, 105)
        ax.legend(fontsize=9, loc="best", framealpha=0.95, ncol=1)
        ax.grid(alpha=0.3, linestyle=":")
        ax.tick_params(labelsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()

    log.info("[OK] Saved: %s", filename)


# Generate summary plots for each scale
if "pdi_group" in df.columns:
    plot_all_subconditions_by_scale(
        df, "pdi_total", "PDI", "pdi_group", "10_summary_all_subconditions_by_pdi.png"
    )

if "spq_group" in df.columns:
    plot_all_subconditions_by_scale(
        df, "spq_total", "SPQ", "spq_group", "11_summary_all_subconditions_by_spq.png"
    )

if "caps_group" in df.columns:
    plot_all_subconditions_by_scale(
        df,
        "caps_total",
        "CAPS",
        "caps_group",
        "12_summary_all_subconditions_by_caps.png",
    )

# Decision Style
if "decision_style" in df.columns:
    plot_all_subconditions_by_scale(
        df,
        "decision_style",
        "Decision Style",
        "decision_style",
        "14_summary_all_subconditions_by_decision_style.png",
    )

log.info("[COMPLETE] All plots saved to %s", output_dir)
