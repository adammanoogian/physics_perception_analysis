"""
Generate Scale Regression Plots V2
===================================

Generates regression plots for psychometric scales vs performance metrics.
Includes:
- Overall regressions (all conditions pooled)
- By-condition regressions (grid of subplots)
- Deviating vs Non-Deviating regressions (using is_deviating column):
  - "Deviating" (is_deviating=True): egress, egress+overlap, egress+temporal, mass, size, mass+size
  - "Non-Deviating" (is_deviating=False): temporal, overlap, baseline
- Side-by-side panel comparing deviating vs non-deviating

Scales: CAPS, PDI, SPQ, HQ (composite)
Metrics: error_raw, error_zscore, reaction_time_zscore, confidence

Output structure:
- figures/v5/regressions/{scale}/{scale}_{metric}_overall.png
- figures/v5/regressions/{scale}/{scale}_{metric}_by_condition.png
- figures/v5/regressions/{scale}/{scale}_{metric}_deviating.png
- figures/v5/regressions/{scale}/{scale}_{metric}_non_deviating.png
- figures/v5/regressions/{scale}/{scale}_{metric}_by_is_deviating.png

Note: This script is NOT included in the automated pipeline due to potential
data sufficiency issues in some condition/scale combinations.
Run manually with: python scripts/pipeline/_manual/02_scale_regressions.py

Author: AM
Created: 2025-01-30
Updated: 2025-12-03 - Use is_deviating column instead of hardcoded condition lists
Updated: 2026-01-12 - Added safe_linregress wrapper for insufficient data handling
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Use non-interactive backend to avoid Qt issues
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)


def safe_linregress(x, y, min_points=3):
    """
    Safe wrapper around scipy.stats.linregress that handles insufficient data.

    Args:
        x: Independent variable array
        y: Dependent variable array
        min_points: Minimum number of points required for regression (default 3)

    Returns
    -------
        LinregressResult or None if insufficient data
    """
    if len(x) < min_points or len(y) < min_points:
        return None
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    try:
        return stats.linregress(x, y)
    except (ValueError, np.linalg.LinAlgError) as e:
        print(f"  WARNING: Regression failed: {e}")
        return None


from analysis_utils import create_hq_group_column

print("=" * 80)
print("GENERATE SCALE REGRESSION PLOTS V2")
print("=" * 80)
print()

# CONFIGURATION

V5_DATA_DIR = PROJECT_ROOT / "data/human_v5"
OUTPUT_DIR = PROJECT_ROOT / "figures/v5/regressions"  # Legacy, kept for summary CSV
BY_SUBCOND_DIR = PROJECT_ROOT / "figures/v5/by_subcondition"

# Metric folder name mapping (to match existing by_subcondition structure)
METRIC_FOLDER_MAP = {
    "error_raw_directional": "error_raw",
    "error_raw_directional_zscore": "error_zscore",
    "slider_response": "confidence",
    "reaction_time_zscore": "reaction_time_zscore",
}

# Condition groupings (legacy - now using is_deviating column)
# CONDITION_GROUPS kept for backward compatibility but is_deviating is preferred
CONDITION_GROUPS = {
    "deviating": {
        "label": "Deviating",
        "is_deviating": True,
        "description": "Trials where physics-aligned and physics-violating endpoints differ",
    },
    "non_deviating": {
        "label": "Non-Deviating",
        "is_deviating": False,
        "description": "Trials where endpoints are aligned (temporal/overlap/no_manipulation only)",
    },
}

ALL_CONDITIONS = [
    "no_manipulation",
    "control_start",
    "control_end",
    "egress",
    "overlap",
    "temporal",
    "mass",
    "size",
    "mass+size",
    "egress+overlap",
    "egress+temporal",
]

# NEW CONDITION DEFINITIONS

# Speed factor levels (animation speed)
SPEED_LEVELS = [1.25, 1.77, 2.25]  # slow, medium, fast
SPEED_LABELS = {1.25: "Slow (1.25x)", 1.77: "Medium (1.77x)", 2.25: "Fast (2.25x)"}

# Extended speed levels including slow_trials (path-based) as a 4th category
SPEED_CATEGORY_LEVELS = ["1.25", "1.77", "2.25", "slow_rt"]
SPEED_CATEGORY_LABELS = {
    "1.25": "Slow Anim (1.25x)",
    "1.77": "Med Anim (1.77x)",
    "2.25": "Fast Anim (2.25x)",
    "slow_rt": "Slow Trials (end)",
}
SPEED_CATEGORY_COLORS = {
    "1.25": "#4CAF50",  # Green
    "1.77": "#2196F3",  # Blue
    "2.25": "#FF9800",  # Orange
    "slow_rt": "#9C27B0",  # Purple
}

# Note: Slow trials are defined by path_number (74-80), not RT percentile
# These are the last 7 trials in the experiment with slower animations

# Control trials condition group name
CONTROL_CONDITION_GROUP = "control_natural_physics_start"

# Scales configuration with numbering for file prefixes
# Column names match hallucinatory_quotient_scores.csv
SCALES = {
    "caps": {
        "col": "CAPS_Endorsement",
        "label": "CAPS Endorsement Score",
        "color": "#2ecc71",  # Green
        "prefix": "reg_01",
    },
    "pdi": {
        "col": "PDI_Endorsement",
        "label": "PDI Endorsement Score",
        "color": "#e74c3c",  # Red
        "prefix": "reg_02",
    },
    "spq": {
        "col": "SPQ_CognitivePerceptual",  # Use cognitive-perceptual subscale as most relevant
        "label": "SPQ Cognitive-Perceptual Score",
        "color": "#9b59b6",  # Purple
        "prefix": "reg_03",
    },
    "hq": {
        "col": "combined_scales_z",
        "label": "HQ Composite Score (z-scored)",
        "color": "#3498db",  # Blue
        "prefix": "reg_04",
    },
}

# Metrics configuration
# For directional error metrics, non-deviating trials should use absolute error
# since there's no meaningful "direction" when endpoints coincide
METRICS = {
    "error_raw_directional": {
        "label": "Raw Directional Error",
        "col": "error_raw_directional",
        "non_deviating_col": "abs_error_raw_directional",  # Use absolute for non-deviating
        "non_deviating_label": "Absolute Error",
    },
    "error_raw_directional_zscore": {
        "label": "Z-Scored Error",
        "col": "error_raw_directional_zscore",
        "non_deviating_col": None,  # No absolute z-score available, skip or compute
        "non_deviating_label": None,
    },
    "slider_response": {
        "label": "Confidence Rating",
        "col": "slider.response",
        "non_deviating_col": None,  # Same metric for both
        "non_deviating_label": None,
    },
    "reaction_time_zscore": {
        "label": "Reaction Time (z-scored)",
        # NOTE: Use reaction_time_zscore (physics prediction time)
        # NOT slider.rt_zscore (confidence rating time)
        "col": "reaction_time_zscore",
        "non_deviating_col": None,  # Same metric for both
        "non_deviating_label": None,
    },
}

# HQ Colors for scatter plots
HQ_COLORS = {
    "Low HQ": "#5B9BD5",  # Blue
    "High HQ": "#CD5C5C",  # Indian red/salmon
}


# HELPER FUNCTIONS


def compute_combined_scales_z(df):
    """Compute combined_scales_z: Z-scored average of PDI, CAPS, SPQ endorsement scores."""
    # Try multiple column name formats
    scale_cols_options = [
        # Original format
        ["caps_yesno_score", "pdi_yesno_score", "spq_total_score"],
        # HQ file format (endorsement = yes/no count)
        [
            "CAPS_Endorsement",
            "PDI_Endorsement",
            "SPQ_Paranoid",
        ],  # SPQ_Paranoid as proxy for total
    ]

    available_cols = None
    for cols in scale_cols_options:
        available = [col for col in cols if col in df.columns]
        if len(available) >= 2:  # Need at least 2 scales
            available_cols = available
            break

    if not available_cols:
        print("  WARNING: No scale columns found for combined_scales_z")
        print(
            f"  Available columns: {[c for c in df.columns if 'PDI' in c or 'CAPS' in c or 'SPQ' in c]}"
        )
        # Create a placeholder using HQ_composite if available
        if "HQ_composite" in df.columns:
            df["combined_scales_z"] = df["HQ_composite"]
            print("  Using HQ_composite as combined_scales_z")
        return df

    # Get participant-level scale scores
    df_participant = df.groupby("participant")[available_cols].first().reset_index()

    # Z-score each scale
    for col in available_cols:
        col_mean = df_participant[col].mean()
        col_std = df_participant[col].std()
        if col_std > 0:
            df_participant[col + "_z"] = (df_participant[col] - col_mean) / col_std
        else:
            df_participant[col + "_z"] = 0

    # Average z-scores
    z_cols = [col + "_z" for col in available_cols]
    df_participant["combined_scales_z"] = df_participant[z_cols].mean(axis=1)

    # Merge back to trial-level data
    if "combined_scales_z" in df.columns:
        df = df.drop(columns=["combined_scales_z"])
    df = df.merge(
        df_participant[["participant", "combined_scales_z"]],
        on="participant",
        how="left",
    )

    return df


def compute_slow_trial_flag(df):
    """
    Compute slow trial flag based on path_number (experiment design).

    Slow trials are the last 7 trials (paths 74-80) which were presented
    at the end of the experiment with slower animation speed.

    Note: This uses the path_number-based definition from analysis_utils,
    NOT reaction time percentile.

    Returns
    -------
        DataFrame with 'is_slow_trial' column
    """
    # Import from analysis_utils for consistency
    from scripts.utils.analysis_utils import SLOW_TRIAL_PATH_NUMBERS

    if "path_number" not in df.columns:
        print("  WARNING: path_number not found, cannot compute slow trial flag")
        df["is_slow_trial"] = False
        return df

    df["is_slow_trial"] = df["path_number"].isin(SLOW_TRIAL_PATH_NUMBERS)

    n_slow = df["is_slow_trial"].sum()
    n_total = len(df)
    print(
        f"  Slow trials (paths {SLOW_TRIAL_PATH_NUMBERS}): {n_slow} / {n_total} ({100 * n_slow / n_total:.1f}%)"
    )

    return df


def compute_control_pre_post(df):
    """Compute control pre vs post flag based on trial position.

    Control trials (condition_group == 'control_natural_physics_start') are split
    into 'pre' (first half of experiment) and 'post' (second half).

    Returns
    -------
        DataFrame with 'control_position' column ('pre', 'post', or NaN)
    """
    if "condition_group" not in df.columns:
        print("  WARNING: condition_group not found, cannot compute control pre/post")
        df["control_position"] = np.nan
        return df

    # Identify control trials
    df["is_control"] = df["condition_group"] == CONTROL_CONDITION_GROUP

    # Get trial index per participant (to determine first vs second half)
    def assign_control_position(group):
        # Sort by trial order (assuming trials are in order within participant)
        group = group.sort_index()
        n_trials = len(group)
        midpoint = n_trials // 2

        # Create position column
        group["control_position"] = np.nan
        control_mask = group["is_control"]

        # Assign pre/post based on trial index within participant
        trial_idx = np.arange(len(group))
        group.loc[control_mask & (trial_idx < midpoint), "control_position"] = "pre"
        group.loc[control_mask & (trial_idx >= midpoint), "control_position"] = "post"

        return group

    df = df.groupby("participant", group_keys=False).apply(assign_control_position)

    n_pre = (df["control_position"] == "pre").sum()
    n_post = (df["control_position"] == "post").sum()
    print(f"  Control trials: {n_pre} pre, {n_post} post")

    return df


def compute_rt_zscore(df):
    """Compute z-scored reaction time per participant.

    NOTE: Uses reaction_time (physics prediction time: start click -> catch click)
    NOT slider.rt (confidence rating time: how long to move the slider)
    """
    # Prefer reaction_time (physics prediction time) over slider.rt (confidence rating)
    rt_col = "reaction_time" if "reaction_time" in df.columns else "slider.rt"

    if rt_col not in df.columns:
        return df

    if "reaction_time_zscore" in df.columns:
        return df

    # Z-score RT within each participant
    def zscore_group(group):
        rt = group[rt_col]
        if rt.std() > 0:
            group["reaction_time_zscore"] = (rt - rt.mean()) / rt.std()
        else:
            group["reaction_time_zscore"] = 0
        return group

    df = df.groupby("participant", group_keys=False).apply(zscore_group)
    return df


def compute_speed_category(df):
    """
    Create speed_category column combining speed_factor with slow_trials.

    Categories:
    - '1.25': Trials with animation speed 1.25x (not slow trial)
    - '1.77': Trials with animation speed 1.77x (not slow trial)
    - '2.25': Trials with animation speed 2.25x (not slow trial)
    - 'slow_rt': Slow trials (paths 74-80, last 7 trials in experiment)

    Note: 'slow_rt' is based on experiment design (path_number), not reaction time.
    """
    if "speed_factor" not in df.columns:
        print("  WARNING: speed_factor not found, cannot compute speed_category")
        df["speed_category"] = np.nan
        return df

    if "is_slow_trial" not in df.columns:
        print("  WARNING: is_slow_trial not found, computing it first")
        df = compute_slow_trial_flag(df)

    # Create speed_category: slow_rt overrides animation speed
    df["speed_category"] = df.apply(
        lambda row: "slow_rt" if row["is_slow_trial"] else str(row["speed_factor"]),
        axis=1,
    )

    cat_counts = df["speed_category"].value_counts().to_dict()
    print(f"  Speed categories: {cat_counts}")
    return df


def plot_regression(ax, x, y, color="#3498db", show_hq_colors=False, hq_groups=None):
    """Plot scatter with regression line."""
    # Remove NaN
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean = x[mask]
    y_clean = y[mask]

    if len(x_clean) < 3:
        ax.text(
            0.5,
            0.5,
            "Insufficient data\n(< 3 participants)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
        )
        return None

    # Scatter plot
    if show_hq_colors and hq_groups is not None:
        hq_clean = hq_groups[mask]
        for hq_group in ["Low HQ", "High HQ"]:
            hq_mask = hq_clean == hq_group
            if hq_mask.sum() > 0:
                ax.scatter(
                    x_clean[hq_mask],
                    y_clean[hq_mask],
                    c=HQ_COLORS.get(hq_group, color),
                    alpha=0.7,
                    s=80,
                    edgecolor="black",
                    linewidth=0.3,
                    label=hq_group,
                )
    else:
        ax.scatter(
            x_clean, y_clean, c=color, alpha=0.7, s=80, edgecolor="black", linewidth=0.3
        )

    # Regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)
    x_line = np.array([x_clean.min(), x_clean.max()])
    y_line = slope * x_line + intercept

    # Line color
    line_color = "red" if not show_hq_colors else "blue"
    ax.plot(x_line, y_line, color=line_color, linewidth=2, alpha=0.8)

    # Annotation
    sig = ""
    if p_value < 0.001:
        sig = "***"
    elif p_value < 0.01:
        sig = "**"
    elif p_value < 0.05:
        sig = "*"

    ax.annotate(
        f"R={r_value:.3f}, p={p_value:.3f}{sig}",
        xy=(0.95, 0.95),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        color=line_color,
    )

    return {"r": r_value, "p": p_value, "slope": slope, "n": len(x_clean)}


def plot_overall_regression(
    df, scale_key, scale_info, metric_key, metric_info, output_dir
):
    """Plot overall regression (all conditions pooled)."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if scale_col not in df.columns or metric_col not in df.columns:
        return None

    # Aggregate by participant (mean across all trials)
    agg_dict = {scale_col: "first", metric_col: "mean"}
    if "HQ_group" in df.columns:
        agg_dict["HQ_group"] = "first"

    df_agg = df.groupby("participant").agg(agg_dict).reset_index()
    df_agg = df_agg.dropna(subset=[scale_col, metric_col])

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot with HQ colors for HQ scale
    show_hq = scale_key == "hq" and "HQ_group" in df_agg.columns
    hq_groups = df_agg["HQ_group"].values if show_hq else None

    result = plot_regression(
        ax,
        df_agg[scale_col].values,
        df_agg[metric_col].values,
        color=scale_info["color"],
        show_hq_colors=show_hq,
        hq_groups=hq_groups,
    )

    if show_hq:
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        ax.legend(loc="upper left", fontsize=9)

    ax.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")

    title = f"{scale_key.upper()}: Overall {metric_info['label']}"
    if scale_key == "hq":
        title = f"Hallucinatory Quotient: {metric_info['label']}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.grid(alpha=0.3)
    plt.tight_layout()

    # Save
    output_path = output_dir / f"{scale_key}_{metric_key}_overall.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return result


def plot_by_condition_regression(
    df, scale_key, scale_info, metric_key, metric_info, output_dir
):
    """Plot regression grid by condition."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if scale_col not in df.columns or metric_col not in df.columns:
        return None

    # Get conditions present in data
    conditions = [c for c in ALL_CONDITIONS if c in df["subcondition"].unique()]

    # Calculate grid size
    n_conditions = len(conditions)
    n_cols = 3
    n_rows = (n_conditions + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten() if n_conditions > 1 else [axes]

    results = []

    for idx, condition in enumerate(conditions):
        ax = axes[idx]

        # Filter to condition
        df_cond = df[df["subcondition"] == condition].copy()

        if len(df_cond) == 0:
            ax.text(
                0.5,
                0.5,
                f"{condition}\n(No data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(condition, fontsize=11, fontweight="bold")
            continue

        # Aggregate by participant
        df_agg = (
            df_cond.groupby("participant")
            .agg({scale_col: "first", metric_col: "mean"})
            .reset_index()
        )
        df_agg = df_agg.dropna(subset=[scale_col, metric_col])

        result = plot_regression(
            ax,
            df_agg[scale_col].values,
            df_agg[metric_col].values,
            color=scale_info["color"],
        )

        if result:
            result["condition"] = condition
            results.append(result)

        ax.set_title(condition, fontsize=11, fontweight="bold")
        ax.set_xlabel(scale_info["label"], fontsize=9)
        ax.set_ylabel(metric_info["label"], fontsize=9)
        ax.grid(alpha=0.3)

    # Hide empty subplots
    for idx in range(len(conditions), len(axes)):
        axes[idx].set_visible(False)

    title = f"{scale_key.upper()}: {metric_info['label']} by Condition"
    if scale_key == "hq":
        title = f"HQ: {metric_info['label']} by Condition"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    # Save
    output_path = output_dir / f"{scale_key}_{metric_key}_by_condition.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return results


def plot_condition_group_regression(
    df,
    scale_key,
    scale_info,
    metric_key,
    metric_info,
    group_key,
    group_info,
    output_dir,
):
    """Plot regression for a condition group using is_deviating column."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if scale_col not in df.columns or metric_col not in df.columns:
        return None

    # Filter using is_deviating column
    if "is_deviating" not in df.columns:
        print(f"    WARNING: is_deviating column not found, skipping {group_key}")
        return None

    is_deviating_val = group_info["is_deviating"]
    df_group = df[df["is_deviating"] == is_deviating_val].copy()

    # Get conditions included for documentation
    conditions = df_group["subcondition"].unique().tolist()

    if len(df_group) == 0:
        return None

    # Aggregate by participant (mean across all trials in group)
    agg_dict = {scale_col: "first", metric_col: "mean"}
    if "HQ_group" in df_group.columns:
        agg_dict["HQ_group"] = "first"

    df_agg = df_group.groupby("participant").agg(agg_dict).reset_index()
    df_agg = df_agg.dropna(subset=[scale_col, metric_col])

    if len(df_agg) < 3:
        return None

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot with HQ colors for HQ scale
    show_hq = scale_key == "hq" and "HQ_group" in df_agg.columns
    hq_groups = df_agg["HQ_group"].values if show_hq else None

    result = plot_regression(
        ax,
        df_agg[scale_col].values,
        df_agg[metric_col].values,
        color=scale_info["color"],
        show_hq_colors=show_hq,
        hq_groups=hq_groups,
    )

    if show_hq:
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.4, linewidth=1)
        ax.legend(loc="upper left", fontsize=9)

    ax.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")

    # Title with condition list
    cond_str = ", ".join(sorted(conditions))
    title = f"{scale_key.upper()}: {metric_info['label']}\n{group_info['label']} ({cond_str})"
    if scale_key == "hq":
        title = f"HQ: {metric_info['label']}\n{group_info['label']} ({cond_str})"
    ax.set_title(title, fontsize=12, fontweight="bold")

    ax.grid(alpha=0.3)
    plt.tight_layout()

    # Save
    output_path = output_dir / f"{scale_key}_{metric_key}_{group_key}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    if result:
        result["group"] = group_key
        result["conditions"] = conditions
        result["is_deviating"] = is_deviating_val

    return result


def plot_deviating_sidebyside_regression(
    df, scale_key, scale_info, metric_key, metric_info, output_dir
):
    """Plot side-by-side regression comparing deviating vs non-deviating trials.

    For directional error metrics, non-deviating trials use absolute error since
    there's no meaningful direction when endpoints coincide.
    """
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    # Get alternative metric for non-deviating trials (if specified)
    non_deviating_col = metric_info.get("non_deviating_col")
    non_deviating_label = metric_info.get("non_deviating_label")

    if scale_col not in df.columns or metric_col not in df.columns:
        return None

    if "is_deviating" not in df.columns:
        print("    WARNING: is_deviating column not found, skipping side-by-side")
        return None

    # Create figure with side-by-side panels
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    results = []

    for idx, (is_dev, label) in enumerate(
        [(True, "Deviating"), (False, "Non-Deviating")]
    ):
        ax = axes[idx]

        # Filter by is_deviating
        df_group = df[df["is_deviating"] == is_dev].copy()
        conditions = sorted(df_group["subcondition"].unique().tolist())
        n_trials = len(df_group)

        if len(df_group) == 0:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(No data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            continue

        # Determine which metric column and label to use
        if not is_dev and non_deviating_col and non_deviating_col in df_group.columns:
            # Use alternative metric for non-deviating trials
            current_metric_col = non_deviating_col
            current_metric_label = non_deviating_label or metric_info["label"]
        else:
            current_metric_col = metric_col
            current_metric_label = metric_info["label"]

        # Aggregate by participant
        agg_dict = {scale_col: "first", current_metric_col: "mean"}
        if "HQ_group" in df_group.columns:
            agg_dict["HQ_group"] = "first"

        df_agg = df_group.groupby("participant").agg(agg_dict).reset_index()
        df_agg = df_agg.dropna(subset=[scale_col, current_metric_col])
        n_participants = len(df_agg)

        if len(df_agg) < 3:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(< 3 participants)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            continue

        # Plot with HQ colors for HQ scale
        show_hq = scale_key == "hq" and "HQ_group" in df_agg.columns
        hq_groups = df_agg["HQ_group"].values if show_hq else None

        result = plot_regression(
            ax,
            df_agg[scale_col].values,
            df_agg[current_metric_col].values,
            color=scale_info["color"],
            show_hq_colors=show_hq,
            hq_groups=hq_groups,
        )

        if show_hq:
            ax.axvline(x=0, color="gray", linestyle="--", alpha=0.4, linewidth=1)
            ax.legend(loc="upper left", fontsize=9)

        ax.set_xlabel(scale_info["label"], fontsize=11, fontweight="bold")
        ax.set_ylabel(current_metric_label, fontsize=11, fontweight="bold")

        # Title with conditions included
        cond_str = ", ".join(conditions)
        ax.set_title(
            f"{label}\n({cond_str})\nn={n_participants} participants, {n_trials} trials",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)

        if result:
            result["panel"] = label
            result["is_deviating"] = is_dev
            result["conditions"] = conditions
            result["n_trials"] = n_trials
            result["metric_used"] = current_metric_col
            results.append(result)

    # Main title - note if different metrics used
    if non_deviating_col and non_deviating_col in df.columns:
        title = f"{scale_key.upper()}: Error by Trial Type\n(Directional for Deviating, Absolute for Non-Deviating)"
    else:
        title = (
            f"{scale_key.upper()}: {metric_info['label']} by Trial Type (is_deviating)"
        )
    if scale_key == "hq":
        if non_deviating_col and non_deviating_col in df.columns:
            title = "HQ: Error by Trial Type\n(Directional for Deviating, Absolute for Non-Deviating)"
        else:
            title = f"HQ: {metric_info['label']} by Trial Type (is_deviating)"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    # Save
    output_path = output_dir / f"{scale_key}_{metric_key}_by_is_deviating.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return results


def plot_multilevel_regression(
    df, scale_key, scale_info, metric_key, metric_info, output_dir
):
    """Plot regressions with separate lines for each subcondition level.

    Creates a grid of plots, one for each deviating subcondition, where each
    manipulation level gets its own regression line and color.
    """
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if scale_col not in df.columns or metric_col not in df.columns:
        return None

    # Define subconditions and their manipulation columns
    SUBCOND_MANIP = {
        "egress": ("egress", [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0]),
        "egress+overlap": ("egress", [-15.0, 15.0]),
        "egress+temporal": ("egress", [-15.0, 15.0]),
        "mass+size": ("mass", [0.6, 1.0, 1.4]),  # Primary manipulation
    }

    # Filter to deviating trials only
    df_dev = df[df["is_deviating"] == True].copy()

    # Get subconditions present in data
    subconds = [s for s in SUBCOND_MANIP.keys() if s in df_dev["subcondition"].unique()]

    if not subconds:
        return None

    # Create figure grid
    n_cols = 2
    n_rows = (len(subconds) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    if len(subconds) == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    all_results = []

    for idx, subcond in enumerate(subconds):
        ax = axes[idx]
        manip_col, levels = SUBCOND_MANIP[subcond]

        # Filter to this subcondition
        df_sub = df_dev[df_dev["subcondition"] == subcond].copy()

        if len(df_sub) == 0:
            ax.text(
                0.5,
                0.5,
                f"{subcond}\n(No data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(subcond, fontsize=12, fontweight="bold")
            continue

        # Get actual levels present
        actual_levels = sorted([l for l in levels if l in df_sub[manip_col].unique()])

        if not actual_levels:
            ax.text(
                0.5,
                0.5,
                f"{subcond}\n(No matching levels)",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(subcond, fontsize=12, fontweight="bold")
            continue

        # Color map for levels
        n_levels = len(actual_levels)
        if manip_col == "egress":
            # Use diverging colormap for egress (negative=blue, positive=red)
            colors = {}
            for level in actual_levels:
                if level < 0:
                    # Blue shades for negative
                    intensity = abs(level) / 15.0
                    colors[level] = plt.cm.Blues(0.4 + 0.5 * intensity)
                else:
                    # Red shades for positive
                    intensity = level / 15.0
                    colors[level] = plt.cm.Reds(0.4 + 0.5 * intensity)
        else:
            # Use sequential colormap for other manipulations
            cmap = plt.colormaps.get_cmap("viridis").resampled(n_levels)
            colors = {level: cmap(i) for i, level in enumerate(actual_levels)}

        # Plot each level
        for level in actual_levels:
            df_level = df_sub[df_sub[manip_col] == level].copy()

            if len(df_level) == 0:
                continue

            # Aggregate by participant
            df_agg = (
                df_level.groupby("participant")
                .agg({scale_col: "first", metric_col: "mean"})
                .reset_index()
            )
            df_agg = df_agg.dropna(subset=[scale_col, metric_col])

            if len(df_agg) < 3:
                continue

            x = df_agg[scale_col].values
            y = df_agg[metric_col].values

            # Scatter
            color = colors[level]
            level_label = f"{manip_col}={level}"
            ax.scatter(
                x,
                y,
                c=[color],
                alpha=0.6,
                s=50,
                edgecolor="white",
                linewidth=0.5,
                label=level_label,
            )

            # Regression line
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            x_line = np.array([x.min(), x.max()])
            y_line = slope * x_line + intercept

            linestyle = "-" if p_value < 0.05 else "--"
            ax.plot(
                x_line, y_line, color=color, linewidth=2, alpha=0.8, linestyle=linestyle
            )

            # Store result
            sig = "*" if p_value < 0.05 else ""
            all_results.append(
                {
                    "subcondition": subcond,
                    "level": level,
                    "manip_col": manip_col,
                    "r": r_value,
                    "p": p_value,
                    "slope": slope,
                    "n": len(df_agg),
                    "significant": p_value < 0.05,
                }
            )

        ax.set_xlabel(scale_info["label"], fontsize=10, fontweight="bold")
        ax.set_ylabel(metric_info["label"], fontsize=10, fontweight="bold")
        ax.set_title(
            f"{subcond}\n(by {manip_col} level)", fontsize=11, fontweight="bold"
        )
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        ax.grid(alpha=0.3)

    # Hide empty subplots
    for idx in range(len(subconds), len(axes)):
        axes[idx].set_visible(False)

    # Main title
    title = f"{scale_key.upper()}: {metric_info['label']} by Manipulation Level"
    if scale_key == "hq":
        title = f"HQ: {metric_info['label']} by Manipulation Level"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    # Save
    output_path = output_dir / f"{scale_key}_{metric_key}_by_level.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Print summary
    if all_results:
        sig_results = [r for r in all_results if r["significant"]]
        print(
            f"    By-level: {len(all_results)} regressions, {len(sig_results)} significant"
        )

    return all_results


# REORGANIZED OUTPUT FUNCTIONS (by_subcondition structure)


def plot_single_condition_regression(
    df, condition, scale_key, scale_info, metric_key, metric_info
):
    """Plot a single regression for one condition and return the figure and result."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    # Filter to condition
    df_cond = df[df["subcondition"] == condition].copy()

    if len(df_cond) == 0:
        return None, None

    # Aggregate by participant
    df_agg = (
        df_cond.groupby("participant")
        .agg({scale_col: "first", metric_col: "mean"})
        .reset_index()
    )
    df_agg = df_agg.dropna(subset=[scale_col, metric_col])

    if len(df_agg) < 3:
        return None, None

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    result = plot_regression(
        ax,
        df_agg[scale_col].values,
        df_agg[metric_col].values,
        color=scale_info["color"],
    )

    ax.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")

    title = f"{scale_key.upper()}: {metric_info['label']}\n{condition}"
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if result:
        result["condition"] = condition

    return fig, result


def plot_single_condition_by_level(
    df, condition, scale_key, scale_info, metric_key, metric_info
):
    """Plot regression with separate lines for each level within a condition."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    # Define manipulation column for each condition
    SUBCOND_MANIP = {
        "egress": ("egress", [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0]),
        "egress+overlap": ("egress", [-15.0, 15.0]),
        "egress+temporal": ("egress", [-15.0, 15.0]),
        "mass+size": ("mass", [0.6, 1.0, 1.4]),
        "overlap": ("overlap", [0.75, 1.0, 1.25]),
        "temporal": ("temporal", [0.0, 2.0, 5.0]),
    }

    if condition not in SUBCOND_MANIP:
        return None, None

    manip_col, levels = SUBCOND_MANIP[condition]

    # Filter to condition
    df_cond = df[df["subcondition"] == condition].copy()

    if len(df_cond) == 0:
        return None, None

    # Get actual levels present
    actual_levels = sorted([l for l in levels if l in df_cond[manip_col].unique()])

    if not actual_levels:
        return None, None

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))

    # Color map for levels
    n_levels = len(actual_levels)
    if manip_col == "egress":
        colors = {}
        for level in actual_levels:
            if level < 0:
                intensity = abs(level) / 15.0
                colors[level] = plt.cm.Blues(0.4 + 0.5 * intensity)
            else:
                intensity = level / 15.0
                colors[level] = plt.cm.Reds(0.4 + 0.5 * intensity)
    else:
        cmap = plt.colormaps.get_cmap("viridis").resampled(n_levels)
        colors = {level: cmap(i) for i, level in enumerate(actual_levels)}

    results = []

    for level in actual_levels:
        df_level = df_cond[df_cond[manip_col] == level].copy()

        if len(df_level) == 0:
            continue

        # Aggregate by participant
        df_agg = (
            df_level.groupby("participant")
            .agg({scale_col: "first", metric_col: "mean"})
            .reset_index()
        )
        df_agg = df_agg.dropna(subset=[scale_col, metric_col])

        if len(df_agg) < 3:
            continue

        x = df_agg[scale_col].values
        y = df_agg[metric_col].values

        # Scatter
        color = colors[level]
        level_label = f"{manip_col}={level}"
        ax.scatter(
            x,
            y,
            c=[color],
            alpha=0.6,
            s=60,
            edgecolor="white",
            linewidth=0.5,
            label=level_label,
        )

        # Regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        x_line = np.array([x.min(), x.max()])
        y_line = slope * x_line + intercept

        linestyle = "-" if p_value < 0.05 else "--"
        ax.plot(
            x_line, y_line, color=color, linewidth=2.5, alpha=0.8, linestyle=linestyle
        )

        results.append(
            {
                "condition": condition,
                "level": level,
                "manip_col": manip_col,
                "r": r_value,
                "p": p_value,
                "slope": slope,
                "n": len(df_agg),
                "significant": p_value < 0.05,
            }
        )

    ax.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")
    ax.set_title(
        f"{scale_key.upper()}: {metric_info['label']}\n{condition} (by {manip_col} level)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    return fig, results


# NEW CONDITION REGRESSION FUNCTIONS


def plot_single_condition_by_speed_category(
    df, condition, scale_key, scale_info, metric_key, metric_info
):
    """Plot regression with separate lines for each speed category within a condition.

    Creates a single plot showing regressions for each of the 4 speed categories:
    - 1.25x animation speed
    - 1.77x animation speed
    - 2.25x animation speed
    - slow_rt (top 25% RT regardless of speed)
    """
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if "speed_category" not in df.columns:
        return None, None

    # Filter to condition
    df_cond = df[df["subcondition"] == condition].copy()

    if len(df_cond) == 0:
        return None, None

    # Get actual speed categories present in this condition
    actual_cats = [
        c for c in SPEED_CATEGORY_LEVELS if c in df_cond["speed_category"].unique()
    ]

    if not actual_cats:
        return None, None

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))

    results = []

    for cat in actual_cats:
        df_cat = df_cond[df_cond["speed_category"] == cat].copy()

        if len(df_cat) == 0:
            continue

        # Aggregate by participant
        df_agg = (
            df_cat.groupby("participant")
            .agg({scale_col: "first", metric_col: "mean"})
            .reset_index()
        )
        df_agg = df_agg.dropna(subset=[scale_col, metric_col])

        if len(df_agg) < 3:
            continue

        x = df_agg[scale_col].values
        y = df_agg[metric_col].values

        # Scatter
        color = SPEED_CATEGORY_COLORS.get(cat, "#888888")
        cat_label = SPEED_CATEGORY_LABELS.get(cat, cat)
        ax.scatter(
            x,
            y,
            c=[color],
            alpha=0.6,
            s=60,
            edgecolor="white",
            linewidth=0.5,
            label=cat_label,
        )

        # Regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        x_line = np.array([x.min(), x.max()])
        y_line = slope * x_line + intercept

        linestyle = "-" if p_value < 0.05 else "--"
        ax.plot(
            x_line, y_line, color=color, linewidth=2.5, alpha=0.8, linestyle=linestyle
        )

        results.append(
            {
                "condition": condition,
                "speed_category": cat,
                "r": r_value,
                "p": p_value,
                "slope": slope,
                "n": len(df_agg),
                "significant": p_value < 0.05,
            }
        )

    if not results:
        plt.close(fig)
        return None, None

    ax.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")
    ax.set_title(
        f"{scale_key.upper()}: {metric_info['label']}\n{condition} (by speed category)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    return fig, results


def plot_speed_regression(df, scale_key, scale_info, metric_key, metric_info):
    """Plot regression with separate lines for each speed factor level."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if "speed_factor" not in df.columns:
        return None, None

    # Get actual speed levels present
    actual_levels = sorted(
        [l for l in SPEED_LEVELS if l in df["speed_factor"].unique()]
    )

    if not actual_levels:
        return None, None

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))

    # Color map for speed levels (viridis: slow=purple, fast=yellow)
    n_levels = len(actual_levels)
    cmap = plt.colormaps.get_cmap("viridis").resampled(n_levels)
    colors = {level: cmap(i) for i, level in enumerate(actual_levels)}

    results = []

    for level in actual_levels:
        df_level = df[df["speed_factor"] == level].copy()

        if len(df_level) == 0:
            continue

        # Aggregate by participant
        df_agg = (
            df_level.groupby("participant")
            .agg({scale_col: "first", metric_col: "mean"})
            .reset_index()
        )
        df_agg = df_agg.dropna(subset=[scale_col, metric_col])

        if len(df_agg) < 3:
            continue

        x = df_agg[scale_col].values
        y = df_agg[metric_col].values

        # Scatter
        color = colors[level]
        level_label = SPEED_LABELS.get(level, f"speed={level}")
        ax.scatter(
            x,
            y,
            c=[color],
            alpha=0.6,
            s=60,
            edgecolor="white",
            linewidth=0.5,
            label=level_label,
        )

        # Regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        x_line = np.array([x.min(), x.max()])
        y_line = slope * x_line + intercept

        linestyle = "-" if p_value < 0.05 else "--"
        ax.plot(
            x_line, y_line, color=color, linewidth=2.5, alpha=0.8, linestyle=linestyle
        )

        results.append(
            {
                "condition": "speed",
                "level": level,
                "manip_col": "speed_factor",
                "r": r_value,
                "p": p_value,
                "slope": slope,
                "n": len(df_agg),
                "significant": p_value < 0.05,
            }
        )

    ax.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")
    ax.set_title(
        f"{scale_key.upper()}: {metric_info['label']}\nby Animation Speed",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    return fig, results


def plot_slow_trials_sidebyside(df, scale_key, scale_info, metric_key, metric_info):
    """Plot side-by-side regression comparing slow vs normal RT trials."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if "is_slow_trial" not in df.columns:
        return None, None

    # Create figure with side-by-side panels
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    results = []

    for idx, (is_slow, label) in enumerate([(False, "Normal RT"), (True, "Slow RT")]):
        ax = axes[idx]

        # Filter by slow trial flag
        df_group = df[df["is_slow_trial"] == is_slow].copy()
        n_trials = len(df_group)

        if len(df_group) == 0:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(No data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            continue

        # Aggregate by participant
        df_agg = (
            df_group.groupby("participant")
            .agg({scale_col: "first", metric_col: "mean"})
            .reset_index()
        )
        df_agg = df_agg.dropna(subset=[scale_col, metric_col])
        n_participants = len(df_agg)

        if len(df_agg) < 3:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(< 3 participants)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            continue

        # Plot
        result = plot_regression(
            ax,
            df_agg[scale_col].values,
            df_agg[metric_col].values,
            color=scale_info["color"],
        )

        ax.set_xlabel(scale_info["label"], fontsize=11, fontweight="bold")
        ax.set_ylabel(metric_info["label"], fontsize=11, fontweight="bold")

        # Title
        pct = 100 * n_trials / len(df) if len(df) > 0 else 0
        ax.set_title(
            f"{label}\nn={n_participants} participants, {n_trials} trials ({pct:.1f}%)",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)

        if result:
            result["panel"] = label
            result["is_slow_trial"] = is_slow
            result["n_trials"] = n_trials
            results.append(result)

    # Main title
    title = f"{scale_key.upper()}: {metric_info['label']} by RT Speed"
    if scale_key == "hq":
        title = f"HQ: {metric_info['label']} by RT Speed"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    return fig, results


def plot_control_pre_post_sidebyside(
    df, scale_key, scale_info, metric_key, metric_info
):
    """Plot side-by-side regression comparing control trials pre vs post experiment."""
    scale_col = scale_info["col"]
    metric_col = metric_info["col"]

    if "control_position" not in df.columns:
        return None, None

    # Create figure with side-by-side panels
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    results = []

    for idx, position in enumerate(["pre", "post"]):
        ax = axes[idx]
        label = f"Control - {position.capitalize()}"

        # Filter by control position
        df_group = df[df["control_position"] == position].copy()
        n_trials = len(df_group)

        if len(df_group) == 0:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(No data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            continue

        # Aggregate by participant
        df_agg = (
            df_group.groupby("participant")
            .agg({scale_col: "first", metric_col: "mean"})
            .reset_index()
        )
        df_agg = df_agg.dropna(subset=[scale_col, metric_col])
        n_participants = len(df_agg)

        if len(df_agg) < 3:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(< 3 participants)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            continue

        # Plot
        result = plot_regression(
            ax,
            df_agg[scale_col].values,
            df_agg[metric_col].values,
            color=scale_info["color"],
        )

        ax.set_xlabel(scale_info["label"], fontsize=11, fontweight="bold")
        ax.set_ylabel(metric_info["label"], fontsize=11, fontweight="bold")
        ax.set_title(
            f"{label}\nn={n_participants} participants, {n_trials} trials",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)

        if result:
            result["panel"] = position
            result["control_position"] = position
            result["n_trials"] = n_trials
            results.append(result)

    # Main title
    title = f"{scale_key.upper()}: {metric_info['label']}\nControl Trials (Pre vs Post)"
    if scale_key == "hq":
        title = f"HQ: {metric_info['label']}\nControl Trials (Pre vs Post)"
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    return fig, results


def save_new_condition_regressions(df, scale_key, scale_info, metric_key, metric_info):
    """Save regressions for new condition types (speed, slow_trials, control_pre_post)."""
    metric_folder = METRIC_FOLDER_MAP.get(metric_key, metric_key)
    prefix = scale_info["prefix"]
    all_results = []

    # 1. Speed factor -> by_subcondition/speed/{metric}/
    speed_dir = BY_SUBCOND_DIR / "speed" / metric_folder
    speed_dir.mkdir(parents=True, exist_ok=True)

    fig_speed, speed_results = plot_speed_regression(
        df, scale_key, scale_info, metric_key, metric_info
    )
    if fig_speed:
        output_path = speed_dir / f"{prefix}_{scale_key}_by_level.png"
        fig_speed.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig_speed)
        if speed_results:
            for r in speed_results:
                r["output_type"] = "speed_by_level"
                all_results.append(r)

    # 2. Slow trials -> by_subcondition/slow_trials/{metric}/
    slow_dir = BY_SUBCOND_DIR / "slow_trials" / metric_folder
    slow_dir.mkdir(parents=True, exist_ok=True)

    fig_slow, slow_results = plot_slow_trials_sidebyside(
        df, scale_key, scale_info, metric_key, metric_info
    )
    if fig_slow:
        output_path = slow_dir / f"{prefix}_{scale_key}_sidebyside.png"
        fig_slow.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig_slow)
        if slow_results:
            for r in slow_results:
                r["output_type"] = "slow_trials"
                all_results.append(r)

    # 3. Control pre vs post -> by_subcondition/control_pre_post/{metric}/
    control_dir = BY_SUBCOND_DIR / "control_pre_post" / metric_folder
    control_dir.mkdir(parents=True, exist_ok=True)

    fig_control, control_results = plot_control_pre_post_sidebyside(
        df, scale_key, scale_info, metric_key, metric_info
    )
    if fig_control:
        output_path = control_dir / f"{prefix}_{scale_key}_sidebyside.png"
        fig_control.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig_control)
        if control_results:
            for r in control_results:
                r["output_type"] = "control_pre_post"
                all_results.append(r)

    return all_results


def save_organized_regressions(df, scale_key, scale_info, metric_key, metric_info):
    """Save regressions organized into by_subcondition folder structure."""
    metric_folder = METRIC_FOLDER_MAP.get(metric_key, metric_key)
    prefix = scale_info["prefix"]

    all_results = []

    # 1. Per-condition regressions -> by_subcondition/{condition}/{metric}/
    for condition in ALL_CONDITIONS:
        if condition not in df["subcondition"].unique():
            continue

        output_dir = BY_SUBCOND_DIR / condition / metric_folder
        output_dir.mkdir(parents=True, exist_ok=True)

        # Single regression plot
        fig, result = plot_single_condition_regression(
            df, condition, scale_key, scale_info, metric_key, metric_info
        )
        if fig:
            output_path = output_dir / f"{prefix}_{scale_key}.png"
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            if result:
                result["output_type"] = "single"
                all_results.append(result)

        # By-level regression plot (only for conditions with multiple levels)
        fig_level, level_results = plot_single_condition_by_level(
            df, condition, scale_key, scale_info, metric_key, metric_info
        )
        if fig_level:
            output_path = output_dir / f"{prefix}_{scale_key}_by_level.png"
            fig_level.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close(fig_level)
            if level_results:
                for r in level_results:
                    r["output_type"] = "by_level"
                    all_results.append(r)

        # By-speed-category regression plot (integrates speed into each condition)
        fig_speed, speed_results = plot_single_condition_by_speed_category(
            df, condition, scale_key, scale_info, metric_key, metric_info
        )
        if fig_speed:
            output_path = output_dir / f"by_speed_{prefix}_{scale_key}.png"
            fig_speed.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close(fig_speed)
            if speed_results:
                for r in speed_results:
                    r["output_type"] = "by_speed_category"
                    all_results.append(r)

    # 2. is_deviating plots -> by_subcondition/is_deviating/{metric}/
    is_dev_dir = BY_SUBCOND_DIR / "is_deviating" / metric_folder
    is_dev_dir.mkdir(parents=True, exist_ok=True)

    # Deviating regression
    fig_dev, ax_dev = plt.subplots(figsize=(8, 6))
    df_dev = df[df["is_deviating"] == True].copy()
    if len(df_dev) > 0:
        df_agg = (
            df_dev.groupby("participant")
            .agg({scale_info["col"]: "first", metric_info["col"]: "mean"})
            .reset_index()
            .dropna()
        )
        if len(df_agg) >= 3:
            result = plot_regression(
                ax_dev,
                df_agg[scale_info["col"]].values,
                df_agg[metric_info["col"]].values,
                color=scale_info["color"],
            )
            ax_dev.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
            ax_dev.set_ylabel(metric_info["label"], fontsize=12, fontweight="bold")
            conditions = sorted(df_dev["subcondition"].unique())
            ax_dev.set_title(
                f"{scale_key.upper()}: {metric_info['label']}\nDeviating ({', '.join(conditions)})",
                fontsize=11,
                fontweight="bold",
            )
            ax_dev.grid(alpha=0.3)
            plt.tight_layout()
            fig_dev.savefig(
                is_dev_dir / f"{prefix}_{scale_key}_deviating.png",
                dpi=300,
                bbox_inches="tight",
            )
            if result:
                result["condition"] = "deviating"
                result["output_type"] = "is_deviating"
                all_results.append(result)
    plt.close(fig_dev)

    # Non-deviating regression (use absolute error if applicable)
    fig_nondev, ax_nondev = plt.subplots(figsize=(8, 6))
    df_nondev = df[df["is_deviating"] == False].copy()

    # Determine metric column for non-deviating
    non_dev_col = metric_info.get("non_deviating_col")
    non_dev_label = metric_info.get("non_deviating_label")
    if non_dev_col and non_dev_col in df_nondev.columns:
        current_metric_col = non_dev_col
        current_metric_label = non_dev_label or metric_info["label"]
    else:
        current_metric_col = metric_info["col"]
        current_metric_label = metric_info["label"]

    if len(df_nondev) > 0:
        df_agg = (
            df_nondev.groupby("participant")
            .agg({scale_info["col"]: "first", current_metric_col: "mean"})
            .reset_index()
            .dropna()
        )
        if len(df_agg) >= 3:
            result = plot_regression(
                ax_nondev,
                df_agg[scale_info["col"]].values,
                df_agg[current_metric_col].values,
                color=scale_info["color"],
            )
            ax_nondev.set_xlabel(scale_info["label"], fontsize=12, fontweight="bold")
            ax_nondev.set_ylabel(current_metric_label, fontsize=12, fontweight="bold")
            conditions = sorted(df_nondev["subcondition"].unique())
            ax_nondev.set_title(
                f"{scale_key.upper()}: {current_metric_label}\nNon-Deviating ({', '.join(conditions)})",
                fontsize=11,
                fontweight="bold",
            )
            ax_nondev.grid(alpha=0.3)
            plt.tight_layout()
            fig_nondev.savefig(
                is_dev_dir / f"{prefix}_{scale_key}_non_deviating.png",
                dpi=300,
                bbox_inches="tight",
            )
            if result:
                result["condition"] = "non_deviating"
                result["output_type"] = "is_deviating"
                all_results.append(result)
    plt.close(fig_nondev)

    # 3. Panel plots -> by_subcondition/panels/{metric}/
    panels_dir = BY_SUBCOND_DIR / "panels" / metric_folder
    panels_dir.mkdir(parents=True, exist_ok=True)

    # Side-by-side is_deviating panel (reuse existing function logic but save to panels)
    # This creates a combined view

    return all_results


df = pd.read_csv(V5_DATA_DIR / "human_data_cleaned.csv")
print(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Create HQ_group if not present
df = create_hq_group_column(df)
print(f"HQ groups: {df['HQ_group'].value_counts().to_dict()}")

# Compute combined scales z-score
df = compute_combined_scales_z(df)
print(
    f"Computed combined_scales_z: range [{df['combined_scales_z'].min():.2f}, {df['combined_scales_z'].max():.2f}]"
)

# Compute RT z-score
df = compute_rt_zscore(df)
if "reaction_time_zscore" in df.columns:
    print("Computed reaction_time_zscore")

# Compute new condition columns
print("\nComputing new condition columns...")
df = compute_slow_trial_flag(df)
df = compute_control_pre_post(df)

# Check speed_factor column
if "speed_factor" in df.columns:
    speed_counts = df["speed_factor"].value_counts().to_dict()
    print(f"  Speed factors: {speed_counts}")
else:
    print("  WARNING: speed_factor column not found")

# Compute speed_category (combines animation speed with slow_rt)
df = compute_speed_category(df)

print()

# Create output directories
for scale_key in SCALES:
    scale_dir = OUTPUT_DIR / scale_key
    scale_dir.mkdir(parents=True, exist_ok=True)

# Collect all results
all_results = []

# Generate plots
print("=" * 80)
print("GENERATING REGRESSION PLOTS")
print("=" * 80)

for scale_key, scale_info in SCALES.items():
    print(f"\n{scale_key.upper()}")
    print("-" * 40)

    scale_dir = OUTPUT_DIR / scale_key

    for metric_key, metric_info in METRICS.items():
        if metric_info["col"] not in df.columns:
            print(f"  {metric_key}: [SKIP] Column not found")
            continue

        print(f"  {metric_key}:")

        # Overall regression
        result = plot_overall_regression(
            df, scale_key, scale_info, metric_key, metric_info, scale_dir
        )
        if result:
            sig = "*" if result["p"] < 0.05 else ""
            print(f"    Overall: R={result['r']:.3f}, p={result['p']:.3f}{sig}")
            all_results.append(
                {"scale": scale_key, "metric": metric_key, "type": "overall", **result}
            )

        # By-condition regression
        cond_results = plot_by_condition_regression(
            df, scale_key, scale_info, metric_key, metric_info, scale_dir
        )
        if cond_results:
            sig_count = sum(1 for r in cond_results if r["p"] < 0.05)
            print(
                f"    By-condition: {len(cond_results)} plots, {sig_count} significant"
            )
            for r in cond_results:
                all_results.append(
                    {
                        "scale": scale_key,
                        "metric": metric_key,
                        "type": "by_condition",
                        **r,
                    }
                )

        # Condition group regressions (individual panels)
        for group_key, group_info in CONDITION_GROUPS.items():
            group_result = plot_condition_group_regression(
                df,
                scale_key,
                scale_info,
                metric_key,
                metric_info,
                group_key,
                group_info,
                scale_dir,
            )
            if group_result:
                sig = "*" if group_result["p"] < 0.05 else ""
                print(
                    f"    {group_info['label']}: R={group_result['r']:.3f}, p={group_result['p']:.3f}{sig}"
                )
                all_results.append(
                    {
                        "scale": scale_key,
                        "metric": metric_key,
                        "type": group_key,
                        **group_result,
                    }
                )

        # Side-by-side deviating vs non-deviating panel
        sidebyside_results = plot_deviating_sidebyside_regression(
            df, scale_key, scale_info, metric_key, metric_info, scale_dir
        )
        if sidebyside_results:
            for r in sidebyside_results:
                sig = "*" if r["p"] < 0.05 else ""
                print(
                    f"    Side-by-side {r['panel']}: R={r['r']:.3f}, p={r['p']:.3f}{sig}"
                )
                all_results.append(
                    {
                        "scale": scale_key,
                        "metric": metric_key,
                        "type": f"sidebyside_{r['panel'].lower().replace('-', '_')}",
                        **r,
                    }
                )

        # Multi-level regressions (separate lines for each manipulation level)
        level_results = plot_multilevel_regression(
            df, scale_key, scale_info, metric_key, metric_info, scale_dir
        )
        if level_results:
            for r in level_results:
                all_results.append(
                    {"scale": scale_key, "metric": metric_key, "type": "by_level", **r}
                )

        # REORGANIZED OUTPUTS (by_subcondition folder structure)
        organized_results = save_organized_regressions(
            df, scale_key, scale_info, metric_key, metric_info
        )
        if organized_results:
            n_single = sum(
                1 for r in organized_results if r.get("output_type") == "single"
            )
            n_level = sum(
                1 for r in organized_results if r.get("output_type") == "by_level"
            )
            n_isdev = sum(
                1 for r in organized_results if r.get("output_type") == "is_deviating"
            )
            n_speed = sum(
                1
                for r in organized_results
                if r.get("output_type") == "by_speed_category"
            )
            print(
                f"    Organized: {n_single} single, {n_level} by-level, {n_isdev} is_deviating, {n_speed} by_speed"
            )
            for r in organized_results:
                all_results.append(
                    {
                        "scale": scale_key,
                        "metric": metric_key,
                        "type": f"organized_{r.get('output_type', 'unknown')}",
                        **r,
                    }
                )

        # Save side-by-side panel to panels folder
        metric_folder = METRIC_FOLDER_MAP.get(metric_key, metric_key)
        panels_dir = BY_SUBCOND_DIR / "panels" / metric_folder
        panels_dir.mkdir(parents=True, exist_ok=True)

        # Recreate side-by-side panel and save to panels folder
        sidebyside_results_panels = plot_deviating_sidebyside_regression(
            df, scale_key, scale_info, metric_key, metric_info, panels_dir
        )
        # Rename to include scale prefix
        if sidebyside_results_panels:
            old_path = panels_dir / f"{scale_key}_{metric_key}_by_is_deviating.png"
            new_path = panels_dir / f"{scale_info['prefix']}_{scale_key}_sidebyside.png"
            if old_path.exists():
                # Remove target if it exists (Windows doesn't allow rename over existing)
                if new_path.exists():
                    new_path.unlink()
                old_path.rename(new_path)

        # NEW CONDITION REGRESSIONS (speed, slow_trials, control_pre_post)
        new_cond_results = save_new_condition_regressions(
            df, scale_key, scale_info, metric_key, metric_info
        )
        if new_cond_results:
            n_speed = sum(
                1 for r in new_cond_results if r.get("output_type") == "speed_by_level"
            )
            n_slow = sum(
                1 for r in new_cond_results if r.get("output_type") == "slow_trials"
            )
            n_control = sum(
                1
                for r in new_cond_results
                if r.get("output_type") == "control_pre_post"
            )
            print(
                f"    New conditions: {n_speed} speed, {n_slow} slow_trials, {n_control} control"
            )
            for r in new_cond_results:
                all_results.append(
                    {
                        "scale": scale_key,
                        "metric": metric_key,
                        "type": r.get("output_type", "new_condition"),
                        **r,
                    }
                )

# Save summary CSV
if all_results:
    results_df = pd.DataFrame(all_results)
    results_path = OUTPUT_DIR / "regression_summary.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n\nSaved regression summary to: {results_path}")

# Print significant findings
print("\n" + "=" * 80)
print("SIGNIFICANT REGRESSIONS (p < 0.05)")
print("=" * 80)
sig_results = [r for r in all_results if r.get("p", 1) < 0.05]
if sig_results:
    for r in sorted(sig_results, key=lambda x: x.get("p", 1)):
        direction = "+" if r.get("slope", 0) > 0 else "-"
        type_str = r.get("type", "unknown")
        if type_str == "by_condition":
            type_str = r.get("condition", "unknown")
        print(
            f"  {r['scale']:6} | {r['metric']:30} | {type_str:20} | R={r['r']:+.3f} ({direction}) | p={r['p']:.4f}"
        )
else:
    print("  No significant regressions found.")

print("\n" + "=" * 80)
print("SCALE REGRESSIONS V2 COMPLETE!")
print("=" * 80)
print(f"\nLegacy output directory: {OUTPUT_DIR}")
print(f"Reorganized output directory: {BY_SUBCOND_DIR}")
print("\nLegacy files (figures/v5/regressions/):")
print("  - {scale}/{scale}_{metric}_overall.png")
print("  - {scale}/{scale}_{metric}_by_condition.png")
print("  - {scale}/{scale}_{metric}_by_level.png")
print("  - regression_summary.csv")
print("\nReorganized files (figures/v5/by_subcondition/):")
print("  - {condition}/{metric}/reg_01_caps.png, reg_02_pdi.png, ...")
print("  - {condition}/{metric}/reg_01_caps_by_level.png, ...")
print("  - is_deviating/{metric}/reg_01_caps_deviating.png, ...")
print("  - is_deviating/{metric}/reg_01_caps_non_deviating.png, ...")
print("  - panels/{metric}/reg_01_caps_sidebyside.png, ...")
print("=" * 80)
