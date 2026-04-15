"""
Scale-Agnostic Plotting Functions
==================================

Generalized plotting functions that work with any scale (CAPS, PDI, etc.)
and any metric (error, confidence, RT, etc.).

Replaces legacy caps_plotting.py with more intuitive naming.

Author: AM
Last Updated: 2025-01-27
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import t as t_dist
from analysis_config import AnalysisConfig
from statistical_tests import test_caps_interaction


def winsorize_errors(
    df: pd.DataFrame,
    metric: str,
    lower: float = -5.0,
    upper: float = 5.0,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Winsorize error metrics by capping extreme values.

    This addresses the issue where small endpoint separations (e.g., egress ±4.5°)
    create inflated error values due to division by small denominators.

    See docs/egress_error_analysis.md for full documentation.

    Args:
        df: DataFrame with error metrics
        metric: Column name of the error metric to winsorize
        lower: Lower bound for winsorization (default: -5.0)
        upper: Upper bound for winsorization (default: 5.0)
        inplace: If True, modify df in place; if False, return a copy

    Returns
    -------
        DataFrame with winsorized error metric

    Example:
        df = winsorize_errors(df, 'error_from_physics', lower=-5, upper=5)
    """
    if not inplace:
        df = df.copy()

    if metric in df.columns:
        # Apply winsorization using numpy clip
        df[metric] = np.clip(df[metric], lower, upper)

    return df


def apply_winsorization_to_errors(
    df: pd.DataFrame,
    error_metrics: list[str] | None = None,
    lower: float = -5.0,
    upper: float = 5.0,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Apply winsorization to multiple error metrics at once.

    Args:
        df: DataFrame with error metrics
        error_metrics: List of error metric columns to winsorize.
                      If None, applies to common error metrics.
        lower: Lower bound for winsorization (default: -5.0)
        upper: Upper bound for winsorization (default: 5.0)
        inplace: If True, modify df in place; if False, return a copy

    Returns
    -------
        DataFrame with winsorized error metrics

    Example:
        df = apply_winsorization_to_errors(df)
    """
    if not inplace:
        df = df.copy()

    # Default error metrics to winsorize
    if error_metrics is None:
        error_metrics = [
            "error_from_physics",
            "abs_error_from_physics",
            "directional_error_from_physics",
            "abs_directional_error_from_physics",
            "signed_error_from_midpoint",
        ]

    # Winsorize each error metric that exists in the dataframe
    for metric in error_metrics:
        if metric in df.columns:
            df[metric] = np.clip(df[metric], lower, upper)

    return df


def plot_metric_by_subcondition(
    df: pd.DataFrame,
    subcondition: str,
    metric: str = "error_from_physics",
    scale_col: str = "caps_group",
    scale_score_col: str | None = None,
    config: AnalysisConfig | None = None,
    figsize: tuple = (10, 7),
    output_path: Path | None = None,
):
    """
    Plot metric vs subcondition value, grouped by scale.

    Creates box/violin plot with:
    - X-axis: Subcondition value (continuous)
    - Y-axis: Metric value
    - Hue: Scale groups (Low/Medium/High)

    Args:
        df: DataFrame with behavioral data
        subcondition: Subcondition column name (e.g., 'overlap', 'egress')
        metric: Metric column name (e.g., 'error_from_physics', 'slider.response')
        scale_col: Scale grouping column (e.g., 'caps_group', 'pdi_group')
        scale_score_col: Optional continuous score column (for detecting scale type)
        config: AnalysisConfig instance
        figsize: Figure size tuple
        output_path: Path to save figure

    Returns
    -------
        fig, ax: Matplotlib figure and axis objects
    """
    if config is None:
        config = AnalysisConfig()

    # Detect scale type from column name
    is_pdi = "pdi" in scale_col.lower()
    is_spq = "spq" in scale_col.lower()
    is_combined = "combined" in scale_col.lower() or "psychometric" in scale_col.lower()

    if is_pdi:
        scale_name = "PDI"
        scale_order = config.PDI_GROUPS
        scale_palette = config.COLOR_PALETTE_PDI
    elif is_spq:
        scale_name = "SPQ"
        scale_order = config.SPQ_GROUPS
        scale_palette = config.COLOR_PALETTE_SPQ
    elif is_combined:
        scale_name = "Combined Psychometric"
        scale_order = ["Low Psychometric", "Medium Psychometric", "High Psychometric"]
        scale_palette = config.COLOR_PALETTE_COMBINED
    else:
        scale_name = "CAPS"
        scale_order = config.CAPS_GROUPS
        scale_palette = config.COLOR_PALETTE_CAPS

    # Filter data
    df_plot = df[[subcondition, metric, scale_col]].dropna()

    if len(df_plot) == 0:
        print(f"Warning: No data for {subcondition} × {metric} × {scale_name}")
        return None, None

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Determine metric type for reference lines
    is_rt_metric = metric in config.RT_METRICS
    is_confidence_metric = (
        metric in config.CONFIDENCE_METRICS
        if hasattr(config, "CONFIDENCE_METRICS")
        else False
    )
    is_speed_metric = (
        metric in config.SPEED_METRICS if hasattr(config, "SPEED_METRICS") else False
    )

    # Create plot based on plot_type
    plot_type = config.PLOT_TYPE

    if plot_type == "box":
        sns.boxplot(
            data=df_plot,
            x=subcondition,
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            ax=ax,
        )
    elif plot_type == "violin":
        sns.violinplot(
            data=df_plot,
            x=subcondition,
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            inner=config.VIOLIN_INNER,
            ax=ax,
        )
    elif plot_type == "violin+strip":
        sns.violinplot(
            data=df_plot,
            x=subcondition,
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            inner=None,
            ax=ax,
        )
        sns.stripplot(
            data=df_plot,
            x=subcondition,
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            alpha=config.STRIP_ALPHA,
            size=config.STRIP_SIZE,
            dodge=True,
            ax=ax,
            legend=False,
        )

    # Add reference lines
    if is_rt_metric or is_confidence_metric or is_speed_metric:
        median_val = df_plot[metric].median()
        color = (
            "orange"
            if is_speed_metric
            else ("purple" if is_confidence_metric else "blue")
        )
        ax.axhline(
            median_val,
            linestyle="--",
            color=color,
            alpha=0.5,
            linewidth=1.5,
            label=f"Median ({median_val:.2f})",
            zorder=0,
        )
    else:
        # For error metrics
        metric_config = config.get_metric_config(metric)
        midpoint_conditions = metric_config.get("conditions_using_midpoint", [])
        is_midpoint_mode = subcondition in midpoint_conditions

        ref_lines = metric_config.get("reference_lines", [])
        ref_styles = metric_config.get("reference_line_styles", ["--"] * len(ref_lines))
        ref_colors = metric_config.get(
            "reference_line_colors", ["gray"] * len(ref_lines)
        )

        # Choose labels based on metric type
        if "abs" in metric.lower():
            ref_labels = ["Ground Truth Stimuli", "Perfect Physics Alignment"]
        else:
            ref_labels = ["Physics Violating", "Physics Aligned"]

        for ref_val, ref_style, ref_color, ref_label in zip(
            ref_lines, ref_styles, ref_colors, ref_labels
        ):
            if is_midpoint_mode and ref_val == 1:
                continue  # Skip "Physics Aligned" line for midpoint mode
            ax.axhline(
                ref_val,
                linestyle=ref_style,
                color=ref_color,
                alpha=0.5,
                linewidth=1.5,
                label=ref_label,
                zorder=0,
            )

    # Run statistical test
    interaction_results = test_caps_interaction(
        df_plot,
        dv=metric,
        subcondition_col=subcondition,
        caps_col=scale_col,
        config=config,
    )

    # Get labels
    if is_rt_metric:
        y_label = config.RT_METRICS[metric]["label"]
    elif is_confidence_metric:
        y_label = config.CONFIDENCE_METRICS[metric]["label"]
    elif is_speed_metric:
        y_label = config.SPEED_METRICS[metric]["label"]
    else:
        y_label = config.get_y_label(metric, subcondition)

    # Title with significance
    if interaction_results and "sig_marker" in interaction_results:
        sig = interaction_results["sig_marker"]
        title = f"{y_label} by {subcondition.capitalize()} × {scale_name} (Interaction: {sig})"
    else:
        title = f"{y_label} by {subcondition.capitalize()} × {scale_name}"

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_xlabel(subcondition.capitalize(), fontsize=10)
    ax.grid(True, alpha=0.3, linestyle=":", linewidth=0.5, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)

    # Set y-axis limits for directional error plots
    directional_subconditions = ["egress", "mass", "size", "mass_size"]
    if metric == "error_from_physics" and subcondition in directional_subconditions:
        current_ylim = ax.get_ylim()
        # Set max to 1, but allow lower if data doesn't reach it
        new_ymax = min(1.0, current_ylim[1])
        ax.set_ylim(current_ylim[0], new_ymax)

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=config.DPI, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig, ax


def plot_scale_regression(
    df: pd.DataFrame,
    metric: str = "error_from_physics",
    scale_score_col: str = "total_caps_score",
    subcondition: str | None = None,
    mode: Literal["single", "directional", "midpoint"] = "single",
    participant_col: str = "participant",
    config: AnalysisConfig | None = None,
    figsize: tuple = (10, 8),
    output_path: Path | None = None,
):
    """
    Plot regression of metric vs scale score.

    Creates scatter plot with regression line:
    - X-axis: Scale score (continuous, e.g., total_caps_score)
    - Y-axis: Metric (participant mean)
    - Shows: Linear regression with 95% CI

    Args:
        df: DataFrame with behavioral data
        metric: Metric to regress (e.g., 'error_from_physics')
        scale_score_col: Continuous scale score column (e.g., 'total_caps_score', 'total_pdi_score')
        subcondition: Specific subcondition for mode='single', or None for mode='directional'/'midpoint'
        mode: Regression mode:
            - 'single': One subcondition
            - 'directional': Combine egress+mass+size
            - 'midpoint': Combine overlap+temporal
        participant_col: Participant ID column
        config: AnalysisConfig instance
        figsize: Figure size
        output_path: Path to save figure

    Returns
    -------
        fig, ax: Matplotlib figure and axis objects
    """
    if config is None:
        config = AnalysisConfig()

    # Detect scale type
    is_pdi = "pdi" in scale_score_col.lower()
    is_spq = "spq" in scale_score_col.lower()
    is_combined = (
        "combined" in scale_score_col.lower()
        or "psychometric" in scale_score_col.lower()
    )

    if is_pdi:
        scale_label = "PDI Score (Delusional Ideation)"
        scale_name = "PDI"
    elif is_spq:
        scale_label = "SPQ Score (Schizotypy)"
        scale_name = "SPQ"
    elif is_combined:
        scale_label = "Psychometric PC1 (Combined)"
        scale_name = "Combined"
    else:
        scale_label = "CAPS Score (Conspiracy Beliefs)"
        scale_name = "CAPS"

    # Filter data based on mode
    if mode == "single":
        if subcondition is None:
            raise ValueError("subcondition required for mode='single'")
        df_filtered = df[df[subcondition].notna()].copy()

        # If subcondition column contains actual subcondition values, use them for label
        if subcondition == "subcondition" and "subcondition" in df_filtered.columns:
            unique_vals = df_filtered["subcondition"].unique()
            if len(unique_vals) == 1:
                mode_label = str(unique_vals[0]).replace("+", " + ").title()
            else:
                mode_label = "Mixed Subconditions"
        else:
            mode_label = subcondition.capitalize()
    elif mode == "directional":
        directional_conditions = ["egress", "mass", "size"]
        mask = pd.Series(False, index=df.index)
        for cond in directional_conditions:
            if cond in df.columns:
                mask |= df[cond].notna()
        df_filtered = df[mask].copy()
        mode_label = "Directional Conditions\n(Egress, Mass, Size)"
    elif mode == "midpoint":
        midpoint_conditions = ["overlap", "temporal"]
        mask = pd.Series(False, index=df.index)
        for cond in midpoint_conditions:
            if cond in df.columns:
                mask |= df[cond].notna()
        df_filtered = df[mask].copy()
        mode_label = "Midpoint Conditions\n(Overlap, Temporal)"
    elif mode == "all_combined":
        # All subconditions together
        df_filtered = df.copy()
        mode_label = "All Subconditions Combined"
    else:
        raise ValueError(f"Invalid mode: {mode}")

    if len(df_filtered) == 0:
        print(f"Warning: No data for {mode} mode")
        return None, None

    # Aggregate by participant
    participant_data = (
        df_filtered.groupby(participant_col)
        .agg({metric: "mean", scale_score_col: "first"})
        .reset_index()
    )

    participant_data = participant_data.dropna(subset=[metric, scale_score_col])

    if len(participant_data) < 3:
        print(
            f"Warning: Insufficient data for regression (need ≥3 participants, have {len(participant_data)})"
        )
        return None, None

    # Linear regression
    x = participant_data[scale_score_col].values
    y = participant_data[metric].values

    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2
    sig_marker = config.get_significance_marker(p_value)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Scatter plot
    ax.scatter(
        x,
        y,
        alpha=0.6,
        s=100,
        edgecolors="black",
        linewidth=1.5,
        color="steelblue",
        label="Participants",
    )

    # Regression line
    x_line = np.array([x.min(), x.max()])
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, "r-", linewidth=2.5, label="Linear fit", alpha=0.8)

    # 95% confidence interval
    n = len(x)
    t_val = t_dist.ppf(0.975, n - 2)
    y_pred = slope * x + intercept
    residuals = y - y_pred
    s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
    x_mean = x.mean()
    se_line = s_err * np.sqrt(
        1 / n + (x_line - x_mean) ** 2 / np.sum((x - x_mean) ** 2)
    )
    ci = t_val * se_line
    ax.fill_between(
        x_line, y_line - ci, y_line + ci, alpha=0.2, color="red", label="95% CI"
    )

    # Reference lines
    is_rt_metric = metric in config.RT_METRICS
    is_confidence_metric = (
        metric in config.CONFIDENCE_METRICS
        if hasattr(config, "CONFIDENCE_METRICS")
        else False
    )
    is_speed_metric = (
        metric in config.SPEED_METRICS if hasattr(config, "SPEED_METRICS") else False
    )

    if is_rt_metric or is_confidence_metric or is_speed_metric:
        median_val = np.median(y)
        color = (
            "orange"
            if is_speed_metric
            else ("purple" if is_confidence_metric else "blue")
        )
        ax.axhline(
            median_val,
            linestyle="--",
            color=color,
            alpha=0.5,
            linewidth=1.5,
            label=f"Median ({median_val:.2f})",
            zorder=0,
        )
    else:
        # For error metrics
        metric_config = config.get_metric_config(metric)
        is_midpoint_mode = mode == "midpoint" or (
            mode == "single" and subcondition in ["overlap", "temporal"]
        )

        # Choose label based on metric type
        if "abs" in metric.lower():
            zero_label = "Ground Truth Stimuli"
        else:
            zero_label = (
                "At violating endpoint" if not is_midpoint_mode else "At midpoint"
            )

        ax.axhline(
            0,
            linestyle="--",
            color="red",
            alpha=0.5,
            linewidth=1.5,
            label=zero_label,
            zorder=0,
        )

        if not is_midpoint_mode:
            ax.axhline(
                1,
                linestyle=":",
                color="green",
                alpha=0.5,
                linewidth=1.5,
                label="Perfect physics alignment",
                zorder=0,
            )

    # Statistics box
    stats_text = (
        f"Linear Regression\n"
        f"─────────────────\n"
        f"y = {slope:.4f}x + {intercept:.4f}\n"
        f"R² = {r_squared:.4f}\n"
        f"p = {p_value:.4f} {sig_marker}\n"
        f"n = {n} participants"
    )

    ax.text(
        0.05,
        0.95,
        stats_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round",
            facecolor="wheat",
            alpha=0.8,
            edgecolor="black",
            linewidth=1.5,
        ),
    )

    # Labels
    ax.set_xlabel(scale_label, fontsize=12, fontweight="bold")

    if is_rt_metric:
        y_label = config.RT_METRICS[metric]["label"]
    elif is_confidence_metric:
        y_label = config.CONFIDENCE_METRICS[metric]["label"]
    elif is_speed_metric:
        y_label = config.SPEED_METRICS[metric]["label"]
    else:
        y_label = (
            config.get_y_label(metric, subcondition)
            if mode == "single"
            else metric.replace("_", " ").title()
        )

    ax.set_ylabel(y_label, fontsize=12, fontweight="bold")
    ax.set_title(
        f"{scale_name} vs {y_label}: {mode_label}",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    ax.grid(True, alpha=0.3, linestyle=":", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=config.DPI, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig, ax


# Backward compatibility aliases
def plot_caps_regression_by_subcondition(*args, **kwargs):
    """Legacy function name. Use plot_scale_regression() instead."""
    return plot_scale_regression(*args, mode="single", **kwargs)


def plot_caps_regression_directional(*args, **kwargs):
    """Legacy function name. Use plot_scale_regression() instead."""
    kwargs.pop("subcondition", None)  # Remove if present
    return plot_scale_regression(*args, mode="directional", **kwargs)


def plot_caps_regression_midpoint(*args, **kwargs):
    """Legacy function name. Use plot_scale_regression() instead."""
    kwargs.pop("subcondition", None)  # Remove if present
    return plot_scale_regression(*args, mode="midpoint", **kwargs)


def plot_mass_size_combined(
    df: pd.DataFrame,
    metric: str = "error_from_physics",
    scale_col: str = "caps_group",
    config: AnalysisConfig | None = None,
    figsize: tuple = (12, 6),
    output_path: Path | None = None,
):
    """
    Create combined mass/size plot with scale groups as hue.

    Combines mass and size trials into a single plot.

    Args:
        df: DataFrame with behavioral data
        metric: Metric to plot on y-axis
        scale_col: Column name for scale groups (e.g., 'caps_group', 'pdi_group')
        config: AnalysisConfig instance
        figsize: Figure size
        output_path: Path to save figure

    Returns
    -------
        fig, ax: Matplotlib figure and axis objects
    """
    if config is None:
        config = AnalysisConfig()

    # Detect scale type
    is_pdi = "pdi" in scale_col.lower()
    is_spq = "spq" in scale_col.lower()
    is_combined = "combined" in scale_col.lower() or "psychometric" in scale_col.lower()

    if is_pdi:
        scale_name = "PDI"
        scale_order = config.PDI_GROUPS
        scale_palette = config.COLOR_PALETTE_PDI
    elif is_spq:
        scale_name = "SPQ"
        scale_order = config.SPQ_GROUPS
        scale_palette = config.COLOR_PALETTE_SPQ
    elif is_combined:
        scale_name = "Combined Psychometric"
        scale_order = ["Low Psychometric", "Medium Psychometric", "High Psychometric"]
        scale_palette = config.COLOR_PALETTE_COMBINED
    else:
        scale_name = "CAPS"
        scale_order = config.CAPS_GROUPS
        scale_palette = config.COLOR_PALETTE_CAPS

    # Filter to trials where BOTH mass and size are present
    df_combined = df[(df["mass"].notna()) & (df["size"].notna())].copy()
    df_combined = df_combined[df_combined[scale_col].notna()].copy()

    if len(df_combined) == 0:
        print(f"Warning: No mass/size data with {scale_name} groups")
        return None, None

    # Create combined column for x-axis
    df_combined["mass_size_combo"] = df_combined.apply(
        lambda row: f"M={row['mass']:.1f}, S={row['size']:.0f}", axis=1
    )

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Determine metric type for reference lines
    is_rt_metric = metric in config.RT_METRICS
    is_confidence_metric = (
        metric in config.CONFIDENCE_METRICS
        if hasattr(config, "CONFIDENCE_METRICS")
        else False
    )
    is_speed_metric = (
        metric in config.SPEED_METRICS if hasattr(config, "SPEED_METRICS") else False
    )

    # Create plot
    plot_type = config.PLOT_TYPE

    if plot_type == "box":
        sns.boxplot(
            data=df_combined,
            x="mass_size_combo",
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            ax=ax,
        )
    elif plot_type == "violin":
        sns.violinplot(
            data=df_combined,
            x="mass_size_combo",
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            inner=config.VIOLIN_INNER,
            ax=ax,
        )
    elif plot_type == "violin+strip":
        sns.violinplot(
            data=df_combined,
            x="mass_size_combo",
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            inner=None,
            ax=ax,
        )
        sns.stripplot(
            data=df_combined,
            x="mass_size_combo",
            y=metric,
            hue=scale_col,
            hue_order=scale_order,
            palette=scale_palette,
            alpha=config.STRIP_ALPHA,
            size=config.STRIP_SIZE,
            dodge=True,
            ax=ax,
            legend=False,
        )

    # Add reference lines
    if is_rt_metric or is_confidence_metric or is_speed_metric:
        median_val = df_combined[metric].median()
        color = (
            "orange"
            if is_speed_metric
            else ("purple" if is_confidence_metric else "blue")
        )
        ax.axhline(
            median_val,
            linestyle="--",
            color=color,
            alpha=0.5,
            linewidth=1.5,
            label=f"Median ({median_val:.2f})",
            zorder=0,
        )
    else:
        # For error metrics (mass/size are directional)
        # Choose label based on metric type
        if "abs" in metric.lower():
            zero_label = "Ground Truth Stimuli"
        else:
            zero_label = "Physics Violating"

        ax.axhline(
            0,
            linestyle="--",
            color="red",
            alpha=0.5,
            linewidth=1.5,
            label=zero_label,
            zorder=0,
        )
        ax.axhline(
            1,
            linestyle=":",
            color="green",
            alpha=0.5,
            linewidth=1.5,
            label="Physics Aligned",
            zorder=0,
        )

    # Statistical test
    from statistical_tests import test_caps_interaction

    interaction_results = test_caps_interaction(
        df_combined,
        dv=metric,
        subcondition_col="mass_size_combo",
        caps_col=scale_col,
        config=config,
    )

    # Labels
    if is_rt_metric:
        y_label = config.RT_METRICS[metric]["label"]
    elif is_confidence_metric:
        y_label = config.CONFIDENCE_METRICS[metric]["label"]
    elif is_speed_metric:
        y_label = config.SPEED_METRICS[metric]["label"]
    else:
        y_label = config.get_y_label(metric, "mass")  # Use mass for label

    # Title with significance
    if interaction_results and "sig_marker" in interaction_results:
        sig = interaction_results["sig_marker"]
        title = f"{y_label} by Mass × Size × {scale_name} (Interaction: {sig})"
    else:
        title = f"{y_label} by Mass × Size × {scale_name}"

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_xlabel("Mass × Size", fontsize=10)
    ax.grid(True, alpha=0.3, linestyle=":", linewidth=0.5, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    plt.xticks(rotation=0, ha="center")

    # Set y-axis limits for directional error plots (mass_size is directional)
    if metric == "error_from_physics":
        current_ylim = ax.get_ylim()
        # Set max to 1, but allow lower if data doesn't reach it
        new_ymax = min(1.0, current_ylim[1])
        ax.set_ylim(current_ylim[0], new_ymax)

    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=config.DPI, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig, ax


def plot_single_subcondition_with_caps(*args, **kwargs):
    """Legacy function name. Use plot_metric_by_subcondition() instead."""
    # Map old parameter names to new
    if "caps_col" in kwargs:
        kwargs["scale_col"] = kwargs.pop("caps_col")
    return plot_metric_by_subcondition(*args, **kwargs)
