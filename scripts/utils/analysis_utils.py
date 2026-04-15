"""
Analysis Utility Functions
===========================

Helper utilities for human behavioral data analysis.

Key Functions:
--------------
- select_metric_for_condition(): Choose appropriate metric based on condition
- get_reference_lines(): Get reference lines for a metric
- get_color_palette(): Get consistent color palettes
- sort_condition_values(): Sort condition values logically
- compute_confidence_interval(): Calculate CI for plotting

NEW v5 Modular Functions (2025-01):
------------------------------------
- get_v5_metric_config(): Get standardized metric configurations for v5 error metrics
- get_v5_scale_config(): Get scale configurations including HQ
- add_v5_reference_lines(): Add appropriate reference lines for v5 metrics
- plot_subcondition_summary(): Plot summary across subcondition levels with CI

Author: AM
Last Updated: 2025-01-25
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis_config import AnalysisConfig


def select_metric_for_condition(condition: str, config: AnalysisConfig = None) -> str:
    """
    Select appropriate error metric based on condition type.

    Based on KEY_METRICS.md:
    - Egress, mass, size: use error_from_physics (directional mode)
    - Temporal, overlap: may use endpoint_error (midpoint mode)

    Args:
        condition: Subcondition name (e.g., 'egress', 'temporal')
        config: AnalysisConfig instance

    Returns
    -------
        Metric name (e.g., 'error_from_physics', 'endpoint_error')
    """
    if config is None:
        config = AnalysisConfig()

    # Check if condition uses directional mode
    error_config = config.get_metric_config("error_from_physics")

    if condition in error_config.get("conditions_using_directional", []):
        return "error_from_physics"
    elif condition in error_config.get("conditions_using_midpoint", []):
        # For temporal/overlap, both metrics can be informative
        # Default to error_from_physics but recommend checking both
        return "error_from_physics"
    else:
        # Unknown condition, default to error_from_physics
        return "error_from_physics"


def get_metric_mode(metric: str, condition: str, config: AnalysisConfig = None) -> str:
    """
    Get the mode (directional vs midpoint) for a metric given a condition.

    Args:
        metric: Metric name (e.g., 'error_from_physics')
        condition: Subcondition name
        config: AnalysisConfig instance

    Returns
    -------
        Mode string ('directional', 'midpoint', or 'absolute')
    """
    if config is None:
        config = AnalysisConfig()

    if metric != "error_from_physics":
        return "absolute"

    metric_config = config.get_metric_config(metric)

    if condition in metric_config.get("conditions_using_directional", []):
        return "directional"
    elif condition in metric_config.get("conditions_using_midpoint", []):
        return "midpoint"
    else:
        return "directional"  # Default


def get_reference_lines(
    metric: str, data: pd.Series | None = None, config: AnalysisConfig = None
) -> dict:
    """
    Get reference line specifications for a metric.

    Args:
        metric: Metric name (e.g., 'error_from_physics')
        data: Optional data series for computing median/mean references
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with reference line info:
        - 'values': List of y-values for reference lines
        - 'styles': List of linestyles
        - 'colors': List of colors
        - 'labels': List of labels
    """
    if config is None:
        config = AnalysisConfig()

    # Get metric configuration
    if metric in config.METRICS:
        metric_config = config.METRICS[metric]
        ref_lines = {
            "values": metric_config["reference_lines"],
            "styles": metric_config["reference_line_styles"],
            "colors": metric_config["reference_line_colors"],
            "labels": metric_config["reference_line_labels"],
        }
    elif metric in config.RT_METRICS:
        rt_config = config.RT_METRICS[metric]
        ref_value = rt_config["reference_line"]

        # Compute reference value from data if needed
        if ref_value == "median" and data is not None:
            ref_value = data.median()
        elif ref_value == "mean" and data is not None:
            ref_value = data.mean()

        ref_lines = {
            "values": [ref_value],
            "styles": [rt_config["reference_line_style"]],
            "colors": [rt_config["reference_line_color"]],
            "labels": [f"{rt_config['reference_line']}"],
        }
    else:
        # No reference lines
        ref_lines = {"values": [], "styles": [], "colors": [], "labels": []}

    return ref_lines


def add_reference_lines_to_plot(
    ax: plt.Axes,
    metric: str,
    data: pd.Series | None = None,
    config: AnalysisConfig = None,
):
    """
    Add reference lines to a matplotlib axis.

    Args:
        ax: Matplotlib axis object
        metric: Metric name
        data: Optional data series for computing median/mean
        config: AnalysisConfig instance
    """
    if config is None:
        config = AnalysisConfig()

    ref_lines = get_reference_lines(metric, data, config)

    for value, style, color, label in zip(
        ref_lines["values"],
        ref_lines["styles"],
        ref_lines["colors"],
        ref_lines["labels"],
    ):
        ax.axhline(
            y=value,
            color=color,
            linestyle=style,
            alpha=config.REF_LINE_ALPHA,
            linewidth=config.REF_LINE_LINEWIDTH,
            label=label,
        )


def get_color_palette(
    palette_type: str, n_colors: int, config: AnalysisConfig = None
) -> list:
    """
    Get consistent color palette.

    Args:
        palette_type: Type of palette ('main', 'caps', 'subcond')
        n_colors: Number of colors needed
        config: AnalysisConfig instance

    Returns
    -------
        List of color values
    """
    if config is None:
        config = AnalysisConfig()

    if palette_type == "main":
        palette = config.COLOR_PALETTE_MAIN
    elif palette_type == "caps":
        palette = config.COLOR_PALETTE_CAPS
    elif palette_type == "subcond":
        palette = config.COLOR_PALETTE_SUBCOND
    else:
        palette = "viridis"

    return sns.color_palette(palette, n_colors=n_colors)


def get_caps_colors(config: AnalysisConfig = None) -> dict:
    """
    Get consistent colors for CAPS groups.

    Args:
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary mapping CAPS group names to colors
    """
    if config is None:
        config = AnalysisConfig()

    caps_groups = config.CAPS_GROUPS
    colors = get_color_palette("caps", len(caps_groups), config)

    return dict(zip(caps_groups, colors))


def get_scale_palette(scale_col: str) -> dict | str:
    """
    Get color palette for a given scale group column.

    Provides publication-ready color schemes:
    - caps_group, pdi_group, spq_group: Use Set2 palette

    Args:
        scale_col: Scale column name ('caps_group', 'pdi_group', 'spq_group', etc.)

    Returns
    -------
        Dictionary mapping group names to colors, or palette name string
    """
    return "Set2"


def sort_condition_values(
    df: pd.DataFrame, condition: str, config: AnalysisConfig = None
) -> pd.DataFrame:
    """
    Sort dataframe by condition values in logical order.

    Args:
        df: DataFrame to sort
        condition: Condition column to sort by
        config: AnalysisConfig instance

    Returns
    -------
        Sorted DataFrame
    """
    if config is None:
        config = AnalysisConfig()

    if condition not in df.columns:
        return df

    # Define logical orderings
    orderings = {
        "overlap": [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5],
        "egress": [-45, -30, -15, -7.5, 0, 7.5, 15, 30, 45],
        "temporal": [0, 1, 2, 3, 4, 5],
        "mass": [0.6, 1.0, 1.4],
        "size": [0.71, 1.0, 1.4],
        "caps_group": ["low", "mid-low", "mid-high", "high"],
    }

    if condition in orderings:
        # Create categorical with specified order
        df = df.copy()
        df[condition] = pd.Categorical(
            df[condition], categories=orderings[condition], ordered=True
        )
        return df.sort_values(condition)
    else:
        # Default numeric or alphabetic sort
        return df.sort_values(condition)


def get_condition_order(condition: str) -> list:
    """
    Get logical ordering for a condition's values.

    Args:
        condition: Condition name

    Returns
    -------
        Ordered list of condition values
    """
    orderings = {
        "overlap": [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5],
        "egress": [-45, -30, -15, -7.5, 0, 7.5, 15, 30, 45],
        "temporal": [0, 1, 2, 3, 4, 5],
        "mass": [0.6, 1.0, 1.4],
        "size": [0.71, 1.0, 1.4],
        "caps_group": ["low", "mid-low", "mid-high", "high"],
    }

    return orderings.get(condition, [])


def compute_confidence_interval(
    data: pd.Series, ci_type: str = "sem", config: AnalysisConfig = None
) -> float:
    """
    Compute confidence interval value for error bars.

    Args:
        data: Data series
        ci_type: Type of CI ('sem', '95ci', 'std')
        config: AnalysisConfig instance

    Returns
    -------
        CI value (scalar)
    """
    if config is None:
        config = AnalysisConfig()

    if ci_type not in config.CI_MULTIPLIERS:
        ci_type = config.CI_TYPE

    if ci_type == "sem":
        return data.sem() * config.CI_MULTIPLIERS["sem"]
    elif ci_type == "95ci":
        return data.sem() * config.CI_MULTIPLIERS["95ci"]
    elif ci_type == "std":
        return data.std() * config.CI_MULTIPLIERS["std"]
    else:
        return data.sem()


def compute_grouped_statistics(
    df: pd.DataFrame,
    metric: str,
    group_by: str | list[str],
    ci_type: str = "sem",
    config: AnalysisConfig = None,
) -> pd.DataFrame:
    """
    Compute grouped statistics (mean, CI, count) for plotting.

    Args:
        df: DataFrame containing data
        metric: Metric column name
        group_by: Column(s) to group by
        ci_type: Type of confidence interval
        config: AnalysisConfig instance

    Returns
    -------
        DataFrame with columns: [group_by columns], 'mean', 'ci', 'count'
    """
    if config is None:
        config = AnalysisConfig()

    # Compute statistics
    grouped = df.groupby(group_by)[metric]

    stats = pd.DataFrame(
        {
            "mean": grouped.mean(),
            "ci": grouped.apply(
                lambda x: compute_confidence_interval(x, ci_type, config)
            ),
            "count": grouped.count(),
            "median": grouped.median(),
            "std": grouped.std(),
        }
    ).reset_index()

    return stats


def filter_by_endpoint_separation(
    df: pd.DataFrame,
    aligned_col: str = "physics_aligned_x",
    violating_col: str = "physics_violating_x",
    threshold: float = 0.01,
) -> pd.DataFrame:
    """
    Filter trials based on endpoint separation.

    Useful for selecting trials where error_from_physics is in directional mode.

    Args:
        df: DataFrame to filter
        aligned_col: Column with physics-aligned x-coordinates
        violating_col: Column with physics-violating x-coordinates
        threshold: Minimum separation threshold (default: 0.01 = 10mm)

    Returns
    -------
        Filtered DataFrame
    """
    if aligned_col not in df.columns or violating_col not in df.columns:
        return df

    separation = np.abs(df[aligned_col] - df[violating_col])
    return df[separation >= threshold].copy()


def format_axis_labels(
    ax: plt.Axes,
    x_label: str,
    y_label: str,
    title: str = None,
    config: AnalysisConfig = None,
):
    """
    Apply consistent axis formatting.

    Args:
        ax: Matplotlib axis object
        x_label: X-axis label
        y_label: Y-axis label
        title: Plot title (optional)
        config: AnalysisConfig instance
    """
    if config is None:
        config = AnalysisConfig()

    ax.set_xlabel(x_label, fontsize=11, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=11, fontweight="bold")

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")

    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def format_condition_label(condition: str) -> str:
    """
    Format condition name for display.

    Args:
        condition: Raw condition name (e.g., 'error_from_physics')

    Returns
    -------
        Formatted label (e.g., 'Error from Physics')
    """
    # Remove underscores and capitalize
    label = condition.replace("_", " ").title()

    # Special cases
    replacements = {"Caps": "CAPS", "Rt": "RT", "Pdf": "PDF"}

    for old, new in replacements.items():
        label = label.replace(old, new)

    return label


def get_descriptive_statistics(
    df: pd.DataFrame, metrics: list[str], groupby: str | None = None
) -> pd.DataFrame:
    """
    Compute descriptive statistics for metrics.

    Args:
        df: DataFrame containing data
        metrics: List of metric column names
        groupby: Optional grouping variable

    Returns
    -------
        DataFrame with descriptive statistics
    """
    if groupby:
        stats = df.groupby(groupby)[metrics].agg(
            ["mean", "median", "std", "sem", "min", "max", "count"]
        )
        stats = stats.round(3)
    else:
        stats = df[metrics].agg(["mean", "median", "std", "sem", "min", "max", "count"])
        stats = stats.round(3)

    return stats


def check_condition_availability(
    df: pd.DataFrame, condition: str, min_observations: int = 10
) -> bool:
    """
    Check if a condition has sufficient data for analysis.

    Args:
        df: DataFrame to check
        condition: Condition column name
        min_observations: Minimum number of observations required

    Returns
    -------
        True if condition has sufficient data
    """
    if condition not in df.columns:
        return False

    return df[condition].notna().sum() >= min_observations


def get_available_conditions(
    df: pd.DataFrame, conditions: list[str], min_observations: int = 10
) -> list[str]:
    """
    Get list of conditions with sufficient data.

    Args:
        df: DataFrame to check
        conditions: List of condition names to check
        min_observations: Minimum number of observations

    Returns
    -------
        List of available condition names
    """
    return [
        cond
        for cond in conditions
        if check_condition_availability(df, cond, min_observations)
    ]


# Slow trial path numbers (from trial_metadata.csv mapping)
# These are the last 7 trials in v5 with fixed_speed_factor=0.5
SLOW_TRIAL_PATH_NUMBERS = [74, 75, 76, 77, 78, 79, 80]


def mark_slow_trials(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mark slow trials in v5 data based on path_number.

    Slow trials are path_numbers 74-80 which correspond to:
    - path 74-79: egress_only_slow (6 trials)
    - path 80: size_x_mass_slow (1 trial)

    These trials have fixed_speed_factor=0.5 and should be analyzed separately.

    Args:
        df: DataFrame with 'path_number' column

    Returns
    -------
        DataFrame with added 'is_slow_trial' boolean column
    """
    df = df.copy()

    if "path_number" in df.columns:
        df["is_slow_trial"] = df["path_number"].isin(SLOW_TRIAL_PATH_NUMBERS)
    else:
        # Fallback: assume no slow trials if path_number doesn't exist
        df["is_slow_trial"] = False

    return df


def filter_slow_trials(df: pd.DataFrame, exclude_slow: bool = True) -> pd.DataFrame:
    """
    Filter slow trials from v5 data.

    Args:
        df: DataFrame with 'path_number' column
        exclude_slow: If True, exclude slow trials; if False, include only slow trials

    Returns
    -------
        Filtered DataFrame
    """
    df = mark_slow_trials(df)

    if exclude_slow:
        # Exclude slow trials (for main analysis pipeline)
        filtered = df[~df["is_slow_trial"]].copy()
        n_excluded = df["is_slow_trial"].sum()
        if n_excluded > 0:
            print(
                f"Excluded {n_excluded} slow trials (path_numbers {SLOW_TRIAL_PATH_NUMBERS})"
            )
    else:
        # Include only slow trials (for separate slow trial analysis)
        filtered = df[df["is_slow_trial"]].copy()
        n_included = filtered.shape[0]
        if n_included > 0:
            print(
                f"Selected {n_included} slow trials (path_numbers {SLOW_TRIAL_PATH_NUMBERS})"
            )

    return filtered


def load_v5_human_data(
    exclude_slow_trials: bool = True, data_file: str = None
) -> pd.DataFrame:
    """
    Load v5 human data with optional slow trial filtering.

    Args:
        exclude_slow_trials: If True, exclude slow trials from the data
        data_file: Path to data file (default: PROJECT_ROOT/data/human_v5/human_data_cleaned.csv)

    Returns
    -------
        DataFrame with v5 human data
    """
    from pathlib import Path

    if data_file is None:
        # Get project root (4 levels up from this file)
        project_root = Path(__file__).parent.parent.parent
        data_file = project_root / "data" / "human_v5" / "human_data_cleaned.csv"
    else:
        data_file = Path(data_file)

    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    df = pd.read_csv(data_file)
    print(f"Loaded {len(df)} rows from {data_file.name}")

    if exclude_slow_trials:
        df = filter_slow_trials(df, exclude_slow=True)

    return df


def get_v5_metric_config(metric_name: str) -> dict:
    """
    Get standardized metric configuration for v5 error metrics.

    Args:
        metric_name: Short metric name (e.g., 'error_raw', 'error_zscore')

    Returns
    -------
        Dictionary with column, label, ylabel, and reference_lines
    """
    METRICS = {
        "error_raw": {
            "column": "error_raw_directional",
            "label": "Raw Directional Error",
            "ylabel": "Directional Error (normalized units)",
            "reference_lines": [
                {
                    "value": 0,
                    "style": "--",
                    "color": "black",
                    "alpha": 0.7,
                    "label": "Baseline (0)",
                },
                {
                    "value": 1,
                    "style": ":",
                    "color": "green",
                    "alpha": 0.5,
                    "label": "C-D Separation",
                },
            ],
        },
        "error_zscore": {
            "column": "error_raw_directional_zscore",
            "label": "Z-Scored Error (Condition)",
            "ylabel": "Error (z-score within egress level)",
            "reference_lines": [
                {
                    "value": 0,
                    "style": "--",
                    "color": "black",
                    "alpha": 0.7,
                    "label": "Population Mean (0)",
                },
                {
                    "value": 1,
                    "style": ":",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "+1 SD",
                },
                {
                    "value": -1,
                    "style": ":",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "-1 SD",
                },
            ],
        },
        "error_zscore_participant": {
            "column": "error_raw_directional_zscore_participant",
            "label": "Z-Scored Error (Participant)",
            "ylabel": "Error (z-score within participant)",
            "reference_lines": [
                {
                    "value": 0,
                    "style": "--",
                    "color": "black",
                    "alpha": 0.7,
                    "label": "Participant Mean (0)",
                },
                {
                    "value": 1,
                    "style": ":",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "+1 SD",
                },
                {
                    "value": -1,
                    "style": ":",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "-1 SD",
                },
            ],
        },
        "error_normalized": {
            "column": "error_normalized_catch",
            "label": "Normalized Error",
            "ylabel": "Error (normalized to C-D separation)",
            "reference_lines": [
                {
                    "value": 0,
                    "style": "--",
                    "color": "black",
                    "alpha": 0.7,
                    "label": "At Physics-Aligned (0)",
                },
                {
                    "value": 1,
                    "style": "--",
                    "color": "green",
                    "alpha": 0.5,
                    "label": "At Physics-Violating (1)",
                },
            ],
        },
        "abs_error": {
            "column": "abs_error_raw_directional",
            "label": "Absolute Error",
            "ylabel": "Absolute Directional Error",
            "reference_lines": [
                {
                    "value": 0,
                    "style": "--",
                    "color": "black",
                    "alpha": 0.7,
                    "label": "Perfect (0)",
                }
            ],
        },
        "confidence": {
            "column": "slider.response",
            "label": "Confidence",
            "ylabel": "Confidence Rating (1-5)",
            "ylim": (0.8, 5.2),
            "reference_lines": [
                {
                    "value": 3,
                    "style": "--",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "Neutral (3)",
                }
            ],
        },
        "reaction_time": {
            # NOTE: Use reaction_time (physics prediction time: start click -> catch click)
            # NOT slider.rt (confidence rating time: how long to move the slider)
            "column": "reaction_time",
            "label": "Reaction Time",
            "ylabel": "Reaction Time (seconds)",
            "reference_lines": [],
        },
        "reaction_time_zscore": {
            # NOTE: Use reaction_time_zscore (z-scored physics prediction time)
            # NOT slider.rt_zscore (z-scored confidence rating time)
            "column": "reaction_time_zscore",
            "label": "Z-Scored Reaction Time",
            "ylabel": "Reaction Time (z-score)",
            "reference_lines": [
                {
                    "value": 0,
                    "style": "--",
                    "color": "black",
                    "alpha": 0.7,
                    "label": "Mean (0)",
                },
                {
                    "value": 1,
                    "style": ":",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "+1 SD",
                },
                {
                    "value": -1,
                    "style": ":",
                    "color": "gray",
                    "alpha": 0.5,
                    "label": "-1 SD",
                },
            ],
        },
    }

    if metric_name in METRICS:
        return METRICS[metric_name]
    else:
        # Try to match column name directly
        for key, config in METRICS.items():
            if config["column"] == metric_name:
                return config

        # Return generic config
        return {
            "column": metric_name,
            "label": format_condition_label(metric_name),
            "ylabel": metric_name,
            "reference_lines": [],
        }


def get_v5_scale_config(include_k3: bool = False) -> list[dict]:
    """
    Get scale configurations for v5 analysis.

    Args:
        include_k3: If True, include HQ-K3 (3-cluster solution). Default False.
                   K=3 is exploratory and results in a very small High HQ group (n=6).
                   Use --include-k3 CLI argument when needed.

    Returns
    -------
        List of dictionaries with name, group_col, and prefix for each scale
    """
    configs = [
        {"name": "CAPS", "group_col": "caps_group", "prefix": "01_caps"},
        {"name": "PDI", "group_col": "pdi_group", "prefix": "02_pdi"},
        {"name": "SPQ", "group_col": "spq_group", "prefix": "03_spq"},
    ]

    if include_k3:
        configs.append({"name": "HQ-K3", "group_col": "HQ_k3", "prefix": "07_hq_k3"})

    return configs


def add_v5_reference_lines(ax: plt.Axes, metric_config: dict):
    """
    Add reference lines to plot based on v5 metric configuration.

    Args:
        ax: Matplotlib axis object
        metric_config: Dictionary from get_v5_metric_config()
    """
    for ref_line in metric_config.get("reference_lines", []):
        ax.axhline(
            y=ref_line["value"],
            color=ref_line.get("color", "gray"),
            linestyle=ref_line.get("style", "--"),
            alpha=ref_line.get("alpha", 0.5),
            linewidth=1.5,
            label=ref_line.get("label", ""),
        )


def get_endpoint_separation_lookup() -> dict:
    """
    Get precomputed endpoint separations from batch_data by physics conditions.

    The batch_data contains correct endpoint positions for each physics condition.
    This lookup provides mean endpoint separation for PURE subcondition manipulations
    (only one manipulation varied, all others at baseline).

    For egress subcondition: Only includes paths where mass=1, size=1, temporal=0, overlap=1.
    This ensures egress=0 has endpoint separation = 0 (no manipulation = no separation).

    Returns
    -------
        Dictionary mapping subcondition values to mean endpoint separations.
        Keys are tuples of (subcond_name, subcond_value).
    """
    from pathlib import Path

    # Load batch data
    batch_file = (
        Path(__file__).parent.parent.parent / "data" / "task_v5" / "batch_data.npy"
    )
    if not batch_file.exists():
        return {}

    batch_data = np.load(batch_file, allow_pickle=True)

    # Group by physics conditions and compute mean separations
    # Only include PURE subcondition paths (all other manipulations at baseline)
    condition_seps = {}
    for path_dict in batch_data:
        physics = path_dict.get("physics_conditions", {})
        B_catch = path_dict["B_catch_pos"][0]
        D_catch = path_dict["D_catch_pos"][0]
        sep = abs(D_catch - B_catch)

        # Get physics conditions
        egress = physics.get("egress", 0)
        overlap = physics.get("overlap", 1)
        temporal = physics.get("temporal", 0)
        mass = physics.get("mass", 1)
        size = physics.get("size", 1)

        # For PURE egress paths: all other manipulations at baseline
        # (mass=1, size=1, temporal=0, overlap=1)
        is_pure_egress = (
            abs(mass - 1.0) < 0.01
            and abs(size - 1.0) < 0.01
            and abs(temporal) < 0.01
            and abs(overlap - 1.0) < 0.01
        )

        if is_pure_egress:
            key = ("egress", egress)
            if key not in condition_seps:
                condition_seps[key] = []
            condition_seps[key].append(sep)

    # Convert to mean values
    return {k: np.mean(v) for k, v in condition_seps.items()}


# Cache the lookup to avoid reloading batch_data
_ENDPOINT_SEPARATION_LOOKUP = None


def _get_cached_endpoint_lookup() -> dict:
    """Get cached endpoint separation lookup."""
    global _ENDPOINT_SEPARATION_LOOKUP
    if _ENDPOINT_SEPARATION_LOOKUP is None:
        _ENDPOINT_SEPARATION_LOOKUP = get_endpoint_separation_lookup()
    return _ENDPOINT_SEPARATION_LOOKUP


def compute_endpoint_position_for_metric(
    df: pd.DataFrame, metric_name: str, subcond_col: str, subcond_value: Any
) -> float | None:
    """
    Compute the aligned endpoint position for a given metric and subcondition value.

    The endpoint position is transformed according to the metric type:
    - error_raw / abs_error: Raw |D - B| separation from batch_data
    - error_zscore: Z-scored version using same group's error stats
    - error_normalized: Always 1.0 (by definition)

    NOTE: For egress subcondition, endpoint separations are looked up from batch_data
    based on the egress value, not from the dataframe columns (which may be incorrect).

    Args:
        df: DataFrame with error columns for z-score computation
        metric_name: Short metric name ('error_raw', 'error_zscore', 'error_normalized', 'abs_error')
        subcond_col: Column name for subcondition values
        subcond_value: The specific subcondition value to compute for

    Returns
    -------
        Aligned endpoint position in the metric's coordinate system, or None if invalid
    """
    # Filter to this subcondition value
    df_val = df[df[subcond_col] == subcond_value]

    if len(df_val) == 0:
        return None

    # Use batch_data lookup for egress subcondition to get correct endpoint separation
    lookup = _get_cached_endpoint_lookup()
    lookup_key = (subcond_col, subcond_value)

    if lookup_key in lookup:
        aligned_raw = lookup[lookup_key]
    elif (
        "physics_aligned_x" in df_val.columns
        and "physics_violating_x" in df_val.columns
    ):
        # Fallback to dataframe columns for non-egress subconditions
        aligned_raw = np.abs(
            df_val["physics_aligned_x"] - df_val["physics_violating_x"]
        ).mean()
    else:
        return None

    if metric_name in ["error_raw", "abs_error"]:
        # Use raw endpoint separation
        return aligned_raw

    elif metric_name == "error_normalized":
        # Normalized metric: aligned endpoint is always 1.0 by definition
        return 1.0

    elif metric_name == "error_zscore":
        # Z-score the endpoint position using same group's error stats
        if "error_raw_directional" not in df_val.columns:
            return None

        raw_errors = df_val["error_raw_directional"].dropna()
        if len(raw_errors) == 0:
            return None

        mean_error = raw_errors.mean()
        std_error = raw_errors.std()

        if std_error == 0 or pd.isna(std_error):
            return None

        # Convert aligned position to z-score units
        aligned_zscore = (aligned_raw - mean_error) / std_error
        return aligned_zscore

    return None


def add_endpoint_reference_lines(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric_name: str,
    subcond_col: str,
    subcond_values: list,
    x_positions: list = None,
    box_width: float = 0.8,
    show_legend_entries: bool = True,
):
    """
    Add aligned/violating endpoint reference lines to error metric plots.

    Draws:
    - Dashed black line at y=0 (violating endpoint)
    - Solid blue line segments at computed aligned endpoint positions per x-value

    Args:
        ax: Matplotlib axis object
        df: DataFrame with physics_aligned_x, physics_violating_x columns
        metric_name: Short metric name ('error_raw', 'error_zscore', 'error_normalized', 'abs_error')
        subcond_col: Column name for subcondition values (x-axis grouping)
        subcond_values: List of subcondition values in plot order
        x_positions: Optional list of x-axis positions for each subcondition value.
                     If None, uses 0, 1, 2, ... (standard categorical positions)
        box_width: Width of each category for drawing line segments
        show_legend_entries: Whether to add legend entries for the lines
    """
    # Only apply to error metrics
    if metric_name not in [
        "error_raw",
        "error_zscore",
        "error_normalized",
        "abs_error",
    ]:
        return

    # Use default positions if not provided
    if x_positions is None:
        x_positions = list(range(len(subcond_values)))

    # Draw violating endpoint line at y=0
    ax.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Violating Endpoint (0)" if show_legend_entries else "",
        zorder=1,
    )

    # Compute and draw aligned endpoint lines for each subcondition value
    aligned_positions = {}
    for val in subcond_values:
        aligned_pos = compute_endpoint_position_for_metric(
            df, metric_name, subcond_col, val
        )
        if aligned_pos is not None:
            aligned_positions[val] = aligned_pos

    # Draw aligned endpoint line segments
    first_segment = True
    for i, val in enumerate(subcond_values):
        if val not in aligned_positions:
            continue

        x_center = x_positions[i]
        x_start = x_center - box_width / 2
        x_end = x_center + box_width / 2
        y_val = aligned_positions[val]

        # Add label only for first segment
        label = "Aligned Endpoint" if (first_segment and show_legend_entries) else ""

        ax.plot(
            [x_start, x_end],
            [y_val, y_val],
            color="blue",
            linestyle="-",
            linewidth=3,
            alpha=0.6,
            label=label,
            zorder=2,
        )
        first_segment = False


def add_endpoint_reference_lines_grouped(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric_name: str,
    subcond_col: str,
    subcond_values: list,
    n_groups: int = 2,
    group_spacing: float = 3.0,
    show_legend_entries: bool = True,
):
    """
    Add aligned/violating endpoint reference lines for grouped box plots (e.g., HQ × Egress).

    Like add_endpoint_reference_lines but handles multiple groups per x-category.

    Args:
        ax: Matplotlib axis object
        df: DataFrame with physics_aligned_x, physics_violating_x columns
        metric_name: Short metric name
        subcond_col: Column name for subcondition values
        subcond_values: List of subcondition values in plot order
        n_groups: Number of groups per subcondition value
        group_spacing: Spacing between subcondition categories
        show_legend_entries: Whether to add legend entries
    """
    if metric_name not in [
        "error_raw",
        "error_zscore",
        "error_normalized",
        "abs_error",
    ]:
        return

    # Draw violating endpoint line at y=0
    ax.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Violating Endpoint (0)" if show_legend_entries else "",
        zorder=1,
    )

    # Compute and draw aligned endpoint lines spanning all groups for each subcondition
    first_segment = True
    for i, val in enumerate(subcond_values):
        aligned_pos = compute_endpoint_position_for_metric(
            df, metric_name, subcond_col, val
        )
        if aligned_pos is None:
            continue

        # Calculate x span to cover all groups in this category
        x_start = i * group_spacing - 0.5
        x_end = i * group_spacing + (n_groups - 1) + 0.5

        label = "Aligned Endpoint" if (first_segment and show_legend_entries) else ""

        ax.plot(
            [x_start, x_end],
            [aligned_pos, aligned_pos],
            color="blue",
            linestyle="-",
            linewidth=3,
            alpha=0.6,
            label=label,
            zorder=2,
        )
        first_segment = False


def add_endpoint_reference_lines_continuous(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric_name: str,
    subcond_col: str,
    show_legend_entries: bool = True,
):
    """
    Add aligned/violating endpoint reference lines for continuous x-axis plots (summary plots).

    Draws:
    - Dashed black line at y=0 (violating endpoint)
    - Blue line/markers showing aligned endpoint positions at each x value

    Args:
        ax: Matplotlib axis object
        df: DataFrame with physics_aligned_x, physics_violating_x columns
        metric_name: Short metric name
        subcond_col: Column name for subcondition values (x-axis)
        show_legend_entries: Whether to add legend entries
    """
    if metric_name not in [
        "error_raw",
        "error_zscore",
        "error_normalized",
        "abs_error",
    ]:
        return

    # Get unique subcondition values
    subcond_values = sorted(df[subcond_col].dropna().unique())
    if len(subcond_values) == 0:
        return

    # Draw violating endpoint line at y=0
    ax.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Violating Endpoint (0)" if show_legend_entries else "",
        zorder=1,
    )

    # Compute aligned endpoint positions for each subcondition value
    x_vals = []
    y_vals = []
    for val in subcond_values:
        aligned_pos = compute_endpoint_position_for_metric(
            df, metric_name, subcond_col, val
        )
        if aligned_pos is not None:
            x_vals.append(val)
            y_vals.append(aligned_pos)

    # Draw aligned endpoint as a stepped line connecting the points
    if len(x_vals) > 0:
        ax.plot(
            x_vals,
            y_vals,
            color="blue",
            linestyle="-",
            linewidth=2,
            alpha=0.6,
            marker="s",
            markersize=6,
            label="Aligned Endpoint" if show_legend_entries else "",
            zorder=2,
        )


def plot_subcondition_summary(
    df: pd.DataFrame,
    subcondition: str,
    metric_name: str,
    scale_col: str,
    ax: plt.Axes = None,
    include_baseline: bool = True,
    add_endpoint_lines: bool = True,
) -> plt.Axes:
    """
    Plot summary line plot showing group means across subcondition levels.

    Args:
        df: DataFrame with trial-level data
        subcondition: Subcondition column (e.g., 'egress', 'overlap')
        metric_name: Short metric name (e.g., 'error_raw', 'error_zscore')
        scale_col: Scale grouping column (e.g., 'caps_group', 'pdi_group')
        ax: Optional matplotlib axis
        include_baseline: Whether to include baseline (0) values
        add_endpoint_lines: Whether to add aligned/violating endpoint reference lines

    Returns
    -------
        Matplotlib axis with summary plot
    """
    metric_config = get_v5_metric_config(metric_name)
    metric_col = metric_config["column"]

    # Filter data
    # For single subconditions, include no_manipulation catch trials (value=0) for context
    single_subconditions = ["egress", "overlap", "temporal", "mass", "size"]
    if (
        "+" not in subcondition
        and subcondition in single_subconditions
        and include_baseline
    ):
        # Include both the specific subcondition AND no_manipulation catch trials
        df_sub = df[
            (df["subcondition"] == subcondition)
            | ((df["subcondition"] == "no_manipulation") & (df[subcondition] == 0))
        ].copy()
    else:
        df_sub = df[df["subcondition"] == subcondition].copy()

    if not include_baseline:
        # Exclude baseline values (e.g., egress=0) if explicitly requested
        if subcondition in df_sub.columns:
            df_sub = df_sub[df_sub[subcondition] != 0].copy()

    if len(df_sub) == 0 or metric_col not in df_sub.columns:
        return ax

    # Filter to scale group
    if scale_col not in df_sub.columns or df_sub[scale_col].isna().all():
        return ax

    df_sub = df_sub[df_sub[scale_col].notna()].copy()

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    # Compute grouped statistics
    stats = (
        df_sub.groupby([subcondition, scale_col])[metric_col]
        .agg(["mean", "sem", "count"])
        .reset_index()
    )

    # Plot each group
    groups = stats[scale_col].unique()
    colors = sns.color_palette("Set2", len(groups))

    for i, group in enumerate(groups):
        group_data = stats[stats[scale_col] == group].sort_values(subcondition)

        ax.errorbar(
            group_data[subcondition],
            group_data["mean"],
            yerr=group_data["sem"] * 1.96,  # 95% CI
            label=f"{group} (n={group_data['count'].sum()})",
            marker="o",
            markersize=8,
            capsize=4,
            capthick=2,
            linewidth=2,
            color=colors[i],
        )

    # Add endpoint reference lines for error metrics
    if add_endpoint_lines and metric_name in [
        "error_raw",
        "error_zscore",
        "error_normalized",
        "abs_error",
    ]:
        add_endpoint_reference_lines_continuous(ax, df_sub, metric_name, subcondition)
    else:
        # Add standard reference lines for non-error metrics
        add_v5_reference_lines(ax, metric_config)

    # Formatting
    ax.set_xlabel(f"{subcondition.capitalize()} Level", fontsize=11, fontweight="bold")
    ax.set_ylabel(metric_config["ylabel"], fontsize=11, fontweight="bold")
    ax.set_title(
        f"{metric_config['label']} by {subcondition.capitalize()} Level",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    return ax


def add_trend_annotation(
    ax: plt.Axes,
    trend_results: dict,
    anova_results: dict = None,
    position: str = "top_left",
    fontsize: int = 10,
):
    """
    Add trend and ANOVA annotation text box to plot.

    Args:
        ax: Matplotlib axis object
        trend_results: Dictionary from compute_linear_trend() with keys:
                      'r', 'p', 'sig_marker', 'slope', 'success'
        anova_results: Optional dictionary from run_mixed_anova_subcondition() with:
                      'subcond_effect' (F, p, df_num, df_den, sig_marker)
                      'group_effect' (t, p, sig_marker)
        position: Text position ('top_left', 'top_right', 'top_center')
        fontsize: Font size for annotation text
    """
    lines = []

    # Add ANOVA result if available
    if anova_results and "subcond_effect" in anova_results:
        se = anova_results["subcond_effect"]
        lines.append(
            f"Level effect: F({se['df_num']:.0f},{se['df_den']:.0f})={se['F']:.2f}, "
            f"p={se['p']:.3f}{se['sig_marker']}"
        )

    if anova_results and "group_effect" in anova_results:
        ge = anova_results["group_effect"]
        lines.append(
            f"HQ effect: t={ge['t']:.2f}, p={ge['p']:.3f}{ge['sig_marker']}, d={ge['cohens_d']:.2f}"
        )

    # Add trend result
    if trend_results and trend_results.get("success", False):
        lines.append(
            f"Linear trend: r={trend_results['r']:.2f}, p={trend_results['p']:.3f}{trend_results['sig_marker']}"
        )

    if not lines:
        return

    text = "\n".join(lines)

    # Position mapping
    pos_map = {
        "top_left": (0.02, 0.98),
        "top_right": (0.98, 0.98),
        "top_center": (0.5, 0.98),
        "bottom_left": (0.02, 0.02),
        "bottom_right": (0.98, 0.02),
    }

    ha_map = {
        "top_left": "left",
        "top_right": "right",
        "top_center": "center",
        "bottom_left": "left",
        "bottom_right": "right",
    }

    va_map = {
        "top_left": "top",
        "top_right": "top",
        "top_center": "top",
        "bottom_left": "bottom",
        "bottom_right": "bottom",
    }

    x, y = pos_map.get(position, (0.02, 0.98))
    ha = ha_map.get(position, "left")
    va = va_map.get(position, "top")

    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=fontsize,
        verticalalignment=va,
        horizontalalignment=ha,
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="gray"
        ),
        fontfamily="monospace",
    )


def add_hq_comparison_brackets(
    ax: plt.Axes,
    hq_comparisons: "pd.DataFrame",
    x_positions: list[float] = None,
    n_groups: int = 2,
    box_width: float = 0.8,
    show_ns: bool = False,
    bracket_height_fraction: float = 0.05,
    fontsize: int = 12,
):
    """
    Add significance brackets between HQ groups at each subcondition level.

    Args:
        ax: Matplotlib axis object
        hq_comparisons: DataFrame from run_hq_comparisons_by_level() with columns:
                       'level', 'sig_marker', 'p_corrected', 'significant'
        x_positions: List of x-axis positions for each level (default: 0, 1, 2, ...)
        n_groups: Number of groups per level (default: 2)
        box_width: Width of each box group
        show_ns: Whether to show "ns" for non-significant comparisons
        bracket_height_fraction: Height of bracket as fraction of y-range
        fontsize: Font size for significance markers
    """
    if hq_comparisons is None or len(hq_comparisons) == 0:
        return

    # Get y-axis limits for bracket positioning
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    # Bracket parameters
    bracket_height = y_range * bracket_height_fraction
    text_offset = y_range * 0.02

    # Default x positions
    levels = hq_comparisons["level"].tolist()
    if x_positions is None:
        x_positions = list(range(len(levels)))

    # For seaborn boxplots with hue, boxes are offset within each x position
    # With 2 groups, they are at x - 0.2 and x + 0.2
    group_offset = box_width / (2 * n_groups)

    for i, row in hq_comparisons.iterrows():
        level = row["level"]
        sig_marker = row["sig_marker"]
        significant = row.get("significant", False)

        # Skip non-significant if not showing ns
        if not significant and not show_ns:
            continue

        # Find x position for this level
        try:
            level_idx = levels.index(level)
            x_center = x_positions[level_idx]
        except (ValueError, IndexError):
            continue

        # Calculate bracket positions
        x_left = x_center - group_offset
        x_right = x_center + group_offset

        # Find the maximum y value in this region to place bracket above
        # Get data within this x region
        y_top = y_max - y_range * 0.1  # Default: 10% from top

        # Draw bracket
        bracket_y = y_top

        # Horizontal line
        ax.plot(
            [x_left, x_right],
            [bracket_y, bracket_y],
            color="black",
            linewidth=1.5,
            clip_on=False,
        )

        # Vertical ticks
        tick_height = bracket_height * 0.3
        ax.plot(
            [x_left, x_left],
            [bracket_y, bracket_y - tick_height],
            color="black",
            linewidth=1.5,
            clip_on=False,
        )
        ax.plot(
            [x_right, x_right],
            [bracket_y, bracket_y - tick_height],
            color="black",
            linewidth=1.5,
            clip_on=False,
        )

        # Significance marker text
        ax.text(
            (x_left + x_right) / 2,
            bracket_y + text_offset,
            sig_marker if sig_marker != "ns" or show_ns else "",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
        )


def add_significance_brackets_to_boxplot(
    ax: plt.Axes,
    hq_comparisons: "pd.DataFrame",
    subcond_values: list,
    y_offset_fraction: float = 0.92,
    show_ns: bool = False,
    fontsize: int = 14,
):
    """
    Add significance brackets to a seaborn boxplot with HQ hue.

    Simplified version that works with standard seaborn boxplot layout.

    Args:
        ax: Matplotlib axis object
        hq_comparisons: DataFrame from run_hq_comparisons_by_level()
        subcond_values: List of subcondition values in x-axis order
        y_offset_fraction: Vertical position as fraction of y-range (0.9 = 90% up)
        show_ns: Whether to show "ns" for non-significant comparisons
        fontsize: Font size for significance markers
    """
    if hq_comparisons is None or len(hq_comparisons) == 0:
        return

    # Get y-axis limits
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    bracket_y = y_min + y_range * y_offset_fraction

    # Bracket parameters
    tick_height = y_range * 0.015
    text_offset = y_range * 0.01

    for i, val in enumerate(subcond_values):
        # Find comparison for this level
        level_comp = hq_comparisons[hq_comparisons["level"] == val]

        if len(level_comp) == 0:
            continue

        row = level_comp.iloc[0]
        sig_marker = row["sig_marker"]
        significant = row.get("significant", False)

        # Skip non-significant if not showing ns
        if not significant and not show_ns:
            continue

        # For seaborn boxplots with 2 hue groups, offset is typically 0.2
        x_left = i - 0.2
        x_right = i + 0.2

        # Draw bracket
        ax.plot(
            [x_left, x_right],
            [bracket_y, bracket_y],
            color="black",
            linewidth=1.2,
            clip_on=False,
        )

        # Vertical ticks
        ax.plot(
            [x_left, x_left],
            [bracket_y, bracket_y - tick_height],
            color="black",
            linewidth=1.2,
            clip_on=False,
        )
        ax.plot(
            [x_right, x_right],
            [bracket_y, bracket_y - tick_height],
            color="black",
            linewidth=1.2,
            clip_on=False,
        )

        # Significance marker
        display_marker = sig_marker if sig_marker != "ns" else ("ns" if show_ns else "")
        if display_marker:
            ax.text(
                i,  # Center of bracket
                bracket_y + text_offset,
                display_marker,
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
            )


def add_variance_brackets_to_boxplot(
    ax: plt.Axes,
    hq_comparisons: "pd.DataFrame",
    subcond_values: list,
    y_offset_fraction: float = 0.85,
    show_ns: bool = False,
    fontsize: int = 12,
):
    """
    Add variance comparison brackets (Levene's test) to a seaborn boxplot with HQ hue.

    Similar to add_significance_brackets_to_boxplot but for variance comparisons.
    Uses dashed lines and different color to distinguish from mean comparisons.

    Args:
        ax: Matplotlib axis object
        hq_comparisons: DataFrame from run_hq_comparisons_by_level()
                        Must have 'levene_sig_marker' and 'levene_significant' columns
        subcond_values: List of subcondition values in x-axis order
        y_offset_fraction: Vertical position as fraction of y-range (0.85 = 85% up)
        show_ns: Whether to show "ns" for non-significant comparisons
        fontsize: Font size for significance markers
    """
    if hq_comparisons is None or len(hq_comparisons) == 0:
        return

    # Check if Levene's test results are present
    if "levene_sig_marker" not in hq_comparisons.columns:
        return

    # Get y-axis limits
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    bracket_y = y_min + y_range * y_offset_fraction

    # Bracket parameters
    tick_height = y_range * 0.012
    text_offset = y_range * 0.008

    # Color for variance brackets (orange/amber to distinguish from mean brackets)
    var_color = "#D95F02"  # Orange

    for i, val in enumerate(subcond_values):
        # Find comparison for this level
        level_comp = hq_comparisons[hq_comparisons["level"] == val]

        if len(level_comp) == 0:
            continue

        row = level_comp.iloc[0]
        sig_marker = row.get("levene_sig_marker", "ns")
        significant = row.get("levene_significant", False)

        # Skip non-significant if not showing ns
        if not significant and not show_ns:
            continue

        # For seaborn boxplots with 2 hue groups, offset is typically 0.2
        x_left = i - 0.2
        x_right = i + 0.2

        # Draw bracket (dashed line for variance)
        ax.plot(
            [x_left, x_right],
            [bracket_y, bracket_y],
            color=var_color,
            linewidth=1.2,
            linestyle="--",
            clip_on=False,
        )

        # Vertical ticks
        ax.plot(
            [x_left, x_left],
            [bracket_y, bracket_y - tick_height],
            color=var_color,
            linewidth=1.2,
            linestyle="--",
            clip_on=False,
        )
        ax.plot(
            [x_right, x_right],
            [bracket_y, bracket_y - tick_height],
            color=var_color,
            linewidth=1.2,
            linestyle="--",
            clip_on=False,
        )

        # Significance marker with "V:" prefix for variance
        display_marker = sig_marker if sig_marker != "ns" else ("ns" if show_ns else "")
        if display_marker:
            ax.text(
                i,  # Center of bracket
                bracket_y + text_offset,
                f"V:{display_marker}",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
                color=var_color,
            )


def add_pairwise_level_brackets(
    ax: plt.Axes,
    pairwise_comparisons: "pd.DataFrame",
    subcond_values: list,
    y_start_fraction: float = 0.75,
    max_brackets: int = 6,
    show_ns: bool = False,
    fontsize: int = 12,
    color: str = "dimgray",
):
    """
    Add significance brackets for pairwise level comparisons to boxplot.

    Draws horizontal brackets spanning between subcondition levels (x-positions)
    to show which levels differ significantly from each other.

    Args:
        ax: Matplotlib axis object
        pairwise_comparisons: DataFrame from run_all_pairwise_level_comparisons()
                              Must have columns: level1, level2, p_corrected, sig_marker, significant
        subcond_values: List of subcondition values in x-axis order (sorted)
        y_start_fraction: Starting vertical position as fraction of y-range (0.75 = 75% up)
        max_brackets: Maximum number of brackets to show (prioritizes most significant)
        show_ns: Whether to show non-significant comparisons
        fontsize: Font size for significance markers
        color: Color for brackets and text
    """
    if pairwise_comparisons is None or len(pairwise_comparisons) == 0:
        return

    # Filter to significant comparisons (or all if show_ns)
    if not show_ns:
        sig_comps = pairwise_comparisons[
            pairwise_comparisons["significant"] == True
        ].copy()
    else:
        sig_comps = pairwise_comparisons.copy()

    if len(sig_comps) == 0:
        return

    # Sort by significance (most significant first) and limit
    sig_comps = sig_comps.sort_values("p_corrected").head(max_brackets)

    # Create mapping from level value to x-position index
    level_to_x = {val: i for i, val in enumerate(subcond_values)}

    # Get y-axis limits
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    # Bracket parameters
    bracket_spacing = y_range * 0.05  # Vertical spacing between stacked brackets
    tick_height = y_range * 0.012
    text_offset = y_range * 0.008

    # Calculate starting y position
    base_y = y_min + y_range * y_start_fraction

    # Sort comparisons by span width (smaller spans at bottom)
    sig_comps = sig_comps.copy()
    sig_comps["span"] = sig_comps.apply(
        lambda row: abs(
            level_to_x.get(row["level1"], 0) - level_to_x.get(row["level2"], 0)
        ),
        axis=1,
    )
    sig_comps = sig_comps.sort_values("span")

    # Draw brackets
    for bracket_idx, (_, row) in enumerate(sig_comps.iterrows()):
        level1 = row["level1"]
        level2 = row["level2"]

        # Get x positions
        x1 = level_to_x.get(level1)
        x2 = level_to_x.get(level2)

        if x1 is None or x2 is None:
            continue

        # Ensure x1 < x2
        if x1 > x2:
            x1, x2 = x2, x1

        # Calculate y position (stack brackets vertically)
        bracket_y = base_y + bracket_idx * bracket_spacing

        # Draw horizontal line
        ax.plot(
            [x1, x2],
            [bracket_y, bracket_y],
            color=color,
            linewidth=1.0,
            linestyle="-",
            clip_on=False,
        )

        # Draw vertical ticks at ends
        ax.plot(
            [x1, x1],
            [bracket_y, bracket_y - tick_height],
            color=color,
            linewidth=1.0,
            clip_on=False,
        )
        ax.plot(
            [x2, x2],
            [bracket_y, bracket_y - tick_height],
            color=color,
            linewidth=1.0,
            clip_on=False,
        )

        # Add significance marker
        sig_marker = row.get("sig_marker", "*")
        if sig_marker and sig_marker != "ns":
            ax.text(
                (x1 + x2) / 2,  # Center of bracket
                bracket_y + text_offset,
                sig_marker,
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
                color=color,
            )
        elif show_ns and sig_marker == "ns":
            ax.text(
                (x1 + x2) / 2,
                bracket_y + text_offset,
                "ns",
                ha="center",
                va="bottom",
                fontsize=fontsize - 2,
                color="gray",
            )

    # Adjust y-axis limit to accommodate brackets if needed
    current_y_max = ax.get_ylim()[1]
    needed_y_max = (
        base_y + len(sig_comps) * bracket_spacing + tick_height + text_offset * 2
    )
    if needed_y_max > current_y_max:
        ax.set_ylim(y_min, needed_y_max * 1.02)


def format_stats_for_title(
    anova_results: dict = None, trend_results: dict = None
) -> str:
    """
    Format statistical results for inclusion in plot title or subtitle.

    Args:
        anova_results: Dictionary from run_mixed_anova_subcondition()
        trend_results: Dictionary from compute_linear_trend()

    Returns
    -------
        Formatted string suitable for title/subtitle
    """
    parts = []

    if anova_results and "subcond_effect" in anova_results:
        se = anova_results["subcond_effect"]
        parts.append(f"Level: F={se['F']:.1f}{se['sig_marker']}")

    if anova_results and "group_effect" in anova_results:
        ge = anova_results["group_effect"]
        parts.append(f"HQ: p={ge['p']:.3f}{ge['sig_marker']}")

    if trend_results and trend_results.get("success", False):
        parts.append(f"Trend: r={trend_results['r']:.2f}{trend_results['sig_marker']}")

    return " | ".join(parts) if parts else ""


def generate_figure_caption(
    metric_name: str,
    subcondition: str,
    scale_name: str,
    anova_results: dict = None,
    n_pairwise_sig: int = 0,
    n_hq_sig: int = 0,
) -> str:
    """
    Generate a publication-ready figure caption for subcondition plots.

    Args:
        metric_name: Short name of the metric (e.g., 'error_raw', 'confidence')
        subcondition: Subcondition name (e.g., 'egress', 'overlap')
        scale_name: Scale name (e.g., 'HQ', 'CAPS')
        anova_results: Dictionary from run_mixed_anova_subcondition()
        n_pairwise_sig: Number of significant pairwise level comparisons
        n_hq_sig: Number of significant HQ comparisons by level

    Returns
    -------
        Complete figure caption string
    """
    # Map metric names to readable labels
    metric_labels = {
        "error_raw": "directional prediction error",
        "error_zscore": "z-scored prediction error",
        "error_normalized": "normalized prediction error",
        "abs_error": "absolute prediction error",
        "confidence": "confidence rating",
        "reaction_time": "response time",
        "reaction_time_zscore": "z-scored response time",
    }

    metric_label = metric_labels.get(metric_name, metric_name.replace("_", " "))

    # Build caption
    caption_parts = []

    # Main description
    caption_parts.append(
        f"Figure: {metric_label.capitalize()} by {subcondition} manipulation level, "
        f"grouped by {scale_name}."
    )

    # Box plot description
    caption_parts.append(
        "Box plots display median (horizontal line), interquartile range (box), "
        "and 1.5×IQR whiskers. Outliers shown as individual points."
    )

    # Bracket legend
    bracket_legend = []
    if n_pairwise_sig > 0:
        bracket_legend.append(
            f"Gray horizontal brackets connecting x-axis positions indicate "
            f"significant pairwise comparisons between {subcondition} levels "
            f"(paired t-tests, FDR-corrected; {n_pairwise_sig} significant)"
        )
    if n_hq_sig > 0:
        bracket_legend.append(
            f"Black brackets within each x-position compare High vs Low {scale_name} groups "
            f"(Welch's t-test, FDR-corrected; {n_hq_sig} significant)"
        )

    if bracket_legend:
        caption_parts.append(". ".join(bracket_legend) + ".")

    # Significance legend
    caption_parts.append(
        "Significance markers: *p < .05, **p < .01, ***p < .001 (FDR-corrected)."
    )

    # ANOVA results summary
    if anova_results:
        if "subcond_effect" in anova_results:
            se = anova_results["subcond_effect"]
            p_str = "< .001" if se["p"] < 0.001 else f"= {se['p']:.3f}"
            caption_parts.append(
                f"Level effect: F({se['df_num']:.0f}, {se['df_den']:.0f}) = {se['F']:.2f}, "
                f"p {p_str}{se['sig_marker']}."
            )
        if "group_effect" in anova_results:
            ge = anova_results["group_effect"]
            p_str = "< .001" if ge["p"] < 0.001 else f"= {ge['p']:.3f}"
            caption_parts.append(
                f"{scale_name} group effect: t = {ge['t']:.2f}, "
                f"p {p_str}{ge['sig_marker']}, "
                f"Cohen's d = {ge['cohens_d']:.2f}."
            )

    return " ".join(caption_parts)


# Standard figure caption for documentation
FIGURE_CAPTION_TEMPLATE = """
Figure: {metric} by {subcondition} level, grouped by Hallucinatory Quotient (HQ).

Box plots show median and interquartile range; whiskers extend to 1.5×IQR.

Significance Annotations:
- GRAY brackets (spanning x-positions): Pairwise comparisons between subcondition
  levels using paired t-tests with FDR-Benjamini-Hochberg correction. These show
  which manipulation levels differ significantly from each other.
- BLACK brackets (within x-position): Comparisons between scale groups
  at each level using Welch's t-test with FDR correction.

Significance markers: *p < .05, **p < .01, ***p < .001 (all FDR-corrected).

Statistical annotation box (top-left) shows:
- Level Effect: Mixed ANOVA F-statistic testing effect of subcondition level
- Group Effect: t-test comparing scale groups overall
- Trend: Pearson correlation testing linear relationship with level
"""


def validate_baseline_inclusion(df: pd.DataFrame, subcondition: str) -> dict[str, Any]:
    """
    Validate that baseline (value=0) trials are included for a subcondition.

    This is important for egress and other conditions where the baseline
    provides essential reference context.

    Args:
        df: DataFrame with trial data
        subcondition: Subcondition name (e.g., 'egress', 'overlap')

    Returns
    -------
        Dictionary with validation results:
        - has_baseline: bool
        - baseline_count: int
        - non_baseline_count: int
        - unique_values: list
        - warning: str or None
    """
    if subcondition not in df.columns:
        return {
            "has_baseline": False,
            "baseline_count": 0,
            "non_baseline_count": 0,
            "unique_values": [],
            "warning": f"Column '{subcondition}' not found in DataFrame",
        }

    values = df[subcondition].dropna().unique()
    baseline_count = (df[subcondition] == 0).sum()
    non_baseline_count = (df[subcondition] != 0).sum() - df[subcondition].isna().sum()

    warning = None
    if baseline_count == 0:
        warning = (
            f"WARNING: No baseline ({subcondition}=0) trials found. "
            f"Expected egress levels: 0, +/-4.5, +/-7.5, +/-15"
        )

    return {
        "has_baseline": baseline_count > 0,
        "baseline_count": int(baseline_count),
        "non_baseline_count": int(non_baseline_count),
        "unique_values": sorted([float(v) for v in values]),
        "warning": warning,
    }


# Extracted from 12.8_bayesian_cross_condition_forest_plot.py

# Color scheme for forest plots
FOREST_COLOR_CREDIBLE = "#ef3b2c"  # Red for credible effects
FOREST_COLOR_NON_CREDIBLE = "#999999"  # Gray for non-credible effects

# Condition display order (top to bottom) for cross-condition forest plots
FOREST_CONDITION_ORDER = [
    "egress_magnitude",
    "temporal",
    "overlap",
    "mass_size",
    "egress_temporal",
    "egress_overlap",
]

# Level ordering within each condition
FOREST_LEVEL_ORDER = {
    "egress_magnitude": ["|4.5|", "|7.5|", "|15|"],
    "temporal": ["1 frame", "2 frames", "3 frames", "4 frames", "5 frames"],
    "overlap": ["0.75", "0.90", "1.10", "1.25"],
    "mass_size": ["Light (0.6)", "Balanced (1.0)", "Heavy (1.4)"],
    "egress_temporal": ["2 frames", "5 frames"],
    "egress_overlap": ["0.75 ratio", "1.25 ratio"],
}

# Condition display names
FOREST_CONDITION_NAMES = {
    "egress_magnitude": "Egress",
    "temporal": "Temporal",
    "overlap": "Overlap",
    "mass_size": "Mass+Size",
    "egress_temporal": "Egress+Temporal",
    "egress_overlap": "Egress+Overlap",
}


def prepare_forest_panel_data(df):
    """
    Prepare data for forest plot: order by condition and level.

    Parameters
    ----------
    df : DataFrame
        Must have columns: condition, level, mean, ci_2.5, ci_97.5, prob_positive, credible

    Returns
    -------
    DataFrame sorted by condition order then level order, with row_label column added
    """
    df = df.copy()
    df["row_label"] = df.apply(
        lambda row: (
            f"{FOREST_CONDITION_NAMES.get(row['condition'], row['condition'])} | {row['level']}"
        ),
        axis=1,
    )

    sorted_rows = []
    for cond in FOREST_CONDITION_ORDER:
        cond_data = df[df["condition"] == cond].copy().reset_index(drop=True)
        if len(cond_data) == 0:
            continue

        if cond in FOREST_LEVEL_ORDER:
            level_order = FOREST_LEVEL_ORDER[cond]

            def get_order(level_val, _order=level_order):
                try:
                    return _order.index(level_val)
                except ValueError:
                    return 999

            cond_data["level_order"] = cond_data["level"].map(get_order)
            cond_data = cond_data.sort_values("level_order").reset_index(drop=True)

        sorted_rows.append(cond_data)

    if sorted_rows:
        df_sorted = pd.concat(sorted_rows, ignore_index=True)
    else:
        df_sorted = df

    return df_sorted


def create_forest_panel(ax, df, title):
    """
    Create a single forest plot panel on a matplotlib axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to draw on
    df : DataFrame
        Data with columns: row_label, mean, ci_2.5, ci_97.5, prob_positive, credible, condition
    title : str
        Panel title
    """
    n_rows = len(df)
    if n_rows == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return

    y_pos = np.arange(n_rows)[::-1]

    for i, (_, row) in enumerate(df.iterrows()):
        y = y_pos[i]
        color = FOREST_COLOR_CREDIBLE if row["credible"] else FOREST_COLOR_NON_CREDIBLE
        linewidth = 2.5 if row["credible"] else 1.5

        ax.plot(
            [row["ci_2.5"], row["ci_97.5"]],
            [y, y],
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
        )
        ax.plot(
            row["mean"],
            y,
            "o",
            color=color,
            markersize=8 if row["credible"] else 6,
            markeredgecolor="black",
            markeredgewidth=0.5,
        )

        prob_pct = row["prob_positive"] * 100
        prob_text = f"P={prob_pct:.1f}%"
        if row["credible"]:
            prob_text += "*"
        ax.text(
            1.02,
            y,
            prob_text,
            va="center",
            ha="left",
            transform=ax.get_yaxis_transform(),
            fontsize=10,
            fontweight="bold" if row["credible"] else "normal",
            color=color,
        )

    ax.axvline(x=0, color="black", linestyle="--", linewidth=1, alpha=0.5, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["row_label"], fontsize=11)
    ax.set_ylim(-1, n_rows)
    ax.set_xlabel("Posterior Mean Effect (\u03b2)", fontsize=12)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)

    current_cond = None
    for i, (_, row) in enumerate(df.iterrows()):
        if row["condition"] != current_cond:
            if current_cond is not None:
                ax.axhline(y=y_pos[i] + 0.5, color="black", linewidth=0.5, alpha=0.3)
            current_cond = row["condition"]


def create_cross_condition_forest_plot(output_dir=None, dry_run=False):
    """
    Create 3-panel cross-condition forest plot from existing Bayesian GLMM CSVs.

    Reads summary CSVs produced by 12.5 (error, confidence) and 12.6 (metacognition),
    then creates a single publication figure with 3 panels.

    Parameters
    ----------
    output_dir : Path or None
        Output directory for the figure. If None, uses default bayesian_summary dir.
    dry_run : bool
        If True, only print what would be generated.

    Returns
    -------
    Path or None
        Path to saved figure, or None if dry_run.
    """
    from pathlib import Path

    import matplotlib.patches as mpatches

    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"

    if output_dir is None:
        output_dir = project_root / "figures" / "v5" / "bayesian_summary"

    output_path = output_dir / "bayesian_forest_plot_all_analyses.png"

    # --- Load HQ -> Error data ---
    main_path = data_dir / "bayesian_all_conditions_summary.csv"
    df_error = pd.read_csv(main_path)
    df_error = df_error.rename(
        columns={
            "bayes_prob": "prob_positive",
            "bayes_mean": "mean",
            "bayes_ci_low": "ci_2.5",
            "bayes_ci_high": "ci_97.5",
            "bayes_credible": "credible",
        }
    )
    df_error = df_error[
        ["condition", "level", "mean", "ci_2.5", "ci_97.5", "prob_positive", "credible"]
    ].copy()

    # Load crossover files
    crossover_data = []
    for cond, path_name, label_col in [
        (
            "egress_temporal",
            "bayesian_simple_slopes_egress_temporal.csv",
            "level_label",
        ),
        ("egress_overlap", "bayesian_simple_slopes_egress_overlap.csv", "level_label"),
    ]:
        fpath = data_dir / path_name
        if fpath.exists():
            df_cross = pd.read_csv(fpath)
            df_cross["condition"] = cond
            df_cross["credible"] = (df_cross["prob_positive"] > 0.95) | (
                df_cross["prob_positive"] < 0.05
            )
            df_cross = df_cross[
                [
                    "condition",
                    label_col,
                    "mean",
                    "ci_2.5",
                    "ci_97.5",
                    "prob_positive",
                    "credible",
                ]
            ].copy()
            df_cross = df_cross.rename(columns={label_col: "level"})
            crossover_data.append(df_cross)

    if crossover_data:
        df_error = pd.concat([df_error] + crossover_data, ignore_index=True)

    # --- Load HQ -> Confidence data ---
    conf_path = data_dir / "bayesian_confidence_all_conditions_summary.csv"
    df_confidence = pd.read_csv(conf_path)
    df_confidence = df_confidence.rename(
        columns={
            "bayes_prob": "prob_positive",
            "bayes_mean": "mean",
            "bayes_ci_low": "ci_2.5",
            "bayes_ci_high": "ci_97.5",
            "bayes_credible": "credible",
        }
    )
    df_confidence = df_confidence[
        ["condition", "level", "mean", "ci_2.5", "ci_97.5", "prob_positive", "credible"]
    ]

    # Load crossover files for confidence
    crossover_conf_data = []
    for cond, path_name, label_col in [
        (
            "egress_temporal",
            "bayesian_confidence_simple_slopes_egress_temporal.csv",
            "level_label",
        ),
        (
            "egress_overlap",
            "bayesian_confidence_simple_slopes_egress_overlap.csv",
            "level_label",
        ),
    ]:
        fpath = data_dir / path_name
        if fpath.exists():
            df_cross = pd.read_csv(fpath)
            df_cross["condition"] = cond
            df_cross["credible"] = (df_cross["prob_positive"] > 0.95) | (
                df_cross["prob_positive"] < 0.05
            )
            df_cross = df_cross[
                [
                    "condition",
                    label_col,
                    "mean",
                    "ci_2.5",
                    "ci_97.5",
                    "prob_positive",
                    "credible",
                ]
            ].copy()
            df_cross = df_cross.rename(columns={label_col: "level"})
            crossover_conf_data.append(df_cross)

    if crossover_conf_data:
        df_confidence = pd.concat(
            [df_confidence] + crossover_conf_data, ignore_index=True
        )

    # --- Load metacognition data ---
    metacog_path = data_dir / "bayesian_hierarchical_metacog_all_conditions_summary.csv"
    df_metacog = pd.read_csv(metacog_path)
    df_metacog = df_metacog[
        [
            "condition",
            "level_label",
            "total_mean",
            "total_ci_2.5",
            "total_ci_97.5",
            "total_prob_positive",
            "credible",
        ]
    ].copy()
    df_metacog = df_metacog.rename(
        columns={
            "level_label": "level",
            "total_prob_positive": "prob_positive",
            "total_mean": "mean",
            "total_ci_2.5": "ci_2.5",
            "total_ci_97.5": "ci_97.5",
        }
    )

    print("Forest plot data loaded:")
    print(f"  HQ->Error: {len(df_error)} rows")
    print(f"  HQ->Confidence: {len(df_confidence)} rows")
    print(f"  Error x HQ->Confidence: {len(df_metacog)} rows")

    if dry_run:
        print(f"\n[DRY RUN] Would generate: {output_path}")
        return None

    # Prepare data
    df_error = prepare_forest_panel_data(df_error)
    df_confidence = prepare_forest_panel_data(df_confidence)
    df_metacog = prepare_forest_panel_data(df_metacog)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(22, 12))
    fig.suptitle(
        "Bayesian GLMM Cross-Condition Summary", fontsize=18, fontweight="bold", y=0.995
    )

    panel_titles = [
        "HQ \u2192 Error\n(Level-Specific Variance)",
        "HQ \u2192 Confidence\n(Level-Specific Variance)",
        "Error \u00d7 HQ \u2192 Confidence\n(Metacognitive Moderation)",
    ]

    create_forest_panel(axes[0], df_error, panel_titles[0])
    create_forest_panel(axes[1], df_confidence, panel_titles[1])
    create_forest_panel(axes[2], df_metacog, panel_titles[2])

    credible_patch = mpatches.Patch(
        color=FOREST_COLOR_CREDIBLE, label="Credible (P > 95% or P < 5%)"
    )
    non_credible_patch = mpatches.Patch(
        color=FOREST_COLOR_NON_CREDIBLE, label="Non-credible"
    )
    fig.legend(
        handles=[credible_patch, non_credible_patch],
        loc="lower center",
        ncol=2,
        fontsize=12,
        frameon=True,
        bbox_to_anchor=(0.5, -0.01),
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.99])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")
    return output_path


def compute_error_from_physics_improved(
    prediction_x, physics_aligned_x, physics_violating_x, epsilon_threshold=0.01
):
    """
    Improved calculation of error_from_physics metric that handles near-zero denominators.

    When physics_aligned and physics_violating endpoints are very close (< epsilon_threshold),
    returns the signed error from the midpoint instead of directional error.

    When endpoints are well-separated, allows values beyond [-1, 1] to capture overshooting.

    Args:
        prediction_x: Predicted x-coordinate (mouse click or model belief)
        physics_aligned_x: Physics-consistent (correct) endpoint x-coordinate
        physics_violating_x: Physics-violating (incorrect) endpoint x-coordinate
        epsilon_threshold: Threshold below which endpoints are considered identical (default 0.01)

    Returns
    -------
        error_from_physics: When endpoints separated: directional bias (can exceed [-1,1] for overshooting)
                           When endpoints near-identical: signed error from midpoint (preserves directionality)
    """
    pred = np.asarray(prediction_x)
    aligned = np.asarray(physics_aligned_x)
    violating = np.asarray(physics_violating_x)

    denominator = np.abs(aligned - violating)
    midpoint = (aligned + violating) / 2
    signed_error_from_midpoint = pred - midpoint

    direction_D_to_C = aligned - violating
    distance_from_D = pred - violating
    directional_error = (distance_from_D * np.sign(direction_D_to_C)) / denominator

    error_from_physics = np.where(
        denominator < epsilon_threshold, signed_error_from_midpoint, directional_error
    )

    return error_from_physics


def zscore_hq(df: pd.DataFrame, col: str = "HQ_composite") -> pd.DataFrame:
    """Add HQ_z column (z-scored HQ composite) to dataframe."""
    mean = df[col].mean()
    std = df[col].std()
    df["HQ_z"] = (df[col] - mean) / std
    return df


def save_figure(
    fig: plt.Figure,
    path,
    dpi: int = 300,
    close: bool = True,
    log_fn=None,
) -> None:
    """Save figure with standard defaults and optional logging."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    if log_fn:
        log_fn("Saved: %s", path)


def load_filtered_data() -> pd.DataFrame:
    """Load the standard filtered dataset."""
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent.parent
    return pd.read_csv(project_root / "data" / "human_v5" / "human_data_filtered.csv")


def load_hq_scores() -> pd.DataFrame:
    """Load HQ scores from the canonical CSV."""
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent.parent
    return pd.read_csv(
        project_root / "data" / "hallucinatory_quotient_scores.csv"
    )


def load_data_with_hq(zscore: bool = True) -> pd.DataFrame:
    """Load filtered data merged with HQ scores, optionally z-scored."""
    df = load_filtered_data()
    if "HQ_composite" not in df.columns:
        hq = load_hq_scores()
        # Only merge columns not already present
        new_cols = [c for c in hq.columns if c not in df.columns or c == "participant"]
        df = df.merge(hq[new_cols], on="participant", how="left")
    if zscore:
        df = zscore_hq(df)
    return df


def filter_subcondition(df: pd.DataFrame, subcondition: str) -> pd.DataFrame:
    """Filter dataframe to a specific subcondition."""
    return df[df["subcondition"] == subcondition].copy()


if __name__ == "__main__":
    # Test utility functions
    from analysis_config import AnalysisConfig

    config = AnalysisConfig()

    print("=" * 80)
    print("ANALYSIS UTILITIES MODULE TEST")
    print("=" * 80)

    # Test metric selection
    print("\n1. Testing metric selection:")
    for cond in config.SUBCONDITIONS:
        metric = select_metric_for_condition(cond, config)
        mode = get_metric_mode(metric, cond, config)
        print(f"   {cond}: {metric} ({mode} mode)")

    # Test reference lines
    print("\n2. Testing reference lines:")
    ref = get_reference_lines("error_from_physics", config=config)
    print(f"   error_from_physics has {len(ref['values'])} reference lines")
    for val, label in zip(ref["values"], ref["labels"]):
        print(f"     {label}: {val}")

    # Test color palettes
    print("\n3. Testing color palettes:")
    caps_colors = get_caps_colors(config)
    print(f"   CAPS colors: {list(caps_colors.keys())}")

    # Test condition ordering
    print("\n4. Testing condition ordering:")
    egress_order = get_condition_order("egress")
    print(f"   Egress order: {egress_order}")

    # Test label formatting
    print("\n5. Testing label formatting:")
    labels = ["error_from_physics", "caps_group", "mouse_physics.time"]
    for label in labels:
        formatted = format_condition_label(label)
        print(f"   {label} -> {formatted}")

    # Test v5 modular functions
    print("\n6. Testing v5 metric configuration:")
    for metric_name in [
        "error_raw",
        "error_zscore",
        "error_normalized",
        "abs_error",
        "confidence",
    ]:
        cfg = get_v5_metric_config(metric_name)
        print(
            f"   {metric_name}: column={cfg['column']}, refs={len(cfg['reference_lines'])}"
        )

    print("\n7. Testing v5 scale configuration:")
    scales = get_v5_scale_config()
    for scale in scales:
        print(f"   {scale['name']}: {scale['group_col']} -> {scale['prefix']}")

    print("\nTest complete!")
