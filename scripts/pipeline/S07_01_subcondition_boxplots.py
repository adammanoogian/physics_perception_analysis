"""Generate by-subcondition boxplots for error, absolute error, and confidence.

Creates scale-grouped (CAPS, PDI, SPQ, HQ cluster) boxplots at each manipulation
level for all subconditions.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import argparse
import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


from analysis_utils import (
    add_endpoint_reference_lines,
    add_v5_reference_lines,
    get_scale_palette,
    get_v5_metric_config,
)

# Publication-ready plot settings with doubled text sizes
PLOT_CONFIG = {
    "font_size_title": 24,  # Doubled from 12
    "font_size_label": 20,  # Doubled from 10
    "font_size_tick": 16,  # Doubled from 8
    "font_size_legend": 16,  # Doubled from 8
    "axis_limit_sd": 2.5,  # Limit axes to �2.5 SD
    "dpi": 300,
    "figsize": (12, 8),
}

# Apply global matplotlib settings
plt.rcParams.update(
    {
        "font.size": PLOT_CONFIG["font_size_tick"],
        "axes.titlesize": PLOT_CONFIG["font_size_title"],
        "axes.labelsize": PLOT_CONFIG["font_size_label"],
        "xtick.labelsize": PLOT_CONFIG["font_size_tick"],
        "ytick.labelsize": PLOT_CONFIG["font_size_tick"],
        "legend.fontsize": PLOT_CONFIG["font_size_legend"],
        "figure.dpi": PLOT_CONFIG["dpi"],
    }
)

log.info("GENERATE BY_SUBCONDITION PLOTS - V5")

# Load configuration (v5 doesn't use the config object, just load data directly)
# config = AnalysisConfigV4()

# Load consolidated data (includes v4+v5 behavioral data plus all scale data)
V5_DATA_DIR = PROJECT_ROOT / "data/human_v5"
df = pd.read_csv(V5_DATA_DIR / "human_data_filtered.csv")

# Load batch data for endpoint positions
BATCH_FILE = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
batch_data = np.load(BATCH_FILE, allow_pickle=True)

# Add endpoint positions to dataframe
log.info("Adding endpoint positions from batch data...")
path_to_endpoints = {}
for path_num, path_dict in enumerate(batch_data):
    path_to_endpoints[path_num] = {
        "aligned_x": path_dict["D_catch_pos"][0],  # Ball B natural physics (aligned)
        "violating_x": path_dict["B_catch_pos"][
            0
        ],  # Ball B manipulated physics (violating)
    }

df["physics_aligned_x"] = df["path_number"].map(
    lambda x: path_to_endpoints.get(x, {}).get("aligned_x", np.nan)
)
df["physics_violating_x"] = df["path_number"].map(
    lambda x: path_to_endpoints.get(x, {}).get("violating_x", np.nan)
)

log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Compute z-scored reaction time within participant
# NOTE: Use reaction_time (physics prediction time: start click -> catch click)
# NOT slider.rt (confidence rating time: how long to move the slider)
if "reaction_time" in df.columns:
    df["reaction_time_zscore"] = df.groupby("participant")["reaction_time"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )
    log.info("Computed z-scored reaction times (reaction_time)")
else:
    # Fallback to slider.rt if reaction_time not available
    df["reaction_time_zscore"] = df.groupby("participant")["slider.rt"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )
    log.warning("reaction_time not found, using slider.rt as fallback")

# Check if scale group columns exist (caps_group, pdi_group, spq_group)
# These are needed for per-metric scale-grouped boxplots. If missing, skip those plots
# and avoid creating empty metric subdirectories.
_HAS_SCALE_GROUPS = any(
    s["group_col"] in df.columns and df[s["group_col"]].notna().any()
    for s in [
        {"group_col": "caps_group"},
        {"group_col": "pdi_group"},
        {"group_col": "spq_group"},
    ]
)
if not _HAS_SCALE_GROUPS:
    log.info(
        "Scale group columns (caps_group, pdi_group, spq_group) not in data — "
        "per-metric boxplots will be skipped"
    )

# Create by_subcondition directory
BY_SUBCONDITION_DIR = PROJECT_ROOT / "figures/v5/by_subcondition"
BY_SUBCONDITION_DIR.mkdir(parents=True, exist_ok=True)

# Subconditions to plot
SUBCONDITIONS = [
    # Single subconditions
    "overlap",
    "egress",
    "temporal",
    "mass",
    "size",
    # Combined subconditions
    "egress+overlap",
    "egress+temporal",
    "mass+size",
]

# NEW CONDITION CONFIGURATIONS

# Speed factor levels (animation speed) - now includes slow_trials as 4th level
SPEED_LEVELS = [1.25, 1.77, 2.25]  # slow, medium, fast animation speeds
SPEED_LABELS = {1.25: "Slow (1.25x)", 1.77: "Medium (1.77x)", 2.25: "Fast (2.25x)"}

# Extended speed levels including slow_trials (path-based) as a 4th category
SPEED_CATEGORY_LEVELS = ["1.25", "1.77", "2.25", "slow_rt"]
SPEED_CATEGORY_LABELS = {
    "1.25": "Slow Anim (1.25x)",
    "1.77": "Med Anim (1.77x)",
    "2.25": "Fast Anim (2.25x)",
    "slow_rt": "Slow Trials (end)",
}

# Note: Slow trials are defined by path_number (74-80), not RT percentile
# These are the last 7 trials in the experiment with slower animations

# Control trials condition group name
CONTROL_CONDITION_GROUP = "control_natural_physics_start"

# Metrics to plot (using modular config from analysis_utils)
# FULL LIST: ['error_raw', 'error_zscore', 'error_normalized', 'abs_error', 'confidence', 'reaction_time', 'reaction_time_zscore']
# Streamlined: removed error_normalized (redundant with error_zscore) and reaction_time (use zscore instead)
METRIC_NAMES = [
    "error_raw",
    "error_zscore",
    "abs_error",
    "confidence",
    "reaction_time_zscore",
]
METRICS = {name: get_v5_metric_config(name) for name in METRIC_NAMES}

# Scales to plot
# Binary HQ groupings (HQ-Median, HQ-K2) removed in favor of continuous HQ_composite.
# HQ-K3 (exploratory 3-cluster solution) available via --include-k3 CLI argument.

# Parse CLI arguments for optional k=3 clustering
parser = argparse.ArgumentParser(description="Generate by-subcondition plots")
parser.add_argument(
    "--include-k3",
    action="store_true",
    help="Include HQ-K3 (3-cluster solution) in analysis. "
    "Note: K=3 is exploratory with small High HQ group (n=6).",
)
args = parser.parse_args()

# Build scale list based on CLI arguments
SCALES = [
    {"name": "CAPS", "group_col": "caps_group", "prefix": "01_caps"},
    {"name": "PDI", "group_col": "pdi_group", "prefix": "02_pdi"},
    {"name": "SPQ", "group_col": "spq_group", "prefix": "03_spq"},
]

if args.include_k3:
    SCALES.append({"name": "HQ-K3", "group_col": "HQ_k3", "prefix": "07_hq_k3"})
    log.info("Including HQ-K3 (3-cluster solution) in analysis")
else:
    log.info(
        "Using scale groups only (CAPS, PDI, SPQ). Use --include-k3 to add HQ k=3 clustering."
    )


def plot_by_subcondition(
    df, subcondition, metric_name, metric_config, scale_info, output_path
):
    """
    Generate a single by-subcondition plot.

    Box plot showing metric values for each subcondition value, colored by scale group.

    Note: For single subconditions (egress, overlap, temporal, mass, size), we include
    baseline trials (value=0) to provide reference context.

    Args:
        df: DataFrame with trial-level data
        subcondition: Subcondition name (e.g., 'egress', 'overlap')
        metric_name: Short metric name (e.g., 'error_raw')
        metric_config: Dictionary from get_v5_metric_config()
        scale_info: Scale configuration dictionary
        output_path: Path to save the figure
    """
    # Filter to this subcondition
    # For single subconditions, also include no_manipulation catch trials (value=0) for context
    if "+" not in subcondition and subcondition in [
        "egress",
        "overlap",
        "temporal",
        "mass",
        "size",
    ]:
        # Include both the specific subcondition AND no_manipulation catch trials
        # No_manipulation trials have the subcondition column value = 0
        df_sub = df[
            (df["subcondition"] == subcondition)
            | ((df["subcondition"] == "no_manipulation") & (df[subcondition] == 0))
        ].copy()
    else:
        df_sub = df[df["subcondition"] == subcondition].copy()

    if len(df_sub) == 0:
        log.info("[SKIP] No data for %s", subcondition)
        return

    # Filter to scale group
    scale_col = scale_info["group_col"]
    if scale_col not in df_sub.columns or df_sub[scale_col].isna().all():
        log.info(f"[SKIP] No {scale_info['name']} data for {subcondition}")
        return

    df_sub = df_sub[df_sub[scale_col].notna()].copy()

    if len(df_sub) < 3:
        log.info(
            f"[SKIP] Insufficient {scale_info['name']} data for {subcondition} ({len(df_sub)} trials)"
        )
        return

    # Determine which column to use for x-axis
    if "+" in subcondition:
        # Combined subcondition: create synthetic column combining all values
        parts = subcondition.split("+")
        df_sub["subcond_value"] = df_sub.apply(
            lambda row: ", ".join(
                [
                    f"{p.capitalize()}={row[p]:.2f}"
                    if pd.notna(row.get(p))
                    else f"{p.capitalize()}=?"
                    for p in parts
                ]
            ),
            axis=1,
        )
        subcond_col = "subcond_value"
    else:
        # Single subcondition: use the original column
        subcond_col = subcondition

        # Get subcondition value column
        if subcondition not in df_sub.columns:
            log.info("[SKIP] Column '%s' not found", subcondition)
            return

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])

    # Box plot
    metric_col = metric_config["column"]
    if metric_col not in df_sub.columns:
        log.info("[SKIP] Metric '%s' not found", metric_col)
        return

    # Get appropriate palette for this scale
    palette = get_scale_palette(scale_col)

    # Filter outliers beyond 2.5 SD (per subcondition value for proper comparison)
    outlier_threshold = PLOT_CONFIG["axis_limit_sd"]
    df_filtered = df_sub.copy()

    # Compute z-scores within each subcondition value and filter
    def filter_outliers(group):
        metric_vals = group[metric_col]
        mean_val = metric_vals.mean()
        std_val = metric_vals.std()
        if std_val > 0:
            z_scores = (metric_vals - mean_val) / std_val
            return group[z_scores.abs() <= outlier_threshold]
        return group

    n_before = len(df_filtered)
    df_filtered = df_filtered.groupby(subcond_col, group_keys=False).apply(
        filter_outliers
    )
    n_removed = n_before - len(df_filtered)
    if n_removed > 0:
        log.info("Removed %s outliers (>%s SD)", n_removed, outlier_threshold)

    # Group by subcondition value and scale group
    try:
        sns.boxplot(
            data=df_filtered,
            x=subcond_col,
            y=metric_col,
            hue=scale_col,
            ax=ax,
            palette=palette,
            showfliers=False,  # Don't show remaining outliers as points
        )

        # Labels
        ax.set_xlabel(
            f"{subcondition.capitalize()} Value"
            if "+" not in subcondition
            else "Condition Combination"
        )
        ax.set_ylabel(metric_config["ylabel"])
        ax.set_title(
            f"{metric_config['label']} by {subcondition.capitalize()} ({scale_info['name']})"
        )

        # Apply axis limits based on filtered data range (already within 2.5 SD)
        if "ylim" in metric_config and metric_config["ylim"] is not None:
            ax.set_ylim(metric_config["ylim"])
        else:
            # Use filtered data range with small padding
            metric_data = df_filtered[metric_col].dropna()
            if len(metric_data) > 0:
                data_min, data_max = metric_data.min(), metric_data.max()
                data_range = data_max - data_min
                padding = 0.1 * data_range if data_range > 0 else 0.1
                ax.set_ylim(data_min - padding, data_max + padding)

        # Add endpoint reference lines for error metrics
        # NOTE: Use df_sub (original data) for endpoint computation - these are physics positions
        if (
            metric_name
            in ["error_raw", "error_zscore", "error_normalized", "abs_error"]
            and "physics_aligned_x" in df_sub.columns
            and "physics_violating_x" in df_sub.columns
        ):
            # Get subcondition values in order from filtered data
            subcond_values = sorted(df_filtered[subcond_col].unique())
            # Use the new modular function to add endpoint lines
            add_endpoint_reference_lines(
                ax=ax,
                df=df_sub,
                metric_name=metric_name,
                subcond_col=subcond_col,
                subcond_values=subcond_values,
                box_width=0.8,
                show_legend_entries=True,
            )
        else:
            # Add standard reference lines for non-error metrics
            add_v5_reference_lines(ax, metric_config)

        ax.legend(loc="best", framealpha=0.9)
        ax.grid(alpha=0.3)

        # Note: Binary HQ group statistical annotations (HQ-Median, HQ-K2) were removed
        # as part of migration to continuous HQ_composite analysis.

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        log.info(f"[OK] {output_path.name}")

    except Exception as e:
        log.info(f"[ERROR] {scale_info['name']} {subcondition}: {e}")
        plt.close()


# HELPER FUNCTIONS FOR NEW CONDITIONS


def compute_slow_trial_flag(df):
    """
    Compute slow trial flag based on path_number (experiment design).

    Slow trials are the last 7 trials (paths 74-80) which were presented
    at the end of the experiment with slower animation speed.

    Note: This uses the path_number-based definition from analysis_utils,
    NOT reaction time percentile.
    """
    # Import from analysis_utils for consistency
    from analysis_utils import SLOW_TRIAL_PATH_NUMBERS

    if "path_number" not in df.columns:
        log.warning("path_number not found, cannot compute slow trial flag")
        df["is_slow_trial"] = False
        return df

    df["is_slow_trial"] = df["path_number"].isin(SLOW_TRIAL_PATH_NUMBERS)
    n_slow = df["is_slow_trial"].sum()
    log.info(
        f"Slow trials (paths {SLOW_TRIAL_PATH_NUMBERS}): {n_slow} / {len(df)} ({100 * n_slow / len(df):.1f}%)"
    )
    return df


def compute_control_pre_post(df):
    """Compute control pre vs post flag based on trial position."""
    if "condition_group" not in df.columns:
        log.warning("condition_group not found, cannot compute control pre/post")
        df["control_position"] = np.nan
        return df

    df["is_control"] = df["condition_group"] == CONTROL_CONDITION_GROUP

    def assign_control_position(group):
        group = group.sort_index()
        n_trials = len(group)
        midpoint = n_trials // 2
        group["control_position"] = np.nan
        control_mask = group["is_control"]
        trial_idx = np.arange(len(group))
        group.loc[control_mask & (trial_idx < midpoint), "control_position"] = "pre"
        group.loc[control_mask & (trial_idx >= midpoint), "control_position"] = "post"
        return group

    df = df.groupby("participant", group_keys=False).apply(assign_control_position)
    n_pre = (df["control_position"] == "pre").sum()
    n_post = (df["control_position"] == "post").sum()
    log.info("Control trials: %s pre, %s post", n_pre, n_post)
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
        log.warning("speed_factor not found, cannot compute speed_category")
        df["speed_category"] = np.nan
        return df

    if "is_slow_trial" not in df.columns:
        log.warning("is_slow_trial not found, computing it first")
        df = compute_slow_trial_flag(df)

    # Create speed_category: slow_rt overrides animation speed
    df["speed_category"] = df.apply(
        lambda row: "slow_rt" if row["is_slow_trial"] else str(row["speed_factor"]),
        axis=1,
    )

    # Print distribution
    cat_counts = df["speed_category"].value_counts().to_dict()
    log.info("Speed categories: %s", cat_counts)
    return df


def plot_by_subcondition_and_speed(
    df, subcondition, metric_name, metric_config, scale_info, output_path
):
    """
    Generate a by-subcondition plot split by speed category.

    This creates a faceted plot showing metric values for each subcondition value,
    further split by speed category (4 levels: 1.25x, 1.77x, 2.25x, slow_rt).
    """
    # Filter to this subcondition (same logic as plot_by_subcondition)
    if "+" not in subcondition and subcondition in [
        "egress",
        "overlap",
        "temporal",
        "mass",
        "size",
    ]:
        df_sub = df[
            (df["subcondition"] == subcondition)
            | ((df["subcondition"] == "no_manipulation") & (df[subcondition] == 0))
        ].copy()
    else:
        df_sub = df[df["subcondition"] == subcondition].copy()

    if len(df_sub) == 0:
        log.info("[SKIP] No data for %s", subcondition)
        return

    # Filter to scale group
    scale_col = scale_info["group_col"]
    if scale_col not in df_sub.columns or df_sub[scale_col].isna().all():
        log.info(f"[SKIP] No {scale_info['name']} data for {subcondition}")
        return

    df_sub = df_sub[df_sub[scale_col].notna()].copy()

    # Filter to valid speed categories
    if "speed_category" not in df_sub.columns:
        log.info("[SKIP] No speed_category data")
        return

    df_sub = df_sub[df_sub["speed_category"].isin(SPEED_CATEGORY_LEVELS)].copy()

    if len(df_sub) < 10:
        log.info(f"[SKIP] Insufficient data for {subcondition} ({len(df_sub)} trials)")
        return

    # Determine subcondition column
    if "+" in subcondition:
        parts = subcondition.split("+")
        df_sub["subcond_value"] = df_sub.apply(
            lambda row: ", ".join(
                [
                    f"{p.capitalize()}={row[p]:.2f}"
                    if pd.notna(row.get(p))
                    else f"{p.capitalize()}=?"
                    for p in parts
                ]
            ),
            axis=1,
        )
        subcond_col = "subcond_value"
    else:
        subcond_col = subcondition
        if subcondition not in df_sub.columns:
            log.info("[SKIP] Column '%s' not found", subcondition)
            return

    # Get metric column
    metric_col = metric_config["column"]
    if metric_col not in df_sub.columns:
        log.info("[SKIP] Metric '%s' not found", metric_col)
        return

    # Filter outliers
    outlier_threshold = PLOT_CONFIG["axis_limit_sd"]

    def filter_outliers(group):
        metric_vals = group[metric_col]
        mean_val = metric_vals.mean()
        std_val = metric_vals.std()
        if std_val > 0:
            z_scores = (metric_vals - mean_val) / std_val
            return group[z_scores.abs() <= outlier_threshold]
        return group

    n_before = len(df_sub)
    df_filtered = df_sub.groupby(
        [subcond_col, "speed_category"], group_keys=False
    ).apply(filter_outliers)
    n_removed = n_before - len(df_filtered)
    if n_removed > 0:
        log.info("Removed %s outliers (>%s SD)", n_removed, outlier_threshold)

    # Get unique subcondition values
    subcond_values = sorted(df_filtered[subcond_col].unique())
    n_subcond = len(subcond_values)

    # Create figure with subplots for each subcondition value
    fig, axes = plt.subplots(1, n_subcond, figsize=(4 * n_subcond, 8), sharey=True)
    if n_subcond == 1:
        axes = [axes]

    # Get palette for HQ groups
    palette = get_scale_palette(scale_col)

    # Map speed categories to nice labels
    df_filtered["speed_label"] = df_filtered["speed_category"].map(
        SPEED_CATEGORY_LABELS
    )

    for idx, (ax, subcond_val) in enumerate(zip(axes, subcond_values)):
        df_val = df_filtered[df_filtered[subcond_col] == subcond_val]

        if len(df_val) < 3:
            ax.set_visible(False)
            continue

        # Order for x-axis
        speed_order = [
            SPEED_CATEGORY_LABELS[s]
            for s in SPEED_CATEGORY_LEVELS
            if s in df_val["speed_category"].values
        ]

        try:
            sns.boxplot(
                data=df_val,
                x="speed_label",
                y=metric_col,
                hue=scale_col,
                ax=ax,
                palette=palette,
                order=speed_order,
                showfliers=False,
            )

            ax.set_title(f"{subcondition}={subcond_val}")
            ax.set_xlabel("Speed Category")
            if idx == 0:
                ax.set_ylabel(metric_config["ylabel"])
            else:
                ax.set_ylabel("")

            # Rotate x labels for readability
            ax.tick_params(axis="x", rotation=45)

            # Only show legend on first subplot
            if idx > 0:
                legend = ax.get_legend()
                if legend:
                    legend.remove()
            else:
                ax.legend(loc="best", framealpha=0.9)

            ax.grid(alpha=0.3)

        except Exception as e:
            log.info("[WARN] Error plotting %s: %s", subcond_val, e)
            continue

    # Overall title
    fig.suptitle(
        f"{metric_config['label']} by {subcondition.capitalize()} and Speed\n({scale_info['name']})",
        fontsize=PLOT_CONFIG["font_size_title"],
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    log.info(f"[OK] {output_path.name}")


# MAIN EXECUTION - GENERATE ALL PLOTS

# Generate all plots
plot_count = 0
summary_count = 0
speed_plot_count = 0

# First compute new condition columns (needed for speed_category plots)
log.info("COMPUTING NEW CONDITION COLUMNS (for speed_category integration)")
df = compute_slow_trial_flag(df)
df = compute_control_pre_post(df)
df = compute_speed_category(df)

for subcondition in SUBCONDITIONS:
    log.info(f"{subcondition.upper()}")

    # Define subcondition directory (created on demand by downstream code)
    subcond_dir = BY_SUBCONDITION_DIR / subcondition

    if _HAS_SCALE_GROUPS:
        for metric_name, metric_config in METRICS.items():
            log.info(f"{metric_config['label']}:")

            # Create metric directory only when plots will actually be generated
            metric_dir = subcond_dir / metric_name
            metric_dir.mkdir(parents=True, exist_ok=True)

            # Generate plot for each scale
            for scale_info in SCALES:
                output_path = metric_dir / f"{scale_info['prefix']}.png"

                plot_by_subcondition(
                    df=df,
                    subcondition=subcondition,
                    metric_name=metric_name,
                    metric_config=metric_config,
                    scale_info=scale_info,
                    output_path=output_path,
                )

                plot_count += 1

                # Cleanup after each scale plot to prevent memory accumulation
                plt.close("all")

        # Speed category plots DISABLED to reduce memory usage
        # These showed the same subcondition split by speed category (4 levels)
        # To re-enable, uncomment the section below:
        # print(f"    Speed category plots:")
        # for scale_info in SCALES:
        #     speed_output_path = metric_dir / f"by_speed_{scale_info['prefix']}.png"
        #     plot_by_subcondition_and_speed(
        #         df=df,
        #         subcondition=subcondition,
        #         metric_name=metric_name,
        #         metric_config=metric_config,
        #         scale_info=scale_info,
        #         output_path=speed_output_path
        #     )
        #     speed_plot_count += 1
        #     plt.close('all')

        # Summary plots disabled - endpoint metrics were out of date
        # To re-enable, uncomment the section below
        # if '+' not in subcondition:
        #     summary_dir = subcond_dir / 'summary'
        #     ...

        # Memory cleanup after each metric batch
        plt.close("all")
        gc.collect()

# STANDALONE NEW CONDITION BOXPLOT FUNCTION


def plot_new_condition_boxplot(
    df,
    condition_type,
    condition_col,
    condition_values,
    metric_name,
    metric_config,
    scale_info,
    output_path,
    condition_labels=None,
    title_suffix="",
):
    """
    Generate a boxplot for new condition types (speed, slow_trials, control_pre_post).

    Args:
        df: DataFrame with trial-level data
        condition_type: Type of condition ('speed', 'slow_trials', 'control_pre_post')
        condition_col: Column name for condition values
        condition_values: List of values to plot on x-axis
        metric_name: Short metric name (e.g., 'error_raw')
        metric_config: Dictionary from get_v5_metric_config()
        scale_info: Scale configuration dictionary
        output_path: Path to save the figure
        condition_labels: Optional dict mapping condition values to labels
        title_suffix: Optional suffix for title
    """
    # Filter to scale group
    scale_col = scale_info["group_col"]
    if scale_col not in df.columns or df[scale_col].isna().all():
        log.info(f"[SKIP] No {scale_info['name']} data")
        return

    # Get metric column
    metric_col = metric_config["column"]
    if metric_col not in df.columns:
        log.info("[SKIP] Metric '%s' not found", metric_col)
        return

    # Memory optimization: select only needed columns FIRST before filtering
    needed_cols = [scale_col, condition_col, metric_col]
    if "participant" in df.columns:
        needed_cols.append("participant")
    needed_cols = [c for c in needed_cols if c in df.columns]

    # Filter in one step with column selection to reduce memory
    mask = df[scale_col].notna() & df[condition_col].isin(condition_values)
    df_plot = df.loc[mask, needed_cols].copy()

    if len(df_plot) < 3:
        log.info(f"[SKIP] Insufficient data ({len(df_plot)} trials)")
        return

    # Create figure
    fig, ax = plt.subplots(figsize=PLOT_CONFIG["figsize"])

    # Get palette
    palette = get_scale_palette(scale_col)

    # Filter outliers
    outlier_threshold = PLOT_CONFIG["axis_limit_sd"]

    def filter_outliers(group):
        metric_vals = group[metric_col]
        mean_val = metric_vals.mean()
        std_val = metric_vals.std()
        if std_val > 0:
            z_scores = (metric_vals - mean_val) / std_val
            return group[z_scores.abs() <= outlier_threshold]
        return group

    n_before = len(df_plot)
    df_filtered = df_plot.groupby(condition_col, group_keys=False).apply(
        filter_outliers
    )
    n_removed = n_before - len(df_filtered)
    if n_removed > 0:
        log.info("Removed %s outliers (>%s SD)", n_removed, outlier_threshold)

    # Create x-axis labels
    if condition_labels:
        df_filtered["x_label"] = df_filtered[condition_col].map(condition_labels)
        x_col = "x_label"
        order = [
            condition_labels.get(v, str(v))
            for v in condition_values
            if v in df_filtered[condition_col].values
        ]
    else:
        x_col = condition_col
        order = [v for v in condition_values if v in df_filtered[condition_col].values]

    try:
        sns.boxplot(
            data=df_filtered,
            x=x_col,
            y=metric_col,
            hue=scale_col,
            ax=ax,
            palette=palette,
            order=order,
            showfliers=False,
        )

        ax.set_xlabel(condition_type.replace("_", " ").title())
        ax.set_ylabel(metric_config["ylabel"])
        ax.set_title(
            f"{metric_config['label']} by {condition_type.replace('_', ' ').title()}\n({scale_info['name']}){title_suffix}"
        )

        # Apply axis limits
        if "ylim" in metric_config and metric_config["ylim"] is not None:
            ax.set_ylim(metric_config["ylim"])
        else:
            metric_data = df_filtered[metric_col].dropna()
            if len(metric_data) > 0:
                data_min, data_max = metric_data.min(), metric_data.max()
                data_range = data_max - data_min
                padding = 0.1 * data_range if data_range > 0 else 0.1
                ax.set_ylim(data_min - padding, data_max + padding)

        ax.legend(loc="best", framealpha=0.9)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        log.info(f"[OK] {output_path.name}")

    except Exception as e:
        log.info(f"[ERROR] {scale_info['name']} {condition_type}: {e}")
        plt.close()


# Generate standalone new condition plots (speed, slow_trials, control_pre_post folders)
log.info("GENERATING STANDALONE NEW CONDITION PLOTS")

new_condition_count = 0

# 1. Speed factor plots (standalone folder)
log.info("SPEED (standalone)")
if "speed_factor" in df.columns and _HAS_SCALE_GROUPS:
    speed_dir = BY_SUBCONDITION_DIR / "speed"
    speed_dir.mkdir(parents=True, exist_ok=True)

    for metric_name, metric_config in METRICS.items():
        log.info(f"{metric_config['label']}:")
        metric_dir = speed_dir / metric_name
        metric_dir.mkdir(parents=True, exist_ok=True)

        for scale_info in SCALES:
            output_path = metric_dir / f"{scale_info['prefix']}.png"
            try:
                plot_new_condition_boxplot(
                    df=df,
                    condition_type="speed",
                    condition_col="speed_factor",
                    condition_values=SPEED_LEVELS,
                    metric_name=metric_name,
                    metric_config=metric_config,
                    scale_info=scale_info,
                    output_path=output_path,
                    condition_labels=SPEED_LABELS,
                )
                new_condition_count += 1
            except (MemoryError, Exception) as e:
                log.info(f"[ERROR] {scale_info['name']}: {type(e).__name__}")
                plt.close("all")
                gc.collect()

            # Cleanup after each scale plot
            plt.close("all")

        # Periodic gc after each metric
        gc.collect()

    # Memory cleanup after speed plots
    plt.close("all")
    gc.collect()
    log.info("[Memory cleanup complete]")
else:
    log.info("[SKIP] speed_factor column not found")

# 2. Slow trials plots (standalone folder)
log.info("SLOW_TRIALS (standalone)")
if "is_slow_trial" in df.columns and _HAS_SCALE_GROUPS:
    slow_dir = BY_SUBCONDITION_DIR / "slow_trials"
    slow_dir.mkdir(parents=True, exist_ok=True)

    for metric_name, metric_config in METRICS.items():
        log.info(f"{metric_config['label']}:")
        metric_dir = slow_dir / metric_name
        metric_dir.mkdir(parents=True, exist_ok=True)

        for scale_info in SCALES:
            output_path = metric_dir / f"{scale_info['prefix']}.png"
            try:
                plot_new_condition_boxplot(
                    df=df,
                    condition_type="slow_trials",
                    condition_col="is_slow_trial",
                    condition_values=[False, True],
                    metric_name=metric_name,
                    metric_config=metric_config,
                    scale_info=scale_info,
                    output_path=output_path,
                    condition_labels={False: "Normal RT", True: "Slow RT"},
                )
                new_condition_count += 1
            except (MemoryError, Exception) as e:
                log.info(f"[ERROR] {scale_info['name']}: {type(e).__name__}")
                plt.close("all")
                gc.collect()

            # Cleanup after each scale plot
            plt.close("all")

        # Periodic gc after each metric
        gc.collect()

    # Memory cleanup after slow_trials plots
    plt.close("all")
    gc.collect()
    log.info("[Memory cleanup complete]")
else:
    log.info("[SKIP] is_slow_trial column not computed")

# 3. Control pre vs post plots (standalone folder)
log.info("CONTROL_PRE_POST (standalone)")
if "control_position" in df.columns and _HAS_SCALE_GROUPS:
    control_dir = BY_SUBCONDITION_DIR / "control_pre_post"
    control_dir.mkdir(parents=True, exist_ok=True)

    for metric_name, metric_config in METRICS.items():
        log.info(f"{metric_config['label']}:")
        metric_dir = control_dir / metric_name
        metric_dir.mkdir(parents=True, exist_ok=True)

        for scale_info in SCALES:
            output_path = metric_dir / f"{scale_info['prefix']}.png"
            try:
                plot_new_condition_boxplot(
                    df=df,
                    condition_type="control_pre_post",
                    condition_col="control_position",
                    condition_values=["pre", "post"],
                    metric_name=metric_name,
                    metric_config=metric_config,
                    scale_info=scale_info,
                    output_path=output_path,
                    condition_labels={
                        "pre": "Pre (First Half)",
                        "post": "Post (Second Half)",
                    },
                )
                new_condition_count += 1
            except (MemoryError, Exception) as e:
                log.info(f"[ERROR] {scale_info['name']}: {type(e).__name__}")
                plt.close("all")
                gc.collect()

            # Cleanup after each scale plot
            plt.close("all")

        # Periodic gc after each metric
        gc.collect()

    # Memory cleanup after control_pre_post plots
    plt.close("all")
    gc.collect()
    log.info("[Memory cleanup complete]")
else:
    log.info("[SKIP] control_position column not computed")

# Summary
log.info("BY_SUBCONDITION PLOTS COMPLETE!")
log.info("Generated %s standard box plots", plot_count)
log.info("Generated %s speed-by-subcondition plots (integrated)", speed_plot_count)
log.info("Generated %s standalone new condition plots", new_condition_count)
log.info("Generated %s summary line plots", summary_count)
log.info("Output directory: %s/", BY_SUBCONDITION_DIR)
log.info("Folder structure:")
log.info("by_subcondition/")
for subcond in SUBCONDITIONS:
    log.info("%s/", subcond)
    log.info("{metric}/")
    log.info("01_caps.png, ..., 07_hq_k3.png")
    log.info("by_speed_01_caps.png, ... (speed breakdowns)")
for new_cond in ["speed", "slow_trials", "control_pre_post"]:
    log.info("%s/ (standalone)", new_cond)
