"""Sublevel regression panels: HQ vs error/confidence at each manipulation level.

Creates 2-panel (error + confidence) publication-ready regression plots with
level-specific lines and black scatter points for participant means.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, HQ_PATH

from log import get_logger

log = get_logger(__name__)

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from scipy import stats


from analysis_config import AnalysisConfig as Config


# Valid HQ predictor columns (matches S06_01)
HQ_VARIANTS = [
    "HQ_composite",          # default (12 subscale z-sum)
    "pdi_caps_composite",    # 8 PDI+CAPS z-scored subscales
    "pc1_score",             # PC1 from PCA on 12 subscales
    "pc2_score",             # PC2 (SPQ vs PDI contrast)
    "pdi_total",             # 4 PDI z-scored subscales
    "caps_total",            # 4 CAPS z-scored subscales
    "spq_total",             # 4 SPQ z-scored subscales
    "spq_cogperceptual",     # SPQ CognitivePerceptual subscale
    "spq_disorganized",      # SPQ Disorganized subscale
    "perceptual_composite",  # z(z(CAPS_Total) + z(SPQ_CogPerc))
    "belief_composite",      # z(z(PDI_Total) + z(SPQ_Paranoid))
]

parser = argparse.ArgumentParser(description="Generate sublevel regression panels")
parser.add_argument(
    "--no-normalize-confidence",
    action="store_true",
    help="Use raw confidence (1-5) instead of normalized (0-1)",
)
parser.add_argument(
    "--combine-egress-magnitudes",
    action="store_true",
    help="Combine ± egress into magnitudes (|4.5°|, |7.5°|, |15°|)",
)
parser.add_argument(
    "--dry-run", action="store_true", help="Preview mode - do not save figures"
)
parser.add_argument(
    "--hq-variant",
    type=str,
    default="HQ_composite",
    choices=HQ_VARIANTS,
    help="HQ predictor column (default: HQ_composite)",
)
args = parser.parse_args()

NORMALIZE_CONFIDENCE = not args.no_normalize_confidence
COMBINE_EGRESS_MAGNITUDES = args.combine_egress_magnitudes
hq_variant = args.hq_variant

log.info("STANDARDIZED SUBLEVEL REGRESSION PANELS - V5")
log.info(f"Confidence: {'Normalized (0-1)' if NORMALIZE_CONFIDENCE else 'Raw (1-5)'}")
log.info(
    f"Egress: {'Combined magnitudes (|±|)' if COMBINE_EGRESS_MAGNITUDES else 'Signed levels (+/-)'}"
)
if hq_variant != "HQ_composite":
    log.info("HQ variant: %s", hq_variant)

V5_DATA_DIR = PROJECT_ROOT / "data/human_v5"
BY_SUBCONDITION_DIR = PROJECT_ROOT / "figures/v5/by_subcondition"

# Apply publication preset font sizes
preset = Config.get_figure_preset("publication")
FONT_TITLE = preset["font_size_title"]
FONT_LABEL = preset["font_size_label"]
FONT_TICK = preset["font_size_tick"]
FONT_LEGEND = preset["font_size_legend"]
FONT_ANNOTATION = preset["font_size_annotation"]

# Violation magnitude color schemes (darker = more physics violation)
# Using more saturated/darker colors for visibility
VIOLATION_COLORS = {
    "egress": {
        # Signed egress values: blue for positive, red for negative
        # Darker shades for larger magnitudes
        -15.0: "#a50026",  # Dark red (large negative)
        -7.5: "#d73027",  # Medium red
        -4.5: "#f46d43",  # Light red (small negative)
        4.5: "#74add1",  # Light blue (small positive)
        7.5: "#4575b4",  # Medium blue
        15.0: "#313695",  # Dark blue (large positive)
    },
    "egress_magnitude": {
        # Combined ± magnitudes: gradient from light to dark
        4.5: "#74add1",  # Light blue (smallest magnitude)
        7.5: "#4575b4",  # Medium blue
        15.0: "#313695",  # Dark blue (largest magnitude)
    },
    "overlap": {
        # All 4 levels: darker, more saturated greens
        0.75: "#004529",  # Very dark green (most reduction)
        0.90: "#006837",  # Dark green
        1.10: "#238b45",  # Medium green
        1.25: "#41ab5d",  # Medium-light green (most increase)
    },
    "temporal": {
        # Darker = more delay, more saturated purples
        1: "#9e9ac8",  # Light purple
        2: "#807dba",  # Medium-light
        3: "#6a51a3",  # Medium
        4: "#54278f",  # Medium-dark
        5: "#3f007d",  # Darkest purple
    },
    "mass+size_ratio": {
        "Light": "#fd8d3c",  # Orange
        "Balanced": "#e6550d",  # Darker orange
        "Heavy": "#a63603",  # Dark brown-orange
    },
}

# Level labels for legend
LEVEL_LABELS = {
    "egress": {
        -15.0: "-15",
        -7.5: "-7.5",
        -4.5: "-4.5",
        4.5: "+4.5",
        7.5: "+7.5",
        15.0: "+15",
    },
    "egress_magnitude": {4.5: "|4.5°|", 7.5: "|7.5°|", 15.0: "|15°|"},
    "overlap": {0.75: "0.75", 0.90: "0.90", 1.10: "1.10", 1.25: "1.25"},
    "temporal": {
        1: "1 frame",
        2: "2 frames",
        3: "3 frames",
        4: "4 frames",
        5: "5 frames",
    },
    "mass+size_ratio": {
        "Light": "Light (M<S)",
        "Balanced": "Balanced",
        "Heavy": "Heavy (M>S)",
    },
}

# Subcondition configurations
SUBCONDITION_CONFIG = {
    "egress": {
        "manip_col": "egress",  # Use signed egress column
        "levels": [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0],  # All signed levels
        "error_metric": "error_raw_directional",
        "error_label": "Directional Error",
        "title": "Egress",
        "description": "Egress angle (signed degrees)",
    },
    "overlap": {
        "manip_col": "overlap",
        "levels": [0.75, 0.90, 1.10, 1.25],  # All 4 levels
        "error_metric": "abs_error_raw_directional",
        "error_label": "Absolute Error",
        "title": "Overlap",
        "description": "Ball overlap ratio at collision",
    },
    "temporal": {
        "manip_col": "temporal",
        "levels": [1, 2, 3, 4, 5],
        "error_metric": "abs_error_raw_directional",
        "error_label": "Absolute Error",
        "title": "Temporal",
        "description": "Temporal gap in frames",
    },
    "mass+size_ratio": {
        "manip_col": "mass_size_ratio_cat",
        "levels": ["Light", "Balanced", "Heavy"],
        "error_metric": "error_raw_directional",
        "error_label": "Directional Error",
        "title": "Mass+Size",
        "description": "Mass/Size ratio category",
        "filter_subcondition": "mass+size",
    },
}

# Override egress config if combining magnitudes
if COMBINE_EGRESS_MAGNITUDES:
    SUBCONDITION_CONFIG["egress"] = {
        "manip_col": "egress_magnitude",  # Use magnitude column
        "levels": [4.5, 7.5, 15.0],  # Combined magnitudes
        "error_metric": "error_raw_directional",  # Keep directional error for consistency
        "error_label": "Directional Error",
        "title": "Egress (Combined ±)",
        "description": "Egress magnitude (combined ± directions)",
        "color_key": "egress_magnitude",  # Use magnitude colors
        "label_key": "egress_magnitude",  # Use magnitude labels
    }

# Confidence metric (set after data loading based on normalization flag)
CONFIDENCE_METRIC_RAW = "slider.response"
CONFIDENCE_METRIC_NORM = "conf_normalized"

# Reaction time metric
RT_METRIC = "reaction_time_zscore"
RT_LABEL = "RT (z-scored)"

# Scatter point styling (single color, no HQ distinction)
SCATTER_COLOR = "#000000"  # Black for better visibility
SCATTER_ALPHA = 0.35
SCATTER_SIZE = 40


df = pd.read_csv(V5_DATA_DIR / "human_data_filtered.csv")
log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Merge HQ variant column if not already in filtered data
if hq_variant not in df.columns:
    hq = pd.read_csv(HQ_PATH)
    df = df.merge(hq[["participant", hq_variant]], on="participant", how="left")
    log.info("Merged %s from HQ scores file", hq_variant)

# Create egress magnitude column (absolute value)
df["egress_magnitude"] = df["egress"].abs()

# Create mass/size ratio category
df["mass_size_ratio"] = df["mass"] / df["size"]


def categorize_ratio(ratio):
    if ratio < 0.8:
        return "Light"
    elif ratio > 1.2:
        return "Heavy"
    else:
        return "Balanced"


df["mass_size_ratio_cat"] = df["mass_size_ratio"].apply(categorize_ratio)

# Compute z-scored reaction time within participant
if "reaction_time" in df.columns:
    df["reaction_time_zscore"] = df.groupby("participant")["reaction_time"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )
    log.info("Computed z-scored reaction times")
else:
    log.warning("reaction_time not found, RT plots will be skipped")
    df["reaction_time_zscore"] = np.nan

# Compute within-participant normalized confidence (0-1 scale)
part_conf_stats = (
    df.groupby("participant")[CONFIDENCE_METRIC_RAW].agg(["min", "max"]).reset_index()
)
part_conf_stats.columns = ["participant", "conf_min", "conf_max"]
part_conf_stats["conf_range"] = (
    part_conf_stats["conf_max"] - part_conf_stats["conf_min"]
)
df = df.merge(part_conf_stats, on="participant", how="left")
df["conf_normalized"] = np.where(
    df["conf_range"] > 0,
    (df[CONFIDENCE_METRIC_RAW] - df["conf_min"]) / df["conf_range"],
    0.5,  # If no variation, set to middle
)
log.info("Computed normalized confidence (0-1 scale)")

# Set confidence metric based on flag
if NORMALIZE_CONFIDENCE:
    CONFIDENCE_METRIC = CONFIDENCE_METRIC_NORM
    CONFIDENCE_LABEL = "Normalized Confidence (0-1)"
else:
    CONFIDENCE_METRIC = CONFIDENCE_METRIC_RAW
    CONFIDENCE_LABEL = "Confidence (1-5)"

# Z-score HQ variant at participant level
hq_by_part = df.groupby("participant")[hq_variant].first()
hq_mean = hq_by_part.mean()
hq_std = hq_by_part.std()
df["HQ_zscore"] = (df[hq_variant] - hq_mean) / hq_std

hq_scores = (
    df.groupby("participant")
    .agg(
        {
            hq_variant: "first",
            "HQ_zscore": "first",
        }
    )
    .reset_index()
)

log.info(
    f"HQ z-score range: {hq_scores['HQ_zscore'].min():.2f} to {hq_scores['HQ_zscore'].max():.2f}"
)


def compute_regression(x, y):
    """Compute regression statistics."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]
    if len(x_clean) < 3:
        return {
            "r": np.nan,
            "p": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "n": len(x_clean),
        }
    slope, intercept, r, p, se = stats.linregress(x_clean, y_clean)
    return {"r": r, "p": p, "slope": slope, "intercept": intercept, "n": len(x_clean)}


def get_sig_stars(p):
    """Get significance stars for p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return ""


def get_violation_color(subcondition, level):
    """Get color for a violation level (darker = more violation)."""
    colors = VIOLATION_COLORS.get(subcondition, {})
    if level in colors:
        return colors[level]
    # For numeric levels, find closest
    numeric_keys = [k for k in colors.keys() if isinstance(k, (int, float))]
    if numeric_keys:
        closest = min(numeric_keys, key=lambda x: abs(x - level))
        return colors[closest]
    return "#666666"


def create_panel_subplot(
    ax,
    subcondition,
    config,
    df_subcond,
    hq_scores,
    metric,
    metric_label,
    show_ylabel=True,
    show_legend=True,
):
    """
    Create a single regression subplot (no annotations on figure).
    Returns regression results for caption generation.
    """
    levels = config["levels"]
    manip_col = config["manip_col"]

    # Get actual levels present in data
    actual_levels = sorted(df_subcond[manip_col].dropna().unique())
    levels = [l for l in levels if l in actual_levels]

    if len(levels) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return {}

    # Participant-level averages for scatter
    part_overall = df_subcond.groupby("participant")[metric].mean().reset_index()
    part_overall = part_overall.merge(hq_scores, on="participant")

    # Scatter points (single color, no HQ distinction)
    ax.scatter(
        part_overall["HQ_zscore"],
        part_overall[metric],
        c=SCATTER_COLOR,
        alpha=SCATTER_ALPHA,
        s=SCATTER_SIZE,
        edgecolors="white",
        linewidth=0.5,
        zorder=2,
    )

    # Compute x range for regression lines
    x_min = part_overall["HQ_zscore"].min()
    x_max = part_overall["HQ_zscore"].max()
    x_line = np.linspace(x_min, x_max, 100)

    # Store regression results
    all_regs = {}
    # Use color_key and label_key from config if specified, else use subcondition
    color_key = config.get("color_key", subcondition)
    label_key = config.get("label_key", subcondition)
    labels = LEVEL_LABELS.get(label_key, {})

    # Plot regression line for each level
    for level in levels:
        df_level = df_subcond[df_subcond[manip_col] == level]

        if len(df_level) < 10:
            continue

        # Participant-level means
        part_level = df_level.groupby("participant")[metric].mean().reset_index()
        part_level = part_level.merge(hq_scores, on="participant")

        reg = compute_regression(
            part_level["HQ_zscore"].values, part_level[metric].values
        )
        all_regs[level] = reg

        if np.isnan(reg["slope"]):
            continue

        # Get color (darker = more violation) - use color_key for lookup
        color = get_violation_color(color_key, level)

        # Line style based on significance
        linestyle = "-" if reg["p"] < 0.05 else "--"
        linewidth = 3.0 if reg["p"] < 0.05 else 2.0  # Thicker lines for visibility
        alpha = 1.0 if reg["p"] < 0.05 else 0.7

        # Plot regression line with label (NO r/p values in label)
        y_line = reg["slope"] * x_line + reg["intercept"]
        label_str = labels.get(level, str(level))
        ax.plot(
            x_line,
            y_line,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            zorder=3,
            label=label_str,
        )

    # Overall regression (compute for stats, but don't plot)
    overall_reg = compute_regression(
        part_overall["HQ_zscore"].values, part_overall[metric].values
    )
    all_regs["Overall"] = overall_reg
    # NOTE: Overall line removed from plot as not informative; stats still available for caption

    # Formatting
    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5, linewidth=1, zorder=1)
    ax.set_xlabel("HQ Composite (z-scored)", fontsize=FONT_LABEL)
    if show_ylabel:
        ax.set_ylabel(f"Mean {metric_label}", fontsize=FONT_LABEL)
    ax.set_title(metric_label, fontsize=FONT_TITLE, fontweight="bold")
    ax.tick_params(axis="both", labelsize=FONT_TICK)

    # Legend (clean, no stats)
    if show_legend:
        ax.legend(fontsize=FONT_LEGEND - 2, loc="upper right", framealpha=0.9)

    return all_regs


def create_panel_figure(subcondition, config, df, hq_scores):
    """
    Create 2-panel figure: Error (left) + Confidence (right).
    NO annotations on figure - stats go in document caption only.
    Returns regression results for all metrics.
    """
    # Handle filter_subcondition for derived configs
    filter_subcond = config.get("filter_subcondition", subcondition)
    df_subcond = df[df["subcondition"] == filter_subcond].copy()

    if len(df_subcond) == 0:
        log.warning(f"No data for {subcondition}")
        return None, None

    # Create 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: Error metric
    error_regs = create_panel_subplot(
        axes[0],
        subcondition,
        config,
        df_subcond,
        hq_scores,
        config["error_metric"],
        config["error_label"],
        show_ylabel=True,
        show_legend=True,
    )

    # Right panel: Confidence
    conf_regs = create_panel_subplot(
        axes[1],
        subcondition,
        config,
        df_subcond,
        hq_scores,
        CONFIDENCE_METRIC,
        CONFIDENCE_LABEL,
        show_ylabel=True,
        show_legend=False,  # Share legend from left panel
    )

    # Overall title
    fig.suptitle(
        f"{config['title']}: HQ × Performance by Level",
        fontsize=FONT_TITLE + 2,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()

    # Save (variant-aware subdirectory)
    base_output_dir = BY_SUBCONDITION_DIR / subcondition / "regressions"
    output_dir = (
        base_output_dir / hq_variant if hq_variant != "HQ_composite" else base_output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sublevel_regression_panel.png"

    if not args.dry_run:
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    return {"error": error_regs, "confidence": conf_regs}, output_path


def create_rt_figure(subcondition, config, df, hq_scores):
    """
    Create standalone RT figure (since RT is less commonly analyzed).
    NO annotations on figure.
    """
    # Handle filter_subcondition for derived configs
    filter_subcond = config.get("filter_subcondition", subcondition)
    df_subcond = df[df["subcondition"] == filter_subcond].copy()

    if len(df_subcond) == 0:
        return None, None

    # Check if RT data available
    if df_subcond[RT_METRIC].isna().all():
        return None, None

    # Create single figure
    fig, ax = plt.subplots(figsize=(8, 6))

    rt_regs = create_panel_subplot(
        ax,
        subcondition,
        config,
        df_subcond,
        hq_scores,
        RT_METRIC,
        RT_LABEL,
        show_ylabel=True,
        show_legend=True,
    )

    ax.set_title(
        f"{config['title']}: HQ × {RT_LABEL} by Level",
        fontsize=FONT_TITLE,
        fontweight="bold",
    )

    plt.tight_layout()

    # Save (variant-aware subdirectory)
    base_output_dir = BY_SUBCONDITION_DIR / subcondition / "regressions"
    output_dir = (
        base_output_dir / hq_variant if hq_variant != "HQ_composite" else base_output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sublevel_rt_regression.png"

    if not args.dry_run:
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    return rt_regs, output_path


def create_combined_crossover_panel(df, hq_scores):
    """
    Create combined crossover 2-panel plot (egress+overlap vs egress+temporal).
    NO annotations on figure.
    """
    # Filter to crossover conditions
    df_crossover = df[
        df["subcondition"].isin(["egress+overlap", "egress+temporal"])
    ].copy()

    if len(df_crossover) == 0:
        return None, None

    # Colors and labels
    condition_colors = {
        "egress+overlap": "#e41a1c",  # Red
        "egress+temporal": "#377eb8",  # Blue
    }
    condition_labels = {
        "egress+overlap": "Egress + Overlap",
        "egress+temporal": "Egress + Temporal",
    }

    # Create 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    all_regs = {"error": {}, "confidence": {}}

    for panel_idx, (metric, metric_label, metric_key) in enumerate(
        [
            ("error_raw_directional", "Directional Error", "error"),
            (CONFIDENCE_METRIC, CONFIDENCE_LABEL, "confidence"),
        ]
    ):
        ax = axes[panel_idx]

        # Compute x range
        part_all = df_crossover.groupby("participant")[metric].mean().reset_index()
        part_all = part_all.merge(hq_scores, on="participant")
        x_min, x_max = part_all["HQ_zscore"].min(), part_all["HQ_zscore"].max()
        x_line = np.linspace(x_min, x_max, 100)

        for condition in ["egress+overlap", "egress+temporal"]:
            df_cond = df_crossover[df_crossover["subcondition"] == condition]

            if len(df_cond) == 0:
                continue

            # Participant means
            part_cond = df_cond.groupby("participant")[metric].mean().reset_index()
            part_cond = part_cond.merge(hq_scores, on="participant")

            color = condition_colors[condition]
            label = condition_labels[condition]

            # Scatter
            ax.scatter(
                part_cond["HQ_zscore"],
                part_cond[metric],
                c=color,
                alpha=0.4,
                s=40,
                edgecolors="white",
                linewidth=0.5,
                zorder=2,
            )

            # Regression
            reg = compute_regression(
                part_cond["HQ_zscore"].values, part_cond[metric].values
            )
            all_regs[metric_key][condition] = reg

            if not np.isnan(reg["slope"]):
                y_line = reg["slope"] * x_line + reg["intercept"]
                linestyle = "-" if reg["p"] < 0.05 else "--"
                linewidth = 2.5 if reg["p"] < 0.05 else 1.5
                ax.plot(
                    x_line,
                    y_line,
                    color=color,
                    linestyle=linestyle,
                    linewidth=linewidth,
                    zorder=3,
                    label=label,
                )

        # Formatting
        ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5, linewidth=1, zorder=1)
        ax.set_xlabel("HQ Composite (z-scored)", fontsize=FONT_LABEL)
        ax.set_ylabel(f"Mean {metric_label}", fontsize=FONT_LABEL)
        ax.set_title(metric_label, fontsize=FONT_TITLE, fontweight="bold")
        ax.tick_params(axis="both", labelsize=FONT_TICK)

        if panel_idx == 0:
            ax.legend(fontsize=FONT_LEGEND, loc="upper right", framealpha=0.9)

    fig.suptitle(
        "Egress Crossover Conditions: HQ × Performance",
        fontsize=FONT_TITLE + 2,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()

    # Save (variant-aware subdirectory)
    base_output_dir = BY_SUBCONDITION_DIR / "egress_crossover" / "regressions"
    output_dir = (
        base_output_dir / hq_variant if hq_variant != "HQ_composite" else base_output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "combined_regression_panel.png"

    if not args.dry_run:
        plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    return all_regs, output_path


def print_regression_summary(subcondition, regs, config):
    """Print regression statistics for caption generation."""
    log.info("Statistics for document caption:")
    labels = LEVEL_LABELS.get(subcondition, {})

    for metric_key in ["error", "confidence"]:
        if metric_key not in regs or not regs[metric_key]:
            continue

        metric_label = (
            config["error_label"] if metric_key == "error" else CONFIDENCE_LABEL
        )
        log.info("%s:", metric_label)

        for level, reg in regs[metric_key].items():
            if level == "Overall":
                continue
            label = labels.get(level, str(level))
            sig = get_sig_stars(reg["p"])
            log.info(
                f"{label}: r = {reg['r']:+.3f}, p = {reg['p']:.3f}{sig}, n = {reg['n']}"
            )

        if "Overall" in regs[metric_key]:
            overall = regs[metric_key]["Overall"]
            sig = get_sig_stars(overall["p"])
            log.info(
                f"Overall: r = {overall['r']:+.3f}, p = {overall['p']:.3f}{sig}, n = {overall['n']}"
            )


log.info("Generating standardized sublevel regression panels (V5)...")
log.info("- 2-panel layout: Error (left) + Confidence (right)")
log.info("- NO annotations on figures (stats for captions only)")
log.info("- Signed egress levels (+/- shown separately)")
log.info("- Darker colors, black scatter points")

all_results = {}

for subcondition, config in SUBCONDITION_CONFIG.items():
    log.info(f"{'=' * 60}")
    log.info(f"{subcondition.upper()}")

    # Main panel (Error + Confidence)
    panel_regs, panel_path = create_panel_figure(subcondition, config, df, hq_scores)

    if panel_path:
        log.info(f"[PANEL] {panel_path.name}")
        print_regression_summary(subcondition, panel_regs, config)

    # RT figure (standalone)
    rt_regs, rt_path = create_rt_figure(subcondition, config, df, hq_scores)
    if rt_path:
        log.info(f"[RT]    {rt_path.name}")

    all_results[subcondition] = {"panel": panel_regs, "rt": rt_regs}

# Combined crossover panel
log.info("EGRESS CROSSOVER CONDITIONS")

crossover_regs, crossover_path = create_combined_crossover_panel(df, hq_scores)
if crossover_path:
    log.info(f"[PANEL] {crossover_path.name}")
    log.info("Statistics for document caption:")
    for metric_key in ["error", "confidence"]:
        metric_label = "Directional Error" if metric_key == "error" else "Confidence"
        log.info("%s:", metric_label)
        for cond, reg in crossover_regs[metric_key].items():
            sig = get_sig_stars(reg["p"])
            label = "Egress+Temporal" if "temporal" in cond else "Egress+Overlap"
            log.info(
                f"{label}: r = {reg['r']:+.3f}, p = {reg['p']:.3f}{sig}, n = {reg['n']}"
            )

log.info("[COMPLETE]")
