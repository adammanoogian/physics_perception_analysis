"""Learning curves: how error, confidence, and RT change across trial progression.

Plots overall and subcondition-specific learning curves, and tests whether
learning rate correlates with continuous HQ composite.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


from analysis_config import PLOT_CONFIG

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

log.info("LEARNING CURVES ANALYSIS")

V5_DATA_DIR = PROJECT_ROOT / "data/human_v5"
OUTPUT_DIR = PROJECT_ROOT / "figures/v5/learning_curves"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(V5_DATA_DIR / "human_data_filtered.csv")
log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Bin trials into blocks for smoother curves
BIN_SIZE = 10
df["trial_bin"] = (df["PhysicsBlock.thisTrialN"] // BIN_SIZE) * BIN_SIZE
df["trial_bin_label"] = df["trial_bin"].apply(
    lambda x: f"{int(x)}-{int(x) + BIN_SIZE - 1}"
)

log.info("Created trial bins of size %s", BIN_SIZE)
log.info(f"Trial bins: {sorted(df['trial_bin'].unique())}")

METRICS = {
    "error_raw_directional": {
        "label": "Directional Error",
        "ylabel": "Mean Directional Error (normalized)",
    },
    "abs_error_raw_directional": {
        "label": "Absolute Error",
        "ylabel": "Mean Absolute Error (normalized)",
    },
    "slider.response": {
        "label": "Confidence",
        "ylabel": "Mean Confidence (1-7)",
    },
    # NOTE: Use reaction_time (physics prediction time: start click -> catch click)
    # NOT slider.rt (confidence rating time: how long to move the slider)
    "reaction_time": {
        "label": "Reaction Time",
        "ylabel": "Mean RT (seconds)",
    },
}

log.info("Generating overall learning curves...")

fig, axes = plt.subplots(2, 2, figsize=PLOT_CONFIG["figsize_wide"])
axes = axes.flatten()

for idx, (metric_col, metric_info) in enumerate(METRICS.items()):
    ax = axes[idx]

    # Compute mean and SEM per trial bin
    bin_stats = (
        df.groupby("trial_bin")[metric_col].agg(["mean", "std", "count"]).reset_index()
    )
    bin_stats["sem"] = bin_stats["std"] / np.sqrt(bin_stats["count"])

    # Plot
    ax.errorbar(
        bin_stats["trial_bin"],
        bin_stats["mean"],
        yerr=bin_stats["sem"],
        fmt="o-",
        capsize=3,
        color="#2C3E50",
        linewidth=2,
        markersize=8,
    )
    ax.fill_between(
        bin_stats["trial_bin"],
        bin_stats["mean"] - bin_stats["sem"],
        bin_stats["mean"] + bin_stats["sem"],
        alpha=0.2,
        color="#2C3E50",
    )

    ax.set_xlabel("Trial Number")
    ax.set_ylabel(metric_info["ylabel"])
    ax.set_title(f"{metric_info['label']} Across Trials")

    # Add trend line
    slope, intercept, r, p, se = stats.linregress(
        bin_stats["trial_bin"], bin_stats["mean"]
    )
    trend_line = intercept + slope * bin_stats["trial_bin"]
    ax.plot(
        bin_stats["trial_bin"],
        trend_line,
        "--",
        color="red",
        linewidth=1.5,
        label=f"Trend: r={r:.3f}, p={p:.3f}",
    )
    ax.legend(loc="best")

plt.suptitle("Learning Curves: Overall Performance", fontsize=22, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUTPUT_DIR / "01_overall_learning_curves.png", dpi=300, bbox_inches="tight")
plt.close()
log.info(f"Saved: {OUTPUT_DIR / '01_overall_learning_curves.png'}")

log.info("Generating learning curves by subcondition...")

# Focus on main subconditions with enough trial variation
main_subconditions = ["egress", "overlap", "temporal", "mass+size"]

for metric_col, metric_info in METRICS.items():
    fig, axes = plt.subplots(2, 2, figsize=PLOT_CONFIG["figsize_wide"])
    axes = axes.flatten()

    for idx, subcond in enumerate(main_subconditions):
        ax = axes[idx]
        df_sub = df[df["subcondition"] == subcond]

        # Compute mean and SEM per trial bin
        bin_stats = (
            df_sub.groupby("trial_bin")[metric_col]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        bin_stats = bin_stats[bin_stats["count"] >= 5]  # Require minimum N
        bin_stats["sem"] = bin_stats["std"] / np.sqrt(bin_stats["count"])

        if len(bin_stats) > 1:
            ax.errorbar(
                bin_stats["trial_bin"],
                bin_stats["mean"],
                yerr=bin_stats["sem"],
                fmt="o-",
                capsize=3,
                color="#2C3E50",
                linewidth=2,
                markersize=5,
            )
            ax.fill_between(
                bin_stats["trial_bin"],
                bin_stats["mean"] - bin_stats["sem"],
                bin_stats["mean"] + bin_stats["sem"],
                alpha=0.15,
                color="#2C3E50",
            )

        ax.set_xlabel("Trial Number")
        ax.set_ylabel(metric_info["ylabel"])
        ax.set_title(f"{subcond.title()}")

    plt.suptitle(
        f"Learning Curves: {metric_info['label']} by Subcondition",
        fontsize=22,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    metric_short = metric_col.replace(".", "_").replace("slider_", "")
    plt.savefig(
        OUTPUT_DIR / f"04_{metric_short}_by_subcondition.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    log.info(f"Saved: {OUTPUT_DIR / f'04_{metric_short}_by_subcondition.png'}")

log.info("Generating learning rate vs HQ composite correlation...")

# Compute learning rate (slope of performance vs trial) for each participant
learning_rates = []

for participant in df["participant"].unique():
    df_p = df[df["participant"] == participant]

    # Require at least 20 trials for reliable slope
    if len(df_p) < 20:
        continue

    # Get HQ info (continuous)
    hq_composite = df_p["HQ_composite"].iloc[0]

    for metric_col in ["abs_error_raw_directional", "slider.response"]:
        # Compute slope (learning rate)
        valid = df_p[[metric_col, "PhysicsBlock.thisTrialN"]].dropna()
        if len(valid) > 10:
            slope, intercept, r, p, se = stats.linregress(
                valid["PhysicsBlock.thisTrialN"], valid[metric_col]
            )
            learning_rates.append(
                {
                    "participant": participant,
                    "HQ_composite": hq_composite,
                    "metric": metric_col,
                    "learning_rate": slope,
                    "r_squared": r**2,
                    "p_value": p,
                }
            )

df_rates = pd.DataFrame(learning_rates)

fig, axes = plt.subplots(1, 2, figsize=PLOT_CONFIG["figsize_wide"])

for idx, metric in enumerate(["abs_error_raw_directional", "slider.response"]):
    ax = axes[idx]
    df_metric = df_rates[df_rates["metric"] == metric]

    # Scatter plot
    ax.scatter(
        df_metric["HQ_composite"],
        df_metric["learning_rate"],
        alpha=0.6,
        s=60,
        c="#2C3E50",
    )

    # Regression line
    slope, intercept, r, p, se = stats.linregress(
        df_metric["HQ_composite"], df_metric["learning_rate"]
    )
    x_line = np.linspace(
        df_metric["HQ_composite"].min(), df_metric["HQ_composite"].max(), 100
    )
    y_line = intercept + slope * x_line
    ax.plot(
        x_line, y_line, "--", color="red", linewidth=2, label=f"r={r:.3f}, p={p:.3f}"
    )

    ax.axhline(y=0, color="gray", linestyle=":", linewidth=1)
    ax.axvline(x=0, color="gray", linestyle=":", linewidth=1)

    metric_label = "Absolute Error" if "error" in metric else "Confidence"
    ax.set_title(f"{metric_label}")
    ax.set_xlabel("HQ Composite Score")
    ax.set_ylabel("Learning Rate (slope per trial)")
    ax.legend(loc="best")

plt.suptitle("Learning Rate vs HQ Composite", fontsize=22, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUTPUT_DIR / "06_learning_rate_vs_hq.png", dpi=300, bbox_inches="tight")
plt.close()
log.info(f"Saved: {OUTPUT_DIR / '06_learning_rate_vs_hq.png'}")

log.info("LEARNING CURVES SUMMARY STATISTICS")

# Overall learning trends
log.info("Overall Learning Trends (all participants):")
for metric_col, metric_info in METRICS.items():
    valid = df[["PhysicsBlock.thisTrialN", metric_col]].dropna()
    slope, intercept, r, p, se = stats.linregress(
        valid["PhysicsBlock.thisTrialN"], valid[metric_col]
    )
    direction = (
        "improving"
        if (metric_col == "abs_error_raw_directional" and slope < 0)
        or (metric_col == "slider.response" and slope > 0)
        else "worsening"
    )
    log.info(
        f"{metric_info['label']}: slope={slope:.6f}, r={r:.3f}, p={p:.4f} ({direction})"
    )


# Pre-Post comparison
log.info("Control Pre-Post Comparison (paired by participant):")
baseline_pre = (
    df[df["subcondition"] == "control_start"]
    .groupby("participant")["abs_error_raw_directional"]
    .mean()
)
baseline_post = (
    df[df["subcondition"] == "control_end"]
    .groupby("participant")["abs_error_raw_directional"]
    .mean()
)
common_participants = baseline_pre.index.intersection(baseline_post.index)
if len(common_participants) > 5:
    pre_values = baseline_pre.loc[common_participants]
    post_values = baseline_post.loc[common_participants]
    t_stat, p_val = stats.ttest_rel(pre_values, post_values)
    log.info(f"N={len(common_participants)} participants with both periods")
    log.info(f"Pre mean: {pre_values.mean():.4f}, Post mean: {post_values.mean():.4f}")
    log.info(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4f}")

log.info("Figures saved to: %s", OUTPUT_DIR)
