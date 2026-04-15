"""Plot pre/post-collision directional bias across egress manipulation levels.

Generates distribution, difference, temporal evolution, and heatmap plots
of directional bias by egress level.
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
import seaborn as sns
from scipy import stats


log.info("PLOT DIRECTIONAL BIAS BY EGRESS LEVEL")

log.info("Loading data...")

# Load mouse metrics
mouse_metrics_path = (
    PROJECT_ROOT / "validation" / "outputs" / "data" / "mouse_movement_metrics.csv"
)
if not mouse_metrics_path.exists():
    log.error(f"Mouse metrics not found at {mouse_metrics_path}")
    log.info("Skipping analysis...")
    exit(0)

try:
    df_mouse = pd.read_csv(mouse_metrics_path)
except pd.errors.EmptyDataError:
    log.error("Mouse metrics file is empty")
    log.info("No mouse tracking data available - skipping analysis")
    exit(0)

if len(df_mouse) == 0:
    log.warning("No mouse tracking data available")
    log.info("Skipping analysis...")
    exit(0)

log.info(f"Loaded {len(df_mouse)} trials with mouse metrics")

# Load behavioral data to get egress values
behavioral_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
if not behavioral_data_path.exists():
    # Try v4 data
    behavioral_data_path = (
        PROJECT_ROOT / "data" / "human_v4" / "human_data_analyzed.csv"
    )

df_behav = pd.read_csv(behavioral_data_path)
log.info(f"Loaded {len(df_behav)} behavioral trials")

# Verify condition_group exists in cleaned data (it should - from human_data_filtered.csv)
if "condition_group" not in df_behav.columns:
    log.error("condition_group not found in behavioral data")
    log.info(
        "Make sure you're using human_data_filtered.csv which has condition_group assigned via path_number mapping"
    )
    exit(1)

log.info(
    f"condition_group values: {df_behav['condition_group'].value_counts().to_dict()}"
)

# Merge mouse metrics with behavioral data
# Match on participant and trial_num
merge_cols_behav = ["participant", "PhysicsBlock.thisTrialN", "egress"]
if "condition_group" in df_behav.columns:
    merge_cols_behav.append("condition_group")

df = df_mouse.merge(
    df_behav[merge_cols_behav],
    left_on=["participant", "trial_num"],
    right_on=["participant", "PhysicsBlock.thisTrialN"],
    how="inner",
)

log.info(f"Merged dataset: {len(df)} trials")

log.info("Filtering to egress-only trials...")

# Use condition_group to identify egress_only trials (includes egress=0 controls)
df_egress = df[df["condition_group"] == "egress_only"].copy()

log.info(f"Found {len(df_egress)} egress-only trials (including controls)")

# Get unique egress levels
egress_levels = sorted(df_egress["egress"].unique())
log.info("Egress levels: %s", egress_levels)

if len(df_egress) == 0:
    log.info("[WARNING] No egress-only trials found. Exiting.")
    sys.exit(0)

output_dir = (
    PROJECT_ROOT / "figures" / "v5" / "mouse_metrics" / "directional_bias_by_egress"
)
output_dir.mkdir(parents=True, exist_ok=True)
log.info("Output directory: %s", output_dir)

log.info("Creating Plot 1: Static Distribution (Pre vs Post Bias by Egress Level)...")

fig, ax = plt.subplots(figsize=(12, 7))

# Aggregate by egress level
summary_stats = []
for egress in egress_levels:
    df_e = df_egress[df_egress["egress"] == egress]

    pre_mean = df_e["pre_collision_directional_bias"].mean()
    pre_sem = df_e["pre_collision_directional_bias"].sem()
    post_mean = df_e["post_collision_directional_bias"].mean()
    post_sem = df_e["post_collision_directional_bias"].sem()
    n = len(df_e)

    summary_stats.append(
        {
            "egress": egress,
            "pre_mean": pre_mean,
            "pre_sem": pre_sem,
            "post_mean": post_mean,
            "post_sem": post_sem,
            "n": n,
        }
    )

df_summary = pd.DataFrame(summary_stats)

# Plot lines with error bars
ax.errorbar(
    df_summary["egress"],
    df_summary["pre_mean"],
    yerr=df_summary["pre_sem"],
    marker="o",
    markersize=8,
    linewidth=2,
    capsize=5,
    capthick=2,
    label="Pre-Collision",
    color="#2E86AB",
    alpha=0.8,
)

ax.errorbar(
    df_summary["egress"],
    df_summary["post_mean"],
    yerr=df_summary["post_sem"],
    marker="s",
    markersize=8,
    linewidth=2,
    capsize=5,
    capthick=2,
    label="Post-Collision",
    color="#A23B72",
    alpha=0.8,
)

# Reference line at y=0
ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="No Bias")

# Reference line at x=0
ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.3)

ax.set_xlabel("Egress Angle (degrees)", fontsize=14, fontweight="bold")
ax.set_ylabel(
    "Directional Bias\n(Violating - Aligned Angle)", fontsize=14, fontweight="bold"
)
ax.set_title(
    "Mouse Directional Bias by Egress Level", fontsize=16, fontweight="bold", pad=20
)
ax.legend(fontsize=12, loc="best", framealpha=0.9)
ax.grid(alpha=0.3, linestyle=":")
ax.tick_params(labelsize=11)

# Add interpretation text
interpretation = (
    "Negative values = toward aligned (correct physics)\n"
    "Positive values = toward violating (incorrect physics)\n"
    "~0 values = equal attraction (uncertain)"
)
ax.text(
    0.02,
    0.98,
    interpretation,
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
)

plt.tight_layout()
plt.savefig(
    output_dir / "01_directional_bias_by_egress.png", dpi=300, bbox_inches="tight"
)
plt.close()

log.info("[OK] Saved: 01_directional_bias_by_egress.png")

log.info("Creating Plot 2: Difference (Post - Pre Collision Bias)...")

fig, ax = plt.subplots(figsize=(12, 7))

# Compute difference
df_egress["bias_change"] = (
    df_egress["post_collision_directional_bias"]
    - df_egress["pre_collision_directional_bias"]
)

# Aggregate by egress level
diff_stats = []
for egress in egress_levels:
    df_e = df_egress[df_egress["egress"] == egress]

    diff_mean = df_e["bias_change"].mean()
    diff_sem = df_e["bias_change"].sem()
    n = len(df_e)

    diff_stats.append(
        {"egress": egress, "diff_mean": diff_mean, "diff_sem": diff_sem, "n": n}
    )

df_diff = pd.DataFrame(diff_stats)

# Plot
ax.errorbar(
    df_diff["egress"],
    df_diff["diff_mean"],
    yerr=df_diff["diff_sem"],
    marker="D",
    markersize=10,
    linewidth=3,
    capsize=6,
    capthick=2,
    color="#F18F01",
    alpha=0.8,
)

# Reference lines
ax.axhline(
    y=0, color="gray", linestyle="--", linewidth=1.5, alpha=0.6, label="No Change"
)
ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.3)

ax.set_xlabel("Egress Angle (degrees)", fontsize=14, fontweight="bold")
ax.set_ylabel("Bias Change (Post - Pre)", fontsize=14, fontweight="bold")
ax.set_title(
    "Change in Directional Bias from Pre to Post Collision",
    fontsize=16,
    fontweight="bold",
    pad=20,
)
ax.legend(fontsize=12, loc="best", framealpha=0.9)
ax.grid(alpha=0.3, linestyle=":")
ax.tick_params(labelsize=11)

# Add interpretation
interpretation = (
    "Positive values = Bias shifts MORE toward violating after collision\n"
    "Negative values = Bias shifts MORE toward aligned after collision\n"
    "~0 values = No change in bias"
)
ax.text(
    0.02,
    0.98,
    interpretation,
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.3),
)

plt.tight_layout()
plt.savefig(output_dir / "02_bias_change_by_egress.png", dpi=300, bbox_inches="tight")
plt.close()

log.info("[OK] Saved: 02_bias_change_by_egress.png")

log.info("Creating Plot 3: Box Plots by Egress Level...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Pre-collision
sns.boxplot(
    data=df_egress,
    x="egress",
    y="pre_collision_directional_bias",
    ax=ax1,
    palette="Blues",
    order=egress_levels,
)
ax1.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax1.set_xlabel("Egress Angle (degrees)", fontsize=12, fontweight="bold")
ax1.set_ylabel("Pre-Collision Directional Bias", fontsize=12, fontweight="bold")
ax1.set_title("Pre-Collision", fontsize=14, fontweight="bold")
ax1.grid(alpha=0.3, axis="y", linestyle=":")
ax1.tick_params(labelsize=10)

# Post-collision
sns.boxplot(
    data=df_egress,
    x="egress",
    y="post_collision_directional_bias",
    ax=ax2,
    palette="Reds",
    order=egress_levels,
)
ax2.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax2.set_xlabel("Egress Angle (degrees)", fontsize=12, fontweight="bold")
ax2.set_ylabel("Post-Collision Directional Bias", fontsize=12, fontweight="bold")
ax2.set_title("Post-Collision", fontsize=14, fontweight="bold")
ax2.grid(alpha=0.3, axis="y", linestyle=":")
ax2.tick_params(labelsize=10)

plt.suptitle(
    "Distribution of Directional Bias by Egress Level",
    fontsize=16,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(output_dir / "03_boxplots_by_egress.png", dpi=300, bbox_inches="tight")
plt.close()

log.info("[OK] Saved: 03_boxplots_by_egress.png")

log.info("Creating Plot 4: Heatmap (Bias Matrix)...")

# Create pivot tables
pivot_pre = df_egress.pivot_table(
    values="pre_collision_directional_bias", index="egress", aggfunc="mean"
).reindex(egress_levels)

pivot_post = df_egress.pivot_table(
    values="post_collision_directional_bias", index="egress", aggfunc="mean"
).reindex(egress_levels)

# Combine into single dataframe for heatmap
heatmap_data = pd.DataFrame(
    {
        "Pre-Collision": pivot_pre.values.flatten(),
        "Post-Collision": pivot_post.values.flatten(),
    },
    index=pivot_pre.index,
)

fig, ax = plt.subplots(figsize=(8, 10))

# Create heatmap
sns.heatmap(
    heatmap_data.T,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    cbar_kws={"label": "Directional Bias"},
    linewidths=1,
    linecolor="white",
    ax=ax,
)

ax.set_xlabel("Egress Angle (degrees)", fontsize=12, fontweight="bold")
ax.set_ylabel("Collision Phase", fontsize=12, fontweight="bold")
ax.set_title("Directional Bias Heatmap", fontsize=14, fontweight="bold", pad=20)
ax.tick_params(labelsize=10)

plt.tight_layout()
plt.savefig(output_dir / "04_heatmap_bias_by_egress.png", dpi=300, bbox_inches="tight")
plt.close()

log.info("[OK] Saved: 04_heatmap_bias_by_egress.png")

log.info("Creating Plot 5: Pre vs Post Correlation...")

fig, ax = plt.subplots(figsize=(10, 10))

# Scatter plot
for egress in egress_levels:
    df_e = df_egress[df_egress["egress"] == egress]
    ax.scatter(
        df_e["pre_collision_directional_bias"],
        df_e["post_collision_directional_bias"],
        alpha=0.6,
        s=100,
        label=f"{egress}°",
    )

# Diagonal reference line
lims = [
    np.min([ax.get_xlim(), ax.get_ylim()]),
    np.max([ax.get_xlim(), ax.get_ylim()]),
]
ax.plot(lims, lims, "k-", alpha=0.5, zorder=0, linewidth=1.5, label="y=x (no change)")

# Reference lines at 0
ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.3)
ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.3)

# Compute overall correlation (drop NaN from both columns together)
df_corr = df_egress[
    ["pre_collision_directional_bias", "post_collision_directional_bias"]
].dropna()
if len(df_corr) > 2:
    r, p = stats.pearsonr(
        df_corr["pre_collision_directional_bias"],
        df_corr["post_collision_directional_bias"],
    )
else:
    r, p = np.nan, np.nan

ax.set_xlabel("Pre-Collision Directional Bias", fontsize=14, fontweight="bold")
ax.set_ylabel("Post-Collision Directional Bias", fontsize=14, fontweight="bold")
ax.set_title(
    f"Pre vs Post Directional Bias (r={r:.3f}, p={p:.4f})",
    fontsize=16,
    fontweight="bold",
    pad=20,
)
ax.legend(fontsize=10, loc="best", title="Egress Angle", framealpha=0.9)
ax.grid(alpha=0.3, linestyle=":")
ax.tick_params(labelsize=11)
ax.set_aspect("equal")

plt.tight_layout()
plt.savefig(output_dir / "05_pre_vs_post_correlation.png", dpi=300, bbox_inches="tight")
plt.close()

log.info("[OK] Saved: 05_pre_vs_post_correlation.png")

log.info("STATISTICAL SUMMARY")

log.info("Mean Directional Bias by Egress Level:")
log.info(
    f"{'Egress':>10} | {'N':>5} | {'Pre-Mean':>10} | {'Pre-SEM':>10} | {'Post-Mean':>10} | {'Post-SEM':>10} | {'Change':>10}"
)

for _, row in df_summary.iterrows():
    change = row["post_mean"] - row["pre_mean"]
    log.info(
        f"{row['egress']:>10.1f} | {row['n']:>5.0f} | {row['pre_mean']:>10.3f} | {row['pre_sem']:>10.3f} | {row['post_mean']:>10.3f} | {row['post_sem']:>10.3f} | {change:>10.3f}"
    )


log.info("Overall Statistics:")
log.info(f"Total egress trials: {len(df_egress)}")
log.info(
    f"Pre-collision bias - Mean: {df_egress['pre_collision_directional_bias'].mean():.3f}, SD: {df_egress['pre_collision_directional_bias'].std():.3f}"
)
log.info(
    f"Post-collision bias - Mean: {df_egress['post_collision_directional_bias'].mean():.3f}, SD: {df_egress['post_collision_directional_bias'].std():.3f}"
)
log.info(
    f"Bias change - Mean: {df_egress['bias_change'].mean():.3f}, SD: {df_egress['bias_change'].std():.3f}"
)
log.info(f"Correlation (Pre vs Post): r={r:.3f}, p={p:.4f}")

log.info("DIRECTIONAL BIAS PLOTS COMPLETE!")
log.info("Output directory: %s/", output_dir)
log.info("Generated plots:")
log.info("1. 01_directional_bias_by_egress.png - Line plot with error bars")
log.info("2. 02_bias_change_by_egress.png - Post-Pre difference plot")
log.info("3. 03_boxplots_by_egress.png - Distribution box plots")
log.info("4. 04_heatmap_bias_by_egress.png - Heatmap visualization")
log.info("5. 05_pre_vs_post_correlation.png - Scatter plot with correlation")
