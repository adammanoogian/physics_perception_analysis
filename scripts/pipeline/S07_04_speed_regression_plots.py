#!/usr/bin/env python3
"""
S07_04 - Speed Level Regression Plots
======================================

Creates regression plot for HQ × Error by ball speed (continuous),
using ball_B_speed_z as a proxy for animation speed.

Note: The discrete speed_factor (1.25x, 1.77x, 2.25x) was not logged
in the PsychoPy experiment data. ball_B_speed (pre-computed velocity)
serves as a continuous proxy, as it correlates with playback speed.

Outputs:
    figures/validation/speed_hq_error_regression.png
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, HQ_PATH

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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

_parser = argparse.ArgumentParser(description="Speed x HQ regression plots")
_parser.add_argument(
    "--hq-variant",
    type=str,
    default="HQ_composite",
    choices=HQ_VARIANTS,
    help="HQ predictor column (default: HQ_composite)",
)
_args = _parser.parse_args()
hq_variant = _args.hq_variant

OUTPUT_DIR = PROJECT_ROOT / "figures" / "validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("S07_04: SPEED LEVEL REGRESSION PLOTS")
print("=" * 80)

if hq_variant != "HQ_composite":
    print(f"  HQ variant: {hq_variant}")

# Load filtered data
print("\nLoading data...")
df = pd.read_csv(PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv")
print(f"  Loaded: {len(df)} trials, {df['participant'].nunique()} participants")

# Merge HQ variant column if not already in filtered data
if hq_variant not in df.columns:
    hq = pd.read_csv(HQ_PATH)
    df = df.merge(hq[["participant", hq_variant]], on="participant", how="left")
    print(f"  Merged {hq_variant} from HQ scores file")

# Filter to egress conditions (where speed analysis is most relevant)
df_egress = df[df["subcondition"].isin(["egress", "egress_slow"])].copy()
print(f"  Egress trials: {len(df_egress)}")

# Z-score HQ variant
hq_mean = df_egress[hq_variant].mean()
hq_std = df_egress[hq_variant].std()
df_egress["HQ_z"] = (df_egress[hq_variant] - hq_mean) / hq_std

# Create speed terciles from ball_B_speed for visualization
df_standard = df_egress[df_egress["subcondition"] == "egress"].copy()
df_slow = df_egress[df_egress["subcondition"] == "egress_slow"].copy()

# Tercile split on standard trials by ball_B_speed
tercile_labels = ["Slow (T1)", "Medium (T2)", "Fast (T3)"]
df_standard["speed_group"] = pd.qcut(
    df_standard["ball_B_speed"], q=3, labels=tercile_labels
)

# Slow trials get their own category
df_slow["speed_group"] = "0.5× Slow"

df_combined = pd.concat([df_slow, df_standard], ignore_index=True)

SPEED_GROUP_COLORS = {
    "0.5× Slow": "#2ecc71",
    "Slow (T1)": "#3498db",
    "Medium (T2)": "#9b59b6",
    "Fast (T3)": "#e74c3c",
}


def _scatter_regression(ax, x, y, color, label):
    """Plot scatter with OLS regression line."""
    ax.scatter(x, y, alpha=0.4, s=40, c=color, edgecolors="black", linewidth=0.3, label=label)
    valid_mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x)[valid_mask], np.asarray(y)[valid_mask]
    if len(xv) > 10:
        slope, intercept = np.polyfit(xv, yv, 1)
        x_line = np.array([xv.min(), xv.max()])
        ax.plot(x_line, slope * x_line + intercept, "-", color=color, linewidth=2.5)
        r, p = stats.pearsonr(xv, yv)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        return f"{label}: r = {r:+.3f}, p = {p:.3f} {sig}"
    return None


# ── Figure 1: HQ × Directional Error by Speed Group ──
print("\nFigure 1: HQ × Error by Speed Group")
fig, ax = plt.subplots(figsize=(10, 7))
stats_text = []

for group in ["0.5× Slow", "Slow (T1)", "Medium (T2)", "Fast (T3)"]:
    sub = df_combined[df_combined["speed_group"] == group]
    p_df = sub.groupby("participant").agg(
        {"HQ_z": "first", "error_raw_directional": "mean"}
    ).reset_index()
    color = SPEED_GROUP_COLORS[group]
    result = _scatter_regression(
        ax, p_df["HQ_z"].values, p_df["error_raw_directional"].values,
        color, f"{group} (n={len(p_df)})"
    )
    if result:
        stats_text.append(result)

if stats_text:
    ax.text(0.03, 0.97, "\n".join(stats_text), transform=ax.transAxes, fontsize=10,
            va="top", fontweight="bold", family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"))

ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
ax.set_xlabel("HQ Composite (z-scored)", fontsize=12, fontweight="bold")
ax.set_ylabel("Mean Directional Error", fontsize=12, fontweight="bold")
ax.set_title("HQ × Directional Error by Ball Speed\n(Egress Conditions, speed terciles)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10, loc="upper right")
ax.grid(alpha=0.3)
plt.tight_layout()
fig_output_dir = OUTPUT_DIR / hq_variant if hq_variant != "HQ_composite" else OUTPUT_DIR
fig_output_dir.mkdir(parents=True, exist_ok=True)
fig_path = fig_output_dir / "speed_hq_error_regression.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print(f"  Saved: {fig_path}")


# ── Summary statistics ──
print("\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)

print("\nHQ × Directional Error by Speed Group (Participant-Level):")
for group in ["0.5× Slow", "Slow (T1)", "Medium (T2)", "Fast (T3)"]:
    sub = df_combined[df_combined["speed_group"] == group]
    p_df = sub.groupby("participant").agg(
        {hq_variant: "first", "error_raw_directional": "mean"}
    ).dropna()
    if len(p_df) > 5:
        r, p = stats.pearsonr(p_df[hq_variant], p_df["error_raw_directional"])
        print(f"  {group}: r = {r:+.3f}, p = {p:.4f}, n = {len(p_df)} participants, {len(sub)} trials")

print("\nDone.")
