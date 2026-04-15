"""
Plot Directional Bias by Scale Groups and Decision Style
==========================================================

Creates comprehensive visualizations of pre/post-collision directional bias
split by psychometric scale groups (PDI, SPQ, CAPS) and decision style clusters.

Generates 12 plots (6 for each of 2 bias plots):
- Plot 1 (Static Distribution): Split by PDI, SPQ, CAPS, Decision Style, PDI×Style, SPQ×Style, CAPS×Style
- Plot 2 (Bias Change): Split by PDI, SPQ, CAPS, Decision Style, PDI×Style, SPQ×Style, CAPS×Style

Author: AM
Date: 2025-11-12
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


print("=" * 100)
print("PLOT DIRECTIONAL BIAS BY SCALE GROUPS AND DECISION STYLE")
print("=" * 100)
print()

print("Loading data...")

# Load mouse metrics
mouse_metrics_path = (
    PROJECT_ROOT / "validation" / "outputs" / "data" / "mouse_movement_metrics.csv"
)
df_mouse = pd.read_csv(mouse_metrics_path)
print(f"  Loaded {len(df_mouse)} trials with mouse metrics")

# Load behavioral data (has scale scores and other trial info)
behavioral_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv"
df_behav = pd.read_csv(behavioral_data_path)
print(f"  Loaded {len(df_behav)} behavioral trials")

# Load hallucinatory quotient scores
hq_path = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
if hq_path.exists():
    df_hq = pd.read_csv(hq_path)
    print(f"  Loaded {len(df_hq)} participants with hallucinatory quotient scores")

    # Create hallucinatory quotient groups (median split on first 4 columns)
    hq_subscales = [
        "SPQ_Paranoid",
        "SPQ_Negative",
        "SPQ_Disorganized",
        "SPQ_CognitivePerceptual",
        "PDI_Endorsement",
        "PDI_Distress",
        "PDI_Preoccupation",
        "PDI_Conviction",
        "CAPS_Endorsement",
        "CAPS_Distress",
        "CAPS_Intensity",
        "CAPS_Frequency",
    ]

    # Compute total hallucinatory quotient (sum of all subscales)
    df_hq["total_hq_score"] = df_hq[hq_subscales].sum(axis=1)

    # Create median-split groups
    hq_median = df_hq["total_hq_score"].median()
    df_hq["hq_group"] = df_hq["total_hq_score"].apply(
        lambda x: "High HQ" if x >= hq_median else "Low HQ"
    )

    # Merge with behavioral data
    df_behav = df_behav.merge(
        df_hq[["participant", "total_hq_score", "hq_group"]],
        on="participant",
        how="left",
    )
    print("  Merged hallucinatory quotient scores")
else:
    print(f"  WARNING: Hallucinatory quotient file not found at {hq_path}")
    df_behav["total_hq_score"] = np.nan
    df_behav["hq_group"] = "Unknown"

# Load PCA scores (trial-level from 02.4c_pca_analysis.py)
pca_path = (
    PROJECT_ROOT
    / "validation"
    / "outputs"
    / "statistics"
    / "mouse_metrics_with_pcs.csv"
)
if pca_path.exists():
    df_pca = pd.read_csv(pca_path)
    print(f"  Loaded {len(df_pca)} trials with PCA scores")

    # Create PC1 groups (median split on PC1)
    if "PC1" in df_pca.columns:
        pc1_median = df_pca["PC1"].median()
        df_pca["pc1_group"] = df_pca["PC1"].apply(
            lambda x: "High PC1" if x >= pc1_median else "Low PC1"
        )

        # Merge with mouse metrics (trial-level: participant + trial_num)
        # We'll merge this after merging mouse_metrics with behavioral data
        print("  Will merge PC1 scores after main merge...")
    else:
        df_pca = None
else:
    print(f"  WARNING: PCA file not found at {pca_path}")
    df_pca = None

# Check for required columns
required_cols = [
    "total_pdi_score",
    "pdi_group",
    "total_spq_score",
    "spq_group",
    "total_caps_score",
    "caps_group",
    "cluster",
    "cluster_label",
]
missing_cols = [col for col in required_cols if col not in df_behav.columns]
if missing_cols:
    print(f"  ERROR: Missing columns: {missing_cols}")
    sys.exit(1)

# Verify condition_group exists in cleaned data (it should - from human_data_cleaned.csv)
if "condition_group" not in df_behav.columns:
    print("  ERROR: condition_group not found in behavioral data")
    print(
        "  Make sure you're using human_data_cleaned.csv which has condition_group assigned via path_number mapping"
    )
    sys.exit(1)

print(
    f"  condition_group values: {df_behav['condition_group'].value_counts().to_dict()}"
)

# Merge mouse metrics with behavioral data
merge_cols_behav = [
    "participant",
    "PhysicsBlock.thisTrialN",
    "egress",
    "total_pdi_score",
    "pdi_group",
    "total_spq_score",
    "spq_group",
    "total_caps_score",
    "caps_group",
    "cluster",
    "cluster_label",
    "total_hq_score",
    "hq_group",
]

# Only include condition_group if it exists
if "condition_group" in df_behav.columns:
    merge_cols_behav.append("condition_group")

df = df_mouse.merge(
    df_behav[merge_cols_behav],
    left_on=["participant", "trial_num"],
    right_on=["participant", "PhysicsBlock.thisTrialN"],
    how="inner",
)

print(f"  Merged dataset: {len(df)} trials")

# Merge PCA scores if available (trial-level merge)
if df_pca is not None:
    df = df.merge(
        df_pca[["participant", "trial_num", "PC1", "pc1_group"]],
        on=["participant", "trial_num"],
        how="left",
    )
    n_with_pc1 = df["pc1_group"].notna().sum()
    n_participants_pc1 = df[df["pc1_group"].notna()]["participant"].nunique()
    print(
        f"  Merged PC1 scores: {n_with_pc1} trials from {n_participants_pc1} participants with PC1 data"
    )

    # Check if we have enough data for meaningful analysis
    if n_participants_pc1 < 10:
        print(
            f"  WARNING: Only {n_participants_pc1} participants with PCA data - skipping PC1 plots"
        )
        df_pca = None  # Skip PC1 plots
else:
    df["PC1"] = np.nan
    df["pc1_group"] = "Unknown"

print()

print("Filtering to egress-only trials...")
df_egress = df[df["condition_group"] == "egress_only"].copy()
print(f"  Found {len(df_egress)} egress-only trials")

egress_levels = sorted(df_egress["egress"].unique())
print(f"  Egress levels: {egress_levels}")
print()

if len(df_egress) == 0:
    print("[WARNING] No egress-only trials found. Exiting.")
    sys.exit(0)

output_dir = (
    PROJECT_ROOT
    / "figures"
    / "v5"
    / "mouse_metrics"
    / "directional_bias_by_scale_and_style"
)
output_dir.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {output_dir}")
print()


def plot_bias_by_group(
    df, egress_levels, group_col, group_label, filename_prefix, plot_type="static"
):
    """
    Create bias plot split by grouping variable.

    plot_type: 'static' (pre vs post) or 'change' (post-pre)
    """
    # Get unique groups
    groups = sorted(df[group_col].dropna().unique())

    if len(groups) == 0:
        print(f"  [SKIP] No valid groups for {group_col}")
        return

    # Color palette
    colors = sns.color_palette("husl", len(groups))

    fig, ax = plt.subplots(figsize=(14, 8))

    if plot_type == "static":
        # Pre vs Post collision bias
        for i, group in enumerate(groups):
            df_g = df[df[group_col] == group]

            # Aggregate by egress level
            pre_means = []
            pre_sems = []
            post_means = []
            post_sems = []
            egress_vals = []

            for egress in egress_levels:
                df_e = df_g[df_g["egress"] == egress]
                if len(df_e) > 0:
                    pre_means.append(df_e["pre_collision_directional_bias"].mean())
                    pre_sems.append(df_e["pre_collision_directional_bias"].sem())
                    post_means.append(df_e["post_collision_directional_bias"].mean())
                    post_sems.append(df_e["post_collision_directional_bias"].sem())
                    egress_vals.append(egress)

            if len(egress_vals) > 0:
                # Pre-collision (solid line)
                ax.errorbar(
                    egress_vals,
                    pre_means,
                    yerr=pre_sems,
                    marker="o",
                    markersize=7,
                    linewidth=2,
                    capsize=4,
                    capthick=2,
                    label=f"{group} (Pre)",
                    color=colors[i],
                    alpha=0.7,
                    linestyle="-",
                )

                # Post-collision (dashed line)
                ax.errorbar(
                    egress_vals,
                    post_means,
                    yerr=post_sems,
                    marker="s",
                    markersize=7,
                    linewidth=2,
                    capsize=4,
                    capthick=2,
                    label=f"{group} (Post)",
                    color=colors[i],
                    alpha=0.7,
                    linestyle="--",
                )

        ax.axhline(
            y=0, color="gray", linestyle=":", linewidth=1.5, alpha=0.5, label="No Bias"
        )
        ax.axvline(x=0, color="gray", linestyle=":", linewidth=1, alpha=0.3)

        ax.set_ylabel(
            "Directional Bias\n(Violating - Aligned Angle)",
            fontsize=13,
            fontweight="bold",
        )
        ax.set_title(
            f"Directional Bias by Egress Level\nSplit by {group_label}",
            fontsize=15,
            fontweight="bold",
            pad=20,
        )

    else:  # 'change'
        # Compute bias change (post - pre)
        df["bias_change"] = (
            df["post_collision_directional_bias"] - df["pre_collision_directional_bias"]
        )

        for i, group in enumerate(groups):
            df_g = df[df[group_col] == group]

            change_means = []
            change_sems = []
            egress_vals = []

            for egress in egress_levels:
                df_e = df_g[df_g["egress"] == egress]
                if len(df_e) > 0:
                    change_means.append(df_e["bias_change"].mean())
                    change_sems.append(df_e["bias_change"].sem())
                    egress_vals.append(egress)

            if len(egress_vals) > 0:
                ax.errorbar(
                    egress_vals,
                    change_means,
                    yerr=change_sems,
                    marker="D",
                    markersize=8,
                    linewidth=2.5,
                    capsize=5,
                    capthick=2,
                    label=f"{group}",
                    color=colors[i],
                    alpha=0.8,
                )

        ax.axhline(
            y=0,
            color="gray",
            linestyle=":",
            linewidth=1.5,
            alpha=0.6,
            label="No Change",
        )
        ax.axvline(x=0, color="gray", linestyle=":", linewidth=1, alpha=0.3)

        ax.set_ylabel("Bias Change (Post - Pre)", fontsize=13, fontweight="bold")
        ax.set_title(
            f"Change in Directional Bias from Pre to Post Collision\nSplit by {group_label}",
            fontsize=15,
            fontweight="bold",
            pad=20,
        )

    ax.set_xlabel("Egress Angle (degrees)", fontsize=13, fontweight="bold")
    ax.legend(
        fontsize=10, loc="best", framealpha=0.95, ncol=2 if len(groups) > 4 else 1
    )
    ax.grid(alpha=0.3, linestyle=":")
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / f"{filename_prefix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  [OK] Saved: {filename_prefix}.png")


def plot_bias_by_interaction(
    df,
    egress_levels,
    primary_col,
    secondary_col,
    primary_label,
    secondary_label,
    filename_prefix,
    plot_type="static",
):
    """
    Create bias plot split by interaction of two grouping variables.
    Creates faceted subplots for each primary group.
    """
    primary_groups = sorted(df[primary_col].dropna().unique())
    secondary_groups = sorted(df[secondary_col].dropna().unique())

    if len(primary_groups) == 0 or len(secondary_groups) == 0:
        print(f"  [SKIP] No valid groups for {primary_col} × {secondary_col}")
        return

    # Color palette for secondary groups
    colors = sns.color_palette("husl", len(secondary_groups))

    n_cols = min(len(primary_groups), 3)
    n_rows = int(np.ceil(len(primary_groups) / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows), squeeze=False
    )
    axes = axes.flatten()

    for idx, primary_group in enumerate(primary_groups):
        ax = axes[idx]
        df_primary = df[df[primary_col] == primary_group]

        if plot_type == "static":
            # Pre vs Post collision bias
            for i, sec_group in enumerate(secondary_groups):
                df_g = df_primary[df_primary[secondary_col] == sec_group]

                pre_means, pre_sems = [], []
                post_means, post_sems = [], []
                egress_vals = []

                for egress in egress_levels:
                    df_e = df_g[df_g["egress"] == egress]
                    if len(df_e) > 0:
                        pre_means.append(df_e["pre_collision_directional_bias"].mean())
                        pre_sems.append(df_e["pre_collision_directional_bias"].sem())
                        post_means.append(
                            df_e["post_collision_directional_bias"].mean()
                        )
                        post_sems.append(df_e["post_collision_directional_bias"].sem())
                        egress_vals.append(egress)

                if len(egress_vals) > 0:
                    ax.errorbar(
                        egress_vals,
                        pre_means,
                        yerr=pre_sems,
                        marker="o",
                        markersize=6,
                        linewidth=1.5,
                        capsize=3,
                        label=f"{sec_group} (Pre)",
                        color=colors[i],
                        alpha=0.7,
                        linestyle="-",
                    )
                    ax.errorbar(
                        egress_vals,
                        post_means,
                        yerr=post_sems,
                        marker="s",
                        markersize=6,
                        linewidth=1.5,
                        capsize=3,
                        label=f"{sec_group} (Post)",
                        color=colors[i],
                        alpha=0.7,
                        linestyle="--",
                    )

            ax.set_ylabel("Directional Bias", fontsize=11, fontweight="bold")

        else:  # 'change'
            df_primary["bias_change"] = (
                df_primary["post_collision_directional_bias"]
                - df_primary["pre_collision_directional_bias"]
            )

            for i, sec_group in enumerate(secondary_groups):
                df_g = df_primary[df_primary[secondary_col] == sec_group]

                change_means, change_sems = [], []
                egress_vals = []

                for egress in egress_levels:
                    df_e = df_g[df_g["egress"] == egress]
                    if len(df_e) > 0:
                        change_means.append(df_e["bias_change"].mean())
                        change_sems.append(df_e["bias_change"].sem())
                        egress_vals.append(egress)

                if len(egress_vals) > 0:
                    ax.errorbar(
                        egress_vals,
                        change_means,
                        yerr=change_sems,
                        marker="D",
                        markersize=7,
                        linewidth=2,
                        capsize=4,
                        label=f"{sec_group}",
                        color=colors[i],
                        alpha=0.8,
                    )

            ax.set_ylabel("Bias Change (Post - Pre)", fontsize=11, fontweight="bold")

        ax.axhline(y=0, color="gray", linestyle=":", linewidth=1, alpha=0.5)
        ax.axvline(x=0, color="gray", linestyle=":", linewidth=0.8, alpha=0.3)
        ax.set_xlabel("Egress Angle (degrees)", fontsize=11, fontweight="bold")
        ax.set_title(
            f"{primary_label}: {primary_group}", fontsize=12, fontweight="bold"
        )
        ax.legend(fontsize=9, loc="best", framealpha=0.9)
        ax.grid(alpha=0.3, linestyle=":")
        ax.tick_params(labelsize=9)

    # Hide unused subplots
    for idx in range(len(primary_groups), len(axes)):
        axes[idx].axis("off")

    plot_type_label = "Static Distribution" if plot_type == "static" else "Bias Change"
    fig.suptitle(
        f"{plot_type_label}: {primary_label} × {secondary_label}",
        fontsize=16,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout()
    plt.savefig(output_dir / f"{filename_prefix}.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  [OK] Saved: {filename_prefix}.png")


print("\n" + "=" * 100)
print("PLOT 1: STATIC DISTRIBUTION (Pre vs Post Bias)")
print("=" * 100 + "\n")

# 1a. By PDI group
print("1a. By PDI Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "pdi_group",
    "PDI Group",
    "01a_static_by_pdi",
    plot_type="static",
)

# 1b. By SPQ group
print("1b. By SPQ Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "spq_group",
    "SPQ Group",
    "01b_static_by_spq",
    plot_type="static",
)

# 1c. By CAPS group
print("1c. By CAPS Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "caps_group",
    "CAPS Group",
    "01c_static_by_caps",
    plot_type="static",
)

# 1d. By Decision Style
print("1d. By Decision Style...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "cluster_label",
    "Decision Style",
    "01d_static_by_decision_style",
    plot_type="static",
)

# 1e. PDI × Decision Style
print("1e. PDI × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "pdi_group",
    "cluster_label",
    "PDI Group",
    "Decision Style",
    "01e_static_pdi_x_style",
    plot_type="static",
)

# 1f. SPQ × Decision Style
print("1f. SPQ × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "spq_group",
    "cluster_label",
    "SPQ Group",
    "Decision Style",
    "01f_static_spq_x_style",
    plot_type="static",
)

# 1g. CAPS × Decision Style
print("1g. CAPS × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "caps_group",
    "cluster_label",
    "CAPS Group",
    "Decision Style",
    "01g_static_caps_x_style",
    plot_type="static",
)

print("\n" + "=" * 100)
print("PLOT 2: BIAS CHANGE (Post - Pre)")
print("=" * 100 + "\n")

# 2a. By PDI group
print("2a. By PDI Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "pdi_group",
    "PDI Group",
    "02a_change_by_pdi",
    plot_type="change",
)

# 2b. By SPQ group
print("2b. By SPQ Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "spq_group",
    "SPQ Group",
    "02b_change_by_spq",
    plot_type="change",
)

# 2c. By CAPS group
print("2c. By CAPS Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "caps_group",
    "CAPS Group",
    "02c_change_by_caps",
    plot_type="change",
)

# 2d. By Decision Style
print("2d. By Decision Style...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "cluster_label",
    "Decision Style",
    "02d_change_by_decision_style",
    plot_type="change",
)

# 2e. PDI × Decision Style
print("2e. PDI × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "pdi_group",
    "cluster_label",
    "PDI Group",
    "Decision Style",
    "02e_change_pdi_x_style",
    plot_type="change",
)

# 2f. SPQ × Decision Style
print("2f. SPQ × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "spq_group",
    "cluster_label",
    "SPQ Group",
    "Decision Style",
    "02f_change_spq_x_style",
    plot_type="change",
)

# 2g. CAPS × Decision Style
print("2g. CAPS × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "caps_group",
    "cluster_label",
    "CAPS Group",
    "Decision Style",
    "02g_change_caps_x_style",
    plot_type="change",
)

print("\n" + "=" * 100)
print("HALLUCINATORY QUOTIENT PLOTS")
print("=" * 100 + "\n")

# 1h. Static - By HQ Group
print("1h. Static - By Hallucinatory Quotient Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "hq_group",
    "Hallucinatory Quotient Group",
    "01h_static_by_hq",
    plot_type="static",
)

# 1i. Static - HQ × Decision Style
print("1i. Static - HQ × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "hq_group",
    "cluster_label",
    "HQ Group",
    "Decision Style",
    "01i_static_hq_x_style",
    plot_type="static",
)

# 2h. Change - By HQ Group
print("2h. Change - By Hallucinatory Quotient Group...")
plot_bias_by_group(
    df_egress,
    egress_levels,
    "hq_group",
    "Hallucinatory Quotient Group",
    "02h_change_by_hq",
    plot_type="change",
)

# 2i. Change - HQ × Decision Style
print("2i. Change - HQ × Decision Style...")
plot_bias_by_interaction(
    df_egress,
    egress_levels,
    "hq_group",
    "cluster_label",
    "HQ Group",
    "Decision Style",
    "02i_change_hq_x_style",
    plot_type="change",
)

if df_pca is not None:
    print("\n" + "=" * 100)
    print("PCA COMPONENT PLOTS (PC1)")
    print("=" * 100 + "\n")

    # 1j. Static - By PC1 Group
    print("1j. Static - By PC1 Group...")
    plot_bias_by_group(
        df_egress,
        egress_levels,
        "pc1_group",
        "PC1 Group",
        "01j_static_by_pc1",
        plot_type="static",
    )

    # 1k. Static - PC1 × Decision Style
    print("1k. Static - PC1 × Decision Style...")
    plot_bias_by_interaction(
        df_egress,
        egress_levels,
        "pc1_group",
        "cluster_label",
        "PC1 Group",
        "Decision Style",
        "01k_static_pc1_x_style",
        plot_type="static",
    )

    # 2j. Change - By PC1 Group
    print("2j. Change - By PC1 Group...")
    plot_bias_by_group(
        df_egress,
        egress_levels,
        "pc1_group",
        "PC1 Group",
        "02j_change_by_pc1",
        plot_type="change",
    )

    # 2k. Change - PC1 × Decision Style
    print("2k. Change - PC1 × Decision Style...")
    plot_bias_by_interaction(
        df_egress,
        egress_levels,
        "pc1_group",
        "cluster_label",
        "PC1 Group",
        "Decision Style",
        "02k_change_pc1_x_style",
        plot_type="change",
    )

    total_plots = 22
else:
    print("\n[SKIPPED] PC1 plots - insufficient participant coverage")
    total_plots = 18

print("\n" + "=" * 100)
print("COMPLETE")
print("=" * 100)
print(f"\nAll plots saved to: {output_dir}")
print(f"Total: {total_plots} plots generated")
print()
