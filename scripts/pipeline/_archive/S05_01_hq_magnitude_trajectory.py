"""
HQ x Egress Magnitude and Trajectory Analysis (13)
===================================================

Generates specialized HQ regression figures:
1. HQ x Error by egress magnitude (|4.5|, |7.5|, |15|)
2. HQ x Error for perpendicular trajectory trials

Outputs:
- figures/v5/by_subcondition/egress/error_raw/reg_04_hq_by_magnitude.png
- figures/v5/by_subcondition/egress/error_raw/reg_04_hq_perpendicular.png

Author: AM
Created: 2026-01-02
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DATA_FILE = PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv"
HQ_FILE = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
OUTPUT_DIR = (
    PROJECT_ROOT / "figures" / "v5" / "by_subcondition" / "egress" / "error_raw"
)


def load_data():
    """Load and prepare data."""
    df = pd.read_csv(DATA_FILE)
    df["participant"] = df["participant"].astype(str)

    # Load HQ scores
    df_hq = pd.read_csv(HQ_FILE)
    df_hq["participant"] = df_hq["participant"].astype(str)

    # Merge HQ if not already present
    if "HQ_composite" not in df.columns:
        df = df.merge(
            df_hq[["participant", "HQ_composite"]], on="participant", how="left"
        )

    # Filter to egress subcondition
    df_egress = df[df["subcondition"] == "egress"].copy()

    # Create magnitude column
    df_egress["egress_magnitude"] = df_egress["egress"].abs()

    # Z-score HQ
    hq_mean = df_egress["HQ_composite"].mean()
    hq_std = df_egress["HQ_composite"].std()
    df_egress["HQ_z"] = (df_egress["HQ_composite"] - hq_mean) / hq_std

    return df_egress


def aggregate_by_participant_magnitude(df):
    """Aggregate to participant-level means for each magnitude."""
    agg = (
        df.groupby(["participant", "egress_magnitude"])
        .agg(
            {"error_raw_directional": "mean", "HQ_z": "first", "HQ_composite": "first"}
        )
        .reset_index()
    )
    return agg


def plot_hq_by_magnitude(df_agg, output_dir):
    """Create HQ regression by egress magnitude figure."""
    magnitudes = sorted(df_agg["egress_magnitude"].unique())
    magnitudes = [m for m in magnitudes if m > 0]  # Exclude 0

    fig, axes = plt.subplots(1, len(magnitudes), figsize=(5 * len(magnitudes), 4.5))
    if len(magnitudes) == 1:
        axes = [axes]

    for idx, mag in enumerate(magnitudes):
        ax = axes[idx]
        data = df_agg[df_agg["egress_magnitude"] == mag].dropna(
            subset=["HQ_z", "error_raw_directional"]
        )

        # Scatter
        ax.scatter(
            data["HQ_z"],
            data["error_raw_directional"],
            alpha=0.5,
            s=50,
            c="#6baed6",
            edgecolors="white",
            linewidth=0.5,
        )

        # Regression
        if len(data) > 2:
            slope, intercept, r, p, se = stats.linregress(
                data["HQ_z"], data["error_raw_directional"]
            )
            x_line = np.linspace(data["HQ_z"].min(), data["HQ_z"].max(), 100)
            y_line = slope * x_line + intercept

            color = "red" if p < 0.05 else "red"
            linewidth = 2.5 if p < 0.05 else 1.5
            ax.plot(x_line, y_line, color=color, linewidth=linewidth)

            # Stats annotation
            sig = "*" if p < 0.05 else ""
            color_text = "red" if p < 0.05 else "black"
            ax.annotate(
                f"R={r:.3f}, p={p:.3f}{sig}",
                xy=(0.95, 0.95),
                xycoords="axes fraction",
                ha="right",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
                color=color_text,
            )

        # Reference line at 0
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)

        ax.set_xlabel("HQ Composite Score (z-scored)", fontsize=10)
        ax.set_ylabel("Raw Directional Error", fontsize=10)
        ax.set_title(f"|egress| = {mag}deg", fontsize=11)

    plt.suptitle(
        "HQ: Raw Directional Error by Egress Magnitude\negress", fontsize=12, y=1.02
    )
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "reg_04_hq_by_magnitude.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_dir / 'reg_04_hq_by_magnitude.png'}")


def plot_hq_perpendicular(df, output_dir):
    """Create HQ regression for perpendicular trajectory trials."""
    # Filter to perpendicular trajectories at |15| magnitude
    df_perp = df[
        (df["trajectory_category"] == "Perpendicular")
        & (df["egress_magnitude"] == 15.0)
    ].copy()

    if len(df_perp) == 0:
        print("No perpendicular trajectory trials found at |15| magnitude")
        return

    # Aggregate to participant level
    agg = (
        df_perp.groupby("participant")
        .agg(
            {"error_raw_directional": "mean", "HQ_z": "first", "HQ_composite": "first"}
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: scatter with regression
    ax = axes[0]
    data = agg.dropna(subset=["HQ_z", "error_raw_directional"])

    ax.scatter(
        data["HQ_z"],
        data["error_raw_directional"],
        alpha=0.5,
        s=50,
        c="#6baed6",
        edgecolors="white",
        linewidth=0.5,
    )

    if len(data) > 2:
        slope, intercept, r, p, se = stats.linregress(
            data["HQ_z"], data["error_raw_directional"]
        )
        x_line = np.linspace(data["HQ_z"].min(), data["HQ_z"].max(), 100)
        y_line = slope * x_line + intercept

        color = "red" if p < 0.05 else "red"
        linewidth = 2.5 if p < 0.05 else 1.5
        ax.plot(x_line, y_line, color=color, linewidth=linewidth)

        sig = "*" if p < 0.05 else ""
        color_text = "red" if p < 0.05 else "black"
        ax.annotate(
            f"R={r:.3f}, p={p:.3f}{sig}",
            xy=(0.95, 0.95),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            color=color_text,
        )

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("HQ Composite Score (z-scored)", fontsize=10)
    ax.set_ylabel("Raw Directional Error", fontsize=10)
    ax.set_title("|egress| = 15deg - Perpendicular Trajectories", fontsize=11)

    # Right panel: bar chart of r values by magnitude for perpendicular only
    ax2 = axes[1]
    magnitudes = [4.5, 7.5, 15.0]
    r_values = []
    p_values = []

    for mag in magnitudes:
        df_mag = df[
            (df["trajectory_category"] == "Perpendicular")
            & (df["egress_magnitude"] == mag)
        ].copy()
        if len(df_mag) > 0:
            agg_mag = (
                df_mag.groupby("participant")
                .agg({"error_raw_directional": "mean", "HQ_z": "first"})
                .reset_index()
                .dropna()
            )

            if len(agg_mag) > 2:
                r, p = stats.pearsonr(agg_mag["HQ_z"], agg_mag["error_raw_directional"])
                r_values.append(r)
                p_values.append(p)
            else:
                r_values.append(0)
                p_values.append(1)
        else:
            r_values.append(0)
            p_values.append(1)

    colors = ["red" if p < 0.05 else "#6baed6" for p in p_values]
    bars = ax2.bar(
        [f"{m}deg" for m in magnitudes],
        r_values,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )

    # Add significance markers
    for i, (bar, p) in enumerate(zip(bars, p_values)):
        if p < 0.05:
            ax2.annotate(
                "*",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=14,
                color="red",
                fontweight="bold",
            )

    ax2.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_xlabel("Egress Magnitude", fontsize=10)
    ax2.set_ylabel("HQ-Error Correlation (r)", fontsize=10)
    ax2.set_title(
        "HQ Effect Size by Magnitude\n(Perpendicular Trajectories Only)", fontsize=11
    )

    plt.suptitle("HQ Effect on Perpendicular Trajectory Trials", fontsize=12, y=1.02)
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_dir / "reg_04_hq_perpendicular.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {output_dir / 'reg_04_hq_perpendicular.png'}")


def main():
    print("=" * 80)
    print("HQ x EGRESS MAGNITUDE AND TRAJECTORY ANALYSIS")
    print("=" * 80)

    df = load_data()
    print(f"Loaded {len(df)} egress trials")
    print(f"  Magnitudes: {sorted(df['egress_magnitude'].unique())}")

    if "trajectory_category" in df.columns:
        print(
            f"  Trajectory categories: {df['trajectory_category'].value_counts().to_dict()}"
        )

    # Aggregate for magnitude analysis
    df_agg = aggregate_by_participant_magnitude(df)

    # Generate figures
    print("\nGenerating figures...")
    plot_hq_by_magnitude(df_agg, OUTPUT_DIR)

    if "trajectory_category" in df.columns:
        plot_hq_perpendicular(df, OUTPUT_DIR)
    else:
        print(
            "WARNING: trajectory_category column not found - skipping perpendicular analysis"
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
