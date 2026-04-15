"""Plot scale-total decomposition visuals.

Generates visualizations that summarize how PDI/CAPS/SPQ scale totals relate to
their constituent subscales (quartiles and subscale contribution summaries).
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# CONFIGURATION

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "hallucinatory_quotient"

# Subscales for radar plots
SUBSCALE_COLS = [
    "PDI_Endorsement",
    "PDI_Distress",
    "PDI_Preoccupation",
    "PDI_Conviction",
    "CAPS_Endorsement",
    "CAPS_Distress",
    "CAPS_Frequency",
    "CAPS_Intensity",
    "SPQ_Disorganized",
    "SPQ_CognitivePerceptual",
    "SPQ_Interpersonal",
]

# Reordered for better radar visualization
SUBSCALE_COLS_ORDERED = [
    "PDI_Conviction",
    "PDI_Preoccupation",
    "PDI_Distress",
    "PDI_Endorsement",
    "CAPS_Endorsement",
    "CAPS_Distress",
    "CAPS_Frequency",
    "CAPS_Intensity",
    "SPQ_CognitivePerceptual",
    "SPQ_Disorganized",
    "SPQ_Interpersonal",
]


# DATA LOADING


def load_hq_data(verbose: bool = True) -> pd.DataFrame:
    """Load HQ scores filtered to quality-controlled participants."""
    hq_path = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
    df_hq = pd.read_csv(hq_path)
    log.info(f"Loaded HQ scores: {len(df_hq)} participants (all)")

    # Filter to quality-filtered participants
    cleaned_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
    df_cleaned = pd.read_csv(cleaned_path, usecols=["participant"])
    quality_participants = df_cleaned["participant"].unique()
    df_hq = df_hq[df_hq["participant"].isin(quality_participants)]
    log.info(f"After quality filter: {len(df_hq)} participants")

    # Compute grand totals
    df_hq["PDI_Grand_Total"] = (
        df_hq["PDI_Endorsement"]
        + df_hq["PDI_Distress"]
        + df_hq["PDI_Preoccupation"]
        + df_hq["PDI_Conviction"]
    )
    # SPQ totals in this project are stored as the 3-factor SPQ summary
    # (CognitivePerceptual, Interpersonal, Disorganized).
    df_hq["SPQ_Total"] = (
        df_hq["SPQ_CognitivePerceptual"]
        + df_hq["SPQ_Interpersonal"]
        + df_hq["SPQ_Disorganized"]
    )
    df_hq["CAPS_Grand_Total"] = (
        df_hq["CAPS_Endorsement"]
        + df_hq["CAPS_Distress"]
        + df_hq["CAPS_Frequency"]
        + df_hq["CAPS_Intensity"]
    )

    return df_hq


# PLOT 1: Composite distribution (legacy; used for diagnostics)


def plot_hq_composite_distribution(
    df: pd.DataFrame, output_dir: Path, verbose: bool = True
) -> str:
    """Plot composite score distribution.

    Note: function name preserved for backwards compatibility with older runs.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        df["HQ_composite"].dropna(),
        bins=20,
        alpha=0.7,
        color="steelblue",
        edgecolor="white",
        linewidth=0.5,
    )

    mean_val = df["HQ_composite"].mean()
    std_val = df["HQ_composite"].std()
    min_val = df["HQ_composite"].min()
    max_val = df["HQ_composite"].max()

    ax.set_xlabel("Composite score", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"Scale-total decomposition: composite distribution (N={len(df)})",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)

    stats_text = (
        f"M = {mean_val:.2f}, SD = {std_val:.2f}\nRange: {min_val:.1f} to {max_val:.1f}"
    )
    ax.text(
        0.98,
        0.98,
        stats_text,
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    fig_path = output_dir / "02_composite_distribution.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    log.info(f"[OK] {fig_path.name}")
    return str(fig_path)


# PLOT 2: Quartile-Based Radar Plot

# Quartile color palette (gradient from blue to red)
HQ_QUARTILE_PALETTE = {
    "Q1 (Lowest)": "#2166ac",  # Dark blue
    "Q2": "#67a9cf",  # Light blue
    "Q3": "#ef8a62",  # Light red/orange
    "Q4 (Highest)": "#b2182b",  # Dark red
}


def create_hq_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    """Add composite-score quartile column to dataframe (legacy name)."""
    df = df.copy()
    df["HQ_quartile"] = pd.qcut(
        df["HQ_composite"], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
    )
    return df


def plot_radar_by_quartile(
    df: pd.DataFrame, output_dir: Path, verbose: bool = True
) -> str:
    """Create radar plot showing subscale profiles by composite-score quartile."""
    # Add quartiles
    df = create_hq_quartiles(df)

    # Z-score normalize subscales
    df_z = df.copy()
    for col in SUBSCALE_COLS:
        if col in df_z.columns:
            df_z[f"{col}_z"] = stats.zscore(df_z[col].fillna(df_z[col].mean()))

    # Create radar plot
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection="polar"))

    num_vars = len(SUBSCALE_COLS_ORDERED)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    quartile_order = ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]

    for quartile in quartile_order:
        group_data = df_z[df_z["HQ_quartile"] == quartile]
        if len(group_data) == 0:
            continue

        n = len(group_data)
        # Range not shown in legend (keeps figure free of "HQ" labels)
        _ = f"{group_data['HQ_composite'].min():.1f}-{group_data['HQ_composite'].max():.1f}"
        values = [group_data[f"{col}_z"].mean() for col in SUBSCALE_COLS_ORDERED]
        values += values[:1]

        ax.plot(
            angles,
            values,
            "o-",
            linewidth=2.5,
            label=f"{quartile} (n={n})",
            color=HQ_QUARTILE_PALETTE[quartile],
            markersize=6,
        )
        ax.fill(angles, values, alpha=0.15, color=HQ_QUARTILE_PALETTE[quartile])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(SUBSCALE_COLS_ORDERED, size=9)
    ax.set_ylim(-1.5, 2.0)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    ax.set_title(
        "Scale-total decomposition: subscale profiles by composite-score quartile\n(Standardized scores)",
        fontsize=16,
        fontweight="bold",
        y=1.08,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.0), fontsize=10)

    plt.tight_layout()
    fig_path = output_dir / "04_radar_by_quartile.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    log.info(f"[OK] {fig_path.name}")
    return str(fig_path)


# PLOT 6: Subscale Boxplots by Quartile (NEW)


def plot_subscale_boxplots_by_quartile(
    df: pd.DataFrame, output_dir: Path, verbose: bool = True
) -> str:
    """Plot all 12 subscales as boxplots by composite-score quartile."""
    # Add quartiles
    df = create_hq_quartiles(df)

    # Create 3x4 grid for 12 subscales
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    axes = axes.flatten()

    quartile_order = ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
    colors = [HQ_QUARTILE_PALETTE[q] for q in quartile_order]

    for idx, col in enumerate(SUBSCALE_COLS_ORDERED):
        ax = axes[idx]

        # Prepare data for boxplot
        data_by_quartile = [
            df[df["HQ_quartile"] == q][col].dropna() for q in quartile_order
        ]

        bp = ax.boxplot(
            data_by_quartile, positions=range(4), widths=0.6, patch_artist=True
        )

        for i, (box, color) in enumerate(zip(bp["boxes"], colors)):
            box.set_facecolor(color)
            box.set_alpha(0.7)

        # Add jittered points
        for i, (data, color) in enumerate(zip(data_by_quartile, colors)):
            if len(data) > 0:
                x_jitter = np.random.normal(i, 0.1, size=len(data))
                ax.scatter(
                    x_jitter, data, alpha=0.4, s=20, color="black", edgecolor="none"
                )

        ax.set_xticks(range(4))
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=10)
        ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        # Kruskal-Wallis test
        valid_data = [d for d in data_by_quartile if len(d) > 0]
        if len(valid_data) >= 2:
            try:
                stat, p_val = stats.kruskal(*valid_data)
                sig = (
                    "***"
                    if p_val < 0.001
                    else "**"
                    if p_val < 0.01
                    else "*"
                    if p_val < 0.05
                    else ""
                )
                if sig:
                    ax.text(
                        0.5,
                        0.98,
                        f"p={p_val:.3f}{sig}",
                        transform=ax.transAxes,
                        ha="center",
                        va="top",
                        fontsize=9,
                        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
                    )
            except:
                pass

    fig.suptitle(
        "Subscale Distributions by HQ Quartile\n(Q1=Lowest HQ, Q4=Highest HQ)",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    fig_path = output_dir / "05_subscale_boxplots_by_quartile.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    log.info(f"[OK] {fig_path.name}")
    return str(fig_path)


# PLOT 7: Subscale Contribution Bar Chart (NEW)


def plot_subscale_contributions(
    df: pd.DataFrame, output_dir: Path, verbose: bool = True
) -> str:
    """Bar chart showing correlation of each subscale with HQ composite."""
    # Compute correlations
    correlations = []
    for col in SUBSCALE_COLS_ORDERED:
        if col in df.columns:
            r, p = stats.pearsonr(
                df[col].dropna(), df.loc[df[col].notna(), "HQ_composite"]
            )
            correlations.append(
                {
                    "subscale": col.replace("_", " "),
                    "subscale_short": col,
                    "r": r,
                    "p": p,
                    "sig": "***"
                    if p < 0.001
                    else "**"
                    if p < 0.01
                    else "*"
                    if p < 0.05
                    else "",
                }
            )

    df_corr = pd.DataFrame(correlations)
    df_corr = df_corr.sort_values("r", ascending=True)  # Sort for horizontal bar

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    # Color bars by scale type
    colors = []
    for col in df_corr["subscale_short"]:
        if col.startswith("PDI"):
            colors.append("#1f77b4")  # Blue for PDI
        elif col.startswith("CAPS"):
            colors.append("#2ca02c")  # Green for CAPS
        elif col.startswith("SPQ"):
            colors.append("#d62728")  # Red for SPQ
        else:
            colors.append("gray")

    bars = ax.barh(
        range(len(df_corr)), df_corr["r"], color=colors, alpha=0.8, edgecolor="white"
    )

    # Add correlation values
    for i, (r, sig) in enumerate(zip(df_corr["r"], df_corr["sig"])):
        x_pos = r + 0.02 if r >= 0 else r - 0.02
        ha = "left" if r >= 0 else "right"
        ax.text(x_pos, i, f"{r:.2f}{sig}", va="center", ha=ha, fontsize=10)

    ax.set_yticks(range(len(df_corr)))
    ax.set_yticklabels(df_corr["subscale"], fontsize=11)
    ax.set_xlabel("Correlation with composite score (r)", fontsize=12)
    ax.set_title(
        "Scale-total decomposition: subscale contributions to composite\n"
        "(Pearson correlations)",
        fontsize=16,
        fontweight="bold",
    )
    ax.axvline(x=0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlim(-0.1, 1.0)
    ax.grid(axis="x", alpha=0.3)

    # Legend for scale types
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="#1f77b4", alpha=0.8, label="PDI (Delusions)"),
        Patch(facecolor="#2ca02c", alpha=0.8, label="CAPS (Anomalous Perceptions)"),
        Patch(facecolor="#d62728", alpha=0.8, label="SPQ (Schizotypy)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    plt.tight_layout()
    fig_path = output_dir / "06_subscale_contributions.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    log.info(f"[OK] {fig_path.name}")
    return str(fig_path)


# PLOT 8: Behavioral Metric Distributions (Optional)


def load_behavioral_data(verbose: bool = True) -> pd.DataFrame:
    """Load behavioral data for distribution plots."""
    cleaned_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
    df = pd.read_csv(cleaned_path)
    log.info(
        f"Loaded behavioral data: {len(df)} trials, {df['participant'].nunique()} participants"
    )
    return df


def plot_behavioral_distributions(
    df: pd.DataFrame, output_dir: Path, verbose: bool = True
) -> str:
    """Plot behavioral metric distributions (error, confidence, RT)."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # Compute error if not present
    if "error_from_physics" not in df.columns:
        df["error_from_physics"] = df["mouse.x"] - df["physics_aligned_x"]
        df["abs_error_from_physics"] = np.abs(df["error_from_physics"])

    metrics = [
        ("error_from_physics", "Directional Error (pixels)", "steelblue", (-300, 300)),
        ("abs_error_from_physics", "Absolute Error (pixels)", "coral", (0, 300)),
        ("slider.response", "Confidence Rating", "seagreen", (0, 100)),
    ]

    for idx, (col, title, color, xlim) in enumerate(metrics):
        if col not in df.columns:
            continue
        ax = axes[idx]
        data = df[col].dropna()

        ax.hist(data, bins=50, alpha=0.6, color=color, edgecolor="black", density=True)

        # Add KDE
        from scipy.stats import gaussian_kde

        kde_x = np.linspace(data.min(), data.max(), 100)
        kde = gaussian_kde(data)
        ax.plot(kde_x, kde(kde_x), color="black", linewidth=2, label="KDE")

        mean_val = data.mean()
        median_val = data.median()
        ax.axvline(
            mean_val,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean = {mean_val:.2f}",
        )
        ax.axvline(
            median_val,
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"Median = {median_val:.2f}",
        )

        if "error" in col and "abs" not in col:
            ax.axvline(0, color="black", linestyle="-", linewidth=1, alpha=0.5)

        ax.set_xlabel(title, fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(
            f"{title} Distribution (N={len(data):,})", fontsize=13, fontweight="bold"
        )
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        if xlim:
            ax.set_xlim(xlim)

        stats_text = (
            f"μ={mean_val:.2f}\nσ={data.std():.2f}\nskew={stats.skew(data):.2f}"
        )
        ax.text(
            0.02,
            0.98,
            stats_text,
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    # Fourth plot: Participant-level mean error
    ax = axes[3]
    participant_means = (
        df.groupby("participant")["abs_error_from_physics"].mean().dropna()
    )
    ax.hist(
        participant_means,
        bins=30,
        alpha=0.6,
        color="darkred",
        edgecolor="black",
        density=True,
    )

    if len(participant_means) > 1:
        kde_x = np.linspace(participant_means.min(), participant_means.max(), 100)
        kde = gaussian_kde(participant_means)
        ax.plot(kde_x, kde(kde_x), color="black", linewidth=2, label="KDE")

    mean_val = participant_means.mean()
    median_val = participant_means.median()
    ax.axvline(
        mean_val,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {mean_val:.2f}",
    )
    ax.axvline(
        median_val,
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"Median = {median_val:.2f}",
    )

    ax.set_xlabel("Participant Mean Absolute Error (pixels)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        f"Participant-Level Error (N={len(participant_means)})",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = output_dir / "07_behavioral_distributions.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    log.info(f"[OK] {fig_path.name}")
    return str(fig_path)


def plot_qq_normality(
    df_hq: pd.DataFrame, df_behav: pd.DataFrame, output_dir: Path, verbose: bool = True
) -> str:
    """Create Q-Q plots for normality assessment."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    # Compute error if not present
    if "error_from_physics" not in df_behav.columns:
        df_behav["error_from_physics"] = (
            df_behav["mouse.x"] - df_behav["physics_aligned_x"]
        )
        df_behav["abs_error_from_physics"] = np.abs(df_behav["error_from_physics"])

    qq_data = [
        (df_hq, "PDI_Grand_Total", "PDI Grand Total", 0),
        (df_hq, "SPQ_Total", "SPQ Total Score", 1),
        (df_hq, "CAPS_Grand_Total", "CAPS Grand Total", 2),
        (df_behav, "error_from_physics", "Directional Error", 3),
        (df_behav, "abs_error_from_physics", "Absolute Error", 4),
        (df_behav, "slider.response", "Confidence", 5),
    ]

    for df_data, col, title, idx in qq_data:
        if df_data is None or col not in df_data.columns:
            axes[idx].axis("off")
            continue
        ax = axes[idx]
        data = df_data[col].dropna()

        stats.probplot(data, dist="norm", plot=ax)
        ax.set_title(f"{title} Q-Q Plot", fontsize=12, fontweight="bold")
        ax.grid(alpha=0.3)

        # Shapiro-Wilk test (limit to 5000 samples)
        if len(data) < 5000:
            statistic, p_value = stats.shapiro(data)
            ax.text(
                0.05,
                0.95,
                f"Shapiro-Wilk p={p_value:.4f}",
                transform=ax.transAxes,
                verticalalignment="top",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

    plt.tight_layout()
    fig_path = output_dir / "08_qq_normality_plots.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    log.info(f"[OK] {fig_path.name}")
    return str(fig_path)


def main(
    include_quartile: bool = False,
    include_behavioral: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
):
    """
    Generate HQ visualizations.

    Parameters
    ----------
    include_quartile : bool
        Include quartile-based boxplots and contribution plots (default: False)
    include_behavioral : bool
        Include behavioral metric distributions and Q-Q plots (default: False)
    dry_run : bool
        Preview without saving files
    verbose : bool
        Print progress messages
    """
    log.info("HQ VISUALIZATIONS (V5)")
    log.info("Include quartile plots: %s", include_quartile)
    log.info("Include behavioral plots: %s", include_behavioral)
    log.info(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")

    df = load_hq_data(verbose)

    if dry_run:
        log.info("DRY RUN - No files saved")
        log.info("Would generate:")
        log.info("- 02_hq_composite_distribution.png")
        log.info("- 04_radar_by_quartile.png")
        if include_quartile:
            log.info("- 05_subscale_boxplots_by_quartile.png")
            log.info("- 06_subscale_contributions.png")
        if include_behavioral:
            log.info("- 07_behavioral_distributions.png")
            log.info("- 08_qq_normality_plots.png")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Generating plots...")

    # Default plots (continuous HQ)
    plot_hq_composite_distribution(df, OUTPUT_DIR, verbose)
    plot_radar_by_quartile(df, OUTPUT_DIR, verbose)

    # Optional: Additional quartile-based plots
    if include_quartile:
        log.info("Additional quartile-based plots...")
        plot_subscale_boxplots_by_quartile(df, OUTPUT_DIR, verbose)
        plot_subscale_contributions(df, OUTPUT_DIR, verbose)

    # Optional: Behavioral distributions and Q-Q plots
    if include_behavioral:
        log.info("Behavioral metric distributions...")
        df_behav = load_behavioral_data(verbose)
        plot_behavioral_distributions(df_behav, OUTPUT_DIR, verbose)
        plot_qq_normality(df, df_behav, OUTPUT_DIR, verbose)

    log.info("HQ VISUALIZATIONS COMPLETE")
    log.info("Output directory: %s", OUTPUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate HQ visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Default (composite distribution + quartile radar)
    python S02_03_plot_hq_visualizations.py

    # Include quartile-based boxplots and contribution chart
    python S02_03_plot_hq_visualizations.py --include-quartile

    # Include behavioral metric distributions and Q-Q plots
    python S02_03_plot_hq_visualizations.py --include-behavioral

    # Preview without saving
    python S02_03_plot_hq_visualizations.py --dry-run
        """,
    )
    parser.add_argument(
        "--include-quartile",
        action="store_true",
        help="Include quartile-based boxplots and contribution chart",
    )
    parser.add_argument(
        "--include-behavioral",
        action="store_true",
        help="Include behavioral metric distributions and Q-Q plots",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )

    args = parser.parse_args()

    main(
        include_quartile=args.include_quartile,
        include_behavioral=args.include_behavioral,
        dry_run=args.dry_run,
    )
