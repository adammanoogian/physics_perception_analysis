"""Plot mouse movement metric correlation matrices and scale regression plots."""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_matrix(df, output_path):
    """Heatmap of correlations between all metrics."""
    metric_cols = [
        "total_tracking_duration",
        "post_collision_rt",
        "post_occlusion_rt",
        "dwell_time_vertical",
        "dwell_time_distance",
        "initial_pause_duration",
        "mean_velocity",
        "mean_velocity_post_dwell",
        "peak_velocity",
        "path_length",
        "path_efficiency",
        "pre_collision_angle_aligned",
        "post_collision_angle_aligned",
        "pre_collision_directional_bias",
        "post_collision_directional_bias",
    ]

    # Add behavioral metrics if available
    if "error_from_physics" in df.columns:
        metric_cols.append("error_from_physics")
    if "abs_error_from_physics" in df.columns:
        metric_cols.append("abs_error_from_physics")
    if "slider.response" in df.columns:
        metric_cols.append("slider.response")

    # Filter to available columns
    available_cols = [col for col in metric_cols if col in df.columns]

    df_corr = df[available_cols].corr(method="spearman")

    # Create plot
    fig, ax = plt.subplots(figsize=(16, 14))

    # Custom colormap
    cmap = sns.diverging_palette(250, 10, as_cmap=True)

    sns.heatmap(
        df_corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
        annot_kws={"size": 8},
    )

    ax.set_title(
        "Mouse Metrics Correlation Matrix (Spearman)",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )

    # Rotate labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_scale_regressions(df, scale_tests, output_dir):
    """Plot significant scale correlations."""
    # Filter to significant results
    sig_tests = (
        scale_tests[scale_tests["significant"] == True]
        if len(scale_tests) > 0
        else pd.DataFrame()
    )

    if len(sig_tests) == 0:
        log.info("No significant scale correlations to plot")
        return

    # Group by scale
    for scale in sig_tests["scale"].unique():
        scale_tests_filtered = sig_tests[sig_tests["scale"] == scale]

        # Create subplots
        n_plots = len(scale_tests_filtered)
        n_cols = min(3, n_plots)
        n_rows = int(np.ceil(n_plots / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        if n_plots == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        scale_col = f"total_{scale.lower()}_score"

        # Check if scale column exists in dataframe
        if scale_col not in df.columns:
            log.info("Skipping %s - column %s not found in data", scale, scale_col)
            plt.close(fig)
            continue

        for idx, (_, test) in enumerate(scale_tests_filtered.iterrows()):
            metric = test["metric"]

            # Check if metric exists
            if metric not in df.columns:
                log.info("Skipping %s for %s - column not found", metric, scale)
                continue

            df_clean = df[[scale_col, metric]].dropna()

            if len(df_clean) == 0:
                log.info("Skipping %s for %s - no valid data", metric, scale)
                continue

            ax = axes[idx]
            ax.scatter(
                df_clean[scale_col],
                df_clean[metric],
                alpha=0.5,
                s=30,
                color="#3498db",
                edgecolors="black",
                linewidth=0.5,
            )

            # Add regression line
            z = np.polyfit(df_clean[scale_col], df_clean[metric], 1)
            p = np.poly1d(z)
            x_line = np.linspace(
                df_clean[scale_col].min(), df_clean[scale_col].max(), 100
            )
            ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8)

            ax.set_xlabel(f"{scale} Score", fontsize=11)
            ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
            ax.set_title(
                f"r={test['correlation']:.3f}, p={test['p_value']:.4f}",
                fontsize=11,
                fontweight="bold",
            )
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(n_plots, len(axes)):
            axes[idx].axis("off")

        plt.suptitle(
            f"{scale} Correlations with Mouse Metrics",
            fontsize=14,
            fontweight="bold",
            y=1.00,
        )
        plt.tight_layout()

        output_path = output_dir / f"scale_regressions_{scale.lower()}.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        log.info(f"Created: {output_path.name}")


def main():
    log.info("PLOTTING MOUSE MOVEMENT METRICS")

    log.info("1. Loading data...")
    metrics_path = PROJECT_ROOT / "validation/outputs/data/mouse_movement_metrics.csv"

    if not metrics_path.exists():
        log.error("Mouse metrics file not found")
        return

    try:
        df_metrics = pd.read_csv(metrics_path)
    except pd.errors.EmptyDataError:
        log.error("Mouse metrics file is empty - skipping analysis")
        return

    if len(df_metrics) == 0:
        log.warning("No mouse tracking data - skipping analysis")
        return

    log.info(f"Mouse metrics: {len(df_metrics)} trials")

    # Load behavioral data - use V5 human_data_cleaned
    behav_path = PROJECT_ROOT / "data/human_v5/human_data_filtered.csv"
    if not behav_path.exists():
        log.error(f"Behavioral data not found: {behav_path}")
        return

    df_behav = pd.read_csv(behav_path)

    # Merge
    df = pd.merge(
        df_metrics,
        df_behav,
        left_on=["participant", "trial_num"],
        right_on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
    )

    log.info(f"Merged data: {len(df)} trials")

    # Add behavioral metrics (error from physics) - use v5 column names
    if "error_from_physics" not in df.columns:
        if "error_raw_directional" in df.columns:
            df["error_from_physics"] = df["error_raw_directional"]
            df["abs_error_from_physics"] = df["abs_error_raw_directional"]
        elif "mouse.x" in df.columns and "physics_aligned_x" in df.columns:
            df["error_from_physics"] = df["mouse.x"] - df["physics_aligned_x"]
            df["abs_error_from_physics"] = df["error_from_physics"].abs()

    # Load scale data from V5
    pdi_path = PROJECT_ROOT / "data/human_v5/pdi_scale.csv"
    if pdi_path.exists():
        try:
            df_pdi = pd.read_csv(pdi_path)
            pdi_cols = [col for col in df_pdi.columns if "pdi.block_1/q" in col]
            if len(pdi_cols) > 0:
                df_pdi["total_pdi_score"] = 0
                for col in pdi_cols:
                    if df_pdi[col].dtype == "object":
                        df_pdi["total_pdi_score"] += df_pdi[col].apply(
                            lambda x: 1 if str(x).upper() == "TRUE" else 0
                        )
                    else:
                        df_pdi["total_pdi_score"] += df_pdi[col].fillna(0)
                df = pd.merge(
                    df,
                    df_pdi[["participant", "total_pdi_score"]],
                    on="participant",
                    how="left",
                )
        except Exception as e:
            log.info("Warning: Could not load PDI scale data: %s", e)

    spq_path = PROJECT_ROOT / "data/human_v5/spq_scale.csv"
    if spq_path.exists():
        try:
            df_spq = pd.read_csv(spq_path)
            spq_cols = [
                col
                for col in df_spq.columns
                if "spu_bru.block_1/q" in col or "spq.block_1/q" in col
            ]
            if len(spq_cols) > 0:
                df_spq["total_spq_score"] = df_spq[spq_cols].fillna(0).sum(axis=1)
                df = pd.merge(
                    df,
                    df_spq[["participant", "total_spq_score"]],
                    on="participant",
                    how="left",
                )
        except Exception as e:
            log.info("Warning: Could not load SPQ scale data: %s", e)

    caps_path = PROJECT_ROOT / "data/human_v5/caps_scale.csv"
    if caps_path.exists():
        try:
            df_caps = pd.read_csv(caps_path)
            caps_cols = [
                col
                for col in df_caps.columns
                if "cape.block_1/q" in col and "_" not in col.split("/")[-1]
            ]
            if len(caps_cols) > 0:
                df_caps["total_caps_score"] = 0
                for col in caps_cols:
                    if df_caps[col].dtype == "object":
                        df_caps["total_caps_score"] += df_caps[col].apply(
                            lambda x: 1 if str(x).upper() == "TRUE" else 0
                        )
                    else:
                        df_caps["total_caps_score"] += df_caps[col].fillna(0)
                df = pd.merge(
                    df,
                    df_caps[["participant", "total_caps_score"]],
                    on="participant",
                    how="left",
                )
        except Exception as e:
            log.info("Warning: Could not load CAPS scale data: %s", e)

    # Load test results (optional)
    log.info("2. Loading test results...")
    scale_tests_path = (
        PROJECT_ROOT / "validation/outputs/statistics/mouse_metrics_scale_tests.csv"
    )

    if not scale_tests_path.exists():
        log.warning("Scale tests not found - will skip regression plots")
        df_scale_tests = pd.DataFrame()  # Empty dataframe
    else:
        df_scale_tests = pd.read_csv(scale_tests_path)

    output_dir = PROJECT_ROOT / "figures/v5/mouse_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    # CORRELATION MATRIX
    log.info("CREATING CORRELATION MATRIX")

    log.info("Creating correlation heatmap...")
    plot_correlation_matrix(df, output_dir / "correlation_matrix.png")

    # SCALE REGRESSIONS
    log.info("CREATING SCALE REGRESSION PLOTS")

    regression_dir = output_dir / "scale_regressions"
    regression_dir.mkdir(parents=True, exist_ok=True)

    if len(df_scale_tests) > 0:
        plot_scale_regressions(df, df_scale_tests, regression_dir)
    else:
        log.info("Skipping scale regressions (no test results found)")

    # SUMMARY
    log.info("SUMMARY")

    log.info("Output directory: %s", output_dir)
    log.info("Scale regressions: %s", regression_dir)


if __name__ == "__main__":
    main()
