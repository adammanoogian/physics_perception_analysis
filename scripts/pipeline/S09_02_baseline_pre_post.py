"""Baseline pre vs post analysis: control trials before and after physics violations.

Compares error, confidence, and RT in start vs end control blocks, testing
whether HQ effects differ by experimental phase.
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
from statsmodels.formula.api import mixedlm


DATA_FILE = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
HQ_FILE = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "by_subcondition" / "control_pre_post"
APPENDIX_DIR = OUTPUT_DIR / "appendix"
DATA_OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"

# Color scheme (consistent with project)
COLORS = {
    "pre": "#2166ac",  # Blue
    "post": "#b2182b",  # Red
}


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

    # Filter to control trials only
    df_control = df[
        df["condition_group"].isin(
            ["control_natural_physics_start", "control_natural_physics_end"]
        )
    ].copy()

    # Create pre/post label
    df_control["phase"] = df_control["condition_group"].map(
        {"control_natural_physics_start": "Pre", "control_natural_physics_end": "Post"}
    )

    # Compute absolute error
    df_control["abs_error"] = df_control["error_raw_directional"].abs()

    return df_control


def aggregate_by_participant(df):
    """Aggregate to participant-level means for pre and post."""
    # NOTE: Use reaction_time (physics prediction time: start click -> catch click)
    # NOT slider.rt (confidence rating time: how long to move the slider)
    rt_col = "reaction_time" if "reaction_time" in df.columns else "slider.rt"
    agg = (
        df.groupby(["participant", "phase"])
        .agg(
            {
                "abs_error": "mean",
                "slider.response": "mean",
                rt_col: "mean",
                "HQ_composite": "first",
            }
        )
        .reset_index()
    )

    agg.columns = [
        "participant",
        "phase",
        "abs_error",
        "confidence",
        "reaction_time",
        "HQ_composite",
    ]

    return agg


def run_statistics(df_agg):
    """Run all statistical analyses."""
    results = []

    # Get participants with both pre and post
    pre = df_agg[df_agg["phase"] == "Pre"].set_index("participant")
    post = df_agg[df_agg["phase"] == "Post"].set_index("participant")
    common = list(set(pre.index) & set(post.index))

    pre_common = pre.loc[common]
    post_common = post.loc[common]

    metrics = [
        ("abs_error", "Absolute Error"),
        ("confidence", "Confidence"),
        ("reaction_time", "Reaction Time"),
    ]

    log.info(f"WITHIN-SUBJECTS PAIRED T-TESTS (N={len(common)})")

    for metric, label in metrics:
        pre_vals = pre_common[metric].dropna().values
        post_vals = post_common[metric].dropna().values

        # Ensure same length
        valid_idx = pre_common[metric].notna() & post_common[metric].notna()
        pre_vals = pre_common.loc[valid_idx, metric].values
        post_vals = post_common.loc[valid_idx, metric].values

        if len(pre_vals) < 3:
            continue

        t_stat, p_val = stats.ttest_rel(pre_vals, post_vals)
        diff = post_vals - pre_vals
        d = diff.mean() / diff.std() if diff.std() > 0 else 0

        log.info("%s:", label)
        log.info(f"Pre:  M={pre_vals.mean():.4f}, SD={pre_vals.std():.4f}")
        log.info(f"Post: M={post_vals.mean():.4f}, SD={post_vals.std():.4f}")
        log.info(f"t({len(pre_vals) - 1})={t_stat:.2f}, p={p_val:.4f}, d={d:.2f}")

        results.append(
            {
                "analysis": "paired_ttest",
                "metric": metric,
                "pre_mean": pre_vals.mean(),
                "pre_sd": pre_vals.std(),
                "post_mean": post_vals.mean(),
                "post_sd": post_vals.std(),
                "t": t_stat,
                "p": p_val,
                "d": d,
                "n": len(pre_vals),
            }
        )

    log.info("HQ REGRESSIONS BY PHASE")

    for phase in ["Pre", "Post"]:
        phase_data = df_agg[df_agg["phase"] == phase].dropna(subset=["HQ_composite"])
        log.info(f"{phase} (N={len(phase_data)}):")

        for metric, label in metrics:
            valid = phase_data.dropna(subset=[metric])
            if len(valid) < 3:
                continue

            r, p = stats.pearsonr(valid["HQ_composite"], valid[metric])
            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            log.info(f"HQ x {label}: r={r:.3f}, p={p:.4f} {sig}")

            results.append(
                {
                    "analysis": "hq_regression",
                    "phase": phase,
                    "metric": metric,
                    "r": r,
                    "p": p,
                    "n": len(valid),
                }
            )

    return pd.DataFrame(results)


def run_phase_hq_interaction(df_agg):
    """
    Run repeated-measures mixed model testing Phase × HQ interaction.

    Model: metric ~ Phase + HQ + Phase:HQ + (1|participant)

    Tests whether the HQ slope differs between Pre and Post phases.
    """
    results = []

    # Prepare long-format data with both phases
    df_long = df_agg.copy()
    df_long = df_long.dropna(subset=["HQ_composite"])

    # Code phase as numeric for interaction
    df_long["phase_numeric"] = (df_long["phase"] == "Post").astype(int)

    # Center HQ for interpretability
    df_long["HQ_centered"] = df_long["HQ_composite"] - df_long["HQ_composite"].mean()

    metrics = [
        ("abs_error", "Absolute Error"),
        ("confidence", "Confidence"),
        ("reaction_time", "Reaction Time"),
    ]

    log.info("PHASE x HQ INTERACTION (Mixed Model)")
    log.info("Model: metric ~ Phase + HQ + Phase:HQ + (1|participant)")

    for metric, label in metrics:
        df_valid = df_long.dropna(subset=[metric])

        # Check we have enough data
        n_participants = df_valid["participant"].nunique()
        if n_participants < 10:
            log.info("%s: Insufficient data (n=%s)", label, n_participants)
            continue

        try:
            # Fit mixed model with random intercept for participant
            model = mixedlm(
                f"{metric} ~ phase_numeric * HQ_centered",
                data=df_valid,
                groups=df_valid["participant"],
            )
            result = model.fit(reml=True)

            # Extract key parameters
            phase_coef = result.params.get("phase_numeric", np.nan)
            phase_p = result.pvalues.get("phase_numeric", np.nan)

            hq_coef = result.params.get("HQ_centered", np.nan)
            hq_p = result.pvalues.get("HQ_centered", np.nan)

            interaction_coef = result.params.get("phase_numeric:HQ_centered", np.nan)
            interaction_p = result.pvalues.get("phase_numeric:HQ_centered", np.nan)

            sig_int = (
                "**" if interaction_p < 0.01 else ("*" if interaction_p < 0.05 else "")
            )
            sig_phase = "**" if phase_p < 0.01 else ("*" if phase_p < 0.05 else "")
            sig_hq = "**" if hq_p < 0.01 else ("*" if hq_p < 0.05 else "")

            log.info("%s (N=%s):", label, n_participants)
            log.info(
                f"Phase (Post-Pre): b={phase_coef:.4f}, p={phase_p:.4f} {sig_phase}"
            )
            log.info(f"HQ (main effect):     b={hq_coef:.4f}, p={hq_p:.4f} {sig_hq}")
            log.info(
                f"Phase x HQ: b={interaction_coef:.4f}, p={interaction_p:.4f} {sig_int}"
            )

            if interaction_p < 0.05:
                log.info(
                    "[SIG] Significant interaction: HQ effect differs between phases"
                )

            results.append(
                {
                    "analysis": "phase_hq_interaction",
                    "metric": metric,
                    "phase_beta": phase_coef,
                    "phase_p": phase_p,
                    "hq_beta": hq_coef,
                    "hq_p": hq_p,
                    "interaction_beta": interaction_coef,
                    "interaction_p": interaction_p,
                    "n_participants": n_participants,
                }
            )

        except Exception as e:
            log.info("%s: Model failed - %s", label, e)

    return pd.DataFrame(results)


def plot_hq_regression_by_phase(df_agg, metric, label, filename, output_dir):
    """Create HQ regression plot with pre and post overlaid."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Z-score HQ for plotting (correlation unchanged, just rescales x-axis)
    df_plot = df_agg.copy()
    hq_mean = df_plot["HQ_composite"].mean()
    hq_std = df_plot["HQ_composite"].std()
    df_plot["HQ_z"] = (df_plot["HQ_composite"] - hq_mean) / hq_std

    pre_data = df_plot[
        (df_plot["phase"] == "Pre") & df_plot["HQ_z"].notna() & df_plot[metric].notna()
    ]
    post_data = df_plot[
        (df_plot["phase"] == "Post") & df_plot["HQ_z"].notna() & df_plot[metric].notna()
    ]

    # Scatter points
    ax.scatter(
        pre_data["HQ_z"],
        pre_data[metric],
        c=COLORS["pre"],
        alpha=0.5,
        s=50,
        label="Pre (start)",
        edgecolors="white",
        linewidth=0.5,
    )
    ax.scatter(
        post_data["HQ_z"],
        post_data[metric],
        c=COLORS["post"],
        alpha=0.5,
        s=50,
        label="Post (end)",
        edgecolors="white",
        linewidth=0.5,
    )

    # Regression lines with statistics
    legend_labels = []
    for data, color, phase_label in [
        (pre_data, COLORS["pre"], "Pre"),
        (post_data, COLORS["post"], "Post"),
    ]:
        if len(data) > 2:
            slope, intercept, r, p, se = stats.linregress(data["HQ_z"], data[metric])
            x_line = np.linspace(data["HQ_z"].min(), data["HQ_z"].max(), 100)
            y_line = slope * x_line + intercept

            linestyle = "-" if p < 0.05 else "--"
            linewidth = 2.5 if p < 0.05 else 2
            ax.plot(
                x_line, y_line, color=color, linewidth=linewidth, linestyle=linestyle
            )

            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            legend_labels.append(f"{phase_label}: r={r:.2f}, p={p:.3f}{sig}")

    ax.set_xlabel("HQ Composite (z-scored)", fontweight="bold", fontsize=11)
    ax.set_ylabel(label, fontweight="bold", fontsize=11)
    ax.set_title(
        f"HQ x {label}: Pre vs Post Exposure\n(solid = p<.05, dashed = ns)",
        fontweight="bold",
        fontsize=12,
    )

    # Custom legend
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLORS["pre"],
            markersize=8,
            label=legend_labels[0] if len(legend_labels) > 0 else "Pre",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLORS["post"],
            markersize=8,
            label=legend_labels[1] if len(legend_labels) > 1 else "Post",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=10, framealpha=0.9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {output_dir / filename}")


def plot_combined_main_panel(df_agg, output_dir):
    """Create combined panel with absolute error and confidence."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Z-score HQ for plotting (correlation unchanged, just rescales x-axis)
    df_plot = df_agg.copy()
    hq_mean = df_plot["HQ_composite"].mean()
    hq_std = df_plot["HQ_composite"].std()
    df_plot["HQ_z"] = (df_plot["HQ_composite"] - hq_mean) / hq_std

    metrics = [("abs_error", "Absolute Error"), ("confidence", "Confidence")]

    for idx, (metric, label) in enumerate(metrics):
        ax = axes[idx]

        pre_data = df_plot[
            (df_plot["phase"] == "Pre")
            & df_plot["HQ_z"].notna()
            & df_plot[metric].notna()
        ]
        post_data = df_plot[
            (df_plot["phase"] == "Post")
            & df_plot["HQ_z"].notna()
            & df_plot[metric].notna()
        ]

        # Scatter
        ax.scatter(
            pre_data["HQ_z"],
            pre_data[metric],
            c=COLORS["pre"],
            alpha=0.5,
            s=45,
            edgecolors="white",
            linewidth=0.5,
        )
        ax.scatter(
            post_data["HQ_z"],
            post_data[metric],
            c=COLORS["post"],
            alpha=0.5,
            s=45,
            edgecolors="white",
            linewidth=0.5,
        )

        # Regressions
        legend_labels = []
        for data, color, phase_label in [
            (pre_data, COLORS["pre"], "Pre"),
            (post_data, COLORS["post"], "Post"),
        ]:
            if len(data) > 2:
                slope, intercept, r, p, se = stats.linregress(
                    data["HQ_z"], data[metric]
                )
                x_line = np.linspace(data["HQ_z"].min(), data["HQ_z"].max(), 100)
                y_line = slope * x_line + intercept

                linestyle = "-" if p < 0.05 else "--"
                linewidth = 2.5 if p < 0.05 else 2
                ax.plot(
                    x_line,
                    y_line,
                    color=color,
                    linewidth=linewidth,
                    linestyle=linestyle,
                )

                sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
                legend_labels.append(f"{phase_label}: r={r:.2f}, p={p:.3f}{sig}")

        ax.set_xlabel("HQ Composite (z-scored)", fontweight="bold", fontsize=11)
        ax.set_ylabel(label, fontweight="bold", fontsize=11)
        ax.set_title(f"HQ x {label}", fontweight="bold", fontsize=12)

        handles = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COLORS["pre"],
                markersize=8,
                label=legend_labels[0] if len(legend_labels) > 0 else "Pre",
            ),
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COLORS["post"],
                markersize=8,
                label=legend_labels[1] if len(legend_labels) > 1 else "Post",
            ),
        ]
        ax.legend(handles=handles, loc="best", fontsize=9, framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        "Control Trials: Pre vs Post Exposure to Physics Violations\n(solid = p<.05, dashed = ns)",
        fontweight="bold",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_dir / "pre_post_hq_regressions.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    log.info(f"Saved: {output_dir / 'pre_post_hq_regressions.png'}")


def main():
    log.info("BASELINE PRE vs POST ANALYSIS")

    df = load_data()
    log.info(f"Loaded {len(df)} control trials")
    log.info(f"Pre: {(df['phase'] == 'Pre').sum()}")
    log.info(f"Post: {(df['phase'] == 'Post').sum()}")

    # Aggregate
    df_agg = aggregate_by_participant(df)

    # Run statistics
    stats_df = run_statistics(df_agg)

    # Run Phase × HQ interaction analysis
    interaction_df = run_phase_hq_interaction(df_agg)

    # Save statistics
    DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(DATA_OUTPUT_DIR / "pre_post_statistics.csv", index=False)
    interaction_df.to_csv(DATA_OUTPUT_DIR / "phase_hq_interaction.csv", index=False)
    log.info(f"Saved statistics: {DATA_OUTPUT_DIR / 'pre_post_statistics.csv'}")
    log.info(f"Saved interaction: {DATA_OUTPUT_DIR / 'phase_hq_interaction.csv'}")

    # Create plots
    log.info("CREATING PLOTS")

    # Main figures (absolute error, confidence)
    plot_hq_regression_by_phase(
        df_agg, "abs_error", "Absolute Error", "hq_abs_error_pre_post.png", OUTPUT_DIR
    )
    plot_hq_regression_by_phase(
        df_agg, "confidence", "Confidence", "hq_confidence_pre_post.png", OUTPUT_DIR
    )
    plot_combined_main_panel(df_agg, OUTPUT_DIR)

    # Appendix figure (reaction time)
    APPENDIX_DIR.mkdir(parents=True, exist_ok=True)
    plot_hq_regression_by_phase(
        df_agg,
        "reaction_time",
        "Reaction Time (s)",
        "hq_reaction_time_pre_post.png",
        APPENDIX_DIR,
    )

    log.info("COMPLETE")
    log.info("Main figures: %s", OUTPUT_DIR)
    log.info("Appendix figures: %s", APPENDIX_DIR)

    return df_agg, stats_df


if __name__ == "__main__":
    df_agg, stats_df = main()
