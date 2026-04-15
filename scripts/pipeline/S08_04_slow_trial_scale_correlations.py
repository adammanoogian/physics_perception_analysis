"""Test whether individual differences (PDI, CAPS, SPQ, HQ) predict slow vs regular trial performance.

Compares scale-error relationships between slow-motion (0.5x) and regular-speed
trials to assess speed-dependent sensitivity to physics violations.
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


from analysis_utils import mark_slow_trials

log.info("SLOW TRIALS x SCALE CORRELATIONS ANALYSIS")

V5_DATA_DIR = PROJECT_ROOT / "data/human_v5"
V5_FIGURES_DIR = PROJECT_ROOT / "figures/v5/slow_trials"

df = pd.read_csv(V5_DATA_DIR / "human_data_filtered.csv")

log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Mark slow trials
df = mark_slow_trials(df)
log.info(f"Slow trials: {df['is_slow_trial'].sum()}")
log.info(f"Regular trials: {(~df['is_slow_trial']).sum()}")


# Setup directories
V5_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def compute_slow_vs_regular_difference(df, metric_col):
    """
    Compute participant-level difference in performance on slow vs regular trials.

    Returns: DataFrame with columns [participant, scale_scores, slow_value, regular_value, difference]
    """
    # Split into slow and regular
    df_slow = df[df["is_slow_trial"]].copy()
    df_regular = df[~df["is_slow_trial"]].copy()

    # Aggregate to participant level - using correct column names from HQ scores file
    participant_slow = (
        df_slow.groupby("participant")
        .agg(
            {
                metric_col: "mean",
                "CAPS_Endorsement": "first",
                "PDI_Endorsement": "first",
                "SPQ_CognitivePerceptual": "first",
            }
        )
        .reset_index()
    )
    participant_slow.columns = [
        "participant",
        f"slow_{metric_col}",
        "caps",
        "pdi",
        "spq",
    ]

    participant_regular = (
        df_regular.groupby("participant").agg({metric_col: "mean"}).reset_index()
    )
    participant_regular.columns = ["participant", f"regular_{metric_col}"]

    # Merge
    participant_data = participant_slow.merge(participant_regular, on="participant")

    # Compute difference: slow - regular
    # Positive = better/higher on slow trials, Negative = worse/lower on slow trials
    participant_data["difference"] = (
        participant_data[f"slow_{metric_col}"]
        - participant_data[f"regular_{metric_col}"]
    )

    return participant_data


def plot_slow_benefit_by_scale(
    participant_data, scale_col, scale_name, metric_col, metric_name, output_path
):
    """
    Scatter plot: scale score vs slow trial benefit (slow - regular performance).

    Tests whether individual differences predict who benefits from slow motion.
    """
    df_plot = participant_data.dropna(subset=[scale_col, "difference"])

    if len(df_plot) < 5:
        log.info("[SKIP] Insufficient data for %s x %s", scale_name, metric_name)
        return

    # Regression
    try:
        r, p = stats.pearsonr(df_plot[scale_col], df_plot["difference"])
    except (ValueError, np.linalg.LinAlgError) as e:
        log.info(
            "[SKIP] Correlation failed for %s x %s: %s", scale_name, metric_name, e
        )
        return

    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(
        df_plot[scale_col],
        df_plot["difference"],
        alpha=0.7,
        s=120,
        edgecolor="black",
        color="#2C3E50",
    )

    # Regression line with error handling
    try:
        slope, intercept = np.polyfit(df_plot[scale_col], df_plot["difference"], 1)
    except (np.linalg.LinAlgError, ValueError) as e:
        log.info("[WARNING] polyfit failed: %s. Skipping regression line.", e)
        slope, intercept = 0, df_plot["difference"].mean()
    x_line = np.array([df_plot[scale_col].min(), df_plot[scale_col].max()])
    y_line = slope * x_line + intercept
    ax.plot(
        x_line, y_line, "r--", linewidth=2.5, alpha=0.7, label=f"r={r:.3f}, p={p:.4f}"
    )

    # Reference line at 0 (no difference)
    ax.axhline(y=0, color="gray", linestyle="-", alpha=0.5, linewidth=2)

    ax.set_xlabel(scale_name, fontsize=13, fontweight="bold")
    ax.set_ylabel(
        f"{metric_name} Benefit (Slow - Regular)", fontsize=13, fontweight="bold"
    )
    ax.set_title(
        f"{scale_name} vs Slow Trial Benefit: {metric_name}",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(fontsize=11, loc="best")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    log.info(f"[OK] {output_path.name}")
    log.info(f"r={r:.3f}, p={p:.4f}")


# ANALYSIS 1: SLOW BENEFIT vs SCALES
log.info("Computing slow vs regular differences...")

# Metrics to analyze
METRICS = {
    "abs_error_raw_directional": "Absolute Error",
    "error_raw_directional": "Directional Error",
    "slider.response": "Confidence",
}

# Scales to test
SCALES = {"caps": "CAPS Score", "pdi": "PDI Score", "spq": "SPQ Score"}

# Compute slow - regular differences for each metric
results = {}
for metric_col, metric_name in METRICS.items():
    if metric_col in df.columns:
        results[metric_col] = compute_slow_vs_regular_difference(df, metric_col)
        log.info(
            f"{metric_name}: computed slow - regular difference for {len(results[metric_col])} participants"
        )
    else:
        log.info("%s: [SKIP] Column not found", metric_name)


# GENERATE PLOTS: SCALE vs SLOW BENEFIT
log.info("Generating scale vs slow benefit plots...")

benefit_dir = V5_FIGURES_DIR / "scale_correlations"
benefit_dir.mkdir(parents=True, exist_ok=True)

for metric_col, metric_name in METRICS.items():
    if metric_col not in results:
        continue

    log.info("%s:", metric_name)

    participant_data = results[metric_col]

    for scale_col, scale_name in SCALES.items():
        if scale_col not in participant_data.columns:
            log.info("[SKIP] %s not found", scale_name)
            continue

        output_path = (
            benefit_dir / f"{scale_col}_vs_{metric_col.replace('.', '_')}_benefit.png"
        )

        plot_slow_benefit_by_scale(
            participant_data,
            scale_col=scale_col,
            scale_name=scale_name,
            metric_col=metric_col,
            metric_name=metric_name,
            output_path=output_path,
        )


# SAVE PARTICIPANT-LEVEL DATA
log.info("Saving participant-level slow trial data...")

# Merge all metrics
participant_slow_data = None

for metric_col in results.keys():
    if participant_slow_data is None:
        participant_slow_data = results[metric_col]
    else:
        # Merge on participant, keeping all difference columns
        diff_cols = [
            c
            for c in results[metric_col].columns
            if "difference" in c or "slow_" in c or "regular_" in c
        ]
        merge_cols = ["participant"] + diff_cols
        participant_slow_data = participant_slow_data.merge(
            results[metric_col][merge_cols], on="participant", how="outer"
        )

output_path = V5_DATA_DIR / "participant_slow_trial_effects.csv"
participant_slow_data.to_csv(output_path, index=False)

log.info("[OK] Saved %s", output_path)

# Summary
log.info("SLOW TRIALS x SCALE CORRELATIONS COMPLETE!")
log.info("Output directory: %s/", V5_FIGURES_DIR)
log.info("Generated plots:")
log.info(
    f"scale_correlations/ - Scale vs slow benefit regressions ({len(SCALES) * len(METRICS)} plots)"
)
log.info("Participant-level data: %s", output_path)
