"""Analyze directional error bias in control trials before and after collision.

Compares pre- and post-collision directional bias in natural-physics baseline
trials to characterize inherent tracking tendencies.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_v5_batch_data():
    """Load task v5 batch data."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
    if not batch_data_path.exists():
        raise FileNotFoundError(f"Batch data not found at {batch_data_path}")

    batch_data = np.load(batch_data_path, allow_pickle=True)
    log.info(f"Loaded {len(batch_data)} trials from batch_data.npy")
    return batch_data


def extract_control_trials(batch_data):
    """
    Extract control trials from batch data.

    Control trials:
    - condition_group = 'control_natural_physics_start' (trials 0-5)
    - condition_group = 'control_natural_physics_end' (trials 74-79)
    - Have natural physics: overlap=1.0, egress=0.0, temporal=0
    """
    control_trials = []

    for trial in batch_data:
        # Check if this is a control trial
        if "condition_group" in trial:
            if "control" in trial["condition_group"].lower():
                control_trials.append(trial)

    log.info(f"Found {len(control_trials)} control trials")
    return control_trials


def compute_directional_angle(x, y, endpoint_x, endpoint_y):
    """
    Compute angle from current position toward endpoint.
    Returns angle in degrees.
    """
    dx = endpoint_x - x
    dy = endpoint_y - y

    if dx == 0 and dy == 0:
        return np.nan

    angle = np.degrees(np.arctan2(dy, dx))
    return angle


def analyze_directional_error_phased(trial, collision_time=None):
    """
    Analyze directional error separately for pre and post collision phases.

    Returns dict with:
    - pre_angle_aligned: mean angle toward aligned endpoint before collision
    - post_angle_aligned: mean angle toward aligned endpoint after collision
    - pre_angle_violating: mean angle toward violating endpoint before collision
    - post_angle_violating: mean angle toward violating endpoint after collision
    - pre_directional_bias: aligned - violating (positive = more toward aligned)
    - post_directional_bias: aligned - violating (positive = more toward aligned)
    - change_in_bias: post_bias - pre_bias
    """
    # Extract trajectory data
    pred_x = trial.get("mousePhysics", {}).get("prediction_x", [])
    pred_y = trial.get("mousePhysics", {}).get("prediction_y", [])
    pred_time = trial.get("mousePhysics", {}).get("prediction_time", [])

    # Extract endpoint positions
    aligned_x = trial.get("physics_aligned_x", np.nan)
    aligned_y = trial.get("physics_aligned_y", np.nan)
    violating_x = trial.get("physics_violating_x", np.nan)
    violating_y = trial.get("physics_violating_y", np.nan)

    # Get collision time
    if collision_time is None:
        collision_time = trial.get("collision_time", np.nan)

    # Convert to arrays
    pred_x = np.array(pred_x) if isinstance(pred_x, list) else pred_x
    pred_y = np.array(pred_y) if isinstance(pred_y, list) else pred_y
    pred_time = np.array(pred_time) if isinstance(pred_time, list) else pred_time

    if len(pred_x) == 0 or len(pred_time) == 0 or np.isnan(collision_time):
        return {
            "pre_angle_aligned": np.nan,
            "post_angle_aligned": np.nan,
            "pre_angle_violating": np.nan,
            "post_angle_violating": np.nan,
            "pre_directional_bias": np.nan,
            "post_directional_bias": np.nan,
            "change_in_bias": np.nan,
        }

    # Split into pre and post collision phases
    pre_mask = pred_time < collision_time
    post_mask = pred_time >= collision_time

    pre_x = pred_x[pre_mask]
    pre_y = pred_y[pre_mask]
    post_x = pred_x[post_mask]
    post_y = pred_y[post_mask]

    # Compute angles for pre-collision phase
    pre_angles_aligned = []
    pre_angles_violating = []
    for x, y in zip(pre_x, pre_y):
        angle_aligned = compute_directional_angle(x, y, aligned_x, aligned_y)
        angle_violating = compute_directional_angle(x, y, violating_x, violating_y)
        if not np.isnan(angle_aligned):
            pre_angles_aligned.append(angle_aligned)
        if not np.isnan(angle_violating):
            pre_angles_violating.append(angle_violating)

    # Compute angles for post-collision phase
    post_angles_aligned = []
    post_angles_violating = []
    for x, y in zip(post_x, post_y):
        angle_aligned = compute_directional_angle(x, y, aligned_x, aligned_y)
        angle_violating = compute_directional_angle(x, y, violating_x, violating_y)
        if not np.isnan(angle_aligned):
            post_angles_aligned.append(angle_aligned)
        if not np.isnan(angle_violating):
            post_angles_violating.append(angle_violating)

    # Compute mean angles and biases
    pre_mean_aligned = (
        np.mean(pre_angles_aligned) if len(pre_angles_aligned) > 0 else np.nan
    )
    pre_mean_violating = (
        np.mean(pre_angles_violating) if len(pre_angles_violating) > 0 else np.nan
    )
    post_mean_aligned = (
        np.mean(post_angles_aligned) if len(post_angles_aligned) > 0 else np.nan
    )
    post_mean_violating = (
        np.mean(post_angles_violating) if len(post_angles_violating) > 0 else np.nan
    )

    # Directional bias: positive = more toward aligned endpoint
    pre_bias = (
        pre_mean_aligned - pre_mean_violating
        if not (np.isnan(pre_mean_aligned) or np.isnan(pre_mean_violating))
        else np.nan
    )
    post_bias = (
        post_mean_aligned - post_mean_violating
        if not (np.isnan(post_mean_aligned) or np.isnan(post_mean_violating))
        else np.nan
    )
    change_in_bias = (
        post_bias - pre_bias
        if not (np.isnan(pre_bias) or np.isnan(post_bias))
        else np.nan
    )

    return {
        "pre_angle_aligned": pre_mean_aligned,
        "post_angle_aligned": post_mean_aligned,
        "pre_angle_violating": pre_mean_violating,
        "post_angle_violating": post_mean_violating,
        "pre_directional_bias": pre_bias,
        "post_directional_bias": post_bias,
        "change_in_bias": change_in_bias,
    }


def create_directional_error_plot(df_results, output_dir):
    """
    Create plot comparing pre vs post collision directional bias.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Pre vs Post Directional Bias
    ax = axes[0, 0]
    phases = ["Pre-Collision", "Post-Collision"]
    means = [
        df_results["pre_directional_bias"].mean(),
        df_results["post_directional_bias"].mean(),
    ]
    sems = [
        df_results["pre_directional_bias"].sem(),
        df_results["post_directional_bias"].sem(),
    ]

    bars = ax.bar(
        phases,
        means,
        yerr=sems,
        capsize=5,
        color=["#3498db", "#e74c3c"],
        alpha=0.7,
        edgecolor="black",
    )
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_ylabel(
        "Directional Bias\n(toward aligned - toward violating)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_title(
        "Control Trials: Pre vs Post Collision", fontsize=12, fontweight="bold"
    )
    ax.grid(axis="y", alpha=0.3)

    # Plot 2: Change in Directional Bias
    ax = axes[0, 1]
    change_mean = df_results["change_in_bias"].mean()
    change_sem = df_results["change_in_bias"].sem()

    bar = ax.bar(
        ["Change in Bias"],
        [change_mean],
        yerr=change_sem,
        capsize=5,
        color="#9b59b6",
        alpha=0.7,
        edgecolor="black",
    )
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_ylabel(
        "Change in Directional Bias\n(post - pre)", fontsize=11, fontweight="bold"
    )
    ax.set_title("Change After Collision", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Plot 3: Distribution of individual trial changes
    ax = axes[1, 0]
    valid_changes = df_results["change_in_bias"].dropna()
    ax.hist(valid_changes, bins=15, color="#16a085", alpha=0.7, edgecolor="black")
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=2, alpha=0.5)
    ax.axvline(
        x=valid_changes.mean(),
        color="red",
        linestyle="-",
        linewidth=2,
        label=f"Mean = {valid_changes.mean():.2f}",
    )
    ax.set_xlabel("Change in Directional Bias", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Trials", fontsize=11, fontweight="bold")
    ax.set_title("Distribution of Changes", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Plot 4: Pre and Post distributions
    ax = axes[1, 1]
    pre_bias = df_results["pre_directional_bias"].dropna()
    post_bias = df_results["post_directional_bias"].dropna()

    ax.hist(
        pre_bias,
        bins=15,
        alpha=0.6,
        label="Pre-Collision",
        color="#3498db",
        edgecolor="black",
    )
    ax.hist(
        post_bias,
        bins=15,
        alpha=0.6,
        label="Post-Collision",
        color="#e74c3c",
        edgecolor="black",
    )
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=2, alpha=0.5)
    ax.axvline(
        x=pre_bias.mean(), color="#3498db", linestyle="-", linewidth=2, alpha=0.8
    )
    ax.axvline(
        x=post_bias.mean(), color="#e74c3c", linestyle="-", linewidth=2, alpha=0.8
    )
    ax.set_xlabel("Directional Bias", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Trials", fontsize=11, fontweight="bold")
    ax.set_title("Pre vs Post Bias Distributions", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = output_dir / "control_trials_directional_error.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved plot to %s", output_path)
    plt.close()


def main():
    """Main analysis pipeline."""
    log.info("CONTROL TRIALS DIRECTIONAL ERROR ANALYSIS")

    log.info("1. Loading batch data...")
    batch_data = load_v5_batch_data()

    # Extract control trials
    log.info("2. Extracting control trials...")
    control_trials = extract_control_trials(batch_data)

    if len(control_trials) == 0:
        log.error("No control trials found!")
        return

    # Analyze directional error for each control trial
    log.info("3. Analyzing directional error...")
    results = []
    for trial in control_trials:
        trial_num = trial.get("trial_number", np.nan)
        block_type = trial.get("block_type", "unknown")
        condition_group = trial.get("condition_group", "unknown")

        metrics = analyze_directional_error_phased(trial)
        metrics["trial_number"] = trial_num
        metrics["block_type"] = block_type
        metrics["condition_group"] = condition_group

        results.append(metrics)

    df_results = pd.DataFrame(results)

    # Print summary statistics
    log.info("4. Summary Statistics:")
    log.info(f"Number of control trials analyzed: {len(df_results)}")
    log.info("Pre-collision directional bias:")
    log.info(f"Mean: {df_results['pre_directional_bias'].mean():.3f}")
    log.info(f"SEM:  {df_results['pre_directional_bias'].sem():.3f}")
    log.info("Post-collision directional bias:")
    log.info(f"Mean: {df_results['post_directional_bias'].mean():.3f}")
    log.info(f"SEM:  {df_results['post_directional_bias'].sem():.3f}")
    log.info("Change in directional bias (post - pre):")
    log.info(f"Mean: {df_results['change_in_bias'].mean():.3f}")
    log.info(f"SEM:  {df_results['change_in_bias'].sem():.3f}")

    # Perform paired t-test
    from scipy import stats

    pre_bias = df_results["pre_directional_bias"].dropna()
    post_bias = df_results["post_directional_bias"].dropna()

    if len(pre_bias) > 0 and len(post_bias) > 0:
        # Match indices for paired test
        valid_idx = (
            df_results[["pre_directional_bias", "post_directional_bias"]].dropna().index
        )
        pre_bias_paired = df_results.loc[valid_idx, "pre_directional_bias"]
        post_bias_paired = df_results.loc[valid_idx, "post_directional_bias"]

        t_stat, p_value = stats.ttest_rel(pre_bias_paired, post_bias_paired)
        log.info("Paired t-test (pre vs post):")
        log.info(f"t-statistic: {t_stat:.3f}")
        log.info(f"p-value: {p_value:.4f}")
        log.info(f"Significant: {'Yes' if p_value < 0.05 else 'No'}")

    output_dir = PROJECT_ROOT / "figures" / "v5" / "control_trials_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create plot
    log.info("5. Creating plot...")
    create_directional_error_plot(df_results, output_dir)

    # Save results to CSV
    output_csv = output_dir / "control_trials_directional_metrics.csv"
    df_results.to_csv(output_csv, index=False)
    log.info("Saved results to %s", output_csv)

    log.info("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
