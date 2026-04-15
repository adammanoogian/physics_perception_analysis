"""Analyze egress trajectory shift: launch angle x egress interaction.

Computes angular discrepancy, direction reversals, and trajectory jarring
scores to quantify how egress magnitude interacts with launch angle.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


from analysis_utils import sort_condition_values


def load_v5_batch_data():
    """Load task v5 batch data."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
    if not batch_data_path.exists():
        raise FileNotFoundError(f"Batch data not found at {batch_data_path}")

    batch_data = np.load(batch_data_path, allow_pickle=True)
    log.info(f"Loaded {len(batch_data)} trials from batch_data.npy")
    return batch_data


def extract_egress_trials(batch_data):
    """
    Extract egress-only trials from batch data (including egress=0 controls).

    Uses condition_group to identify trials in the egress_only block,
    which includes both manipulation (egress != 0) and control (egress = 0) trials.
    """
    egress_trials = []

    for trial in batch_data:
        condition_group = trial.get("condition_group", "")
        block_type = trial.get("block_type", "")

        # Use condition_group to get egress_only trials (includes controls)
        if condition_group == "egress_only" and block_type == "michotte_angle":
            egress_trials.append(trial)

    log.info(
        f"Found {len(egress_trials)} egress-only trials (including egress=0 controls)"
    )
    return egress_trials


def compute_trajectory_angle(vx, vy):
    """
    Compute trajectory angle from velocity components.
    Returns angle in degrees (-180 to 180).
    0° = moving right
    90° = moving up
    -90° = moving down
    180° or -180° = moving left
    """
    if vx == 0 and vy == 0:
        return np.nan

    angle = np.degrees(np.arctan2(vy, vx))
    return angle


def normalize_angle_to_180(angle):
    """Normalize angle to [-180, 180] range."""
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def compute_angular_difference(angle1, angle2):
    """
    Compute the smallest angular difference between two angles.
    Returns value in [0, 180].
    """
    diff = abs(angle1 - angle2)
    # Normalize to [0, 360]
    diff = diff % 360
    # Take the smaller of the two possible angles
    if diff > 180:
        diff = 360 - diff
    return diff


def compute_trajectory_shift_metrics(trial):
    """
    Compute trajectory shift metrics for a trial.

    Returns dict with:
    - launch_angle: Initial trajectory angle (from object A velocity)
    - post_collision_angle: Angle after collision (includes egress)
    - angular_discrepancy: Absolute angular difference
    - direction_reversal: Whether shift crosses vertical axis (left/right flip)
    - perpendicularity_score: How perpendicular the shift is (0-1, 1=90°)
    - jarring_score: Combined metric (weighted sum)
    - egress: Egress value for reference
    - michotte_angle: Launch angle configuration
    """
    # Get egress value
    egress = trial.get("egress", 0.0)

    # Get michotte angle (launch configuration)
    michotte_angle = trial.get("michotte_angle", np.nan)

    # Get object A initial velocity (this determines launch angle)
    # In michotte trials, object A is the launcher
    objA_paths = trial.get("objA", {})
    if isinstance(objA_paths, dict) and "objA_vx" in objA_paths:
        objA_vx = objA_paths["objA_vx"]
        objA_vy = objA_paths["objA_vy"]
    else:
        # Try alternative structure
        objA_vx = trial.get("objA_vx", None)
        objA_vy = trial.get("objA_vy", None)

    if objA_vx is None or objA_vy is None:
        # Try to get from initial velocities in collision data
        objA_vx = trial.get("initial_velocities", {}).get("A_vx", np.nan)
        objA_vy = trial.get("initial_velocities", {}).get("A_vy", np.nan)

    # Compute launch angle (pre-collision trajectory)
    if isinstance(objA_vx, (list, np.ndarray)) and len(objA_vx) > 0:
        launch_vx = objA_vx[0] if isinstance(objA_vx, (list, np.ndarray)) else objA_vx
        launch_vy = objA_vy[0] if isinstance(objA_vy, (list, np.ndarray)) else objA_vy
    else:
        launch_vx = objA_vx
        launch_vy = objA_vy

    launch_angle = compute_trajectory_angle(launch_vx, launch_vy)

    # Compute post-collision angle (with egress applied)
    # Post-collision angle = launch_angle + egress (for michotte)
    # But we should verify this from actual post-collision velocity
    post_collision_angle = (
        launch_angle + egress if not np.isnan(launch_angle) else np.nan
    )
    post_collision_angle = normalize_angle_to_180(post_collision_angle)

    # Compute angular discrepancy
    angular_discrepancy = abs(egress) if not np.isnan(egress) else np.nan

    # Direction reversal: check if shift crosses vertical axis (x=0 line)
    # This happens when launch and post angles have different signs for x-component
    direction_reversal = 0
    if not np.isnan(launch_angle) and not np.isnan(post_collision_angle):
        # Check if angles cross the vertical axis (±90°)
        launch_x_sign = np.sign(np.cos(np.radians(launch_angle)))
        post_x_sign = np.sign(np.cos(np.radians(post_collision_angle)))
        direction_reversal = 1 if launch_x_sign != post_x_sign else 0

    # Perpendicularity score: how close to 90° is the shift
    # Max jarring when shift is exactly perpendicular
    perpendicularity_score = np.nan
    if not np.isnan(angular_discrepancy):
        # Scale: 0° shift = 0, 90° shift = 1, 180° shift = 0
        perpendicularity_score = 1 - abs(90 - angular_discrepancy) / 90

    # Jarring score: weighted combination
    # Higher score = more jarring
    jarring_score = np.nan
    if not np.isnan(angular_discrepancy) and not np.isnan(perpendicularity_score):
        # Weight factors:
        # - Angular discrepancy: raw shift magnitude
        # - Direction reversal: bonus for crossing midline
        # - Perpendicularity: bonus for near-perpendicular shifts
        jarring_score = (
            angular_discrepancy / 15.0  # Normalize by max egress (15°)
            + direction_reversal * 0.5  # Bonus for direction flip
            + perpendicularity_score * 0.3  # Bonus for perpendicular
        )

    # NEW: Categorical classification of egress-direction relationship
    egress_direction_category = classify_egress_direction(launch_angle, egress)

    return {
        "launch_angle": launch_angle,
        "post_collision_angle": post_collision_angle,
        "angular_discrepancy": angular_discrepancy,
        "direction_reversal": direction_reversal,
        "perpendicularity_score": perpendicularity_score,
        "jarring_score": jarring_score,
        "egress": egress,
        "michotte_angle": michotte_angle,
        "egress_direction_category": egress_direction_category,
    }


def classify_egress_direction(launch_angle, egress):
    """
    Classify the relationship between launch angle and egress into 3 categories:

    1. 'Opposing' - Egress pushes against the initial horizontal bias
       (e.g., ball going right, egress shifts trajectory leftward)
    2. 'Concordant' - Egress pushes with the initial horizontal bias
       (e.g., ball going right, egress shifts trajectory more rightward)
    3. 'Perpendicular' - Launch was exactly perpendicular (90 deg), so egress provides
       the primary horizontal directional component (neutral baseline)

    Classification Logic:
    ---------------------
    Uses sign matching between launch_angle and egress to determine category.
    This captures whether egress OPPOSES or REINFORCES the initial horizontal bias,
    even when the egress magnitude is too small to actually reverse direction.

    - Positive launch angle (60 deg, 75 deg): Ball has rightward horizontal bias
      - Positive egress (+4.5, +7.5, +15): Shifts more right -> Concordant
      - Negative egress (-4.5, -7.5, -15): Shifts toward left -> Opposing
    - Negative launch angle (-60 deg, -75 deg): Ball has leftward horizontal bias
      - Negative egress: Shifts more left -> Concordant
      - Positive egress: Shifts toward right -> Opposing

    Parameters
    ----------
    launch_angle : float
        Michotte angle / collision angle in degrees
        Positive = rightward horizontal bias, Negative = leftward horizontal bias
        90 deg = no horizontal bias (perpendicular)
    egress : float
        Angular shift applied to trajectory (degrees)
        Positive = rightward shift, Negative = leftward shift

    Returns
    -------
    str : 'Opposing', 'Concordant', or 'Perpendicular'
    """
    if np.isnan(launch_angle) or np.isnan(egress):
        return "Unknown"

    # Check if launch angle is exactly perpendicular (90 deg)
    # Only michotte_angle = 90 has no initial horizontal bias
    if launch_angle == 90.0 or launch_angle == -90.0:
        return "Perpendicular"

    # Classification based on sign matching:
    # Same sign = egress reinforces horizontal bias (Concordant)
    # Opposite sign = egress opposes horizontal bias (Opposing)

    if launch_angle > 0:
        # Positive launch (60 deg, 75 deg) = rightward bias
        if egress > 0:
            return "Concordant"  # Egress also shifts right
        else:
            return "Opposing"  # Egress shifts left (opposes rightward bias)
    else:
        # Negative launch (-60 deg, -75 deg) = leftward bias
        if egress < 0:
            return "Concordant"  # Egress also shifts left
        else:
            return "Opposing"  # Egress shifts right (opposes leftward bias)


def create_egress_analysis_plots(df_results, output_dir):
    """
    Create comprehensive plots for egress trajectory shift analysis.
    """
    # Create figure with multiple subplots - 2x2 layout
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Jarring Score by Egress
    ax1 = axes[0, 0]
    df_sorted = sort_condition_values(df_results, "egress")
    egress_vals = df_sorted["egress"].unique()
    means_jarring = []
    sems_jarring = []
    for eg in egress_vals:
        subset = df_sorted[df_sorted["egress"] == eg]["jarring_score"]
        means_jarring.append(subset.mean())
        sems_jarring.append(subset.sem())

    bars = ax1.bar(
        range(len(egress_vals)),
        means_jarring,
        yerr=sems_jarring,
        tick_label=[f"{e:.1f}" for e in egress_vals],
        capsize=5,
        color="coral",
        alpha=0.7,
        edgecolor="black",
    )
    ax1.set_xlabel("Egress (°)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Jarring Score", fontsize=11, fontweight="bold")
    ax1.set_title("Trajectory Jarring Score by Egress", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Plot 2: Angular Discrepancy by Egress
    ax2 = axes[0, 1]
    means = []
    sems = []
    for eg in egress_vals:
        subset = df_sorted[df_sorted["egress"] == eg]["angular_discrepancy"]
        means.append(subset.mean())
        sems.append(subset.sem())

    ax2.errorbar(
        egress_vals,
        means,
        yerr=sems,
        marker="o",
        capsize=5,
        linewidth=2,
        markersize=8,
        color="#2ecc71",
    )
    ax2.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax2.set_xlabel("Egress (°)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Angular Discrepancy (°)", fontsize=11, fontweight="bold")
    ax2.set_title("Angular Shift by Egress Level", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # Plot 3: Direction Reversal Percentage by Egress
    ax3 = axes[1, 0]
    reversal_pcts = []
    for eg in egress_vals:
        subset = df_sorted[df_sorted["egress"] == eg]["direction_reversal"]
        pct = (subset.sum() / len(subset)) * 100 if len(subset) > 0 else 0
        reversal_pcts.append(pct)

    bars = ax3.bar(
        range(len(egress_vals)),
        reversal_pcts,
        tick_label=[f"{e:.1f}" for e in egress_vals],
        color="purple",
        alpha=0.7,
        edgecolor="black",
    )
    ax3.set_xlabel("Egress (°)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Direction Reversal (%)", fontsize=11, fontweight="bold")
    ax3.set_title(
        "Trials with Direction Reversal by Egress", fontsize=12, fontweight="bold"
    )
    ax3.grid(axis="y", alpha=0.3)

    # Plot 4: Launch Angle Distribution by Egress Sign
    ax4 = axes[1, 1]
    df_results["egress_sign"] = df_results["egress"].apply(
        lambda x: "Negative" if x < 0 else "Positive"
    )
    for sign, color in [("Negative", "#3498db"), ("Positive", "#e74c3c")]:
        subset = df_results[df_results["egress_sign"] == sign]["launch_angle"].dropna()
        ax4.hist(subset, bins=15, alpha=0.6, label=sign, color=color, edgecolor="black")
    ax4.set_xlabel("Launch Angle (°)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Frequency", fontsize=11, fontweight="bold")
    ax4.set_title(
        "Launch Angle Distribution by Egress Sign", fontsize=12, fontweight="bold"
    )
    ax4.legend()
    ax4.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "Egress Trajectory Shift Analysis", fontsize=14, fontweight="bold", y=0.995
    )
    plt.tight_layout()

    # Save figure
    output_path = output_dir / "egress_trajectory_shift_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved plot to %s", output_path)
    plt.close()


def create_launch_angle_vs_egress_plot(df_results, output_dir):
    """
    Create detailed plot of launch angle against egress to see if there are differences.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Plot 1: Scatter plot with jarring score as color
    ax = axes[0, 0]
    scatter = ax.scatter(
        df_results["egress"],
        df_results["launch_angle"],
        c=df_results["jarring_score"],
        cmap="YlOrRd",
        s=100,
        alpha=0.6,
        edgecolors="black",
        linewidth=0.5,
    )
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Egress (°)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Launch Angle (°)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Launch Angle vs Egress (Color = Jarring Score)", fontsize=12, fontweight="bold"
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Jarring Score", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Plot 2: Box plot of launch angles for each egress level
    ax = axes[0, 1]
    df_sorted = sort_condition_values(df_results, "egress")
    egress_order = sorted(df_sorted["egress"].unique())
    box_data = [
        df_sorted[df_sorted["egress"] == eg]["launch_angle"].dropna()
        for eg in egress_order
    ]

    bp = ax.boxplot(
        box_data,
        labels=[f"{e:.1f}" for e in egress_order],
        patch_artist=True,
        showmeans=True,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#3498db")
        patch.set_alpha(0.6)
    ax.set_xlabel("Egress (°)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Launch Angle (°)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Launch Angle Distribution by Egress Level", fontsize=12, fontweight="bold"
    )
    ax.grid(axis="y", alpha=0.3)

    # Plot 3: Jarring score by launch angle bins
    ax = axes[1, 0]
    df_results["launch_angle_bin"] = pd.cut(
        df_results["launch_angle"],
        bins=[-180, -90, -45, 0, 45, 90, 180],
        labels=["Left", "Down-Left", "Down", "Down-Right", "Right", "Up-Right"],
    )
    jarring_by_bin = df_results.groupby("launch_angle_bin")["jarring_score"].mean()
    ax.bar(
        range(len(jarring_by_bin)),
        jarring_by_bin.values,
        tick_label=jarring_by_bin.index,
        color="orange",
        alpha=0.7,
        edgecolor="black",
    )
    ax.set_xlabel("Launch Angle Direction", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean Jarring Score", fontsize=11, fontweight="bold")
    ax.set_title("Jarring Score by Launch Direction", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Plot 4: Interaction heatmap
    ax = axes[1, 1]
    # Bin launch angles for better visualization
    df_results["launch_angle_rounded"] = (df_results["launch_angle"] / 15).round() * 15
    pivot_jarring = df_results.pivot_table(
        values="jarring_score",
        index="launch_angle_rounded",
        columns="egress",
        aggfunc="mean",
    )
    sns.heatmap(
        pivot_jarring,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn_r",
        ax=ax,
        cbar_kws={"label": "Mean Jarring Score"},
    )
    ax.set_title("Jarring Score: Launch Angle × Egress", fontsize=12, fontweight="bold")
    ax.set_xlabel("Egress (°)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Launch Angle (°)", fontsize=11, fontweight="bold")

    plt.tight_layout()

    # Save figure
    output_path = output_dir / "launch_angle_vs_egress_detailed.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved plot to %s", output_path)
    plt.close()


def create_category_analysis_plots(df_results, output_dir):
    """
    Create plots analyzing performance by egress-direction category.
    """
    # Load behavioral data to get performance metrics
    behavioral_data_path = (
        PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
    )
    if not behavioral_data_path.exists():
        behavioral_data_path = (
            PROJECT_ROOT / "data" / "human_v4" / "human_data_analyzed.csv"
        )

    if not behavioral_data_path.exists():
        log.warning("Could not find behavioral data for category analysis")
        return

    df_behav = pd.read_csv(behavioral_data_path)

    # Merge with behavioral data
    df_merged = df_results.merge(
        df_behav[
            [
                "PhysicsBlock.thisTrialN",
                "error_from_physics",
                "abs_error_from_physics",
                "slider.response",
                "trials.thisN",
            ]
        ],
        left_on="trial_number",
        right_on="PhysicsBlock.thisTrialN",
        how="inner",
    )

    if len(df_merged) == 0:
        log.warning("No matching trials found for category analysis")
        return

    log.info(
        f"Merged {len(df_merged)} trials with behavioral data for category analysis"
    )

    # Create comprehensive figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Count by category
    ax = axes[0, 0]
    category_counts = df_merged["egress_direction_category"].value_counts()
    colors = {
        "Opposing": "#e74c3c",
        "Concordant": "#2ecc71",
        "Perpendicular": "#3498db",
    }
    category_colors = [colors.get(cat, "gray") for cat in category_counts.index]

    bars = ax.bar(
        range(len(category_counts)),
        category_counts.values,
        tick_label=category_counts.index,
        color=category_colors,
        alpha=0.7,
        edgecolor="black",
        linewidth=2,
    )
    ax.set_xlabel("Egress-Direction Category", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Trials", fontsize=12, fontweight="bold")
    ax.set_title("Trial Distribution by Category", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Add count labels on bars
    for i, (bar, count) in enumerate(zip(bars, category_counts.values)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"n={count}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    # Plot 2: Absolute Error by Category
    ax = axes[0, 1]
    categories = ["Opposing", "Concordant", "Perpendicular"]
    means = []
    sems = []
    for cat in categories:
        subset = df_merged[df_merged["egress_direction_category"] == cat][
            "abs_error_from_physics"
        ]
        means.append(subset.mean())
        sems.append(subset.sem())

    bars = ax.bar(
        range(len(categories)),
        means,
        yerr=sems,
        tick_label=categories,
        color=[colors.get(c, "gray") for c in categories],
        alpha=0.7,
        edgecolor="black",
        linewidth=2,
        capsize=8,
    )
    ax.set_xlabel("Egress-Direction Category", fontsize=12, fontweight="bold")
    ax.set_ylabel("Absolute Error (degrees)", fontsize=12, fontweight="bold")
    ax.set_title("Perceptual Error by Category", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Plot 3: Confidence by Category
    ax = axes[1, 0]
    means = []
    sems = []
    for cat in categories:
        subset = df_merged[df_merged["egress_direction_category"] == cat][
            "slider.response"
        ]
        means.append(subset.mean())
        sems.append(subset.sem())

    bars = ax.bar(
        range(len(categories)),
        means,
        yerr=sems,
        tick_label=categories,
        color=[colors.get(c, "gray") for c in categories],
        alpha=0.7,
        edgecolor="black",
        linewidth=2,
        capsize=8,
    )
    ax.set_xlabel("Egress-Direction Category", fontsize=12, fontweight="bold")
    ax.set_ylabel("Confidence Rating", fontsize=12, fontweight="bold")
    ax.set_title("Confidence by Category", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Plot 4: Category × Egress Level Heatmap
    ax = axes[1, 1]
    pivot_error = df_merged.pivot_table(
        values="abs_error_from_physics",
        index="egress_direction_category",
        columns="egress",
        aggfunc="mean",
    )

    # Reorder rows
    row_order = ["Opposing", "Concordant", "Perpendicular"]
    pivot_error = pivot_error.reindex([r for r in row_order if r in pivot_error.index])

    sns.heatmap(
        pivot_error,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Mean Absolute Error (°)"},
        linewidths=1,
        linecolor="white",
    )
    ax.set_title("Error: Category × Egress Level", fontsize=13, fontweight="bold")
    ax.set_xlabel("Egress (°)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Category", fontsize=12, fontweight="bold")

    plt.suptitle(
        "Performance Analysis by Egress-Direction Category",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    # Save figure
    output_path = output_dir / "egress_category_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved category analysis plot to %s", output_path)
    plt.close()


def main():
    """Main analysis pipeline."""
    log.info("EGRESS TRAJECTORY SHIFT ANALYSIS")

    log.info("1. Loading batch data...")
    batch_data = load_v5_batch_data()

    # Extract egress trials
    log.info("2. Extracting egress manipulation trials...")
    egress_trials = extract_egress_trials(batch_data)

    if len(egress_trials) == 0:
        log.error("No egress trials found!")
        return

    # Compute trajectory shift metrics
    log.info("3. Computing trajectory shift metrics...")
    results = []
    for trial in egress_trials:
        trial_num = trial.get("trial_number", np.nan)
        block_type = trial.get("block_type", "unknown")
        condition_group = trial.get("condition_group", "unknown")

        metrics = compute_trajectory_shift_metrics(trial)
        metrics["trial_number"] = trial_num
        metrics["block_type"] = block_type
        metrics["condition_group"] = condition_group

        results.append(metrics)

    df_results = pd.DataFrame(results)

    # Print summary statistics
    log.info("4. Summary Statistics:")
    log.info(f"Number of egress trials analyzed: {len(df_results)}")
    log.info("Metric ranges:")
    log.info(
        f"Launch angle: {df_results['launch_angle'].min():.1f}° to {df_results['launch_angle'].max():.1f}°"
    )
    log.info(
        f"Egress: {df_results['egress'].min():.1f}° to {df_results['egress'].max():.1f}°"
    )
    log.info(
        f"Angular discrepancy: {df_results['angular_discrepancy'].min():.1f}° to {df_results['angular_discrepancy'].max():.1f}°"
    )
    log.info(
        f"Jarring score: {df_results['jarring_score'].min():.3f} to {df_results['jarring_score'].max():.3f}"
    )
    log.info(
        f"Direction reversals: {df_results['direction_reversal'].sum()} / {len(df_results)} ({(df_results['direction_reversal'].mean() * 100):.1f}%)"
    )

    # NEW: Print category distribution
    log.info("Egress-Direction Category Distribution:")
    category_counts = df_results["egress_direction_category"].value_counts()
    for cat, count in category_counts.items():
        pct = (count / len(df_results)) * 100
        log.info(f"{cat}: {count} trials ({pct:.1f}%)")

    log.info("Mean metrics by egress level:")
    egress_summary = (
        df_results.groupby("egress")
        .agg(
            {
                "jarring_score": ["mean", "std", "count"],
                "direction_reversal": "mean",
                "perpendicularity_score": "mean",
            }
        )
        .round(3)
    )
    log.info(egress_summary)

    log.info("Mean metrics by category:")
    category_summary = (
        df_results.groupby("egress_direction_category")
        .agg(
            {
                "launch_angle": ["mean", "std"],
                "angular_discrepancy": ["mean", "std"],
                "jarring_score": ["mean", "std"],
            }
        )
        .round(3)
    )
    log.info(category_summary)

    output_dir = PROJECT_ROOT / "figures" / "v5" / "egress_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create plots
    log.info("5. Creating plots...")
    create_egress_analysis_plots(df_results, output_dir)
    create_launch_angle_vs_egress_plot(df_results, output_dir)
    create_category_analysis_plots(df_results, output_dir)

    # Save results to CSV
    output_csv = output_dir / "egress_trajectory_shift_metrics.csv"
    df_results.to_csv(output_csv, index=False)
    log.info("Saved results to %s", output_csv)

    log.info("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
