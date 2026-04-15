"""
Mouse Trajectory Analysis for Egress Trials
============================================

Creates mouse X-position time-series plots showing participant cursor movement
relative to physics-aligned vs physics-violating endpoints.

Primary output: `mouse_position_path{N}.png` plots showing:
- Individual participant trajectories (faded lines)
- Mean trajectory (bold line with SEM shading)
- Perfect tracking reference lines (where balls actually are)
- Collision and catch time markers

MOUSE POSITION PLOT METRICS
---------------------------
The `plot_mouse_position()` function displays:
- **Variable**: mouse.x - X-coordinate of mouse cursor in PsychoPy units (centered, range ~[-0.5, 0.5])
- **Alignment**: Trajectories aligned to physics start (first frame where leftButton==1 AND clicked_name=="objA")
- **Time Zero**: When participant clicks objA (Ball A) to release the balls and start physics simulation
- **Cutoff**: Plotted until median max trajectory duration across participants
- **Reference Lines**:
  - Aligned endpoint (D_pos_final - 0.5): Where physics-correct ball (D) lands
  - Violating endpoint (B_pos_final - 0.5): Where physics-violating ball (B) lands
  - Collision time: When balls collide (cutoff_index / fps / speed_factor)
  - Catch time: When target ball (D) reaches catch zone

Path 11 (egress=15°) endpoint positions:
- Aligned (D):   x = 0.1179
- Violating (B): x = 0.0000

Author: AM
Created: 2025-01-13
Updated: 2025-01-30
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Slow trial path numbers (9, 10, 11, 12) - path 11 has egress=15
SLOW_TRIAL_PATH_NUMBERS = [9, 10, 11, 12]
HIGH_EGRESS_PATH = 11  # Path 11 has egress=15

# Additional paths for multi-egress comparison (pure egress conditions with good separation)
MULTI_EGRESS_PATHS = [8, 37, 18, 35, 11]  # egress: -15, -7.5, +4.5, +7.5, +15

# Physics simulation parameters
PHYSICS_TOTAL_FRAMES = 300
PHYSICS_DURATION = 5.0  # seconds

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "slow_trials"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_single_trial_trajectories(path_number=HIGH_EGRESS_PATH):
    """Load mouse trajectories for a single trial (path_number) with HQ group info."""
    print("=" * 80)
    print(f"LOADING TRAJECTORIES FOR PATH {path_number}")
    print("=" * 80)

    # Load raw data (has full mouse trajectories)
    raw_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_raw.csv"
    df_raw = pd.read_csv(raw_data_path)

    # Load cleaned data for path_number, subcondition, and HQ group
    clean_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv"
    df_clean = pd.read_csv(clean_data_path)

    # Filter to specific path number and get trial info
    # NOTE: Use reaction_time (physics prediction time: start click -> catch click)
    # NOT slider.rt (confidence rating time: how long to move the slider)
    rt_col = "reaction_time" if "reaction_time" in df_clean.columns else "slider.rt"
    cols_to_select = [
        "participant",
        "PhysicsBlock.thisTrialN",
        "path_number",
        "subcondition",
        "egress",
        "fixed_speed_factor",
        rt_col,
    ]

    df_clean_path = df_clean[df_clean["path_number"] == path_number][
        cols_to_select
    ].copy()

    # Merge
    df_merged = df_raw.merge(
        df_clean_path,
        on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
        suffixes=("_raw", "_clean"),
    )
    df_merged["path_number"] = df_merged["path_number_clean"]

    print(f"Loaded {len(df_merged)} rows for path {path_number}")
    print(f"Participants: {df_merged['participant'].nunique()}")

    return df_merged


def load_slow_trial_trajectories():
    """Load mouse trajectories for slow trials with endpoint information."""
    print("=" * 80)
    print("LOADING SLOW TRIAL TRAJECTORIES")
    print("=" * 80)

    # Load raw data (has full mouse trajectories)
    raw_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_raw.csv"
    df_raw = pd.read_csv(raw_data_path)

    # Load cleaned data for path_number and subcondition mapping
    clean_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv"
    df_clean = pd.read_csv(clean_data_path)

    # Filter to slow trials
    df_clean_slow = df_clean[df_clean["path_number"].isin(SLOW_TRIAL_PATH_NUMBERS)][
        [
            "participant",
            "PhysicsBlock.thisTrialN",
            "path_number",
            "subcondition",
            "egress",
        ]
    ].copy()

    # Merge
    df_merged = df_raw.merge(
        df_clean_slow,
        on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
        suffixes=("_raw", "_clean"),
    )
    df_merged["path_number"] = df_merged["path_number_clean"]

    print(f"Loaded {len(df_merged)} slow trial rows")
    print(f"Participants: {df_merged['participant'].nunique()}")

    return df_merged


def load_batch_data():
    """Load batch data for endpoint information."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
    batch_data = np.load(batch_data_path, allow_pickle=True)
    print(f"Loaded batch data: {len(batch_data)} trials")
    return batch_data


def get_collision_time(batch_data, path_num, speed_factor=1.25):
    """
    Get collision time in display seconds for a trial.

    Args:
        batch_data: Loaded batch data array
        path_num: Path number (trial index)
        speed_factor: Display speed factor (default 1.25 for slow trials)

    Returns
    -------
        float: Collision time in display seconds
    """
    trial = batch_data[int(path_num)]
    cutoff_idx = trial["cutoff_index"]

    # Calculate physics time at collision
    physics_time_per_frame = PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES
    collision_physics_time = cutoff_idx * physics_time_per_frame

    # Convert to display time (display_time = physics_time * speed_factor)
    # Actually, lower speed_factor = slower display, so:
    # display_time = physics_time / speed_factor
    collision_display_time = collision_physics_time / speed_factor

    return collision_display_time


def remove_outliers_zscore(df_trials, rt_column="reaction_time", threshold=2.5):
    """
    Remove trials with reaction times outside ±2.5 SD.

    NOTE: Use reaction_time (physics prediction time: start click -> catch click)
    NOT slider.rt (confidence rating time: how long to move the slider)

    Args:
        df_trials: DataFrame with trial data
        rt_column: Column name for reaction time (default: reaction_time)
        threshold: Z-score threshold for outlier removal

    Returns
    -------
        DataFrame with outliers removed
    """
    # Get RTs (may be in the row itself)
    if rt_column in df_trials.columns:
        rts = df_trials[rt_column].values
    else:
        # Need to compute RT from mouse time
        rts = []
        for _, row in df_trials.iterrows():
            mouse_time = parse_mouse_trajectory(
                row.get("mouse.x", "[]"),
                row.get("mouse.y", "[]"),
                row.get("mouse.time", "[]"),
            )[2]
            if mouse_time is not None and len(mouse_time) > 0:
                rts.append(mouse_time[-1] - mouse_time[0])
            else:
                rts.append(np.nan)
        rts = np.array(rts)

    # Calculate z-scores
    mean_rt = np.nanmean(rts)
    std_rt = np.nanstd(rts)

    if std_rt == 0:
        print("Warning: Zero standard deviation, skipping outlier removal")
        return df_trials

    z_scores = np.abs((rts - mean_rt) / std_rt)

    # Filter
    n_before = len(df_trials)
    mask = z_scores <= threshold
    df_filtered = df_trials[mask].copy()
    n_after = len(df_filtered)

    print(
        f"Outlier removal (+/-{threshold} SD): {n_before} -> {n_after} trials ({n_before - n_after} removed)"
    )
    print(f"  RT mean: {mean_rt:.3f}s, SD: {std_rt:.3f}s")

    return df_filtered


def get_trial_endpoints(batch_data, path_num):
    """
    Get aligned and violating endpoints for a trial.

    Returns
    -------
        tuple: (aligned_x, aligned_y, violating_x, violating_y) in PsychoPy coordinates
    """
    trial = batch_data[int(path_num)]

    # D_pos_final = physics-aligned endpoint
    # B_pos_final = physics-violating endpoint
    # Convert from [0, 1] physics space to [-0.5, 0.5] PsychoPy space
    aligned_x = trial["D_pos_final"][0] - 0.5
    aligned_y = trial["D_pos_final"][1] - 0.5

    violating_x = trial["B_pos_final"][0] - 0.5
    violating_y = trial["B_pos_final"][1] - 0.5

    return aligned_x, aligned_y, violating_x, violating_y


def determine_clicked_endpoint(
    final_x, final_y, aligned_x, aligned_y, violating_x, violating_y
):
    """
    Determine which endpoint the participant clicked based on final mouse position.

    Returns
    -------
        str: 'aligned' or 'violating'
    """
    # Calculate distances to each endpoint
    dist_to_aligned = np.sqrt((final_x - aligned_x) ** 2 + (final_y - aligned_y) ** 2)
    dist_to_violating = np.sqrt(
        (final_x - violating_x) ** 2 + (final_y - violating_y) ** 2
    )

    return "aligned" if dist_to_aligned < dist_to_violating else "violating"


def compute_velocity_vector(x_positions, y_positions, times):
    """
    Compute velocity vectors from position time series.

    Returns
    -------
        tuple: (velocity_magnitudes, velocity_angles) arrays
    """
    # Compute deltas
    dx = np.diff(x_positions)
    dy = np.diff(y_positions)
    dt = np.diff(times)

    # Avoid division by zero
    dt = np.where(dt == 0, 1e-10, dt)

    # Velocity components
    vx = dx / dt
    vy = dy / dt

    # Velocity magnitude and angle
    velocity_magnitude = np.sqrt(vx**2 + vy**2)
    velocity_angle = np.arctan2(vy, vx)

    return velocity_magnitude, velocity_angle


def compute_perfect_tracking_trajectory(
    batch_data, path_num, speed_factor=1.25, max_time=None
):
    """
    Compute the 'perfect tracking' trajectory: Ball A (hitting) until collision, then Ball D (target) until catch.

    Ball naming convention:
    - A/C = hitting ball (moves toward and collides with target)
    - B/D = target ball (gets hit, then moves to endpoint)

    For perfect tracking:
    - Follow A (hitting ball) until collision
    - Then follow D (target ball, physics-aligned) or C (hitting ball post-collision, stays near collision)

    Args:
        batch_data: Loaded batch data
        path_num: Path number
        speed_factor: Speed factor to convert physics time to display time
        max_time: Optional maximum time to extend trajectory to

    Returns
    -------
        tuple: (aligned_times, aligned_x, violating_times, violating_x)
               - aligned trajectory follows A -> D (hitting ball then target ball = physics-correct)
               - violating trajectory follows A -> C (hitting ball throughout = naive physics)
    """
    trial = batch_data[int(path_num)]

    # Get position arrays
    # A/C = hitting ball (A before, C after collision)
    # B/D = target ball (B before, D after collision)
    A_pos = np.array(trial["A_pos"])  # Hitting ball before collision
    B_pos = np.array(trial["B_pos"])  # Target ball before collision
    C_pos = np.array(trial["C_pos"])  # Hitting ball after collision
    D_pos = np.array(trial["D_pos"])  # Target ball after collision (physics-aligned)

    cutoff_idx = trial["cutoff_index"]
    D_catch_idx = trial["D_catch_idx"]
    B_catch_idx = trial.get("B_catch_idx", D_catch_idx)

    # Physics timing: 300 frames over 5 seconds
    frame_time = (
        PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES
    )  # seconds per frame in physics sim

    # Build aligned tracking trajectory: C -> D (target ball throughout)
    # C before collision = target ball, D after collision = target ball physics-aligned
    aligned_frames = list(range(cutoff_idx)) + list(range(cutoff_idx, D_catch_idx + 1))
    aligned_x = []
    aligned_times = []

    for frame in aligned_frames:
        physics_time = frame * frame_time
        display_time = physics_time / speed_factor

        if frame < cutoff_idx:
            x = C_pos[frame, 0]  # C before collision
        else:
            x = D_pos[frame, 0]  # D after collision

        aligned_times.append(display_time)
        aligned_x.append(x)

    # Build violating tracking trajectory: A -> B (hitting ball throughout)
    # A before collision = hitting ball, B after collision
    violating_frames = list(range(cutoff_idx)) + list(
        range(cutoff_idx, B_catch_idx + 1)
    )
    violating_x = []
    violating_times = []

    for frame in violating_frames:
        physics_time = frame * frame_time
        display_time = physics_time / speed_factor

        if frame < cutoff_idx:
            x = A_pos[frame, 0]  # A before collision
        else:
            x = B_pos[frame, 0]  # B after collision

        violating_times.append(display_time)
        violating_x.append(x)

    # Extend to max_time if provided (ball stays at catch position)
    if max_time is not None:
        if aligned_times[-1] < max_time:
            aligned_times.append(max_time)
            aligned_x.append(aligned_x[-1])
        if violating_times[-1] < max_time:
            violating_times.append(max_time)
            violating_x.append(violating_x[-1])

    return (
        np.array(aligned_times),
        np.array(aligned_x),
        np.array(violating_times),
        np.array(violating_x),
    )


def compute_drift_trajectory(
    x_positions, y_positions, times, endpoint_x, endpoint_y, endpoint_type
):
    """
    Compute drift diffusion trajectory toward chosen endpoint.

    Args:
        x_positions, y_positions, times: Arrays of mouse trajectory
        endpoint_x, endpoint_y: Coordinates of chosen endpoint
        endpoint_type: 'aligned' or 'violating'

    Returns
    -------
        tuple: (times, cumulative_drift) arrays
    """
    # Compute velocity vectors
    velocity_mag, velocity_angle = compute_velocity_vector(
        x_positions, y_positions, times
    )

    # For each position (except last), compute angle to endpoint
    angles_to_endpoint = []
    for i in range(len(x_positions) - 1):
        dx_to_endpoint = endpoint_x - x_positions[i]
        dy_to_endpoint = endpoint_y - y_positions[i]
        angle_to_endpoint = np.arctan2(dy_to_endpoint, dx_to_endpoint)
        angles_to_endpoint.append(angle_to_endpoint)

    angles_to_endpoint = np.array(angles_to_endpoint)

    # Compute angle between velocity and direction to endpoint
    angle_diff = angles_to_endpoint - velocity_angle

    # Drift at each timepoint: velocity × cos(angle_difference)
    drift_instantaneous = velocity_mag * np.cos(angle_diff)

    # Sign convention:
    # - If endpoint is violating: positive drift toward violating
    # - If endpoint is aligned: negative drift toward aligned (flip sign)
    if endpoint_type == "aligned":
        drift_instantaneous = -drift_instantaneous

    # Cumulative drift (evidence accumulation)
    cumulative_drift = np.cumsum(drift_instantaneous)

    # Return times (excluding last) and cumulative drift
    return times[:-1], cumulative_drift


def select_highest_egress_trials(df_trials):
    """
    Select one trial per participant with highest |egress| value.

    Returns
    -------
        DataFrame with one row per participant
    """
    # Get absolute egress value
    df_trials["abs_egress"] = df_trials["egress"].abs()

    # Sort by absolute egress and take first (highest) per participant
    df_highest = (
        df_trials.sort_values("abs_egress", ascending=False)
        .groupby("participant")
        .first()
        .reset_index()
    )

    print(
        f"\nSelected {len(df_highest)} trials (one per participant, highest |egress|)"
    )
    print(f"Egress values: {sorted(df_highest['egress'].unique())}")

    return df_highest


def parse_mouse_trajectory(
    mouse_x_str,
    mouse_y_str,
    mouse_time_str,
    mouse_left_str=None,
    clicked_name_str=None,
    align_to_physics_start=False,
):
    """
    Parse mouse trajectory from string representations.

    If align_to_physics_start=True:
    - Finds the objA click (physics start) and starts trajectory from there
    - Ends trajectory at catch zone click (Y > 0.3 AND mouse_left == 1)
    - Time is reset to 0 at physics start
    """
    import json

    try:
        mouse_x = eval(mouse_x_str) if isinstance(mouse_x_str, str) else mouse_x_str
        mouse_y = eval(mouse_y_str) if isinstance(mouse_y_str, str) else mouse_y_str
        mouse_time = (
            eval(mouse_time_str) if isinstance(mouse_time_str, str) else mouse_time_str
        )

        mouse_x = np.array(mouse_x)
        mouse_y = np.array(mouse_y)
        mouse_time = np.array(mouse_time)

        if (
            not align_to_physics_start
            or mouse_left_str is None
            or clicked_name_str is None
        ):
            return mouse_x, mouse_y, mouse_time

        # Parse leftButton and clicked_name for alignment
        mouse_left = (
            eval(mouse_left_str) if isinstance(mouse_left_str, str) else mouse_left_str
        )

        # Use json.loads for clicked_name to handle "null" values
        if isinstance(clicked_name_str, str):
            clicked_name = json.loads(clicked_name_str)
        else:
            clicked_name = clicked_name_str

        mouse_left = np.array(mouse_left)
        clicked_name = np.array(clicked_name)

        # Ensure same length
        min_len = min(
            len(mouse_x),
            len(mouse_y),
            len(mouse_time),
            len(mouse_left),
            len(clicked_name),
        )

        if min_len == 0:
            return None, None, None

        mouse_x = mouse_x[:min_len]
        mouse_y = mouse_y[:min_len]
        mouse_time = mouse_time[:min_len]
        mouse_left = mouse_left[:min_len]
        clicked_name = clicked_name[:min_len]

        # Find physics start: first frame where leftButton == 1 AND clicked_name == "objA"
        physics_start_mask = (mouse_left == 1) & (clicked_name == "objA")
        physics_start_indices = np.where(physics_start_mask)[0]

        if len(physics_start_indices) == 0:
            # No physics start found, return from frame 0
            return mouse_x, mouse_y, mouse_time

        physics_start_idx = physics_start_indices[0]

        # Find trajectory end: first frame (after physics start) where Y > 0.3 AND mouse_left == 1
        # This is when participant clicks in the catch zone
        catch_zone_clicked = (clicked_name == "objB") | (clicked_name == "catch_zone")
        in_catch_with_click = (mouse_y > 0.3) & (mouse_left == 1) & catch_zone_clicked
        catch_click_indices = np.where(in_catch_with_click)[0]
        catch_click_indices = catch_click_indices[
            catch_click_indices > physics_start_idx
        ]

        if len(catch_click_indices) == 0:
            # Fallback: Y > 0.3 AND mouse_left == 1 (without specific click_name)
            in_catch_fallback = (mouse_y > 0.3) & (mouse_left == 1)
            catch_fallback_indices = np.where(in_catch_fallback)[0]
            catch_fallback_indices = catch_fallback_indices[
                catch_fallback_indices > physics_start_idx
            ]

            if len(catch_fallback_indices) == 0:
                # No catch zone click found, use end of trajectory
                catch_click_idx = len(mouse_x) - 1
            else:
                catch_click_idx = catch_fallback_indices[0]
        else:
            catch_click_idx = catch_click_indices[0]

        # Extract from physics start to catch zone click (inclusive)
        aligned_x = mouse_x[physics_start_idx : catch_click_idx + 1]
        aligned_y = mouse_y[physics_start_idx : catch_click_idx + 1]
        aligned_time = (
            mouse_time[physics_start_idx : catch_click_idx + 1]
            - mouse_time[physics_start_idx]
        )

        return aligned_x, aligned_y, aligned_time

    except (ValueError, SyntaxError):
        return None, None, None


def compute_all_drift_trajectories(df_trials, batch_data):
    """
    Compute drift trajectories for all trials.

    Args:
        df_trials: DataFrame with trial data
        batch_data: Loaded batch data

    Returns
    -------
        list of dicts with drift trajectory data
    """
    print("\n" + "=" * 80)
    print("COMPUTING DRIFT TRAJECTORIES")
    print("=" * 80)

    drift_results = []

    for idx, row in df_trials.iterrows():
        participant = row["participant"]
        path_num = row["path_number"]
        trial_num = row["PhysicsBlock.thisTrialN"]
        subcondition = row["subcondition"]
        egress = row["egress"]

        speed_factor = row.get("fixed_speed_factor", 1.25)

        # Parse mouse trajectory
        mouse_x, mouse_y, mouse_time = parse_mouse_trajectory(
            row["mouse.x"], row["mouse.y"], row["mouse.time"]
        )

        if mouse_x is None or len(mouse_x) < 2:
            print(f"  Skipping {participant}, trial {trial_num} - no valid mouse data")
            continue

        # Get endpoints
        aligned_x, aligned_y, violating_x, violating_y = get_trial_endpoints(
            batch_data, path_num
        )

        # Determine clicked endpoint
        final_x, final_y = mouse_x[-1], mouse_y[-1]
        chosen_endpoint = determine_clicked_endpoint(
            final_x, final_y, aligned_x, aligned_y, violating_x, violating_y
        )

        # Get coordinates of chosen endpoint
        if chosen_endpoint == "aligned":
            endpoint_x, endpoint_y = aligned_x, aligned_y
        else:
            endpoint_x, endpoint_y = violating_x, violating_y

        # Compute drift trajectory
        times, cumulative_drift = compute_drift_trajectory(
            mouse_x, mouse_y, mouse_time, endpoint_x, endpoint_y, chosen_endpoint
        )

        # Store results
        result = {
            "participant": participant,
            "path_num": path_num,
            "trial_num": trial_num,
            "subcondition": subcondition,
            "egress": egress,
            "chosen_endpoint": chosen_endpoint,
            "times": times,
            "cumulative_drift": cumulative_drift,
            "final_drift": cumulative_drift[-1] if len(cumulative_drift) > 0 else 0,
            "speed_factor": speed_factor,
        }

        drift_results.append(result)

        print(
            f"  {participant}, path {path_num}: {chosen_endpoint}, final_drift={cumulative_drift[-1]:.3f}"
        )

    print(f"\nComputed drift for {len(drift_results)} trials")

    return drift_results


def plot_drift_diffusion(
    drift_results,
    group_by="participant",
    show_individual=True,
    show_mean=True,
    alpha_individual=0.3,
    linewidth_individual=1.0,
    linewidth_mean=3.0,
    output_dir=OUTPUT_DIR,
):
    """
    Plot drift diffusion trajectories.

    Args:
        drift_results: List of drift trajectory dicts
        group_by: 'participant', 'condition', 'caps_group', etc.
        show_individual: Show individual trial traces
        show_mean: Show mean trajectory overlay
        alpha_individual: Transparency for individual lines
        linewidth_individual: Width of individual lines
        linewidth_mean: Width of mean line
        output_dir: Where to save plots
    """
    print("\n" + "=" * 80)
    print("GENERATING DRIFT DIFFUSION PLOT")
    print("=" * 80)

    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot individual trajectories
    if show_individual:
        for result in drift_results:
            times = result["times"]
            drift = result["cumulative_drift"]

            # Color by chosen endpoint
            color = "red" if result["chosen_endpoint"] == "violating" else "blue"

            ax.plot(
                times,
                drift,
                color=color,
                alpha=alpha_individual,
                linewidth=linewidth_individual,
                zorder=1,
            )

    # Plot mean trajectory
    if show_mean:
        # Interpolate all trajectories to common time grid
        max_time = max(result["times"][-1] for result in drift_results)
        common_times = np.linspace(0, max_time, 100)

        interpolated_drifts = []
        for result in drift_results:
            interpolated = np.interp(
                common_times, result["times"], result["cumulative_drift"]
            )
            interpolated_drifts.append(interpolated)

        mean_drift = np.mean(interpolated_drifts, axis=0)
        sem_drift = np.std(interpolated_drifts, axis=0) / np.sqrt(
            len(interpolated_drifts)
        )

        ax.plot(
            common_times,
            mean_drift,
            color="black",
            linewidth=linewidth_mean,
            label="Mean drift",
            zorder=10,
        )

        ax.fill_between(
            common_times,
            mean_drift - sem_drift,
            mean_drift + sem_drift,
            color="gray",
            alpha=0.3,
            zorder=5,
        )

    # Reference line at 0
    ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5, label="Neutral")

    # Formatting
    ax.set_xlabel("Time (seconds)", fontsize=13, fontweight="bold")
    ax.set_ylabel(
        "Cumulative Drift\n(+ toward violating, - toward aligned)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_title(
        "Drift Diffusion Model - Slow Trials (Highest Egress)\n"
        "Evidence Accumulation Toward Chosen Endpoint",
        fontsize=14,
        fontweight="bold",
    )

    # Legend
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0],
            [0],
            color="red",
            alpha=alpha_individual,
            lw=2,
            label="Chose violating endpoint",
        ),
        Line2D(
            [0],
            [0],
            color="blue",
            alpha=alpha_individual,
            lw=2,
            label="Chose aligned endpoint",
        ),
        Line2D(
            [0], [0], color="black", lw=linewidth_mean, label="Mean trajectory ± SEM"
        ),
    ]
    ax.legend(handles=legend_elements, loc="best", fontsize=11)

    ax.grid(axis="both", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    # Save
    output_path = output_dir / "slow_trials_drift_diffusion_highest_egress.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def plot_mouse_position(
    df_trials,
    batch_data,
    path_num,
    collision_time=None,
    alpha_individual=0.4,
    linewidth_individual=1.5,
    linewidth_mean=3.0,
    output_dir=OUTPUT_DIR,
):
    """
    Plot actual mouse x-position over time.
    Shows trajectories relative to the actual endpoint positions.

    Args:
        df_trials: DataFrame with trial data (needs mouse.x, mouse.time)
        batch_data: Loaded batch data (for endpoint positions)
        path_num: Path number of the trial
        collision_time: Optional override for collision time
        alpha_individual: Transparency for individual lines
        linewidth_individual: Width of individual lines
        linewidth_mean: Width of mean line
        output_dir: Where to save plots
    """
    print("\n" + "=" * 80)
    print("GENERATING MOUSE POSITION PLOT")
    print("=" * 80)

    fig, ax = plt.subplots(figsize=(14, 8))

    # Get endpoint positions from batch_data
    trial = batch_data[int(path_num)]
    aligned_x = (
        trial["D_pos_final"][0] - 0.5
    )  # D = physics-aligned (in psychopy coords)
    violating_x = trial["B_pos_final"][0] - 0.5  # B = physics-violating

    print("Endpoint positions (PsychoPy coords):")
    print(f"  Physics-aligned (D): x = {aligned_x:.4f}")
    print(f"  Physics-violating (B): x = {violating_x:.4f}")

    # Calculate collision time if not provided
    if collision_time is None:
        speed_factors = df_trials["fixed_speed_factor"].dropna().values
        median_speed = np.median(speed_factors) if len(speed_factors) > 0 else 1.25
        collision_time = get_collision_time(batch_data, path_num, median_speed)
        print(
            f"Calculated collision time: {collision_time:.3f}s (fixed_speed_factor={median_speed})"
        )

    # Parse all trajectories
    all_trajectories = []

    for _, row in df_trials.iterrows():
        # Parse with alignment to physics start (objA click)
        mouse_x, mouse_y, mouse_time = parse_mouse_trajectory(
            row["mouse.x"],
            row["mouse.y"],
            row["mouse.time"],
            mouse_left_str=row.get("mouse.leftButton"),
            clicked_name_str=row.get("mouse.clicked_name"),
            align_to_physics_start=True,
        )

        if mouse_x is None or len(mouse_x) < 2:
            continue

        all_trajectories.append(
            {
                "times": mouse_time,
                "x_positions": mouse_x,
                "participant": row["participant"],
            }
        )

    print(f"Trajectory count: {len(all_trajectories)}")

    # Collect all times to compute median cutoff
    all_max_times = []
    for t in all_trajectories:
        if len(t["times"]) > 0:
            all_max_times.append(t["times"][-1])

    median_max_time = np.median(all_max_times) if all_max_times else 5.0
    print(f"Median trajectory duration: {median_max_time:.3f}s")

    # Plot individual trajectories
    traj_color = "#555555"
    for traj in all_trajectories:
        times = traj["times"]
        x_pos = traj["x_positions"]

        # Cut off at median max time
        mask = times <= median_max_time
        times_cut = times[mask]
        x_cut = x_pos[mask]

        ax.plot(
            times_cut,
            x_cut,
            color=traj_color,
            alpha=alpha_individual * 0.5,
            linewidth=linewidth_individual * 0.7,
            zorder=1,
        )

    # Compute and plot mean trajectory
    if len(all_trajectories) >= 2:
        common_times = np.linspace(0, median_max_time, 150)

        interpolated_x = []
        for traj in all_trajectories:
            interp_x = np.interp(common_times, traj["times"], traj["x_positions"])
            interpolated_x.append(interp_x)

        mean_x = np.mean(interpolated_x, axis=0)
        sem_x = np.std(interpolated_x, axis=0) / np.sqrt(len(interpolated_x))

        ax.plot(
            common_times,
            mean_x,
            color="black",
            linewidth=linewidth_mean,
            label=f"Mean (n={len(all_trajectories)})",
            zorder=10,
        )

        ax.fill_between(
            common_times,
            mean_x - sem_x,
            mean_x + sem_x,
            color="gray",
            alpha=0.2,
            zorder=5,
        )

    # Add collision time vertical line
    ax.axvline(
        collision_time,
        color="purple",
        linestyle="--",
        linewidth=2.5,
        label=f"Collision time ({collision_time:.2f}s)",
        zorder=15,
    )

    # Calculate and add catch time vertical line
    D_catch_idx = trial["D_catch_idx"]
    catch_physics_time = D_catch_idx * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
    speed_factors = df_trials["fixed_speed_factor"].dropna().values
    median_speed = np.median(speed_factors) if len(speed_factors) > 0 else 1.25
    catch_time = catch_physics_time / median_speed

    ax.axvline(
        catch_time,
        color="darkgreen",
        linestyle="--",
        linewidth=2.5,
        label=f"Catch time ({catch_time:.2f}s)",
        zorder=15,
    )

    print(f"Catch time: {catch_time:.3f}s (D_catch_idx={D_catch_idx})")

    # Calculate occlusion start time (midpoint between collision and catch)
    cutoff_idx = trial["cutoff_index"]
    occlusion_frame = (cutoff_idx + D_catch_idx) // 2
    occlusion_physics_time = occlusion_frame * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
    occlusion_time = occlusion_physics_time / median_speed

    # Add occlusion start vertical line
    ax.axvline(
        occlusion_time,
        color="brown",
        linestyle=":",
        linewidth=2.5,
        label=f"Occlusion start ({occlusion_time:.2f}s)",
        zorder=15,
    )

    print(f"Occlusion time: {occlusion_time:.3f}s (midpoint frame={occlusion_frame})")

    # Compute perfect tracking trajectories (Ball A/B -> D for aligned, A/B -> C for violating)
    speed_factors = df_trials["fixed_speed_factor"].dropna().values
    median_speed = np.median(speed_factors) if len(speed_factors) > 0 else 1.25

    aligned_t, aligned_track_x, violating_t, violating_track_x = (
        compute_perfect_tracking_trajectory(
            batch_data, path_num, speed_factor=median_speed, max_time=median_max_time
        )
    )

    print("Perfect tracking trajectory computed:")
    print(f"  Aligned: {len(aligned_t)} points, ends at x={aligned_track_x[-1]:.4f}")
    print(
        f"  Violating: {len(violating_t)} points, ends at x={violating_track_x[-1]:.4f}"
    )

    # Split perfect tracking into pre-collision (obj1) and post-collision (obj2)
    pre_collision_mask_aligned = aligned_t <= collision_time
    post_collision_mask_aligned = aligned_t >= collision_time
    pre_collision_mask_violating = violating_t <= collision_time
    post_collision_mask_violating = violating_t >= collision_time

    # Plot pre-collision (obj1 / hitting ball) in cyan
    ax.plot(
        aligned_t[pre_collision_mask_aligned],
        aligned_track_x[pre_collision_mask_aligned],
        color="cyan",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Perfect tracking (obj1 pre-collision)",
        zorder=12,
    )

    # Plot post-collision aligned (target ball D) in green
    ax.plot(
        aligned_t[post_collision_mask_aligned],
        aligned_track_x[post_collision_mask_aligned],
        color="green",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Perfect tracking (aligned)",
        zorder=12,
    )

    # Plot post-collision violating (hitting ball continuation B) in orange
    ax.plot(
        violating_t[post_collision_mask_violating],
        violating_track_x[post_collision_mask_violating],
        color="orange",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Perfect tracking (violating)",
        zorder=12,
    )

    # Formatting
    ax.set_xlabel("Time (seconds)", fontsize=14, fontweight="bold")
    ax.set_ylabel(
        "Mouse X Position\n(PsychoPy coordinates)", fontsize=14, fontweight="bold"
    )

    egress = trial["physics_conditions"].get("egress", 0)
    ax.set_title(
        f"Mouse Trajectory - Path {path_num} (Egress={egress})\nX-Position Over Time",
        fontsize=15,
        fontweight="bold",
    )

    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(axis="both", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, median_max_time)

    plt.tight_layout()

    output_path = output_dir / f"mouse_position_path{path_num}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()

    return collision_time


def save_drift_data(drift_results, output_dir=OUTPUT_DIR):
    """Save drift trajectory data to CSV."""
    print("\n" + "=" * 80)
    print("SAVING DRIFT DATA")
    print("=" * 80)

    # Expand each trajectory to long format
    rows = []
    for result in drift_results:
        for t, drift in zip(result["times"], result["cumulative_drift"]):
            rows.append(
                {
                    "participant": result["participant"],
                    "path_num": result["path_num"],
                    "trial_num": result["trial_num"],
                    "subcondition": result["subcondition"],
                    "egress": result["egress"],
                    "chosen_endpoint": result["chosen_endpoint"],
                    "time": t,
                    "cumulative_drift": drift,
                }
            )

    df_drift = pd.DataFrame(rows)

    # Save
    output_path = output_dir / "slow_trials_drift_diffusion_data.csv"
    df_drift.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    print(f"  Rows: {len(df_drift)}")
    print(f"  Columns: {df_drift.columns.tolist()}")


def print_summary_statistics(drift_results):
    """Print summary statistics of drift trajectories."""
    print("\n" + "=" * 80)
    print("DRIFT TRAJECTORY STATISTICS")
    print("=" * 80)

    final_drifts = [r["final_drift"] for r in drift_results]
    endpoints = [r["chosen_endpoint"] for r in drift_results]

    print("\nOverall:")
    print(f"  N trials: {len(drift_results)}")
    print(f"  Mean final drift: {np.mean(final_drifts):.3f}")
    print(f"  SD final drift: {np.std(final_drifts):.3f}")
    print(f"  Range: [{np.min(final_drifts):.3f}, {np.max(final_drifts):.3f}]")

    print("\nBy chosen endpoint:")
    for endpoint in ["aligned", "violating"]:
        endpoint_drifts = [
            r["final_drift"] for r in drift_results if r["chosen_endpoint"] == endpoint
        ]
        if len(endpoint_drifts) > 0:
            print(
                f"  {endpoint.capitalize()}: n={len(endpoint_drifts)}, "
                f"mean={np.mean(endpoint_drifts):.3f}, sd={np.std(endpoint_drifts):.3f}"
            )


def main():
    """Main analysis pipeline for drift diffusion model."""
    print("\n" + "=" * 80)
    print("DRIFT DIFFUSION MODEL ANALYSIS - SLOW TRIALS")
    print("=" * 80)
    print(f"Analyzing path_numbers: {SLOW_TRIAL_PATH_NUMBERS}")
    print(f"Output directory: {OUTPUT_DIR}")

    # Load batch data
    batch_data = load_batch_data()

    # MULTI-EGRESS COMPARISON: Generate mouse position plots for multiple egress levels
    print("\n" + "=" * 80)
    print("MULTI-EGRESS MOUSE TRAJECTORY ANALYSIS")
    print("=" * 80)
    print(f"Generating mouse position plots for paths: {MULTI_EGRESS_PATHS}")

    for path_num in MULTI_EGRESS_PATHS:
        trial = batch_data[path_num]
        egress = trial.get("physics_conditions", {}).get("egress", 0)

        print("\n" + "=" * 80)
        print(f"PATH {path_num}: Egress = {egress}°")
        print("=" * 80)

        # Load trial data with HQ info
        df_path_trial = load_single_trial_trajectories(path_num)

        if len(df_path_trial) == 0:
            print(f"  No data for path {path_num}, skipping...")
            continue

        # Apply outlier removal (2.5 SD on reaction times)
        # NOTE: Use reaction_time (physics prediction time), NOT slider.rt (confidence rating time)
        print("\n--- Applying outlier removal ---")
        rt_col = (
            "reaction_time" if "reaction_time" in df_path_trial.columns else "slider.rt"
        )
        df_filtered = remove_outliers_zscore(
            df_path_trial, rt_column=rt_col, threshold=2.5
        )

        if len(df_filtered) == 0:
            print(f"  No data after filtering for path {path_num}, skipping...")
            continue

        # Generate mouse x-position plot (actual spatial coordinates)
        plot_mouse_position(df_filtered, batch_data, path_num, output_dir=OUTPUT_DIR)

    print("\n" + "=" * 80)
    print("MOUSE TRAJECTORY ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print(f"Generated plots for paths: {MULTI_EGRESS_PATHS}")


if __name__ == "__main__":
    main()
