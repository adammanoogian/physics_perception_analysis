"""Compute 26 behavioral metrics from mouse tracking trajectories.

Includes reaction time, dwell time, velocity, acceleration, deviation
(AD, AUC, MAD), and directional vector metrics per trial.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import numpy as np
import pandas as pd


def compute_dwell_time_vertical(pred_y, pred_time, threshold=0.05):
    """Time until Y-position changes by >threshold from start."""
    if len(pred_y) == 0:
        return np.nan

    start_y = pred_y[0]
    for i, y in enumerate(pred_y):
        if abs(y - start_y) > threshold:
            return pred_time[i]

    # Never exceeded threshold
    return pred_time[-1] if len(pred_time) > 0 else np.nan


def compute_dwell_time_distance(pred_x, pred_y, pred_time, threshold=0.1):
    """Time until distance from start position >threshold."""
    if len(pred_x) == 0 or len(pred_y) == 0:
        return np.nan

    start_x, start_y = pred_x[0], pred_y[0]
    for i in range(len(pred_x)):
        dist = np.sqrt((pred_x[i] - start_x) ** 2 + (pred_y[i] - start_y) ** 2)
        if dist > threshold:
            return pred_time[i]

    return pred_time[-1] if len(pred_time) > 0 else np.nan


def compute_initial_pause_duration(pred_x, pred_y, pred_time, vel_threshold=0.5):
    """Time until velocity exceeds threshold."""
    if len(pred_x) < 2 or len(pred_y) < 2:
        return np.nan

    for i in range(1, len(pred_x)):
        dt = pred_time[i] - pred_time[i - 1]
        if dt == 0:
            continue

        dx = pred_x[i] - pred_x[i - 1]
        dy = pred_y[i] - pred_y[i - 1]
        velocity = np.sqrt(dx**2 + dy**2) / dt

        if velocity > vel_threshold:
            return pred_time[i]

    return pred_time[-1] if len(pred_time) > 0 else np.nan


def compute_velocities(pred_x, pred_y, pred_time):
    """Compute velocity at each timepoint."""
    if len(pred_x) < 2:
        return np.array([])

    velocities = []
    for i in range(1, len(pred_x)):
        dt = pred_time[i] - pred_time[i - 1]
        if dt == 0:
            velocities.append(0)
            continue

        dx = pred_x[i] - pred_x[i - 1]
        dy = pred_y[i] - pred_y[i - 1]
        velocity = np.sqrt(dx**2 + dy**2) / dt
        velocities.append(velocity)

    return np.array(velocities)


def compute_path_length(pred_x, pred_y):
    """Total distance traveled."""
    if len(pred_x) < 2:
        return 0

    total_dist = 0
    for i in range(1, len(pred_x)):
        dx = pred_x[i] - pred_x[i - 1]
        dy = pred_y[i] - pred_y[i - 1]
        total_dist += np.sqrt(dx**2 + dy**2)

    return total_dist


def compute_angle_toward_endpoint(pos_x, pos_y, endpoint_x, endpoint_y):
    """
    Compute angle (in degrees) from current position toward endpoint.
    Returns angle relative to current heading toward endpoint.
    0° = moving directly toward endpoint
    90° = perpendicular to endpoint direction
    180° = moving away from endpoint
    """
    dx = endpoint_x - pos_x
    dy = endpoint_y - pos_y

    if dx == 0 and dy == 0:
        return np.nan

    # Angle of vector toward endpoint
    angle = np.degrees(np.arctan2(dy, dx))
    return angle


def compute_directional_metrics_phased(
    pred_x,
    pred_y,
    pred_time,
    aligned_x,
    aligned_y,
    violating_x,
    violating_y,
    collision_time,
):
    """
    Compute directional metrics separately for pre/post collision phases.

    Returns dict with:
    - pre_collision_angle_aligned
    - post_collision_angle_aligned
    - pre_collision_angle_violating
    - post_collision_angle_violating
    - pre_collision_directional_bias
    - post_collision_directional_bias
    """
    if len(pred_x) == 0 or len(pred_time) == 0:
        return {
            "pre_collision_angle_aligned": np.nan,
            "post_collision_angle_aligned": np.nan,
            "pre_collision_angle_violating": np.nan,
            "post_collision_angle_violating": np.nan,
            "pre_collision_directional_bias": np.nan,
            "post_collision_directional_bias": np.nan,
        }

    # Find collision frame index
    collision_idx = None
    if not np.isnan(collision_time):
        collision_idx = np.searchsorted(pred_time, collision_time)
        collision_idx = min(collision_idx, len(pred_time) - 1)

    # Compute angles at each timepoint
    angles_aligned = []
    angles_violating = []

    for i in range(len(pred_x)):
        angle_aligned = compute_angle_toward_endpoint(
            pred_x[i], pred_y[i], aligned_x, aligned_y
        )
        angle_violating = compute_angle_toward_endpoint(
            pred_x[i], pred_y[i], violating_x, violating_y
        )

        if not np.isnan(angle_aligned):
            angles_aligned.append(angle_aligned)
        if not np.isnan(angle_violating):
            angles_violating.append(angle_violating)

    angles_aligned = np.array(angles_aligned)
    angles_violating = np.array(angles_violating)

    # Split by collision
    if collision_idx is None or collision_idx == 0:
        # No collision or at start - all post-collision
        pre_angles_aligned = np.array([])
        post_angles_aligned = angles_aligned
        pre_angles_violating = np.array([])
        post_angles_violating = angles_violating
    else:
        pre_angles_aligned = angles_aligned[:collision_idx]
        post_angles_aligned = angles_aligned[collision_idx:]
        pre_angles_violating = angles_violating[:collision_idx]
        post_angles_violating = angles_violating[collision_idx:]

    # Compute mean absolute angles (deviation from direct path)
    # Smaller angle = more aligned with endpoint direction
    pre_mean_aligned = (
        np.abs(pre_angles_aligned).mean() if len(pre_angles_aligned) > 0 else np.nan
    )
    post_mean_aligned = (
        np.abs(post_angles_aligned).mean() if len(post_angles_aligned) > 0 else np.nan
    )
    pre_mean_violating = (
        np.abs(pre_angles_violating).mean() if len(pre_angles_violating) > 0 else np.nan
    )
    post_mean_violating = (
        np.abs(post_angles_violating).mean()
        if len(post_angles_violating) > 0
        else np.nan
    )

    # Directional bias: negative = toward aligned, positive = toward violating
    # (violating angle - aligned angle)
    pre_bias = (
        pre_mean_violating - pre_mean_aligned
        if not np.isnan(pre_mean_aligned) and not np.isnan(pre_mean_violating)
        else np.nan
    )
    post_bias = (
        post_mean_violating - post_mean_aligned
        if not np.isnan(post_mean_aligned) and not np.isnan(post_mean_violating)
        else np.nan
    )

    return {
        "pre_collision_angle_aligned": pre_mean_aligned,
        "post_collision_angle_aligned": post_mean_aligned,
        "pre_collision_angle_violating": pre_mean_violating,
        "post_collision_angle_violating": post_mean_violating,
        "pre_collision_directional_bias": pre_bias,
        "post_collision_directional_bias": post_bias,
    }


def extract_collision_time(batch_trial):
    """Extract collision time from batch_data trial."""
    try:
        # Find first 'circ' collision in A_col or B_col
        A_col = batch_trial.get("A_col", [])
        B_col = batch_trial.get("B_col", [])

        circ_frame_A = next((i for i, col in enumerate(A_col) if col == "circ"), None)
        circ_frame_B = next((i for i, col in enumerate(B_col) if col == "circ"), None)

        # Use whichever comes first
        circ_frames = [f for f in [circ_frame_A, circ_frame_B] if f is not None]
        if len(circ_frames) == 0:
            return np.nan

        circ_frame = min(circ_frames)
        return circ_frame / 60.0  # Convert to seconds (assuming 60 FPS)
    except:
        return np.nan


def extract_occlusion_time(batch_trial):
    """Extract occlusion start time from batch_data trial."""
    try:
        cutoff_index = batch_trial.get("cutoff_index", None)
        if cutoff_index is None:
            return np.nan
        return cutoff_index / 60.0  # Convert to seconds (assuming 60 FPS)
    except:
        return np.nan


# PUBLISHED METRICS - Acceleration, Velocity Extremes, Spatial Extremes


def compute_accelerations(pred_x, pred_y, pred_time):
    """
    Compute acceleration at each timepoint (second derivative of position).

    Returns array of acceleration magnitudes (length = n_points - 2).
    """
    if len(pred_x) < 3:
        return np.array([])

    velocities = compute_velocities(pred_x, pred_y, pred_time)
    if len(velocities) < 2:
        return np.array([])

    accelerations = []
    for i in range(1, len(velocities)):
        dt = pred_time[i + 1] - pred_time[i]  # time between velocity samples
        if dt == 0:
            accelerations.append(0)
            continue

        dv = velocities[i] - velocities[i - 1]
        acc = dv / dt
        accelerations.append(acc)

    return np.array(accelerations)


def compute_acc_changes(accelerations):
    """
    Count number of acceleration sign changes (direction reversals).

    This indicates hesitation or course corrections during movement.
    """
    if len(accelerations) < 2:
        return 0

    sign_changes = 0
    prev_sign = np.sign(accelerations[0])

    for acc in accelerations[1:]:
        curr_sign = np.sign(acc)
        if curr_sign != 0 and prev_sign != 0 and curr_sign != prev_sign:
            sign_changes += 1
        if curr_sign != 0:
            prev_sign = curr_sign

    return sign_changes


def compute_min_velocity(velocities, exclude_dwell=True, dwell_threshold=0.1):
    """
    Compute minimum velocity during movement.

    Args:
        velocities: Array of velocity values
        exclude_dwell: If True, exclude initial dwell period (velocities < threshold)
        dwell_threshold: Velocity threshold for dwell period
    """
    if len(velocities) == 0:
        return np.nan

    if exclude_dwell:
        # Find first index where velocity exceeds threshold
        movement_start = None
        for i, vel in enumerate(velocities):
            if vel > dwell_threshold:
                movement_start = i
                break

        if movement_start is None:
            return np.nan

        movement_velocities = velocities[movement_start:]
        if len(movement_velocities) == 0:
            return np.nan

        return movement_velocities.min()
    else:
        return velocities.min()


def compute_min_x(pred_x):
    """Compute minimum X position (leftmost point reached)."""
    if len(pred_x) == 0:
        return np.nan
    return pred_x.min()


def compute_time_to_max_velocity(velocities, pred_time):
    """
    Compute time until maximum velocity is reached.

    Args:
        velocities: Array of velocity values (length n-1 for n positions)
        pred_time: Array of timestamps (length n)

    Returns
    -------
        Time from start to peak velocity
    """
    if len(velocities) == 0:
        return np.nan

    # Find index of maximum velocity
    max_vel_idx = np.argmax(velocities)

    # velocities[i] corresponds to movement between pred_time[i] and pred_time[i+1]
    # Use pred_time[max_vel_idx + 1] as the time when peak velocity occurred
    if max_vel_idx + 1 < len(pred_time):
        return pred_time[max_vel_idx + 1]
    else:
        return pred_time[-1]


# PUBLISHED METRICS - Ideal Line and Deviation Metrics


def extract_collision_frame(batch_trial):
    """Extract collision frame index from batch_data trial."""
    try:
        A_col = batch_trial.get("A_col", [])
        B_col = batch_trial.get("B_col", [])

        circ_frame_A = next((i for i, col in enumerate(A_col) if col == "circ"), None)
        circ_frame_B = next((i for i, col in enumerate(B_col) if col == "circ"), None)

        circ_frames = [f for f in [circ_frame_A, circ_frame_B] if f is not None]
        if len(circ_frames) == 0:
            return None

        return min(circ_frames)
    except:
        return None


def get_ideal_line_points(pred_time, batch_trial, collision_time):
    """
    Construct ideal line: Ball A until collision, then Ball B (violating) until catch.

    Returns
    -------
        ideal_x, ideal_y: Arrays of ideal positions at each mouse timepoint

    The ideal line follows the physics-violating trajectory that participants
    should track if following the displayed stimulus perfectly.
    """
    # Get physics positions from batch_trial
    A_pos = batch_trial.get("A_pos", None)  # Ball A positions (list of [x, y])
    B_pos = batch_trial.get("B_pos", None)  # Ball B positions (violating physics)

    if A_pos is None or B_pos is None:
        return None, None

    A_pos = np.array(A_pos)
    B_pos = np.array(B_pos)

    if len(A_pos) == 0 or len(B_pos) == 0:
        return None, None

    # Get collision frame
    collision_frame = extract_collision_frame(batch_trial)
    if collision_frame is None:
        collision_frame = 0  # Default to start if no collision

    # Physics runs at 60 FPS, convert mouse times to physics frames
    physics_fps = 60.0

    ideal_x = []
    ideal_y = []

    for t in pred_time:
        physics_frame = int(t * physics_fps)

        # Before collision: follow Ball A
        # After collision: follow Ball B (violating physics)
        if physics_frame < collision_frame:
            # Use Ball A position
            frame_idx = min(physics_frame, len(A_pos) - 1)
            ideal_x.append(A_pos[frame_idx][0])
            ideal_y.append(A_pos[frame_idx][1])
        else:
            # Use Ball B position (violating physics)
            frame_idx = min(physics_frame, len(B_pos) - 1)
            ideal_x.append(B_pos[frame_idx][0])
            ideal_y.append(B_pos[frame_idx][1])

    return np.array(ideal_x), np.array(ideal_y)


def compute_perpendicular_distance(px, py, x1, y1, x2, y2):
    """
    Compute perpendicular distance from point (px, py) to line segment (x1,y1)-(x2,y2).

    Also returns sign: positive if point is above/left of line, negative if below/right.
    """
    # Line vector
    dx = x2 - x1
    dy = y2 - y1

    # Handle degenerate case (line is a point)
    line_length_sq = dx * dx + dy * dy
    if line_length_sq == 0:
        return np.sqrt((px - x1) ** 2 + (py - y1) ** 2), 0

    # Project point onto line
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / line_length_sq))

    # Closest point on line
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    # Distance
    distance = np.sqrt((px - closest_x) ** 2 + (py - closest_y) ** 2)

    # Sign (positive = above line in Y direction, using cross product)
    cross = dx * (py - y1) - dy * (px - x1)
    sign = 1 if cross > 0 else -1

    return distance, sign


def compute_deviation_metrics(pred_x, pred_y, ideal_x, ideal_y):
    """
    Compute deviation metrics between actual trajectory and ideal line.

    Returns dict with:
        - AD: Average Deviation (mean perpendicular distance)
        - AUC: Area Under Curve (sum of deviations, approximates area)
        - MAD: Maximum Absolute Deviation
        - MADabove: Proportion of trajectory above ideal line at MAD point
    """
    if ideal_x is None or ideal_y is None:
        return {"AD": np.nan, "AUC": np.nan, "MAD": np.nan, "MADabove": np.nan}

    if len(pred_x) < 2 or len(ideal_x) < 2:
        return {"AD": np.nan, "AUC": np.nan, "MAD": np.nan, "MADabove": np.nan}

    # Ensure arrays have same length
    n = min(len(pred_x), len(ideal_x))
    pred_x = pred_x[:n]
    pred_y = pred_y[:n]
    ideal_x = ideal_x[:n]
    ideal_y = ideal_y[:n]

    deviations = []
    signs = []

    for i in range(n):
        # For each point, compute distance to corresponding ideal point
        # This is point-to-point deviation (simpler than point-to-line)
        dist = np.sqrt((pred_x[i] - ideal_x[i]) ** 2 + (pred_y[i] - ideal_y[i]) ** 2)

        # Sign: positive if actual Y > ideal Y (above), negative if below
        sign = 1 if pred_y[i] > ideal_y[i] else -1

        deviations.append(dist)
        signs.append(sign)

    deviations = np.array(deviations)
    signs = np.array(signs)

    # AD: Average Deviation
    AD = deviations.mean()

    # AUC: Area Under Curve (sum of deviations - approximation)
    # More accurate would integrate, but sum is common approximation
    AUC = deviations.sum()

    # MAD: Maximum Absolute Deviation
    MAD = deviations.max()
    MAD_idx = deviations.argmax()

    # MADabove: Was the MAD point above or below the ideal line?
    # Returns 1 if above, 0 if below
    MADabove = 1 if signs[MAD_idx] > 0 else 0

    return {"AD": AD, "AUC": AUC, "MAD": MAD, "MADabove": MADabove}


def compute_metrics_for_trajectory(traj, batch_trial, endpoints):
    """
    Compute all 26 metrics for a single trajectory.

    Args:
        traj: Dict from prediction_trajectories.npy
        batch_trial: Dict from batch_data.npy
        endpoints: Dict with physics_aligned_x, physics_aligned_y, physics_violating_x, physics_violating_y

    Returns
    -------
        Dict with all 26 metrics including published metrics
    """
    pred_x = traj["pred_x"]
    pred_y = traj["pred_y"]
    pred_time = traj["pred_time"]

    if len(pred_x) == 0 or len(pred_time) == 0:
        # Return NaNs for empty trajectory
        return {
            "total_tracking_duration": np.nan,
            "post_collision_rt": np.nan,
            "post_occlusion_rt": np.nan,
            "dwell_time_vertical": np.nan,
            "dwell_time_distance": np.nan,
            "initial_pause_duration": np.nan,
            "mean_velocity": np.nan,
            "mean_velocity_post_dwell": np.nan,
            "peak_velocity": np.nan,
            "min_velocity": np.nan,
            "time_to_max_velocity": np.nan,
            "path_length": np.nan,
            "path_efficiency": np.nan,
            "min_x": np.nan,
            "acc_changes": np.nan,
            "max_acc": np.nan,
            "AD": np.nan,
            "AUC": np.nan,
            "MAD": np.nan,
            "MADabove": np.nan,
            "pre_collision_angle_aligned": np.nan,
            "post_collision_angle_aligned": np.nan,
            "pre_collision_angle_violating": np.nan,
            "post_collision_angle_violating": np.nan,
            "pre_collision_directional_bias": np.nan,
            "post_collision_directional_bias": np.nan,
        }

    # Extract timing markers
    collision_time = extract_collision_time(batch_trial)
    occlusion_time = extract_occlusion_time(batch_trial)

    # A. Reaction Time Metrics
    total_duration = pred_time[-1]  # Already starts at 0

    post_collision_rt = np.nan
    if not np.isnan(collision_time):
        post_collision_rt = total_duration - collision_time

    post_occlusion_rt = np.nan
    if not np.isnan(occlusion_time):
        post_occlusion_rt = total_duration - occlusion_time

    # B. Dwell Time Metrics
    dwell_vert = compute_dwell_time_vertical(pred_y, pred_time)
    dwell_dist = compute_dwell_time_distance(pred_x, pred_y, pred_time)
    initial_pause = compute_initial_pause_duration(pred_x, pred_y, pred_time)

    # C. Movement Speed Metrics
    velocities = compute_velocities(pred_x, pred_y, pred_time)

    mean_vel = velocities.mean() if len(velocities) > 0 else np.nan
    peak_vel = velocities.max() if len(velocities) > 0 else np.nan
    min_vel = compute_min_velocity(velocities)
    time_to_max_vel = compute_time_to_max_velocity(velocities, pred_time)

    # Mean velocity post-dwell (exclude initial pause)
    dwell_end_time = initial_pause if not np.isnan(initial_pause) else 0
    post_dwell_mask = pred_time[1:] > dwell_end_time  # velocities array is 1 shorter
    mean_vel_post_dwell = (
        velocities[post_dwell_mask].mean() if post_dwell_mask.sum() > 0 else np.nan
    )

    path_len = compute_path_length(pred_x, pred_y)

    # Path efficiency (inverse of curvature)
    straight_line_dist = np.sqrt(
        (pred_x[-1] - pred_x[0]) ** 2 + (pred_y[-1] - pred_y[0]) ** 2
    )
    path_eff = straight_line_dist / path_len if path_len > 0 else np.nan

    # Spatial extreme
    min_x = compute_min_x(pred_x)

    # D. Acceleration Metrics
    accelerations = compute_accelerations(pred_x, pred_y, pred_time)
    acc_changes = compute_acc_changes(accelerations)
    max_acc = accelerations.max() if len(accelerations) > 0 else np.nan

    # E. Deviation Metrics (from ideal line: Ball A until collision, Ball B violating after)
    ideal_x, ideal_y = get_ideal_line_points(pred_time, batch_trial, collision_time)
    deviation_metrics = compute_deviation_metrics(pred_x, pred_y, ideal_x, ideal_y)

    # F. Directional Vector Metrics
    aligned_x = endpoints["physics_aligned_x"]
    aligned_y = endpoints["physics_aligned_y"]
    violating_x = endpoints["physics_violating_x"]
    violating_y = endpoints["physics_violating_y"]

    directional_metrics = compute_directional_metrics_phased(
        pred_x,
        pred_y,
        pred_time,
        aligned_x,
        aligned_y,
        violating_x,
        violating_y,
        collision_time,
    )

    return {
        # A. Reaction Time
        "total_tracking_duration": total_duration,
        "post_collision_rt": post_collision_rt,
        "post_occlusion_rt": post_occlusion_rt,
        # B. Dwell Time
        "dwell_time_vertical": dwell_vert,
        "dwell_time_distance": dwell_dist,
        "initial_pause_duration": initial_pause,
        # C. Movement Speed
        "mean_velocity": mean_vel,
        "mean_velocity_post_dwell": mean_vel_post_dwell,
        "peak_velocity": peak_vel,
        "min_velocity": min_vel,
        "time_to_max_velocity": time_to_max_vel,
        "path_length": path_len,
        "path_efficiency": path_eff,
        "min_x": min_x,
        # D. Acceleration
        "acc_changes": acc_changes,
        "max_acc": max_acc,
        # E. Deviation from ideal line
        **deviation_metrics,
        # F. Directional Vectors
        **directional_metrics,
    }


def main():
    log.info("COMPUTING MOUSE MOVEMENT METRICS")

    # Load prediction trajectories
    log.info("1. Loading prediction trajectories...")
    traj_path = PROJECT_ROOT / "validation/outputs/data/prediction_trajectories.npy"
    trajectories = np.load(traj_path, allow_pickle=True)
    log.info(f"Loaded {len(trajectories)} trajectories")

    # Load batch data (physics simulations)
    log.info("2. Loading batch data (physics)...")
    batch_data_path = PROJECT_ROOT / "data/task_v5/batch_data.npy"
    batch_data = np.load(batch_data_path, allow_pickle=True)
    log.info(f"Loaded {len(batch_data)} trials")

    # Load behavioral data (for endpoints) - V5 only
    log.info("3. Loading behavioral data...")
    behav_data_path = PROJECT_ROOT / "data/human_v5/human_data_filtered.csv"
    df_behav = pd.read_csv(behav_data_path)
    log.info(f"Loaded {len(df_behav)} behavioral trials")

    # Compute metrics for each trajectory
    log.info("4. Computing metrics...")
    results = []

    for i, traj in enumerate(trajectories):
        participant = traj["participant"]
        trial_num = traj["trial_num"]
        path_num = traj["path_num"]

        # Get corresponding batch trial
        if path_num >= len(batch_data):
            log.info(
                "[WARNING] path_num %s exceeds batch_data length - skipping", path_num
            )
            continue

        batch_trial = batch_data[path_num]

        # Get endpoints from behavioral data
        behav_row = df_behav[
            (df_behav["participant"] == participant)
            & (df_behav["PhysicsBlock.thisTrialN"] == trial_num)
        ]

        if len(behav_row) == 0:
            log.info(
                "[WARNING] No behavioral data for %s trial %s - skipping",
                participant,
                trial_num,
            )
            continue

        behav_row = behav_row.iloc[0]

        # Use catch-triggered endpoints (D_catch_x = aligned Ball B, B_catch_x = violating Ball B)
        # Fall back to batch data if not available
        endpoints = {}
        if "D_catch_x" in behav_row.index and pd.notna(behav_row["D_catch_x"]):
            endpoints = {
                "physics_aligned_x": behav_row["D_catch_x"],  # Ball B natural physics
                "physics_aligned_y": 0.0,  # Y position not tracked, use 0
                "physics_violating_x": behav_row[
                    "B_catch_x"
                ],  # Ball B manipulated physics
                "physics_violating_y": 0.0,
            }
        else:
            # Fallback to batch data
            endpoints = {
                "physics_aligned_x": batch_trial.get("D_catch_pos", [0, 0])[
                    0
                ],  # Ball B natural physics
                "physics_aligned_y": batch_trial.get("D_catch_pos", [0, 0])[1],
                "physics_violating_x": batch_trial.get("B_catch_pos", [0, 0])[
                    0
                ],  # Ball B manipulated physics
                "physics_violating_y": batch_trial.get("B_catch_pos", [0, 0])[1],
            }

        # Compute metrics
        metrics = compute_metrics_for_trajectory(traj, batch_trial, endpoints)

        # Add identifiers
        result = {
            "participant": participant,
            "trial_num": trial_num,
            "path_num": path_num,
            **metrics,
        }

        results.append(result)

        if (i + 1) % 50 == 0:
            log.info(f"Processed {i + 1}/{len(trajectories)} trajectories")

    log.info(f"Completed: {len(results)} trajectories with metrics")

    # Convert to DataFrame
    log.info("5. Creating DataFrame...")
    df_metrics = pd.DataFrame(results)

    # Print summary statistics
    log.info("6. Summary Statistics:")

    metric_columns = [
        col
        for col in df_metrics.columns
        if col not in ["participant", "trial_num", "path_num"]
    ]

    for col in metric_columns:
        n_valid = df_metrics[col].notna().sum()
        mean_val = df_metrics[col].mean()
        std_val = df_metrics[col].std()
        log.info(f"{col:35s}: n={n_valid:3d}, mean={mean_val:8.4f}, std={std_val:8.4f}")

    # Save to CSV in multiple locations for compatibility
    output_paths = [
        PROJECT_ROOT / "validation/outputs/data/mouse_movement_metrics.csv",
        PROJECT_ROOT / "data/task_v5/mouse_metrics.csv",
    ]

    for output_path in output_paths:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_metrics.to_csv(output_path, index=False)
        log.info("Saved: %s", output_path)

    log.info(f"Total: {len(df_metrics)} trials with {len(metric_columns)} metrics each")


if __name__ == "__main__":
    main()
