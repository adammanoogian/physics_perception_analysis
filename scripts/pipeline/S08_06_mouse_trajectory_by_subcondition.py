"""Mouse X-position trajectory plots organized by subcondition and manipulation level.

Creates per-level and all-levels-summary trajectory plots with mean, SEM,
and perfect-tracking reference lines for each subcondition.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import gc
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Physics simulation parameters
PHYSICS_TOTAL_FRAMES = 300
PHYSICS_DURATION = 5.0  # seconds

# Output base directory
OUTPUT_BASE_DIR = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"

# Subconditions to process
SUBCONDITIONS = [
    "egress",
    "overlap",
    "temporal",
    "mass",
    "size",
    "egress+overlap",
    "egress+temporal",
    "mass+size",
]

# Mapping from subcondition to its manipulation column
SUBCOND_TO_COL = {
    "egress": "egress",
    "overlap": "overlap",
    "temporal": "temporal",
    "mass": "mass",
    "size": "size",
    "egress+overlap": "egress",  # Primary manipulation column for combined
    "egress+temporal": "egress",
    "mass+size": "mass",
}

# Trajectory colors
TRAJ_COLOR = "#555555"  # Gray for individual trajectories
MEAN_COLOR = "black"  # Black for mean trajectory


def sanitize_path_name(name):
    """Sanitize subcondition name for use in file/directory paths.

    Replaces characters that cause issues on Windows file systems.
    """
    # Replace + with _plus_ for combined conditions
    return name.replace("+", "_plus_")


def load_data():
    """Load human data."""
    log.info("Loading data...")

    # Load cleaned data
    clean_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
    df_clean = pd.read_csv(clean_data_path)

    log.info(
        f"Loaded {len(df_clean)} trials, {df_clean['participant'].nunique()} participants"
    )
    log.info(f"Subconditions: {df_clean['subcondition'].unique()}")

    return df_clean


def load_raw_data():
    """Load raw data with mouse trajectories."""
    raw_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_raw.csv"
    df_raw = pd.read_csv(raw_data_path)
    log.info(f"Loaded raw data: {len(df_raw)} rows")
    return df_raw


def load_batch_data():
    """Load batch data for endpoint information."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
    batch_data = np.load(batch_data_path, allow_pickle=True)
    log.info(f"Loaded batch data: {len(batch_data)} trials")
    return batch_data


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
    - Time is reset to 0 at physics start
    """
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
            return mouse_x, mouse_y, mouse_time

        physics_start_idx = physics_start_indices[0]

        # Find trajectory end in catch zone
        catch_zone_clicked = (clicked_name == "objB") | (clicked_name == "catch_zone")
        in_catch_with_click = (mouse_y > 0.3) & (mouse_left == 1) & catch_zone_clicked
        catch_click_indices = np.where(in_catch_with_click)[0]
        catch_click_indices = catch_click_indices[
            catch_click_indices > physics_start_idx
        ]

        if len(catch_click_indices) == 0:
            in_catch_fallback = (mouse_y > 0.3) & (mouse_left == 1)
            catch_fallback_indices = np.where(in_catch_fallback)[0]
            catch_fallback_indices = catch_fallback_indices[
                catch_fallback_indices > physics_start_idx
            ]

            if len(catch_fallback_indices) == 0:
                catch_click_idx = len(mouse_x) - 1
            else:
                catch_click_idx = catch_fallback_indices[0]
        else:
            catch_click_idx = catch_click_indices[0]

        # Extract from physics start to catch zone click
        aligned_x = mouse_x[physics_start_idx : catch_click_idx + 1]
        aligned_y = mouse_y[physics_start_idx : catch_click_idx + 1]
        aligned_time = (
            mouse_time[physics_start_idx : catch_click_idx + 1]
            - mouse_time[physics_start_idx]
        )

        return aligned_x, aligned_y, aligned_time

    except (ValueError, SyntaxError):
        return None, None, None


def get_collision_time(batch_data, path_num, speed_factor=1.25):
    """Get collision time in display seconds for a trial."""
    trial = batch_data[int(path_num)]
    cutoff_idx = trial["cutoff_index"]
    physics_time_per_frame = PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES
    collision_physics_time = cutoff_idx * physics_time_per_frame
    collision_display_time = collision_physics_time / speed_factor
    return collision_display_time


def compute_perfect_tracking_trajectory(
    batch_data, path_num, speed_factor=1.25, max_time=None
):
    """
    Compute the 'perfect tracking' trajectory.

    Returns
    -------
        tuple: (aligned_times, aligned_x, violating_times, violating_x)
    """
    trial = batch_data[int(path_num)]

    A_pos = np.array(trial["A_pos"])
    B_pos = np.array(trial["B_pos"])
    C_pos = np.array(trial["C_pos"])
    D_pos = np.array(trial["D_pos"])

    cutoff_idx = trial["cutoff_index"]
    D_catch_idx = trial["D_catch_idx"]
    B_catch_idx = trial.get("B_catch_idx", D_catch_idx)

    frame_time = PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES

    # Aligned tracking: C -> D (target ball)
    aligned_frames = list(range(cutoff_idx)) + list(range(cutoff_idx, D_catch_idx + 1))
    aligned_x = []
    aligned_times = []

    for frame in aligned_frames:
        physics_time = frame * frame_time
        display_time = physics_time / speed_factor

        if frame < cutoff_idx:
            x = C_pos[frame, 0]
        else:
            x = D_pos[frame, 0]

        aligned_times.append(display_time)
        aligned_x.append(x)

    # Violating tracking: A -> B (hitting ball)
    violating_frames = list(range(cutoff_idx)) + list(
        range(cutoff_idx, B_catch_idx + 1)
    )
    violating_x = []
    violating_times = []

    for frame in violating_frames:
        physics_time = frame * frame_time
        display_time = physics_time / speed_factor

        if frame < cutoff_idx:
            x = A_pos[frame, 0]
        else:
            x = B_pos[frame, 0]

        violating_times.append(display_time)
        violating_x.append(x)

    # Extend to max_time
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


def plot_mouse_trajectory_for_level(
    df_level,
    df_raw,
    batch_data,
    subcondition,
    level_value,
    level_col,
    output_dir,
    alpha_individual=0.3,
    linewidth_individual=1.0,
    linewidth_mean=3.0,
):
    """
    Plot mouse X-position over time for a specific subcondition level, split by HQ group.
    """
    # Merge clean and raw data
    df_merged = df_raw.merge(
        df_level[
            [
                "participant",
                "PhysicsBlock.thisTrialN",
                "path_number",
                "fixed_speed_factor",
                "egress",
                "overlap",
                "temporal",
                "mass",
                "size",
            ]
        ],
        on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
        suffixes=("_raw", "_clean"),
    )

    if len(df_merged) == 0:
        log.info("No data for %s=%s, skipping...", subcondition, level_value)
        return

    # Get unique path numbers for this level
    path_numbers = df_merged["path_number_clean"].unique()

    if len(path_numbers) == 0:
        log.info("No path numbers for %s=%s, skipping...", subcondition, level_value)
        return

    # Use the first path number for reference lines (they should be similar)
    ref_path = int(path_numbers[0])

    fig, ax = plt.subplots(figsize=(12, 7))

    # Get trial info from batch data
    trial = batch_data[ref_path]
    aligned_x = trial["D_pos_final"][0] - 0.5
    violating_x = trial["B_pos_final"][0] - 0.5

    # Get median speed factor
    speed_factors = df_merged["fixed_speed_factor"].dropna().values
    median_speed = np.median(speed_factors) if len(speed_factors) > 0 else 1.25

    # Calculate collision time
    collision_time = get_collision_time(batch_data, ref_path, median_speed)

    # Parse all trajectories
    all_trajectories = []

    for _, row in df_merged.iterrows():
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

    # Compute median max time
    all_max_times = []
    for t in all_trajectories:
        if len(t["times"]) > 0:
            all_max_times.append(t["times"][-1])

    median_max_time = np.median(all_max_times) if all_max_times else 5.0

    # Plot individual trajectories
    for traj in all_trajectories:
        times = traj["times"]
        x_pos = traj["x_positions"]
        mask = times <= median_max_time
        ax.plot(
            times[mask],
            x_pos[mask],
            color=TRAJ_COLOR,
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
            color=MEAN_COLOR,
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
        linewidth=2.0,
        label=f"Collision ({collision_time:.2f}s)",
        zorder=15,
    )

    # Calculate and add catch time
    D_catch_idx = trial["D_catch_idx"]
    catch_physics_time = D_catch_idx * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
    catch_time = catch_physics_time / median_speed
    ax.axvline(
        catch_time,
        color="darkgreen",
        linestyle="--",
        linewidth=2.0,
        label=f"Catch ({catch_time:.2f}s)",
        zorder=15,
    )

    # Perfect tracking lines
    aligned_t, aligned_track_x, violating_t, violating_track_x = (
        compute_perfect_tracking_trajectory(
            batch_data, ref_path, speed_factor=median_speed, max_time=median_max_time
        )
    )

    # Pre-collision tracking (cyan)
    pre_mask = aligned_t <= collision_time
    ax.plot(
        aligned_t[pre_mask],
        aligned_track_x[pre_mask],
        color="cyan",
        linestyle="-",
        linewidth=2.5,
        alpha=0.8,
        label="Pre-collision tracking",
        zorder=12,
    )

    # Post-collision aligned (green)
    post_mask = aligned_t >= collision_time
    ax.plot(
        aligned_t[post_mask],
        aligned_track_x[post_mask],
        color="green",
        linestyle="-",
        linewidth=2.5,
        alpha=0.8,
        label="Aligned endpoint",
        zorder=12,
    )

    # Post-collision violating (orange)
    post_mask_v = violating_t >= collision_time
    ax.plot(
        violating_t[post_mask_v],
        violating_track_x[post_mask_v],
        color="orange",
        linestyle="-",
        linewidth=2.5,
        alpha=0.8,
        label="Violating endpoint",
        zorder=12,
    )

    # Formatting
    ax.set_xlabel("Time (seconds)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mouse X Position (PsychoPy coords)", fontsize=12, fontweight="bold")

    n_trials = len(all_trajectories)
    ax.set_title(
        f"Mouse Trajectory - {subcondition.capitalize()}={level_value}\n"
        f"X-Position Over Time (n={n_trials} trials)",
        fontsize=13,
        fontweight="bold",
    )

    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.grid(axis="both", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, median_max_time)

    plt.tight_layout()

    # Save with retry logic for Windows file locking issues
    level_str = str(level_value).replace(".", "_").replace("-", "neg")
    output_path = output_dir / f"mouse_trajectory_{level_col}_{level_str}.png"
    max_retries = 3
    for attempt in range(max_retries):
        try:
            plt.savefig(output_path, dpi=200, bbox_inches="tight")
            log.info(f"Saved: {output_path.name}")
            break
        except OSError as e:
            if attempt < max_retries - 1:
                log.info(f"[RETRY] Save failed (attempt {attempt + 1}), retrying...")
                plt.close("all")
                gc.collect()
                time.sleep(0.5)
            else:
                log.info(f"[WARNING] Could not save {output_path.name}: {e}")
    plt.close()
    gc.collect()


def plot_summary_across_levels(
    df_subcond, df_raw, batch_data, subcondition, level_col, output_dir
):
    """
    Create a summary plot showing mean trajectories across all levels of the subcondition.
    """
    levels = sorted(df_subcond[level_col].unique())

    if len(levels) == 0:
        log.info("No levels for %s, skipping summary...", subcondition)
        return

    fig, ax = plt.subplots(figsize=(14, 8))

    # Color palette for levels
    cmap = plt.cm.viridis
    colors = [cmap(i / max(1, len(levels) - 1)) for i in range(len(levels))]

    all_max_times = []
    level_trajectories = {}

    for level_idx, level_val in enumerate(levels):
        df_level = df_subcond[df_subcond[level_col] == level_val]

        # Merge with raw data
        df_merged = df_raw.merge(
            df_level[
                [
                    "participant",
                    "PhysicsBlock.thisTrialN",
                    "path_number",
                    "fixed_speed_factor",
                    "egress",
                    "overlap",
                    "temporal",
                    "mass",
                    "size",
                ]
            ],
            on=["participant", "PhysicsBlock.thisTrialN"],
            how="inner",
        )

        if len(df_merged) == 0:
            continue

        # Parse all trajectories
        trajectories = []
        for _, row in df_merged.iterrows():
            mouse_x, mouse_y, mouse_time = parse_mouse_trajectory(
                row["mouse.x"],
                row["mouse.y"],
                row["mouse.time"],
                mouse_left_str=row.get("mouse.leftButton"),
                clicked_name_str=row.get("mouse.clicked_name"),
                align_to_physics_start=True,
            )

            if mouse_x is not None and len(mouse_x) >= 2:
                trajectories.append({"times": mouse_time, "x_positions": mouse_x})
                all_max_times.append(mouse_time[-1])

        level_trajectories[level_val] = trajectories

    # Compute median max time
    median_max_time = np.median(all_max_times) if all_max_times else 5.0

    # Plot mean trajectory for each level
    for level_idx, (level_val, trajectories) in enumerate(level_trajectories.items()):
        if len(trajectories) < 2:
            continue

        common_times = np.linspace(0, median_max_time, 150)
        interpolated_x = []
        for traj in trajectories:
            interp_x = np.interp(common_times, traj["times"], traj["x_positions"])
            interpolated_x.append(interp_x)

        mean_x = np.mean(interpolated_x, axis=0)
        sem_x = np.std(interpolated_x, axis=0) / np.sqrt(len(interpolated_x))

        color = colors[level_idx]
        ax.plot(
            common_times,
            mean_x,
            color=color,
            linewidth=2.5,
            label=f"{level_col}={level_val} (n={len(trajectories)})",
        )
        ax.fill_between(
            common_times, mean_x - sem_x, mean_x + sem_x, color=color, alpha=0.15
        )

    # Formatting
    ax.set_xlabel("Time (seconds)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mouse X Position (PsychoPy coords)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Mouse Trajectory Summary - {subcondition.capitalize()}\n"
        f"Mean Trajectories by {level_col} Level",
        fontsize=13,
        fontweight="bold",
    )

    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.grid(axis="both", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, median_max_time)

    plt.tight_layout()

    output_path = output_dir / "mouse_trajectory_all_levels.png"
    max_retries = 3
    for attempt in range(max_retries):
        try:
            plt.savefig(output_path, dpi=200, bbox_inches="tight")
            log.info(f"Saved: {output_path.name}")
            break
        except OSError as e:
            if attempt < max_retries - 1:
                log.info(f"[RETRY] Save failed (attempt {attempt + 1}), retrying...")
                plt.close("all")
                gc.collect()
                time.sleep(0.5)
            else:
                log.info(f"[WARNING] Could not save {output_path.name}: {e}")
    plt.close()
    gc.collect()


def main():
    """Main pipeline for mouse trajectory by subcondition analysis."""
    log.info("MOUSE TRAJECTORY ANALYSIS BY SUBCONDITION")

    df_clean = load_data()
    df_raw = load_raw_data()
    batch_data = load_batch_data()

    # Process each subcondition
    for subcondition in SUBCONDITIONS:
        log.info(f"{'=' * 60}")
        log.info("PROCESSING: %s", subcondition)

        # Filter to this subcondition
        df_subcond = df_clean[df_clean["subcondition"] == subcondition].copy()

        if len(df_subcond) == 0:
            log.info("No data for subcondition '%s', skipping...", subcondition)
            continue

        # Create output directory (sanitize subcondition name for Windows compatibility)
        safe_subcondition = sanitize_path_name(subcondition)
        output_dir = OUTPUT_BASE_DIR / safe_subcondition / "mouse_trajectory"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get the level column for this subcondition
        level_col = SUBCOND_TO_COL.get(subcondition, "egress")

        # Get unique levels
        levels = sorted(df_subcond[level_col].unique())
        log.info("%s levels: %s", level_col, levels)
        log.info(f"Trials: {len(df_subcond)}")

        # Generate plot for each level
        for level_val in levels:
            df_level = df_subcond[df_subcond[level_col] == level_val]
            log.info(f"Processing {level_col}={level_val} ({len(df_level)} trials)...")

            plot_mouse_trajectory_for_level(
                df_level,
                df_raw,
                batch_data,
                subcondition,
                level_val,
                level_col,
                output_dir,
            )

        # Generate summary plot
        log.info("Generating summary plot...")
        plot_summary_across_levels(
            df_subcond, df_raw, batch_data, subcondition, level_col, output_dir
        )

    log.info("MOUSE TRAJECTORY ANALYSIS COMPLETE")
    log.info("Output directory: %s", OUTPUT_BASE_DIR)


if __name__ == "__main__":
    main()
