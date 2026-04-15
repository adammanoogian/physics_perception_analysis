"""Generate mouse trajectory X-position time-series plots for individual paths and by subcondition level.

Produces per-path trajectory plots and subcondition-level summary plots
with mean trajectory and SEM bands.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import gc
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# Physics simulation parameters
PHYSICS_TOTAL_FRAMES = 300
PHYSICS_DURATION = 5.0  # seconds

# Output directories
INDIVIDUAL_OUTPUT_DIR = (
    PROJECT_ROOT / "figures" / "v5" / "mouse_trajectories" / "individual"
)
SUMMARY_OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"

# Trajectory colors
TRAJ_COLOR = "#555555"  # Gray for individual trajectories
MEAN_COLOR = "black"  # Black for mean trajectory


def load_data():
    """Load all required data."""
    log.info("Loading data...")

    # Load raw data (has full mouse trajectories)
    raw_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_raw.csv"
    df_raw = pd.read_csv(raw_data_path)

    # Load cleaned data
    clean_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
    df_clean = pd.read_csv(clean_data_path)

    # Load batch data
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
    batch_data = np.load(batch_data_path, allow_pickle=True)

    log.info(f"Raw data: {len(df_raw)} rows")
    log.info(f"Clean data: {len(df_clean)} rows")
    log.info(f"Batch data: {len(batch_data)} trials")

    return df_raw, df_clean, batch_data


def get_path_info(df_clean):
    """Get mapping of paths to subconditions and levels."""
    path_info = df_clean[
        ["path_number", "subcondition", "egress", "overlap", "mass", "size", "temporal"]
    ].drop_duplicates()
    path_info = path_info.sort_values("path_number")
    return path_info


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
            return mouse_x, mouse_y, mouse_time

        physics_start_idx = physics_start_indices[0]

        # Find trajectory end: Y > 0.3 AND mouse_left == 1
        catch_zone_clicked = (clicked_name == "objB") | (clicked_name == "catch_zone")
        in_catch_with_click = (mouse_y > 0.3) & (mouse_left == 1) & catch_zone_clicked
        catch_click_indices = np.where(in_catch_with_click)[0]
        catch_click_indices = catch_click_indices[
            catch_click_indices > physics_start_idx
        ]

        if len(catch_click_indices) == 0:
            # Fallback: Y > 0.3 AND mouse_left == 1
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
    """Compute perfect tracking trajectory: Ball A until collision, then Ball D until catch."""
    trial = batch_data[int(path_num)]

    A_pos = np.array(trial["A_pos"])
    B_pos = np.array(trial["B_pos"])
    C_pos = np.array(trial["C_pos"])
    D_pos = np.array(trial["D_pos"])

    cutoff_idx = trial["cutoff_index"]
    D_catch_idx = trial["D_catch_idx"]
    B_catch_idx = trial.get("B_catch_idx", D_catch_idx)

    frame_time = PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES

    # Build aligned tracking trajectory: C -> D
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

    # Build violating tracking trajectory: A -> B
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

    # Extend to max_time if provided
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


def load_trial_data_for_path(df_raw, df_clean, path_num):
    """Load trial data for a specific path."""
    # NOTE: Use reaction_time (physics prediction time: start click -> catch click)
    # NOT slider.rt (confidence rating time: how long to move the slider)
    rt_col = "reaction_time" if "reaction_time" in df_clean.columns else "slider.rt"

    base_cols = [
        "participant",
        "PhysicsBlock.thisTrialN",
        "path_number",
        "subcondition",
        "egress",
        "fixed_speed_factor",
        rt_col,
    ]

    df_clean_path = df_clean[df_clean["path_number"] == path_num][base_cols].copy()

    # Rename for compatibility
    df_clean_path["speed_factor"] = df_clean_path["fixed_speed_factor"]

    # Merge with raw data
    df_merged = df_raw.merge(
        df_clean_path,
        on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
        suffixes=("_raw", "_clean"),
    )

    if "path_number_clean" in df_merged.columns:
        df_merged["path_number"] = df_merged["path_number_clean"]

    return df_merged


def remove_outliers_zscore(df_trials, rt_column="reaction_time", threshold=2.5):
    """Remove trials with reaction times outside +/-2.5 SD.

    NOTE: Use reaction_time (physics prediction time: start click -> catch click)
    NOT slider.rt (confidence rating time: how long to move the slider)
    """
    if rt_column not in df_trials.columns:
        return df_trials

    rts = df_trials[rt_column].values
    mean_rt = np.nanmean(rts)
    std_rt = np.nanstd(rts)

    if std_rt == 0:
        return df_trials

    z_scores = np.abs((rts - mean_rt) / std_rt)
    mask = z_scores <= threshold
    return df_trials[mask].copy()


def plot_mouse_position(
    df_trials, batch_data, path_num, output_path, show_title=True, figsize=(14, 8)
):
    """
    Plot mouse x-position over time.

    Args:
        df_trials: DataFrame with trial data
        batch_data: Loaded batch data
        path_num: Path number
        output_path: Where to save the plot
        show_title: Whether to show title
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Get trial info from batch_data
    trial = batch_data[int(path_num)]
    aligned_x = trial["D_pos_final"][0] - 0.5
    violating_x = trial["B_pos_final"][0] - 0.5

    # Calculate collision time
    speed_factors = df_trials["speed_factor"].dropna().values
    median_speed = np.median(speed_factors) if len(speed_factors) > 0 else 1.25
    collision_time = get_collision_time(batch_data, path_num, median_speed)

    # Parse all trajectories
    all_trajectories = []

    for _, row in df_trials.iterrows():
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
        times_cut = times[mask]
        x_cut = x_pos[mask]

        ax.plot(times_cut, x_cut, color=TRAJ_COLOR, alpha=0.2, linewidth=1.0, zorder=1)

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
            linewidth=3.0,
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
    catch_time = catch_physics_time / median_speed

    ax.axvline(
        catch_time,
        color="darkgreen",
        linestyle="--",
        linewidth=2.5,
        label=f"Catch time ({catch_time:.2f}s)",
        zorder=15,
    )

    # Calculate occlusion start time (midpoint between collision and catch)
    cutoff_idx = trial["cutoff_index"]
    occlusion_frame = (cutoff_idx + D_catch_idx) // 2
    occlusion_physics_time = occlusion_frame * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
    occlusion_time = occlusion_physics_time / median_speed

    ax.axvline(
        occlusion_time,
        color="brown",
        linestyle=":",
        linewidth=2.5,
        label=f"Occlusion start ({occlusion_time:.2f}s)",
        zorder=15,
    )

    # Compute perfect tracking trajectories
    aligned_t, aligned_track_x, violating_t, violating_track_x = (
        compute_perfect_tracking_trajectory(
            batch_data, path_num, speed_factor=median_speed, max_time=median_max_time
        )
    )

    # Split perfect tracking at collision time
    pre_collision_mask_aligned = aligned_t <= collision_time
    post_collision_mask_aligned = aligned_t >= collision_time
    pre_collision_mask_violating = violating_t <= collision_time
    post_collision_mask_violating = violating_t >= collision_time

    # Plot Ball A (hitting ball) pre-collision in cyan
    ax.plot(
        violating_t[pre_collision_mask_violating],
        violating_track_x[pre_collision_mask_violating],
        color="cyan",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Ball A (hitting) pre-collision",
        zorder=12,
    )

    # Plot Ball B (target ball) pre-collision in magenta
    ax.plot(
        aligned_t[pre_collision_mask_aligned],
        aligned_track_x[pre_collision_mask_aligned],
        color="magenta",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Ball B (target) pre-collision",
        zorder=12,
    )

    # Plot post-collision aligned (Ball D) in green
    ax.plot(
        aligned_t[post_collision_mask_aligned],
        aligned_track_x[post_collision_mask_aligned],
        color="green",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Ball D (aligned)",
        zorder=12,
    )

    # Plot post-collision violating (Ball B continuation) in orange
    ax.plot(
        violating_t[post_collision_mask_violating],
        violating_track_x[post_collision_mask_violating],
        color="orange",
        linestyle="-",
        linewidth=3.0,
        alpha=0.9,
        label="Ball B (violating)",
        zorder=12,
    )

    # Formatting
    ax.set_xlabel("Time (seconds)", fontsize=14, fontweight="bold")
    ax.set_ylabel(
        "Mouse X Position\n(PsychoPy coordinates)", fontsize=14, fontweight="bold"
    )

    # Build full condition string from physics_conditions
    physics_conds = trial.get("physics_conditions", {})
    cond_parts = []
    if physics_conds.get("egress", 0) != 0:
        cond_parts.append(f"egress={physics_conds['egress']}")
    if physics_conds.get("overlap", 1) != 1:
        cond_parts.append(f"overlap={physics_conds['overlap']}")
    if physics_conds.get("mass", 1) != 1:
        cond_parts.append(f"mass={physics_conds['mass']}")
    if physics_conds.get("size", 1) != 1:
        cond_parts.append(f"size={physics_conds['size']}")
    if physics_conds.get("temporal", 0) != 0:
        cond_parts.append(f"temporal={physics_conds['temporal']}")

    condition_str = ", ".join(cond_parts) if cond_parts else "baseline"

    if show_title:
        ax.set_title(
            f"Mouse Trajectory - Path {path_num}\nConditions: {condition_str}",
            fontsize=15,
            fontweight="bold",
        )

    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(axis="both", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, median_max_time)

    plt.tight_layout()

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save with retry logic for Windows file locking issues
    max_retries = 3
    for attempt in range(max_retries):
        try:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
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

    return len(all_trajectories)


def plot_summary_by_level(
    df_raw, df_clean, batch_data, subcondition, level_column, level_value, output_path
):
    """
    Plot summary mouse trajectory aggregating all paths at a specific level.

    Args:
        df_raw: Raw data
        df_clean: Clean data
        batch_data: Batch data
        subcondition: Subcondition name (e.g., 'egress')
        level_column: Column name for level (e.g., 'egress')
        level_value: Level value (e.g., 15.0)
        output_path: Where to save
    """
    # Filter to this subcondition and level
    df_subset = df_clean[
        (df_clean["subcondition"] == subcondition)
        & (df_clean[level_column] == level_value)
    ]

    if len(df_subset) == 0:
        log.info("No data for %s %s=%s", subcondition, level_column, level_value)
        return 0

    # Get unique paths
    paths = df_subset["path_number"].unique()

    fig, ax = plt.subplots(figsize=(14, 8))

    # Collect all trajectories across paths
    all_trajectories = []
    all_speed_factors = []

    for path_num in paths:
        df_path = load_trial_data_for_path(df_raw, df_clean, path_num)
        df_path = remove_outliers_zscore(df_path)

        if len(df_path) == 0:
            continue

        all_speed_factors.extend(df_path["speed_factor"].dropna().tolist())

        for _, row in df_path.iterrows():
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
                {"times": mouse_time, "x_positions": mouse_x, "path_num": path_num}
            )

    # Compute median max time
    all_max_times = []
    for t in all_trajectories:
        if len(t["times"]) > 0:
            all_max_times.append(t["times"][-1])

    median_max_time = np.median(all_max_times) if all_max_times else 5.0
    median_speed = np.median(all_speed_factors) if all_speed_factors else 1.25

    # Plot individual trajectories (very faint)
    for traj in all_trajectories:
        times = traj["times"]
        x_pos = traj["x_positions"]

        mask = times <= median_max_time
        ax.plot(
            times[mask],
            x_pos[mask],
            color=TRAJ_COLOR,
            alpha=0.1,
            linewidth=0.8,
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
            linewidth=3.0,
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

    # Use first path for reference lines
    if len(paths) > 0:
        ref_path = int(paths[0])
        trial = batch_data[ref_path]

        collision_time = get_collision_time(batch_data, ref_path, median_speed)
        ax.axvline(
            collision_time,
            color="purple",
            linestyle="--",
            linewidth=2.5,
            label=f"Collision time ({collision_time:.2f}s)",
            zorder=15,
        )

        D_catch_idx = trial["D_catch_idx"]
        catch_physics_time = D_catch_idx * (PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES)
        catch_time = catch_physics_time / median_speed
        ax.axvline(
            catch_time,
            color="darkgreen",
            linestyle="--",
            linewidth=2.5,
            label=f"Catch time ({catch_time:.2f}s)",
            zorder=15,
        )

        cutoff_idx = trial["cutoff_index"]
        occlusion_frame = (cutoff_idx + D_catch_idx) // 2
        occlusion_physics_time = occlusion_frame * (
            PHYSICS_DURATION / PHYSICS_TOTAL_FRAMES
        )
        occlusion_time = occlusion_physics_time / median_speed
        ax.axvline(
            occlusion_time,
            color="brown",
            linestyle=":",
            linewidth=2.5,
            label=f"Occlusion start ({occlusion_time:.2f}s)",
            zorder=15,
        )

        # Perfect tracking trajectories
        aligned_t, aligned_track_x, violating_t, violating_track_x = (
            compute_perfect_tracking_trajectory(
                batch_data,
                ref_path,
                speed_factor=median_speed,
                max_time=median_max_time,
            )
        )

        pre_collision_mask_aligned = aligned_t <= collision_time
        post_collision_mask_aligned = aligned_t >= collision_time
        pre_collision_mask_violating = violating_t <= collision_time
        post_collision_mask_violating = violating_t >= collision_time

        # Plot Ball A (hitting ball) pre-collision in cyan
        ax.plot(
            violating_t[pre_collision_mask_violating],
            violating_track_x[pre_collision_mask_violating],
            color="cyan",
            linestyle="-",
            linewidth=3.0,
            alpha=0.9,
            label="Ball A (hitting) pre-collision",
            zorder=12,
        )

        # Plot Ball B (target ball) pre-collision in magenta
        ax.plot(
            aligned_t[pre_collision_mask_aligned],
            aligned_track_x[pre_collision_mask_aligned],
            color="magenta",
            linestyle="-",
            linewidth=3.0,
            alpha=0.9,
            label="Ball B (target) pre-collision",
            zorder=12,
        )

        # Plot post-collision aligned (Ball D) in green
        ax.plot(
            aligned_t[post_collision_mask_aligned],
            aligned_track_x[post_collision_mask_aligned],
            color="green",
            linestyle="-",
            linewidth=3.0,
            alpha=0.9,
            label="Ball D (aligned)",
            zorder=12,
        )

        # Plot post-collision violating (Ball B continuation) in orange
        ax.plot(
            violating_t[post_collision_mask_violating],
            violating_track_x[post_collision_mask_violating],
            color="orange",
            linestyle="-",
            linewidth=3.0,
            alpha=0.9,
            label="Ball B (violating)",
            zorder=12,
        )

    # Formatting
    ax.set_xlabel("Time (seconds)", fontsize=14, fontweight="bold")
    ax.set_ylabel(
        "Mouse X Position\n(PsychoPy coordinates)", fontsize=14, fontweight="bold"
    )

    # Build full condition string from subcondition info
    # For summary plots, show the subcondition type and all relevant manipulations
    level_str = (
        f"{level_value:+.1f}" if isinstance(level_value, float) else str(level_value)
    )

    # Get representative physics conditions from first path
    if len(paths) > 0:
        ref_trial = batch_data[int(paths[0])]
        physics_conds = ref_trial.get("physics_conditions", {})
        cond_parts = []
        if physics_conds.get("egress", 0) != 0:
            cond_parts.append(f"egress={physics_conds['egress']}")
        if physics_conds.get("overlap", 1) != 1:
            cond_parts.append(f"overlap={physics_conds['overlap']}")
        if physics_conds.get("mass", 1) != 1:
            cond_parts.append(f"mass={physics_conds['mass']}")
        if physics_conds.get("size", 1) != 1:
            cond_parts.append(f"size={physics_conds['size']}")
        if physics_conds.get("temporal", 0) != 0:
            cond_parts.append(f"temporal={physics_conds['temporal']}")
        full_cond_str = ", ".join(cond_parts) if cond_parts else "baseline"
    else:
        full_cond_str = f"{level_column}={level_str}"

    ax.set_title(
        f"Mouse Trajectory Summary - {subcondition}\n"
        f"Conditions: {full_cond_str} | Aggregated across {len(paths)} paths",
        fontsize=15,
        fontweight="bold",
    )

    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(axis="both", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, median_max_time)

    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save with retry logic for Windows file locking issues
    max_retries = 3
    for attempt in range(max_retries):
        try:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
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

    return len(all_trajectories)


def generate_individual_plots(df_raw, df_clean, batch_data, paths=None):
    """Generate individual mouse trajectory plots for all paths."""
    log.info("GENERATING INDIVIDUAL MOUSE TRAJECTORY PLOTS")

    if paths is None:
        paths = df_clean["path_number"].dropna().unique()
        paths = sorted([int(p) for p in paths])

    INDIVIDUAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    success_count = 0
    for i, path_num in enumerate(paths):
        log.info(f"[{i + 1}/{len(paths)}] Path {path_num}...")

        # Load data for this path
        df_path = load_trial_data_for_path(df_raw, df_clean, path_num)

        if len(df_path) == 0:
            log.info("No data")
            continue

        # Apply outlier removal
        df_filtered = remove_outliers_zscore(df_path)

        if len(df_filtered) == 0:
            log.info("No data after filtering")
            continue

        # Generate plot
        output_path = INDIVIDUAL_OUTPUT_DIR / f"path{int(path_num)}.png"
        n_traj = plot_mouse_position(df_filtered, batch_data, path_num, output_path)

        log.info("OK (n=%s)", n_traj)
        success_count += 1

    log.info(
        "Generated %s individual plots in %s", success_count, INDIVIDUAL_OUTPUT_DIR
    )
    return success_count


def generate_summary_plots_by_subcondition(df_raw, df_clean, batch_data):
    """Generate summary plots for each subcondition level."""
    log.info("GENERATING SUMMARY PLOTS BY SUBCONDITION LEVEL")

    # Define subconditions and their level columns
    subcondition_levels = {
        "egress": ("egress", [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0]),
        "overlap": ("overlap", [0.75, 0.9, 1.1, 1.25]),
        "mass": ("mass", [0.6, 1.4]),
        "size": ("size", [0.71, 1.3]),
        "temporal": ("temporal", [1.0, 2.0, 3.0, 4.0, 5.0]),
        "egress+overlap": ("egress", [-15.0, -7.5, 7.5, 15.0]),  # Combined conditions
        "egress+temporal": ("egress", [-15.0, -7.5, 7.5, 15.0]),
        "mass+size": ("mass", [0.6, 1.4]),
    }

    success_count = 0
    for subcondition, (level_col, levels) in subcondition_levels.items():
        log.info("--- %s ---", subcondition)

        output_dir = SUMMARY_OUTPUT_DIR / subcondition / "mouse_trajectory"
        output_dir.mkdir(parents=True, exist_ok=True)

        for level in levels:
            # Format level for filename
            if isinstance(level, float):
                if level < 0:
                    level_str = f"neg{abs(level):.1f}".replace(".", "_")
                else:
                    level_str = f"pos{level:.1f}".replace(".", "_")
            else:
                level_str = str(level)

            output_path = output_dir / f"{level_col}_{level_str}.png"

            log.info("%s=%s...", level_col, level)

            n_traj = plot_summary_by_level(
                df_raw,
                df_clean,
                batch_data,
                subcondition,
                level_col,
                level,
                output_path,
            )

            if n_traj > 0:
                log.info("OK (n=%s)", n_traj)
                success_count += 1
            else:
                log.info("No data")

    log.info("Generated %s summary plots", success_count)
    return success_count


def main():
    """Main pipeline function."""
    log.info("MOUSE TRAJECTORY PIPELINE")

    df_raw, df_clean, batch_data = load_data()

    # Generate individual plots for all paths
    individual_count = generate_individual_plots(df_raw, df_clean, batch_data)

    # Generate summary plots by subcondition level
    summary_count = generate_summary_plots_by_subcondition(df_raw, df_clean, batch_data)

    log.info("PIPELINE COMPLETE")
    log.info("Individual plots: %s", individual_count)
    log.info("Summary plots: %s", summary_count)
    log.info("Outputs:")
    log.info("Individual: %s", INDIVIDUAL_OUTPUT_DIR)
    log.info("Summary: %s/*/mouse_trajectory/", SUMMARY_OUTPUT_DIR)


if __name__ == "__main__":
    main()
