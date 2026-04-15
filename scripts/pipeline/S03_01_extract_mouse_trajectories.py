"""Extract mouse prediction trajectories aligned with physics start frame.

Segments mouse data from objA click (physics start) to catch zone click,
producing trajectory metadata CSV and aligned trajectory NPY files.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from log import get_logger

log = get_logger(__name__)

V4_RAW_DATA = Path("C:/Users/aman0087/Documents/Github/physics_v4/data")
OUTPUT_DIR = Path("validation/outputs/data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_prediction_trajectory(row):
    """
    Extract prediction trajectory from objA click (physics start) to catch zone click.

    Returns dict with:
        - pred_x, pred_y, pred_time: prediction trajectory
        - physics_start_idx: mouse frame where physics starts (objA click)
        - catch_click_idx: mouse frame where catch zone clicked
        - Mouse time at physics_start_idx aligns with physics frame 0
    """
    try:
        # Parse mouse data
        mouse_x = (
            ast.literal_eval(row["mouse.x"])
            if isinstance(row["mouse.x"], str)
            else [row["mouse.x"]]
        )
        mouse_y = (
            ast.literal_eval(row["mouse.y"])
            if isinstance(row["mouse.y"], str)
            else [row["mouse.y"]]
        )
        mouse_time = (
            ast.literal_eval(row["mouse.time"])
            if isinstance(row["mouse.time"], str)
            else [row["mouse.time"]]
        )
        mouse_left = (
            ast.literal_eval(row["mouse.leftButton"])
            if isinstance(row["mouse.leftButton"], str)
            else [row["mouse.leftButton"]]
        )

        # Parse clicked_name - use json.loads instead of ast.literal_eval to handle "null"
        clicked_name_str = row["mouse.clicked_name"]
        if isinstance(clicked_name_str, str):
            clicked_name = json.loads(clicked_name_str)
        else:
            clicked_name = [clicked_name_str]

        mouse_x = np.array(mouse_x)
        mouse_y = np.array(mouse_y)
        mouse_time = np.array(mouse_time)
        mouse_left = np.array(mouse_left)
        clicked_name = np.array(clicked_name)

        # Ensure all vectors have same length (truncate to shortest)
        min_len = min(
            len(mouse_x),
            len(mouse_y),
            len(mouse_time),
            len(mouse_left),
            len(clicked_name),
        )

        if min_len == 0:
            return None

        mouse_x = mouse_x[:min_len]
        mouse_y = mouse_y[:min_len]
        mouse_time = mouse_time[:min_len]
        mouse_left = mouse_left[:min_len]
        clicked_name = clicked_name[:min_len]

        # Find PHYSICS START: first frame where leftButton == 1 AND clicked_name == "objA"
        # This is when balls start moving (participant clicks objA to release balls)
        physics_start_mask = (mouse_left == 1) & (clicked_name == "objA")
        physics_start_indices = np.where(physics_start_mask)[0]

        if len(physics_start_indices) == 0:
            # No physics start detected
            return None

        physics_start_idx = physics_start_indices[0]

        # Find TRAJECTORY END: When cursor enters catch zone (Y > 0.3) AND clicks
        # The catch zone click is registered as "objB" or "catch_zone" in clicked_name
        # Both conditions must be met: position in catch zone AND click registered
        in_catch_position = mouse_y > 0.3
        catch_zone_clicked = (clicked_name == "objB") | (clicked_name == "catch_zone")
        in_catch_zone = in_catch_position & (mouse_left == 1) & catch_zone_clicked
        catch_click_frames = np.where(in_catch_zone)[0]
        catch_click_frames = catch_click_frames[catch_click_frames > physics_start_idx]

        if len(catch_click_frames) == 0:
            # No catch zone click with proper click_name detected
            # Fall back to: Y > 0.3 AND mouse_left == 1 (click active)
            in_catch_with_click = (mouse_y > 0.3) & (mouse_left == 1)
            catch_click_fallback = np.where(in_catch_with_click)[0]
            catch_click_fallback = catch_click_fallback[
                catch_click_fallback > physics_start_idx
            ]
            if len(catch_click_fallback) == 0:
                # No click in catch zone - use end of trajectory
                catch_click_idx = len(mouse_x) - 1
            else:
                catch_click_idx = catch_click_fallback[0]
        else:
            # Use first frame with catch zone click
            catch_click_idx = catch_click_frames[0]

        # Extract prediction trajectory (from physics start to catch zone entry)
        pred_x = mouse_x[physics_start_idx : catch_click_idx + 1]
        pred_y = mouse_y[physics_start_idx : catch_click_idx + 1]
        pred_time = mouse_time[physics_start_idx : catch_click_idx + 1]

        if len(pred_x) == 0:
            return None

        # Normalize pred_time to start at 0 (aligns with physics frame 0)
        pred_time = pred_time - pred_time[0]

        return {
            "participant": row["participant"],
            "trial_num": int(row["PhysicsBlock.thisTrialN"]),
            "path_num": int(row["path_number"])
            if pd.notna(row["path_number"])
            else None,
            # Prediction trajectory
            "pred_x": pred_x,
            "pred_y": pred_y,
            "pred_time": pred_time,
            # Boundaries (indices in MOUSE vectors)
            "physics_start_idx": physics_start_idx,  # When balls start moving
            "catch_click_idx": catch_click_idx,  # When catch zone clicked (for reference)
            # Metadata
            "duration": pred_time[-1],
            "n_frames": len(pred_x),
            "start_pos": (pred_x[0], pred_y[0]),
            "end_pos": (pred_x[-1], pred_y[-1]),
            # Full trajectory (for reference)
            "full_x": mouse_x,
            "full_y": mouse_y,
            "full_time": mouse_time,
            "full_n_frames": len(mouse_x),
        }

    except Exception as e:
        log.info("Error extracting trajectory: %s", e)
        return None


# MAIN SCRIPT

log.info("EXTRACTING PREDICTION TRAJECTORIES (V5 ONLY)")
log.info(
    "Physics starts at: leftButton == 1 AND clicked_name == 'objA' (first occurrence)"
)
log.info("Prediction ends at: first catch zone click\n")

# Load only V5 CSV files (exclude V4 which lacks mouse tracking)
csv_files = [
    f
    for f in V4_RAW_DATA.glob("*_physics_v4_*.csv")
    if not f.name.startswith("PARTICIPANT_")
]

# Filter for v5 files only (those with 81 trials)
log.info(f"Scanning {len(csv_files)} CSV files for v5 data (81 trials)...\n")

all_trajectories = []
skipped_count = 0

for csv_file in csv_files:
    log.info(f"Processing: {csv_file.name}")

    try:
        df = pd.read_csv(csv_file)
    except:
        log.info("[SKIP] Could not read CSV")
        continue

    if len(df) == 0:
        log.info("[SKIP] Empty CSV")
        continue

    # Check if required columns exist (v5 only - v4 lacks mouse tracking)
    if "mouse.x" not in df.columns or "PhysicsBlock.thisTrialN" not in df.columns:
        log.info("[SKIP] V4 file (no mouse tracking)")
        continue

    # Verify this is v5 data (81 trials)
    max_trial = df["PhysicsBlock.thisTrialN"].max()
    if pd.notna(max_trial) and max_trial < 67:
        log.info(f"[SKIP] V4 file ({int(max_trial) + 1} trials)")
        continue

    participant_id = str(df["participant"].iloc[0])
    mouse_rows = df[
        df["mouse.x"].notna() & df["PhysicsBlock.thisTrialN"].notna()
    ].copy()

    log.info(f"Participant: {participant_id[:12]}...")
    log.info(f"Trial rows: {len(mouse_rows)}")

    for idx, row in mouse_rows.iterrows():
        traj = extract_prediction_trajectory(row)
        if traj is not None:
            all_trajectories.append(traj)
        else:
            skipped_count += 1

log.info("EXTRACTION COMPLETE")
log.info(f"Total trajectories extracted: {len(all_trajectories)}")
log.info("Skipped (no valid boundaries): %s", skipped_count)

# Create summary DataFrame
summary_data = []
for traj in all_trajectories:
    summary_data.append(
        {
            "participant": traj["participant"],
            "trial_num": traj["trial_num"],
            "path_num": traj["path_num"],
            "duration": traj["duration"],
            "n_frames": traj["n_frames"],
            "start_x": traj["start_pos"][0],
            "start_y": traj["start_pos"][1],
            "end_x": traj["end_pos"][0],
            "end_y": traj["end_pos"][1],
            "full_n_frames": traj["full_n_frames"],
            "physics_start_idx": traj["physics_start_idx"],
            "catch_click_idx": traj["catch_click_idx"],
        }
    )

df_summary = pd.DataFrame(summary_data)

# Save summary
summary_path = OUTPUT_DIR / "prediction_trajectories_summary.csv"
df_summary.to_csv(summary_path, index=False)
log.info("[SAVED] %s", summary_path)

# Save full trajectory data as NPY
traj_path = OUTPUT_DIR / "prediction_trajectories.npy"
np.save(traj_path, all_trajectories, allow_pickle=True)
log.info("[SAVED] %s", traj_path)

# Print statistics
log.info("STATISTICS")

if len(df_summary) > 0:
    log.info("Duration (seconds):")
    log.info(f"Mean: {df_summary['duration'].mean():.3f}")
    log.info(f"Std: {df_summary['duration'].std():.3f}")
    log.info(f"Min: {df_summary['duration'].min():.3f}")
    log.info(f"Max: {df_summary['duration'].max():.3f}")

    log.info("Frames per trajectory:")
    log.info(f"Mean: {df_summary['n_frames'].mean():.1f}")
    log.info(f"Std: {df_summary['n_frames'].std():.1f}")
    log.info(f"Min: {df_summary['n_frames'].min()}")
    log.info(f"Max: {df_summary['n_frames'].max()}")

    log.info("Start positions (Y) - at objA click:")
    log.info(f"Mean: {df_summary['start_y'].mean():.3f}")
    log.info(
        f"Range: [{df_summary['start_y'].min():.3f}, {df_summary['start_y'].max():.3f}]"
    )

    log.info("End positions (Y) - at catch click:")
    log.info(f"Mean: {df_summary['end_y'].mean():.3f}")
    log.info(
        f"Range: [{df_summary['end_y'].min():.3f}, {df_summary['end_y'].max():.3f}]"
    )

    log.info("Participants:")
    log.info(f"{df_summary['participant'].nunique()} unique participants")
    log.info(
        f"Trials per participant: {df_summary.groupby('participant').size().tolist()}"
    )
else:
    log.info("[ERROR] No trajectories extracted. Check data format.")
