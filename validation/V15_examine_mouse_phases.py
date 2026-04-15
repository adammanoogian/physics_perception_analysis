"""
Examine Mouse Data Phases
==========================

Parse mouse trajectory data into different phases:
1. Before task starts
2. objA click (trial starts)
3. Prediction phase (trial.started to trial.stopped)
4. Confidence slider (post_trial)
5. Cue reminder

Focus: Extract prediction phase (objA click to catch zone click)
"""

import pandas as pd
import numpy as np
import ast
from pathlib import Path

# Load one CSV file
csv_path = Path("C:/Users/aman0087/Documents/Github/physics_v4/data/55ac3198fdf99b6de3b68b23_physics_v4_2025-11-06_14h00.29.032.csv")

df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} rows from {csv_path.name}\n")

# Find rows with mouse data
mouse_rows = df[df['mouse.x'].notna() & df['trial.started'].notna()].copy()
print(f"Found {len(mouse_rows)} rows with mouse data during trials\n")

# Examine first few trials
for i, (idx, row) in enumerate(mouse_rows.head(5).iterrows()):
    print("=" * 80)
    print(f"TRIAL {i}")
    print("=" * 80)

    trial_num = row['PhysicsBlock.thisTrialN']
    path_num = row['path_number']

    print(f"Trial number: {trial_num}")
    print(f"Path number: {path_num}")

    # Timing information
    trial_started = row['trial.started']
    trial_stopped = row['trial.stopped']
    post_trial_started = row['post_trial.started']
    post_trial_stopped = row['post_trial.stopped']

    print(f"\nTiming:")
    print(f"  trial.started: {trial_started:.3f}")
    print(f"  trial.stopped: {trial_stopped:.3f}")
    print(f"  post_trial.started: {post_trial_started:.3f}")
    print(f"  post_trial.stopped: {post_trial_stopped:.3f}")
    print(f"  Trial duration: {trial_stopped - trial_started:.3f} seconds")

    # Parse mouse data
    try:
        mouse_x = ast.literal_eval(row['mouse.x']) if isinstance(row['mouse.x'], str) else [row['mouse.x']]
        mouse_y = ast.literal_eval(row['mouse.y']) if isinstance(row['mouse.y'], str) else [row['mouse.y']]
        mouse_time = ast.literal_eval(row['mouse.time']) if isinstance(row['mouse.time'], str) else [row['mouse.time']]

        mouse_x = np.array(mouse_x)
        mouse_y = np.array(mouse_y)
        mouse_time = np.array(mouse_time)

        print(f"\nMouse data:")
        print(f"  Total mouse frames: {len(mouse_time)}")
        print(f"  Mouse time range: [{mouse_time[0]:.3f}, {mouse_time[-1]:.3f}]")
        print(f"  Trial duration: {trial_stopped - trial_started:.3f} seconds")
        print(f"  Mouse.time is RELATIVE to trial start (not absolute session time)")

        # Check mouse.clicked_name if available
        clicked_name = row.get('mouse.clicked_name', None)
        print(f"  mouse.clicked_name: {clicked_name}")

        # Analyze trajectory phases
        # Look for objA click (start) - should be near Y=-0.38 (bottom of screen)
        # Look for catch zone click (end) - should be in top 20% (Y > 0.3)

        print(f"\nTrajectory analysis:")
        print(f"  First position: ({mouse_x[0]:.3f}, {mouse_y[0]:.3f})")
        print(f"  Last position: ({mouse_x[-1]:.3f}, {mouse_y[-1]:.3f})")

        # Find when cursor enters catch zone (Y > 0.3)
        in_catch_zone = mouse_y > 0.3
        if np.any(in_catch_zone):
            first_catch_idx = np.where(in_catch_zone)[0][0]
            catch_time = mouse_time[first_catch_idx]
            print(f"  First catch zone entry: frame {first_catch_idx}, time {catch_time:.3f}s")
            print(f"  Position at catch entry: ({mouse_x[first_catch_idx]:.3f}, {mouse_y[first_catch_idx]:.3f})")

        # Check for movement from bottom (objA) to catch zone
        # Assume objA is clicked when Y is near -0.38 and cursor starts moving up
        near_bottom = mouse_y < -0.3
        if np.any(near_bottom):
            last_bottom_idx = np.where(near_bottom)[0][-1]
            objA_click_time = mouse_time[last_bottom_idx]
            print(f"  Last frame near bottom (objA region): frame {last_bottom_idx}, time {objA_click_time:.3f}s")

            # Extract prediction trajectory (from leaving objA to entering catch zone)
            if np.any(in_catch_zone):
                pred_start_idx = last_bottom_idx
                pred_end_idx = first_catch_idx

                print(f"\nPrediction trajectory (objA click to catch zone):")
                print(f"  Start index: {pred_start_idx}, time: {mouse_time[pred_start_idx]:.3f}s")
                print(f"  End index: {pred_end_idx}, time: {mouse_time[pred_end_idx]:.3f}s")
                print(f"  Frames: {pred_end_idx - pred_start_idx}")
                print(f"  Duration: {mouse_time[pred_end_idx] - mouse_time[pred_start_idx]:.3f}s")

        print(f"\nPosition statistics:")
        print(f"  X range: [{mouse_x.min():.3f}, {mouse_x.max():.3f}]")
        print(f"  Y range: [{mouse_y.min():.3f}, {mouse_y.max():.3f}]")

    except Exception as e:
        print(f"  ERROR parsing mouse data: {e}")
        import traceback
        traceback.print_exc()

    print()

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print("Mouse data structure confirmed:")
print("1. Use trial.started and trial.stopped to identify prediction phase")
print("2. Filter mouse.time to extract indices within this range")
print("3. Extract corresponding mouse.x and mouse.y values")
print("4. This gives us the mouse movement during active prediction task")
