"""
Analyze Mouse Tracking Vectors in V4 Data
==========================================

Examines mouse tracking vectors to identify:
1. Ball launch timing (first left button press)
2. Trial end timing (when tracking stops)
3. Coordinate system at different time points

Author: AM
Created: 2025-01-06
"""

import pandas as pd
import numpy as np
import ast
from pathlib import Path

# Read raw data directly
raw_csv = r'C:\Users\aman0087\Documents\Github\physics_v4\data\55ac3198fdf99b6de3b68b23_physics_v4_2025-11-06_14h00.29.032.csv'
print("=" * 80)
print("MOUSE TRACKING VECTOR ANALYSIS")
print("=" * 80)

df = pd.read_csv(raw_csv, encoding='utf-8-sig')
print(f"\nLoaded {len(df)} rows from raw CSV")

# Find columns with mouse data
mouse_cols = [col for col in df.columns if 'mouse.' in col]
print(f"\nMouse columns found: {len(mouse_cols)}")
for col in mouse_cols[:10]:
    print(f"  - {col}")

# Look at first few trials with valid mouse data
print("\n" + "=" * 80)
print("EXAMINING MOUSE VECTORS FROM TRIAL DATA")
print("=" * 80)

# Filter to trials with actual mouse data (not NaN)
df_trials = df[df['mouse.x'].notna()].copy()
print(f"\nTrials with mouse.x data: {len(df_trials)}")

# Examine first trial
if len(df_trials) > 0:
    trial = df_trials.iloc[0]

    print("\n" + "-" * 80)
    print("TRIAL 1 - Raw Data")
    print("-" * 80)

    print(f"\nPath number: {trial['path_number']}")
    print(f"Trial started: {trial['trial.started']}")
    print(f"Trial stopped: {trial['trial.stopped']}")

    # Check the data type and format
    print(f"\nmouse.x type: {type(trial['mouse.x'])}")
    print(f"mouse.x raw value (first 200 chars):")
    print(f"  {str(trial['mouse.x'])[:200]}")

    print(f"\nmouse.leftButton type: {type(trial['mouse.leftButton'])}")
    print(f"mouse.leftButton raw value (first 200 chars):")
    print(f"  {str(trial['mouse.leftButton'])[:200]}")

    print(f"\nmouse.time type: {type(trial['mouse.time'])}")
    print(f"mouse.time raw value (first 200 chars):")
    print(f"  {str(trial['mouse.time'])[:200]}")

    # Try to parse as list
    print("\n" + "-" * 80)
    print("PARSING VECTORS")
    print("-" * 80)

    try:
        # Check if it's a string representation of a list
        if isinstance(trial['mouse.x'], str):
            if trial['mouse.x'].startswith('['):
                mouse_x_vec = ast.literal_eval(trial['mouse.x'])
                print(f"\nmouse.x is a vector with {len(mouse_x_vec)} points")
                print(f"  First 5 x-coordinates: {mouse_x_vec[:5]}")
                print(f"  Last 5 x-coordinates: {mouse_x_vec[-5:]}")
                print(f"  Min: {min(mouse_x_vec):.4f}, Max: {max(mouse_x_vec):.4f}")

                # Parse button presses
                if isinstance(trial['mouse.leftButton'], str) and trial['mouse.leftButton'].startswith('['):
                    button_vec = ast.literal_eval(trial['mouse.leftButton'])
                    print(f"\nmouse.leftButton is a vector with {len(button_vec)} points")

                    # Find clicks (button = 1)
                    click_indices = [i for i, b in enumerate(button_vec) if b == 1]
                    print(f"  Button presses found at {len(click_indices)} time points")

                    if len(click_indices) > 0:
                        print(f"  First click at index: {click_indices[0]}")
                        print(f"    x-coordinate: {mouse_x_vec[click_indices[0]]:.4f}")

                        if len(click_indices) > 1:
                            print(f"  Last click at index: {click_indices[-1]}")
                            print(f"    x-coordinate: {mouse_x_vec[click_indices[-1]]:.4f}")

                # Parse timing
                if isinstance(trial['mouse.time'], str) and trial['mouse.time'].startswith('['):
                    time_vec = ast.literal_eval(trial['mouse.time'])
                    print(f"\nmouse.time is a vector with {len(time_vec)} points")
                    print(f"  First 5 timestamps: {time_vec[:5]}")
                    print(f"  Last 5 timestamps: {time_vec[-5:]}")
                    print(f"  Duration: {time_vec[-1] - time_vec[0]:.3f} seconds")

                    # Find timing of clicks
                    if len(click_indices) > 0:
                        print(f"\n  First click at time: {time_vec[click_indices[0]]:.3f}s")
                        if len(click_indices) > 1:
                            print(f"  Last click at time: {time_vec[click_indices[-1]]:.3f}s")
                            print(f"  Time between clicks: {time_vec[click_indices[-1]] - time_vec[click_indices[0]]:.3f}s")

    except Exception as e:
        print(f"\nError parsing vectors: {e}")

# Analyze multiple trials
print("\n" + "=" * 80)
print("SUMMARY ACROSS TRIALS")
print("=" * 80)

final_positions = []
for idx in range(min(10, len(df_trials))):
    trial = df_trials.iloc[idx]
    try:
        if isinstance(trial['mouse.x'], str) and trial['mouse.x'].startswith('['):
            mouse_x_vec = ast.literal_eval(trial['mouse.x'])
            button_vec = ast.literal_eval(trial['mouse.leftButton'])

            # Get click positions
            click_indices = [i for i, b in enumerate(button_vec) if b == 1]

            if len(click_indices) > 0:
                first_click_x = mouse_x_vec[click_indices[0]]
                last_click_x = mouse_x_vec[click_indices[-1]] if len(click_indices) > 1 else first_click_x
                final_x = mouse_x_vec[-1]  # Last recorded position

                final_positions.append({
                    'trial': idx,
                    'first_click_x': first_click_x,
                    'last_click_x': last_click_x,
                    'final_x': final_x,
                    'n_clicks': len(click_indices)
                })
    except:
        pass

if final_positions:
    print(f"\nAnalyzed {len(final_positions)} trials with valid click data:")
    print("\nTrial | First Click X | Last Click X | Final X | N Clicks")
    print("-" * 70)
    for pos in final_positions:
        print(f"{pos['trial']:5d} | {pos['first_click_x']:13.4f} | {pos['last_click_x']:12.4f} | {pos['final_x']:7.4f} | {pos['n_clicks']:8d}")

    # Check coordinate range
    all_first = [p['first_click_x'] for p in final_positions]
    all_last = [p['last_click_x'] for p in final_positions]
    all_final = [p['final_x'] for p in final_positions]

    print("\n" + "-" * 80)
    print("COORDINATE RANGES")
    print("-" * 80)
    print(f"\nFirst click X coordinates:")
    print(f"  Range: [{min(all_first):.4f}, {max(all_first):.4f}]")
    print(f"  Mean: {np.mean(all_first):.4f}")

    print(f"\nLast click X coordinates:")
    print(f"  Range: [{min(all_last):.4f}, {max(all_last):.4f}]")
    print(f"  Mean: {np.mean(all_last):.4f}")

    print(f"\nFinal recorded X coordinates:")
    print(f"  Range: [{min(all_final):.4f}, {max(all_final):.4f}]")
    print(f"  Mean: {np.mean(all_final):.4f}")

print("\n" + "=" * 80)
print("CONCLUSIONS")
print("=" * 80)
print("""
1. Mouse coordinates are stored as VECTORS (one entry per frame)
2. Need to identify which position represents the final prediction:
   - First click? (ball launch)
   - Last click? (final decision)
   - Final recorded position? (trial end)

3. Compare extracted position to current 'mouse.x' in cleaned data
   to see which extraction method is being used
""")
print("=" * 80)
