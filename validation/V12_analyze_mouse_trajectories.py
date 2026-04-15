"""
V4 Mouse Trajectory Analysis
=============================

Analyze mouse movement trajectories from raw V4 PsychoPy data.
Outputs:
1. Heatmap showing occupancy time for each trial
2. Side-by-side GIFs: ground truth, occluded, mouse overlay

All outputs go to validation/outputs/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import ast
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Paths
V4_RAW_DATA = Path("C:/Users/aman0087/Documents/Github/physics_v4/data")
TASK_V4_DATA = PROJECT_ROOT / 'data/task_v4'
OUTPUT_DIR = PROJECT_ROOT / 'validation/outputs'
OUTPUT_FIGURES = OUTPUT_DIR / 'figures'
OUTPUT_DATA = OUTPUT_DIR / 'data'

# Create output directories
OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
OUTPUT_DATA.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("V4 MOUSE TRAJECTORY ANALYSIS")
print("=" * 80)

# Load trial metadata for mapping
trial_metadata = pd.read_csv(TASK_V4_DATA / 'trial_metadata.csv')
print(f"\nLoaded {len(trial_metadata)} trial metadata entries")

# Get list of participant CSV files
csv_files = list(V4_RAW_DATA.glob("*_physics_v4_*.csv"))
print(f"Found {len(csv_files)} participant CSV files")

# Parse first file to understand data structure
print("\n" + "=" * 80)
print("EXAMINING FIRST PARTICIPANT FILE")
print("=" * 80)

first_file = csv_files[0]
print(f"\nFile: {first_file.name}")

df = pd.read_csv(first_file)
print(f"Total rows: {len(df)}")

# Find rows with mouse data
mouse_cols = ['mouse.x', 'mouse.y', 'mouse.time']
has_mouse_data = df[mouse_cols[0]].notna()
print(f"Rows with mouse data: {has_mouse_data.sum()}")

if has_mouse_data.sum() > 0:
    # Get first trial with mouse data
    trial_row = df[has_mouse_data].iloc[0]

    print("\n" + "=" * 80)
    print("SAMPLE TRIAL MOUSE DATA")
    print("=" * 80)

    print(f"\nTrial index: {trial_row['PhysicsBlock.thisTrialN']}")
    print(f"Path number: {trial_row['path_number']}")

    for col in mouse_cols:
        value = trial_row[col]
        print(f"\n{col}:")
        print(f"  Type: {type(value)}")
        print(f"  Raw value (first 150 chars): {str(value)[:150]}...")

        # Try to parse as list
        if isinstance(value, str) and value.startswith('['):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    print(f"  Successfully parsed as list")
                    print(f"  Length: {len(parsed)}")
                    print(f"  First 5 values: {parsed[:5]}")
                    print(f"  Last 5 values: {parsed[-5:]}")
                    print(f"  Value range: [{min(parsed):.4f}, {max(parsed):.4f}]")
            except Exception as e:
                print(f"  Failed to parse: {e}")

print("\n" + "=" * 80)
print("EXTRACTING ALL MOUSE TRAJECTORIES")
print("=" * 80)

# Collect all mouse trajectories
all_trajectories = []

for csv_file in csv_files:
    print(f"\nProcessing: {csv_file.name}")

    try:
        df = pd.read_csv(csv_file)
    except pd.errors.EmptyDataError:
        print(f"  Skipping empty file")
        continue

    if len(df) == 0:
        print(f"  Skipping empty file")
        continue

    participant_id = df['participant'].iloc[0] if 'participant' in df.columns else csv_file.stem.split('_')[0]

    # Get rows with mouse data
    mouse_rows = df[df['mouse.x'].notna() & df['PhysicsBlock.thisTrialN'].notna()].copy()

    print(f"  Participant: {participant_id}")
    print(f"  Trials with mouse data: {len(mouse_rows)}")

    for idx, row in mouse_rows.iterrows():
        trial_num = int(row['PhysicsBlock.thisTrialN'])
        path_num = int(row['path_number']) if pd.notna(row['path_number']) else None

        # Parse mouse trajectory data
        try:
            mouse_x = ast.literal_eval(row['mouse.x']) if isinstance(row['mouse.x'], str) else [row['mouse.x']]
            mouse_y = ast.literal_eval(row['mouse.y']) if isinstance(row['mouse.y'], str) else [row['mouse.y']]
            mouse_time = ast.literal_eval(row['mouse.time']) if isinstance(row['mouse.time'], str) else [row['mouse.time']]

            all_trajectories.append({
                'participant': participant_id,
                'trial_num': trial_num,
                'path_num': path_num,
                'mouse_x': mouse_x,
                'mouse_y': mouse_y,
                'mouse_time': mouse_time,
                'n_frames': len(mouse_x)
            })
        except Exception as e:
            print(f"  Warning: Could not parse trial {trial_num}: {e}")

print(f"\nTotal trajectories extracted: {len(all_trajectories)}")

# Save trajectories data
trajectories_df = pd.DataFrame([
    {
        'participant': t['participant'],
        'trial_num': t['trial_num'],
        'path_num': t['path_num'],
        'n_frames': t['n_frames'],
        'x_min': min(t['mouse_x']),
        'x_max': max(t['mouse_x']),
        'y_min': min(t['mouse_y']),
        'y_max': max(t['mouse_y']),
        'duration': t['mouse_time'][-1] - t['mouse_time'][0] if len(t['mouse_time']) > 1 else 0
    }
    for t in all_trajectories
])

output_csv = OUTPUT_DATA / 'mouse_trajectories_summary.csv'
trajectories_df.to_csv(output_csv, index=False)
print(f"\nSaved trajectory summary: {output_csv}")

print("\n" + "=" * 80)
print("TRAJECTORY STATISTICS")
print("=" * 80)

print(f"\nFrames per trajectory:")
print(f"  Mean: {trajectories_df['n_frames'].mean():.2f}")
print(f"  Median: {trajectories_df['n_frames'].median():.0f}")
print(f"  Min: {trajectories_df['n_frames'].min()}")
print(f"  Max: {trajectories_df['n_frames'].max()}")

print(f"\nX coordinate range:")
print(f"  Min: {trajectories_df['x_min'].min():.4f}")
print(f"  Max: {trajectories_df['x_max'].max():.4f}")

print(f"\nY coordinate range:")
print(f"  Min: {trajectories_df['y_min'].min():.4f}")
print(f"  Max: {trajectories_df['y_max'].max():.4f}")

print(f"\nTrajectory duration:")
print(f"  Mean: {trajectories_df['duration'].mean():.2f}s")
print(f"  Median: {trajectories_df['duration'].median():.2f}s")

print("\nDone! Mouse trajectory data extracted.")
print(f"Next steps: Create heatmaps and GIF visualizations")
