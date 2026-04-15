"""
Examine V4 Mouse Data Structure
================================

Quick script to understand the format of mouse tracking data in v4.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import ast

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
V4_DATA_DIR = PROJECT_ROOT / 'data/human_v4'

print("=" * 80)
print("V4 MOUSE DATA STRUCTURE EXAMINATION")
print("=" * 80)

# Load cleaned data
df = pd.read_csv(V4_DATA_DIR / 'human_data_cleaned.csv')

print(f"\nTotal rows: {len(df)}")
print(f"Participants: {df['participant'].nunique()}")

# Check mouse columns
mouse_cols = [col for col in df.columns if 'mouse' in col.lower()]
print(f"\nMouse-related columns: {mouse_cols}")

# Sample a row with mouse data
sample_row = df[df['mouse.x'].notna()].iloc[0]

print("\n" + "=" * 80)
print("SAMPLE ROW WITH MOUSE DATA")
print("=" * 80)

for col in mouse_cols:
    value = sample_row[col]
    print(f"\n{col}:")
    print(f"  Type: {type(value)}")
    print(f"  Value preview: {str(value)[:200]}...")

    # Try to parse if it's a string representation of a list
    if isinstance(value, str) and value.startswith('['):
        try:
            parsed = ast.literal_eval(value)
            print(f"  Parsed type: {type(parsed)}")
            print(f"  Length: {len(parsed) if hasattr(parsed, '__len__') else 'N/A'}")
            if hasattr(parsed, '__len__') and len(parsed) > 0:
                print(f"  First few values: {parsed[:5]}")
                print(f"  Last few values: {parsed[-5:]}")
        except:
            print("  Could not parse as list")

# Check trial information
print("\n" + "=" * 80)
print("TRIAL INFORMATION")
print("=" * 80)

# Look at a specific trial
trial_sample = df[df['mouse.x'].notna()].groupby(['participant', 'PhysicsBlock.thisTrialN']).first().iloc[0]

print(f"\nSample trial:")
print(f"  Participant: {trial_sample.name[0]}")
print(f"  Trial number: {trial_sample.name[1]}")
print(f"  Path number: {trial_sample['path_number']}")
print(f"  Slider response: {trial_sample['slider.response']}")

# Check how many rows per trial
rows_per_trial = df.groupby(['participant', 'PhysicsBlock.thisTrialN']).size()
print(f"\nRows per trial statistics:")
print(f"  Mean: {rows_per_trial.mean():.2f}")
print(f"  Min: {rows_per_trial.min()}")
print(f"  Max: {rows_per_trial.max()}")
print(f"  Median: {rows_per_trial.median():.2f}")

# Check if mouse data is per-frame or aggregated
print("\n" + "=" * 80)
print("MOUSE DATA FORMAT")
print("=" * 80)

# Get a trial with mouse data
trial_df = df[(df['participant'] == df[df['mouse.x'].notna()]['participant'].iloc[0]) &
              (df['PhysicsBlock.thisTrialN'] == df[df['mouse.x'].notna()]['PhysicsBlock.thisTrialN'].iloc[0])]

print(f"\nRows in sample trial: {len(trial_df)}")
print(f"Mouse.x values (first 3 rows):")
for idx, row in trial_df.head(3).iterrows():
    print(f"  Row {idx}: {str(row['mouse.x'])[:100]}...")

print("\nDone!")
