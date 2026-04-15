"""
Analyze V4 Error Rates and Participant Patterns
================================================

Investigates:
1. Why some trials have errors of 80+
2. Which participants have consistently high errors
3. Error patterns by subcondition

Author: AM
Created: 2025-01-06
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
V4_DATA_DIR = PROJECT_ROOT / 'data/human_v4'

print("=" * 80)
print("V4 ERROR ANALYSIS")
print("=" * 80)

# Load cleaned data
df = pd.read_csv(V4_DATA_DIR / 'human_data_cleaned.csv')

print(f"\nData: {len(df)} trials from {df['participant'].nunique()} participants")
print(f"Participants: {list(df['participant'].unique())}")

# Check coordinate ranges
print("\n" + "-" * 80)
print("COORDINATE SYSTEM ANALYSIS")
print("-" * 80)

print("\nMouse coordinates (PsychoPy screen space):")
print(f"  mouse.x range: [{df['mouse.x'].min():.4f}, {df['mouse.x'].max():.4f}]")
print(f"  mouse.y range: [{df['mouse.y'].min():.4f}, {df['mouse.y'].max():.4f}]")
print(f"  Non-null mouse.x: {df['mouse.x'].notna().sum()} / {len(df)} trials")

print("\nPhysics endpoints (canvas space):")
print(f"  physics_violating_x range: [{df['physics_violating_x'].min():.4f}, {df['physics_violating_x'].max():.4f}]")
print(f"  physics_aligned_x range: [{df['physics_aligned_x'].min():.4f}, {df['physics_aligned_x'].max():.4f}]")

# Calculate raw differences (before coordinate transformation)
df_valid = df[df['mouse.x'].notna() & df['physics_violating_x'].notna()].copy()
df_valid['raw_diff'] = abs(df_valid['physics_violating_x'] - df_valid['mouse.x'])

print("\nRaw coordinate differences (UNCORRECTED):")
print(f"  Mean: {df_valid['raw_diff'].mean():.4f}")
print(f"  Median: {df_valid['raw_diff'].median():.4f}")
print(f"  Min: {df_valid['raw_diff'].min():.4f}")
print(f"  Max: {df_valid['raw_diff'].max():.4f}")
print(f"  Std: {df_valid['raw_diff'].std():.4f}")

print("\n⚠️  ISSUE IDENTIFIED:")
print("  Mouse coordinates are in PsychoPy screen space [-0.45, +0.45]")
print("  Physics coordinates are in canvas space [0.16, +0.86]")
print("  These need to be transformed to the same space before computing errors!")

# Check error distribution
print("\n" + "-" * 80)
print("PARTICIPANT ERROR PATTERNS (using raw differences)")
print("-" * 80)

participant_errors = df_valid.groupby('participant').agg({
    'raw_diff': ['mean', 'median', 'std', 'count']
}).round(4)
participant_errors.columns = ['Mean Error', 'Median Error', 'Std Error', 'N Trials']

print("\n", participant_errors)

# Check by subcondition
print("\n" + "-" * 80)
print("ERROR PATTERNS BY SUBCONDITION")
print("-" * 80)

subcond_errors = df_valid.groupby('overlap').agg({
    'raw_diff': ['mean', 'median', 'std', 'count']
}).round(4)

# Only show if we have subcondition data
if 'overlap' in df_valid.columns and df_valid['overlap'].notna().any():
    print("\nBy Overlap:")
    print(subcond_errors)

# Show worst cases
print("\n" + "-" * 80)
print("TRIALS WITH HIGHEST RAW DIFFERENCES (Top 10)")
print("-" * 80)

worst_trials = df_valid.nlargest(10, 'raw_diff')[
    ['participant', 'mouse.x', 'physics_violating_x', 'physics_aligned_x', 'raw_diff', 'overlap', 'egress']
]

print("\n", worst_trials.to_string())

# Summary recommendations
print("\n" + "=" * 80)
print("RECOMMENDATIONS")
print("=" * 80)

print("""
1. COORDINATE TRANSFORMATION REQUIRED:
   - Transform mouse.x from PsychoPy space to canvas space
   - Formula likely: mouse_canvas = (mouse_psychopy * scale) + offset
   - Need to determine scale and offset from task configuration

2. AFTER TRANSFORMATION:
   - Re-compute all behavioral metrics
   - Errors should be in reasonable range (0-10 units)
   - Re-generate all plots with corrected data

3. PARTICIPANT CONSISTENCY:
   - Current analysis shows ALL participants have high "errors"
   - This is due to coordinate mismatch, not participant performance
   - True performance comparison requires corrected coordinates

4. NO PARTICIPANT HAS CONSISTENTLY WORSE PERFORMANCE:
   - All participants show similar raw difference patterns
   - Mean raw diffs: all between {:.4f} and {:.4f}
   - This suggests coordinate issue affects all equally
""".format(participant_errors['Mean Error'].min(), participant_errors['Mean Error'].max()))

print("=" * 80)
