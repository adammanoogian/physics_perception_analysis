"""
Add Corrected Error Metrics to human_data_cleaned.csv
======================================================

Adds new error metrics computed with CORRECT catch-triggered endpoints.
The old error_from_physics and abs_error_from_physics are kept for backward
compatibility but are marked as DEPRECATED (computed with unknown endpoints).

New metrics:
- error_raw_directional: Raw numerator (unnormalized)
- error_raw_directional_zscore: Z-scored within each egress level
- error_normalized_catch: Full normalized formula with correct endpoints
- C_catch_x, D_catch_x: Catch-triggered endpoint positions #to-do fix this or get rid of this because its supposed to be b/d not c/d

Author: AM
Created: 2025-01-15
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_FILE = PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv"
BATCH_FILE = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"

print("=" * 80)
print("ADDING CORRECTED ERROR METRICS")
print("=" * 80)

print("\nLoading data...")
df = pd.read_csv(DATA_FILE)
batch = np.load(BATCH_FILE, allow_pickle=True)

print(f"  Loaded {len(df)} trials from {df['participant'].nunique()} participants")
print(f"  Loaded {len(batch)} paths from batch_data")

# STEP 1: Add catch endpoint columns
print("\n" + "=" * 80)
print("STEP 1: Adding catch endpoint columns")
print("=" * 80)


def get_catch_endpoint(path_num, endpoint_key):
    """Get catch endpoint position for a path number."""
    if pd.isna(path_num):
        return np.nan
    path_num = int(path_num)
    if path_num < 0 or path_num >= len(batch):
        return np.nan
    return batch[path_num][endpoint_key][0]  # x-coordinate


df["B_catch_x"] = df["path_number"].apply(
    lambda x: get_catch_endpoint(x, "B_catch_pos")
)
df["D_catch_x"] = df["path_number"].apply(
    lambda x: get_catch_endpoint(x, "D_catch_pos")
)

n_valid = df["B_catch_x"].notna().sum()
print(f"  Added B_catch_x (Ball B violating): {n_valid} valid values")
n_valid = df["D_catch_x"].notna().sum()
print(f"  Added D_catch_x (Ball B aligned): {n_valid} valid values")

# STEP 2: Compute error_raw_directional (unnormalized)
print("\n" + "=" * 80)
print("STEP 2: Computing error_raw_directional")
print("=" * 80)

# Check if already computed (avoid recomputing on re-runs)
if (
    "error_raw_directional" in df.columns
    and df["error_raw_directional"].notna().sum() > 0
):
    print("  error_raw_directional already exists, skipping computation")
else:
    # Formula: (mouse.x - B_catch_x) * sign(D_catch_x - B_catch_x)
    # B_catch_x = Ball B violating (manipulated physics)
    # D_catch_x = Ball B aligned (natural physics)
    # Positive = toward aligned direction
    # Negative = toward violating direction
    #
    # NOTE: mouse.x must be a scalar (final click position), not trajectory array.
    # If mouse.x contains trajectory strings, this will fail.
    # Use a column like 'mouse_x_final' or parse the trajectory string.
    direction = np.sign(df["D_catch_x"] - df["B_catch_x"])
    df["error_raw_directional"] = (df["mouse.x"] - df["B_catch_x"]) * direction

n_valid = df["error_raw_directional"].notna().sum()
print(f"  Computed error_raw_directional: {n_valid} valid values")
print(f"  Mean: {df['error_raw_directional'].mean():.6f}")
print(f"  SD: {df['error_raw_directional'].std():.6f}")
print(
    f"  Range: [{df['error_raw_directional'].min():.6f}, {df['error_raw_directional'].max():.6f}]"
)

# STEP 3: Compute error_raw_directional_zscore (within egress level)
print("\n" + "=" * 80)
print("STEP 3: Computing error_raw_directional_zscore (within egress level)")
print("=" * 80)

# Check if already computed
if (
    "error_raw_directional_zscore" in df.columns
    and df["error_raw_directional_zscore"].notna().sum() > 0
):
    print("  error_raw_directional_zscore already exists, skipping computation")
else:

    def zscore_within_group(group):
        """Z-score within each egress level."""
        return stats.zscore(group, nan_policy="omit")

    # Only compute for trials with valid egress values
    df["error_raw_directional_zscore"] = np.nan

    # Group by egress and compute z-scores
    for egress_val in df["egress"].dropna().unique():
        mask = df["egress"] == egress_val
        valid_mask = mask & df["error_raw_directional"].notna()
        if valid_mask.sum() > 1:
            z_scores = stats.zscore(df.loc[valid_mask, "error_raw_directional"])
            df.loc[valid_mask, "error_raw_directional_zscore"] = z_scores

n_valid = df["error_raw_directional_zscore"].notna().sum()
print(f"  Computed error_raw_directional_zscore: {n_valid} valid values")

# Report by egress level
print("\n  Z-score stats by egress level:")
for egress_val in sorted(df["egress"].dropna().unique()):
    mask = df["egress"] == egress_val
    z_vals = df.loc[mask, "error_raw_directional_zscore"].dropna()
    if len(z_vals) > 0:
        print(
            f"    Egress {egress_val:6.1f}: n={len(z_vals):4d}, mean={z_vals.mean():.4f}, sd={z_vals.std():.4f}"
        )

# STEP 3b: Compute error_raw_directional_zscore_participant (within participant)
print("\n" + "=" * 80)
print(
    "STEP 3b: Computing error_raw_directional_zscore_participant (within participant)"
)
print("=" * 80)

# Z-score within each participant
# This controls for individual differences in baseline accuracy and response variability
df["error_raw_directional_zscore_participant"] = df.groupby("participant")[
    "error_raw_directional"
].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.nan)

n_valid = df["error_raw_directional_zscore_participant"].notna().sum()
print(f"  Computed error_raw_directional_zscore_participant: {n_valid} valid values")

# Report by participant (sample)
print("\n  Z-score stats by participant (first 5):")
for i, pid in enumerate(df["participant"].unique()[:5]):
    mask = df["participant"] == pid
    z_vals = df.loc[mask, "error_raw_directional_zscore_participant"].dropna()
    if len(z_vals) > 0:
        print(
            f"    {pid}: n={len(z_vals):4d}, mean={z_vals.mean():.4f}, sd={z_vals.std():.4f}"
        )

# Also add absolute version
df["abs_error_raw_directional_zscore_participant"] = np.abs(
    df["error_raw_directional_zscore_participant"]
)
print("  Added abs_error_raw_directional_zscore_participant")

# STEP 4: Compute error_normalized_catch (full normalized formula)
print("\n" + "=" * 80)
print("STEP 4: Computing error_normalized_catch")
print("=" * 80)

# Formula: error_raw_directional / |B_catch_x - D_catch_x|
# B_catch_x = violating (manipulated physics), D_catch_x = aligned (natural physics)
# Note: C is a different ball (ball A), so we use B-D separation for the target ball
separation = np.abs(df["B_catch_x"] - df["D_catch_x"])

# Avoid division by zero (use small threshold)
epsilon = 0.01
separation_safe = np.where(separation < epsilon, epsilon, separation)

df["error_normalized_catch"] = df["error_raw_directional"] / separation_safe

n_valid = df["error_normalized_catch"].notna().sum()
print(f"  Computed error_normalized_catch: {n_valid} valid values")
print(f"  Mean: {df['error_normalized_catch'].mean():.6f}")
print(f"  SD: {df['error_normalized_catch'].std():.6f}")
print(
    f"  Range: [{df['error_normalized_catch'].min():.6f}, {df['error_normalized_catch'].max():.6f}]"
)

# Compare to old error_from_physics
if "error_from_physics" in df.columns:
    valid_both = df["error_normalized_catch"].notna() & df["error_from_physics"].notna()
    correlation = (
        df.loc[valid_both, ["error_normalized_catch", "error_from_physics"]]
        .corr()
        .iloc[0, 1]
    )
    print(f"\n  Correlation with old error_from_physics: {correlation:.6f}")

# STEP 5: Also add absolute versions
print("\n" + "=" * 80)
print("STEP 5: Adding absolute value versions")
print("=" * 80)

df["abs_error_raw_directional"] = np.abs(df["error_raw_directional"])
df["abs_error_normalized_catch"] = np.abs(df["error_normalized_catch"])

print("  Added abs_error_raw_directional")
print("  Added abs_error_normalized_catch")

# STEP 6: Save updated dataframe
print("\n" + "=" * 80)
print("STEP 6: Saving updated dataframe")
print("=" * 80)

# Save
df.to_csv(DATA_FILE, index=False)
print(f"  Saved to: {DATA_FILE}")

# Report final column list
print(f"\nFinal dataframe shape: {df.shape}")
print("\nNew columns added:")
new_cols = [
    "B_catch_x",
    "D_catch_x",
    "error_raw_directional",
    "error_raw_directional_zscore",
    "error_raw_directional_zscore_participant",
    "abs_error_raw_directional_zscore_participant",
    "error_normalized_catch",
    "abs_error_raw_directional",
    "abs_error_normalized_catch",
]
for col in new_cols:
    if col in df.columns:
        print(f"  - {col}")

print("\nDEPRECATED columns (kept for backward compatibility):")
deprecated = ["error_from_physics", "abs_error_from_physics"]
for col in deprecated:
    if col in df.columns:
        print(f"  - {col} [DEPRECATED - computed with unknown endpoints]")

print("\n" + "=" * 80)
print("COMPLETED - Updated human_data_cleaned.csv with corrected error metrics")
print("=" * 80)
