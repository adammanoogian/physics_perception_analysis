"""
Extract collision timing from batch_data.npy and add to human_data_cleaned.csv

This script adds the following timing columns:
  - circ_frame: Frame when ball-ball collision occurs
  - circ_time: Time when collision occurs (seconds)
  - catch_frame: Frame when ball reaches endzone
  - catch_time: Time when ball reaches endzone (seconds)
  - cutoff_frame: Frame when occlusion starts (midpoint between circ and catch)
  - cutoff_time: Time when occlusion starts (seconds)
  - RT_from_cutoff: Reaction time from occlusion start
  - RT_from_catch: Reaction time from ball reaching endzone
"""

from __future__ import annotations

import numpy as np
import pandas as pd

print("=" * 80)
print("ADDING COLLISION TIMING DATA TO HUMAN BEHAVIORAL DATA")
print("=" * 80)

print("\nLoading data...")
df = pd.read_csv("data/human_data_cleaned.csv")
data = np.load("data/batch_data.npy", allow_pickle=True)

print(f"  Human data: {len(df)} trials from {df['participant'].nunique()} participants")
print(f"  Batch data: {len(data)} trials")

# Extract timing for each trial
print("\nExtracting collision timing from batch_data.npy...")

timing_data = []

for trial in data:
    run_idx = trial["run_index"]

    # Get collision markers for both balls
    A_col = trial["A_col"]
    B_col = trial["B_col"]

    # Find first 'circ' (ball-ball collision) - check BOTH balls
    circ_frame_A = next((i for i, col in enumerate(A_col) if col == "circ"), None)
    circ_frame_B = next((i for i, col in enumerate(B_col) if col == "circ"), None)

    # Use whichever collision frame is found (usually A_col for moving ball)
    if circ_frame_A is not None:
        circ_frame = circ_frame_A
    elif circ_frame_B is not None:
        circ_frame = circ_frame_B
    else:
        circ_frame = None

    # Find first 'catch' (ball reaches endzone)
    catch_frame = next((i for i, col in enumerate(B_col) if col == "catch"), None)

    # Calculate cutoff (occlusion start) - midpoint between collision and catch
    if circ_frame is not None and catch_frame is not None:
        cutoff_frame = (circ_frame + catch_frame) // 2
    else:
        cutoff_frame = None

    # Convert frames to time (fps = 60)
    circ_time = circ_frame / 60.0 if circ_frame is not None else np.nan
    catch_time = catch_frame / 60.0 if catch_frame is not None else np.nan
    cutoff_time = cutoff_frame / 60.0 if cutoff_frame is not None else np.nan

    timing_data.append(
        {
            "run_idx": run_idx,
            "circ_frame": circ_frame,
            "circ_time": circ_time,
            "catch_frame": catch_frame,
            "catch_time": catch_time,
            "cutoff_frame": cutoff_frame,
            "cutoff_time": cutoff_time,
        }
    )

df_timing = pd.DataFrame(timing_data)

print(f"  Extracted timing for {len(df_timing)} trials")
print("\n  Sample timing:")
print(df_timing.head().to_string(index=False))

# Repeat timing data to match number of participants
print("\nRepeating timing data for all participants...")
n_repeats = len(df) // len(df_timing)
df_timing_repeated = pd.concat([df_timing] * n_repeats, ignore_index=True)
df_timing_repeated = df_timing_repeated.iloc[: len(df)].reset_index(drop=True)

# Merge with human data
print("\nMerging timing data with human behavioral data...")

# Verify alignment
df["PhysicsBlock.thisTrialN"] = df["PhysicsBlock.thisTrialN"].astype(int)
alignment = df_timing_repeated["run_idx"] == df["PhysicsBlock.thisTrialN"]
print(f"  Alignment check: {alignment.all()}")

if not alignment.all():
    print("  [WARNING] Timing data not aligned with behavioral data!")
    print("  First misalignment:")
    first_mismatch = np.where(~alignment)[0][0]
    print(
        f"    Row {first_mismatch}: run_idx={df_timing_repeated['run_idx'].iloc[first_mismatch]}, thisTrialN={df['PhysicsBlock.thisTrialN'].iloc[first_mismatch]}"
    )

# Add timing columns
df["circ_frame"] = df_timing_repeated["circ_frame"].values
df["circ_time"] = df_timing_repeated["circ_time"].values
df["catch_frame"] = df_timing_repeated["catch_frame"].values
df["catch_time"] = df_timing_repeated["catch_time"].values
df["cutoff_frame"] = df_timing_repeated["cutoff_frame"].values
df["cutoff_time"] = df_timing_repeated["cutoff_time"].values

# Compute derived RT measures
print("\nComputing derived reaction time measures...")

# RT from occlusion start (cutoff)
df["RT_from_cutoff"] = df["mouse_physics.time"] - df["cutoff_time"]

# RT from catch (ball reaching endzone)
df["RT_from_catch"] = df["mouse_physics.time"] - df["catch_time"]

# RT from collision
df["RT_from_collision"] = df["mouse_physics.time"] - df["circ_time"]

print("  Added RT measures:")
print("    - RT_from_collision: Time from ball-ball collision to click")
print("    - RT_from_cutoff: Time from occlusion start to click")
print("    - RT_from_catch: Time from ball reaching endzone to click")

# Save updated data
print("\nSaving updated data...")
df.to_csv("data/human_data_cleaned.csv", index=False)
print("  [OK] Saved: data/human_data_cleaned.csv")
print(f"  Shape: {df.shape}")

# Summary statistics
print("\n" + "=" * 80)
print("TIMING STATISTICS:")
print("=" * 80)

print("\nCollision timing (from physics engine):")
print(
    f"  Collision frame (circ):  Mean = {df['circ_frame'].mean():.1f}, Median = {df['circ_frame'].median():.1f}"
)
print(
    f"  Collision time (sec):    Mean = {df['circ_time'].mean():.3f}, Median = {df['circ_time'].median():.3f}"
)
print(
    f"  Catch frame:             Mean = {df['catch_frame'].mean():.1f}, Median = {df['catch_frame'].median():.1f}"
)
print(
    f"  Catch time (sec):        Mean = {df['catch_time'].mean():.3f}, Median = {df['catch_time'].median():.3f}"
)
print(
    f"  Cutoff frame:            Mean = {df['cutoff_frame'].mean():.1f}, Median = {df['cutoff_frame'].median():.1f}"
)
print(
    f"  Cutoff time (sec):       Mean = {df['cutoff_time'].mean():.3f}, Median = {df['cutoff_time'].median():.3f}"
)

print("\nHuman response timing:")
print(
    f"  Mouse click (sec):       Mean = {df['mouse_physics.time'].mean():.3f}, Median = {df['mouse_physics.time'].median():.3f}"
)

print("\nDerived RT measures:")
print(
    f"  RT from collision:       Mean = {df['RT_from_collision'].mean():.3f}, Median = {df['RT_from_collision'].median():.3f}"
)
print(
    f"  RT from cutoff:          Mean = {df['RT_from_cutoff'].mean():.3f}, Median = {df['RT_from_cutoff'].median():.3f}"
)
print(
    f"  RT from catch:           Mean = {df['RT_from_catch'].mean():.3f}, Median = {df['RT_from_catch'].median():.3f}"
)

# Check if RTs make sense
print("\n" + "=" * 80)
print("VALIDATION:")
print("=" * 80)

negative_rt_cutoff = (df["RT_from_cutoff"] < 0).sum()
negative_rt_catch = (df["RT_from_catch"] < 0).sum()

print(
    f"\nNegative RT from cutoff: {negative_rt_cutoff} ({100 * negative_rt_cutoff / len(df):.1f}%)"
)
if negative_rt_cutoff > 0:
    print("  => Participants clicked BEFORE occlusion started")
    print("  => This means they clicked while still seeing the balls!")

print(
    f"\nNegative RT from catch: {negative_rt_catch} ({100 * negative_rt_catch / len(df):.1f}%)"
)
if negative_rt_catch > 0:
    print("  => Participants clicked BEFORE ball reached endzone")
    print("  => Normal - they're predicting the endpoint, not waiting for it")

print("\n" + "=" * 80)
print("COMPLETE!")
print("=" * 80)
print("\nNext steps:")
print("  1. Analyze RT by experimental conditions (egress, overlap, etc.)")
print("  2. Check if RT correlates with accuracy (error_from_physics)")
print("  3. Identify trials where participants clicked too early (before occlusion)")
print("\n" + "=" * 80)
