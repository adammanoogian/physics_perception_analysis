"""
Check participant completion times for data quality issues
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Data directory
data_dir = Path(r"C:\Users\aman0087\Documents\Github\physics_v4\data")

# Get all CSV files
csv_files = list(data_dir.glob("*.csv"))

print(f"Found {len(csv_files)} CSV files")
print("=" * 80)

# Store results
results = []

for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)

        # Check if required columns exist
        if "init_physicsBlock.started" not in df.columns:
            continue

        # Get participant ID (from filename or data)
        participant_id = csv_file.stem.split("_")[0]

        # Get timing information
        # init_physicsBlock.started: when they started scales
        # end.started: start of end screen (after physics task)
        # end.stopped: when they clicked out

        init_physics_times = df["init_physicsBlock.started"].dropna()
        end_started_times = df["end.started"].dropna()
        end_stopped_times = df["end.stopped"].dropna()

        if len(init_physics_times) > 0 and len(end_started_times) > 0:
            # Time from start of scales to end of physics task (in seconds)
            physics_duration = end_started_times.iloc[0] - init_physics_times.iloc[0]

            # Time to click out of task
            if len(end_stopped_times) > 0:
                exit_duration = end_stopped_times.iloc[0] - end_started_times.iloc[0]
            else:
                exit_duration = None

            # Total time
            if exit_duration is not None:
                total_time = end_stopped_times.iloc[0] - init_physics_times.iloc[0]
            else:
                total_time = None

            results.append(
                {
                    "participant_id": participant_id,
                    "file": csv_file.name,
                    "physics_duration_sec": physics_duration,
                    "physics_duration_min": physics_duration / 60,
                    "exit_duration_sec": exit_duration,
                    "total_time_sec": total_time,
                    "total_time_min": total_time / 60 if total_time else None,
                }
            )

    except Exception as e:
        print(f"Error processing {csv_file.name}: {e}")

# Create DataFrame from results
results_df = pd.DataFrame(results)

if len(results_df) > 0:
    print(f"\nProcessed {len(results_df)} participants with valid timing data\n")

    # Statistics
    print("PHYSICS TASK DURATION (from init_physicsBlock to end.started):")
    print("-" * 80)
    print(f"Mean: {results_df['physics_duration_min'].mean():.2f} minutes")
    print(f"Median: {results_df['physics_duration_min'].median():.2f} minutes")
    print(f"Std: {results_df['physics_duration_min'].std():.2f} minutes")
    print(f"Min: {results_df['physics_duration_min'].min():.2f} minutes")
    print(f"Max: {results_df['physics_duration_min'].max():.2f} minutes")
    print(
        f"Q1 (25th percentile): {results_df['physics_duration_min'].quantile(0.25):.2f} minutes"
    )
    print(
        f"Q3 (75th percentile): {results_df['physics_duration_min'].quantile(0.75):.2f} minutes"
    )

    # Flag unusually fast completions (< 10th percentile)
    fast_threshold = results_df["physics_duration_min"].quantile(0.10)
    print(f"\n10th percentile threshold: {fast_threshold:.2f} minutes")

    fast_completions = results_df[results_df["physics_duration_min"] < fast_threshold]
    print("\nParticipants completing unusually fast (< 10th percentile):")
    print("-" * 80)
    for _, row in fast_completions.iterrows():
        print(
            f"  {row['participant_id']}: {row['physics_duration_min']:.2f} min ({row['physics_duration_sec']:.0f} sec)"
        )

    # Also flag extremely fast (< 5 minutes)
    extremely_fast = results_df[results_df["physics_duration_min"] < 5]
    if len(extremely_fast) > 0:
        print("\nWARNING: EXTREMELY FAST completions (< 5 minutes):")
        print("-" * 80)
        for _, row in extremely_fast.iterrows():
            print(
                f"  {row['participant_id']}: {row['physics_duration_min']:.2f} min ({row['physics_duration_sec']:.0f} sec)"
            )

    # Exit duration statistics
    print("\n\nEXIT DURATION (time to click out from end screen):")
    print("-" * 80)
    valid_exit = results_df[results_df["exit_duration_sec"].notna()]
    if len(valid_exit) > 0:
        print(f"Mean: {valid_exit['exit_duration_sec'].mean():.2f} seconds")
        print(f"Median: {valid_exit['exit_duration_sec'].median():.2f} seconds")
        print(f"Min: {valid_exit['exit_duration_sec'].min():.2f} seconds")
        print(f"Max: {valid_exit['exit_duration_sec'].max():.2f} seconds")
    else:
        print("No valid exit duration data found")

    # Save results to CSV
    output_file = Path(
        r"C:\Users\aman0087\Documents\Github\physics_dev\scripts\analysis\participant_timing_check.csv"
    )
    results_df.to_csv(output_file, index=False)
    print(f"\n\nDetailed results saved to: {output_file}")

    # Print full sorted list
    print("\n\nFULL LIST (sorted by physics duration):")
    print("-" * 80)
    sorted_df = results_df.sort_values("physics_duration_min")
    for _, row in sorted_df.iterrows():
        print(f"{row['participant_id']:<30} {row['physics_duration_min']:>8.2f} min")

else:
    print("No valid timing data found!")
