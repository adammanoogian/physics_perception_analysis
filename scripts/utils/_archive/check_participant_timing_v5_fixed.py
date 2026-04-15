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

        # Get participant ID (from filename or data)
        participant_id = csv_file.stem.split("_")[0]

        # Get timing information
        # example.started: start of experiment
        # end.started: when the end screen was shown (after physics task)
        # end.stopped: when they clicked to continue from end screen
        # init_physicsBlock.started: when scales/demographics started

        example_start = df["example.started"].dropna()
        end_started = df["end.started"].dropna()
        end_stopped = df["end.stopped"].dropna()
        init_physics = df["init_physicsBlock.started"].dropna()

        if len(example_start) > 0 and len(end_started) > 0:
            # Time from start of experiment to end of physics task (in seconds)
            physics_duration = end_started.iloc[0] - example_start.iloc[0]

            # Time spent on end screen
            if len(end_stopped) > 0:
                end_screen_duration = end_stopped.iloc[0] - end_started.iloc[0]
            else:
                end_screen_duration = None

            # Time to scales
            if len(init_physics) > 0:
                time_to_scales = init_physics.iloc[0] - example_start.iloc[0]
            else:
                time_to_scales = None

            # Total time (if they reached scales)
            if len(init_physics) > 0 and len(end_stopped) > 0:
                # Some participants might have ended at end.stopped, others at init_physics
                total_time = (
                    max(end_stopped.iloc[0], init_physics.iloc[0])
                    - example_start.iloc[0]
                )
            elif len(end_stopped) > 0:
                total_time = end_stopped.iloc[0] - example_start.iloc[0]
            else:
                total_time = None

            results.append(
                {
                    "participant_id": participant_id,
                    "file": csv_file.name,
                    "physics_duration_sec": physics_duration,
                    "physics_duration_min": physics_duration / 60,
                    "end_screen_duration_sec": end_screen_duration,
                    "time_to_scales_sec": time_to_scales,
                    "time_to_scales_min": time_to_scales / 60
                    if time_to_scales
                    else None,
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
    print("PHYSICS TASK DURATION (from start of experiment to end screen):")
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
    if len(fast_completions) > 0:
        for _, row in fast_completions.iterrows():
            print(
                f"  {row['participant_id']}: {row['physics_duration_min']:.2f} min ({row['physics_duration_sec']:.0f} sec)"
            )
    else:
        print("  None")

    # Also flag extremely fast (< 5 minutes - likely incomplete/rushed)
    extremely_fast = results_df[results_df["physics_duration_min"] < 5]
    if len(extremely_fast) > 0:
        print("\nWARNING: EXTREMELY FAST completions (< 5 minutes):")
        print("-" * 80)
        for _, row in extremely_fast.iterrows():
            print(
                f"  {row['participant_id']}: {row['physics_duration_min']:.2f} min ({row['physics_duration_sec']:.0f} sec)"
            )

    # End screen duration statistics
    print("\n\nEND SCREEN DURATION (time spent on end screen before clicking):")
    print("-" * 80)
    valid_end = results_df[results_df["end_screen_duration_sec"].notna()]
    if len(valid_end) > 0:
        print(f"Mean: {valid_end['end_screen_duration_sec'].mean():.2f} seconds")
        print(f"Median: {valid_end['end_screen_duration_sec'].median():.2f} seconds")
        print(f"Min: {valid_end['end_screen_duration_sec'].min():.2f} seconds")
        print(f"Max: {valid_end['end_screen_duration_sec'].max():.2f} seconds")

        # Flag unusually fast end screen clicks (< 2 seconds - might be rushing)
        fast_end = valid_end[valid_end["end_screen_duration_sec"] < 2]
        if len(fast_end) > 0:
            print("\nParticipants clicking through end screen very quickly (< 2 sec):")
            for _, row in fast_end.iterrows():
                print(
                    f"  {row['participant_id']}: {row['end_screen_duration_sec']:.2f} sec"
                )
    else:
        print("No valid end screen duration data found")

    # Time to scales statistics
    print("\n\nTIME TO SCALES (from start to when scales began):")
    print("-" * 80)
    valid_scales = results_df[results_df["time_to_scales_min"].notna()]
    if len(valid_scales) > 0:
        print(f"Mean: {valid_scales['time_to_scales_min'].mean():.2f} minutes")
        print(f"Median: {valid_scales['time_to_scales_min'].median():.2f} minutes")
        print(f"Min: {valid_scales['time_to_scales_min'].min():.2f} minutes")
        print(f"Max: {valid_scales['time_to_scales_min'].max():.2f} minutes")
    else:
        print("No valid time to scales data found")

    # Save results to CSV
    output_file = Path(
        r"C:\Users\aman0087\Documents\Github\physics_dev\scripts\analysis\participant_timing_check.csv"
    )
    results_df.to_csv(output_file, index=False)
    print(f"\n\nDetailed results saved to: {output_file}")

    # Print full sorted list
    print("\n\nFULL LIST (sorted by physics duration):")
    print("-" * 80)
    print(
        f"{'Participant ID':<30} {'Physics (min)':>12} {'End Screen (sec)':>16} {'Total (min)':>12}"
    )
    print("-" * 80)
    sorted_df = results_df.sort_values("physics_duration_min")
    for _, row in sorted_df.iterrows():
        end_dur = (
            f"{row['end_screen_duration_sec']:.1f}"
            if pd.notna(row["end_screen_duration_sec"])
            else "N/A"
        )
        total_dur = (
            f"{row['total_time_min']:.2f}" if pd.notna(row["total_time_min"]) else "N/A"
        )
        print(
            f"{row['participant_id']:<30} {row['physics_duration_min']:>12.2f} {end_dur:>16} {total_dur:>12}"
        )

else:
    print("No valid timing data found!")
