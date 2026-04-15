"""
V4 Participant Completion and Timing Analysis
==============================================

Analyzes which participants completed the v4 task and their average completion times.

Outputs:
- List of participants who completed the task
- List of participants who did not complete the task
- Average time per participant (in minutes)
- Detailed completion statistics

Author: AM
Created: 2025-01-06
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent

# V4 data paths
RAW_DATA_DIR = Path(r"C:\Users\aman0087\Documents\Github\physics_v4\data")

# Expected number of trials in v4
EXPECTED_TRIALS = 68  # Based on trial_metadata.csv


def analyze_participant_completion():
    """
    Analyze participant completion status and timing for v4 data.
    """
    print("=" * 80)
    print("V4 PARTICIPANT COMPLETION AND TIMING ANALYSIS")
    print("=" * 80)
    print()

    # Get all CSV files
    csv_files = list(RAW_DATA_DIR.glob("*.csv"))
    csv_files = [f for f in csv_files if f.stat().st_size > 0]  # Skip empty files

    print(f"Found {len(csv_files)} non-empty CSV files")
    print()

    # Storage for results
    completion_data = []

    for csv_file in csv_files:
        filename = csv_file.name

        # Extract participant ID
        if filename.startswith("PARTICIPANT"):
            participant_id = "PARTICIPANT"
        else:
            participant_id = filename.split("_")[0]

        try:
            # Read CSV
            df = pd.read_csv(csv_file, encoding="utf-8-sig")

            # Filter to behavioral trial rows (has PhysicsBlock data)
            df_trials = df[df["PhysicsBlock.thisTrialN"].notna()].copy()

            if len(df_trials) == 0:
                print(f"  {participant_id}: No trial data found")
                completion_data.append(
                    {
                        "participant_id": participant_id,
                        "completed": False,
                        "n_trials": 0,
                        "completion_rate": 0.0,
                        "avg_time_minutes": np.nan,
                        "total_time_minutes": np.nan,
                        "filename": filename,
                    }
                )
                continue

            n_trials = len(df_trials)

            # Check if task was completed
            completed = n_trials >= EXPECTED_TRIALS
            completion_rate = (n_trials / EXPECTED_TRIALS) * 100

            # Calculate timing
            # Extract start and stop times
            start_times = df_trials["trial.started"].dropna()
            stop_times = df_trials["trial.stopped"].dropna()

            if len(start_times) > 0 and len(stop_times) > 0:
                # First trial start time
                first_start = start_times.iloc[0]
                # Last trial stop time
                last_stop = stop_times.iloc[-1]

                # Total time in minutes
                total_time_minutes = (last_stop - first_start) / 60.0

                # Average time per trial in minutes
                avg_time_minutes = total_time_minutes / n_trials
            else:
                total_time_minutes = np.nan
                avg_time_minutes = np.nan

            completion_data.append(
                {
                    "participant_id": participant_id,
                    "completed": completed,
                    "n_trials": n_trials,
                    "completion_rate": completion_rate,
                    "avg_time_minutes": avg_time_minutes,
                    "total_time_minutes": total_time_minutes,
                    "filename": filename,
                }
            )

        except Exception as e:
            print(f"  Error processing {filename}: {e}")
            completion_data.append(
                {
                    "participant_id": participant_id,
                    "completed": False,
                    "n_trials": 0,
                    "completion_rate": 0.0,
                    "avg_time_minutes": np.nan,
                    "total_time_minutes": np.nan,
                    "filename": filename,
                }
            )

    # Create DataFrame
    df_completion = pd.DataFrame(completion_data)

    # Sort by completion status and participant ID
    df_completion = df_completion.sort_values(
        ["completed", "participant_id"], ascending=[False, True]
    )


    print("\n" + "=" * 80)
    print("COMPLETION SUMMARY")
    print("=" * 80)
    print()

    completed = df_completion[df_completion["completed"] == True]
    incomplete = df_completion[df_completion["completed"] == False]

    print(f"Total participants: {len(df_completion)}")
    print(f"Completed task: {len(completed)}")
    print(f"Did not complete: {len(incomplete)}")
    print()


    if len(completed) > 0:
        print("=" * 80)
        print("COMPLETED PARTICIPANTS")
        print("=" * 80)
        print()

        for _, row in completed.iterrows():
            print(f"  {row['participant_id']}")
            print(
                f"    Trials: {row['n_trials']}/{EXPECTED_TRIALS} ({row['completion_rate']:.1f}%)"
            )
            if pd.notna(row["total_time_minutes"]):
                print(f"    Total time: {row['total_time_minutes']:.2f} minutes")
                print(
                    f"    Average time per trial: {row['avg_time_minutes'] * 60:.1f} seconds"
                )
            print()

        # Overall statistics for completed participants
        print("  Overall statistics (completed participants only):")
        if completed["total_time_minutes"].notna().any():
            print(
                f"    Mean total time: {completed['total_time_minutes'].mean():.2f} minutes"
            )
            print(
                f"    Median total time: {completed['total_time_minutes'].median():.2f} minutes"
            )
            print(
                f"    Mean time per trial: {(completed['avg_time_minutes'] * 60).mean():.1f} seconds"
            )
            print(
                f"    Median time per trial: {(completed['avg_time_minutes'] * 60).median():.1f} seconds"
            )
        print()


    if len(incomplete) > 0:
        print("=" * 80)
        print("INCOMPLETE PARTICIPANTS")
        print("=" * 80)
        print()

        for _, row in incomplete.iterrows():
            print(f"  {row['participant_id']}")
            print(
                f"    Trials: {row['n_trials']}/{EXPECTED_TRIALS} ({row['completion_rate']:.1f}%)"
            )
            if pd.notna(row["total_time_minutes"]):
                print(
                    f"    Time before stopping: {row['total_time_minutes']:.2f} minutes"
                )
            print()


    output_path = PROJECT_ROOT / "data/human_v4/participant_completion_analysis.csv"
    df_completion.to_csv(output_path, index=False)
    print("=" * 80)
    print(f"Saved detailed results to: {output_path}")
    print("=" * 80)
    print()

    return df_completion


if __name__ == "__main__":
    df_completion = analyze_participant_completion()
