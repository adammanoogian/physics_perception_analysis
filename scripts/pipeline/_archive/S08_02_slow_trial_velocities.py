"""
Slow Trial Velocity Trajectories
=================================

Creates velocity trajectory plots for slow trials (path_numbers 74-80).
Shows velocity over time with separate lines for each participant, grouped by condition.

Author: AM
Created: 2025-01-13
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


from analysis_utils import SLOW_TRIAL_PATH_NUMBERS

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures" / "v5" / "slow_trials"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_slow_trial_mouse_data():
    """Load mouse tracking data for slow trials from raw data."""
    print("=" * 80)
    print("LOADING SLOW TRIAL MOUSE DATA")
    print("=" * 80)

    # Load raw human data (has full mouse trajectories)
    raw_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_raw.csv"
    df_raw = pd.read_csv(raw_data_path)

    # Load cleaned data to get path_number and subcondition mapping
    clean_data_path = PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv"
    df_clean = pd.read_csv(clean_data_path)
    df_clean_slow = df_clean[df_clean["path_number"].isin(SLOW_TRIAL_PATH_NUMBERS)][
        ["participant", "PhysicsBlock.thisTrialN", "path_number", "subcondition"]
    ].copy()

    # Merge to get path_number and subcondition info
    # Note: Both dataframes have path_number, so use suffixes to distinguish
    df_raw_merged = df_raw.merge(
        df_clean_slow,
        on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
        suffixes=("_raw", "_clean"),
    )

    # Use the cleaned path_number (it has the correct mapping)
    df_raw_merged["path_number"] = df_raw_merged["path_number_clean"]

    print(f"Found {len(df_raw_merged)} slow trial rows")
    print(f"Participants: {df_raw_merged['participant'].nunique()}")

    # Parse mouse data from string columns
    mouse_rows = []
    for idx, row in df_raw_merged.iterrows():
        participant = row["participant"]
        trial_num = row["PhysicsBlock.thisTrialN"]
        path_number = row["path_number"]
        subcondition = row["subcondition"]

        # Parse mouse vectors (they're stored as string representations of lists)
        if pd.notna(row["mouse.x"]) and isinstance(row["mouse.x"], str):
            try:
                mouse_x = eval(row["mouse.x"])
                mouse_y = eval(row["mouse.y"])
                mouse_time = eval(row["mouse.time"])

                # Create a row for each timepoint
                for i, (x, y, t) in enumerate(zip(mouse_x, mouse_y, mouse_time)):
                    mouse_rows.append(
                        {
                            "participant": participant,
                            "trial_num": trial_num,
                            "path_number": path_number,
                            "subcondition": subcondition,
                            "timepoint": i,
                            "time": t,
                            "x": x,
                            "y": y,
                        }
                    )
            except (ValueError, SyntaxError):
                print(
                    f"  Warning: Could not parse mouse data for participant {participant}, trial {trial_num}"
                )
                continue

    df_mouse = pd.DataFrame(mouse_rows)
    print(
        f"\nParsed {len(df_mouse)} mouse tracking points across {len(df_raw_merged)} trials"
    )
    print(f"Mean points per trial: {len(df_mouse) / len(df_raw_merged):.1f}")

    return df_mouse, df_raw_merged


def compute_velocity(df_mouse):
    """Compute velocity from mouse position data."""
    print("\n" + "=" * 80)
    print("COMPUTING VELOCITY")
    print("=" * 80)

    # Sort by participant, path_number, and timepoint
    df_mouse = df_mouse.sort_values(
        ["participant", "path_number", "timepoint"]
    ).reset_index(drop=True)

    # Compute displacement and velocity per trial
    velocities = []

    for (participant, path_number), group in df_mouse.groupby(
        ["participant", "path_number"]
    ):
        group = group.sort_values("timepoint").reset_index(drop=True)

        # Compute displacement
        dx = group["x"].diff()
        dy = group["y"].diff()
        dt = group["time"].diff()

        # Compute velocity magnitude
        velocity = np.sqrt(dx**2 + dy**2) / dt

        # Store with trial info
        for idx, vel in enumerate(velocity):
            velocities.append(
                {
                    "participant": participant,
                    "path_number": path_number,
                    "timepoint": idx,
                    "time": group.loc[idx, "time"],
                    "velocity": vel,
                    "subcondition": group.loc[idx, "subcondition"],
                }
            )

    df_velocity = pd.DataFrame(velocities)

    # Remove NaN velocities (first timepoint of each trial)
    df_velocity = df_velocity.dropna(subset=["velocity"])

    print(f"Computed velocity for {len(df_velocity)} timepoints")
    print(
        f"Velocity range: {df_velocity['velocity'].min():.3f} to {df_velocity['velocity'].max():.3f}"
    )
    print(f"Mean velocity: {df_velocity['velocity'].mean():.3f}")

    return df_velocity


def plot_velocity_by_condition(df_velocity, output_dir):
    """Create velocity trajectory plots grouped by condition."""
    print("\n" + "=" * 80)
    print("GENERATING VELOCITY TRAJECTORY PLOTS")
    print("=" * 80)

    # Get unique conditions
    conditions = df_velocity["subcondition"].dropna().unique()
    print(f"Conditions found: {sorted(conditions)}")

    # Create a plot for each condition
    for condition in sorted(conditions):
        df_cond = df_velocity[df_velocity["subcondition"] == condition].copy()

        if len(df_cond) == 0:
            continue

        print(f"\nPlotting condition: {condition}")
        print(f"  Participants: {df_cond['participant'].nunique()}")
        print(f"  Trials: {df_cond['path_number'].nunique()}")

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot each participant's trajectory with a different color
        participants = df_cond["participant"].unique()
        colors = sns.color_palette("husl", n_colors=len(participants))

        for i, participant in enumerate(participants):
            df_p = df_cond[df_cond["participant"] == participant]

            # Plot each trial for this participant
            for path_num in df_p["path_number"].unique():
                df_trial = df_p[df_p["path_number"] == path_num].sort_values(
                    "timepoint"
                )

                ax.plot(
                    df_trial["timepoint"],
                    df_trial["velocity"],
                    color=colors[i],
                    alpha=0.6,
                    linewidth=1.5,
                    label=participant
                    if path_num == df_p["path_number"].iloc[0]
                    else "",
                )

        # Format plot
        ax.set_xlabel("Timepoint", fontsize=12, fontweight="bold")
        ax.set_ylabel("Velocity (pixels/s)", fontsize=12, fontweight="bold")
        ax.set_title(
            f"Mouse Velocity Trajectories - Slow Trials\nCondition: {condition.capitalize()}",
            fontsize=14,
            fontweight="bold",
        )
        ax.grid(axis="both", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Add legend (limited to avoid clutter)
        handles, labels = ax.get_legend_handles_labels()
        if len(handles) > 10:
            ax.legend(
                handles[:10],
                labels[:10],
                title="Participants (first 10)",
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
                fontsize=8,
            )
        else:
            ax.legend(
                title="Participants",
                bbox_to_anchor=(1.05, 1),
                loc="upper left",
                fontsize=8,
            )

        plt.tight_layout()

        # Save
        output_path = output_dir / f"slow_trials_velocity_trajectories_{condition}.png"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {output_path}")
        plt.close()


def plot_velocity_all_conditions(df_velocity, output_dir):
    """Create a combined plot with all conditions in subplots."""
    print("\n" + "=" * 80)
    print("GENERATING COMBINED VELOCITY PLOT")
    print("=" * 80)

    conditions = sorted(df_velocity["subcondition"].dropna().unique())
    n_conditions = len(conditions)

    # Create subplots
    fig, axes = plt.subplots(
        1, n_conditions, figsize=(6 * n_conditions, 5), sharey=True
    )

    # Handle single condition case
    if n_conditions == 1:
        axes = [axes]

    for ax, condition in zip(axes, conditions):
        df_cond = df_velocity[df_velocity["subcondition"] == condition].copy()

        # Plot each participant's trajectory
        participants = df_cond["participant"].unique()

        for participant in participants:
            df_p = df_cond[df_cond["participant"] == participant]

            # Plot each trial
            for path_num in df_p["path_number"].unique():
                df_trial = df_p[df_p["path_number"] == path_num].sort_values(
                    "timepoint"
                )
                ax.plot(
                    df_trial["timepoint"],
                    df_trial["velocity"],
                    alpha=0.4,
                    linewidth=1,
                    color="steelblue",
                )

        # Overlay mean trajectory
        mean_velocity = df_cond.groupby("timepoint")["velocity"].mean()
        ax.plot(
            mean_velocity.index,
            mean_velocity.values,
            color="red",
            linewidth=3,
            label="Mean",
            zorder=100,
        )

        # Format
        ax.set_xlabel("Timepoint", fontsize=11, fontweight="bold")
        if ax == axes[0]:
            ax.set_ylabel("Velocity (pixels/s)", fontsize=11, fontweight="bold")
        ax.set_title(condition.capitalize(), fontsize=12, fontweight="bold")
        ax.grid(axis="both", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Mouse Velocity Trajectories - Slow Trials (All Conditions)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    # Save
    output_path = output_dir / "slow_trials_velocity_trajectories_combined.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()


def main():
    """Main analysis pipeline for slow trial velocity trajectories."""
    print("\n" + "=" * 80)
    print("SLOW TRIAL VELOCITY TRAJECTORY ANALYSIS")
    print("=" * 80)
    print(f"Analyzing path_numbers: {SLOW_TRIAL_PATH_NUMBERS}")
    print(f"Output directory: {OUTPUT_DIR}")

    df_mouse, df_slow_human = load_slow_trial_mouse_data()

    if df_mouse is None or len(df_mouse) == 0:
        print("\n[ERROR] No mouse tracking data found!")
        print(
            "Mouse data needs to be in human_data_cleaned.csv or a separate mouse_metrics file"
        )
        return

    # Compute velocity
    df_velocity = compute_velocity(df_mouse)

    # Generate plots
    plot_velocity_by_condition(df_velocity, OUTPUT_DIR)
    plot_velocity_all_conditions(df_velocity, OUTPUT_DIR)

    print("\n" + "=" * 80)
    print("VELOCITY TRAJECTORY ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
