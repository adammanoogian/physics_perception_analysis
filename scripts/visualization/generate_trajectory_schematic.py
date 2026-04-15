"""
Standalone script to generate trajectory schematic visualization for a given trial.

This script creates a publication-quality figure showing:
- Both Ball A and Ball B at collision point
- Physics-aligned and physics-violating (egress) trajectories for Ball B
- Occlusion point marker
- Error annotation with bracket
- Legend

Usage:
    python scripts/visualization/generate_trajectory_schematic.py --trial 11 --output figures/project-images/trajectory.svg

Requirements:
    - Trial must be from batch_data.npy with egress manipulation
    - Trial must have michotte_angle block type
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def generate_trajectory_schematic(trial_idx, output_path=None, data_path=None):
    """
    Generate trajectory schematic for a specific trial.

    Parameters
    ----------
    trial_idx : int
        Index of trial in batch_data to visualize
    output_path : str or Path, optional
        Where to save the output SVG (default: figures/project-images/trajectory_schematic.svg)
    data_path : str or Path, optional
        Path to batch_data.npy (default: data/task_v5/batch_data.npy)

    Returns
    -------
    dict : Trial information and generated file path
    """
    # Setup paths
    if data_path is None:
        data_path = Path("data/task_v5/batch_data.npy")
    else:
        data_path = Path(data_path)

    if output_path is None:
        output_path = Path("figures/project-images/trajectory_schematic.svg")
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading data from: {data_path}")
    batch_data = np.load(data_path, allow_pickle=True)

    if trial_idx >= len(batch_data):
        raise ValueError(
            f"Trial index {trial_idx} out of range (max: {len(batch_data) - 1})"
        )

    trial = batch_data[trial_idx]

    # Extract trial information
    pc = trial.get("physics_conditions", {})
    egress = pc.get("egress", 0.0)
    block_type = trial.get("block_type")
    occlusion_type = trial.get("occlusion_type")

    print(f"\nTrial {trial_idx} information:")
    print(f"  Block type: {block_type}")
    print(f"  Occlusion type: {occlusion_type}")
    print(f"  Egress: {egress}°")

    # Find collision frame
    A_col = trial.get("A_col", [])
    collision_idx = None
    for i, col in enumerate(A_col):
        if col == "circ":
            collision_idx = i
            break

    if collision_idx is None:
        raise ValueError(f"No collision found in trial {trial_idx}")

    cutoff_idx = trial.get("cutoff_index")
    ball_diameter = trial.get("A_diameter", 0.125)
    ball_radius = ball_diameter / 2

    print(f"  Collision frame: {collision_idx}")
    print(f"  Occlusion frame: {cutoff_idx}")

    # Get trajectories
    ball_A_traj = np.array(trial["C_pos"])  # Ball A post-collision
    ball_B_physics = np.array(trial["B_pos"])  # Ball B physics-correct
    ball_B_egress = np.array(trial["D_pos"])  # Ball B with egress

    # Get catch indices
    C_catch_idx = trial.get("C_catch_idx")
    D_catch_idx = trial.get("D_catch_idx")
    A_catch_idx = C_catch_idx if C_catch_idx is not None else len(ball_A_traj) - 1
    B_catch_idx = D_catch_idx if D_catch_idx is not None else len(ball_B_egress) - 1
    A_catch_idx = min(A_catch_idx, len(ball_A_traj) - 1)
    B_catch_idx = min(B_catch_idx, len(ball_B_egress) - 1)

    # Extract trajectory segments from collision to endpoint
    B_physics_segment = ball_B_physics[collision_idx : B_catch_idx + 1]
    B_egress_segment = ball_B_egress[collision_idx : B_catch_idx + 1]

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8))

    # Setup axis (no title)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X Position (normalized units)", fontsize=12)
    ax.set_ylabel("Y Position (normalized units)", fontsize=12)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Add catch zone
    catch_zone = patches.Rectangle(
        (-0.5, 0.3), 1.0, 0.2, linewidth=0, facecolor="red", alpha=0.1
    )
    ax.add_patch(catch_zone)

    # Draw both Ball A and Ball B at collision point
    collision_pos_A = ball_A_traj[collision_idx]
    collision_pos_B = ball_B_egress[collision_idx]

    ball_A_at_collision = plt.Circle(
        collision_pos_A, ball_radius, color="red", alpha=0.8, zorder=10
    )
    ball_B_at_collision = plt.Circle(
        collision_pos_B, ball_radius, color="blue", alpha=0.8, zorder=10
    )
    ax.add_patch(ball_A_at_collision)
    ax.add_patch(ball_B_at_collision)

    # Plot both Ball B trajectories
    ax.plot(
        B_physics_segment[:, 0],
        B_physics_segment[:, 1],
        "g--",
        linewidth=2.5,
        alpha=0.7,
        label="Ball B Physics-Aligned",
    )
    ax.plot(
        B_egress_segment[:, 0],
        B_egress_segment[:, 1],
        "b--",
        linewidth=2.5,
        alpha=0.8,
        label=f"Ball B Physics-Violating ({egress}°)",
    )

    # Mark occlusion point
    occlusion_pos = ball_B_egress[cutoff_idx]
    ax.plot(
        occlusion_pos[0],
        occlusion_pos[1],
        "kx",
        markersize=15,
        markeredgewidth=3,
        label="Occlusion Point",
        zorder=10,
    )

    # Mark endpoints
    B_physics_endpoint = B_physics_segment[-1]
    B_egress_endpoint = B_egress_segment[-1]

    ax.plot(
        B_physics_endpoint[0],
        B_physics_endpoint[1],
        "go",
        markersize=12,
        markerfacecolor="green",
        markeredgecolor="darkgreen",
        markeredgewidth=2,
        label="Physics-Aligned Endpoint",
        zorder=10,
    )
    ax.plot(
        B_egress_endpoint[0],
        B_egress_endpoint[1],
        "bo",
        markersize=12,
        markerfacecolor="blue",
        markeredgecolor="darkblue",
        markeredgewidth=2,
        label="Physics-Adjacent Endpoint",
        zorder=10,
    )

    # Draw semi-transparent balls at endpoints
    ball_physics_circle = plt.Circle(
        B_physics_endpoint, ball_radius, color="green", alpha=0.3
    )
    ball_egress_circle = plt.Circle(
        B_egress_endpoint, ball_radius, color="blue", alpha=0.3
    )
    ax.add_patch(ball_physics_circle)
    ax.add_patch(ball_egress_circle)

    # Add bracket annotation ABOVE the endpoint balls
    bracket_y = max(B_physics_endpoint[1], B_egress_endpoint[1]) + ball_radius + 0.02
    bracket_start = [B_physics_endpoint[0], bracket_y]
    bracket_end = [B_egress_endpoint[0], bracket_y]
    mid_x = (B_physics_endpoint[0] + B_egress_endpoint[0]) / 2

    # Draw bracket
    ax.annotate(
        "",
        xy=bracket_start,
        xytext=bracket_end,
        arrowprops=dict(arrowstyle="|-|", lw=2, color="black"),
    )

    # Add text label above bracket
    ax.text(
        mid_x,
        bracket_y + 0.04,
        "Error from\nIntuitive Physics Bias",
        fontsize=11,
        ha="center",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.9
        ),
    )

    # Add legend
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9)

    # Save
    plt.tight_layout()
    plt.savefig(output_path, format="svg", bbox_inches="tight")
    print(f"\nSaved: {output_path}")
    plt.close()

    return {
        "trial_idx": trial_idx,
        "egress": egress,
        "collision_frame": collision_idx,
        "occlusion_frame": cutoff_idx,
        "output_path": str(output_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate trajectory schematic visualization for a trial"
    )
    parser.add_argument(
        "--trial", type=int, required=True, help="Trial index from batch_data.npy"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output SVG file path (default: figures/project-images/trajectory_schematic.svg)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to batch_data.npy (default: data/task_v5/batch_data.npy)",
    )

    args = parser.parse_args()

    info = generate_trajectory_schematic(
        trial_idx=args.trial, output_path=args.output, data_path=args.data
    )

    print("\nGeneration complete!")
    print(f"Trial: {info['trial_idx']}")
    print(f"Egress: {info['egress']}°")
    print(f"Output: {info['output_path']}")


if __name__ == "__main__":
    main()
