"""
Create task schematic images showing:
1. Ball positions at collision point
2. Ball positions right before occlusion
3. Dotted trajectories from collision to endpoint

For an egress=15 trial
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# Setup paths
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "task_v5"
OUTPUT_DIR = BASE_DIR / "figures" / "project-images"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def apply_egress_rotation(trajectory, collision_idx, egress_degrees, collision_point):
    """
    Apply egress rotation to trajectory after collision point.

    Parameters
    ----------
    trajectory : ndarray, shape (n_frames, 2)
        Original trajectory [x, y] positions
    collision_idx : int
        Frame index of collision
    egress_degrees : float
        Rotation angle in degrees
    collision_point : tuple
        (x, y) position of collision to rotate around

    Returns
    -------
    rotated_trajectory : ndarray
        Trajectory with rotation applied after collision
    """
    rotated_traj = trajectory.copy()

    # Convert degrees to radians
    theta = np.radians(egress_degrees)

    # Rotation matrix
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])

    # Apply rotation to post-collision trajectory
    cx, cy = collision_point
    for i in range(collision_idx + 1, len(rotated_traj)):
        # Translate to origin
        pos = rotated_traj[i] - np.array([cx, cy])
        # Rotate
        rotated_pos = rotation_matrix @ pos
        # Translate back
        rotated_traj[i] = rotated_pos + np.array([cx, cy])

    return rotated_traj


def setup_axis(ax, title):
    """Setup common axis properties for all plots."""
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X Position (normalized units)", fontsize=12)
    ax.set_ylabel("Y Position (normalized units)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add grid
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Add catch zone (top 20% of screen, y > 0.3)
    catch_zone = patches.Rectangle(
        (-0.5, 0.3),
        1.0,
        0.2,
        linewidth=0,
        facecolor="red",
        alpha=0.1,
        label="Catch Zone",
    )
    ax.add_patch(catch_zone)


def create_image_1_collision(
    trial, ball_A_traj, ball_B_traj, collision_idx, ball_radius
):
    """Create image showing ball positions at collision point."""
    fig, ax = plt.subplots(figsize=(8, 8))

    # Setup axis
    setup_axis(ax, "Ball Positions at Collision (Egress=15°)")

    # Get positions at collision
    ball_A_pos = ball_A_traj[collision_idx]
    ball_B_pos = ball_B_traj[collision_idx]

    # Draw balls
    ball_A_circle = plt.Circle(
        ball_A_pos, ball_radius, color="red", alpha=0.8, label="Ball A"
    )
    ball_B_circle = plt.Circle(
        ball_B_pos, ball_radius, color="blue", alpha=0.8, label="Ball B"
    )
    ax.add_patch(ball_A_circle)
    ax.add_patch(ball_B_circle)

    # Mark collision point
    ax.plot(
        ball_A_pos[0],
        ball_A_pos[1],
        "kx",
        markersize=15,
        markeredgewidth=3,
        label="Collision Point",
    )

    # Legend
    ax.legend(loc="lower left", fontsize=11, framealpha=0.9)

    # Save
    output_path = OUTPUT_DIR / "task_collision_point.svg"
    plt.tight_layout()
    plt.savefig(output_path, format="svg", bbox_inches="tight")
    print(f"[OK] Saved: {output_path}")
    plt.close()


def create_image_2_pre_occlusion(
    trial, ball_A_traj, ball_B_traj, cutoff_idx, ball_radius
):
    """Create image showing ball positions right before occlusion."""
    fig, ax = plt.subplots(figsize=(8, 8))

    # Setup axis
    setup_axis(ax, "Ball Positions Before Occlusion (Egress=15°)")

    # Get positions before occlusion
    ball_A_pos = ball_A_traj[cutoff_idx]
    ball_B_pos = ball_B_traj[cutoff_idx]

    # Draw balls
    ball_A_circle = plt.Circle(
        ball_A_pos, ball_radius, color="red", alpha=0.8, label="Ball A"
    )
    ball_B_circle = plt.Circle(
        ball_B_pos, ball_radius, color="blue", alpha=0.8, label="Ball B"
    )
    ax.add_patch(ball_A_circle)
    ax.add_patch(ball_B_circle)

    # Mark occlusion point
    ax.plot(
        ball_B_pos[0],
        ball_B_pos[1],
        "k+",
        markersize=15,
        markeredgewidth=3,
        label="Occlusion Point",
    )

    # Legend
    ax.legend(loc="lower left", fontsize=11, framealpha=0.9)

    # Save
    output_path = OUTPUT_DIR / "task_pre_occlusion.svg"
    plt.tight_layout()
    plt.savefig(output_path, format="svg", bbox_inches="tight")
    print(f"[OK] Saved: {output_path}")
    plt.close()


def create_image_3_trajectories(
    trial,
    ball_A_traj,
    ball_B_physics,
    ball_B_egress,
    collision_idx,
    cutoff_idx,
    ball_radius,
):
    """Create image showing Ball A and Ball B physics-aligned vs physics-violating trajectories."""
    fig, ax = plt.subplots(figsize=(8, 8))

    # Setup axis without title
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

    # Get catch indices
    C_catch_idx = trial.get("C_catch_idx")
    D_catch_idx = trial.get("D_catch_idx")
    A_catch_idx = C_catch_idx if C_catch_idx is not None else len(ball_A_traj) - 1
    B_catch_idx = D_catch_idx if D_catch_idx is not None else len(ball_B_egress) - 1
    A_catch_idx = min(A_catch_idx, len(ball_A_traj) - 1)
    B_catch_idx = min(B_catch_idx, len(ball_B_egress) - 1)

    # Extract trajectory segments from collision to endpoint
    A_traj_segment = ball_A_traj[collision_idx : A_catch_idx + 1]
    B_physics_segment = ball_B_physics[collision_idx : B_catch_idx + 1]
    B_egress_segment = ball_B_egress[collision_idx : B_catch_idx + 1]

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

    # Plot both Ball B trajectories as dashed lines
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
        label="Ball B Physics-Violating (15°)",
    )

    # Mark occlusion point with X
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

    # Mark endpoints with larger circles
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
    # Position bracket above the balls
    bracket_y = max(B_physics_endpoint[1], B_egress_endpoint[1]) + ball_radius + 0.02
    bracket_start = [B_physics_endpoint[0], bracket_y]
    bracket_end = [B_egress_endpoint[0], bracket_y]

    mid_x = (B_physics_endpoint[0] + B_egress_endpoint[0]) / 2

    # Draw bracket using annotate with arrows
    ax.annotate(
        "",
        xy=bracket_start,
        xytext=bracket_end,
        arrowprops=dict(arrowstyle="|-|", lw=2, color="black"),
    )

    # Add text label above the bracket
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
    output_path = OUTPUT_DIR / "task_trajectories.svg"
    plt.tight_layout()
    plt.savefig(output_path, format="svg", bbox_inches="tight")
    print(f"[OK] Saved: {output_path}")
    plt.close()


def main():
    """Main execution function."""
    print("=" * 60)
    print("Creating Task Schematic Images")
    print("=" * 60)

    # Load batch data
    batch_data_path = DATA_DIR / "batch_data.npy"
    print(f"\nLoading: {batch_data_path}")
    batch_data = np.load(batch_data_path, allow_pickle=True)
    print(f"Loaded {len(batch_data)} trials")

    # Find egress=15 trials and select one with collision closest to x=0
    egress_15_trials = []

    for idx, trial in enumerate(batch_data):
        pc = trial.get("physics_conditions", {})
        if (
            pc.get("egress") == 15.0
            and trial.get("block_type") == "michotte_angle"
            and trial.get("occlusion_type") == "standard"
        ):
            # Find collision frame
            A_col = trial.get("A_col", [])
            collision_idx = None
            for i, col in enumerate(A_col):
                if col == "circ":
                    collision_idx = i
                    break

            if collision_idx is not None:
                # Get collision position from Ball B
                B_pos = trial.get("B_pos", [])
                if len(B_pos) > collision_idx:
                    collision_x = B_pos[collision_idx][0]
                    egress_15_trials.append((idx, trial, abs(collision_x)))

    if not egress_15_trials:
        print("ERROR: No suitable trial found!")
        return

    # Sort by distance from x=0 and select the closest
    egress_15_trials.sort(key=lambda x: x[2])
    selected_idx, selected_trial, collision_x_dist = egress_15_trials[0]

    print(f"Selected trial index: {selected_idx}")
    print(f"Collision x-distance from 0: {collision_x_dist:.4f}")
    pc = selected_trial.get("physics_conditions", {})
    print(f"Trial conditions: egress={pc.get('egress')}, overlap={pc.get('overlap')}")
    print(f"Block type: {selected_trial.get('block_type')}")
    print(f"Occlusion type: {selected_trial.get('occlusion_type')}")

    # Find collision frame from collision markers
    A_col = selected_trial.get("A_col", [])
    collision_idx = None
    for i, col in enumerate(A_col):
        if col == "circ":  # Circular collision detected
            collision_idx = i
            break

    if collision_idx is None:
        print("ERROR: No collision frame found!")
        return

    cutoff_idx = selected_trial.get("cutoff_index")
    ball_diameter = selected_trial.get("A_diameter", 0.125)
    ball_radius = ball_diameter / 2

    print(f"Collision frame: {collision_idx}")
    print(f"Occlusion frame: {cutoff_idx}")
    print(f"Ball diameter: {ball_diameter}")

    # Get trajectories
    # For images 1 and 2, use the egress-modified trajectories
    ball_A_traj = np.array(selected_trial["C_pos"])  # Ball A post-collision trajectory
    ball_B_traj_egress = np.array(selected_trial["D_pos"])  # Ball B with egress=15

    # For image 3, also get the physics-aligned Ball B trajectory
    ball_B_traj_physics = np.array(selected_trial["B_pos"])  # Ball B physics-correct

    collision_point = ball_B_traj_egress[collision_idx]
    print("\nLoaded both physics-aligned and egress-modified Ball B trajectories")
    print(f"Collision point: ({collision_point[0]:.3f}, {collision_point[1]:.3f})")

    # Create the three images
    print("\n" + "-" * 60)
    print("Generating Images...")
    print("-" * 60)

    create_image_1_collision(
        selected_trial, ball_A_traj, ball_B_traj_egress, collision_idx, ball_radius
    )

    create_image_2_pre_occlusion(
        selected_trial, ball_A_traj, ball_B_traj_egress, cutoff_idx, ball_radius
    )

    create_image_3_trajectories(
        selected_trial,
        ball_A_traj,
        ball_B_traj_physics,
        ball_B_traj_egress,
        collision_idx,
        cutoff_idx,
        ball_radius,
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] All images created successfully!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
