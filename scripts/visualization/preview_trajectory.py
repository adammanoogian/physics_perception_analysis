"""Quick script to generate a PNG preview of the trajectory image"""

from __future__ import annotations


import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# Load data
batch_data = np.load("data/task_v5/batch_data.npy", allow_pickle=True)
trial = batch_data[11]

# Get collision info
A_col = trial.get("A_col", [])
collision_idx = 27
cutoff_idx = 48
ball_radius = 0.125 / 2

# Get trajectories
ball_A = np.array(trial["C_pos"])
ball_B_physics = np.array(trial["B_pos"])
ball_B_egress = np.array(trial["D_pos"])

# Get catch indices
C_catch_idx = trial.get("C_catch_idx")
D_catch_idx = trial.get("D_catch_idx")
A_catch_idx = C_catch_idx if C_catch_idx is not None else len(ball_A) - 1
B_catch_idx = D_catch_idx if D_catch_idx is not None else len(ball_B_egress) - 1

# Extract segments
A_segment = ball_A[collision_idx : A_catch_idx + 1]
B_physics_segment = ball_B_physics[collision_idx : B_catch_idx + 1]
B_egress_segment = ball_B_egress[collision_idx : B_catch_idx + 1]

# Create plot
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

# Draw both Ball A and Ball B at collision point
collision_pos_A = ball_A[collision_idx]
collision_pos_B = ball_B_egress[collision_idx]

ball_A_at_collision = plt.Circle(
    collision_pos_A, ball_radius, color="red", alpha=0.8, zorder=10
)
ball_B_at_collision = plt.Circle(
    collision_pos_B, ball_radius, color="blue", alpha=0.8, zorder=10
)
ax.add_patch(ball_A_at_collision)
ax.add_patch(ball_B_at_collision)

# Plot Ball B trajectories with labels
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

# Draw balls at endpoints
ball_physics_circle = plt.Circle(
    B_physics_endpoint, ball_radius, color="green", alpha=0.3
)
ball_egress_circle = plt.Circle(B_egress_endpoint, ball_radius, color="blue", alpha=0.3)
ax.add_patch(ball_physics_circle)
ax.add_patch(ball_egress_circle)

# Add bracket annotation ABOVE endpoint balls
bracket_y = max(B_physics_endpoint[1], B_egress_endpoint[1]) + ball_radius + 0.02
bracket_start = [B_physics_endpoint[0], bracket_y]
bracket_end = [B_egress_endpoint[0], bracket_y]
mid_x = (B_physics_endpoint[0] + B_egress_endpoint[0]) / 2

ax.annotate(
    "",
    xy=bracket_start,
    xytext=bracket_end,
    arrowprops=dict(arrowstyle="|-|", lw=2, color="black"),
)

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

plt.tight_layout()
plt.savefig(
    "figures/project-images/trajectory_preview.png", dpi=200, bbox_inches="tight"
)
print("Preview saved!")
