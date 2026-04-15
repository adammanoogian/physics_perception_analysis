"""
Create egress angle schematic showing all three egress magnitudes
(+4.5°, +7.5°, +15°) from the same physics-aligned baseline.

Trajectory key mapping in physicsTask:
  D_pos = physics-aligned (Ball B follows true Michotte collision physics)
  B_pos = physics-violating (Ball B rotated by egress angle from physics)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "task_v5"
OUTPUT_DIR = BASE_DIR / "figures" / "project-images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Colors for each angle
ANGLE_COLORS = {
    4.5: ("#ff9900", 0.7),  # orange
    7.5: ("#cc33cc", 0.7),  # purple
    15.0: ("#0066ff", 0.7),  # blue
}


def find_best_trial(batch_data, egress_deg):
    """Find trial with given egress, collision closest to x=0."""
    candidates = []
    for idx, trial in enumerate(batch_data):
        pc = trial.get("physics_conditions", {})
        if (
            pc.get("egress") == egress_deg
            and trial.get("block_type") == "michotte_angle"
            and trial.get("occlusion_type") == "standard"
        ):
            A_col = trial.get("A_col", [])
            collision_idx = None
            for i, col in enumerate(A_col):
                if col == "circ":
                    collision_idx = i
                    break
            if collision_idx is not None:
                B_pos = trial.get("B_pos", [])
                if len(B_pos) > collision_idx:
                    collision_x = B_pos[collision_idx][0]
                    candidates.append((idx, trial, abs(collision_x), collision_idx))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[2])
    return candidates[0]


def _draw_curly_brace(ax, x_left, x_right, y, height=0.04, color="black", lw=2):
    """Draw a horizontal curly brace } from x_left to x_right at height y.

    Uses a proper curly-brace shape with tip pointing upward at the midpoint.
    """
    n = 200
    width = x_right - x_left
    # Build brace in normalized [0,1] then scale
    t = np.linspace(0, 1, n)
    x_pts = x_left + t * width

    # Curly brace: two S-curves meeting at a peak in the middle
    y_pts = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti <= 0.25:
            # First quarter: curve from 0 up to ~half height
            s = ti / 0.25
            y_pts[i] = height * 0.5 * (1 - np.cos(s * np.pi / 2))
        elif ti <= 0.5:
            # Second quarter: curve from half height up to full (the tip)
            s = (ti - 0.25) / 0.25
            y_pts[i] = height * (0.5 + 0.5 * np.sin(s * np.pi / 2))
        elif ti <= 0.75:
            # Third quarter: mirror of second
            s = (ti - 0.5) / 0.25
            y_pts[i] = height * (1.0 - 0.5 * (1 - np.cos(s * np.pi / 2)))
        else:
            # Fourth quarter: mirror of first
            s = (ti - 0.75) / 0.25
            y_pts[i] = height * 0.5 * np.cos(s * np.pi / 2)

    ax.plot(x_pts, y + y_pts, color=color, linewidth=lw, solid_capstyle="round")


def main():
    print("=" * 60)
    print("Creating Multi-Angle Egress Schematic")
    print("=" * 60)

    batch_data = np.load(DATA_DIR / "batch_data.npy", allow_pickle=True)
    print(f"Loaded {len(batch_data)} trials")

    # Use the 15° trial as base
    result = find_best_trial(batch_data, 15.0)
    if result is None:
        print("ERROR: No 15° trial found")
        return

    trial_idx, trial, _, collision_idx = result
    print(f"Using trial {trial_idx} (egress=15°)")

    cutoff_idx = trial.get("cutoff_index")
    ball_diameter = trial.get("A_diameter", 0.125)
    ball_radius = ball_diameter / 2

    ball_A_traj = np.array(trial["C_pos"])

    # CORRECT mapping:
    #   D_pos = physics-aligned (true Michotte physics, Ball B follows Ball A direction)
    #   B_pos = egress-modified (Ball B rotated by egress angle from physics direction)
    physics_traj = np.array(trial["D_pos"])  # true physics
    egress_15_traj = np.array(trial["B_pos"])  # 15° egress from physics

    # Get catch indices
    C_catch_idx = trial.get("C_catch_idx")
    D_catch_idx = trial.get("D_catch_idx")
    A_catch_idx = min(
        C_catch_idx if C_catch_idx is not None else len(ball_A_traj) - 1,
        len(ball_A_traj) - 1,
    )
    B_catch_idx = min(
        D_catch_idx if D_catch_idx is not None else len(physics_traj) - 1,
        len(physics_traj) - 1,
    )

    collision_point = physics_traj[collision_idx]

    # Derive 4.5° and 7.5° by interpolating from physics (0°) toward egress (15°)
    def interpolate_trajectory(base, target, fraction):
        """Interpolate: base + fraction * (target - base)"""
        return base + fraction * (target - base)

    egress_4_5_traj = interpolate_trajectory(physics_traj, egress_15_traj, 4.5 / 15.0)
    egress_7_5_traj = interpolate_trajectory(physics_traj, egress_15_traj, 7.5 / 15.0)

    # Segments from collision to catch
    physics_seg = physics_traj[collision_idx : B_catch_idx + 1]
    seg_4_5 = egress_4_5_traj[collision_idx : B_catch_idx + 1]
    seg_7_5 = egress_7_5_traj[collision_idx : B_catch_idx + 1]
    seg_15 = egress_15_traj[collision_idx : B_catch_idx + 1]

    # Verify directions
    phys_vec = physics_seg[3] - physics_seg[0]
    eg15_vec = seg_15[3] - seg_15[0]
    phys_angle = np.degrees(np.arctan2(phys_vec[1], phys_vec[0]))
    eg15_angle = np.degrees(np.arctan2(eg15_vec[1], eg15_vec[0]))
    print(f"Physics-aligned exit angle: {phys_angle:.1f}°")
    print(f"Egress 15° exit angle: {eg15_angle:.1f}°")
    print(f"Difference: {eg15_angle - phys_angle:.1f}°")

    # --- Create figure ---
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.65)
    ax.set_aspect("equal")
    ax.set_xlabel("X Position (normalized units)", fontsize=12)
    ax.set_ylabel("Y Position (normalized units)", fontsize=12)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Catch zone
    catch_zone = patches.Rectangle(
        (-0.5, 0.3), 1.0, 0.2, linewidth=0, facecolor="red", alpha=0.1
    )
    ax.add_patch(catch_zone)

    # Ball A at collision
    collision_pos_A = ball_A_traj[collision_idx]
    ax.add_patch(
        plt.Circle(collision_pos_A, ball_radius, color="red", alpha=0.8, zorder=10)
    )

    # Ball B at collision
    ax.add_patch(
        plt.Circle(collision_point, ball_radius, color="blue", alpha=0.8, zorder=10)
    )

    # Physics-aligned trajectory (green dashed) - from D_pos
    ax.plot(
        physics_seg[:, 0],
        physics_seg[:, 1],
        "--",
        color="green",
        linewidth=2.5,
        alpha=0.7,
        label="Physics-Aligned (0°)",
    )

    # Physics-aligned endpoint
    ep_phys = physics_seg[-1]
    ax.plot(
        ep_phys[0],
        ep_phys[1],
        "o",
        color="green",
        markersize=10,
        markeredgecolor="darkgreen",
        markeredgewidth=2,
        zorder=10,
    )
    ax.add_patch(plt.Circle(ep_phys, ball_radius, color="green", alpha=0.25))

    # Egress trajectories (interpolated from physics toward B_pos)
    for angle, seg, label_suffix in [
        (4.5, seg_4_5, "+4.5°"),
        (7.5, seg_7_5, "+7.5°"),
        (15.0, seg_15, "+15°"),
    ]:
        color, alpha = ANGLE_COLORS[angle]
        ax.plot(
            seg[:, 0],
            seg[:, 1],
            "--",
            color=color,
            linewidth=2.5,
            alpha=alpha,
            label=f"Egress {label_suffix}",
        )
        ep = seg[-1]
        ax.plot(
            ep[0],
            ep[1],
            "o",
            color=color,
            markersize=10,
            markeredgecolor=color,
            markeredgewidth=2,
            zorder=10,
        )
        ax.add_patch(plt.Circle(ep, ball_radius, color=color, alpha=0.2))

    # Occlusion zone - horizontal line across the approximate occlusion y
    occlusion_y = egress_15_traj[cutoff_idx][1]
    ax.axhline(
        y=occlusion_y, color="black", linewidth=1.5, linestyle="-", alpha=0.6, zorder=5
    )
    ax.text(
        0.48,
        occlusion_y + 0.015,
        "Occlusion",
        fontsize=10,
        ha="right",
        va="bottom",
        color="black",
        alpha=0.7,
        bbox=dict(
            boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8
        ),
    )

    # Angle labels - stagger along trajectories at different positions
    label_positions = {
        4.5: {"frac": 0.55, "offset": (15, -8)},
        7.5: {"frac": 0.40, "offset": (15, -8)},
        15.0: {"frac": 0.30, "offset": (15, -8)},
    }
    for angle_deg, seg in [(4.5, seg_4_5), (7.5, seg_7_5), (15.0, seg_15)]:
        color, _ = ANGLE_COLORS[angle_deg]
        cfg = label_positions[angle_deg]
        idx = max(1, int(len(seg) * cfg["frac"]))
        pt = seg[idx]
        ax.annotate(
            f"{angle_deg}°",
            xy=pt,
            fontsize=11,
            color=color,
            fontweight="bold",
            ha="center",
            va="center",
            xytext=cfg["offset"],
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color=color, alpha=0.5, lw=1),
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                edgecolor=color,
                alpha=0.9,
                linewidth=1.5,
            ),
        )

    # Curly brace between physics-aligned and 15° endpoints
    ep_15 = seg_15[-1]
    _draw_curly_brace(
        ax, ep_15[0], ep_phys[0], max(ep_phys[1], ep_15[1]) + ball_radius + 0.02
    )
    mid_x = (ep_phys[0] + ep_15[0]) / 2
    brace_y = max(ep_phys[1], ep_15[1]) + ball_radius + 0.06
    ax.text(
        mid_x,
        brace_y,
        "Error from\nIntuitive Physics Bias",
        fontsize=11,
        ha="center",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.5", facecolor="white", edgecolor="black", alpha=0.9
        ),
    )

    ax.legend(loc="lower left", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "egress_angles_all.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")

    out_svg = OUTPUT_DIR / "egress_angles_all.svg"
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    print(f"Saved: {out_svg}")
    plt.close()


if __name__ == "__main__":
    main()
