#!/usr/bin/env python3
"""
Visualize what the trajectory metrics actually measure.
Shows the difference between position angle and velocity direction.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Create example trajectories
def create_example_trajectories():
    """Create simple example trajectories to demonstrate metrics."""

    # Example 1: Straight line motion
    t = np.linspace(0, 10, 50)
    straight_x = t * 0.05
    straight_y = t * 0.05
    straight_pos = np.column_stack([straight_x, straight_y])

    # Example 2: Circular motion
    theta = np.linspace(0, 2*np.pi, 50)
    circle_x = 0.3 * np.cos(theta)
    circle_y = 0.3 * np.sin(theta)
    circle_pos = np.column_stack([circle_x, circle_y])

    return {
        'straight': straight_pos,
        'circle': circle_pos
    }


def compute_metrics_manual(positions):
    """Manually compute metrics to show the math."""

    # Velocity magnitude
    diffs = np.diff(positions, axis=0)
    velocities = np.sqrt(diffs[:, 0]**2 + diffs[:, 1]**2)
    velocities = np.concatenate([[0], velocities])

    # Position angle (from origin)
    position_angles = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))

    # Velocity direction angle (direction of motion)
    velocity_angles = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
    velocity_angles = np.concatenate([[0], velocity_angles])

    return {
        'velocity': velocities,
        'position_angle': position_angles,
        'velocity_angle': velocity_angles
    }


def visualize_metrics():
    """Create visualization showing what metrics measure."""

    trajectories = create_example_trajectories()

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Trajectory Metrics Visualization', fontsize=16, fontweight='bold')

    for idx, (name, positions) in enumerate(trajectories.items()):
        metrics = compute_metrics_manual(positions)

        # Plot 1: Trajectory with position angles
        ax = axes[idx, 0]
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Trajectory')
        ax.plot(0, 0, 'ko', markersize=10, label='Origin')

        # Show position angle arrows at several points
        for i in [10, 20, 30, 40]:
            if i < len(positions):
                ax.arrow(0, 0, positions[i, 0], positions[i, 1],
                        head_width=0.02, head_length=0.02, fc='red', ec='red', alpha=0.5)

        ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=8, label='Start')
        ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=8, label='End')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(f'{name.title()}: Position Angles\n(red arrows from origin)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')

        # Plot 2: Velocity magnitude over time
        ax = axes[idx, 1]
        ax.plot(metrics['velocity'], 'b-', linewidth=2)
        ax.set_xlabel('Frame')
        ax.set_ylabel('Velocity (speed)')
        ax.set_title(f'{name.title()}: Velocity Magnitude\n(speed, always ≥ 0)')
        ax.grid(True, alpha=0.3)

        # Plot 3: Position angle vs velocity direction
        ax = axes[idx, 2]
        ax.plot(metrics['position_angle'], 'r-', linewidth=2, label='Position angle\n(from origin)')
        ax.plot(metrics['velocity_angle'], 'b--', linewidth=2, label='Velocity direction\n(motion direction)')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Angle (degrees)')
        ax.set_title(f'{name.title()}: Position Angle vs Velocity Direction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='k', linewidth=0.5, alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/trajectory_metrics_explanation.png', dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: figures/trajectory_metrics_explanation.png")

    # Print summary
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)

    print("\n1. STRAIGHT LINE MOTION:")
    print("   - Position angle: Changes from 0° to 45° (moving away from origin)")
    print("   - Velocity direction: Constant 45° (always moving northeast)")
    print("   - These are DIFFERENT!")

    print("\n2. CIRCULAR MOTION:")
    print("   - Position angle: Changes 0° → 360° (going around circle)")
    print("   - Velocity direction: Always perpendicular to position angle")
    print("   - Position angle shows WHERE object is")
    print("   - Velocity direction shows WHICH WAY object is moving")

    print("\n3. WHAT WE COMPUTE:")
    print("   ✓ velocity: Speed magnitude √(vx² + vy²)")
    print("   ✓ position_angle: arctan2(y_pos, x_pos)")
    print("   ✓ angle_change: How position angle changes")

    print("\n4. WHAT WE DON'T COMPUTE:")
    print("   ✗ velocity_direction: arctan2(vy, vx)")
    print("     (This would show direction of motion)")

    print("\n5. COORDINATE SPACE:")
    print("   ✓ All metrics use both X and Y coordinates")
    print("   ✓ Velocity: √(Δx² + Δy²) accounts for both dimensions")
    print("   ✓ Angle: arctan2(y, x) accounts for both dimensions")

    print("\n" + "="*70)


if __name__ == '__main__':
    import os
    os.makedirs('figures', exist_ok=True)
    visualize_metrics()
    plt.show()
