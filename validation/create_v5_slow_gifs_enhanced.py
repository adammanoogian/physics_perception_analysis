#!/usr/bin/env python3
"""
Create enhanced GIFs for task_v5 slow trials (74-83) with full metadata display.
Based on physicsTask/scripts/generate_gifs.py format.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def create_enhanced_gif_for_trial(run, output_path, fps=60):
    """
    Create an enhanced GIF showing both full and occluded versions with metadata.

    Args:
        run: Trial data dictionary
        output_path: Path to save GIF
        fps: Frames per second for the GIF (60 for real-time)
    """
    # Extract positions and velocities
    A_pos = run['A_pos']
    B_pos = run['B_pos']
    A_vel = run.get('A_vel', [[0, 0]] * len(A_pos))
    B_vel = run.get('B_vel', [[0, 0]] * len(B_pos))

    # Get reduced positions for occluded panel
    A_pos_reduced = run.get('A_pos_reduced', A_pos)
    B_pos_reduced = run.get('B_pos_reduced', B_pos)

    # Find cutoff index to separate full vs occluded
    cutoff_idx = run.get('cutoff_index', len(A_pos))

    # Get diameters
    A_diameter = run.get('A_diameter', 0.125)
    B_diameter = run.get('B_diameter', 0.125)

    # Setup figure with two subplots side by side
    fig, (ax_full, ax_occl) = plt.subplots(1, 2, figsize=(12, 6))

    for ax in [ax_full, ax_occl]:
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(-0.6, 0.6)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X Position', fontsize=10)
        ax.set_ylabel('Y Position', fontsize=10)

        # Add catch zone (red band at top)
        catch_height = 0.2
        ax.axhspan(0.5 - catch_height, 0.5, color='red', alpha=0.2, label='Catch Zone')

    ax_full.set_title('Ground Truth', fontsize=12, fontweight='bold')
    ax_occl.set_title('Occluded (Participant View)', fontsize=12, fontweight='bold')

    # Create circles for full trajectory
    circle_A_full = plt.Circle((0, 0), A_diameter/2, color='red', label='Ball A', zorder=10)
    circle_B_full = plt.Circle((0, 0), B_diameter/2, color='blue', label='Ball B', zorder=10)
    ax_full.add_patch(circle_A_full)
    ax_full.add_patch(circle_B_full)

    # Create circles for occluded trajectory
    circle_A_occl = plt.Circle((0, 0), A_diameter/2, color='red', alpha=0.8, zorder=10)
    circle_B_occl = plt.Circle((0, 0), B_diameter/2, color='blue', alpha=0.8, zorder=10)
    ax_occl.add_patch(circle_A_occl)
    ax_occl.add_patch(circle_B_occl)

    # Add occlusion indicator on occluded panel
    occl_line = ax_occl.axhline(y=-0.55, color='black', linestyle='--', linewidth=2, visible=False)
    occl_text = ax_occl.text(0, -0.55, 'OCCLUDED', ha='center', fontsize=14,
                             fontweight='bold', color='red', visible=False, zorder=20)

    # Add overall title with ALL conditions
    conditions = run.get('physics_conditions', {})
    run_idx = run.get('run_index', 0)
    condition_group = run.get('condition_group', 'unknown')

    # Get speed factor
    speed_factor = run.get('fixed_speed_factor', 1.0)

    # Build title with all parameters
    title_parts = [
        f"Trial {run_idx} ({condition_group})",
    ]

    # Add condition parameters
    if 'egress' in conditions:
        title_parts.append(f"Egress: {conditions['egress']:.1f}°")
    if 'mass' in conditions:
        title_parts.append(f"Mass: {conditions['mass']:.2f}")
    if 'size' in conditions:
        title_parts.append(f"Size: {conditions['size']:.2f}")
    if 'overlap' in conditions:
        title_parts.append(f"Overlap: {conditions['overlap']:.2f}")
    if 'temporal' in conditions:
        title_parts.append(f"Temporal: {conditions['temporal']}")

    # Add speed factor
    title_parts.append(f"Speed: {speed_factor:.1f}x")

    title = ' | '.join(title_parts)
    fig.suptitle(title, fontsize=11, fontweight='bold')

    # Frame counter text
    frame_text_full = ax_full.text(0.02, 0.98, '', transform=ax_full.transAxes,
                                   verticalalignment='top', fontsize=9,
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    frame_text_occl = ax_occl.text(0.02, 0.98, '', transform=ax_occl.transAxes,
                                   verticalalignment='top', fontsize=9,
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Speed indicators in bottom left
    speed_text_full = ax_full.text(0.02, 0.02, '', transform=ax_full.transAxes,
                                   verticalalignment='bottom', fontsize=8,
                                   family='monospace',
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    speed_text_occl = ax_occl.text(0.02, 0.02, '', transform=ax_occl.transAxes,
                                   verticalalignment='bottom', fontsize=8,
                                   family='monospace',
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    def init():
        """Initialize animation."""
        circle_A_full.center = (A_pos[0][0], A_pos[0][1])
        circle_B_full.center = (B_pos[0][0], B_pos[0][1])
        circle_A_occl.center = (A_pos_reduced[0][0], A_pos_reduced[0][1])
        circle_B_occl.center = (B_pos_reduced[0][0], B_pos_reduced[0][1])
        frame_text_full.set_text(f'Frame: 0 / {len(A_pos)}')
        frame_text_occl.set_text(f'Frame: 0 / {len(A_pos)}')
        speed_text_full.set_text('')
        speed_text_occl.set_text('')
        occl_line.set_visible(False)
        occl_text.set_visible(False)
        return (circle_A_full, circle_B_full, circle_A_occl, circle_B_occl,
                frame_text_full, frame_text_occl, speed_text_full, speed_text_occl,
                occl_line, occl_text)

    def animate(frame):
        """Update animation for each frame."""
        # Calculate speeds for ground truth
        if frame < len(A_vel) and not (np.isnan(A_vel[frame][0]) or np.isnan(B_vel[frame][0])):
            speed_A = np.sqrt(A_vel[frame][0]**2 + A_vel[frame][1]**2)
            speed_B = np.sqrt(B_vel[frame][0]**2 + B_vel[frame][1]**2)
            speed_str = f'Speed:\n  A: {speed_A:.4f}\n  B: {speed_B:.4f}'
        else:
            speed_str = ''

        # Update full trajectory (always visible)
        if not (np.isnan(A_pos[frame][0]) or np.isnan(B_pos[frame][0])):
            circle_A_full.center = (A_pos[frame][0], A_pos[frame][1])
            circle_B_full.center = (B_pos[frame][0], B_pos[frame][1])
            frame_text_full.set_text(f'Frame: {frame} / {len(A_pos)}')
            speed_text_full.set_text(speed_str)

        # Update occluded trajectory
        if frame >= cutoff_idx:
            # After cutoff - hide ball B and show occlusion indicator
            if not np.isnan(A_pos_reduced[frame][0]):
                circle_A_occl.center = (A_pos_reduced[frame][0], A_pos_reduced[frame][1])
                circle_A_occl.set_visible(True)
            else:
                circle_A_occl.set_visible(False)

            circle_B_occl.set_visible(False)
            occl_line.set_visible(True)
            occl_text.set_visible(True)
            frame_text_occl.set_text(f'Frame: {frame} / {len(A_pos)} (OCCLUDED)')
            speed_text_occl.set_text(f'Ball B: OCCLUDED\nA Speed: {speed_A:.4f}' if speed_str else '')
        else:
            # Before cutoff - show both balls
            if not (np.isnan(A_pos_reduced[frame][0]) or np.isnan(B_pos_reduced[frame][0])):
                circle_A_occl.center = (A_pos_reduced[frame][0], A_pos_reduced[frame][1])
                circle_B_occl.center = (B_pos_reduced[frame][0], B_pos_reduced[frame][1])
                circle_A_occl.set_visible(True)
                circle_B_occl.set_visible(True)
                speed_text_occl.set_text(speed_str)
            occl_line.set_visible(False)
            occl_text.set_visible(False)
            frame_text_occl.set_text(f'Frame: {frame} / {len(A_pos)}')

        return (circle_A_full, circle_B_full, circle_A_occl, circle_B_occl,
                frame_text_full, frame_text_occl, speed_text_full, speed_text_occl,
                occl_line, occl_text)

    # Create animation
    n_frames = len(A_pos)
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=n_frames, interval=1000//fps,
                                   blit=True, repeat=True)

    # Save as GIF
    print(f"  Saving {n_frames} frames at {fps} FPS...")
    anim.save(output_path, writer='pillow', fps=fps, dpi=100)
    plt.close(fig)


def main():
    """Generate enhanced GIFs for slow trials (74-83)."""
    print("=" * 80)
    print("Creating Enhanced GIFs for Task V5 Slow Trials")
    print("=" * 80)

    # Load batch data
    batch_path = Path('data/task_v5/batch_data.npy')
    if not batch_path.exists():
        print(f"Error: {batch_path} not found")
        sys.exit(1)

    print(f"\nLoading data from {batch_path}...")
    batch_data = np.load(batch_path, allow_pickle=True)
    print(f"Loaded {len(batch_data)} trials")

    # Create output directory
    output_dir = Path('data/task_v5/gifs_enhanced')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Generate GIFs for slow trials (74-83)
    # Note: These are the trials at the end with speed_factor=0.5
    slow_trial_indices = range(74, 84)  # Trials 74-83 (10 trials)

    print(f"\nGenerating {len(list(slow_trial_indices))} enhanced GIFs at 60 FPS (real-time)...")
    print("-" * 80)

    for i, idx in enumerate(slow_trial_indices, 1):
        if idx >= len(batch_data):
            print(f"\nWarning: Trial {idx} not found in batch data")
            continue

        trial = batch_data[idx]
        run_idx = trial.get('run_index', idx)

        # Check if trial has data
        if 'A_pos' not in trial or len(trial['A_pos']) == 0:
            print(f"\nSkipping trial {run_idx}: No position data")
            continue

        output_path = output_dir / f'trial_{run_idx:03d}_enhanced.gif'

        print(f"\n[{i}/{len(list(slow_trial_indices))}] Trial {run_idx}:")
        print(f"  Condition: {trial.get('condition_group', 'unknown')}")
        print(f"  Frames: {len(trial['A_pos'])}")
        print(f"  Speed factor: {trial.get('fixed_speed_factor', 1.0)}")

        try:
            create_enhanced_gif_for_trial(trial, output_path, fps=60)
            file_size = output_path.stat().st_size / 1024
            print(f"  [OK] Saved: {output_path.name} ({file_size:.0f} KB)")
        except Exception as e:
            print(f"  [ERROR] Failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("Complete!")
    print(f"GIFs saved to: {output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
