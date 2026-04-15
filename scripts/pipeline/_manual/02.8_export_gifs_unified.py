#!/usr/bin/env python3
"""
Unified GIF Export Script for Physics Simulations
Supports multiple modes via command line arguments
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import argparse
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pygame


# Screen configuration
PANEL_SIZE = 400
PADDING = 10
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 200)
GREEN = (0, 200, 0)
GRID_COLOR = (220, 220, 220)

# Colors for multiple participants
PARTICIPANT_COLORS = [
    (0, 200, 0),  # Green
    (200, 0, 200),  # Magenta
    (255, 165, 0),  # Orange
    (0, 200, 200),  # Cyan
    (200, 200, 0),  # Yellow
]

# Initialize pygame (headless)
os.environ["SDL_VIDEODRIVER"] = "dummy"


def coord_to_screen(coord_pair, panel_size):
    """Convert from PsychoPy units to screen pixels. Returns None if NaN."""
    x, y = coord_pair[0], coord_pair[1]
    if np.isnan(x) or np.isnan(y):
        return None
    screen_x = int((x + 0.5) * panel_size)
    screen_y = int((1 - (y + 0.5)) * panel_size)
    return screen_x, screen_y


def render_panel(
    panel_size,
    ball_a_pos,
    ball_b_pos,
    ball_radius,
    title,
    show_b=True,
    is_occluded=False,
    cutoff_idx=None,
    physics_frame_idx=0,
    mouse_pos=None,
    mouse_trail=None,
    mouse_info=None,
):
    """Render a single panel"""
    panel = pygame.Surface((panel_size, panel_size))
    panel.fill(WHITE)

    # Draw grid
    for i in range(0, panel_size, 50):
        pygame.draw.line(panel, GRID_COLOR, (0, i), (panel_size, i))
        pygame.draw.line(panel, GRID_COLOR, (i, 0), (i, panel_size))
    pygame.draw.rect(panel, BLACK, (0, 0, panel_size, panel_size), 2)

    # Draw catch zone
    catch_zone_height = int(0.2 * panel_size)
    catch_surface = pygame.Surface((panel_size, catch_zone_height), pygame.SRCALPHA)
    catch_surface.fill((255, 0, 0, 60))
    panel.blit(catch_surface, (0, 0))

    # Draw balls
    if ball_a_pos is not None:
        coords = coord_to_screen(ball_a_pos, panel_size)
        if coords is not None:
            ax, ay = coords
            if mouse_pos is not None:
                pygame.draw.circle(panel, (255, 200, 200), (ax, ay), ball_radius)
                pygame.draw.circle(panel, (150, 150, 150), (ax, ay), ball_radius, 1)
            else:
                pygame.draw.circle(panel, RED, (ax, ay), ball_radius)
                pygame.draw.circle(panel, BLACK, (ax, ay), ball_radius, 2)

    if ball_b_pos is not None and show_b:
        is_ball_occluded = (
            is_occluded and cutoff_idx is not None and physics_frame_idx >= cutoff_idx
        )

        if not is_ball_occluded:
            coords = coord_to_screen(ball_b_pos, panel_size)
            if coords is not None:
                bx, by = coords
                if mouse_pos is not None:
                    pygame.draw.circle(panel, (200, 200, 255), (bx, by), ball_radius)
                    pygame.draw.circle(panel, (150, 150, 150), (bx, by), ball_radius, 1)
                else:
                    pygame.draw.circle(panel, BLUE, (bx, by), ball_radius)
                    pygame.draw.circle(panel, BLACK, (bx, by), ball_radius, 2)

    # Draw mouse trail and cursor
    if mouse_pos is not None:
        if mouse_trail is not None and len(mouse_trail) > 1:
            screen_trail = [coord_to_screen(mp, panel_size) for mp in mouse_trail]
            screen_trail = [pt for pt in screen_trail if pt is not None]
            if len(screen_trail) > 1:
                pygame.draw.lines(panel, GREEN, False, screen_trail, 2)

        coords = coord_to_screen(mouse_pos, panel_size)
        if coords is not None:
            mx, my = coords
            pygame.draw.circle(panel, GREEN, (mx, my), 8)
            pygame.draw.circle(panel, BLACK, (mx, my), 8, 2)
            pygame.draw.line(panel, BLACK, (mx - 12, my), (mx + 12, my), 2)
            pygame.draw.line(panel, BLACK, (mx, my - 12), (mx, my + 12), 2)

        # Draw mouse info
        if mouse_info is not None:
            font_small = pygame.font.SysFont(None, 18)
            y_offset = 10

            coord_text = f"X: {mouse_info['x']:.3f}  Y: {mouse_info['y']:.3f}"
            coord_surface = font_small.render(coord_text, True, BLACK, WHITE)
            panel.blit(coord_surface, (10, y_offset))
            y_offset += 20

            speed_text = f"Speed: {mouse_info['speed']:.3f} u/s"
            speed_surface = font_small.render(speed_text, True, BLACK, WHITE)
            panel.blit(speed_surface, (10, y_offset))
            y_offset += 20

            frame_text = f"Frame: {mouse_info['frame']}/{mouse_info['total_frames']}"
            frame_surface = font_small.render(frame_text, True, BLACK, WHITE)
            panel.blit(frame_surface, (10, y_offset))

    # Draw title
    font = pygame.font.SysFont(None, 24)
    title_surface = font.render(title, True, BLACK)
    panel.blit(title_surface, (10, panel_size - 30))

    return panel


def create_groundtruth_gif(physics_trial, output_path, fps=30):
    """Create simple single-panel ground truth GIF"""
    A_pos = physics_trial["A_pos"]
    B_pos = physics_trial["B_pos"]
    ball_diameter = physics_trial.get("A_diameter", 0.125)
    ball_radius = int(ball_diameter * PANEL_SIZE / 2)

    n_frames = len(A_pos)

    # Create single-panel screen
    total_width = PANEL_SIZE + 2 * PADDING
    total_height = PANEL_SIZE + 2 * PADDING
    screen = pygame.display.set_mode((total_width, total_height))

    frames = []

    for frame_idx in range(n_frames):
        screen.fill((240, 240, 240))

        ball_a = A_pos[frame_idx]
        ball_b = B_pos[frame_idx]

        panel = render_panel(
            PANEL_SIZE,
            ball_a,
            ball_b,
            ball_radius,
            f"Ground Truth (Frame {frame_idx + 1}/{n_frames})",
            show_b=True,
            is_occluded=False,
        )

        screen.blit(panel, (PADDING, PADDING))

        # Capture frame
        frame = pygame.surfarray.array3d(screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

    # Save as GIF
    if frames:
        imageio.mimsave(output_path, frames, fps=fps, loop=0)

    return len(frames)


def create_occluded_only_gif(physics_trial, output_path, fps=60, title=None):
    """Create single-panel GIF showing only the occluded view (what participants saw).

    This mode renders a single panel with:
    - Ball A (red) visible throughout
    - Ball B (blue) visible until cutoff_index, then hidden (occluded)

    Args:
        physics_trial: Dict containing trial data from batch_data.npy
        output_path: Path to save the GIF
        fps: Frames per second (default 60 for real-time)
        title: Optional custom title for the panel
    """
    A_pos_reduced = physics_trial["A_pos_reduced"]
    B_pos_reduced = physics_trial["B_pos_reduced"]
    cutoff_idx = physics_trial.get("cutoff_index", len(A_pos_reduced))
    ball_diameter = physics_trial.get("A_diameter", 0.125)
    ball_radius = int(ball_diameter * PANEL_SIZE / 2)

    n_frames = len(A_pos_reduced)

    # Use custom title or default
    panel_title = title if title else "Participant View"

    # Create single-panel screen
    total_width = PANEL_SIZE + 2 * PADDING
    total_height = PANEL_SIZE + 2 * PADDING
    screen = pygame.display.set_mode((total_width, total_height))

    frames = []

    for frame_idx in range(n_frames):
        screen.fill((240, 240, 240))

        ball_a = A_pos_reduced[frame_idx]
        ball_b = B_pos_reduced[frame_idx]

        panel = render_panel(
            PANEL_SIZE,
            ball_a,
            ball_b,
            ball_radius,
            panel_title,
            show_b=True,
            is_occluded=True,
            cutoff_idx=cutoff_idx,
            physics_frame_idx=frame_idx,
        )

        screen.blit(panel, (PADDING, PADDING))

        # Capture frame
        frame = pygame.surfarray.array3d(screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

    # Save as GIF
    if frames:
        imageio.mimsave(output_path, frames, fps=fps, loop=0)

    return len(frames)


def create_occluded_comparison_gif(physics_trial, output_path, fps=30):
    """Create two-panel GIF: ground truth + occluded"""
    A_pos = physics_trial["A_pos"]
    B_pos = physics_trial["B_pos"]
    A_pos_reduced = physics_trial["A_pos_reduced"]
    B_pos_reduced = physics_trial["B_pos_reduced"]
    cutoff_idx = physics_trial.get("cutoff_index", len(A_pos))
    ball_diameter = physics_trial.get("A_diameter", 0.125)
    ball_radius = int(ball_diameter * PANEL_SIZE / 2)

    n_frames = len(A_pos)

    # Create two-panel screen
    total_width = 2 * PANEL_SIZE + 3 * PADDING
    total_height = PANEL_SIZE + 2 * PADDING
    screen = pygame.display.set_mode((total_width, total_height))

    frames = []

    for frame_idx in range(n_frames):
        screen.fill((240, 240, 240))

        ball_a = A_pos[frame_idx]
        ball_b = B_pos[frame_idx]
        ball_a_reduced = A_pos_reduced[frame_idx]
        ball_b_reduced = B_pos_reduced[frame_idx]

        # Ground truth panel
        panel1 = render_panel(
            PANEL_SIZE,
            ball_a,
            ball_b,
            ball_radius,
            "Ground Truth",
            show_b=True,
            is_occluded=False,
        )

        # Occluded panel
        panel2 = render_panel(
            PANEL_SIZE,
            ball_a_reduced,
            ball_b_reduced,
            ball_radius,
            "Occluded",
            show_b=True,
            is_occluded=True,
            cutoff_idx=cutoff_idx,
            physics_frame_idx=frame_idx,
        )

        screen.blit(panel1, (PADDING, PADDING))
        screen.blit(panel2, (PANEL_SIZE + 2 * PADDING, PADDING))

        # Capture frame
        frame = pygame.surfarray.array3d(screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

    # Save as GIF
    if frames:
        imageio.mimsave(output_path, frames, fps=fps, loop=0)

    return len(frames)


def create_prediction_gif(physics_trial, pred_traj, output_path, fps=30):
    """Create three-panel GIF with mouse prediction data"""
    # Extract physics data
    A_pos = physics_trial["A_pos"]
    B_pos = physics_trial["B_pos"]
    A_pos_reduced = physics_trial["A_pos_reduced"]
    B_pos_reduced = physics_trial["B_pos_reduced"]
    cutoff_idx = physics_trial.get("cutoff_index", len(A_pos))

    ball_diameter = physics_trial.get("A_diameter", 0.125)
    ball_radius = int(ball_diameter * PANEL_SIZE / 2)

    # Prediction trajectory
    pred_x = pred_traj["pred_x"]
    pred_y = pred_traj["pred_y"]
    pred_time = pred_traj["pred_time"]

    # Duration and frame count
    duration_seconds = pred_traj["duration"]
    n_frames = int(duration_seconds * 60)  # Match physics 60 FPS
    n_frames = max(10, min(n_frames, len(A_pos)))  # Clamp to physics length

    # Create three-panel screen
    total_width = 3 * PANEL_SIZE + 4 * PADDING
    total_height = PANEL_SIZE + 2 * PADDING
    screen = pygame.display.set_mode((total_width, total_height))

    frames = []

    for gif_frame_idx in range(n_frames):
        screen.fill((240, 240, 240))

        # Physics frame index (direct 1:1 alignment)
        physics_frame_idx = gif_frame_idx

        if physics_frame_idx >= len(A_pos):
            physics_frame_idx = len(A_pos) - 1

        ball_a = A_pos[physics_frame_idx]
        ball_b = B_pos[physics_frame_idx]
        ball_a_reduced = A_pos_reduced[physics_frame_idx]
        ball_b_reduced = B_pos_reduced[physics_frame_idx]

        # Mouse position (interpolate based on time progress)
        time_progress = gif_frame_idx / n_frames
        mouse_idx = int(time_progress * len(pred_x))
        mouse_idx = min(mouse_idx, len(pred_x) - 1)

        mouse_pos = [pred_x[mouse_idx], pred_y[mouse_idx]]

        # Mouse trail
        trail_start = max(0, mouse_idx - 10)
        mouse_trail = [
            [pred_x[i], pred_y[i]] for i in range(trail_start, mouse_idx + 1)
        ]

        # Calculate speed
        if mouse_idx > 0:
            dx = pred_x[mouse_idx] - pred_x[mouse_idx - 1]
            dy = pred_y[mouse_idx] - pred_y[mouse_idx - 1]
            dt = pred_time[mouse_idx] - pred_time[mouse_idx - 1]
            speed = np.sqrt(dx**2 + dy**2) / dt if dt > 0 else 0.0
        else:
            speed = 0.0

        mouse_info = {
            "x": pred_x[mouse_idx],
            "y": pred_y[mouse_idx],
            "speed": speed,
            "frame": mouse_idx + 1,
            "total_frames": len(pred_x),
        }

        # Render 3 panels
        panel1 = render_panel(
            PANEL_SIZE,
            ball_a,
            ball_b,
            ball_radius,
            "Ground Truth",
            show_b=True,
            is_occluded=False,
            physics_frame_idx=physics_frame_idx,
        )

        panel2 = render_panel(
            PANEL_SIZE,
            ball_a_reduced,
            ball_b_reduced,
            ball_radius,
            "Occluded",
            show_b=True,
            is_occluded=True,
            cutoff_idx=cutoff_idx,
            physics_frame_idx=physics_frame_idx,
        )

        panel3 = render_panel(
            PANEL_SIZE,
            ball_a,
            ball_b,
            ball_radius,
            "Prediction",
            show_b=True,
            is_occluded=False,
            mouse_pos=mouse_pos,
            mouse_trail=mouse_trail,
            mouse_info=mouse_info,
        )

        # Blit panels
        screen.blit(panel1, (PADDING, PADDING))
        screen.blit(panel2, (PANEL_SIZE + 2 * PADDING, PADDING))
        screen.blit(panel3, (2 * PANEL_SIZE + 3 * PADDING, PADDING))

        # Capture frame
        frame = pygame.surfarray.array3d(screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

    # Save as GIF
    if frames:
        imageio.mimsave(output_path, frames, fps=fps, loop=0)

    return len(frames)


def create_multiparticipant_prediction_gif(
    physics_trial, pred_trajs, output_path, fps=30
):
    """
    Create GIF with multiple participants' predictions overlaid on same trial.
    All trajectories aligned to physics frame 0 (when each participant pressed objA).
    Cursors are RED at frame 0, then transition to participant color.
    """
    # Extract physics data
    A_pos = physics_trial["A_pos"]
    B_pos = physics_trial["B_pos"]
    A_pos_reduced = physics_trial["A_pos_reduced"]
    B_pos_reduced = physics_trial["B_pos_reduced"]
    cutoff_idx = physics_trial.get("cutoff_index", len(A_pos))

    ball_diameter = physics_trial.get("A_diameter", 0.125)
    ball_radius = int(ball_diameter * PANEL_SIZE / 2)

    # Determine max duration across all participants
    max_duration = max([traj["duration"] for traj in pred_trajs])
    n_frames = int(max_duration * 60)  # Match physics 60 FPS
    n_frames = max(10, min(n_frames, len(A_pos)))  # Clamp to physics length

    # Create three-panel screen
    total_width = 3 * PANEL_SIZE + 4 * PADDING
    total_height = PANEL_SIZE + 2 * PADDING
    screen = pygame.display.set_mode((total_width, total_height))

    frames = []

    for gif_frame_idx in range(n_frames):
        screen.fill((240, 240, 240))

        # Physics frame index (direct 1:1 alignment)
        physics_frame_idx = gif_frame_idx

        if physics_frame_idx >= len(A_pos):
            physics_frame_idx = len(A_pos) - 1

        ball_a = A_pos[physics_frame_idx]
        ball_b = B_pos[physics_frame_idx]
        ball_a_reduced = A_pos_reduced[physics_frame_idx]
        ball_b_reduced = B_pos_reduced[physics_frame_idx]

        # Render ground truth and occluded panels
        panel1 = render_panel(
            PANEL_SIZE,
            ball_a,
            ball_b,
            ball_radius,
            "Ground Truth",
            show_b=True,
            is_occluded=False,
        )

        panel2 = render_panel(
            PANEL_SIZE,
            ball_a_reduced,
            ball_b_reduced,
            ball_radius,
            "Occluded",
            show_b=True,
            is_occluded=True,
            cutoff_idx=cutoff_idx,
            physics_frame_idx=physics_frame_idx,
        )

        # Create overlay panel with multiple participants
        panel3 = pygame.Surface((PANEL_SIZE, PANEL_SIZE))
        panel3.fill(WHITE)

        # Draw grid
        for i in range(0, PANEL_SIZE, 50):
            pygame.draw.line(panel3, GRID_COLOR, (0, i), (PANEL_SIZE, i))
            pygame.draw.line(panel3, GRID_COLOR, (i, 0), (i, PANEL_SIZE))
        pygame.draw.rect(panel3, BLACK, (0, 0, PANEL_SIZE, PANEL_SIZE), 2)

        # Draw catch zone
        catch_zone_height = int(0.2 * PANEL_SIZE)
        catch_surface = pygame.Surface((PANEL_SIZE, catch_zone_height), pygame.SRCALPHA)
        catch_surface.fill((255, 0, 0, 60))
        panel3.blit(catch_surface, (0, 0))

        # Draw semi-transparent balls
        coords = coord_to_screen(ball_a, PANEL_SIZE)
        if coords is not None:
            ax, ay = coords
            pygame.draw.circle(panel3, (255, 200, 200), (ax, ay), ball_radius)
            pygame.draw.circle(panel3, (150, 150, 150), (ax, ay), ball_radius, 1)

        coords = coord_to_screen(ball_b, PANEL_SIZE)
        if coords is not None:
            bx, by = coords
            pygame.draw.circle(panel3, (200, 200, 255), (bx, by), ball_radius)
            pygame.draw.circle(panel3, (150, 150, 150), (bx, by), ball_radius, 1)

        # Draw all participants' mouse trajectories and cursors
        for participant_idx, traj in enumerate(pred_trajs):
            pred_x = traj["pred_x"]
            pred_y = traj["pred_y"]
            pred_time = traj["pred_time"]

            # Get participant color
            color = PARTICIPANT_COLORS[participant_idx % len(PARTICIPANT_COLORS)]

            # Interpolate mouse position based on time progress
            time_progress = gif_frame_idx / n_frames
            mouse_idx = int(time_progress * len(pred_x))
            mouse_idx = min(mouse_idx, len(pred_x) - 1)

            mouse_pos = [pred_x[mouse_idx], pred_y[mouse_idx]]

            # Draw trail
            trail_start = max(0, mouse_idx - 10)
            mouse_trail = [
                [pred_x[i], pred_y[i]] for i in range(trail_start, mouse_idx + 1)
            ]

            if len(mouse_trail) > 1:
                screen_trail = [coord_to_screen(mp, PANEL_SIZE) for mp in mouse_trail]
                screen_trail = [pt for pt in screen_trail if pt is not None]
                if len(screen_trail) > 1:
                    pygame.draw.lines(panel3, color, False, screen_trail, 2)

            # Draw cursor - RED at frame 0, then transition to participant color
            coords = coord_to_screen(mouse_pos, PANEL_SIZE)
            if coords is not None:
                mx, my = coords

                # Use RED at frame 0 (click start), then participant color
                cursor_color = RED if gif_frame_idx == 0 else color

                pygame.draw.circle(panel3, cursor_color, (mx, my), 6)
                pygame.draw.circle(panel3, BLACK, (mx, my), 6, 1)

        # Draw title and legend
        font = pygame.font.SysFont(None, 24)
        title_surface = font.render("Multi-Participant Overlay", True, BLACK)
        panel3.blit(title_surface, (10, PANEL_SIZE - 30))

        # Draw participant legend
        font_small = pygame.font.SysFont(None, 16)
        legend_y = PANEL_SIZE - 50
        for participant_idx, traj in enumerate(pred_trajs):
            color = PARTICIPANT_COLORS[participant_idx % len(PARTICIPANT_COLORS)]
            participant_id = str(traj["participant"])[:8]

            # Color square
            pygame.draw.rect(panel3, color, (10, legend_y - 10 * participant_idx, 8, 8))

            # Participant ID
            legend_text = f"P{participant_idx + 1}: {participant_id}"
            legend_surface = font_small.render(legend_text, True, BLACK, WHITE)
            panel3.blit(legend_surface, (22, legend_y - 10 * participant_idx - 2))

        # Blit panels
        screen.blit(panel1, (PADDING, PADDING))
        screen.blit(panel2, (PANEL_SIZE + 2 * PADDING, PADDING))
        screen.blit(panel3, (2 * PANEL_SIZE + 3 * PADDING, PADDING))

        # Capture frame
        frame = pygame.surfarray.array3d(screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

    # Save as GIF
    if frames:
        imageio.mimsave(output_path, frames, fps=fps, loop=0)

    return len(frames)


def main():
    parser = argparse.ArgumentParser(
        description="Export physics simulation GIFs in various modes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create simple ground truth GIFs for all trials
  python export_gifs_unified.py --mode groundtruth

  # Create occluded comparison GIFs at real-time speed
  python export_gifs_unified.py --mode occluded --realtime

  # Create prediction GIFs with mouse data (15 samples, 3 per participant)
  python export_gifs_unified.py --mode prediction --max-gifs 15 --max-per-participant 3

  # Create prediction GIFs at real-time speed (60 FPS)
  python export_gifs_unified.py --mode prediction --realtime --max-gifs 5

  # Create prediction GIFs for specific trials at custom speed
  python export_gifs_unified.py --mode prediction --trials 0 5 12 --fps 10

  # Overlay multiple participants on same trial (cursors RED at start)
  python export_gifs_unified.py --mode prediction --overlay-participants --trials 0 5 12 --fps 10
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["groundtruth", "occluded", "occluded-only", "prediction"],
        help="GIF generation mode: groundtruth (full physics), occluded (side-by-side), occluded-only (participant view only), prediction (with mouse)",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for output GIF (default: 30)",
    )

    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Use real-time speed (60 FPS, matching physics simulation)",
    )

    parser.add_argument(
        "--overlay-participants",
        action="store_true",
        help="Overlay multiple participants on same trial (prediction mode only)",
    )

    parser.add_argument(
        "--max-gifs",
        type=int,
        default=None,
        help="Maximum number of GIFs to create (prediction mode only)",
    )

    parser.add_argument(
        "--max-per-participant",
        type=int,
        default=None,
        help="Max GIFs per participant (prediction mode only)",
    )

    parser.add_argument(
        "--trials", type=int, nargs="+", help="Specific trial numbers to export"
    )

    parser.add_argument(
        "--output-dir", type=str, default=None, help="Custom output directory"
    )

    args = parser.parse_args()

    # Handle realtime flag
    if args.realtime:
        fps = 60  # Match physics simulation framerate
        print("Real-time mode enabled (60 FPS)")
    else:
        fps = args.fps

    # Initialize pygame
    pygame.init()

    print("=" * 80)
    print(f"PHYSICS SIMULATION GIF EXPORT - {args.mode.upper()} MODE")
    print("=" * 80)
    print(f"FPS: {fps}")

    # Load physics data (V5 for correct trial ordering with mouse tracking)
    batch_data_path = PROJECT_ROOT / "data/task_v5/batch_data.npy"
    print(f"\nLoading physics data: {batch_data_path}")
    batch_data = np.load(batch_data_path, allow_pickle=True)
    print(f"[OK] Loaded {len(batch_data)} physics trials")

    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.mode == "prediction":
        output_dir = PROJECT_ROOT / "validation/outputs/figures/prediction_gifs"
    else:
        output_dir = PROJECT_ROOT / f"data/task_v5/gifs_{args.mode}"

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Output directory: {output_dir}")

    # Mode-specific execution
    if args.mode == "groundtruth":
        print(f"\nCreating ground truth GIFs for {len(batch_data)} trials...")
        created = 0

        for idx, trial in enumerate(batch_data):
            if "A_pos" not in trial or "B_pos" not in trial:
                continue

            trial_num = trial.get("run_index", idx)

            if args.trials and trial_num not in args.trials:
                continue

            output_path = output_dir / f"trial_{trial_num:03d}.gif"

            print(f"\n[{idx + 1}/{len(batch_data)}] Trial {trial_num}:")
            try:
                n_frames = create_groundtruth_gif(trial, output_path, fps=fps)
                file_size = output_path.stat().st_size / 1024
                print(
                    f"  [OK] Saved: {output_path.name} ({n_frames} frames, {file_size:.0f} KB)"
                )
                created += 1
            except Exception as e:
                print(f"  [ERROR] {e}")

        print(f"\n[COMPLETE] Created {created} ground truth GIFs")

    elif args.mode == "occluded":
        print(f"\nCreating occluded comparison GIFs for {len(batch_data)} trials...")
        created = 0

        for idx, trial in enumerate(batch_data):
            if "A_pos" not in trial or "A_pos_reduced" not in trial:
                continue

            trial_num = trial.get("run_index", idx)

            if args.trials and trial_num not in args.trials:
                continue

            output_path = output_dir / f"trial_{trial_num:03d}_occluded.gif"

            print(f"\n[{idx + 1}/{len(batch_data)}] Trial {trial_num}:")
            try:
                n_frames = create_occluded_comparison_gif(trial, output_path, fps=fps)
                file_size = output_path.stat().st_size / 1024
                print(
                    f"  [OK] Saved: {output_path.name} ({n_frames} frames, {file_size:.0f} KB)"
                )
                created += 1
            except Exception as e:
                print(f"  [ERROR] {e}")

        print(f"\n[COMPLETE] Created {created} occluded comparison GIFs")

    elif args.mode == "occluded-only":
        print(
            f"\nCreating occluded-only (participant view) GIFs for {len(batch_data)} trials..."
        )
        created = 0

        for idx, trial in enumerate(batch_data):
            if "A_pos_reduced" not in trial or "B_pos_reduced" not in trial:
                continue

            trial_num = trial.get("run_index", idx)

            if args.trials and trial_num not in args.trials:
                continue

            output_path = output_dir / f"trial_{trial_num:03d}_participant_view.gif"

            print(f"\n[{idx + 1}/{len(batch_data)}] Trial {trial_num}:")
            try:
                n_frames = create_occluded_only_gif(trial, output_path, fps=fps)
                file_size = output_path.stat().st_size / 1024
                print(
                    f"  [OK] Saved: {output_path.name} ({n_frames} frames, {file_size:.0f} KB)"
                )
                created += 1
            except Exception as e:
                print(f"  [ERROR] {e}")

        print(f"\n[COMPLETE] Created {created} occluded-only (participant view) GIFs")

    elif args.mode == "prediction":
        # Load prediction trajectories
        traj_path = PROJECT_ROOT / "validation/outputs/data/prediction_trajectories.npy"
        print(f"\nLoading prediction trajectories: {traj_path}")

        if not traj_path.exists():
            print(f"[ERROR] Prediction trajectories not found at: {traj_path}")
            print("Please run extract_prediction_trajectories_v2.py first")
            sys.exit(1)

        trajectories = np.load(traj_path, allow_pickle=True)
        print(f"[OK] Loaded {len(trajectories)} prediction trajectories")

        # Find valid trials
        valid_trial_indices = []
        for idx, trial in enumerate(batch_data):
            if "A_pos" in trial and "B_pos" in trial:
                valid_trial_indices.append(idx)

        print(f"[OK] Found {len(valid_trial_indices)} valid physics trials")

        # Create GIFs
        if args.overlay_participants:
            # Multi-participant overlay mode
            print("\nCreating multi-participant overlay GIFs...")

            # Group trajectories by path_num
            trajs_by_path = {}
            for traj in trajectories:
                path_num = traj["path_num"]
                if path_num is None or path_num >= len(batch_data):
                    continue
                if path_num not in valid_trial_indices:
                    continue
                if args.trials and path_num not in args.trials:
                    continue

                if path_num not in trajs_by_path:
                    trajs_by_path[path_num] = []
                trajs_by_path[path_num].append(traj)

            # Create GIFs for trials with multiple participants
            created_count = 0
            max_gifs = args.max_gifs if args.max_gifs else len(trajs_by_path)

            for path_num in sorted(trajs_by_path.keys()):
                if created_count >= max_gifs:
                    break

                pred_trajs = trajs_by_path[path_num]

                # Skip if only one participant
                if len(pred_trajs) < 2:
                    continue

                physics_trial = batch_data[path_num]

                print(f"\nGIF {created_count + 1}/{max_gifs}:")
                print(f"  Trial: {path_num}")
                print(f"  Participants: {len(pred_trajs)}")
                for i, traj in enumerate(pred_trajs):
                    print(
                        f"    P{i + 1}: {str(traj['participant'])[:12]}... (duration: {traj['duration']:.3f}s)"
                    )

                output_path = (
                    output_dir / f"overlay_trial_{path_num:03d}_n{len(pred_trajs)}.gif"
                )

                try:
                    n_frames = create_multiparticipant_prediction_gif(
                        physics_trial, pred_trajs, output_path, fps=fps
                    )
                    file_size = output_path.stat().st_size / 1024
                    print(
                        f"  [OK] Saved: {output_path.name} ({n_frames} frames, {file_size:.0f} KB)"
                    )
                    created_count += 1
                except Exception as e:
                    print(f"  [ERROR] {e}")
                    import traceback

                    traceback.print_exc()

            print(
                f"\n[COMPLETE] Created {created_count} multi-participant overlay GIFs"
            )

        else:
            # Single participant mode (original)
            print("\nCreating prediction GIFs...")
            created_count = 0
            max_gifs = args.max_gifs if args.max_gifs else len(trajectories)
            max_per_participant = (
                args.max_per_participant if args.max_per_participant else 999
            )

            participants_shown = {}

            for traj in trajectories:
                if created_count >= max_gifs:
                    break

                path_num = traj["path_num"]

                if path_num is None or path_num >= len(batch_data):
                    continue

                if path_num not in valid_trial_indices:
                    continue

                if args.trials and path_num not in args.trials:
                    continue

                physics_trial = batch_data[path_num]
                participant = traj["participant"]

                # Track participant variety
                if participant not in participants_shown:
                    participants_shown[participant] = 0

                # Skip if this participant already has enough trials
                if participants_shown[participant] >= max_per_participant:
                    continue

                participants_shown[participant] += 1

                print(f"\nGIF {created_count + 1}/{max_gifs}:")
                print(
                    f"  Participant: {participant[:12]}... (trial #{participants_shown[participant]})"
                )
                print(f"  Trial: {traj['trial_num']}, Path: {path_num}")
                print(
                    f"  Duration: {traj['duration']:.3f}s, Frames: {traj['n_frames']}"
                )

                output_path = (
                    output_dir / f"pred_trial_{path_num:03d}_p{participant[:8]}.gif"
                )

                try:
                    n_frames = create_prediction_gif(
                        physics_trial, traj, output_path, fps=fps
                    )
                    file_size = output_path.stat().st_size / 1024
                    print(
                        f"  [OK] Saved: {output_path.name} ({n_frames} frames, {file_size:.0f} KB)"
                    )
                    created_count += 1
                except Exception as e:
                    print(f"  [ERROR] {e}")

            print(f"\n[COMPLETE] Created {created_count} prediction GIFs")

            if participants_shown:
                print("\nParticipant distribution:")
                for participant, count in sorted(participants_shown.items()):
                    print(f"  {participant[:12]}...: {count} trials")

    pygame.quit()

    print("\n" + "=" * 80)
    print(f"All GIFs saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
