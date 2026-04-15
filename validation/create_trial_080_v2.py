#!/usr/bin/env python3
"""Create GIF for trial 80 matching unified script layout"""

import os
import sys
import numpy as np
import pygame
import imageio.v2 as imageio
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Screen configuration - MUST MATCH unified script
PANEL_SIZE = 400
PADDING = 10
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 200)
GRID_COLOR = (220, 220, 220)


def coord_to_screen(coord_pair, panel_size):
    """Convert from PsychoPy units to screen pixels. Returns None if NaN."""
    x, y = coord_pair[0], coord_pair[1]
    if np.isnan(x) or np.isnan(y):
        return None
    screen_x = int((x + 0.5) * panel_size)
    screen_y = int((1 - (y + 0.5)) * panel_size)
    return screen_x, screen_y


def render_panel(panel_size, ball_a_pos, ball_b_pos, ball_radius, title,
                 show_b=True, is_occluded=False, cutoff_idx=None, physics_frame_idx=0,
                 mouse_pos=None, mouse_trail=None, mouse_info=None):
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
        is_ball_occluded = is_occluded and cutoff_idx is not None and physics_frame_idx >= cutoff_idx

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

    return panel

# Initialize pygame (headless)
os.environ['SDL_VIDEODRIVER'] = 'dummy'
pygame.init()

# Load data
print("Loading trial 80...")
batch_data = np.load('data/task_v5/batch_data.npy', allow_pickle=True)
trial = batch_data[80]

A_pos = trial['A_pos']
B_pos = trial['B_pos']
A_pos_reduced = trial.get('A_pos_reduced', [])
B_pos_reduced = trial.get('B_pos_reduced', [])
cutoff_idx = trial.get('cutoff_index', len(A_pos))
ball_diameter = trial.get('A_diameter', 0.125)
ball_radius = int(ball_diameter * PANEL_SIZE / 2)

print(f"Trial info: run_index={trial.get('run_index', 80)}")
print(f"Frames: {len(A_pos)}")
print(f"Cutoff: {cutoff_idx}")
print(f"Ball radius: {ball_radius}")

# Create two-panel screen - EXACT LAYOUT FROM UNIFIED SCRIPT
total_width = 2 * PANEL_SIZE + 3 * PADDING
total_height = PANEL_SIZE + 2 * PADDING
screen = pygame.display.set_mode((total_width, total_height))

fps = 60  # Real-time
frames = []

for frame_idx in range(len(A_pos)):
    screen.fill((240, 240, 240))  # Gray background

    ball_a = A_pos[frame_idx]
    ball_b = B_pos[frame_idx]
    ball_a_reduced = A_pos_reduced[frame_idx]
    ball_b_reduced = B_pos_reduced[frame_idx]

    # Ground truth panel
    panel1 = render_panel(PANEL_SIZE, ball_a, ball_b, ball_radius,
                        "Ground Truth", show_b=True, is_occluded=False)

    # Occluded panel
    panel2 = render_panel(PANEL_SIZE, ball_a_reduced, ball_b_reduced, ball_radius,
                        "Occluded", show_b=True, is_occluded=True,
                        cutoff_idx=cutoff_idx, physics_frame_idx=frame_idx)

    screen.blit(panel1, (PADDING, PADDING))
    screen.blit(panel2, (PANEL_SIZE + 2 * PADDING, PADDING))

    # Capture frame
    frame = pygame.surfarray.array3d(screen)
    frame = np.transpose(frame, (1, 0, 2))
    frames.append(frame)

# Save GIF
output_path = Path('data/task_v5/gifs_occluded/trial_080_occluded.gif')
output_path.parent.mkdir(parents=True, exist_ok=True)

print(f"\nSaving GIF with {len(frames)} frames at {fps} FPS...")
imageio.mimsave(output_path, frames, fps=fps, loop=0)

file_size = output_path.stat().st_size / 1024
print(f"[OK] Saved: {output_path} ({len(frames)} frames, {file_size:.0f} KB)")
