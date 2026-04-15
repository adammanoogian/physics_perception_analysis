#!/usr/bin/env python3
"""Create GIF for trial 80 (size_x_mass_slow)"""

import os
import sys
import numpy as np
import pygame
import imageio.v2 as imageio
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Screen configuration
PANEL_SIZE = 400
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 200)
GRID_COLOR = (220, 220, 220)

# Initialize pygame (headless)
os.environ['SDL_VIDEODRIVER'] = 'dummy'
pygame.init()


def coord_to_screen(coord_pair, panel_size):
    """Convert from PsychoPy units to screen pixels"""
    x, y = coord_pair[0], coord_pair[1]
    if np.isnan(x) or np.isnan(y):
        return None
    screen_x = int((x + 0.5) * panel_size)
    screen_y = int((1 - (y + 0.5)) * panel_size)
    return screen_x, screen_y


def render_panel(panel_size, ball_a_pos, ball_b_pos, ball_radius, show_b=True, is_occluded=False, cutoff_idx=None, frame_idx=0):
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
            pygame.draw.circle(panel, RED, (ax, ay), ball_radius)
            pygame.draw.circle(panel, BLACK, (ax, ay), ball_radius, 2)

    if ball_b_pos is not None and show_b:
        is_ball_occluded = is_occluded and cutoff_idx is not None and frame_idx >= cutoff_idx
        if not is_ball_occluded:
            coords = coord_to_screen(ball_b_pos, panel_size)
            if coords is not None:
                bx, by = coords
                pygame.draw.circle(panel, BLUE, (bx, by), ball_radius)
                pygame.draw.circle(panel, BLACK, (bx, by), ball_radius, 2)

    return panel


# Load data
print("Loading trial 80...")
batch_data = np.load('data/task_v5/batch_data.npy', allow_pickle=True)
trial = batch_data[80]

A_pos = trial['A_pos']
B_pos = trial['B_pos']
A_pos_reduced = trial.get('A_pos_reduced', [])
B_pos_reduced = trial.get('B_pos_reduced', [])
cutoff_idx = trial.get('cutoff_idx', len(A_pos) // 2)

print(f"Trial info: {trial.get('run_index', 80)}")
print(f"Frames: {len(A_pos)}")
print(f"Cutoff: {cutoff_idx}")

# Determine ball radius
base_diameter = 0.125
size_multiplier = 1.0  # from the trial data
ball_radius = int((size_multiplier * base_diameter) * PANEL_SIZE / 2)
print(f"Ball radius: {ball_radius}")

# Create frames
fps = 60  # Real-time
frames = []

for frame_idx in range(len(A_pos)):
    # Ground truth panel
    panel_gt = render_panel(PANEL_SIZE, A_pos[frame_idx], B_pos[frame_idx], ball_radius, show_b=True)

    # Occluded panel
    panel_occ = render_panel(PANEL_SIZE, A_pos[frame_idx], B_pos[frame_idx], ball_radius,
                             show_b=True, is_occluded=True, cutoff_idx=cutoff_idx, frame_idx=frame_idx)

    # Combine panels side by side
    combined = pygame.Surface((PANEL_SIZE * 2 + 20, PANEL_SIZE + 60))
    combined.fill(WHITE)

    # Add title
    font = pygame.font.Font(None, 24)
    title = font.render(f"Trial 80: Size x Mass (Slow Speed 0.5)", True, BLACK)
    combined.blit(title, (10, 10))

    # Add panels
    combined.blit(panel_gt, (10, 50))
    combined.blit(panel_occ, (PANEL_SIZE + 20, 50))

    # Add labels
    label_font = pygame.font.Font(None, 20)
    label1 = label_font.render("Ground Truth", True, BLACK)
    label2 = label_font.render("Occluded View", True, BLACK)
    combined.blit(label1, (10, 35))
    combined.blit(label2, (PANEL_SIZE + 20, 35))

    # Convert to numpy array
    frame_array = pygame.surfarray.array3d(combined)
    frame_array = np.transpose(frame_array, (1, 0, 2))
    frames.append(frame_array)

# Save GIF
output_path = Path('data/task_v5/gifs_occluded/trial_080_occluded.gif')
output_path.parent.mkdir(parents=True, exist_ok=True)

print(f"\nSaving GIF with {len(frames)} frames at {fps} FPS...")
imageio.mimsave(output_path, frames, fps=fps, loop=0)

file_size = output_path.stat().st_size / 1024
print(f"[OK] Saved: {output_path} ({len(frames)} frames, {file_size:.0f} KB)")
