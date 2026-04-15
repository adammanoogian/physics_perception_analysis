#!/usr/bin/env python3
"""
Generate Example GIFs for All Task Manipulation Types

Creates 24 example GIFs showing one trial for each manipulation type/level,
rendered as occluded-only view (what participants actually saw during the task).

Output: data/task_v5/example_gifs/
FPS: 60 (real-time playback matching physics simulation)

Usage:
    python scripts/validation/WIP_generate_example_gifs.py
    python scripts/validation/WIP_generate_example_gifs.py --dry-run
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pygame
import imageio.v2 as imageio

# Screen configuration (matching 02.8_export_gifs_unified.py)
PANEL_SIZE = 400
PADDING = 10
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 200)
GRID_COLOR = (220, 220, 220)

# Initialize pygame (headless)
os.environ['SDL_VIDEODRIVER'] = 'dummy'

# =============================================================================
# TRIAL CONFIGURATIONS
# =============================================================================
# Each entry: (batch_index, run_index, output_filename, description)
# batch_index is used to get data from batch_data.npy
# run_index is the trial number as seen by participants

TRIAL_CONFIGS = [
    # 1. Control/Baseline (1 GIF)
    (0, 0, "00_baseline.gif", "Baseline (no manipulation)"),

    # 2. Pure Egress (6 GIFs)
    (8, 8, "egress_minus15.gif", "Egress -15 deg"),
    (37, 42, "egress_minus7.5.gif", "Egress -7.5 deg"),
    (16, 19, "egress_minus4.5.gif", "Egress -4.5 deg"),
    (18, 21, "egress_plus4.5.gif", "Egress +4.5 deg"),
    (35, 40, "egress_plus7.5.gif", "Egress +7.5 deg"),
    (11, 12, "egress_plus15.gif", "Egress +15 deg"),

    # 3. Pure Temporal (5 GIFs)
    (30, 35, "temporal_1frame.gif", "Temporal 1 frame"),
    (13, 16, "temporal_2frames.gif", "Temporal 2 frames"),
    (10, 10, "temporal_3frames.gif", "Temporal 3 frames"),
    (41, 46, "temporal_4frames.gif", "Temporal 4 frames"),
    (22, 26, "temporal_5frames.gif", "Temporal 5 frames"),

    # 4. Pure Overlap (4 GIFs)
    (9, 9, "overlap_0.75_gap.gif", "Overlap 0.75 (gap)"),
    (39, 44, "overlap_0.90_smallgap.gif", "Overlap 0.90 (small gap)"),
    (27, 32, "overlap_1.10_smalloverlap.gif", "Overlap 1.10 (small overlap)"),
    (17, 20, "overlap_1.25_largeoverlap.gif", "Overlap 1.25 (large overlap)"),

    # 5. Pure Mass (2 GIFs)
    (67, 77, "mass_light_0.6.gif", "Mass 0.60 (light)"),
    (43, 48, "mass_heavy_1.4.gif", "Mass 1.40 (heavy)"),

    # 6. Pure Size (2 GIFs)
    (7, 7, "size_small_0.71.gif", "Size 0.71 (small)"),
    (46, 51, "size_large_1.30.gif", "Size 1.30 (large)"),

    # 7. Combined: Egress + Overlap (2 GIFs)
    (14, 17, "combined_egress_overlap_neg15_0.75.gif", "Egress -15 + Overlap 0.75"),
    (29, 34, "combined_egress_overlap_pos15_1.25.gif", "Egress +15 + Overlap 1.25"),

    # 8. Combined: Egress + Temporal (2 GIFs)
    (15, 18, "combined_egress_temporal_neg15_2f.gif", "Egress -15 + Temporal 2f"),
    (47, 52, "combined_egress_temporal_pos15_5f.gif", "Egress +15 + Temporal 5f"),
]


def coord_to_screen(coord_pair, panel_size):
    """Convert from PsychoPy units to screen pixels. Returns None if NaN."""
    x, y = coord_pair[0], coord_pair[1]
    if np.isnan(x) or np.isnan(y):
        return None
    screen_x = int((x + 0.5) * panel_size)
    screen_y = int((1 - (y + 0.5)) * panel_size)
    return screen_x, screen_y


def render_panel(panel_size, ball_a_pos, ball_b_pos, ball_radius, title,
                 show_b=True, is_occluded=False, cutoff_idx=None, physics_frame_idx=0):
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
        is_ball_occluded = is_occluded and cutoff_idx is not None and physics_frame_idx >= cutoff_idx

        if not is_ball_occluded:
            coords = coord_to_screen(ball_b_pos, panel_size)
            if coords is not None:
                bx, by = coords
                pygame.draw.circle(panel, BLUE, (bx, by), ball_radius)
                pygame.draw.circle(panel, BLACK, (bx, by), ball_radius, 2)

    # Draw title
    font = pygame.font.SysFont(None, 24)
    title_surface = font.render(title, True, BLACK)
    panel.blit(title_surface, (10, panel_size - 30))

    return panel


def create_occluded_only_gif(physics_trial, output_path, fps=60, title=None):
    """Create single-panel GIF showing only the occluded view (what participants saw).

    Args:
        physics_trial: Dict containing trial data from batch_data.npy
        output_path: Path to save the GIF
        fps: Frames per second (default 60 for real-time)
        title: Optional custom title for the panel
    """
    A_pos_reduced = physics_trial['A_pos_reduced']
    B_pos_reduced = physics_trial['B_pos_reduced']
    cutoff_idx = physics_trial.get('cutoff_index', len(A_pos_reduced))
    ball_diameter = physics_trial.get('A_diameter', 0.125)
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

        panel = render_panel(PANEL_SIZE, ball_a, ball_b, ball_radius,
                           panel_title,
                           show_b=True, is_occluded=True,
                           cutoff_idx=cutoff_idx, physics_frame_idx=frame_idx)

        screen.blit(panel, (PADDING, PADDING))

        # Capture frame
        frame = pygame.surfarray.array3d(screen)
        frame = np.transpose(frame, (1, 0, 2))
        frames.append(frame)

    # Save as GIF
    if frames:
        imageio.mimsave(output_path, frames, fps=fps, loop=0)

    return len(frames)


def verify_trial_conditions(batch_data, batch_idx, expected_description):
    """Print trial conditions for verification."""
    trial = batch_data[batch_idx]

    # Conditions are stored in nested physics_conditions dict
    pc = trial.get('physics_conditions', {})
    egress = pc.get('egress', 0)
    temporal = pc.get('temporal', 0)
    overlap = pc.get('overlap', 1.0)
    mass = pc.get('mass', 1.0)
    size = pc.get('size', 1.0)
    run_index = trial.get('run_index', batch_idx)

    print(f"    Conditions: e={egress}, t={temporal}, o={overlap}, m={mass}, s={size}")
    return trial


def main():
    parser = argparse.ArgumentParser(
        description='Generate example GIFs for all task manipulation types',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Creates 24 example GIFs showing one trial per manipulation type/level.
Output directory: data/task_v5/example_gifs/
        """
    )

    parser.add_argument('--dry-run', action='store_true',
                       help='Preview mode - show what would be created without saving')

    parser.add_argument('--fps', type=int, default=60,
                       help='Frames per second (default: 60 for real-time)')

    parser.add_argument('--subset', type=str, nargs='+', default=None,
                       help='Only generate specific types (e.g., --subset egress temporal)')

    args = parser.parse_args()

    # Output directory
    output_dir = PROJECT_ROOT / 'data/task_v5/example_gifs'

    print("=" * 80)
    print("EXAMPLE GIF GENERATION - ALL TASK MANIPULATION TYPES")
    print("=" * 80)
    print(f"FPS: {args.fps}")
    print(f"Output directory: {output_dir}")
    print(f"Total GIFs to create: {len(TRIAL_CONFIGS)}")

    if args.dry_run:
        print("\n[DRY RUN MODE - No files will be saved]")

    # Load batch_data
    batch_data_path = PROJECT_ROOT / 'data/task_v5/batch_data.npy'
    print(f"\nLoading physics data: {batch_data_path}")
    batch_data = np.load(batch_data_path, allow_pickle=True)
    print(f"[OK] Loaded {len(batch_data)} physics trials")

    # Create output directory
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[OK] Output directory ready")

    # Initialize pygame
    pygame.init()

    # Filter configs by subset if specified
    configs = TRIAL_CONFIGS
    if args.subset:
        subset_lower = [s.lower() for s in args.subset]
        configs = [c for c in TRIAL_CONFIGS if any(s in c[2].lower() for s in subset_lower)]
        print(f"\n[SUBSET] Filtered to {len(configs)} GIFs matching: {args.subset}")

    # Generate GIFs
    print("\n" + "-" * 80)
    print("Generating GIFs...")
    print("-" * 80)

    created = 0
    errors = []

    for i, (batch_idx, run_idx, filename, description) in enumerate(configs):
        print(f"\n[{i + 1}/{len(configs)}] {filename}")
        print(f"    Description: {description}")
        print(f"    Batch index: {batch_idx}, Run index: {run_idx}")

        # Verify batch index exists
        if batch_idx >= len(batch_data):
            error_msg = f"Batch index {batch_idx} out of range (max: {len(batch_data) - 1})"
            print(f"    [ERROR] {error_msg}")
            errors.append((filename, error_msg))
            continue

        # Verify trial conditions
        trial = verify_trial_conditions(batch_data, batch_idx, description)

        # Check required data exists
        if 'A_pos_reduced' not in trial or 'B_pos_reduced' not in trial:
            error_msg = "Missing A_pos_reduced or B_pos_reduced"
            print(f"    [ERROR] {error_msg}")
            errors.append((filename, error_msg))
            continue

        if args.dry_run:
            print(f"    [DRY RUN] Would create: {filename}")
            created += 1
            continue

        # Generate GIF
        output_path = output_dir / filename

        try:
            n_frames = create_occluded_only_gif(
                trial,
                output_path,
                fps=args.fps,
                title=description
            )
            file_size = output_path.stat().st_size / 1024
            print(f"    [OK] Saved: {filename} ({n_frames} frames, {file_size:.0f} KB)")
            created += 1
        except Exception as e:
            error_msg = str(e)
            print(f"    [ERROR] {error_msg}")
            errors.append((filename, error_msg))

    # Cleanup
    pygame.quit()

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Created: {created}/{len(configs)} GIFs")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for filename, error in errors:
            print(f"  - {filename}: {error}")

    if not args.dry_run and created > 0:
        print(f"\nOutput directory: {output_dir}")

        # List created files
        print("\nCreated files:")
        for f in sorted(output_dir.glob("*.gif")):
            size_kb = f.stat().st_size / 1024
            print(f"  - {f.name} ({size_kb:.0f} KB)")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
