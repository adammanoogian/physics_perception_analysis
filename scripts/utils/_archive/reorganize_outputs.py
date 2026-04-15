"""
Reorganize Output Files
========================

Reorganizes existing analysis output files into the new directory structure.

Usage:
    python reorganize_outputs.py [--dry-run]

Author: AM
Last Updated: 2025-01-27
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def reorganize_files(figures_dir: Path, dry_run: bool = False):
    """
    Reorganize existing files into new structure.

    Args:
        figures_dir: Base figures directory (e.g., figures/v2)
        dry_run: If True, print actions without executing
    """
    from output_organization import OutputOrganizer

    organizer = OutputOrganizer(figures_dir)

    # Create new directories
    if not dry_run:
        organizer.create_all_dirs()

    # Define file mappings (old_path_pattern -> new_directory_key)
    mappings = [
        # Error from physics
        ("error_from_physics_by_*.png", "error_by_subcond"),
        ("error_from_physics_distribution.png", "error_by_subcond"),
        ("error_from_physics_grid.png", "panels_error"),
        # CAPS analysis - error
        ("caps_analysis/error_from_physics_by_*_caps.png", "error_caps"),
        ("panels/error_from_physics_caps_panel_figure.png", "panels_error"),
        ("panels/caps_regression_overlap.png", "error_caps_regression"),
        ("panels/caps_regression_egress.png", "error_caps_regression"),
        ("panels/caps_regression_temporal.png", "error_caps_regression"),
        ("panels/caps_regression_mass.png", "error_caps_regression"),
        ("panels/caps_regression_size.png", "error_caps_regression"),
        # Speed effects - error
        ("panels/speed_vs_error_*.png", "error_speed"),
        # Reaction time
        ("rt_analysis/*.png", "rt_by_subcond"),
        ("caps_analysis/mouse_physics.time_by_*_caps.png", "rt_caps"),
        ("panels/mouse_physics.time_caps_panel_figure.png", "panels_rt"),
        ("panels/caps_regression_rt_*.png", "rt_caps_regression"),
        ("panels/speed_vs_rt_*.png", "rt_speed"),
        # Confidence
        ("caps_analysis/slider.response_by_*_caps.png", "conf_caps"),
        ("panels/slider.response_caps_panel_figure.png", "panels_conf"),
        ("panels/caps_regression_confidence_*.png", "conf_caps_regression"),
        ("panels/speed_vs_confidence_*.png", "conf_speed"),
        # Other panels
        ("panels/panel_*.png", "panels_error"),  # General overview panels
    ]

    moved_count = 0
    skipped_count = 0

    print("\n" + "=" * 80)
    print("REORGANIZING OUTPUT FILES")
    print("=" * 80)
    print()

    for pattern, dest_key in mappings:
        # Find matching files
        pattern_path = figures_dir / pattern
        parent_dir = pattern_path.parent
        glob_pattern = pattern_path.name

        if not parent_dir.exists():
            continue

        matching_files = list(parent_dir.glob(glob_pattern))

        for old_file in matching_files:
            if not old_file.is_file():
                continue

            new_file = organizer.get_file_path(dest_key, old_file.name)

            if old_file == new_file:
                # Already in correct location
                continue

            # Check if destination exists
            if new_file.exists():
                if dry_run:
                    print(f"[SKIP] Would skip (exists): {old_file.name}")
                    print(f"       -> {new_file.relative_to(figures_dir)}")
                skipped_count += 1
                continue

            if dry_run:
                print(f"[MOVE] {old_file.relative_to(figures_dir)}")
                print(f"    -> {new_file.relative_to(figures_dir)}")
            else:
                # Move file
                shutil.move(str(old_file), str(new_file))
                print(f"[OK] Moved: {old_file.name} -> {dest_key}/")

            moved_count += 1

    print()
    print("=" * 80)
    print(f"Summary: {moved_count} files moved, {skipped_count} skipped")
    if dry_run:
        print("[DRY RUN] No files were actually moved")
    print("=" * 80)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Reorganize analysis output files")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print actions without executing them"
    )
    args = parser.parse_args()

    # Get figures directory
    from analysis_config import AnalysisConfig

    config = AnalysisConfig()

    reorganize_files(config.FIGURES_DIR, dry_run=args.dry_run)

    if not args.dry_run:
        # Create README
        from output_organization import create_readme

        create_readme(config.FIGURES_DIR)
        print(f"\n[OK] Created README: {config.FIGURES_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
