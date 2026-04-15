"""
Output Organization Module
===========================

Defines and manages the output directory structure for analysis plots.

Directory Structure:
--------------------

figures/v2/
├── 01_error_from_physics/
│   ├── 01_by_subcondition/       # Error by overlap/egress/temporal/mass/size
│   ├── 02_caps_analysis/         # Error split by CAPS groups
│   ├── 03_caps_regressions/      # CAPS score vs error (scatter plots)
│   └── 04_speed_effects/         # Speed (x-axis) vs error (y-axis)
├── 02_reaction_time/
│   ├── 01_by_subcondition/       # RT distributions and by condition
│   ├── 02_caps_analysis/         # RT split by CAPS groups
│   ├── 03_caps_regressions/      # CAPS score vs RT (scatter plots)
│   └── 04_speed_effects/         # Speed (x-axis) vs RT (y-axis)
├── 03_confidence/
│   ├── 01_by_subcondition/       # Confidence by condition
│   ├── 02_caps_analysis/         # Confidence split by CAPS groups
│   ├── 03_caps_regressions/      # CAPS score vs confidence (scatter plots)
│   └── 04_speed_effects/         # Speed (x-axis) vs confidence (y-axis)
├── 04_panels/                    # Multi-panel overview figures
│   ├── error_panels/             # 4-panel error summaries
│   ├── rt_panels/                # 4-panel RT summaries
│   ├── confidence_panels/        # 4-panel confidence summaries
│   └── speed_panels/             # Grid plots showing speed effects
└── 00_quality_control/           # QC reports and distribution plots

Organization Principles:
------------------------
1. Primary organization by METRIC (error, RT, confidence)
2. Secondary organization by ANALYSIS TYPE (subcondition, CAPS, speed)
3. Numbered prefixes (00-04) for logical ordering
4. Descriptive folder names indicating content

Author: AM
Last Updated: 2025-01-27
"""

from __future__ import annotations

from pathlib import Path


class OutputOrganizer:
    """Manages output directory structure for analysis plots."""

    def __init__(self, base_dir: Path):
        """
        Initialize output organizer.

        Args:
            base_dir: Base directory for all figures (e.g., 'figures/v2')
        """
        self.base_dir = Path(base_dir)

        # Define directory structure
        self.dirs = {
            # Quality control
            "qc": self.base_dir / "00_quality_control",
            # Error from physics
            "error_by_subcond": self.base_dir
            / "01_error_from_physics"
            / "01_by_subcondition",
            "error_caps": self.base_dir / "01_error_from_physics" / "02_caps_analysis",
            "error_caps_regression": self.base_dir
            / "01_error_from_physics"
            / "03_caps_regressions",
            "error_speed": self.base_dir / "01_error_from_physics" / "04_speed_effects",
            # Reaction time
            "rt_by_subcond": self.base_dir / "02_reaction_time" / "01_by_subcondition",
            "rt_caps": self.base_dir / "02_reaction_time" / "02_caps_analysis",
            "rt_caps_regression": self.base_dir
            / "02_reaction_time"
            / "03_caps_regressions",
            "rt_speed": self.base_dir / "02_reaction_time" / "04_speed_effects",
            # Confidence
            "conf_by_subcond": self.base_dir / "03_confidence" / "01_by_subcondition",
            "conf_caps": self.base_dir / "03_confidence" / "02_caps_analysis",
            "conf_caps_regression": self.base_dir
            / "03_confidence"
            / "03_caps_regressions",
            "conf_speed": self.base_dir / "03_confidence" / "04_speed_effects",
            # Panels
            "panels_error": self.base_dir / "04_panels" / "error_panels",
            "panels_rt": self.base_dir / "04_panels" / "rt_panels",
            "panels_conf": self.base_dir / "04_panels" / "confidence_panels",
            "panels_speed": self.base_dir / "04_panels" / "speed_panels",
        }

    def create_all_dirs(self):
        """Create all output directories if they don't exist."""
        for dir_path in self.dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)

    def get_path(self, key: str) -> Path:
        """
        Get path for a specific directory key.

        Args:
            key: Directory key (e.g., 'error_caps', 'rt_speed')

        Returns
        -------
            Path object for the directory
        """
        if key not in self.dirs:
            raise ValueError(
                f"Unknown directory key: {key}. Available: {list(self.dirs.keys())}"
            )
        return self.dirs[key]

    def get_all_dirs(self) -> dict[str, Path]:
        """Get dictionary of all directory paths."""
        return self.dirs.copy()

    def get_file_path(self, key: str, filename: str) -> Path:
        """
        Get full file path within a specific directory.

        Args:
            key: Directory key
            filename: Name of the file

        Returns
        -------
            Full path to the file
        """
        return self.get_path(key) / filename

    def print_structure(self):
        """Print the directory structure for documentation."""
        print("=" * 80)
        print("OUTPUT DIRECTORY STRUCTURE")
        print("=" * 80)
        print()

        # Group by top-level directory
        structure = {}
        for key, path in self.dirs.items():
            parts = path.relative_to(self.base_dir).parts
            if len(parts) > 0:
                top_level = parts[0]
                if top_level not in structure:
                    structure[top_level] = []
                structure[top_level].append((key, path.relative_to(self.base_dir)))

        # Print grouped structure
        print(f"{self.base_dir}/")
        for top_level in sorted(structure.keys()):
            print(f"├── {top_level}/")
            for key, rel_path in sorted(structure[top_level]):
                if len(rel_path.parts) > 1:
                    subdir = " / ".join(rel_path.parts[1:])
                    print(f"│   └── {subdir}/  [{key}]")
            print()

        print("=" * 80)


def create_readme(base_dir: Path):
    """
    Create a README.md file documenting the directory structure.

    Args:
        base_dir: Base directory for figures
    """
    readme_content = """# Analysis Figures Directory Structure

This directory contains all generated analysis figures organized by metric and analysis type.

## Directory Organization

### 00_quality_control/
Data quality reports and distribution plots
- QC reports (HTML)
- Distribution histograms

### 01_error_from_physics/
Analysis of error from physics metric (primary dependent variable)

- **01_by_subcondition/**: Error plotted separately for each subcondition (overlap, egress, temporal, mass, size)
- **02_caps_analysis/**: Error split by CAPS groups (Low, Medium, High)
- **03_caps_regressions/**: CAPS score (x-axis) vs error (y-axis) scatter plots with regression lines
- **04_speed_effects/**: Object speed (x-axis) vs error (y-axis) scatter plots by CAPS group

### 02_reaction_time/
Analysis of reaction time (RT) from last occlusion frame to response

- **01_by_subcondition/**: RT distributions and comparisons across subconditions
- **02_caps_analysis/**: RT split by CAPS groups
- **03_caps_regressions/**: CAPS score vs RT scatter plots with regression lines
- **04_speed_effects/**: Object speed vs RT scatter plots by CAPS group

### 03_confidence/
Analysis of confidence ratings (slider response)

- **01_by_subcondition/**: Confidence ratings across subconditions
- **02_caps_analysis/**: Confidence split by CAPS groups
- **03_caps_regressions/**: CAPS score vs confidence scatter plots with regression lines
- **04_speed_effects/**: Object speed vs confidence scatter plots by CAPS group

### 04_panels/
Multi-panel overview figures combining multiple perspectives

- **error_panels/**: 4-panel summaries of error analysis
- **rt_panels/**: 4-panel summaries of RT analysis
- **confidence_panels/**: 4-panel summaries of confidence analysis
- **speed_panels/**: Grid plots showing speed effects across all subconditions

## File Naming Conventions

### By Subcondition
- `{metric}_by_{subcondition}_line.png`: Line plot with error bars
- `{metric}_by_{subcondition}_box.png`: Box plot

### CAPS Analysis
- `{metric}_by_{subcondition}_caps.png`: Metric split by CAPS groups for one subcondition
- `{metric}_by_mass_size_caps.png`: Combined mass/size plot with CAPS groups

### CAPS Regressions
- `caps_regression_{metric}_{subcondition}.png`: CAPS score vs metric for one subcondition

### Speed Effects
- `speed_vs_{metric}_{subcondition}.png`: Speed vs metric for one subcondition with CAPS groups
- `speed_vs_{metric}_grid.png`: Grid showing all subconditions

### Panels
- `{metric}_caps_panel_figure.png`: 4-panel overview (overlap, egress, temporal, mass/size)
- `panel_{N}_{description}.png`: Multi-panel overview figures

## Metrics

- **error_from_physics**: Normalized bias toward physics-aligned endpoint (unbounded, typically [-1, 1])
  - 0 = at violating endpoint
  - 1 = perfect physics alignment

- **mouse_physics.time**: Reaction time from last occlusion frame to mouse click (seconds)

- **slider.response**: Confidence rating (0-100 scale)

## Subconditions

- **overlap**: Spatial overlap manipulation
- **egress**: Object emergence angle manipulation
- **temporal**: Temporal synchrony manipulation
- **mass**: Object mass manipulation
- **size**: Object size manipulation

## CAPS Groups

Participants split into three groups based on Conspiracy Beliefs Scale (CAPS):
- **Low CAPS**: Bottom 25% (quartile method)
- **Medium CAPS**: Middle 50%
- **High CAPS**: Top 25%

## Generated

Last updated: 2025-01-27
Pipeline: analyze_human_data_streamlined.py
"""

    readme_path = base_dir / "README.md"
    readme_path.write_text(readme_content)
    print(f"Created README: {readme_path}")


if __name__ == "__main__":
    # Test the organization
    from analysis_config import AnalysisConfig

    config = AnalysisConfig()

    organizer = OutputOrganizer(config.FIGURES_DIR)
    organizer.print_structure()

    # Create directories
    organizer.create_all_dirs()
    print("\n[OK] All directories created")

    # Create README
    create_readme(config.FIGURES_DIR)
