"""
Analysis Pipeline Configuration for V4
======================================

Configuration file for v4 human behavioral data analysis pipeline.
Linked to physicsTask/config/config_v4.json for trial structure and subconditions.

Key differences from v2:
- Uses 3 scales: CAPS, PDI, and SPQ (added SPQ)
- Disables RT plots (v4 uses pre-collision occlusion, incomparable to v2)
- Loads subconditions from task config file
- Points to v4 data and figure directories

Usage:
    from analysis_config_v4 import AnalysisConfigV4
    config = AnalysisConfigV4()

    # Access settings
    print(config.METRICS)
    print(config.SUBCONDITIONS)
    print(config.INCLUDE_RT_PLOTS)

Author: AM
Created: 2025-01-06
"""

from __future__ import annotations

import json
from pathlib import Path


class AnalysisConfigV4:
    """Configuration for v4 human data analysis pipeline."""


    # Project root (three levels up from this file)
    PROJECT_ROOT = Path(__file__).parent.parent.parent

    # Task configuration (source of truth for subconditions)
    TASK_CONFIG_FILE = PROJECT_ROOT / "physicsTask/config/config_v4.json"

    # Input data files
    DATA_FILE = PROJECT_ROOT / "data/human_v4/human_data_cleaned.csv"
    CAPS_FILE = PROJECT_ROOT / "data/human_v4/caps_scale.csv"
    PDI_FILE = PROJECT_ROOT / "data/human_v4/pdi_scale.csv"
    SPQ_FILE = PROJECT_ROOT / "data/human_v4/spq_scale.csv"

    # Output directories
    OUTPUT_DIR = PROJECT_ROOT / "data/human_v4"
    FIGURES_DIR = PROJECT_ROOT / "figures/v4"
    PANELS_DIR = PROJECT_ROOT / "figures/v4/panels"
    CAPS_DIR = PROJECT_ROOT / "figures/v4/caps"
    PDI_DIR = PROJECT_ROOT / "figures/v4/pdi"
    SPQ_DIR = PROJECT_ROOT / "figures/v4/spq"
    COMBINED_SCALES_DIR = PROJECT_ROOT / "figures/v4/combined_scales"
    QC_REPORT_DIR = PROJECT_ROOT / "reports/v4"

    # Output files
    OUTPUT_PERFORMANCE = OUTPUT_DIR / "behav_data_aggregated_by_condition.csv"
    OUTPUT_STATS = OUTPUT_DIR / "statistical_tests_results.csv"
    QC_REPORT_HTML = QC_REPORT_DIR / "data_quality_report.html"
    ANALYSIS_SUMMARY = OUTPUT_DIR / "ANALYSIS_SUMMARY.md"


    # Primary behavioral metrics to analyze
    METRICS = {
        "error_from_physics": {
            "label": "Error from Physics",
            "description": "Normalized bias toward physics-aligned endpoint (unbounded, typically [-1, 1])",
            "reference_lines": [0, 1],  # 0 = at violating, 1 = at aligned (perfect)
            "reference_line_styles": ["--", ":"],
            "reference_line_colors": ["red", "green"],
            "reference_line_labels": [
                "At violating endpoint",
                "Perfect physics alignment",
            ],
            "y_label_suffix": "",
            "conditions_using_directional": ["egress", "mass", "size"],
            "conditions_using_midpoint": ["temporal", "overlap"],
        },
        "abs_error_from_physics": {
            "label": "Absolute Error from Physics",
            "description": "Absolute value of normalized bias (always positive)",
            "reference_lines": [0],
            "reference_line_styles": ["--"],
            "reference_line_colors": ["green"],
            "reference_line_labels": ["Perfect alignment"],
            "y_label_suffix": "",
            "conditions_using_directional": ["egress", "mass", "size"],
            "conditions_using_midpoint": ["temporal", "overlap"],
        },
    }

    # Confidence metric
    CONFIDENCE_METRIC = "slider.response"

    CONFIDENCE_METRICS = {
        "slider.response": {
            "label": "Confidence Rating",
            "description": "Self-reported confidence in prediction (0-100 scale)",
            "unit": "rating",
            "reference_line": "median",
            "reference_line_color": "purple",
            "reference_line_style": "--",
        }
    }

    # Speed metrics (if present in v4)
    SPEED_METRICS = {
        "speed_fps": {
            "label": "Object Speed",
            "description": "Initial speed of moving object (units/second)",
            "unit": "units/s",
            "reference_line": "median",
            "reference_line_color": "orange",
            "reference_line_style": "--",
        }
    }

    # RT metrics disabled for v4 (pre-collision occlusion incompatible with v2)
    INCLUDE_RT_PLOTS = False
    RT_METRICS = {}  # Empty - no RT analysis for v4


    # Subconditions loaded from task config (fallback if file not found)
    SUBCONDITIONS = ["overlap", "egress", "temporal", "mass", "size"]

    # Additional grouping variables
    BLOCK_VAR = "block_type"
    TRIAL_VAR = "PhysicsBlock.thisTrialN"
    PARTICIPANT_VAR = "participant"

    # CAPS grouping
    CAPS_VAR = "caps_group"
    CAPS_SPLIT_METHOD = "tertile"
    CAPS_GROUPS = ["Low CAPS", "Medium CAPS", "High CAPS"]

    # PDI grouping
    PDI_VAR = "pdi_group"
    PDI_SPLIT_METHOD = "tertile"
    PDI_GROUPS = ["Low PDI", "Medium PDI", "High PDI"]

    # SPQ grouping (newly added for v4)
    SPQ_VAR = "spq_group"
    SPQ_SPLIT_METHOD = "tertile"
    SPQ_GROUPS = ["Low SPQ", "Medium SPQ", "High SPQ"]


    # Outlier removal
    OUTLIER_THRESHOLD = 3.0
    ERROR_OUTLIER_THRESHOLD = 2.5
    RT_OUTLIER_THRESHOLD = 2.5
    OUTLIER_METRICS = ["error", "error_from_physics", "slider.response", "slider.rt"]
    OUTLIER_PER_SUBCONDITION = True

    # Trial count exclusions
    MIN_TRIALS_PER_PARTICIPANT = 20

    # Accuracy-based exclusions (optional)
    MIN_ACCURACY = None
    ACCURACY_METRIC = "error_from_physics"


    # Significance levels
    ALPHA = 0.05
    ALPHA_BONFERRONI = 0.05

    # Post-hoc correction method
    POSTHOC_METHOD = "bonferroni"

    # Effect size thresholds (Cohen's d)
    EFFECT_SIZE_SMALL = 0.2
    EFFECT_SIZE_MEDIUM = 0.5
    EFFECT_SIZE_LARGE = 0.8

    # Significance markers for plots
    SIG_MARKERS = {
        "p < 0.001": "***",
        "p < 0.01": "**",
        "p < 0.05": "*",
        "p >= 0.05": "ns",
    }


    # Figure settings
    DPI = 300
    FORMAT = "png"

    # Figure sizes
    FIGSIZE_SINGLE = (8, 6)
    FIGSIZE_2x2 = (12, 10)
    FIGSIZE_2x3 = (15, 10)
    FIGSIZE_3x3 = (15, 12)

    # Grid spacing
    HSPACE = 0.3
    WSPACE = 0.3

    # Color palettes
    COLOR_PALETTE_MAIN = "viridis"
    COLOR_PALETTE_CAPS = "Set2"
    COLOR_PALETTE_PDI = "Set1"
    COLOR_PALETTE_SPQ = "Set3"  # New palette for SPQ
    COLOR_PALETTE_COMBINED = "viridis"  # Color palette for combined psychometric scale
    COLOR_PALETTE_SUBCOND = "tab10"

    # Error bar settings
    ERROR_BAR_CAPSIZE = 5
    ERROR_BAR_CAPTHICK = 2
    ERROR_BAR_ALPHA = 0.7

    # Confidence interval type
    CI_TYPE = "sem"
    CI_MULTIPLIERS = {"sem": 1.0, "95ci": 1.96, "std": 1.0}

    # Scatter plot settings
    SCATTER_ALPHA = 0.6
    SCATTER_SIZE = 50

    # Histogram settings
    HIST_BINS = 30
    HIST_ALPHA = 0.7
    HIST_EDGECOLOR = "black"

    # Reference line settings
    REF_LINE_ALPHA = 0.5
    REF_LINE_LINEWIDTH = 1.5

    # Significance marker settings
    SIG_MARKER_FONTSIZE = 12
    SIG_BRACKET_HEIGHT = 0.05
    SIG_BRACKET_LINEWIDTH = 1.5

    # Plot type settings
    PLOT_TYPE = "box"
    VIOLIN_INNER = "quartile"
    STRIP_ALPHA = 0.3
    STRIP_SIZE = 3


    # Which panels to generate (no RT analysis for v4)
    PANELS_TO_GENERATE = [
        "performance_overview",
        "caps_analysis",
        "pdi_analysis",
        "spq_analysis",  # New panel for SPQ
        "subcondition_interactions",
        "block_effects",
        "error_metrics_grid",
    ]


    QC_SECTIONS = [
        "summary_statistics",
        "exclusion_breakdown",
        "data_distributions",
        "outlier_detection",
        "participant_summary",
        "trial_completion_rates",
    ]

    QC_PLOT_DPI = 150
    QC_PLOT_FORMAT = "png"


    @classmethod
    def load_task_config(cls) -> dict:
        """
        Load task configuration file to get subconditions.

        Returns
        -------
            Dictionary containing task configuration
        """
        if not cls.TASK_CONFIG_FILE.exists():
            print(f"[WARNING] Task config not found: {cls.TASK_CONFIG_FILE}")
            print(f"[WARNING] Using fallback subconditions: {cls.SUBCONDITIONS}")
            return {}

        with open(cls.TASK_CONFIG_FILE) as f:
            config = json.load(f)

        # Update subconditions from config
        if "conditions" in config:
            cls.SUBCONDITIONS = list(config["conditions"].keys())
            print(f"Loaded subconditions from task config: {cls.SUBCONDITIONS}")

        return config

    @classmethod
    def get_metric_config(cls, metric_name: str) -> dict:
        """Get configuration for a specific metric."""
        if metric_name in cls.METRICS:
            return cls.METRICS[metric_name]
        else:
            raise ValueError(f"Unknown metric: {metric_name}")

    @classmethod
    def get_y_label(cls, metric_name: str, condition: str = None) -> str:
        """
        Generate y-axis label with appropriate suffix.

        Args:
            metric_name: Name of metric
            condition: Subcondition name (optional)

        Returns
        -------
            Formatted y-axis label string
        """
        config = cls.get_metric_config(metric_name)
        base_label = config["label"]
        suffix = config.get("y_label_suffix", "")

        # Add condition-specific context
        if condition and metric_name == "error_from_physics":
            if condition in config.get("conditions_using_directional", []):
                suffix = "(directional mode)"
            elif condition in config.get("conditions_using_midpoint", []):
                suffix = "(midpoint mode)"

        if suffix:
            return f"{base_label} {suffix}"
        else:
            return base_label

    @classmethod
    def get_ci_label(cls) -> str:
        """Get label for confidence interval type."""
        ci_labels = {"sem": "SEM", "95ci": "95% CI", "std": "SD"}
        return ci_labels.get(cls.CI_TYPE, cls.CI_TYPE.upper())

    @classmethod
    def get_significance_marker(cls, p_value: float) -> str:
        """Get significance marker for a p-value."""
        if p_value < 0.001:
            return "***"
        elif p_value < 0.01:
            return "**"
        elif p_value < 0.05:
            return "*"
        else:
            return "ns"

    @classmethod
    def ensure_directories(cls):
        """Create all output directories if they don't exist."""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        cls.PANELS_DIR.mkdir(parents=True, exist_ok=True)
        cls.CAPS_DIR.mkdir(parents=True, exist_ok=True)
        cls.PDI_DIR.mkdir(parents=True, exist_ok=True)
        cls.SPQ_DIR.mkdir(parents=True, exist_ok=True)
        cls.COMBINED_SCALES_DIR.mkdir(parents=True, exist_ok=True)
        cls.QC_REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Create singleton instance
config = AnalysisConfigV4()


def get_config() -> AnalysisConfigV4:
    """Get the global configuration instance."""
    return config


if __name__ == "__main__":
    # Test configuration
    print("=" * 80)
    print("V4 ANALYSIS CONFIGURATION TEST")
    print("=" * 80)
    print()

    print("File Paths:")
    print(f"  Task config: {config.TASK_CONFIG_FILE}")
    print(f"  Data file: {config.DATA_FILE}")
    print(f"  Figures dir: {config.FIGURES_DIR}")
    print()

    print("Loading task configuration...")
    task_config = config.load_task_config()
    print()

    print("Metrics:")
    for metric, conf in config.METRICS.items():
        print(f"  {metric}: {conf['label']}")
    print()

    print("RT Analysis:")
    print(f"  INCLUDE_RT_PLOTS: {config.INCLUDE_RT_PLOTS}")
    print("  (RT disabled for v4 - pre-collision occlusion incompatible with v2)")
    print()

    print("Subconditions:")
    print(f"  {', '.join(config.SUBCONDITIONS)}")
    print()

    print("Scales:")
    print(f"  CAPS: {', '.join(config.CAPS_GROUPS)}")
    print(f"  PDI: {', '.join(config.PDI_GROUPS)}")
    print(f"  SPQ: {', '.join(config.SPQ_GROUPS)} (NEW for v4)")
    print()

    print("Quality Control:")
    print(f"  Outlier threshold: {config.OUTLIER_THRESHOLD} SD")
    print(f"  Min trials: {config.MIN_TRIALS_PER_PARTICIPANT}")
    print()

    print("Configuration test complete!")
    print("=" * 80)
