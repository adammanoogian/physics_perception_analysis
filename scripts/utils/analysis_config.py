"""Analysis pipeline configuration for V5 human behavioral data."""

from __future__ import annotations

import json
from pathlib import Path


class AnalysisConfig:
    """Configuration for V5 human data analysis pipeline."""

    PROJECT_ROOT = Path(__file__).parent.parent.parent

    # V5 data paths
    DATA_FILE = PROJECT_ROOT / "data/human_v5/human_data_filtered.csv"
    OUTPUT_DIR = PROJECT_ROOT / "data/human_v5"
    FIGURES_DIR = PROJECT_ROOT / "figures/v5"
    QC_REPORT_DIR = PROJECT_ROOT / "reports/v5"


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

    # Empty stubs for legacy references in scale_plotting / analysis_utils
    RT_METRICS: dict = {}
    SPEED_METRICS: dict = {}

    # Subconditions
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

    # CRITICAL: Use these column names for all scale analyses
    # DO NOT use total_pdi_score or total_caps_score (endorsement only)

    SCALE_COLUMNS = {
        "pdi": {
            "grand_total": "pdi_grand_total",  # ALWAYS USE THIS (0-134 range)
            "endorsement": "pdi_yesno_score",  # Endorsement count only (0-21)
            "subscales": [
                "pdi_distress_score",
                "pdi_preoccupation_score",
                "pdi_conviction_score",
            ],
            "description": "PDI Grand Total = endorsement + distress + preoccupation + conviction",
        },
        "spq": {
            "grand_total": "total_spq_score",  # SPQ is correct as-is (12-104 range)
            "description": "SPQ Total Score (sum of all items)",
        },
        "caps": {
            "grand_total": "caps_grand_total",  # ALWAYS USE THIS (0-164 range)
            "endorsement": "caps_yesno_score",  # Endorsement count only (0-32)
            "subscales": [
                "caps_distress_score",
                "caps_intensity_score",
                "caps_frequency_score",
            ],
            "description": "CAPS Grand Total = endorsement + distress + intensity + frequency",
        },
    }

    # Convenience column names for quick reference
    PDI_TOTAL_COL = "pdi_grand_total"
    SPQ_TOTAL_COL = "total_spq_score"
    CAPS_TOTAL_COL = "caps_grand_total"


    # Preprocessing quality filters (applied by 01.6_apply_quality_filters.py)
    # Option 1: Remove high-variability participants
    PARTICIPANT_SD_MULTIPLIER = 2.0  # Remove participants with SD > 2x median
    # Option 4: Remove trial-level outliers per subcondition
    TRIAL_OUTLIER_THRESHOLD_PREPROCESS = (
        2.5  # Remove trials > 2.5 SD within subcondition
    )

    # Outlier removal (plotting stage)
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


    # Preset configurations for different use cases
    # NOTE: Font sizes increased by 50% on 2026-01-07 for better readability
    FIGURE_PRESETS = {
        "publication": {
            "dpi": 300,
            "format": "png",
            "font_family": "Arial",
            "font_size_title": 21,  # 14 * 1.5
            "font_size_label": 18,  # 12 * 1.5
            "font_size_tick": 15,  # 10 * 1.5
            "font_size_legend": 15,  # 10 * 1.5
            "font_size_annotation": 14,  # 9 * 1.5 (rounded)
            "line_width": 2.0,
            "marker_size": 8,
            "figsize_single": (6, 4.5),
            "figsize_wide": (8, 4),
            "figsize_2x2": (10, 8),
            "figsize_2x3": (12, 8),
            "figsize_3x2": (10, 12),
            "figsize_panel": (14, 10),
            "tight_layout": True,
            "savefig_bbox": "tight",
            "savefig_pad": 0.1,
        },
        "exploratory": {
            "dpi": 150,
            "format": "png",
            "font_family": "sans-serif",
            "font_size_title": 18,  # 12 * 1.5
            "font_size_label": 15,  # 10 * 1.5
            "font_size_tick": 14,  # 9 * 1.5 (rounded)
            "font_size_legend": 14,  # 9 * 1.5 (rounded)
            "font_size_annotation": 12,  # 8 * 1.5
            "line_width": 1.5,
            "marker_size": 6,
            "figsize_single": (8, 6),
            "figsize_wide": (10, 5),
            "figsize_2x2": (12, 10),
            "figsize_2x3": (15, 10),
            "figsize_3x2": (12, 15),
            "figsize_panel": (16, 12),
            "tight_layout": True,
            "savefig_bbox": "tight",
            "savefig_pad": 0.2,
        },
        "presentation": {
            "dpi": 200,
            "format": "png",
            "font_family": "Arial",
            "font_size_title": 27,  # 18 * 1.5
            "font_size_label": 21,  # 14 * 1.5
            "font_size_tick": 18,  # 12 * 1.5
            "font_size_legend": 18,  # 12 * 1.5
            "font_size_annotation": 17,  # 11 * 1.5 (rounded)
            "line_width": 2.5,
            "marker_size": 10,
            "figsize_single": (10, 7),
            "figsize_wide": (12, 6),
            "figsize_2x2": (14, 12),
            "figsize_2x3": (18, 12),
            "figsize_3x2": (14, 18),
            "figsize_panel": (18, 14),
            "tight_layout": True,
            "savefig_bbox": "tight",
            "savefig_pad": 0.15,
        },
    }

    # Darker colors = larger physics violation
    # Used for regression subpanels showing different manipulation levels

    VIOLATION_COLORS = {
        # Egress: lighter = small deviation, darker = large deviation
        "egress": {
            -15.0: "#08306b",  # Darkest blue (largest negative deviation)
            -7.5: "#2171b5",
            -4.5: "#6baed6",
            0: "#c6dbef",  # Lightest (no deviation)
            4.5: "#fc9272",
            7.5: "#de2d26",
            15.0: "#67000d",  # Darkest red (largest positive deviation)
        },
        # Overlap: lighter = baseline, darker = more overlap reduction
        "overlap": {
            1.0: "#c7e9c0",  # Lightest (baseline)
            0.75: "#74c476",
            0.5: "#31a354",
            0.25: "#006d2c",  # Darkest (most reduction)
        },
        # Temporal: lighter = baseline, darker = more delay
        "temporal": {
            0: "#f7fcf5",  # Lightest (no delay)
            2: "#c7e9c0",
            5: "#74c476",
            10: "#31a354",
            20: "#006d2c",  # Darkest (most delay)
        },
        # Mass: lighter = baseline, darker = more deviation
        "mass": {
            1.0: "#f7f7f7",  # Lightest (baseline)
            0.6: "#969696",
            1.4: "#525252",  # Darkest
        },
        # Size: lighter = baseline, darker = more deviation
        "size": {
            1.0: "#f7f7f7",  # Lightest (baseline)
            0.71: "#969696",
            1.3: "#525252",  # Darkest
        },
    }

    # Generic magnitude color map (for any numeric scale)
    @classmethod
    def get_violation_color(cls, subcondition: str, level: float) -> str:
        """
        Get color for a specific manipulation level.

        Args:
            subcondition: Name of subcondition (egress, overlap, etc.)
            level: Numeric level value

        Returns
        -------
            Hex color string
        """
        if subcondition not in cls.VIOLATION_COLORS:
            return "#666666"  # Default gray

        colors = cls.VIOLATION_COLORS[subcondition]

        # Find closest level
        if level in colors:
            return colors[level]
        else:
            # Find nearest
            levels = sorted(colors.keys(), key=lambda x: abs(x - level))
            return colors[levels[0]]

    @classmethod
    def get_violation_colormap(cls, subcondition: str, levels: list) -> list:
        """
        Get list of colors for multiple levels, ordered by magnitude.

        Args:
            subcondition: Name of subcondition
            levels: List of numeric levels

        Returns
        -------
            List of hex color strings
        """
        return [cls.get_violation_color(subcondition, level) for level in levels]

    # Default preset to use
    ACTIVE_PRESET = "exploratory"

    # Color schemes for different contexts
    COLOR_SCHEMES = {
        "default": {
            "primary": "#1f77b4",
            "secondary": "#ff7f0e",
            "tertiary": "#2ca02c",
            "error": "#d62728",
            "warning": "#bcbd22",
            "neutral": "#7f7f7f",
            "background": "#ffffff",
            "grid": "#e0e0e0",
        },
        "colorblind_safe": {
            "primary": "#0072B2",
            "secondary": "#E69F00",
            "tertiary": "#009E73",
            "error": "#D55E00",
            "warning": "#F0E442",
            "neutral": "#999999",
            "background": "#ffffff",
            "grid": "#e0e0e0",
        },
        "grayscale": {
            "primary": "#333333",
            "secondary": "#666666",
            "tertiary": "#999999",
            "error": "#000000",
            "warning": "#cccccc",
            "neutral": "#808080",
            "background": "#ffffff",
            "grid": "#d0d0d0",
        },
    }

    # Active color scheme
    ACTIVE_COLOR_SCHEME = "colorblind_safe"

    # Endpoint reference line styling
    ENDPOINT_LINE_STYLES = {
        "violating": {
            "color": "black",
            "linestyle": "--",
            "linewidth": 1.5,
            "alpha": 0.7,
            "label": "Violating Endpoint (0)",
        },
        "aligned": {
            "color": "#1f77b4",
            "linestyle": "-",
            "linewidth": 2.0,
            "alpha": 0.8,
            "label": "Aligned Endpoint",
        },
    }

    # Reusable colour/style constants for half-eye and posterior figures.
    # Usage: from analysis_config import AnalysisConfig as cfg
    #        color = cfg.POSTERIOR_THEME['credible']

    POSTERIOR_THEME = {
        # Credibility highlight
        "credible": "#6a51a3",  # purple — P > threshold
        "neutral": "#999999",  # grey   — not credible
        "threshold": 0.95,  # credibility threshold
        # Outcome title colours
        "error": "#d62728",  # directional error (red)
        "confidence": "#1f77b4",  # confidence (blue)
        # Half-eye geometry
        "kde_alpha": 0.40,
        "kde_linewidth": 0.8,
        "kde_height": 0.35,  # max KDE height in data coords
        "ci95_linewidth": 1.2,
        "ci80_linewidth": 3.0,
        "point_size": 6,
        "point_edgewidth": 1.5,
        "point_offset": -0.06,  # y-offset for interval below KDE
        # Reference line
        "refline_color": "gray",
        "refline_style": "--",
        "refline_alpha": 0.6,
        "refline_width": 1.5,
        # Figure size: (width, height_per_level)
        "fig_width": 7,
        "fig_height_per_level": 1.3,
        "fig_min_height": 3.0,
        # Font sizes
        "title_fontsize": 13,
        "label_fontsize": 11,
        "tick_fontsize": 11,
        "annot_fontsize": 9,
        # SVG: always use editable text
        "svg_fonttype": "none",
    }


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


    TASK_CONFIG_FILE = PROJECT_ROOT / "data/task_v5/config_v5.json"

    @classmethod
    def load_task_config(cls) -> dict:
        """Load task configuration file to get subconditions."""
        if not cls.TASK_CONFIG_FILE.exists():
            return {}

        with open(cls.TASK_CONFIG_FILE) as f:
            config = json.load(f)

        if "conditions" in config:
            cls.SUBCONDITIONS = list(config["conditions"].keys())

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
    def get_figure_preset(cls, preset_name: str = None) -> dict:
        """
        Get figure configuration preset.

        Args:
            preset_name: Name of preset ('publication', 'exploratory', 'presentation')
                        If None, uses ACTIVE_PRESET

        Returns
        -------
            Dictionary with figure configuration settings
        """
        preset = preset_name or cls.ACTIVE_PRESET
        if preset not in cls.FIGURE_PRESETS:
            raise ValueError(
                f"Unknown preset: {preset}. Available: {list(cls.FIGURE_PRESETS.keys())}"
            )
        return cls.FIGURE_PRESETS[preset]

    @classmethod
    def get_color_scheme(cls, scheme_name: str = None) -> dict:
        """
        Get color scheme configuration.

        Args:
            scheme_name: Name of scheme ('default', 'colorblind_safe', 'grayscale')
                        If None, uses ACTIVE_COLOR_SCHEME

        Returns
        -------
            Dictionary with color definitions
        """
        scheme = scheme_name or cls.ACTIVE_COLOR_SCHEME
        if scheme not in cls.COLOR_SCHEMES:
            raise ValueError(
                f"Unknown scheme: {scheme}. Available: {list(cls.COLOR_SCHEMES.keys())}"
            )
        return cls.COLOR_SCHEMES[scheme]

    @classmethod
    def apply_figure_preset(cls, preset_name: str = None):
        """
        Apply figure preset to matplotlib rcParams.

        Args:
            preset_name: Name of preset to apply. If None, uses ACTIVE_PRESET
        """
        import matplotlib.pyplot as plt

        preset = cls.get_figure_preset(preset_name)

        plt.rcParams.update(
            {
                "figure.dpi": preset["dpi"],
                "savefig.dpi": preset["dpi"],
                "font.family": preset["font_family"],
                "axes.titlesize": preset["font_size_title"],
                "axes.labelsize": preset["font_size_label"],
                "xtick.labelsize": preset["font_size_tick"],
                "ytick.labelsize": preset["font_size_tick"],
                "legend.fontsize": preset["font_size_legend"],
                "lines.linewidth": preset["line_width"],
                "lines.markersize": preset["marker_size"],
                "figure.constrained_layout.use": preset["tight_layout"],
            }
        )

    @classmethod
    def get_figsize(cls, size_type: str = "single", preset_name: str = None) -> tuple:
        """
        Get figure size for a given type.

        Args:
            size_type: Type of figure ('single', 'wide', '2x2', '2x3', '3x2', 'panel')
            preset_name: Preset to use. If None, uses ACTIVE_PRESET

        Returns
        -------
            Tuple of (width, height) in inches
        """
        preset = cls.get_figure_preset(preset_name)
        size_key = f"figsize_{size_type}"
        if size_key not in preset:
            raise ValueError(
                f"Unknown size type: {size_type}. Available: single, wide, 2x2, 2x3, 3x2, panel"
            )
        return preset[size_key]

    @classmethod
    def get_endpoint_style(cls, endpoint_type: str) -> dict:
        """
        Get styling for endpoint reference lines.

        Args:
            endpoint_type: 'violating' or 'aligned'

        Returns
        -------
            Dictionary with line styling parameters
        """
        if endpoint_type not in cls.ENDPOINT_LINE_STYLES:
            raise ValueError(f"Unknown endpoint type: {endpoint_type}")
        return cls.ENDPOINT_LINE_STYLES[endpoint_type]

    @classmethod
    def ensure_directories(cls):
        """Create all output directories if they don't exist."""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        cls.QC_REPORT_DIR.mkdir(parents=True, exist_ok=True)


config = AnalysisConfig()


def get_config() -> AnalysisConfig:
    """Get the global configuration instance."""
    return config


PLOT_CONFIG = {
    "font_size_title": 20,
    "font_size_label": 16,
    "font_size_tick": 14,
    "font_size_legend": 14,
    "axis_limit_sd": 2.5,
    "dpi": 300,
    "figsize": (12, 8),
    "figsize_wide": (16, 8),
}


