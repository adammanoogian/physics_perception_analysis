"""
Utility Functions and Helper Scripts
=====================================

This package contains reusable utility functions and configuration for the analysis pipeline.

Core Modules (Active):
- analysis_config.py: Configuration classes for analysis parameters (V5)
- analysis_utils.py: General analysis helper functions
- scale_plotting.py: Plotting functions with winsorization support
- statistical_tests.py: Statistical testing utilities
- data_cleaning.py: Data cleaning and preprocessing

Archived Scripts (in _archive/):
- One-off diagnostic and investigation scripts moved to _archive/ folder
- See _archive/ for historical scripts no longer in active use

Usage:
    from scripts.utils.analysis_config import AnalysisConfig
    from scripts.utils.analysis_utils import get_v5_metric_config
    from scripts.utils.scale_plotting import plot_metric_by_subcondition, winsorize_errors
    from scripts.utils.statistical_tests import test_caps_interaction
"""

from __future__ import annotations

__all__ = [
    "AnalysisConfig",
    "apply_winsorization_to_errors",
    "get_v5_metric_config",
    "plot_metric_by_subcondition",
    "test_caps_interaction",
    "winsorize_errors",
]
