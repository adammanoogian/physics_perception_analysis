# Analysis Figures Directory Structure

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
