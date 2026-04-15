# -*- coding: utf-8 -*-
"""
Combined Sublevel Analysis Plots - All Lines on One Figure
============================================================

Creates single plots per subcondition showing:
- Regression version: Continuous HQ (z-scored) regression lines per level
- ANOVA version: Discrete HQ group means with error bars per level
- Panel version: Error + Confidence side-by-side

Both error and confidence metrics are generated.
For egress and mass+size: also generates absolute error versions (for appendix).

Output structure:
figures/v5/by_subcondition/{subcondition}/regressions/
    - sublevel_{metric}_regression.png  (continuous HQ - MAIN)
    - sublevel_{metric}_anova.png       (discrete HQ groups - APPENDIX)
    - sublevel_panel.png                (error + confidence side-by-side)

Author: Claude
Created: 2026-01-01
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from scipy import stats
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))

from analysis_utils import create_hq_group_column

print("=" * 80)
print("COMBINED SUBLEVEL ANALYSIS PLOTS")
print("=" * 80)
print()

# ==================== CONFIGURATION ====================

V5_DATA_DIR = PROJECT_ROOT / 'data/human_v5'
BY_SUBCONDITION_DIR = PROJECT_ROOT / 'figures/v5/by_subcondition'

# Color palette for levels (colorblind-friendly, sequential)
# Blues for negative/small, oranges for positive/large
LEVEL_COLORS = {
    'egress': {
        -15.0: '#08519c',   # Dark blue
        -7.5: '#3182bd',    # Medium blue
        -4.5: '#6baed6',    # Light blue
        4.5: '#fd8d3c',     # Light orange
        7.5: '#e6550d',     # Medium orange
        15.0: '#a63603',    # Dark orange/red
    },
    'overlap': {
        0.75: '#08519c',
        0.90: '#3182bd',
        1.10: '#fd8d3c',
        1.25: '#a63603',
    },
    'temporal': {
        1: '#08519c',
        2: '#3182bd',
        3: '#6baed6',
        4: '#fd8d3c',
        5: '#a63603',
    },
    # Mass+Size: use 8 distinct colors for combinations
    'mass+size': {
        (0.6, 0.71): '#08519c',   # M0.6 - blues
        (0.6, 1.0): '#3182bd',
        (0.6, 1.3): '#6baed6',
        (1.0, 0.71): '#41ab5d',   # M1.0 - greens
        (1.0, 1.0): '#74c476',
        (1.0, 1.3): '#a1d99b',
        (1.4, 1.0): '#fd8d3c',    # M1.4 - oranges
        (1.4, 1.3): '#e6550d',
    },
    # Mass+Size by ratio category
    'mass+size_ratio': {
        'Light': '#3182bd',      # Blue - mass < size
        'Balanced': '#74c476',   # Green - mass ≈ size
        'Heavy': '#e6550d',      # Orange - mass > size
    },
    # Mass+Size: balanced vs uneven
    'mass+size_uneven': {
        'Balanced': '#74c476',   # Green
        'Uneven': '#984ea3',     # Purple
    }
}

# Level labels for legend
LEVEL_LABELS = {
    'egress': {
        -15.0: '-15deg', -7.5: '-7.5deg', -4.5: '-4.5deg',
        4.5: '+4.5deg', 7.5: '+7.5deg', 15.0: '+15deg'
    },
    'overlap': {
        0.75: '0.75', 0.90: '0.90', 1.10: '1.10', 1.25: '1.25'
    },
    'temporal': {
        1: '1 frame', 2: '2 frames', 3: '3 frames', 4: '4 frames', 5: '5 frames'
    },
    'mass+size': {
        (0.6, 0.71): 'M0.6/S0.71',
        (0.6, 1.0): 'M0.6/S1.0',
        (0.6, 1.3): 'M0.6/S1.3',
        (1.0, 0.71): 'M1.0/S0.71',
        (1.0, 1.0): 'M1.0/S1.0',
        (1.0, 1.3): 'M1.0/S1.3',
        (1.4, 1.0): 'M1.4/S1.0',
        (1.4, 1.3): 'M1.4/S1.3',
    },
    'mass+size_ratio': {
        'Light': 'Light (M<S)',
        'Balanced': 'Balanced (M~S)',
        'Heavy': 'Heavy (M>S)',
    },
    'mass+size_uneven': {
        'Balanced': 'Balanced (M~S)',
        'Uneven': 'Uneven',
    }
}

# Subcondition configurations
SUBCONDITION_CONFIG = {
    'egress': {
        'manip_col': 'egress',
        'levels': [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0],
        'error_metric': 'error_raw_directional',
        'error_label': 'Directional Error',
        'abs_error_metric': 'abs_error_raw_directional',
        'abs_error_label': 'Absolute Error',
        'title': 'Egress Condition',
        'is_deviating': True
    },
    'overlap': {
        'manip_col': 'overlap',
        'levels': [0.75, 0.9, 1.1, 1.25],
        'error_metric': 'abs_error_raw_directional',
        'error_label': 'Absolute Error',
        'abs_error_metric': None,  # Already using absolute
        'abs_error_label': None,
        'title': 'Overlap Condition',
        'is_deviating': False
    },
    'temporal': {
        'manip_col': 'temporal',
        'levels': [1, 2, 3, 4, 5],
        'error_metric': 'abs_error_raw_directional',
        'error_label': 'Absolute Error',
        'abs_error_metric': None,
        'abs_error_label': None,
        'title': 'Temporal Condition',
        'is_deviating': False
    },
    'mass+size': {
        'manip_col': 'mass_size',  # Will create this combo column
        'levels': [(0.6, 0.71), (0.6, 1.0), (0.6, 1.3),
                   (1.0, 0.71), (1.0, 1.0), (1.0, 1.3),
                   (1.4, 1.0), (1.4, 1.3)],
        'error_metric': 'error_raw_directional',
        'error_label': 'Directional Error',
        'abs_error_metric': 'abs_error_raw_directional',
        'abs_error_label': 'Absolute Error',
        'title': 'Mass+Size Condition (All Combinations)',
        'is_deviating': True
    },
    # Mass+Size grouped by ratio: Light (M<S), Balanced (M≈S), Heavy (M>S)
    'mass+size_ratio': {
        'manip_col': 'mass_size_ratio_cat',
        'levels': ['Light', 'Balanced', 'Heavy'],
        'error_metric': 'error_raw_directional',
        'error_label': 'Directional Error',
        'abs_error_metric': 'abs_error_raw_directional',
        'abs_error_label': 'Absolute Error',
        'title': 'Mass+Size by Ratio Category',
        'is_deviating': True,
        'filter_subcondition': 'mass+size'  # Filter to mass+size trials
    },
    # Mass+Size: Balanced vs Uneven (combines Light + Heavy)
    'mass+size_uneven': {
        'manip_col': 'mass_size_uneven_cat',
        'levels': ['Balanced', 'Uneven'],
        'error_metric': 'error_raw_directional',
        'error_label': 'Directional Error',
        'abs_error_metric': 'abs_error_raw_directional',
        'abs_error_label': 'Absolute Error',
        'title': 'Mass+Size: Balanced vs Uneven',
        'is_deviating': True,
        'filter_subcondition': 'mass+size'
    }
}

# Confidence metric
CONFIDENCE_METRIC = 'slider.response'
CONFIDENCE_LABEL = 'Confidence'

# HQ group colors
HQ_COLORS = {
    'Low HQ': '#4292c6',
    'High HQ': '#ef3b2c'
}

# ==================== LOAD DATA ====================

df = pd.read_csv(V5_DATA_DIR / 'human_data_cleaned.csv')
print(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

df = create_hq_group_column(df)
print(f"HQ groups: {df['HQ_group'].value_counts().to_dict()}")

# Create mass_size combination column
df['mass_size'] = list(zip(df['mass'], df['size']))

# Create mass/size ratio and category columns
df['mass_size_ratio'] = df['mass'] / df['size']

# Categorize by ratio: Light (<0.8), Balanced (0.8-1.2), Heavy (>1.2)
def categorize_ratio(ratio):
    if ratio < 0.8:
        return 'Light'
    elif ratio > 1.2:
        return 'Heavy'
    else:
        return 'Balanced'

df['mass_size_ratio_cat'] = df['mass_size_ratio'].apply(categorize_ratio)

# Create Balanced vs Uneven category
df['mass_size_uneven_cat'] = df['mass_size_ratio_cat'].apply(
    lambda x: 'Balanced' if x == 'Balanced' else 'Uneven'
)

# Print ratio distribution for mass+size trials
df_ms = df[df['subcondition'] == 'mass+size']
print("\nMass+Size Ratio Categories:")
print(df_ms.groupby('mass_size_ratio_cat').size().to_dict())

# Z-score HQ composite at participant level
hq_by_part = df.groupby('participant')['HQ_composite'].first()
hq_mean = hq_by_part.mean()
hq_std = hq_by_part.std()
df['HQ_zscore'] = (df['HQ_composite'] - hq_mean) / hq_std

hq_scores = df.groupby('participant').agg({
    'HQ_composite': 'first',
    'HQ_zscore': 'first',
    'HQ_group': 'first'
}).reset_index()

print(f"HQ z-score range: {hq_scores['HQ_zscore'].min():.2f} to {hq_scores['HQ_zscore'].max():.2f}")
print()


# ==================== HELPER FUNCTIONS ====================

def compute_regression(x, y):
    """Compute regression statistics."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]
    if len(x_clean) < 3:
        return {'r': np.nan, 'p': np.nan, 'slope': np.nan, 'intercept': np.nan, 'n': len(x_clean)}
    slope, intercept, r, p, se = stats.linregress(x_clean, y_clean)
    return {'r': r, 'p': p, 'slope': slope, 'intercept': intercept, 'n': len(x_clean)}


def create_regression_plot(subcondition, config, df, hq_scores, metric, metric_label, output_suffix):
    """Create combined plot with regression lines (continuous HQ z-scored)."""

    # Handle filter_subcondition for derived configs (e.g., mass+size_ratio)
    filter_subcond = config.get('filter_subcondition', subcondition)
    df_subcond = df[df['subcondition'] == filter_subcond].copy()

    if len(df_subcond) == 0:
        return None, None

    levels = config['levels']
    manip_col = config['manip_col']

    # Get participant-level averages across ALL trials (for scatter points)
    part_overall = df_subcond.groupby('participant')[metric].mean().reset_index()
    part_overall = part_overall.merge(hq_scores, on='participant')

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot scatter points colored by HQ group
    for hq_group, color in HQ_COLORS.items():
        mask = part_overall['HQ_group'] == hq_group
        ax.scatter(part_overall.loc[mask, 'HQ_zscore'],
                   part_overall.loc[mask, metric],
                   c=color, alpha=0.4, s=40,
                   edgecolors='white', linewidth=0.5, zorder=2)

    # Compute x range for regression lines
    x_min = part_overall['HQ_zscore'].min()
    x_max = part_overall['HQ_zscore'].max()
    x_line = np.linspace(x_min, x_max, 100)

    # Store regression results
    all_regs = {}
    colors = LEVEL_COLORS.get(subcondition, {})
    labels = LEVEL_LABELS.get(subcondition, {})

    # Plot regression line for each level
    for level in levels:
        df_level = df_subcond[df_subcond[manip_col] == level]

        if len(df_level) == 0:
            continue

        # Compute participant-level means for this level
        part_level = df_level.groupby('participant')[metric].mean().reset_index()
        part_level = part_level.merge(hq_scores, on='participant')

        # Compute regression using z-scored HQ
        reg = compute_regression(part_level['HQ_zscore'].values, part_level[metric].values)
        all_regs[level] = reg

        if np.isnan(reg['slope']):
            continue

        # Plot regression line (no confidence bands)
        y_line = reg['slope'] * x_line + reg['intercept']

        color = colors.get(level, '#666666')
        linestyle = '-' if reg['p'] < 0.05 else '--'
        linewidth = 2.5 if reg['p'] < 0.05 else 1.5
        alpha = 1.0 if reg['p'] < 0.05 else 0.6

        ax.plot(x_line, y_line, color=color, linestyle=linestyle,
                linewidth=linewidth, alpha=alpha, zorder=3)

    # Overall regression
    overall_reg = compute_regression(part_overall['HQ_zscore'].values, part_overall[metric].values)
    all_regs['Overall'] = overall_reg

    y_overall = overall_reg['slope'] * x_line + overall_reg['intercept']
    ax.plot(x_line, y_overall, color='black', linestyle='-', linewidth=3,
            alpha=0.8, zorder=4)

    # Formatting
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5, linewidth=1, zorder=1)
    ax.set_xlabel('HQ Composite (z-scored)', fontsize=12)
    ax.set_ylabel(f'Mean {metric_label}', fontsize=12)
    ax.set_title(f'{config["title"]}: HQ x {metric_label} by Level', fontsize=14, fontweight='bold')

    # Create custom legend
    overall_sig = ''
    if overall_reg['p'] < 0.05: overall_sig = '*'
    if overall_reg['p'] < 0.01: overall_sig = '**'
    if overall_reg['p'] < 0.001: overall_sig = '***'

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=HQ_COLORS['Low HQ'],
               markersize=8, label='Low HQ', alpha=0.6),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=HQ_COLORS['High HQ'],
               markersize=8, label='High HQ', alpha=0.6),
        Line2D([0], [0], color='black', linewidth=3,
               label=f'Overall: r={overall_reg["r"]:+.2f}{overall_sig}'),
    ]

    # Add level lines to legend
    for level in levels:
        if level not in all_regs:
            continue
        reg = all_regs[level]
        color = colors.get(level, '#666666')
        label = labels.get(level, str(level))
        linestyle = '-' if reg['p'] < 0.05 else '--'
        linewidth = 2.5 if reg['p'] < 0.05 else 1.5

        sig_str = ''
        if reg['p'] < 0.05: sig_str = '*'
        if reg['p'] < 0.01: sig_str = '**'
        if reg['p'] < 0.001: sig_str = '***'

        legend_label = f"{label}: r={reg['r']:+.2f}{sig_str}"
        legend_elements.append(
            Line2D([0], [0], color=color, linewidth=linewidth, linestyle=linestyle, label=legend_label)
        )

    # Adjust legend position and size based on number of levels
    ncol = 2 if len(levels) > 5 else 1
    fontsize = 8 if len(levels) > 5 else 9
    ax.legend(handles=legend_elements, loc='upper right', fontsize=fontsize,
              framealpha=0.9, ncol=ncol)

    plt.tight_layout()

    # Save
    output_dir = BY_SUBCONDITION_DIR / subcondition / 'regressions'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'sublevel_{output_suffix}_regression.png'

    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    return all_regs, output_path


def create_anova_plot(subcondition, config, df, hq_scores, metric, metric_label, output_suffix):
    """Create combined plot with ANOVA-style group means (discrete HQ groups)."""

    # Handle filter_subcondition for derived configs
    filter_subcond = config.get('filter_subcondition', subcondition)
    df_subcond = df[df['subcondition'] == filter_subcond].copy()

    if len(df_subcond) == 0:
        return None, None

    levels = config['levels']
    manip_col = config['manip_col']
    colors = LEVEL_COLORS.get(subcondition, {})
    labels = LEVEL_LABELS.get(subcondition, {})

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))

    # For each level, compute group means and plot lines
    all_stats = {}

    # X positions for HQ groups
    x_positions = {'Low HQ': 0, 'High HQ': 1}

    for level in levels:
        df_level = df_subcond[df_subcond[manip_col] == level]

        if len(df_level) == 0:
            continue

        # Compute participant-level means
        part_level = df_level.groupby('participant').agg({
            metric: 'mean',
            'HQ_group': 'first'
        }).reset_index()

        # Compute group means and SEM
        group_stats = part_level.groupby('HQ_group')[metric].agg(['mean', 'std', 'count'])
        group_stats['sem'] = group_stats['std'] / np.sqrt(group_stats['count'])

        # Store for stats
        all_stats[level] = group_stats

        # Get coordinates
        color = colors.get(level, '#666666')
        label = labels.get(level, str(level))

        x_vals = []
        y_vals = []
        y_errs = []

        for hq_group in ['Low HQ', 'High HQ']:
            if hq_group in group_stats.index:
                x_vals.append(x_positions[hq_group])
                y_vals.append(group_stats.loc[hq_group, 'mean'])
                y_errs.append(group_stats.loc[hq_group, 'sem'])

        if len(x_vals) == 2:
            # Plot line connecting groups
            ax.plot(x_vals, y_vals, color=color, linewidth=2, marker='o',
                    markersize=10, markeredgecolor='white', markeredgewidth=1.5,
                    label=label, zorder=3)
            # Add error bars
            ax.errorbar(x_vals, y_vals, yerr=y_errs, color=color,
                        capsize=5, capthick=1.5, linewidth=0, elinewidth=1.5, zorder=2)

    # Formatting
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5, linewidth=1, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low HQ', 'High HQ'], fontsize=12)
    ax.set_xlabel('HQ Group', fontsize=12)
    ax.set_ylabel(f'Mean {metric_label}', fontsize=12)
    ax.set_title(f'{config["title"]}: HQ Group x {metric_label} by Level', fontsize=14, fontweight='bold')
    ax.set_xlim(-0.3, 1.3)

    # Adjust legend
    ncol = 2 if len(levels) > 5 else 1
    fontsize = 8 if len(levels) > 5 else 9
    ax.legend(loc='upper right', fontsize=fontsize, framealpha=0.9, ncol=ncol)

    plt.tight_layout()

    # Save
    output_dir = BY_SUBCONDITION_DIR / subcondition / 'regressions'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'sublevel_{output_suffix}_anova.png'

    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    return all_stats, output_path


def create_panel_plot(subcondition, config, df, hq_scores,
                      error_metric, error_label,
                      conf_metric, conf_label,
                      output_suffix='panel'):
    """Create side-by-side panel: Error (left) + Confidence (right) regression plots."""

    # Handle filter_subcondition for derived configs
    filter_subcond = config.get('filter_subcondition', subcondition)
    df_subcond = df[df['subcondition'] == filter_subcond].copy()

    if len(df_subcond) == 0:
        return None

    levels = config['levels']
    manip_col = config['manip_col']
    colors = LEVEL_COLORS.get(subcondition, {})
    labels = LEVEL_LABELS.get(subcondition, {})

    # Create figure with two subplots
    fig, (ax_error, ax_conf) = plt.subplots(1, 2, figsize=(18, 7))

    # Get participant-level data
    part_overall_error = df_subcond.groupby('participant')[error_metric].mean().reset_index()
    part_overall_error = part_overall_error.merge(hq_scores, on='participant')

    part_overall_conf = df_subcond.groupby('participant')[conf_metric].mean().reset_index()
    part_overall_conf = part_overall_conf.merge(hq_scores, on='participant')

    # Compute x range
    x_min = part_overall_error['HQ_zscore'].min()
    x_max = part_overall_error['HQ_zscore'].max()
    x_line = np.linspace(x_min, x_max, 100)

    # Store results
    all_error_regs = {}
    all_conf_regs = {}

    # ===== LEFT PANEL: ERROR =====
    # Scatter points
    for hq_group, color in HQ_COLORS.items():
        mask = part_overall_error['HQ_group'] == hq_group
        ax_error.scatter(part_overall_error.loc[mask, 'HQ_zscore'],
                         part_overall_error.loc[mask, error_metric],
                         c=color, alpha=0.4, s=40,
                         edgecolors='white', linewidth=0.5, zorder=2)

    # Regression lines per level
    for level in levels:
        df_level = df_subcond[df_subcond[manip_col] == level]
        if len(df_level) == 0:
            continue

        part_level = df_level.groupby('participant')[error_metric].mean().reset_index()
        part_level = part_level.merge(hq_scores, on='participant')

        reg = compute_regression(part_level['HQ_zscore'].values, part_level[error_metric].values)
        all_error_regs[level] = reg

        if np.isnan(reg['slope']):
            continue

        y_line = reg['slope'] * x_line + reg['intercept']
        color = colors.get(level, '#666666')
        linestyle = '-' if reg['p'] < 0.05 else '--'
        linewidth = 2.5 if reg['p'] < 0.05 else 1.5
        alpha = 1.0 if reg['p'] < 0.05 else 0.6

        ax_error.plot(x_line, y_line, color=color, linestyle=linestyle,
                      linewidth=linewidth, alpha=alpha, zorder=3)

    # Overall regression
    overall_error_reg = compute_regression(part_overall_error['HQ_zscore'].values,
                                           part_overall_error[error_metric].values)
    all_error_regs['Overall'] = overall_error_reg
    y_overall = overall_error_reg['slope'] * x_line + overall_error_reg['intercept']
    ax_error.plot(x_line, y_overall, color='black', linestyle='-', linewidth=3,
                  alpha=0.8, zorder=4)

    ax_error.axhline(y=0, color='gray', linestyle=':', alpha=0.5, linewidth=1, zorder=1)
    ax_error.set_xlabel('HQ Composite (z-scored)', fontsize=12)
    ax_error.set_ylabel(f'Mean {error_label}', fontsize=12)
    ax_error.set_title(f'{error_label}', fontsize=14, fontweight='bold')

    # ===== RIGHT PANEL: CONFIDENCE =====
    # Scatter points
    for hq_group, color in HQ_COLORS.items():
        mask = part_overall_conf['HQ_group'] == hq_group
        ax_conf.scatter(part_overall_conf.loc[mask, 'HQ_zscore'],
                        part_overall_conf.loc[mask, conf_metric],
                        c=color, alpha=0.4, s=40,
                        edgecolors='white', linewidth=0.5, zorder=2)

    # Regression lines per level
    for level in levels:
        df_level = df_subcond[df_subcond[manip_col] == level]
        if len(df_level) == 0:
            continue

        part_level = df_level.groupby('participant')[conf_metric].mean().reset_index()
        part_level = part_level.merge(hq_scores, on='participant')

        reg = compute_regression(part_level['HQ_zscore'].values, part_level[conf_metric].values)
        all_conf_regs[level] = reg

        if np.isnan(reg['slope']):
            continue

        y_line = reg['slope'] * x_line + reg['intercept']
        color = colors.get(level, '#666666')
        linestyle = '-' if reg['p'] < 0.05 else '--'
        linewidth = 2.5 if reg['p'] < 0.05 else 1.5
        alpha = 1.0 if reg['p'] < 0.05 else 0.6

        ax_conf.plot(x_line, y_line, color=color, linestyle=linestyle,
                     linewidth=linewidth, alpha=alpha, zorder=3)

    # Overall regression
    overall_conf_reg = compute_regression(part_overall_conf['HQ_zscore'].values,
                                          part_overall_conf[conf_metric].values)
    all_conf_regs['Overall'] = overall_conf_reg
    y_overall = overall_conf_reg['slope'] * x_line + overall_conf_reg['intercept']
    ax_conf.plot(x_line, y_overall, color='black', linestyle='-', linewidth=3,
                 alpha=0.8, zorder=4)

    ax_conf.set_xlabel('HQ Composite (z-scored)', fontsize=12)
    ax_conf.set_ylabel(f'Mean {conf_label}', fontsize=12)
    ax_conf.set_title(f'{conf_label}', fontsize=14, fontweight='bold')

    # Create shared legend
    overall_error_sig = '*' if overall_error_reg['p'] < 0.05 else ''
    if overall_error_reg['p'] < 0.01: overall_error_sig = '**'
    if overall_error_reg['p'] < 0.001: overall_error_sig = '***'

    overall_conf_sig = '*' if overall_conf_reg['p'] < 0.05 else ''
    if overall_conf_reg['p'] < 0.01: overall_conf_sig = '**'
    if overall_conf_reg['p'] < 0.001: overall_conf_sig = '***'

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=HQ_COLORS['Low HQ'],
               markersize=8, label='Low HQ', alpha=0.6),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=HQ_COLORS['High HQ'],
               markersize=8, label='High HQ', alpha=0.6),
        Line2D([0], [0], color='black', linewidth=3, label='Overall'),
    ]

    for level in levels:
        color = colors.get(level, '#666666')
        label = labels.get(level, str(level))
        legend_elements.append(
            Line2D([0], [0], color=color, linewidth=2, label=label)
        )

    # Put legend below the plots
    ncol = min(len(levels) + 3, 6)
    fig.legend(handles=legend_elements, loc='lower center', fontsize=9,
               framealpha=0.9, ncol=ncol, bbox_to_anchor=(0.5, -0.02))

    # Main title
    fig.suptitle(f'{config["title"]}: HQ x Performance by Level',
                 fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)

    # Save
    output_dir = BY_SUBCONDITION_DIR / subcondition / 'regressions'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'sublevel_{output_suffix}.png'

    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    return {'error': all_error_regs, 'confidence': all_conf_regs}, output_path


# ==================== MAIN EXECUTION ====================

print("\nGenerating combined sublevel plots...")

all_results = {}

for subcondition, config in SUBCONDITION_CONFIG.items():
    print(f"\n{subcondition.upper()}")
    print("-" * 60)

    # === MAIN PLOTS (Regression - continuous HQ) ===

    # Primary error metric - Regression
    error_reg_results, error_reg_path = create_regression_plot(
        subcondition, config, df, hq_scores,
        config['error_metric'], config['error_label'], 'error'
    )
    if error_reg_path:
        print(f"  [Regression] {config['error_label']}: {error_reg_path.name}")
        for level, reg in error_reg_results.items():
            if level == 'Overall':
                continue
            label = LEVEL_LABELS.get(subcondition, {}).get(level, str(level))
            sig = '*' if reg['p'] < 0.05 else ''
            if reg['p'] < 0.01: sig = '**'
            if reg['p'] < 0.001: sig = '***'
            print(f"      {label}: r = {reg['r']:+.3f}, p = {reg['p']:.4f} {sig}")
        overall = error_reg_results['Overall']
        sig = '*' if overall['p'] < 0.05 else ''
        if overall['p'] < 0.01: sig = '**'
        if overall['p'] < 0.001: sig = '***'
        print(f"      Overall: r = {overall['r']:+.3f}, p = {overall['p']:.4f} {sig}")

    # Confidence - Regression
    conf_reg_results, conf_reg_path = create_regression_plot(
        subcondition, config, df, hq_scores,
        CONFIDENCE_METRIC, CONFIDENCE_LABEL, 'confidence'
    )
    if conf_reg_path:
        print(f"  [Regression] Confidence: {conf_reg_path.name}")

    # Panel (Error + Confidence side-by-side)
    panel_results, panel_path = create_panel_plot(
        subcondition, config, df, hq_scores,
        config['error_metric'], config['error_label'],
        CONFIDENCE_METRIC, CONFIDENCE_LABEL,
        'panel'
    )
    if panel_path:
        print(f"  [Panel] Error + Confidence: {panel_path.name}")

    # === APPENDIX PLOTS (ANOVA - discrete HQ groups) ===

    # Error - ANOVA
    error_anova_results, error_anova_path = create_anova_plot(
        subcondition, config, df, hq_scores,
        config['error_metric'], config['error_label'], 'error'
    )
    if error_anova_path:
        print(f"  [ANOVA] {config['error_label']}: {error_anova_path.name}")

    # Confidence - ANOVA
    conf_anova_results, conf_anova_path = create_anova_plot(
        subcondition, config, df, hq_scores,
        CONFIDENCE_METRIC, CONFIDENCE_LABEL, 'confidence'
    )
    if conf_anova_path:
        print(f"  [ANOVA] Confidence: {conf_anova_path.name}")

    # === ABSOLUTE ERROR (for deviating conditions - appendix) ===
    if config['abs_error_metric']:
        abs_error_reg_results, abs_error_reg_path = create_regression_plot(
            subcondition, config, df, hq_scores,
            config['abs_error_metric'], config['abs_error_label'], 'abs_error'
        )
        if abs_error_reg_path:
            print(f"  [Regression] {config['abs_error_label']}: {abs_error_reg_path.name}")

        abs_error_anova_results, abs_error_anova_path = create_anova_plot(
            subcondition, config, df, hq_scores,
            config['abs_error_metric'], config['abs_error_label'], 'abs_error'
        )
        if abs_error_anova_path:
            print(f"  [ANOVA] {config['abs_error_label']}: {abs_error_anova_path.name}")

    all_results[subcondition] = {
        'error_regression': error_reg_results,
        'confidence_regression': conf_reg_results
    }

print("\n" + "=" * 80)
print("[COMPLETE]")
print("=" * 80)
