# -*- coding: utf-8 -*-
"""
Sublevel Regression Panels - HQ Effects by Manipulation Level
==============================================================

Creates combined visualizations showing:
1. Individual sublevel regressions (HQ vs Error at each manipulation level)
2. Overall regression (all levels averaged to participant-level)

This allows visual comparison of how HQ effects vary across manipulation
magnitudes, addressing the finding that HQ effects emerge at |egress|=15°
but not at smaller magnitudes.

Output structure:
figures/validation/sublevel_regressions/
    - {subcondition}_sublevel_panel.png

Author: Claude
Created: 2026-01-01
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))

from analysis_utils import create_hq_group_column

print("=" * 80)
print("SUBLEVEL REGRESSION PANELS - HQ Effects by Manipulation Level")
print("=" * 80)
print()

# ==================== CONFIGURATION ====================

V5_DATA_DIR = PROJECT_ROOT / 'data/human_v5'
OUTPUT_DIR = PROJECT_ROOT / 'figures/validation/sublevel_regressions'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# HQ Colors
HQ_COLORS = {
    'Low HQ': '#4292c6',   # Blue
    'High HQ': '#ef3b2c'   # Red
}

# Subcondition configurations
SUBCONDITION_CONFIG = {
    'egress': {
        'manip_col': 'egress',
        'levels': [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0],  # Exclude 0 (baseline)
        'level_labels': ['-15°', '-7.5°', '-4.5°', '+4.5°', '+7.5°', '+15°'],
        'metric': 'error_raw_directional',
        'metric_label': 'Directional Error',
        'title': 'Egress Condition'
    },
    'overlap': {
        'manip_col': 'overlap',
        'levels': [0.75, 0.9, 1.1, 1.25],  # Exclude 1.0 (baseline)
        'level_labels': ['0.75', '0.90', '1.10', '1.25'],
        'metric': 'abs_error_raw_directional',
        'metric_label': 'Absolute Error',
        'title': 'Overlap Condition'
    },
    'temporal': {
        'manip_col': 'temporal',
        'levels': [1, 2, 3, 4, 5],  # Exclude 0 (baseline)
        'level_labels': ['1 frame', '2 frames', '3 frames', '4 frames', '5 frames'],
        'metric': 'abs_error_raw_directional',
        'metric_label': 'Absolute Error',
        'title': 'Temporal Condition'
    },
    'mass+size': {
        'manip_col': 'mass',  # Will also need to handle size
        'levels': [0.6, 1.0, 1.4],
        'level_labels': ['Mass 0.6', 'Mass 1.0', 'Mass 1.4'],
        'metric': 'error_raw_directional',
        'metric_label': 'Directional Error',
        'title': 'Mass+Size Condition'
    }
}

# ==================== LOAD DATA ====================

df = pd.read_csv(V5_DATA_DIR / 'human_data_cleaned.csv')
print(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Create HQ_group column
df = create_hq_group_column(df)
print(f"HQ groups: {df['HQ_group'].value_counts().to_dict()}")

# Get HQ composite for each participant
hq_scores = df.groupby('participant')['HQ_composite'].first().reset_index()
print(f"HQ composite range: {hq_scores['HQ_composite'].min():.2f} to {hq_scores['HQ_composite'].max():.2f}")
print()


# ==================== PLOTTING FUNCTIONS ====================

def compute_regression(x, y):
    """Compute regression statistics."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]
    if len(x_clean) < 3:
        return {'r': np.nan, 'p': np.nan, 'slope': np.nan, 'intercept': np.nan, 'n': len(x_clean)}

    slope, intercept, r, p, se = stats.linregress(x_clean, y_clean)
    return {'r': r, 'p': p, 'slope': slope, 'intercept': intercept, 'n': len(x_clean)}


def plot_sublevel_panel(ax, df_level, hq_scores, metric, level_label, show_ylabel=True):
    """Plot a single sublevel regression panel."""
    # Aggregate to participant level for this level
    part_means = df_level.groupby('participant')[metric].mean().reset_index()
    part_data = part_means.merge(hq_scores, on='participant')
    part_data = part_data.merge(
        df_level.groupby('participant')['HQ_group'].first().reset_index(),
        on='participant'
    )

    # Plot points colored by HQ group
    for hq_group, color in HQ_COLORS.items():
        mask = part_data['HQ_group'] == hq_group
        ax.scatter(part_data.loc[mask, 'HQ_composite'],
                   part_data.loc[mask, metric],
                   c=color, alpha=0.6, s=30, label=hq_group, edgecolors='white', linewidth=0.5)

    # Compute and plot regression line
    reg = compute_regression(part_data['HQ_composite'].values, part_data[metric].values)

    if not np.isnan(reg['slope']):
        x_line = np.linspace(part_data['HQ_composite'].min(), part_data['HQ_composite'].max(), 100)
        y_line = reg['slope'] * x_line + reg['intercept']

        # Color line by significance
        line_color = '#2ca02c' if reg['p'] < 0.05 else '#888888'
        ax.plot(x_line, y_line, color=line_color, linewidth=2, zorder=5)

    # Add statistics
    sig_marker = '*' if reg['p'] < 0.05 else ''
    if reg['p'] < 0.01:
        sig_marker = '**'
    if reg['p'] < 0.001:
        sig_marker = '***'

    stats_text = f"r = {reg['r']:+.2f}{sig_marker}\np = {reg['p']:.3f}\nn = {reg['n']}"
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_title(level_label, fontsize=11, fontweight='bold')
    ax.set_xlabel('HQ Composite', fontsize=10)
    if show_ylabel:
        ax.set_ylabel('Mean Error', fontsize=10)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    return reg


def plot_overall_panel(ax, df_subcond, hq_scores, metric, metric_label):
    """Plot overall regression (all levels averaged to participant level)."""
    # Aggregate to participant level across ALL levels
    part_means = df_subcond.groupby('participant')[metric].mean().reset_index()
    part_data = part_means.merge(hq_scores, on='participant')
    part_data = part_data.merge(
        df_subcond.groupby('participant')['HQ_group'].first().reset_index(),
        on='participant'
    )

    # Plot points colored by HQ group
    for hq_group, color in HQ_COLORS.items():
        mask = part_data['HQ_group'] == hq_group
        ax.scatter(part_data.loc[mask, 'HQ_composite'],
                   part_data.loc[mask, metric],
                   c=color, alpha=0.6, s=40, label=hq_group, edgecolors='white', linewidth=0.5)

    # Compute and plot regression line
    reg = compute_regression(part_data['HQ_composite'].values, part_data[metric].values)

    if not np.isnan(reg['slope']):
        x_line = np.linspace(part_data['HQ_composite'].min(), part_data['HQ_composite'].max(), 100)
        y_line = reg['slope'] * x_line + reg['intercept']

        line_color = '#2ca02c' if reg['p'] < 0.05 else '#888888'
        ax.plot(x_line, y_line, color=line_color, linewidth=2.5, zorder=5)

    # Add statistics
    sig_marker = '*' if reg['p'] < 0.05 else ''
    if reg['p'] < 0.01:
        sig_marker = '**'
    if reg['p'] < 0.001:
        sig_marker = '***'

    stats_text = f"r = {reg['r']:+.2f}{sig_marker}\np = {reg['p']:.3f}\nn = {reg['n']}"
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_title('Overall (All Levels)', fontsize=12, fontweight='bold')
    ax.set_xlabel('HQ Composite', fontsize=11)
    ax.set_ylabel(f'Mean {metric_label}', fontsize=11)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.legend(loc='lower right', fontsize=9)

    return reg


def create_sublevel_panel(subcondition, config, df, hq_scores):
    """Create full panel figure for a subcondition."""
    # Filter to subcondition
    df_subcond = df[df['subcondition'] == subcondition].copy()

    if len(df_subcond) == 0:
        print(f"  [SKIP] No data for {subcondition}")
        return None

    print(f"\n{subcondition.upper()}")
    print("-" * 40)
    print(f"  Total trials: {len(df_subcond)}")

    levels = config['levels']
    level_labels = config['level_labels']
    manip_col = config['manip_col']
    metric = config['metric']
    metric_label = config['metric_label']

    # Determine grid layout
    n_levels = len(levels)
    n_cols = min(3, n_levels)
    n_rows = (n_levels + n_cols - 1) // n_cols

    # Create figure with GridSpec
    # Top rows: sublevel panels, Bottom row: overall panel (larger)
    fig = plt.figure(figsize=(5 * n_cols, 4 * (n_rows + 1.5)))
    gs = GridSpec(n_rows + 2, n_cols, figure=fig, height_ratios=[1]*n_rows + [0.1, 1.5],
                  hspace=0.35, wspace=0.25)

    # Plot sublevel panels
    all_regs = {}
    for i, (level, label) in enumerate(zip(levels, level_labels)):
        row = i // n_cols
        col = i % n_cols
        ax = fig.add_subplot(gs[row, col])

        # Filter to this level
        df_level = df_subcond[df_subcond[manip_col] == level]

        if len(df_level) == 0:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=12)
            ax.set_title(label, fontsize=11, fontweight='bold')
            continue

        reg = plot_sublevel_panel(ax, df_level, hq_scores, metric, label, show_ylabel=(col == 0))
        all_regs[label] = reg

        print(f"  {label}: n={reg['n']}, r={reg['r']:+.3f}, p={reg['p']:.4f}")

    # Plot overall panel (spanning bottom row)
    ax_overall = fig.add_subplot(gs[-1, :])
    overall_reg = plot_overall_panel(ax_overall, df_subcond, hq_scores, metric, metric_label)
    all_regs['Overall'] = overall_reg

    print(f"  Overall: n={overall_reg['n']}, r={overall_reg['r']:+.3f}, p={overall_reg['p']:.4f}")

    # Add main title
    fig.suptitle(f"{config['title']}: HQ × {metric_label} by Manipulation Level",
                 fontsize=14, fontweight='bold', y=0.98)

    # Save figure
    output_path = OUTPUT_DIR / f"{subcondition}_sublevel_panel.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  Saved: {output_path}")

    return all_regs


# ==================== MAIN EXECUTION ====================

print("\nGenerating sublevel regression panels...")

all_results = {}

for subcondition, config in SUBCONDITION_CONFIG.items():
    results = create_sublevel_panel(subcondition, config, df, hq_scores)
    if results:
        all_results[subcondition] = results

# ==================== SUMMARY TABLE ====================

print("\n" + "=" * 80)
print("SUMMARY: Significant Effects (p < .05)")
print("=" * 80)

for subcondition, regs in all_results.items():
    print(f"\n{subcondition.upper()}:")
    sig_levels = []
    for level, reg in regs.items():
        if not np.isnan(reg['p']) and reg['p'] < 0.05:
            sig_levels.append(f"  {level}: r = {reg['r']:+.3f}, p = {reg['p']:.4f} *")

    if sig_levels:
        for s in sig_levels:
            print(s)
    else:
        print("  No significant effects")

print("\n" + "=" * 80)
print(f"Output saved to: {OUTPUT_DIR}")
print("[COMPLETE]")
