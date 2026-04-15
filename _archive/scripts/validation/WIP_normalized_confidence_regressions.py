# -*- coding: utf-8 -*-
"""
Normalized Confidence Sublevel Regressions - Validation
========================================================

Tests participant-normalized confidence metric (0-1 scale) for sublevel regressions.

Normalization approach:
- For each participant, normalize confidence to their own min/max range
- conf_normalized = (conf - min(conf)) / (max(conf) - min(conf))
- Results in 0-1 scale per participant

Output:
- figures/validation/DRAFT_normalized_confidence_*.png
- Statistical comparison between original and normalized metrics

Author: Claude
Created: 2026-01-15
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))

from analysis_config import AnalysisConfigV4 as Config

print("=" * 80)
print("NORMALIZED CONFIDENCE SUBLEVEL REGRESSIONS - VALIDATION")
print("=" * 80)
print()

# ==================== CONFIGURATION ====================

V5_DATA_DIR = PROJECT_ROOT / 'data/human_v5'
VALIDATION_FIGS_DIR = PROJECT_ROOT / 'figures/validation'
VALIDATION_FIGS_DIR.mkdir(parents=True, exist_ok=True)

# Font sizes from publication preset
preset = Config.get_figure_preset('publication')
FONT_TITLE = preset['font_size_title']
FONT_LABEL = preset['font_size_label']
FONT_TICK = preset['font_size_tick']
FONT_LEGEND = preset['font_size_legend']
FONT_ANNOTATION = preset['font_size_annotation']

# Colors (same as original script)
VIOLATION_COLORS = {
    'egress': {
        -15.0: '#a50026', -7.5: '#d73027', -4.5: '#f46d43',
        4.5: '#74add1', 7.5: '#4575b4', 15.0: '#313695',
    },
    'overlap': {
        0.75: '#004529', 0.90: '#006837', 1.10: '#238b45', 1.25: '#41ab5d',
    },
    'temporal': {
        1: '#9e9ac8', 2: '#807dba', 3: '#6a51a3', 4: '#54278f', 5: '#3f007d',
    },
    'mass+size_ratio': {
        'Light': '#fd8d3c', 'Balanced': '#e6550d', 'Heavy': '#a63603',
    },
}

LEVEL_LABELS = {
    'egress': {-15.0: '-15', -7.5: '-7.5', -4.5: '-4.5', 4.5: '+4.5', 7.5: '+7.5', 15.0: '+15'},
    'overlap': {0.75: '0.75', 0.90: '0.90', 1.10: '1.10', 1.25: '1.25'},
    'temporal': {1: '1 frame', 2: '2 frames', 3: '3 frames', 4: '4 frames', 5: '5 frames'},
    'mass+size_ratio': {'Light': 'Light (M<S)', 'Balanced': 'Balanced', 'Heavy': 'Heavy (M>S)'},
}

SUBCONDITION_CONFIG = {
    'egress': {
        'manip_col': 'egress',
        'levels': [-15.0, -7.5, -4.5, 4.5, 7.5, 15.0],
        'error_metric': 'error_raw_directional',
        'error_label': 'Directional Error',
        'title': 'Egress',
    },
    'overlap': {
        'manip_col': 'overlap',
        'levels': [0.75, 0.90, 1.10, 1.25],
        'error_metric': 'abs_error_raw_directional',
        'error_label': 'Absolute Error',
        'title': 'Overlap',
    },
    'temporal': {
        'manip_col': 'temporal',
        'levels': [1, 2, 3, 4, 5],
        'error_metric': 'abs_error_raw_directional',
        'error_label': 'Absolute Error',
        'title': 'Temporal',
    },
    'mass+size_ratio': {
        'manip_col': 'mass_size_ratio_cat',
        'levels': ['Light', 'Balanced', 'Heavy'],
        'error_metric': 'error_raw_directional',
        'error_label': 'Directional Error',
        'title': 'Mass+Size',
        'filter_subcondition': 'mass+size'
    },
}

SCATTER_COLOR = '#000000'
SCATTER_ALPHA = 0.35
SCATTER_SIZE = 40

# ==================== LOAD DATA ====================

df = pd.read_csv(V5_DATA_DIR / 'human_data_cleaned.csv')
print(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Create egress magnitude and mass/size ratio category
df['egress_magnitude'] = df['egress'].abs()
df['mass_size_ratio'] = df['mass'] / df['size']
def categorize_ratio(ratio):
    if ratio < 0.8:
        return 'Light'
    elif ratio > 1.2:
        return 'Heavy'
    else:
        return 'Balanced'
df['mass_size_ratio_cat'] = df['mass_size_ratio'].apply(categorize_ratio)

# Z-score HQ composite at participant level
hq_by_part = df.groupby('participant')['HQ_composite'].first()
hq_mean = hq_by_part.mean()
hq_std = hq_by_part.std()
df['HQ_zscore'] = (df['HQ_composite'] - hq_mean) / hq_std

hq_scores = df.groupby('participant').agg({
    'HQ_composite': 'first',
    'HQ_zscore': 'first',
}).reset_index()

print(f"HQ z-score range: {hq_scores['HQ_zscore'].min():.2f} to {hq_scores['HQ_zscore'].max():.2f}")

# ==================== COMPUTE NORMALIZED CONFIDENCE ====================

print("\nComputing participant-normalized confidence...")

# Original confidence column
ORIGINAL_CONF = 'slider.response'

# Compute per-participant min/max
part_conf_stats = df.groupby('participant')[ORIGINAL_CONF].agg(['min', 'max']).reset_index()
part_conf_stats.columns = ['participant', 'conf_min', 'conf_max']
part_conf_stats['conf_range'] = part_conf_stats['conf_max'] - part_conf_stats['conf_min']

# Merge back
df = df.merge(part_conf_stats, on='participant', how='left')

# Compute normalized confidence (handle edge cases where range is 0)
df['conf_normalized'] = np.where(
    df['conf_range'] > 0,
    (df[ORIGINAL_CONF] - df['conf_min']) / df['conf_range'],
    0.5  # If no variation, set to middle
)

# Report statistics
print(f"  Participants with no confidence variation: {(part_conf_stats['conf_range'] == 0).sum()}")
print(f"  Mean confidence range: {part_conf_stats['conf_range'].mean():.2f}")
print(f"  Normalized confidence range: {df['conf_normalized'].min():.2f} to {df['conf_normalized'].max():.2f}")

# ==================== HELPER FUNCTIONS ====================

def compute_regression(x, y):
    """Compute regression statistics."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]
    if len(x_clean) < 3:
        return {'r': np.nan, 'p': np.nan, 'slope': np.nan, 'intercept': np.nan, 'n': len(x_clean)}
    slope, intercept, r, p, se = stats.linregress(x_clean, y_clean)
    return {'r': r, 'p': p, 'slope': slope, 'intercept': intercept, 'n': len(x_clean)}

def get_sig_stars(p):
    """Get significance stars for p-value."""
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return ''

def get_violation_color(subcondition, level):
    """Get color for a violation level."""
    colors = VIOLATION_COLORS.get(subcondition, {})
    if level in colors:
        return colors[level]
    numeric_keys = [k for k in colors.keys() if isinstance(k, (int, float))]
    if numeric_keys:
        closest = min(numeric_keys, key=lambda x: abs(x - level))
        return colors[closest]
    return '#666666'


def create_comparison_panel(ax, subcondition, config, df_subcond, hq_scores,
                           metric, metric_label, ylim, show_ylabel=True, show_legend=True):
    """Create a single confidence regression subplot."""

    levels = config['levels']
    manip_col = config['manip_col']

    # Get actual levels present in data
    actual_levels = sorted(df_subcond[manip_col].dropna().unique())
    levels = [l for l in levels if l in actual_levels]

    if len(levels) == 0:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        return {}

    # Participant-level averages for scatter
    part_overall = df_subcond.groupby('participant')[metric].mean().reset_index()
    part_overall = part_overall.merge(hq_scores, on='participant')

    # Scatter points
    ax.scatter(part_overall['HQ_zscore'], part_overall[metric],
               c=SCATTER_COLOR, alpha=SCATTER_ALPHA, s=SCATTER_SIZE,
               edgecolors='white', linewidth=0.5, zorder=2)

    # Compute x range for regression lines
    x_min = part_overall['HQ_zscore'].min()
    x_max = part_overall['HQ_zscore'].max()
    x_line = np.linspace(x_min, x_max, 100)

    # Store regression results
    all_regs = {}
    labels = LEVEL_LABELS.get(subcondition, {})

    # Plot regression line for each level
    for level in levels:
        df_level = df_subcond[df_subcond[manip_col] == level]

        if len(df_level) < 10:
            continue

        # Participant-level means
        part_level = df_level.groupby('participant')[metric].mean().reset_index()
        part_level = part_level.merge(hq_scores, on='participant')

        reg = compute_regression(part_level['HQ_zscore'].values, part_level[metric].values)
        all_regs[level] = reg

        if np.isnan(reg['slope']):
            continue

        color = get_violation_color(subcondition, level)
        linestyle = '-' if reg['p'] < 0.05 else '--'
        linewidth = 3.0 if reg['p'] < 0.05 else 2.0
        alpha = 1.0 if reg['p'] < 0.05 else 0.7

        y_line = reg['slope'] * x_line + reg['intercept']
        label_str = labels.get(level, str(level))
        ax.plot(x_line, y_line, color=color, linestyle=linestyle,
                linewidth=linewidth, alpha=alpha, zorder=3, label=label_str)

    # Overall regression
    overall_reg = compute_regression(part_overall['HQ_zscore'].values, part_overall[metric].values)
    all_regs['Overall'] = overall_reg

    # Formatting
    ax.set_xlabel('HQ Composite (z-scored)', fontsize=FONT_LABEL)
    if show_ylabel:
        ax.set_ylabel(f'Mean {metric_label}', fontsize=FONT_LABEL)
    ax.set_title(metric_label, fontsize=FONT_TITLE, fontweight='bold')
    ax.tick_params(axis='both', labelsize=FONT_TICK)
    ax.set_ylim(ylim)

    if show_legend:
        ax.legend(fontsize=FONT_LEGEND - 2, loc='upper right', framealpha=0.9)

    return all_regs


def create_side_by_side_figure(subcondition, config, df, hq_scores):
    """
    Create 2-panel figure comparing original vs normalized confidence.
    Left: Original (1-5), Right: Normalized (0-1)
    """

    filter_subcond = config.get('filter_subcondition', subcondition)
    df_subcond = df[df['subcondition'] == filter_subcond].copy()

    if len(df_subcond) == 0:
        print(f"  WARNING: No data for {subcondition}")
        return None, None, None

    # Create 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: Original confidence (1-5)
    orig_regs = create_comparison_panel(
        axes[0], subcondition, config, df_subcond, hq_scores,
        ORIGINAL_CONF, 'Confidence (1-5)', ylim=(0.8, 5.2),
        show_ylabel=True, show_legend=True
    )

    # Right panel: Normalized confidence (0-1)
    norm_regs = create_comparison_panel(
        axes[1], subcondition, config, df_subcond, hq_scores,
        'conf_normalized', 'Normalized Confidence (0-1)', ylim=(-0.05, 1.05),
        show_ylabel=True, show_legend=False
    )

    fig.suptitle(f'{config["title"]}: HQ × Confidence Comparison',
                 fontsize=FONT_TITLE + 2, fontweight='bold', y=1.02)

    plt.tight_layout()

    # Save
    output_path = VALIDATION_FIGS_DIR / f'DRAFT_normalized_confidence_{subcondition}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    return orig_regs, norm_regs, output_path


# ==================== MAIN EXECUTION ====================

print("\n" + "=" * 80)
print("GENERATING COMPARISON FIGURES")
print("=" * 80)

all_stats = []

for subcondition, config in SUBCONDITION_CONFIG.items():
    print(f"\n{'-'*60}")
    print(f"{subcondition.upper()}")
    print("-" * 60)

    orig_regs, norm_regs, output_path = create_side_by_side_figure(
        subcondition, config, df, hq_scores
    )

    if output_path:
        print(f"  Saved: {output_path.name}")

        # Collect statistics for comparison
        print(f"\n  ORIGINAL (1-5) vs NORMALIZED (0-1) Comparison:")
        print(f"  {'Level':<12} {'Orig r':<10} {'Orig p':<12} {'Norm r':<10} {'Norm p':<12} {'Change'}")
        print(f"  {'-'*70}")

        labels = LEVEL_LABELS.get(subcondition, {})

        for level in config['levels']:
            if level not in orig_regs or level not in norm_regs:
                continue

            orig = orig_regs[level]
            norm = norm_regs[level]

            if np.isnan(orig['r']) or np.isnan(norm['r']):
                continue

            label = labels.get(level, str(level))
            orig_sig = get_sig_stars(orig['p'])
            norm_sig = get_sig_stars(norm['p'])

            # Determine change direction
            r_diff = norm['r'] - orig['r']
            if abs(r_diff) < 0.01:
                change = "~same"
            elif r_diff > 0:
                change = f"+{r_diff:.3f}"
            else:
                change = f"{r_diff:.3f}"

            print(f"  {label:<12} {orig['r']:+.3f}{orig_sig:<5} p={orig['p']:.3f}  {norm['r']:+.3f}{norm_sig:<5} p={norm['p']:.3f}  {change}")

            # Store for summary
            all_stats.append({
                'subcondition': subcondition,
                'level': label,
                'orig_r': orig['r'],
                'orig_p': orig['p'],
                'norm_r': norm['r'],
                'norm_p': norm['p'],
                'r_change': r_diff,
                'n': orig['n']
            })

        # Overall
        if 'Overall' in orig_regs and 'Overall' in norm_regs:
            orig = orig_regs['Overall']
            norm = norm_regs['Overall']
            r_diff = norm['r'] - orig['r']
            orig_sig = get_sig_stars(orig['p'])
            norm_sig = get_sig_stars(norm['p'])

            if abs(r_diff) < 0.01:
                change = "~same"
            elif r_diff > 0:
                change = f"+{r_diff:.3f}"
            else:
                change = f"{r_diff:.3f}"

            print(f"  {'Overall':<12} {orig['r']:+.3f}{orig_sig:<5} p={orig['p']:.3f}  {norm['r']:+.3f}{norm_sig:<5} p={norm['p']:.3f}  {change}")

            all_stats.append({
                'subcondition': subcondition,
                'level': 'Overall',
                'orig_r': orig['r'],
                'orig_p': orig['p'],
                'norm_r': norm['r'],
                'norm_p': norm['p'],
                'r_change': r_diff,
                'n': orig['n']
            })

# ==================== SUMMARY STATISTICS ====================

print("\n" + "=" * 80)
print("SUMMARY: IMPACT OF NORMALIZATION")
print("=" * 80)

stats_df = pd.DataFrame(all_stats)

# Save to CSV
stats_path = VALIDATION_FIGS_DIR / 'DRAFT_normalized_confidence_stats.csv'
stats_df.to_csv(stats_path, index=False)
print(f"\nSaved statistics to: {stats_path.name}")

# Summary analysis
print("\n1. CORRELATION CHANGES:")
print(f"   Mean r change: {stats_df['r_change'].mean():+.4f}")
print(f"   Median r change: {stats_df['r_change'].median():+.4f}")
print(f"   Range: {stats_df['r_change'].min():.4f} to {stats_df['r_change'].max():.4f}")

print("\n2. SIGNIFICANCE CHANGES:")
orig_sig = (stats_df['orig_p'] < 0.05).sum()
norm_sig = (stats_df['norm_p'] < 0.05).sum()
print(f"   Original significant (p<0.05): {orig_sig}/{len(stats_df)}")
print(f"   Normalized significant (p<0.05): {norm_sig}/{len(stats_df)}")

# Find cases where significance changed
gained_sig = stats_df[(stats_df['orig_p'] >= 0.05) & (stats_df['norm_p'] < 0.05)]
lost_sig = stats_df[(stats_df['orig_p'] < 0.05) & (stats_df['norm_p'] >= 0.05)]

if len(gained_sig) > 0:
    print(f"\n   Gained significance ({len(gained_sig)}):")
    for _, row in gained_sig.iterrows():
        print(f"     {row['subcondition']} {row['level']}: p={row['orig_p']:.3f} -> p={row['norm_p']:.3f}")

if len(lost_sig) > 0:
    print(f"\n   Lost significance ({len(lost_sig)}):")
    for _, row in lost_sig.iterrows():
        print(f"     {row['subcondition']} {row['level']}: p={row['orig_p']:.3f} -> p={row['norm_p']:.3f}")

print("\n3. OVERALL BY SUBCONDITION:")
for subcond in stats_df['subcondition'].unique():
    subcond_df = stats_df[stats_df['subcondition'] == subcond]
    overall = subcond_df[subcond_df['level'] == 'Overall'].iloc[0] if 'Overall' in subcond_df['level'].values else None
    if overall is not None:
        print(f"   {subcond}: r {overall['orig_r']:+.3f} -> {overall['norm_r']:+.3f} (change: {overall['r_change']:+.3f})")

print("\n" + "=" * 80)
print("[VALIDATION COMPLETE]")
print("=" * 80)
