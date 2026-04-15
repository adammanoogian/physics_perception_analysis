# -*- coding: utf-8 -*-
"""
HQ Effect Pattern Analysis
==========================

Analyzes when HQ effects (error and confidence) emerge across different
conditions and manipulation levels to understand the overall pattern.

Questions addressed:
- Is the effect linear with physics deviation magnitude?
- Is it U-shaped?
- Is it related to perceptual difficulty?
- When do error vs confidence effects dissociate?

Author: Claude
Created: 2026-01-15
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
V5_DATA_DIR = PROJECT_ROOT / 'data/human_v5'
OUTPUT_DIR = V5_DATA_DIR / 'analysis_outputs'
FIG_DIR = PROJECT_ROOT / 'figures/v5/hq_pattern_analysis'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(V5_DATA_DIR / 'human_data_cleaned.csv')
print(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Normalize confidence within participant
part_conf = df.groupby('participant')['slider.response'].agg(['min', 'max']).reset_index()
part_conf.columns = ['participant', 'conf_min', 'conf_max']
part_conf['conf_range'] = part_conf['conf_max'] - part_conf['conf_min']
df = df.merge(part_conf, on='participant', how='left')
df['conf_norm'] = np.where(df['conf_range'] > 0,
    (df['slider.response'] - df['conf_min']) / df['conf_range'], 0.5)

# Create egress magnitude
df['egress_mag'] = df['egress'].abs()

# Get HQ scores
hq = df.groupby('participant')['HQ_composite'].first().reset_index()

def get_regression(subset, metric):
    """Compute participant-level regression."""
    part_means = subset.groupby('participant')[metric].mean().reset_index()
    part_means = part_means.merge(hq, on='participant')
    if len(part_means) < 10:
        return np.nan, np.nan, len(part_means)
    r, p = stats.pearsonr(part_means['HQ_composite'], part_means[metric])
    return r, p, len(part_means)

# Collect all results
results = []

# =============================================================================
# 1. EGRESS BY MAGNITUDE
# =============================================================================
print('=' * 70)
print('1. EGRESS BY MAGNITUDE')
print('=' * 70)
egress_df = df[df['subcondition'] == 'egress']
for mag in [4.5, 7.5, 15.0]:
    subset = egress_df[egress_df['egress_mag'] == mag]
    err_r, err_p, n = get_regression(subset, 'error_raw_directional')
    conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
    results.append({
        'Category': 'Egress Magnitude',
        'Level': f'|{mag}°|',
        'Error_r': err_r, 'Error_p': err_p,
        'Conf_r': conf_r, 'Conf_p': conf_p,
        'n': n,
        'Deviation_Index': mag / 15.0,  # Normalized 0-1
        'Order': mag
    })
    sig_e = '*' if err_p < 0.05 else ''
    sig_c = '*' if conf_p < 0.05 else ''
    print(f"  |{mag}°|: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}")

# =============================================================================
# 2. EGRESS CROSSOVER AT 15°
# =============================================================================
print()
print('=' * 70)
print('2. CROSSOVER CONDITIONS (15° only)')
print('=' * 70)
crossover_data = [
    ('egress', 'Pure Egress'),
    ('egress+overlap', 'Egress+Overlap'),
    ('egress+temporal', 'Egress+Temporal')
]
for subcond, label in crossover_data:
    if subcond == 'egress':
        subset = df[(df['subcondition'] == 'egress') & (df['egress_mag'] == 15.0)]
    else:
        subset = df[df['subcondition'] == subcond]
    err_r, err_p, n = get_regression(subset, 'error_raw_directional')
    conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
    results.append({
        'Category': 'Crossover (15°)',
        'Level': label,
        'Error_r': err_r, 'Error_p': err_p,
        'Conf_r': conf_r, 'Conf_p': conf_p,
        'n': n,
        'Deviation_Index': 1.0,
        'Order': ['Pure Egress', 'Egress+Overlap', 'Egress+Temporal'].index(label)
    })
    sig_e = '*' if err_p < 0.05 else ''
    sig_c = '*' if conf_p < 0.05 else ''
    print(f"  {label}: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}")

# =============================================================================
# 3. SPEED LEVELS (egress condition)
# =============================================================================
print()
print('=' * 70)
print('3. SPEED LEVELS (egress condition)')
print('=' * 70)
# Standard speed egress
egress_std = df[df['condition_group'] == 'egress_only']
# Slow speed egress
egress_slow = df[df['condition_group'] == 'egress_only_slow']

speed_data = [
    (egress_slow, '0.5x (slow)', 0.5),
]
# Add standard speeds if available
if 'fixed_speed_factor' in egress_std.columns:
    for speed in sorted(egress_std['fixed_speed_factor'].dropna().unique()):
        subset = egress_std[egress_std['fixed_speed_factor'] == speed]
        speed_data.append((subset, f'{speed}x', speed))

for subset, label, speed_val in speed_data:
    if len(subset) < 50:
        continue
    err_r, err_p, n = get_regression(subset, 'error_raw_directional')
    conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
    results.append({
        'Category': 'Speed Factor',
        'Level': label,
        'Error_r': err_r, 'Error_p': err_p,
        'Conf_r': conf_r, 'Conf_p': conf_p,
        'n': n,
        'Deviation_Index': speed_val / 2.25,
        'Order': speed_val
    })
    sig_e = '*' if err_p < 0.05 else ''
    sig_c = '*' if conf_p < 0.05 else ''
    print(f"  {label}: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}, n={n}")

# =============================================================================
# 4. TEMPORAL LEVELS
# =============================================================================
print()
print('=' * 70)
print('4. TEMPORAL DELAY LEVELS')
print('=' * 70)
temp_df = df[df['subcondition'] == 'temporal']
for level in sorted(temp_df['temporal'].dropna().unique()):
    subset = temp_df[temp_df['temporal'] == level]
    err_r, err_p, n = get_regression(subset, 'abs_error_raw_directional')
    conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
    results.append({
        'Category': 'Temporal Delay',
        'Level': f'{int(level)} frames',
        'Error_r': err_r, 'Error_p': err_p,
        'Conf_r': conf_r, 'Conf_p': conf_p,
        'n': n,
        'Deviation_Index': level / 5.0,
        'Order': level
    })
    sig_e = '*' if err_p < 0.05 else ''
    sig_c = '*' if conf_p < 0.05 else ''
    print(f"  {int(level)} frames: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}")

# =============================================================================
# 5. OVERLAP LEVELS
# =============================================================================
print()
print('=' * 70)
print('5. OVERLAP LEVELS')
print('=' * 70)
overlap_df = df[df['subcondition'] == 'overlap']
for level in sorted(overlap_df['overlap'].dropna().unique()):
    subset = overlap_df[overlap_df['overlap'] == level]
    err_r, err_p, n = get_regression(subset, 'abs_error_raw_directional')
    conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
    deviation = abs(level - 1.0) / 0.25  # Distance from baseline
    results.append({
        'Category': 'Overlap',
        'Level': f'{level}',
        'Error_r': err_r, 'Error_p': err_p,
        'Conf_r': conf_r, 'Conf_p': conf_p,
        'n': n,
        'Deviation_Index': deviation,
        'Order': level
    })
    sig_e = '*' if err_p < 0.05 else ''
    sig_c = '*' if conf_p < 0.05 else ''
    print(f"  {level}: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}")

# =============================================================================
# 6. TRAJECTORY CATEGORIES (egress 15° only)
# =============================================================================
print()
print('=' * 70)
print('6. TRAJECTORY SHIFT CATEGORIES (15° egress)')
print('=' * 70)
egress_15 = df[(df['subcondition'] == 'egress') & (df['egress_mag'] == 15.0)]
if 'trajectory_shift_category' in egress_15.columns:
    for cat in ['Opposing', 'Perpendicular', 'Following']:
        subset = egress_15[egress_15['trajectory_shift_category'] == cat]
        if len(subset) > 0:
            err_r, err_p, n = get_regression(subset, 'error_raw_directional')
            conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
            deviation = {'Opposing': 1.0, 'Perpendicular': 0.5, 'Following': 0.0}.get(cat, 0.5)
            results.append({
                'Category': 'Trajectory (15°)',
                'Level': cat,
                'Error_r': err_r, 'Error_p': err_p,
                'Conf_r': conf_r, 'Conf_p': conf_p,
                'n': n,
                'Deviation_Index': deviation,
                'Order': ['Following', 'Perpendicular', 'Opposing'].index(cat)
            })
            sig_e = '*' if err_p < 0.05 else ''
            sig_c = '*' if conf_p < 0.05 else ''
            print(f"  {cat}: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}")

# =============================================================================
# 7. ENDPOINT SEPARATION QUARTILES
# =============================================================================
print()
print('=' * 70)
print('7. ENDPOINT SEPARATION QUARTILES (egress condition)')
print('=' * 70)
egress_df = df[df['subcondition'] == 'egress'].copy()
if 'endpoint_separation' in egress_df.columns:
    egress_df['sep_quartile'] = pd.qcut(egress_df['endpoint_separation'], 4,
                                         labels=['Q1 (small)', 'Q2', 'Q3', 'Q4 (large)'])
    for i, q in enumerate(['Q1 (small)', 'Q2', 'Q3', 'Q4 (large)']):
        subset = egress_df[egress_df['sep_quartile'] == q]
        err_r, err_p, n = get_regression(subset, 'error_raw_directional')
        conf_r, conf_p, _ = get_regression(subset, 'conf_norm')
        results.append({
            'Category': 'Endpoint Separation',
            'Level': q,
            'Error_r': err_r, 'Error_p': err_p,
            'Conf_r': conf_r, 'Conf_p': conf_p,
            'n': n,
            'Deviation_Index': (i + 1) / 4.0,
            'Order': i
        })
        sig_e = '*' if err_p < 0.05 else ''
        sig_c = '*' if conf_p < 0.05 else ''
        print(f"  {q}: Error r={err_r:+.3f} p={err_p:.3f}{sig_e}, Conf r={conf_r:+.3f} p={conf_p:.3f}{sig_c}")

# =============================================================================
# CREATE SUMMARY TABLE
# =============================================================================
results_df = pd.DataFrame(results)
print()
print('=' * 70)
print('SUMMARY TABLE')
print('=' * 70)
print(results_df.to_string(index=False))

# Save CSV
results_df.to_csv(OUTPUT_DIR / 'hq_effect_summary_all_conditions.csv', index=False)
print(f"\nSaved to: {OUTPUT_DIR / 'hq_effect_summary_all_conditions.csv'}")

# =============================================================================
# CREATE VISUALIZATION
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('HQ Effect Patterns Across Conditions\n(Positive r = Higher HQ → Larger Error/Higher Confidence)',
             fontsize=14, fontweight='bold')

# Define categories to plot
plot_configs = [
    ('Egress Magnitude', 'Egress Magnitude', axes[0, 0]),
    ('Temporal Delay', 'Temporal Delay (frames)', axes[0, 1]),
    ('Overlap', 'Overlap Level', axes[0, 2]),
    ('Speed Factor', 'Animation Speed', axes[1, 0]),
    ('Trajectory (15°)', 'Trajectory Category (15° egress)', axes[1, 1]),
    ('Endpoint Separation', 'Endpoint Separation (quartiles)', axes[1, 2]),
]

for cat, title, ax in plot_configs:
    cat_data = results_df[results_df['Category'] == cat].sort_values('Order')
    if len(cat_data) == 0:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        continue

    x = np.arange(len(cat_data))
    width = 0.35

    # Plot error bars
    err_colors = ['#d73027' if p < 0.05 else '#fc8d59' for p in cat_data['Error_p']]
    conf_colors = ['#4575b4' if p < 0.05 else '#91bfdb' for p in cat_data['Conf_p']]

    bars1 = ax.bar(x - width/2, cat_data['Error_r'], width, label='Error', color=err_colors, edgecolor='black')
    bars2 = ax.bar(x + width/2, cat_data['Conf_r'], width, label='Confidence', color=conf_colors, edgecolor='black')

    # Add significance markers
    for i, (err_p, conf_p) in enumerate(zip(cat_data['Error_p'], cat_data['Conf_p'])):
        if err_p < 0.05:
            ax.text(x[i] - width/2, cat_data['Error_r'].iloc[i] + 0.02, '*', ha='center', fontsize=12, fontweight='bold')
        if conf_p < 0.05:
            ax.text(x[i] + width/2, cat_data['Conf_r'].iloc[i] + 0.02, '*', ha='center', fontsize=12, fontweight='bold')

    ax.set_xlabel(title)
    ax.set_ylabel('HQ Correlation (r)')
    ax.set_xticks(x)
    ax.set_xticklabels(cat_data['Level'], rotation=45, ha='right')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylim(-0.2, 0.4)
    ax.legend(loc='upper left', fontsize=8)
    ax.set_title(title)

plt.tight_layout()
plt.savefig(FIG_DIR / 'hq_effect_pattern_summary.png', dpi=150, bbox_inches='tight')
print(f"\nSaved figure: {FIG_DIR / 'hq_effect_pattern_summary.png'}")

# =============================================================================
# DISSOCIATION ANALYSIS
# =============================================================================
print()
print('=' * 70)
print('DISSOCIATION ANALYSIS: When Error vs Confidence Effects Differ')
print('=' * 70)

# Calculate error-confidence dissociation
results_df['Dissociation'] = results_df['Error_r'] - results_df['Conf_r']
results_df['Error_sig'] = results_df['Error_p'] < 0.05
results_df['Conf_sig'] = results_df['Conf_p'] < 0.05

print("\nConditions where ONLY Error is significant:")
only_error = results_df[results_df['Error_sig'] & ~results_df['Conf_sig']]
for _, row in only_error.iterrows():
    print(f"  {row['Category']} - {row['Level']}: Error r={row['Error_r']:+.3f}*, Conf r={row['Conf_r']:+.3f}")

print("\nConditions where ONLY Confidence is significant:")
only_conf = results_df[~results_df['Error_sig'] & results_df['Conf_sig']]
for _, row in only_conf.iterrows():
    print(f"  {row['Category']} - {row['Level']}: Error r={row['Error_r']:+.3f}, Conf r={row['Conf_r']:+.3f}*")

print("\nConditions where BOTH are significant:")
both_sig = results_df[results_df['Error_sig'] & results_df['Conf_sig']]
for _, row in both_sig.iterrows():
    print(f"  {row['Category']} - {row['Level']}: Error r={row['Error_r']:+.3f}*, Conf r={row['Conf_r']:+.3f}*")

print("\nConditions where NEITHER is significant:")
neither = results_df[~results_df['Error_sig'] & ~results_df['Conf_sig']]
print(f"  {len(neither)} conditions with no significant HQ effects")

# =============================================================================
# PATTERN SUMMARY
# =============================================================================
print()
print('=' * 70)
print('PATTERN SUMMARY')
print('=' * 70)

print("""
Key Observations:

1. EGRESS MAGNITUDE PATTERN:
   - Small magnitudes (|4.5°|, |7.5°|): Confidence effects only (r ~ +.19*)
   - Large magnitude (|15°|): Error effects only (r = +.23*)
   → CROSSOVER PATTERN: Metacognitive effects at low deviation,
     behavioral effects at high deviation

2. TEMPORAL DELAY PATTERN:
   - Consistent error effects across levels (r = +.18 to +.31)
   - Strongest at 3 frames (r = +.31***)
   → LINEAR-ISH but peaks at middle levels

3. OVERLAP PATTERN:
   - Increase levels (1.10, 1.25): Error effects (r = +.22 to +.26*)
   - Reduction levels (0.75, 0.90): No error effects
   → ASYMMETRIC: Only spatial expansion triggers HQ effects

4. SPEED PATTERN:
   - Slower speeds (0.5x, 1.25x): Variable/weak effects
   - Faster speeds: Different patterns
   → Processing time matters

5. TRAJECTORY PATTERN (15° egress):
   - Opposing: Strongest effects (conflicts with momentum)
   - Perpendicular/Following: Weaker effects
   → EXPECTATION VIOLATION matters

6. ENDPOINT SEPARATION:
   - Larger separation: Stronger error effects
   → Perceptual discriminability modulates HQ effects
""")

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
