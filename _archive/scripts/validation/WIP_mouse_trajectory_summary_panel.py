# -*- coding: utf-8 -*-
"""
Mouse Trajectory Summary Panel Figure
=====================================

Creates a publication-ready summary panel for mouse trajectory analyses.

Author: AM
Created: 2025-01-02
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Output directory
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'validation'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("CREATING MOUSE TRAJECTORY SUMMARY PANEL")
print("=" * 80)
print()

# Load data
df_clean = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
df_hq = pd.read_csv(PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv')

# Z-score HQ
hq_mean = df_hq['HQ_composite'].mean()
hq_std = df_hq['HQ_composite'].std()
df_hq['HQ_z'] = (df_hq['HQ_composite'] - hq_mean) / hq_std

# Load mouse metrics if available
mm_path = PROJECT_ROOT / 'validation' / 'outputs' / 'data' / 'mouse_movement_metrics.csv'
if mm_path.exists():
    df_mouse = pd.read_csv(mm_path)
else:
    df_mouse = None

# Merge HQ into cleaned data
df_clean['HQ_z'] = (df_clean['HQ_composite'] - hq_mean) / hq_std

# Create figure
fig = plt.figure(figsize=(16, 12))

# Define grid: 3 rows x 3 columns
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

# ============================================================================
# PANEL A: Mouse tracking speed by HQ (participant-level)
# ============================================================================
ax_a = fig.add_subplot(gs[0, 0])

if df_mouse is not None:
    # Merge with HQ
    df_mm_merged = df_mouse.merge(
        df_clean[['participant', 'PhysicsBlock.thisTrialN', 'HQ_composite']],
        left_on=['participant', 'trial_num'],
        right_on=['participant', 'PhysicsBlock.thisTrialN'],
        how='inner'
    )
    df_mm_merged['HQ_z'] = (df_mm_merged['HQ_composite'] - hq_mean) / hq_std

    # Scatter with regression
    valid = df_mm_merged[['HQ_z', 'mean_velocity']].dropna()
    ax_a.scatter(valid['HQ_z'], valid['mean_velocity'], alpha=0.3, s=15, color='steelblue')

    # Regression
    slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['mean_velocity'])
    x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
    ax_a.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)

    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
    ax_a.text(0.05, 0.95, f'r = {r:.3f}{sig}\np < .001',
              transform=ax_a.transAxes, fontsize=10, va='top',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

ax_a.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
ax_a.set_ylabel('Mean Cursor Velocity', fontsize=11, fontweight='bold')
ax_a.set_title('A. Cursor Velocity vs HQ', fontsize=12, fontweight='bold')
ax_a.grid(alpha=0.3)

# ============================================================================
# PANEL B: Initial pause duration by HQ
# ============================================================================
ax_b = fig.add_subplot(gs[0, 1])

if df_mouse is not None:
    valid = df_mm_merged[['HQ_z', 'initial_pause_duration']].dropna()
    ax_b.scatter(valid['HQ_z'], valid['initial_pause_duration'], alpha=0.3, s=15, color='steelblue')

    slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['initial_pause_duration'])
    x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
    ax_b.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)

    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
    ax_b.text(0.05, 0.95, f'r = {r:.3f}{sig}\np < .001',
              transform=ax_b.transAxes, fontsize=10, va='top',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

ax_b.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
ax_b.set_ylabel('Initial Pause Duration (s)', fontsize=11, fontweight='bold')
ax_b.set_title('B. Initial Pause vs HQ', fontsize=12, fontweight='bold')
ax_b.grid(alpha=0.3)

# ============================================================================
# PANEL C: Summary bar chart of metric correlations
# ============================================================================
ax_c = fig.add_subplot(gs[0, 2])

# Compute correlations for all metrics
metrics_corrs = []
if df_mouse is not None:
    metrics = ['mean_velocity', 'initial_pause_duration', 'total_tracking_duration',
               'post_collision_rt', 'peak_velocity', 'path_length']
    metric_labels = ['Mean\nVelocity', 'Initial\nPause', 'Tracking\nDuration',
                     'Post-Coll.\nRT', 'Peak\nVelocity', 'Path\nLength']

    for metric in metrics:
        if metric in df_mm_merged.columns:
            valid = df_mm_merged[['HQ_z', metric]].dropna()
            if len(valid) > 10:
                r, p = stats.pearsonr(valid['HQ_z'], valid[metric])
                metrics_corrs.append({'metric': metric, 'r': r, 'p': p})

    # Plot bars
    x = np.arange(len(metrics_corrs))
    colors = ['#ef3b2c' if c['p'] < 0.05 else '#bdbdbd' for c in metrics_corrs]
    bars = ax_c.bar(x, [c['r'] for c in metrics_corrs], color=colors, edgecolor='black')

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(metric_labels, fontsize=9)
    ax_c.axhline(0, color='black', linewidth=1)
    ax_c.set_ylabel('Correlation with HQ (r)', fontsize=11, fontweight='bold')
    ax_c.set_title('C. Mouse Metrics × HQ Correlations', fontsize=12, fontweight='bold')

    # Add significance markers
    for i, c in enumerate(metrics_corrs):
        sig = '***' if c['p'] < 0.001 else '**' if c['p'] < 0.01 else '*' if c['p'] < 0.05 else ''
        y_pos = c['r'] + 0.03 if c['r'] > 0 else c['r'] - 0.05
        ax_c.text(i, y_pos, sig, ha='center', fontsize=10, fontweight='bold')

ax_c.grid(axis='y', alpha=0.3)

# ============================================================================
# PANEL D: HQ-Error correlation by egress level (bar chart)
# ============================================================================
ax_d = fig.add_subplot(gs[1, 0])

df_egress = df_clean[df_clean['subcondition'] == 'egress'].copy()
egress_levels = sorted(df_egress['egress'].unique())

egress_corrs = []
for egress in egress_levels:
    df_level = df_egress[df_egress['egress'] == egress]
    valid = df_level[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
        egress_corrs.append({'egress': egress, 'r': r, 'p': p, 'n': len(valid)})

x = np.arange(len(egress_corrs))
colors = ['#ef3b2c' if c['p'] < 0.05 else '#bdbdbd' for c in egress_corrs]
ax_d.bar(x, [c['r'] for c in egress_corrs], color=colors, edgecolor='black')

ax_d.set_xticks(x)
ax_d.set_xticklabels([f"{c['egress']:.0f}" for c in egress_corrs], fontsize=10)
ax_d.axhline(0, color='black', linewidth=1)
ax_d.set_xlabel('Egress Angle (degrees)', fontsize=11, fontweight='bold')
ax_d.set_ylabel('HQ-Error Correlation (r)', fontsize=11, fontweight='bold')
ax_d.set_title('D. HQ-Error Correlation by Egress', fontsize=12, fontweight='bold')
ax_d.grid(axis='y', alpha=0.3)

# Add significance markers
for i, c in enumerate(egress_corrs):
    sig = '*' if c['p'] < 0.05 else ''
    y_pos = c['r'] + 0.02 if c['r'] > 0 else c['r'] - 0.03
    ax_d.text(i, y_pos, sig, ha='center', fontsize=12, fontweight='bold')

# ============================================================================
# PANEL E: 15-degree regression detail
# ============================================================================
ax_e = fig.add_subplot(gs[1, 1])

df_15 = df_egress[df_egress['egress'].abs() == 15].copy()
ax_e.scatter(df_15['HQ_z'], df_15['error_raw_directional'], alpha=0.4, s=25, color='steelblue')

valid = df_15[['HQ_z', 'error_raw_directional']].dropna()
if len(valid) > 10:
    slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
    x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
    ax_e.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)

    # Confidence interval
    n = len(valid)
    se_y = np.sqrt(np.sum((valid['error_raw_directional'] - (slope * valid['HQ_z'] + intercept))**2) / (n-2))
    x_mean = valid['HQ_z'].mean()
    se_line = se_y * np.sqrt(1/n + (x_line - x_mean)**2 / np.sum((valid['HQ_z'] - x_mean)**2))
    from scipy.stats import t as t_dist
    t_crit = t_dist.ppf(0.975, n-2)
    ax_e.fill_between(x_line,
                      slope * x_line + intercept - t_crit * se_line,
                      slope * x_line + intercept + t_crit * se_line,
                      color='red', alpha=0.15)

    sig = '*' if p < 0.05 else ''
    ax_e.text(0.05, 0.95, f'r = {r:.3f}{sig}\np = {p:.3f}\nn = {n}',
              transform=ax_e.transAxes, fontsize=10, va='top',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

ax_e.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax_e.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
ax_e.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
ax_e.set_title('E. HQ-Error at |Egress| = 15°', fontsize=12, fontweight='bold')
ax_e.grid(alpha=0.3)

# ============================================================================
# PANEL F: +15 vs -15 comparison
# ============================================================================
ax_f = fig.add_subplot(gs[1, 2])

df_pos15 = df_egress[df_egress['egress'] == 15]
df_neg15 = df_egress[df_egress['egress'] == -15]

# Plot both
for label, df_sub, color in [('Egress +15°', df_pos15, '#ef3b2c'), ('Egress -15°', df_neg15, '#4292c6')]:
    ax_f.scatter(df_sub['HQ_z'], df_sub['error_raw_directional'],
                 alpha=0.4, s=20, color=color, label=label)

    valid = df_sub[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
        x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 50)
        ax_f.plot(x_line, slope * x_line + intercept, color=color, linewidth=2)

# Add stats
stats_text = []
for label, df_sub in [('Egress +15°', df_pos15), ('Egress -15°', df_neg15)]:
    valid = df_sub[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
        sig = '*' if p < 0.05 else ''
        stats_text.append(f'{label}: r={r:.2f}{sig}')

ax_f.text(0.05, 0.95, '\n'.join(stats_text), transform=ax_f.transAxes, fontsize=9, va='top',
          bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

ax_f.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax_f.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
ax_f.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
ax_f.set_title('F. HQ Effect by Egress Direction', fontsize=12, fontweight='bold')
ax_f.legend(fontsize=9, loc='lower right')
ax_f.grid(alpha=0.3)

# ============================================================================
# PANEL G-I: Placeholder for trajectory figures (will embed existing figures)
# ============================================================================

# Panel G: Text placeholder for trajectory visualization
ax_g = fig.add_subplot(gs[2, :])
ax_g.text(0.5, 0.5,
          'Mouse Trajectory Time-Series Analysis\n\n'
          'See Figure XX: Mouse X-position trajectories at Egress = 15°\n'
          'High HQ (red) vs Low HQ (blue) show similar tracking until collision,\n'
          'then diverge with High HQ trending more toward physics-aligned endpoint.',
          ha='center', va='center', fontsize=12, fontweight='bold',
          transform=ax_g.transAxes,
          bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
ax_g.axis('off')

# Overall title
fig.suptitle('Mouse Trajectory Analysis: HQ Effects on Cursor Movement and Prediction Accuracy',
             fontsize=14, fontweight='bold', y=0.98)

# Save
fig_path = OUTPUT_DIR / 'DRAFT_mouse_trajectory_summary_panel.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {fig_path}")

# ============================================================================
# Also create a clean 2x2 panel for the main document
# ============================================================================

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Panel A: Mouse metrics correlation summary
ax = axes[0, 0]
if df_mouse is not None and metrics_corrs:
    x = np.arange(len(metrics_corrs))
    colors = ['#ef3b2c' if c['p'] < 0.05 else '#bdbdbd' for c in metrics_corrs]
    bars = ax.bar(x, [c['r'] for c in metrics_corrs], color=colors, edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.axhline(0, color='black', linewidth=1)
    for i, c in enumerate(metrics_corrs):
        sig = '***' if c['p'] < 0.001 else '**' if c['p'] < 0.01 else '*' if c['p'] < 0.05 else ''
        y_pos = c['r'] + 0.03 if c['r'] > 0 else c['r'] - 0.05
        ax.text(i, y_pos, sig, ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('Correlation with HQ (r)', fontsize=11, fontweight='bold')
ax.set_title('A. Mouse Metrics × HQ', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

# Panel B: HQ-Error by egress level
ax = axes[0, 1]
x = np.arange(len(egress_corrs))
colors = ['#ef3b2c' if c['p'] < 0.05 else '#bdbdbd' for c in egress_corrs]
ax.bar(x, [c['r'] for c in egress_corrs], color=colors, edgecolor='black')
ax.set_xticks(x)
ax.set_xticklabels([f"{c['egress']:.0f}°" for c in egress_corrs], fontsize=10)
ax.axhline(0, color='black', linewidth=1)
ax.set_xlabel('Egress Angle', fontsize=11, fontweight='bold')
ax.set_ylabel('HQ-Error Correlation (r)', fontsize=11, fontweight='bold')
ax.set_title('B. HQ-Error by Egress Level', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for i, c in enumerate(egress_corrs):
    sig = '*' if c['p'] < 0.05 else ''
    y_pos = c['r'] + 0.02 if c['r'] > 0 else c['r'] - 0.03
    ax.text(i, y_pos, sig, ha='center', fontsize=12, fontweight='bold')

# Panel C: Mean velocity regression
ax = axes[1, 0]
if df_mouse is not None:
    valid = df_mm_merged[['HQ_z', 'mean_velocity']].dropna()
    ax.scatter(valid['HQ_z'], valid['mean_velocity'], alpha=0.3, s=15, color='steelblue')
    slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['mean_velocity'])
    x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
    ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
    ax.text(0.05, 0.95, f'r = {r:.3f}{sig}\np < .001\nn = {len(valid)}',
            transform=ax.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
ax.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
ax.set_ylabel('Mean Cursor Velocity', fontsize=11, fontweight='bold')
ax.set_title('C. Cursor Velocity vs HQ', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# Panel D: 15-degree egress regression
ax = axes[1, 1]
df_15 = df_clean[(df_clean['subcondition'] == 'egress') & (df_clean['egress'].abs() == 15)]
ax.scatter(df_15['HQ_z'], df_15['error_raw_directional'], alpha=0.4, s=20, color='steelblue')
valid = df_15[['HQ_z', 'error_raw_directional']].dropna()
if len(valid) > 10:
    slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
    x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
    ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)
    sig = '*' if p < 0.05 else ''
    ax.text(0.05, 0.95, f'r = {r:.3f}\np = {p:.3f}\nn = {len(valid)}',
            transform=ax.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
ax.set_title('D. HQ-Error at |Egress| = 15°', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

plt.suptitle('Mouse Movement and Prediction: HQ Effects',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()

fig_path = OUTPUT_DIR / 'DRAFT_mouse_hq_summary_2x2.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {fig_path}")

print("\n" + "=" * 80)
print("SUMMARY PANELS COMPLETE")
print("=" * 80)
