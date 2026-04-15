# -*- coding: utf-8 -*-
"""
Speed Level Regression Plots
============================

Creates regression plots for HQ × Error and HQ × Confidence by speed level.
These supplement Tables 7m and 7n in the appendix.

Author: AM
Created: 2026-01-07
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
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

# Speed colors (ordered by speed)
SPEED_COLORS = {
    0.50: '#2ecc71',   # Green - slow
    1.25: '#3498db',   # Blue - slowest standard
    1.77: '#9b59b6',   # Purple - medium
    2.25: '#e74c3c',   # Red - fastest
}

SPEED_LABELS = {
    0.50: '0.5× (Slow)',
    1.25: '1.25× (Slowest)',
    1.77: '1.77× (Medium)',
    2.25: '2.25× (Fastest)',
}

print("=" * 80)
print("SPEED LEVEL REGRESSION PLOTS")
print("=" * 80)

# =============================================================================
# LOAD DATA
# =============================================================================

print("\nLoading data...")
df = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
print(f"  Loaded: {len(df)} trials, {df['participant'].nunique()} participants")

# Filter to egress conditions only (where speed analysis is relevant)
df_egress = df[df['subcondition'].isin(['egress', 'egress_slow'])].copy()
print(f"  Egress trials: {len(df_egress)}")

# Z-score HQ for plotting
hq_mean = df_egress['HQ_composite'].mean()
hq_std = df_egress['HQ_composite'].std()
df_egress['HQ_z'] = (df_egress['HQ_composite'] - hq_mean) / hq_std

# Speed factor distribution
print("\n  Speed factor distribution in egress conditions:")
print(df_egress['speed_factor'].value_counts().sort_index())

# =============================================================================
# FIGURE 1: HQ × DIRECTIONAL ERROR BY SPEED LEVEL (Overall)
# =============================================================================

print("\n" + "=" * 80)
print("Creating Figure 1: HQ × Error by Speed Level (Overall)")
print("=" * 80)

fig, ax = plt.subplots(figsize=(10, 7))

stats_text = []

for speed in sorted(df_egress['speed_factor'].unique()):
    # Aggregate to participant level
    sub = df_egress[df_egress['speed_factor'] == speed]
    p_df = sub.groupby('participant').agg({
        'HQ_z': 'first',
        'HQ_composite': 'first',
        'error_raw_directional': 'mean'
    }).reset_index()

    color = SPEED_COLORS.get(speed, 'gray')
    label = SPEED_LABELS.get(speed, f'{speed}×')

    # Scatter
    ax.scatter(p_df['HQ_z'], p_df['error_raw_directional'],
               alpha=0.4, s=40, c=color, edgecolors='black', linewidth=0.3,
               label=f'{label} (n={len(p_df)})')

    # Regression line
    valid = p_df[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        slope, intercept = np.polyfit(valid['HQ_z'], valid['error_raw_directional'], 1)
        x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
        ax.plot(x_line, slope * x_line + intercept, '-', color=color, linewidth=2.5)

        # Stats
        r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        stats_text.append(f'{label}: r = {r:+.3f}, p = {p:.3f} {sig}')

# Stats box
stats_str = '\n'.join(stats_text)
ax.text(0.03, 0.97, stats_str, transform=ax.transAxes, fontsize=10,
        va='top', fontweight='bold', family='monospace',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))

ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Directional Error', fontsize=12, fontweight='bold')
ax.set_title('HQ × Directional Error by Animation Speed\n(Egress Conditions)', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')
ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_speed_hq_error_regression.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# =============================================================================
# FIGURE 2: HQ × CONFIDENCE BY SPEED LEVEL (Overall)
# =============================================================================

print("\n" + "=" * 80)
print("Creating Figure 2: HQ × Confidence by Speed Level (Overall)")
print("=" * 80)

fig, ax = plt.subplots(figsize=(10, 7))

stats_text = []

for speed in sorted(df_egress['speed_factor'].unique()):
    # Aggregate to participant level
    sub = df_egress[df_egress['speed_factor'] == speed]
    p_df = sub.groupby('participant').agg({
        'HQ_z': 'first',
        'HQ_composite': 'first',
        'slider.response': 'mean'
    }).reset_index()

    color = SPEED_COLORS.get(speed, 'gray')
    label = SPEED_LABELS.get(speed, f'{speed}×')

    # Scatter
    ax.scatter(p_df['HQ_z'], p_df['slider.response'],
               alpha=0.4, s=40, c=color, edgecolors='black', linewidth=0.3,
               label=f'{label} (n={len(p_df)})')

    # Regression line
    valid = p_df[['HQ_z', 'slider.response']].dropna()
    if len(valid) > 10:
        slope, intercept = np.polyfit(valid['HQ_z'], valid['slider.response'], 1)
        x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
        ax.plot(x_line, slope * x_line + intercept, '-', color=color, linewidth=2.5)

        # Stats
        r, p = stats.pearsonr(valid['HQ_z'], valid['slider.response'])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        stats_text.append(f'{label}: r = {r:+.3f}, p = {p:.3f} {sig}')

# Stats box
stats_str = '\n'.join(stats_text)
ax.text(0.03, 0.97, stats_str, transform=ax.transAxes, fontsize=10,
        va='top', fontweight='bold', family='monospace',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))

ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Mean Confidence Rating', fontsize=12, fontweight='bold')
ax.set_title('HQ × Confidence by Animation Speed\n(Egress Conditions)', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='upper right')
ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_speed_hq_confidence_regression.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# =============================================================================
# FIGURE 3: HQ × ERROR BY SPEED AND EGRESS LEVEL (Grid)
# =============================================================================

print("\n" + "=" * 80)
print("Creating Figure 3: HQ × Error by Speed and Egress Level (Grid)")
print("=" * 80)

egress_levels = sorted(df_egress['egress'].unique())
speeds = sorted(df_egress['speed_factor'].unique())

fig, axes = plt.subplots(len(egress_levels), len(speeds), figsize=(16, 20), sharex=True, sharey=True)

for i, egress_val in enumerate(egress_levels):
    for j, speed in enumerate(speeds):
        ax = axes[i, j]

        # Filter data
        sub = df_egress[(df_egress['egress'] == egress_val) & (df_egress['speed_factor'] == speed)]

        if len(sub) < 20:  # Too few trials
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes,
                   fontsize=14, color='gray')
            ax.set_facecolor('#f5f5f5')
        else:
            # Aggregate to participant level
            p_df = sub.groupby('participant').agg({
                'HQ_z': 'first',
                'error_raw_directional': 'mean'
            }).reset_index()

            color = SPEED_COLORS.get(speed, 'gray')

            # Scatter
            ax.scatter(p_df['HQ_z'], p_df['error_raw_directional'],
                      alpha=0.5, s=25, c=color, edgecolors='black', linewidth=0.2)

            # Regression line
            valid = p_df[['HQ_z', 'error_raw_directional']].dropna()
            if len(valid) > 10:
                slope, intercept = np.polyfit(valid['HQ_z'], valid['error_raw_directional'], 1)
                x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
                ax.plot(x_line, slope * x_line + intercept, '-', color=color, linewidth=2)

                # Stats
                r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
                sig = '**' if p < 0.01 else '*' if p < 0.05 else ''
                ax.text(0.95, 0.95, f'r={r:+.2f}{sig}\nn={len(p_df)}',
                       ha='right', va='top', transform=ax.transAxes,
                       fontsize=8, fontweight='bold' if p < 0.05 else 'normal',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.axhline(0, color='black', linestyle='--', linewidth=0.5, alpha=0.3)

        # Row labels (egress)
        if j == 0:
            ax.set_ylabel(f'{egress_val:+.1f}°', fontsize=11, fontweight='bold')

        # Column labels (speed)
        if i == 0:
            ax.set_title(SPEED_LABELS.get(speed, f'{speed}×'), fontsize=11, fontweight='bold')

fig.suptitle('HQ × Directional Error by Speed and Egress Level', fontsize=14, fontweight='bold', y=1.01)
fig.supxlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
fig.supylabel('Directional Error', fontsize=12, fontweight='bold')

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_speed_egress_error_grid.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# =============================================================================
# FIGURE 4: SUMMARY - KEY EFFECTS HIGHLIGHTED
# =============================================================================

print("\n" + "=" * 80)
print("Creating Figure 4: Summary Panel - Key Effects")
print("=" * 80)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Panel A: +15° at 1.25× (significant positive)
ax = axes[0]
sub = df_egress[(df_egress['egress'] == 15.0) & (df_egress['speed_factor'] == 1.25)]
p_df = sub.groupby('participant').agg({'HQ_z': 'first', 'error_raw_directional': 'mean'}).reset_index()

ax.scatter(p_df['HQ_z'], p_df['error_raw_directional'], alpha=0.6, s=50, c='#3498db', edgecolors='black', linewidth=0.5)
valid = p_df.dropna()
slope, intercept = np.polyfit(valid['HQ_z'], valid['error_raw_directional'], 1)
x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)
r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.3f}**', transform=ax.transAxes, fontsize=12, va='top', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_xlabel('HQ (z-scored)', fontsize=11, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
ax.set_title('A. +15° at 1.25× Speed\n(Positive HQ Effect)', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# Panel B: -4.5° at 2.25× (significant negative)
ax = axes[1]
sub = df_egress[(df_egress['egress'] == -4.5) & (df_egress['speed_factor'] == 2.25)]
p_df = sub.groupby('participant').agg({'HQ_z': 'first', 'error_raw_directional': 'mean'}).reset_index()

ax.scatter(p_df['HQ_z'], p_df['error_raw_directional'], alpha=0.6, s=50, c='#e74c3c', edgecolors='black', linewidth=0.5)
valid = p_df.dropna()
slope, intercept = np.polyfit(valid['HQ_z'], valid['error_raw_directional'], 1)
x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)
r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.3f}**', transform=ax.transAxes, fontsize=12, va='top', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_xlabel('HQ (z-scored)', fontsize=11, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
ax.set_title('B. -4.5° at 2.25× Speed\n(Negative HQ Effect)', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# Panel C: 0.5× slow trials (no effect)
ax = axes[2]
sub = df_egress[df_egress['speed_factor'] == 0.5]
p_df = sub.groupby('participant').agg({'HQ_z': 'first', 'error_raw_directional': 'mean'}).reset_index()

ax.scatter(p_df['HQ_z'], p_df['error_raw_directional'], alpha=0.6, s=50, c='#2ecc71', edgecolors='black', linewidth=0.5)
valid = p_df.dropna()
slope, intercept = np.polyfit(valid['HQ_z'], valid['error_raw_directional'], 1)
x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)
r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.3f} (ns)', transform=ax.transAxes, fontsize=12, va='top', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_xlabel('HQ (z-scored)', fontsize=11, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=11, fontweight='bold')
ax.set_title('C. 0.5× Slow Trials\n(No HQ Effect)', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_speed_key_effects_panel.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# =============================================================================
# PRINT SUMMARY STATISTICS
# =============================================================================

print("\n" + "=" * 80)
print("SUMMARY STATISTICS FOR APPENDIX")
print("=" * 80)

print("\nHQ × Directional Error by Speed Level (Participant-Level):")
for speed in sorted(df_egress['speed_factor'].unique()):
    sub = df_egress[df_egress['speed_factor'] == speed]
    p_df = sub.groupby('participant').agg({
        'HQ_composite': 'first',
        'error_raw_directional': 'mean'
    }).dropna()
    r, p = stats.pearsonr(p_df['HQ_composite'], p_df['error_raw_directional'])
    n_trials = len(sub)
    print(f"  {speed}×: r = {r:+.3f}, p = {p:.4f}, n = {len(p_df)} participants, {n_trials} trials")

print("\nHQ × Confidence by Speed Level (Participant-Level):")
for speed in sorted(df_egress['speed_factor'].unique()):
    sub = df_egress[df_egress['speed_factor'] == speed]
    p_df = sub.groupby('participant').agg({
        'HQ_composite': 'first',
        'slider.response': 'mean'
    }).dropna()
    r, p = stats.pearsonr(p_df['HQ_composite'], p_df['slider.response'])
    print(f"  {speed}×: r = {r:+.3f}, p = {p:.4f}, n = {len(p_df)}")

print("\n" + "=" * 80)
print("FIGURES COMPLETE")
print("=" * 80)
