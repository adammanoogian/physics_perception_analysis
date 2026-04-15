# -*- coding: utf-8 -*-
"""
Waiting Behavior Figures for Publication
=========================================

Creates publication-ready figures for waiting behavior analysis:
1. Panel figure: HQ × wait time regression + boxplots by HQ group
2. Condition-specific regression plot with 3 lines

Author: AM
Created: 2026-01-03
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

# Colors
HQ_COLORS = {'Low HQ': '#4292c6', 'High HQ': '#ef3b2c'}
CONDITION_COLORS = {
    'Slow trials': '#e74c3c',
    'Egress conditions': '#3498db',
    'Other conditions': '#2ecc71'
}

print("=" * 80)
print("WAITING BEHAVIOR PUBLICATION FIGURES")
print("=" * 80)

# ============================================================================
# LOAD DATA
# ============================================================================

print("\nLoading data...")

# Load waiting behavior metrics
df = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'analysis_outputs' / 'waiting_behavior_metrics.csv')
print(f"  Loaded: {len(df)} trials")

# Exclude control conditions (no collision)
df = df[~df['subcondition'].isin(['control_start', 'control_end', 'no_manipulation'])].copy()
print(f"  After excluding control conditions: {len(df)} trials")

# Load HQ scores for grouping
df_hq = pd.read_csv(PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv')

# Z-score HQ
hq_mean = df['HQ_composite'].mean()
hq_std = df['HQ_composite'].std()
df['HQ_z'] = (df['HQ_composite'] - hq_mean) / hq_std

# Create participant-level aggregation
df_participant = df.groupby('participant').agg({
    'HQ_composite': 'first',
    'HQ_z': 'first',
    'initial_wait_time': 'mean',
    'mean_velocity': 'mean',
    'immediate_mover': 'mean',
    'wait_until_occlusion': 'mean'
}).reset_index()

# Add HQ group (median split for visualization)
median_hq = df_participant['HQ_composite'].median()
df_participant['HQ_group'] = df_participant['HQ_composite'].apply(
    lambda x: 'High HQ' if x >= median_hq else 'Low HQ'
)

print(f"  Participants: {len(df_participant)}")
print(f"  Low HQ: {(df_participant['HQ_group'] == 'Low HQ').sum()}")
print(f"  High HQ: {(df_participant['HQ_group'] == 'High HQ').sum()}")

# ============================================================================
# FIGURE 1: PANEL - HQ × WAIT TIME + BOXPLOTS
# ============================================================================

print("\n" + "=" * 80)
print("Creating Figure 1: HQ × Wait Time Panel")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel A: Regression plot - HQ × Initial Wait Time
ax = axes[0]

# Scatter
ax.scatter(df_participant['HQ_z'], df_participant['initial_wait_time'],
           alpha=0.6, s=60, c='steelblue', edgecolors='black', linewidth=0.5)

# Regression line
valid = df_participant[['HQ_z', 'initial_wait_time']].dropna()
slope, intercept = np.polyfit(valid['HQ_z'], valid['initial_wait_time'], 1)
x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2.5)

# Stats
r, p = stats.pearsonr(valid['HQ_z'], valid['initial_wait_time'])
ax.text(0.05, 0.95, f'r = {r:+.3f}\np = {p:.3f}', transform=ax.transAxes,
        fontsize=12, va='top', fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))

ax.set_xlabel('HQ Composite (z-scored)', fontsize=13, fontweight='bold')
ax.set_ylabel('Mean Initial Wait Time (s)', fontsize=13, fontweight='bold')
ax.set_title('A. HQ Predicts Longer Wait Before Movement', fontsize=14, fontweight='bold')
ax.tick_params(axis='both', labelsize=11)
ax.grid(alpha=0.3)

# Panel B: Boxplots - Immediate mover % and Wait until occlusion % by HQ group
ax = axes[1]

# Prepare data for grouped boxplot
plot_data = []
for _, row in df_participant.iterrows():
    plot_data.append({
        'HQ Group': row['HQ_group'],
        'Metric': 'Immediate Mover',
        'Proportion': row['immediate_mover']
    })
    plot_data.append({
        'HQ Group': row['HQ_group'],
        'Metric': 'Wait Until Occlusion',
        'Proportion': row['wait_until_occlusion']
    })

df_plot = pd.DataFrame(plot_data)

# Create grouped boxplot
sns.boxplot(data=df_plot, x='Metric', y='Proportion', hue='HQ Group',
            palette=HQ_COLORS, ax=ax, width=0.6)

# Add individual points
sns.stripplot(data=df_plot, x='Metric', y='Proportion', hue='HQ Group',
              palette=HQ_COLORS, ax=ax, dodge=True, alpha=0.4, size=4,
              legend=False)

# Stats annotations
# Immediate mover
low_im = df_participant[df_participant['HQ_group'] == 'Low HQ']['immediate_mover']
high_im = df_participant[df_participant['HQ_group'] == 'High HQ']['immediate_mover']
t_im, p_im = stats.ttest_ind(low_im, high_im)

# Wait until occlusion
low_wo = df_participant[df_participant['HQ_group'] == 'Low HQ']['wait_until_occlusion']
high_wo = df_participant[df_participant['HQ_group'] == 'High HQ']['wait_until_occlusion']
t_wo, p_wo = stats.ttest_ind(low_wo, high_wo)

# Add significance bars
y_max = df_plot['Proportion'].max() + 0.05
ax.plot([-.2, .2], [y_max, y_max], 'k-', linewidth=1.5)
sig_im = '**' if p_im < 0.01 else '*' if p_im < 0.05 else 'ns'
ax.text(0, y_max + 0.02, sig_im, ha='center', fontsize=12, fontweight='bold')

ax.plot([.8, 1.2], [y_max, y_max], 'k-', linewidth=1.5)
sig_wo = '**' if p_wo < 0.01 else '*' if p_wo < 0.05 else 'ns'
ax.text(1, y_max + 0.02, sig_wo, ha='center', fontsize=12, fontweight='bold')

ax.set_xlabel('', fontsize=13)
ax.set_ylabel('Proportion of Trials', fontsize=13, fontweight='bold')
ax.set_title('B. Waiting Behavior by HQ Group', fontsize=14, fontweight='bold')
ax.tick_params(axis='both', labelsize=11)
ax.legend(title='', fontsize=11, loc='upper right')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_waiting_behavior_panel.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# ============================================================================
# FIGURE 2: CONDITION-SPECIFIC REGRESSION
# ============================================================================

print("\n" + "=" * 80)
print("Creating Figure 2: Condition-Specific Regression")
print("=" * 80)

fig, ax = plt.subplots(figsize=(10, 7))

# Define condition groups
condition_groups = {
    'Slow trials': ['egress_slow', 'mass+size_slow'],
    'Egress conditions': ['egress', 'egress+overlap', 'egress+temporal'],
    'Other conditions': ['mass+size', 'overlap', 'temporal']
}

stats_text = []

for group_name, conds in condition_groups.items():
    # Filter to this condition group
    sub_df = df[df['subcondition'].isin(conds)]

    # Aggregate to participant level
    p_df = sub_df.groupby('participant').agg({
        'HQ_composite': 'first',
        'initial_wait_time': 'mean'
    }).reset_index()

    # Z-score HQ within this subset (use global z-score for consistency)
    p_df['HQ_z'] = (p_df['HQ_composite'] - hq_mean) / hq_std

    # Scatter
    color = CONDITION_COLORS[group_name]
    ax.scatter(p_df['HQ_z'], p_df['initial_wait_time'],
               alpha=0.5, s=50, c=color, edgecolors='black', linewidth=0.3,
               label=f'{group_name} (n={len(p_df)})')

    # Regression line
    valid = p_df[['HQ_z', 'initial_wait_time']].dropna()
    if len(valid) > 10:
        slope, intercept = np.polyfit(valid['HQ_z'], valid['initial_wait_time'], 1)
        x_line = np.array([valid['HQ_z'].min(), valid['HQ_z'].max()])
        ax.plot(x_line, slope * x_line + intercept, '-', color=color, linewidth=2.5)

        # Stats
        r, p = stats.pearsonr(valid['HQ_z'], valid['initial_wait_time'])
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        stats_text.append(f'{group_name}: r = {r:+.3f}, p = {p:.3f} {sig}')

# Add stats box
stats_str = '\n'.join(stats_text)
ax.text(0.03, 0.97, stats_str, transform=ax.transAxes, fontsize=11,
        va='top', fontweight='bold', family='monospace',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))

ax.set_xlabel('HQ Composite (z-scored)', fontsize=13, fontweight='bold')
ax.set_ylabel('Mean Initial Wait Time (s)', fontsize=13, fontweight='bold')
ax.set_title('HQ × Wait Time by Condition Type', fontsize=14, fontweight='bold')
ax.tick_params(axis='both', labelsize=11)
ax.legend(fontsize=11, loc='upper right')
ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_waiting_behavior_by_condition.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved: {fig_path.name}")

# ============================================================================
# PRINT SUMMARY STATISTICS
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY STATISTICS FOR DOCUMENTATION")
print("=" * 80)

print("\nParticipant-Level Correlations (excluding baseline):")
for metric, label in [('initial_wait_time', 'Wait Time'),
                      ('immediate_mover', 'Immediate Mover %'),
                      ('wait_until_occlusion', 'Wait Until Occlusion %')]:
    valid = df_participant[['HQ_composite', metric]].dropna()
    r, p = stats.pearsonr(valid['HQ_composite'], valid[metric])
    print(f"  HQ × {label}: r = {r:+.3f}, p = {p:.4f}")

print("\nBy Condition Type (participant-level):")
for group_name, conds in condition_groups.items():
    sub_df = df[df['subcondition'].isin(conds)]
    p_df = sub_df.groupby('participant').agg({
        'HQ_composite': 'first',
        'initial_wait_time': 'mean'
    }).reset_index()

    valid = p_df[['HQ_composite', 'initial_wait_time']].dropna()
    r, p = stats.pearsonr(valid['HQ_composite'], valid['initial_wait_time'])
    print(f"  {group_name}: r = {r:+.3f}, p = {p:.4f}, n = {len(valid)}")

print("\nGroup Differences (median split):")
print(f"  Immediate Mover: Low HQ = {low_im.mean():.3f}, High HQ = {high_im.mean():.3f}, t = {t_im:.2f}, p = {p_im:.4f}")
print(f"  Wait Until Occlusion: Low HQ = {low_wo.mean():.3f}, High HQ = {high_wo.mean():.3f}, t = {t_wo:.2f}, p = {p_wo:.4f}")

print("\n" + "=" * 80)
print("FIGURES COMPLETE")
print("=" * 80)
