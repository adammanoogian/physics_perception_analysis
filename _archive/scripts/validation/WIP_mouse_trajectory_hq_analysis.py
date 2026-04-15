# -*- coding: utf-8 -*-
"""
Mouse Trajectory Analysis with Continuous HQ
=============================================

Comprehensive mouse trajectory analysis using continuous (z-scored) HQ composite.

Analyses:
1. Decision style distribution by HQ (continuous)
2. Mouse tracking metrics correlation with HQ
3. Egress trajectory analysis by HQ terciles (for visualization)
4. Performance by decision style across egress levels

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

# HQ colors
HQ_COLORS = {'Low HQ': '#4292c6', 'High HQ': '#ef3b2c'}

print("=" * 80)
print("MOUSE TRAJECTORY ANALYSIS WITH CONTINUOUS HQ")
print("=" * 80)
print()

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading data...")

# Load cleaned behavioral data
df_clean = pd.read_csv(PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv')
print(f"  Behavioral data: {len(df_clean)} trials, {df_clean['participant'].nunique()} participants")

# Load HQ scores
df_hq = pd.read_csv(PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv')
print(f"  HQ scores: {len(df_hq)} participants")

# Load decision style data if available
ds_path = PROJECT_ROOT / 'validation' / 'outputs' / 'data' / 'decision_style_clusters.csv'
if ds_path.exists():
    df_decision = pd.read_csv(ds_path)
    print(f"  Decision styles: {len(df_decision)} trials")
else:
    df_decision = None
    print("  Decision styles: NOT FOUND - will skip decision style analysis")

# Load mouse movement metrics if available
mm_path = PROJECT_ROOT / 'validation' / 'outputs' / 'data' / 'mouse_movement_metrics.csv'
if mm_path.exists():
    df_mouse = pd.read_csv(mm_path)
    print(f"  Mouse metrics: {len(df_mouse)} trials")
else:
    df_mouse = None
    print("  Mouse metrics: NOT FOUND - will skip mouse metrics analysis")

# Z-score HQ composite for participant-level analyses
hq_mean = df_hq['HQ_composite'].mean()
hq_std = df_hq['HQ_composite'].std()
df_hq['HQ_z'] = (df_hq['HQ_composite'] - hq_mean) / hq_std
print(f"\n  HQ composite: mean={hq_mean:.3f}, SD={hq_std:.3f}")
print(f"  HQ z-scored range: [{df_hq['HQ_z'].min():.2f}, {df_hq['HQ_z'].max():.2f}]")

# Create HQ terciles for visualization
df_hq['HQ_tercile'] = pd.qcut(df_hq['HQ_composite'], q=3, labels=['Low', 'Medium', 'High'])
tercile_counts = df_hq['HQ_tercile'].value_counts()
print(f"\n  HQ terciles: {tercile_counts.to_dict()}")

# ============================================================================
# 1. DECISION STYLE ANALYSIS BY CONTINUOUS HQ
# ============================================================================

if df_decision is not None:
    print("\n" + "=" * 80)
    print("1. DECISION STYLE ANALYSIS BY CONTINUOUS HQ")
    print("=" * 80)

    # Merge decision style with HQ
    df_ds_merged = df_decision.merge(
        df_hq[['participant', 'HQ_composite', 'HQ_z', 'HQ_tercile']],
        on='participant',
        how='inner'
    )
    print(f"\nMerged decision style data: {len(df_ds_merged)} trials")

    # Get participant-level decision style (most common style per participant)
    participant_style = df_ds_merged.groupby('participant')['decision_style'].agg(
        lambda x: x.value_counts().index[0] if len(x) > 0 else None
    ).reset_index()
    participant_style.columns = ['participant', 'dominant_style']

    # Merge with HQ
    df_participant_ds = participant_style.merge(
        df_hq[['participant', 'HQ_composite', 'HQ_z', 'HQ_tercile']],
        on='participant',
        how='inner'
    )

    print(f"\nParticipant-level dominant styles: {len(df_participant_ds)}")
    print(f"Style distribution: {df_participant_ds['dominant_style'].value_counts().to_dict()}")

    # Statistical test: Is HQ different across decision styles?
    style_groups = []
    for style in df_participant_ds['dominant_style'].unique():
        style_data = df_participant_ds[df_participant_ds['dominant_style'] == style]['HQ_composite']
        style_groups.append(style_data)

    if len(style_groups) >= 2:
        h_stat, p_kruskal = stats.kruskal(*style_groups)
        print(f"\nKruskal-Wallis test (HQ by decision style): H={h_stat:.2f}, p={p_kruskal:.4f}")

    # Create figure: Decision style by HQ
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel A: HQ distribution by decision style (boxplot)
    ax = axes[0]
    style_order = ['tracker', 'waiter', 'mixed']
    style_colors = {'tracker': '#2ecc71', 'waiter': '#e74c3c', 'mixed': '#f39c12'}

    df_plot = df_participant_ds[df_participant_ds['dominant_style'].isin(style_order)]
    sns.boxplot(data=df_plot, x='dominant_style', y='HQ_composite',
                order=style_order, palette=style_colors, ax=ax)
    sns.stripplot(data=df_plot, x='dominant_style', y='HQ_composite',
                  order=style_order, color='black', alpha=0.4, size=4, ax=ax)

    ax.set_xlabel('Decision Style', fontsize=12, fontweight='bold')
    ax.set_ylabel('HQ Composite', fontsize=12, fontweight='bold')
    ax.set_title('A. HQ by Decision Style', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Add stats annotation
    if len(style_groups) >= 2:
        sig_text = f'Kruskal-Wallis: H={h_stat:.1f}, p={p_kruskal:.3f}'
        ax.text(0.5, 0.98, sig_text, transform=ax.transAxes, ha='center', va='top',
                fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Panel B: Decision style proportions by HQ tercile
    ax = axes[1]

    # Count by tercile and style
    tercile_style_counts = df_ds_merged.groupby(['HQ_tercile', 'decision_style']).size().unstack(fill_value=0)
    tercile_style_props = tercile_style_counts.div(tercile_style_counts.sum(axis=1), axis=0)

    # Reorder columns if they exist
    cols_order = [c for c in style_order if c in tercile_style_props.columns]
    tercile_style_props = tercile_style_props[cols_order]

    tercile_style_props.plot(kind='bar', stacked=True, ax=ax,
                             color=[style_colors.get(c, 'gray') for c in cols_order],
                             edgecolor='black', linewidth=0.5)

    ax.set_xlabel('HQ Tercile', fontsize=12, fontweight='bold')
    ax.set_ylabel('Proportion', fontsize=12, fontweight='bold')
    ax.set_title('B. Decision Style by HQ Tercile', fontsize=13, fontweight='bold')
    ax.legend(title='Style', fontsize=9, title_fontsize=10)
    ax.set_xticklabels(['Low', 'Medium', 'High'], rotation=0)
    ax.grid(axis='y', alpha=0.3)

    # Panel C: Continuous regression
    ax = axes[2]

    # For regression, encode styles numerically
    style_map = {'tracker': 0, 'waiter': 1, 'mixed': 0.5}
    df_plot['style_numeric'] = df_plot['dominant_style'].map(style_map)

    # Scatter with jitter
    for style in style_order:
        style_data = df_plot[df_plot['dominant_style'] == style]
        jitter = np.random.normal(0, 0.05, len(style_data))
        ax.scatter(style_data['HQ_z'], style_data['style_numeric'] + jitter,
                   color=style_colors[style], alpha=0.6, s=50, label=style.capitalize())

    # Correlation
    valid = df_plot[['HQ_z', 'style_numeric']].dropna()
    if len(valid) > 10:
        r, p = stats.pearsonr(valid['HQ_z'], valid['style_numeric'])
        ax.text(0.05, 0.95, f'r = {r:.3f}\np = {p:.3f}', transform=ax.transAxes,
                fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Decision Style\n(0=tracker, 0.5=mixed, 1=waiter)', fontsize=11, fontweight='bold')
    ax.set_title('C. HQ vs Decision Style', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = OUTPUT_DIR / 'DRAFT_decision_style_by_hq.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {fig_path}")

# ============================================================================
# 2. MOUSE METRICS CORRELATION WITH CONTINUOUS HQ
# ============================================================================

if df_mouse is not None:
    print("\n" + "=" * 80)
    print("2. MOUSE METRICS CORRELATION WITH CONTINUOUS HQ")
    print("=" * 80)

    # Merge mouse metrics with behavioral data to get HQ
    df_mm_merged = df_mouse.merge(
        df_clean[['participant', 'PhysicsBlock.thisTrialN', 'HQ_composite', 'subcondition', 'egress']],
        left_on=['participant', 'trial_num'],
        right_on=['participant', 'PhysicsBlock.thisTrialN'],
        how='inner'
    )

    # Z-score HQ at trial level
    df_mm_merged['HQ_z'] = (df_mm_merged['HQ_composite'] - hq_mean) / hq_std

    print(f"\nMerged mouse metrics: {len(df_mm_merged)} trials")

    # Key metrics to analyze
    metrics = [
        'total_tracking_duration', 'post_collision_rt', 'initial_pause_duration',
        'mean_velocity', 'peak_velocity', 'path_length'
    ]

    # Filter to available metrics
    available_metrics = [m for m in metrics if m in df_mm_merged.columns]

    # Compute correlations with HQ
    print("\nCorrelations with HQ composite (z-scored):")
    print("-" * 60)

    results = []
    for metric in available_metrics:
        valid = df_mm_merged[['HQ_z', metric]].dropna()
        if len(valid) > 10:
            r, p = stats.pearsonr(valid['HQ_z'], valid[metric])
            results.append({
                'metric': metric,
                'r': r,
                'p': p,
                'n': len(valid),
                'sig': '*' if p < 0.05 else ''
            })
            print(f"  {metric:30s}: r = {r:+.3f}, p = {p:.4f} {results[-1]['sig']}")

    df_results = pd.DataFrame(results)

    # Create correlation figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(available_metrics[:6]):
        ax = axes[idx]

        valid = df_mm_merged[['HQ_z', metric, 'subcondition']].dropna()

        # Scatter plot
        ax.scatter(valid['HQ_z'], valid[metric], alpha=0.3, s=15, color='steelblue')

        # Regression line
        slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid[metric])
        x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2, alpha=0.8)

        # Stats annotation
        sig = '*' if p < 0.05 else ''
        ax.text(0.05, 0.95, f'r = {r:+.3f}{sig}\np = {p:.4f}\nn = {len(valid)}',
                transform=ax.transAxes, fontsize=10, va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel('HQ Composite (z-scored)', fontsize=11, fontweight='bold')
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.set_title(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)

    # Hide unused axes
    for idx in range(len(available_metrics), len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Mouse Movement Metrics vs HQ Composite (Trial-Level)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    fig_path = OUTPUT_DIR / 'DRAFT_mouse_metrics_hq_correlations.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {fig_path}")

# ============================================================================
# 3. EGRESS TRIALS: MOUSE TRACKING BY HQ
# ============================================================================

print("\n" + "=" * 80)
print("3. EGRESS TRIALS: PERFORMANCE BY HQ")
print("=" * 80)

# Filter to egress trials only
df_egress = df_clean[df_clean['subcondition'] == 'egress'].copy()
print(f"\nEgress trials: {len(df_egress)}")

# Z-score HQ
df_egress['HQ_z'] = (df_egress['HQ_composite'] - hq_mean) / hq_std

# Create HQ tercile for this subset
df_egress['HQ_tercile'] = pd.qcut(df_egress['HQ_composite'], q=3, labels=['Low', 'Medium', 'High'])

# Analyze error by egress level and HQ
egress_levels = sorted(df_egress['egress'].unique())
print(f"Egress levels: {egress_levels}")

# Compute stats by egress level
print("\nHQ-Error correlations by egress level:")
print("-" * 60)

egress_stats = []
for egress in egress_levels:
    df_level = df_egress[df_egress['egress'] == egress]
    valid = df_level[['HQ_z', 'error_raw_directional']].dropna()

    if len(valid) > 10:
        r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
        egress_stats.append({
            'egress': egress,
            'r': r,
            'p': p,
            'n': len(valid),
            'sig': '*' if p < 0.05 else ''
        })
        print(f"  Egress {egress:+6.1f}: r = {r:+.3f}, p = {p:.4f} {egress_stats[-1]['sig']} (n={len(valid)})")

# Create figure: Error by egress level and HQ
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
axes = axes.flatten()

for idx, egress in enumerate(egress_levels[:8]):
    ax = axes[idx]
    df_level = df_egress[df_egress['egress'] == egress]

    # Scatter
    ax.scatter(df_level['HQ_z'], df_level['error_raw_directional'],
               alpha=0.4, s=20, color='steelblue')

    # Regression line
    valid = df_level[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
        x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
        color = 'red' if p < 0.05 else 'gray'
        ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=2, alpha=0.8)

        sig = '*' if p < 0.05 else ''
        ax.text(0.05, 0.95, f'r = {r:+.3f}{sig}\np = {p:.3f}',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('HQ (z-scored)', fontsize=10)
    ax.set_ylabel('Directional Error', fontsize=10)
    ax.set_title(f'Egress = {egress}', fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3)

# Hide unused axes
for idx in range(len(egress_levels), len(axes)):
    axes[idx].axis('off')

plt.suptitle('Directional Error vs HQ Composite by Egress Level',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()

fig_path = OUTPUT_DIR / 'DRAFT_egress_error_by_hq_level.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved: {fig_path}")

# ============================================================================
# 4. COMBINED EGRESS ANALYSIS: HIGH-MAGNITUDE TRIALS
# ============================================================================

print("\n" + "=" * 80)
print("4. HIGH-MAGNITUDE EGRESS ANALYSIS (15 DEGREE)")
print("=" * 80)

# Focus on 15-degree trials (where we saw the effect)
df_15deg = df_egress[df_egress['egress'].abs() == 15].copy()
print(f"\n15-degree trials: {len(df_15deg)}")

# Correlation
valid = df_15deg[['HQ_z', 'error_raw_directional']].dropna()
if len(valid) > 10:
    r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
    print(f"HQ-Error correlation at 15 degrees: r = {r:+.3f}, p = {p:.4f}")

# Create combined figure: 15-degree analysis
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Panel A: Error distribution by HQ tercile
ax = axes[0]
tercile_order = ['Low', 'Medium', 'High']
tercile_colors = {'Low': '#4292c6', 'Medium': '#fd8d3c', 'High': '#ef3b2c'}

# Filter to valid HQ tercile data
df_15deg_valid = df_15deg[df_15deg['HQ_tercile'].isin(tercile_order)]

sns.boxplot(data=df_15deg_valid, x='HQ_tercile', y='error_raw_directional',
            order=tercile_order, palette=tercile_colors, ax=ax)
sns.stripplot(data=df_15deg_valid, x='HQ_tercile', y='error_raw_directional',
              order=tercile_order, color='black', alpha=0.3, size=3, ax=ax)

ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('HQ Tercile', fontsize=12, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=12, fontweight='bold')
ax.set_title('A. Error Distribution (|Egress|=15)', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

# Add ANOVA stats
if len(df_15deg_valid) > 0:
    groups = [df_15deg_valid[df_15deg_valid['HQ_tercile'] == t]['error_raw_directional'].dropna()
              for t in tercile_order if t in df_15deg_valid['HQ_tercile'].unique()]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        f_stat, p_anova = stats.f_oneway(*groups)
        ax.text(0.5, 0.98, f'F = {f_stat:.2f}, p = {p_anova:.3f}',
                transform=ax.transAxes, ha='center', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Panel B: Continuous regression
ax = axes[1]
ax.scatter(df_15deg['HQ_z'], df_15deg['error_raw_directional'],
           alpha=0.4, s=30, color='steelblue')

# Regression line
valid = df_15deg[['HQ_z', 'error_raw_directional']].dropna()
if len(valid) > 10:
    slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
    x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
    ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2, alpha=0.8)

    # Confidence band
    from scipy.stats import t as t_dist
    n = len(valid)
    se_y = np.sqrt(np.sum((valid['error_raw_directional'] - (slope * valid['HQ_z'] + intercept))**2) / (n-2))
    x_mean = valid['HQ_z'].mean()
    se_line = se_y * np.sqrt(1/n + (x_line - x_mean)**2 / np.sum((valid['HQ_z'] - x_mean)**2))
    t_crit = t_dist.ppf(0.975, n-2)

    ax.fill_between(x_line,
                    slope * x_line + intercept - t_crit * se_line,
                    slope * x_line + intercept + t_crit * se_line,
                    color='red', alpha=0.15)

    sig = '*' if p < 0.05 else ''
    ax.text(0.05, 0.95, f'r = {r:+.3f}{sig}\np = {p:.4f}\nn = {n}',
            transform=ax.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=12, fontweight='bold')
ax.set_title('B. HQ-Error Regression (|Egress|=15)', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3)

# Panel C: Effect by egress direction (+15 vs -15)
ax = axes[2]

# Split by egress direction
df_pos15 = df_egress[df_egress['egress'] == 15]
df_neg15 = df_egress[df_egress['egress'] == -15]

# Correlations
results_dir = []
for label, df_subset in [('Egress +15', df_pos15), ('Egress -15', df_neg15)]:
    valid = df_subset[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
        results_dir.append({'direction': label, 'r': r, 'p': p, 'n': len(valid)})

        # Plot
        color = '#e74c3c' if '+15' in label else '#3498db'
        ax.scatter(df_subset['HQ_z'], df_subset['error_raw_directional'],
                   alpha=0.4, s=25, color=color, label=f'{label} (r={r:.2f})')

# Regression lines
for label, df_subset, color in [('Egress +15', df_pos15, '#e74c3c'), ('Egress -15', df_neg15, '#3498db')]:
    valid = df_subset[['HQ_z', 'error_raw_directional']].dropna()
    if len(valid) > 10:
        slope, intercept, r, p, se = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
        x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=2, alpha=0.8)

ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
ax.set_ylabel('Directional Error', fontsize=12, fontweight='bold')
ax.set_title('C. HQ Effect by Egress Direction', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = OUTPUT_DIR / 'DRAFT_15deg_egress_hq_analysis.png'
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved: {fig_path}")

# ============================================================================
# 5. DECISION STYLE PERFORMANCE ON EGRESS TRIALS
# ============================================================================

if df_decision is not None:
    print("\n" + "=" * 80)
    print("5. DECISION STYLE PERFORMANCE ON EGRESS TRIALS")
    print("=" * 80)

    # Merge decision style with egress trials
    df_egress_ds = df_egress.merge(
        df_decision[['participant', 'trial_num', 'decision_style']],
        left_on=['participant', 'PhysicsBlock.thisTrialN'],
        right_on=['participant', 'trial_num'],
        how='inner'
    )
    print(f"\nEgress trials with decision style: {len(df_egress_ds)}")

    if len(df_egress_ds) > 50:
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        style_order = ['tracker', 'waiter', 'mixed']
        style_colors = {'tracker': '#2ecc71', 'waiter': '#e74c3c', 'mixed': '#f39c12'}

        # Panel A: Error by decision style (15-degree only)
        ax = axes[0]
        df_15_ds = df_egress_ds[df_egress_ds['egress'].abs() == 15]

        if len(df_15_ds) > 0:
            df_plot = df_15_ds[df_15_ds['decision_style'].isin(style_order)]
            sns.boxplot(data=df_plot, x='decision_style', y='error_raw_directional',
                        order=style_order, palette=style_colors, ax=ax)
            sns.stripplot(data=df_plot, x='decision_style', y='error_raw_directional',
                          order=style_order, color='black', alpha=0.3, size=3, ax=ax)

            # Stats
            groups = [df_plot[df_plot['decision_style'] == s]['error_raw_directional'].dropna()
                      for s in style_order if s in df_plot['decision_style'].unique()]
            groups = [g for g in groups if len(g) > 0]
            if len(groups) >= 2:
                f_stat, p_anova = stats.f_oneway(*groups)
                ax.text(0.5, 0.98, f'F = {f_stat:.2f}, p = {p_anova:.3f}',
                        transform=ax.transAxes, ha='center', va='top', fontsize=9,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel('Decision Style', fontsize=12, fontweight='bold')
        ax.set_ylabel('Directional Error', fontsize=12, fontweight='bold')
        ax.set_title('A. Error by Decision Style (|Egress|=15)', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # Panel B: HQ-Error correlation within each decision style
        ax = axes[1]

        for style in style_order:
            df_style = df_15_ds[df_15_ds['decision_style'] == style]
            valid = df_style[['HQ_z', 'error_raw_directional']].dropna()

            if len(valid) > 10:
                r, p = stats.pearsonr(valid['HQ_z'], valid['error_raw_directional'])
                ax.scatter(valid['HQ_z'], valid['error_raw_directional'],
                           alpha=0.4, s=25, color=style_colors[style],
                           label=f'{style.capitalize()} (r={r:.2f}, p={p:.3f})')

                # Regression line
                slope, intercept, _, _, _ = stats.linregress(valid['HQ_z'], valid['error_raw_directional'])
                x_line = np.linspace(valid['HQ_z'].min(), valid['HQ_z'].max(), 50)
                ax.plot(x_line, slope * x_line + intercept, color=style_colors[style],
                        linewidth=2, alpha=0.8)

        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel('HQ Composite (z-scored)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Directional Error', fontsize=12, fontweight='bold')
        ax.set_title('B. HQ-Error by Decision Style', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # Panel C: Does HQ moderate decision style effect?
        ax = axes[2]

        # For each tercile, show error by decision style
        tercile_order = ['Low', 'Medium', 'High']
        x_positions = np.arange(len(tercile_order))
        width = 0.25

        for i, style in enumerate(style_order):
            means = []
            sems = []
            for tercile in tercile_order:
                subset = df_15_ds[(df_15_ds['HQ_tercile'] == tercile) &
                                  (df_15_ds['decision_style'] == style)]
                if len(subset) > 0:
                    means.append(subset['error_raw_directional'].mean())
                    sems.append(subset['error_raw_directional'].sem())
                else:
                    means.append(0)
                    sems.append(0)

            ax.bar(x_positions + i * width - width, means, width,
                   label=style.capitalize(), color=style_colors[style],
                   yerr=sems, capsize=3, alpha=0.8)

        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel('HQ Tercile', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mean Directional Error', fontsize=12, fontweight='bold')
        ax.set_title('C. Decision Style x HQ Interaction', fontsize=13, fontweight='bold')
        ax.set_xticks(x_positions)
        ax.set_xticklabels(tercile_order)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        fig_path = OUTPUT_DIR / 'DRAFT_decision_style_egress_performance.png'
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\nSaved: {fig_path}")

# ============================================================================
# 6. SUMMARY STATISTICS TABLE
# ============================================================================

print("\n" + "=" * 80)
print("6. SUMMARY")
print("=" * 80)

print("\n--- Key Findings ---")
print()

# Print egress stats
if egress_stats:
    print("HQ-Error correlations by egress magnitude:")
    for stat in egress_stats:
        print(f"  Egress {stat['egress']:+6.1f}: r = {stat['r']:+.3f}, p = {stat['p']:.4f} {stat['sig']}")

print(f"\nGenerated figures in: {OUTPUT_DIR}")
print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
