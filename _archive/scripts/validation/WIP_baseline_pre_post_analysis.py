# -*- coding: utf-8 -*-
"""
WIP: Baseline Pre vs Post Analysis
==================================

Compares baseline control trials before (pre) and after (post) exposure to
physics violations.

- Pre: control_natural_physics_start (paths 0-5, 6 trials)
- Post: control_natural_physics_end (paths 70-73, 4 trials)

Analyses:
1. Pre vs Post comparison plots (absolute error, confidence)
2. HQ regressions for pre and post separately (overlaid)
3. Within-subjects ANOVA: Pre vs Post

Author: AM
Created: 2026-01-01
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Paths
DATA_FILE = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
HQ_FILE = PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv'
OUTPUT_DIR = PROJECT_ROOT / 'figures' / 'validation' / 'baseline_pre_post'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Color scheme
COLORS = {
    'pre': '#2166ac',   # Blue
    'post': '#b2182b',  # Red
    'low_hq': '#4292c6',
    'high_hq': '#ef3b2c'
}


def load_data():
    """Load and prepare data."""
    df = pd.read_csv(DATA_FILE)
    df['participant'] = df['participant'].astype(str)

    # Load HQ scores
    df_hq = pd.read_csv(HQ_FILE)
    df_hq['participant'] = df_hq['participant'].astype(str)

    # Merge HQ if not already present
    if 'HQ_composite' not in df.columns:
        df = df.merge(df_hq[['participant', 'HQ_composite', 'cluster_k2_label']],
                      on='participant', how='left')

    # Filter to control trials only
    df_control = df[df['condition_group'].isin([
        'control_natural_physics_start',
        'control_natural_physics_end'
    ])].copy()

    # Create pre/post label
    df_control['phase'] = df_control['condition_group'].map({
        'control_natural_physics_start': 'Pre',
        'control_natural_physics_end': 'Post'
    })

    # Compute absolute error
    df_control['abs_error'] = df_control['error_raw_directional'].abs()

    print(f"Loaded {len(df_control)} control trials")
    print(f"Pre trials: {(df_control['phase'] == 'Pre').sum()}")
    print(f"Post trials: {(df_control['phase'] == 'Post').sum()}")
    print(f"Participants with both: {len(set(df_control[df_control['phase']=='Pre']['participant']) & set(df_control[df_control['phase']=='Post']['participant']))}")

    return df_control


def aggregate_by_participant(df):
    """Aggregate to participant-level means for pre and post."""
    agg = df.groupby(['participant', 'phase']).agg({
        'abs_error': 'mean',
        'slider.response': 'mean',
        'HQ_composite': 'first',
        'cluster_k2_label': 'first'
    }).reset_index()

    agg.columns = ['participant', 'phase', 'abs_error', 'confidence', 'HQ_composite', 'HQ_group']

    return agg


def run_within_subjects_anova(df_agg):
    """Run within-subjects paired t-test/ANOVA for pre vs post."""
    print("\n" + "="*80)
    print("WITHIN-SUBJECTS ANALYSIS: PRE vs POST")
    print("="*80)

    # Get participants with both pre and post
    pre = df_agg[df_agg['phase'] == 'Pre'].set_index('participant')
    post = df_agg[df_agg['phase'] == 'Post'].set_index('participant')

    # Find common participants
    common = list(set(pre.index) & set(post.index))
    print(f"\nParticipants with both pre and post: {len(common)}")

    pre_common = pre.loc[common]
    post_common = post.loc[common]

    results = {}

    for metric, label in [('abs_error', 'Absolute Error'), ('confidence', 'Confidence')]:
        print(f"\n--- {label} ---")

        pre_vals = pre_common[metric].values
        post_vals = post_common[metric].values

        # Descriptives
        print(f"Pre:  M = {pre_vals.mean():.4f}, SD = {pre_vals.std():.4f}")
        print(f"Post: M = {post_vals.mean():.4f}, SD = {post_vals.std():.4f}")

        # Paired t-test
        t_stat, p_val = stats.ttest_rel(pre_vals, post_vals)

        # Effect size (Cohen's d for paired samples)
        diff = post_vals - pre_vals
        d = diff.mean() / diff.std()

        print(f"\nPaired t-test: t({len(common)-1}) = {t_stat:.3f}, p = {p_val:.4f}")
        print(f"Cohen's d = {d:.3f}")

        # Direction
        if post_vals.mean() > pre_vals.mean():
            direction = "Post > Pre"
        else:
            direction = "Pre > Post"
        print(f"Direction: {direction}")

        results[metric] = {
            'pre_mean': pre_vals.mean(),
            'pre_sd': pre_vals.std(),
            'post_mean': post_vals.mean(),
            'post_sd': post_vals.std(),
            't': t_stat,
            'p': p_val,
            'd': d,
            'n': len(common)
        }

    return results, pre_common, post_common


def run_hq_regressions(df_agg):
    """Run HQ regressions for pre and post separately."""
    print("\n" + "="*80)
    print("HQ REGRESSIONS: PRE vs POST")
    print("="*80)

    results = {}

    for phase in ['Pre', 'Post']:
        phase_data = df_agg[df_agg['phase'] == phase].dropna(subset=['HQ_composite'])

        print(f"\n--- {phase} ---")
        print(f"N = {len(phase_data)}")

        for metric, label in [('abs_error', 'Absolute Error'), ('confidence', 'Confidence')]:
            r, p = stats.pearsonr(phase_data['HQ_composite'], phase_data[metric])
            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            print(f"  HQ x {label}: r = {r:.3f}, p = {p:.4f} {sig}")

            results[f'{phase.lower()}_{metric}'] = {'r': r, 'p': p, 'n': len(phase_data)}

    return results


def plot_pre_post_comparison(df_agg, metric, label, filename):
    """Create pre vs post comparison plot with boxplots and individual lines."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: Boxplot comparison
    ax1 = axes[0]

    # Get data in wide format for paired visualization
    pre = df_agg[df_agg['phase'] == 'Pre'].set_index('participant')
    post = df_agg[df_agg['phase'] == 'Post'].set_index('participant')
    common = list(set(pre.index) & set(post.index))

    pre_vals = pre.loc[common, metric].values
    post_vals = post.loc[common, metric].values

    # Boxplot
    bp = ax1.boxplot([pre_vals, post_vals],
                     labels=['Pre\n(Start)', 'Post\n(End)'],
                     patch_artist=True,
                     widths=0.6)

    bp['boxes'][0].set_facecolor(COLORS['pre'])
    bp['boxes'][1].set_facecolor(COLORS['post'])
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_alpha(0.7)

    # Individual participant lines
    for i in range(len(common)):
        ax1.plot([1, 2], [pre_vals[i], post_vals[i]],
                 color='gray', alpha=0.2, linewidth=0.5)

    # Mean line
    ax1.plot([1, 2], [pre_vals.mean(), post_vals.mean()],
             color='black', linewidth=3, marker='o', markersize=10, zorder=5)

    # Stats annotation
    t_stat, p_val = stats.ttest_rel(pre_vals, post_vals)
    sig_str = f"t = {t_stat:.2f}, p = {p_val:.4f}"
    if p_val < 0.001:
        sig_str = f"t = {t_stat:.2f}, p < .001***"
    elif p_val < 0.01:
        sig_str = f"t = {t_stat:.2f}, p = {p_val:.3f}**"
    elif p_val < 0.05:
        sig_str = f"t = {t_stat:.2f}, p = {p_val:.3f}*"

    ax1.set_title(f'{label}: Pre vs Post\n{sig_str}', fontweight='bold', fontsize=12)
    ax1.set_ylabel(label, fontweight='bold')
    ax1.set_xlabel('Phase', fontweight='bold')

    # Right panel: HQ regressions overlaid
    ax2 = axes[1]

    pre_data = df_agg[(df_agg['phase'] == 'Pre') & df_agg['HQ_composite'].notna()]
    post_data = df_agg[(df_agg['phase'] == 'Post') & df_agg['HQ_composite'].notna()]

    # Pre scatter and regression
    ax2.scatter(pre_data['HQ_composite'], pre_data[metric],
                c=COLORS['pre'], alpha=0.6, s=50, label='Pre', edgecolors='white')

    # Post scatter and regression
    ax2.scatter(post_data['HQ_composite'], post_data[metric],
                c=COLORS['post'], alpha=0.6, s=50, label='Post', edgecolors='white')

    # Regression lines
    for data, color, phase_label in [(pre_data, COLORS['pre'], 'Pre'),
                                      (post_data, COLORS['post'], 'Post')]:
        if len(data) > 2:
            slope, intercept, r, p, se = stats.linregress(data['HQ_composite'], data[metric])
            x_line = np.linspace(data['HQ_composite'].min(), data['HQ_composite'].max(), 100)
            y_line = slope * x_line + intercept

            linestyle = '-' if p < 0.05 else '--'
            ax2.plot(x_line, y_line, color=color, linewidth=2, linestyle=linestyle)

            # Add r and p to legend
            sig = "*" if p < 0.05 else ""
            ax2.plot([], [], color=color, linestyle=linestyle, linewidth=2,
                     label=f'{phase_label}: r={r:.2f}, p={p:.3f}{sig}')

    ax2.set_xlabel('HQ Composite (z-scored)', fontweight='bold')
    ax2.set_ylabel(label, fontweight='bold')
    ax2.set_title(f'HQ x {label} by Phase\n(solid = p<.05, dashed = ns)', fontweight='bold', fontsize=12)
    ax2.legend(loc='best', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def plot_combined_panel(df_agg):
    """Create a combined 2x2 panel with all analyses."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Get common participants
    pre = df_agg[df_agg['phase'] == 'Pre'].set_index('participant')
    post = df_agg[df_agg['phase'] == 'Post'].set_index('participant')
    common = list(set(pre.index) & set(post.index))

    metrics = [('abs_error', 'Absolute Error'), ('confidence', 'Confidence')]

    for row, (metric, label) in enumerate(metrics):
        pre_vals = pre.loc[common, metric].values
        post_vals = post.loc[common, metric].values

        # Left: Boxplot
        ax1 = axes[row, 0]
        bp = ax1.boxplot([pre_vals, post_vals],
                         labels=['Pre\n(Start)', 'Post\n(End)'],
                         patch_artist=True, widths=0.6)

        bp['boxes'][0].set_facecolor(COLORS['pre'])
        bp['boxes'][1].set_facecolor(COLORS['post'])
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_alpha(0.7)

        # Individual lines
        for i in range(len(common)):
            ax1.plot([1, 2], [pre_vals[i], post_vals[i]],
                     color='gray', alpha=0.15, linewidth=0.5)

        # Mean line
        ax1.plot([1, 2], [pre_vals.mean(), post_vals.mean()],
                 color='black', linewidth=3, marker='o', markersize=10, zorder=5)

        t_stat, p_val = stats.ttest_rel(pre_vals, post_vals)
        sig_str = f"t({len(common)-1}) = {t_stat:.2f}, p = {p_val:.3f}"
        if p_val < 0.05:
            sig_str += "*"

        ax1.set_title(f'{label}: Pre vs Post\n{sig_str}', fontweight='bold')
        ax1.set_ylabel(label, fontweight='bold')
        ax1.set_xlabel('Phase', fontweight='bold')

        # Right: HQ regressions
        ax2 = axes[row, 1]

        pre_data = df_agg[(df_agg['phase'] == 'Pre') & df_agg['HQ_composite'].notna()]
        post_data = df_agg[(df_agg['phase'] == 'Post') & df_agg['HQ_composite'].notna()]

        ax2.scatter(pre_data['HQ_composite'], pre_data[metric],
                    c=COLORS['pre'], alpha=0.5, s=40, label='Pre', edgecolors='white')
        ax2.scatter(post_data['HQ_composite'], post_data[metric],
                    c=COLORS['post'], alpha=0.5, s=40, label='Post', edgecolors='white')

        legend_entries = []
        for data, color, phase_label in [(pre_data, COLORS['pre'], 'Pre'),
                                          (post_data, COLORS['post'], 'Post')]:
            if len(data) > 2:
                slope, intercept, r, p, se = stats.linregress(data['HQ_composite'], data[metric])
                x_line = np.linspace(data['HQ_composite'].min(), data['HQ_composite'].max(), 100)
                y_line = slope * x_line + intercept

                linestyle = '-' if p < 0.05 else '--'
                ax2.plot(x_line, y_line, color=color, linewidth=2.5, linestyle=linestyle)

                sig = "*" if p < 0.05 else ""
                legend_entries.append(f'{phase_label}: r={r:.2f}, p={p:.3f}{sig}')

        ax2.set_xlabel('HQ Composite', fontweight='bold')
        ax2.set_ylabel(label, fontweight='bold')
        ax2.set_title(f'HQ x {label} by Phase', fontweight='bold')

        # Custom legend
        handles = [plt.Line2D([0], [0], color=COLORS['pre'], linewidth=2, label=legend_entries[0] if len(legend_entries) > 0 else 'Pre'),
                   plt.Line2D([0], [0], color=COLORS['post'], linewidth=2, label=legend_entries[1] if len(legend_entries) > 1 else 'Post')]
        ax2.legend(handles=handles, loc='best', fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'DRAFT_baseline_pre_post_combined.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: DRAFT_baseline_pre_post_combined.png")


def main():
    print("="*80)
    print("BASELINE PRE vs POST ANALYSIS")
    print("="*80)

    # Load data
    df = load_data()

    # Aggregate to participant level
    df_agg = aggregate_by_participant(df)
    print(f"\nAggregated to {len(df_agg)} participant-phase observations")

    # Run within-subjects ANOVA
    anova_results, pre_common, post_common = run_within_subjects_anova(df_agg)

    # Run HQ regressions
    hq_results = run_hq_regressions(df_agg)

    # Create plots
    print("\n" + "="*80)
    print("CREATING PLOTS")
    print("="*80)

    plot_pre_post_comparison(df_agg, 'abs_error', 'Absolute Error',
                             'DRAFT_baseline_pre_post_abs_error.png')
    plot_pre_post_comparison(df_agg, 'confidence', 'Confidence',
                             'DRAFT_baseline_pre_post_confidence.png')
    plot_combined_panel(df_agg)

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    print("\n--- WITHIN-SUBJECTS PAIRED T-TESTS ---")
    for metric in ['abs_error', 'confidence']:
        r = anova_results[metric]
        label = 'Absolute Error' if metric == 'abs_error' else 'Confidence'
        sig = "***" if r['p'] < 0.001 else ("**" if r['p'] < 0.01 else ("*" if r['p'] < 0.05 else ""))
        print(f"{label}: Pre M={r['pre_mean']:.4f} -> Post M={r['post_mean']:.4f}, "
              f"t({r['n']-1})={r['t']:.2f}, p={r['p']:.4f}{sig}, d={r['d']:.2f}")

    print("\n--- HQ REGRESSIONS ---")
    for key, r in hq_results.items():
        sig = "*" if r['p'] < 0.05 else ""
        print(f"{key}: r={r['r']:.3f}, p={r['p']:.4f}{sig}, n={r['n']}")

    print(f"\nPlots saved to: {OUTPUT_DIR}")

    return df_agg, anova_results, hq_results


if __name__ == '__main__':
    df_agg, anova_results, hq_results = main()
