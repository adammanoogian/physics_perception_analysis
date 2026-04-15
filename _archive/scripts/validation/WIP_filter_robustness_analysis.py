# -*- coding: utf-8 -*-
"""
Filter Robustness Analysis
==========================

Systematically test how HQ x egress effects vary across different
Error SD and RT SD filter thresholds.

Outputs:
- CSV with r/p values for each magnitude at each filter combination
- Heatmaps showing effect robustness across parameter space
- Identification of "cliff edges" where effects flip significance

Author: AM
Created: 2026-01-05
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from itertools import product
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'data_pipeline'))

# Import filter functions from data pipeline script
import importlib.util
spec = importlib.util.spec_from_file_location(
    "quality_filters",
    Path(__file__).parent.parent / 'data_pipeline' / '01.6_apply_quality_filters.py'
)
quality_filters = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality_filters)

# Get functions from loaded module
filter_trial_outliers_level_specific = quality_filters.filter_trial_outliers_level_specific
filter_rt_outliers_level_specific = quality_filters.filter_rt_outliers_level_specific
extract_reaction_time = quality_filters.extract_reaction_time
EGRESS_POOLED_SUBCONDITIONS = quality_filters.EGRESS_POOLED_SUBCONDITIONS

PROJECT_ROOT = Path(__file__).parent.parent.parent

# Configuration
FRAMERATE_THRESHOLD = 30  # FIXED - always apply this
ERROR_SD_THRESHOLDS = [2.0, 2.5, 3.0, 3.5, np.inf]  # inf = disabled
RT_SD_THRESHOLDS = [0, 2.0, 2.5, 3.0, 3.5]  # 0 = disabled
EGRESS_MAGNITUDES = [4.5, 7.5, 15.0]  # Absolute values to test

# Current defaults (for highlighting)
CURRENT_ERROR_SD = 2.5
CURRENT_RT_SD = 3.0


def load_pre_filtered_data():
    """Load pre-filtered data (already has HQ scores merged)."""
    # Load pre-filtered data (truly raw, before any quality filtering)
    pre_filter_path = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_pre_quality_filters.csv'
    df = pd.read_csv(pre_filter_path)

    # The pre-filter file already has HQ_composite column
    # But some trials may be missing HQ (participants who didn't complete scales)
    df['participant'] = df['participant'].astype(str)

    print(f"Loaded pre-filtered data: {len(df)} trials, {df['participant'].nunique()} participants")

    if 'HQ_composite' in df.columns:
        n_hq = df['HQ_composite'].notna().sum()
        n_participants_hq = df[df['HQ_composite'].notna()]['participant'].nunique()
        print(f"HQ data available: {n_hq} trials ({n_participants_hq} participants)")
    else:
        # Merge from HQ scores file if not present
        hq_path = PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv'
        df_hq = pd.read_csv(hq_path)
        df_hq['participant'] = df_hq['participant'].astype(str)
        df = df.merge(df_hq[['participant', 'HQ_composite', 'cluster_label']],
                      on='participant', how='left')
        print(f"HQ scores merged: {df['HQ_composite'].notna().sum()} trials with HQ")

    return df


def apply_framerate_filter(df, min_framerate=30):
    """Apply FrameRate filter (participant-level)."""
    framerate_path = PROJECT_ROOT / 'data' / 'human_v5' / 'participant_framerate_timing.csv'

    if not framerate_path.exists():
        print(f"WARNING: FrameRate file not found, skipping filter")
        return df, 0

    df_fr = pd.read_csv(framerate_path)
    df_fr['participant'] = df_fr['participant'].astype(str)
    df['participant'] = df['participant'].astype(str)

    # Find participants with low frameRate
    low_fr = df_fr[df_fr['frameRate'] <= min_framerate]['participant'].tolist()
    excluded = [p for p in low_fr if p in df['participant'].unique()]

    if excluded:
        n_before = len(df)
        df = df[~df['participant'].isin(excluded)].copy()
        n_excluded = n_before - len(df)
        return df, n_excluded

    return df, 0


def add_reaction_time_column(df):
    """Add reaction_time column by extracting from mouse data."""
    if 'reaction_time' in df.columns:
        return df

    df = df.copy()
    df['reaction_time'] = df.apply(extract_reaction_time, axis=1)
    return df


def calculate_hq_egress_effects(df, use_participant_level=True):
    """
    Calculate HQ x error correlations at each egress magnitude.

    Parameters:
    -----------
    df : pd.DataFrame
        Input data with trials
    use_participant_level : bool
        If True, aggregate to participant means first (matches paper methodology)
        If False, use trial-level correlations

    Returns dict with keys: 'overall', 'mag_4.5', 'mag_7.5', 'mag_15.0'
    Each value is dict with 'r', 'p', 'n'
    """
    results = {}

    # Filter to PURE EGRESS ONLY (matches paper methodology)
    # Paper shows pooling crossover conditions dilutes the effect:
    #   Pure egress: r = +.23, p = .010
    #   All pooled: r = +.16, p = .072 (loses significance)
    df_egress = df[df['subcondition'] == 'egress'].copy()

    # Remove trials with missing HQ or error
    df_egress = df_egress[df_egress['HQ_composite'].notna() &
                          df_egress['error_raw_directional'].notna()]

    if len(df_egress) == 0:
        return {'overall': {'r': np.nan, 'p': np.nan, 'n': 0}}

    # Add absolute egress
    df_egress['abs_egress'] = df_egress['egress'].abs()

    # Overall correlation (all egress trials)
    if use_participant_level:
        agg_all = df_egress.groupby('participant').agg({
            'error_raw_directional': 'mean',
            'HQ_composite': 'first'
        }).reset_index()
        if len(agg_all) >= 10:
            r_all, p_all = stats.pearsonr(agg_all['HQ_composite'],
                                          agg_all['error_raw_directional'])
            results['overall'] = {'r': r_all, 'p': p_all, 'n': len(agg_all)}
        else:
            results['overall'] = {'r': np.nan, 'p': np.nan, 'n': len(agg_all)}
    else:
        r_all, p_all = stats.pearsonr(df_egress['HQ_composite'],
                                       df_egress['error_raw_directional'])
        results['overall'] = {'r': r_all, 'p': p_all, 'n': len(df_egress)}

    # By magnitude (absolute value of egress)
    for mag in EGRESS_MAGNITUDES:
        df_mag = df_egress[df_egress['abs_egress'] == mag]

        if use_participant_level:
            # Aggregate to participant level for this magnitude
            agg = df_mag.groupby('participant').agg({
                'error_raw_directional': 'mean',
                'HQ_composite': 'first'
            }).reset_index()

            if len(agg) >= 10:  # Minimum n for correlation
                r, p = stats.pearsonr(agg['HQ_composite'],
                                      agg['error_raw_directional'])
                results[f'mag_{mag}'] = {'r': r, 'p': p, 'n': len(agg)}
            else:
                results[f'mag_{mag}'] = {'r': np.nan, 'p': np.nan, 'n': len(agg)}
        else:
            if len(df_mag) >= 10:
                r, p = stats.pearsonr(df_mag['HQ_composite'],
                                      df_mag['error_raw_directional'])
                results[f'mag_{mag}'] = {'r': r, 'p': p, 'n': len(df_mag)}
            else:
                results[f'mag_{mag}'] = {'r': np.nan, 'p': np.nan, 'n': len(df_mag)}

    return results


def run_robustness_grid():
    """Run robustness analysis across Error SD x RT SD grid."""
    print("=" * 80)
    print("FILTER ROBUSTNESS ANALYSIS")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"FrameRate threshold: {FRAMERATE_THRESHOLD} Hz (FIXED)")
    print(f"Error SD thresholds: {ERROR_SD_THRESHOLDS}")
    print(f"RT SD thresholds: {RT_SD_THRESHOLDS}")
    print(f"Total combinations: {len(ERROR_SD_THRESHOLDS) * len(RT_SD_THRESHOLDS)}")
    print()

    # Load data
    df_raw = load_pre_filtered_data()

    # Apply FrameRate filter (fixed)
    df_fr, n_fr_excluded = apply_framerate_filter(df_raw, FRAMERATE_THRESHOLD)
    print(f"FrameRate filter: excluded {n_fr_excluded} trials")

    # Add reaction_time column
    df_fr = add_reaction_time_column(df_fr)

    # Results storage
    results = []

    # Run grid
    total_combos = len(ERROR_SD_THRESHOLDS) * len(RT_SD_THRESHOLDS)
    combo_num = 0

    for error_sd, rt_sd in product(ERROR_SD_THRESHOLDS, RT_SD_THRESHOLDS):
        combo_num += 1

        # Start with FrameRate-filtered data
        df_iter = df_fr.copy()

        # Apply Error filter (if not disabled)
        n_error_excluded = 0
        if np.isfinite(error_sd):
            df_iter, n_error_excluded, _, _ = filter_trial_outliers_level_specific(
                df_iter, threshold=error_sd
            )

        # Apply RT filter (if not disabled)
        n_rt_excluded = 0
        if rt_sd > 0:
            df_iter, n_rt_excluded, _ = filter_rt_outliers_level_specific(
                df_iter, threshold=rt_sd
            )

        # Calculate HQ x egress effects
        effects = calculate_hq_egress_effects(df_iter)

        # Store results
        for mag_key, effect in effects.items():
            results.append({
                'error_sd': error_sd if np.isfinite(error_sd) else 'inf',
                'rt_sd': rt_sd if rt_sd > 0 else 'disabled',
                'magnitude': mag_key,
                'r': effect['r'],
                'p': effect['p'],
                'n': effect['n'],
                'n_trials_total': len(df_iter),
                'n_participants': df_iter['participant'].nunique(),
                'n_error_excluded': n_error_excluded,
                'n_rt_excluded': n_rt_excluded
            })

        # Progress
        if combo_num % 5 == 0 or combo_num == total_combos:
            print(f"Progress: {combo_num}/{total_combos} combinations")

    # Create DataFrame
    df_results = pd.DataFrame(results)

    # Save results
    output_dir = PROJECT_ROOT / 'data' / 'human_v5' / 'analysis_outputs' / 'validation'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'filter_robustness_results.csv'
    df_results.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    return df_results


def create_visualizations(df_results):
    """Create heatmaps showing effect robustness."""
    fig_dir = PROJECT_ROOT / 'figures' / 'validation'
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Focus on |15| magnitude effect (primary effect of interest)
    df_15 = df_results[df_results['magnitude'] == 'mag_15.0'].copy()

    # Convert error_sd and rt_sd to numeric for plotting
    df_15['error_sd_num'] = df_15['error_sd'].replace('inf', 999).astype(float)
    df_15['rt_sd_num'] = df_15['rt_sd'].replace('disabled', 0).astype(float)

    # Create pivot tables
    pivot_r = df_15.pivot(index='rt_sd', columns='error_sd', values='r')
    pivot_p = df_15.pivot(index='rt_sd', columns='error_sd', values='p')
    pivot_n = df_15.pivot(index='rt_sd', columns='error_sd', values='n')

    # Reorder index and columns
    error_order = ['2.0', '2.5', '3.0', '3.5', 'inf']
    rt_order = ['disabled', '2.0', '2.5', '3.0', '3.5']

    # Convert to string for indexing
    pivot_r.index = pivot_r.index.astype(str)
    pivot_r.columns = pivot_r.columns.astype(str)
    pivot_p.index = pivot_p.index.astype(str)
    pivot_p.columns = pivot_p.columns.astype(str)
    pivot_n.index = pivot_n.index.astype(str)
    pivot_n.columns = pivot_n.columns.astype(str)

    # Reindex
    pivot_r = pivot_r.reindex(index=rt_order, columns=error_order)
    pivot_p = pivot_p.reindex(index=rt_order, columns=error_order)
    pivot_n = pivot_n.reindex(index=rt_order, columns=error_order)

    # Create significance mask (p < 0.05)
    sig_mask = pivot_p < 0.05

    # =========================================================================
    # Figure 1: R-value heatmap for |15| effect
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel A: R-values
    ax = axes[0]
    sns.heatmap(pivot_r, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                vmin=-0.3, vmax=0.3, ax=ax, cbar_kws={'label': 'r'})
    ax.set_title('HQ x Error Correlation (|15| Egress)\nr-values', fontsize=12)
    ax.set_xlabel('Error SD Threshold')
    ax.set_ylabel('RT SD Threshold')

    # Mark current defaults
    current_error_col = error_order.index(str(CURRENT_ERROR_SD))
    current_rt_row = rt_order.index(str(CURRENT_RT_SD))
    ax.add_patch(plt.Rectangle((current_error_col, current_rt_row), 1, 1,
                                fill=False, edgecolor='gold', linewidth=3))

    # Panel B: P-values
    ax = axes[1]
    sns.heatmap(pivot_p, annot=True, fmt='.3f', cmap='Greens_r',
                vmin=0, vmax=0.2, ax=ax, cbar_kws={'label': 'p'})
    ax.set_title('HQ x Error Correlation (|15| Egress)\np-values', fontsize=12)
    ax.set_xlabel('Error SD Threshold')
    ax.set_ylabel('RT SD Threshold')
    ax.add_patch(plt.Rectangle((current_error_col, current_rt_row), 1, 1,
                                fill=False, edgecolor='gold', linewidth=3))

    # Panel C: Significance map
    ax = axes[2]
    sig_numeric = sig_mask.astype(int)
    sns.heatmap(sig_numeric, annot=pivot_r.round(2), fmt='',
                cmap=['lightcoral', 'lightgreen'], ax=ax,
                cbar_kws={'label': 'Significant (p<.05)'})
    ax.set_title('Significance Map (|15| Egress)\nGreen = p<.05, Red = n.s.', fontsize=12)
    ax.set_xlabel('Error SD Threshold')
    ax.set_ylabel('RT SD Threshold')
    ax.add_patch(plt.Rectangle((current_error_col, current_rt_row), 1, 1,
                                fill=False, edgecolor='gold', linewidth=3))

    plt.tight_layout()
    fig_path = fig_dir / 'DRAFT_filter_robustness_15deg.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig_path}")

    # =========================================================================
    # Figure 2: All magnitudes comparison
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for idx, mag in enumerate(['overall', 'mag_4.5', 'mag_7.5', 'mag_15.0']):
        ax = axes.flat[idx]
        df_mag = df_results[df_results['magnitude'] == mag].copy()

        # Create pivot
        pivot = df_mag.pivot(index='rt_sd', columns='error_sd', values='r')
        pivot.index = pivot.index.astype(str)
        pivot.columns = pivot.columns.astype(str)
        pivot = pivot.reindex(index=rt_order, columns=error_order)

        sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                    vmin=-0.3, vmax=0.3, ax=ax, cbar_kws={'label': 'r'})

        title = mag.replace('mag_', '|') + '|' if mag.startswith('mag_') else mag
        ax.set_title(f'HQ x Error: {title} Egress', fontsize=11)
        ax.set_xlabel('Error SD')
        ax.set_ylabel('RT SD')

        # Mark current defaults
        ax.add_patch(plt.Rectangle((current_error_col, current_rt_row), 1, 1,
                                    fill=False, edgecolor='gold', linewidth=2))

    plt.suptitle('Filter Robustness Across Egress Magnitudes\n(Gold box = current defaults)',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    fig_path = fig_dir / 'DRAFT_filter_robustness_all_magnitudes.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig_path}")

    # =========================================================================
    # Figure 3: Sample size impact
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8, 6))

    df_15 = df_results[df_results['magnitude'] == 'mag_15.0'].copy()

    # Color by significance
    colors = ['green' if p < 0.05 else 'red' for p in df_15['p']]

    ax.scatter(df_15['n'], df_15['r'], c=colors, alpha=0.7, s=100)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=0.23, color='blue', linestyle=':', alpha=0.7, label='Current r=.23')

    ax.set_xlabel('Sample Size (n trials at |15|)', fontsize=11)
    ax.set_ylabel('Correlation (r)', fontsize=11)
    ax.set_title('Sample Size vs. Effect Size for |15| Egress\nGreen = significant, Red = n.s.', fontsize=12)
    ax.legend()

    plt.tight_layout()
    fig_path = fig_dir / 'DRAFT_filter_robustness_sample_size.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig_path}")

    return True


def print_summary(df_results):
    """Print summary of robustness findings."""
    print("\n" + "=" * 80)
    print("ROBUSTNESS SUMMARY")
    print("=" * 80)

    # Focus on |15| magnitude
    df_15 = df_results[df_results['magnitude'] == 'mag_15.0'].copy()

    # Current defaults
    current = df_15[(df_15['error_sd'] == str(CURRENT_ERROR_SD)) &
                    (df_15['rt_sd'] == str(CURRENT_RT_SD))]
    if len(current) > 0:
        row = current.iloc[0]
        print(f"\nCurrent defaults (Error={CURRENT_ERROR_SD} SD, RT={CURRENT_RT_SD} SD):")
        print(f"  |15| effect: r = {row['r']:.3f}, p = {row['p']:.4f}, n = {row['n']}")

    # Significance counts
    n_sig = (df_15['p'] < 0.05).sum()
    n_total = len(df_15)
    print(f"\n|15| effect significance across filter space:")
    print(f"  Significant (p<.05): {n_sig}/{n_total} ({100*n_sig/n_total:.1f}%)")

    # Best and worst
    best = df_15.loc[df_15['r'].idxmax()]
    worst = df_15.loc[df_15['r'].idxmin()]
    print(f"\n  Strongest r: {best['r']:.3f} at Error={best['error_sd']}, RT={best['rt_sd']}")
    print(f"  Weakest r: {worst['r']:.3f} at Error={worst['error_sd']}, RT={worst['rt_sd']}")

    # |4.5| effect (opposite direction)
    df_4 = df_results[df_results['magnitude'] == 'mag_4.5'].copy()
    n_sig_4 = (df_4['p'] < 0.05).sum()
    n_neg_4 = (df_4['r'] < 0).sum()
    print(f"\n|4.5| effect:")
    print(f"  Significant: {n_sig_4}/{len(df_4)}")
    print(f"  Negative r: {n_neg_4}/{len(df_4)}")


if __name__ == '__main__':
    # Run analysis
    df_results = run_robustness_grid()

    # Create visualizations
    create_visualizations(df_results)

    # Print summary
    print_summary(df_results)
