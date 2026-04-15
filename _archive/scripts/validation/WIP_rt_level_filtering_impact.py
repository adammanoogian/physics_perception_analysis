# -*- coding: utf-8 -*-
"""
WIP: Reaction Time Level-Specific Filtering Impact Analysis
============================================================

Applies 3 SD RT filtering per manipulation level (similar to error filtering)
and examines the impact on key HQ metrics.

Purpose: Determine if RT filtering (for distracted/away-from-keyboard trials)
affects our main findings.

Author: AM
Created: 2025-01-01
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configuration
RT_THRESHOLD = 3.0  # 3 SD for RT outliers
RT_COL = 'slider.rt'
ERROR_COL = 'error_raw_directional'
PARTICIPANT_COL = 'participant'
SUBCONDITION_COL = 'subcondition'

# Subconditions pooled for egress filtering (same as error filtering)
EGRESS_POOLED_SUBCONDITIONS = ['egress', 'egress+overlap', 'egress+temporal']

# Sublevel columns for non-pooled subconditions
SUBLEVEL_COLUMNS = {
    'egress_slow': 'egress',
    'overlap': 'overlap',
    'temporal': 'temporal',
    'mass+size': 'mass',
    'mass+size_slow': 'mass',
    'no_manipulation': None,
    'control_start': None,
    'control_end': None,
}


def load_data():
    """Load cleaned data and HQ scores."""
    data_file = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
    hq_file = PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv'

    df = pd.read_csv(data_file)

    # Ensure participant column is string
    df[PARTICIPANT_COL] = df[PARTICIPANT_COL].astype(str)

    # Check if HQ_composite already exists in data
    if 'HQ_composite' not in df.columns:
        df_hq = pd.read_csv(hq_file)
        df_hq['participant'] = df_hq['participant'].astype(str)
        df = df.merge(df_hq[['participant', 'HQ_composite']], on='participant', how='left')

    print(f"Loaded {len(df)} trials from {df[PARTICIPANT_COL].nunique()} participants")
    print(f"HQ composite available for {df['HQ_composite'].notna().sum()} trials")

    return df


def apply_rt_level_specific_filter(df: pd.DataFrame, threshold: float = 3.0):
    """
    Apply level-specific RT filtering (similar to error filtering).

    Returns filtered dataframe and exclusion details.
    """
    exclusion_details = {}
    sublevel_details = {}
    all_indices_to_keep = []
    processed_subconds = set()

    # Filter out trials with missing RT
    df_valid_rt = df[df[RT_COL].notna()].copy()
    n_missing_rt = len(df) - len(df_valid_rt)
    print(f"Trials with missing RT: {n_missing_rt}")

    # =========================================================================
    # STEP 1: Filter POOLED egress subconditions together by egress level
    # =========================================================================
    egress_pooled_df = df_valid_rt[df_valid_rt[SUBCONDITION_COL].isin(EGRESS_POOLED_SUBCONDITIONS)]

    if len(egress_pooled_df) > 0:
        egress_exclusions_by_subcond = {sc: 0 for sc in EGRESS_POOLED_SUBCONDITIONS}
        egress_totals_by_subcond = {sc: len(df_valid_rt[df_valid_rt[SUBCONDITION_COL] == sc])
                                     for sc in EGRESS_POOLED_SUBCONDITIONS}

        for level_val in egress_pooled_df['egress'].unique():
            level_df = egress_pooled_df[egress_pooled_df['egress'] == level_val]

            mean_rt = level_df[RT_COL].mean()
            std_rt = level_df[RT_COL].std()

            if std_rt > 0:
                z_scores = (level_df[RT_COL] - mean_rt) / std_rt
                keep_mask = z_scores.abs() <= threshold
                indices_to_keep = level_df[keep_mask].index.tolist()
                indices_excluded = level_df[~keep_mask].index.tolist()

                for idx in indices_excluded:
                    orig_subcond = df_valid_rt.loc[idx, SUBCONDITION_COL]
                    egress_exclusions_by_subcond[orig_subcond] += 1
            else:
                indices_to_keep = level_df.index.tolist()

            all_indices_to_keep.extend(indices_to_keep)
            n_excluded = len(level_df) - len(indices_to_keep)
            sublevel_details[f"egress_pooled:egress={level_val}"] = {
                'total': len(level_df),
                'excluded': n_excluded,
                'mean_rt': mean_rt,
                'std_rt': std_rt
            }

        for subcond in EGRESS_POOLED_SUBCONDITIONS:
            total = egress_totals_by_subcond[subcond]
            excluded = egress_exclusions_by_subcond[subcond]
            exclusion_details[subcond] = {
                'total': total,
                'excluded': excluded,
                'pct_excluded': 100 * excluded / total if total > 0 else 0
            }
            processed_subconds.add(subcond)

    # =========================================================================
    # STEP 2: Filter remaining subconditions individually
    # =========================================================================
    for subcond in df_valid_rt[SUBCONDITION_COL].unique():
        if subcond in processed_subconds:
            continue

        subcond_df = df_valid_rt[df_valid_rt[SUBCONDITION_COL] == subcond]
        sublevel_col = SUBLEVEL_COLUMNS.get(subcond)

        subcond_excluded = 0
        subcond_total = len(subcond_df)

        if sublevel_col is None:
            # No sublevel - filter entire subcondition as one group
            mean_rt = subcond_df[RT_COL].mean()
            std_rt = subcond_df[RT_COL].std()

            if std_rt > 0:
                z_scores = (subcond_df[RT_COL] - mean_rt) / std_rt
                keep_mask = z_scores.abs() <= threshold
                indices_to_keep = subcond_df[keep_mask].index.tolist()
                subcond_excluded = len(subcond_df) - len(indices_to_keep)
            else:
                indices_to_keep = subcond_df.index.tolist()

            all_indices_to_keep.extend(indices_to_keep)
            sublevel_details[f"{subcond}:all"] = {
                'total': len(subcond_df),
                'excluded': subcond_excluded,
                'mean_rt': mean_rt,
                'std_rt': std_rt
            }
        else:
            # Level-specific filtering
            for level_val in subcond_df[sublevel_col].unique():
                level_df = subcond_df[subcond_df[sublevel_col] == level_val]

                mean_rt = level_df[RT_COL].mean()
                std_rt = level_df[RT_COL].std()

                if std_rt > 0:
                    z_scores = (level_df[RT_COL] - mean_rt) / std_rt
                    keep_mask = z_scores.abs() <= threshold
                    indices_to_keep = level_df[keep_mask].index.tolist()
                    n_excluded = len(level_df) - len(indices_to_keep)
                else:
                    indices_to_keep = level_df.index.tolist()
                    n_excluded = 0

                all_indices_to_keep.extend(indices_to_keep)
                subcond_excluded += n_excluded
                sublevel_details[f"{subcond}:{sublevel_col}={level_val}"] = {
                    'total': len(level_df),
                    'excluded': n_excluded,
                    'mean_rt': mean_rt,
                    'std_rt': std_rt
                }

        exclusion_details[subcond] = {
            'total': subcond_total,
            'excluded': subcond_excluded,
            'pct_excluded': 100 * subcond_excluded / subcond_total if subcond_total > 0 else 0
        }

    df_filtered = df_valid_rt.loc[all_indices_to_keep].copy()
    n_total_excluded = len(df_valid_rt) - len(df_filtered)

    return df_filtered, n_total_excluded, exclusion_details, sublevel_details


def analyze_participant_exclusions(df_original, df_filtered):
    """Check if exclusions are disproportionate across participants."""

    # Count trials per participant before and after
    before_counts = df_original.groupby(PARTICIPANT_COL).size().reset_index(name='n_before')
    after_counts = df_filtered.groupby(PARTICIPANT_COL).size().reset_index(name='n_after')

    participant_stats = before_counts.merge(after_counts, on=PARTICIPANT_COL, how='left')
    participant_stats['n_after'] = participant_stats['n_after'].fillna(0).astype(int)
    participant_stats['n_excluded'] = participant_stats['n_before'] - participant_stats['n_after']
    participant_stats['pct_excluded'] = 100 * participant_stats['n_excluded'] / participant_stats['n_before']

    # Sort by exclusion percentage
    participant_stats = participant_stats.sort_values('pct_excluded', ascending=False)

    print("\n" + "="*80)
    print("PARTICIPANT-LEVEL EXCLUSION ANALYSIS")
    print("="*80)

    print(f"\nExclusion statistics across {len(participant_stats)} participants:")
    print(f"  Mean trials excluded: {participant_stats['n_excluded'].mean():.1f}")
    print(f"  Median trials excluded: {participant_stats['n_excluded'].median():.1f}")
    print(f"  Max trials excluded: {participant_stats['n_excluded'].max()}")
    print(f"  Mean % excluded: {participant_stats['pct_excluded'].mean():.2f}%")
    print(f"  Max % excluded: {participant_stats['pct_excluded'].max():.2f}%")

    # Participants with >10% exclusion
    high_exclusion = participant_stats[participant_stats['pct_excluded'] > 10]
    print(f"\nParticipants with >10% trials excluded: {len(high_exclusion)}")

    if len(high_exclusion) > 0:
        print("\nTop 10 participants by % excluded:")
        print(participant_stats.head(10).to_string(index=False))

    return participant_stats


def compute_hq_metrics(df, label=""):
    """Compute key HQ metrics for comparison."""

    results = {}

    # Filter to participants with HQ scores
    df_hq = df[df['HQ_composite'].notna()].copy()

    print(f"\n{'='*80}")
    print(f"HQ METRICS: {label}")
    print(f"{'='*80}")
    print(f"N trials with HQ: {len(df_hq)}")
    print(f"N participants with HQ: {df_hq[PARTICIPANT_COL].nunique()}")

    # 1. Overall egress: HQ × Error correlation (participant-level)
    egress_df = df_hq[df_hq[SUBCONDITION_COL] == 'egress']
    egress_agg = egress_df.groupby(PARTICIPANT_COL).agg({
        ERROR_COL: 'mean',
        'HQ_composite': 'first'
    }).reset_index()

    if len(egress_agg) > 2:
        r, p = stats.pearsonr(egress_agg['HQ_composite'], egress_agg[ERROR_COL])
        results['egress_overall'] = {'r': r, 'p': p, 'n': len(egress_agg)}
        print(f"\n1. Egress Overall: HQ × Error r = {r:.3f}, p = {p:.3f}, n = {len(egress_agg)}")

    # 2. Egress by magnitude: |15°|, |7.5°|, |4.5°|
    for mag in [15.0, 7.5, 4.5]:
        mag_df = egress_df[egress_df['egress'].abs() == mag]
        mag_agg = mag_df.groupby(PARTICIPANT_COL).agg({
            ERROR_COL: 'mean',
            'HQ_composite': 'first'
        }).reset_index()

        if len(mag_agg) > 2:
            r, p = stats.pearsonr(mag_agg['HQ_composite'], mag_agg[ERROR_COL])
            results[f'egress_{mag}'] = {'r': r, 'p': p, 'n': len(mag_agg)}
            sig = "*" if p < 0.05 else ""
            print(f"   |egress| = {mag}°: r = {r:.3f}, p = {p:.3f}, n = {len(mag_agg)} {sig}")

    # 3. +15° specifically (key finding)
    plus15_df = egress_df[egress_df['egress'] == 15.0]
    plus15_agg = plus15_df.groupby(PARTICIPANT_COL).agg({
        ERROR_COL: 'mean',
        'HQ_composite': 'first'
    }).reset_index()

    if len(plus15_agg) > 2:
        r, p = stats.pearsonr(plus15_agg['HQ_composite'], plus15_agg[ERROR_COL])
        results['egress_+15'] = {'r': r, 'p': p, 'n': len(plus15_agg)}
        sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
        print(f"\n2. Egress +15° specifically: r = {r:.3f}, p = {p:.3f}, n = {len(plus15_agg)} {sig}")

    # 4. Within-participant variability (HQ × Error SD)
    egress_var = egress_df.groupby(PARTICIPANT_COL).agg({
        ERROR_COL: 'std',
        'HQ_composite': 'first'
    }).reset_index()
    egress_var.columns = [PARTICIPANT_COL, 'error_sd', 'HQ_composite']
    egress_var = egress_var.dropna()

    if len(egress_var) > 2:
        r, p = stats.pearsonr(egress_var['HQ_composite'], egress_var['error_sd'])
        results['egress_variability'] = {'r': r, 'p': p, 'n': len(egress_var)}
        sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
        print(f"\n3. HQ × Error Variability (SD): r = {r:.3f}, p = {p:.3f}, n = {len(egress_var)} {sig}")

    # 5. Temporal: HQ × Absolute Error
    temporal_df = df_hq[df_hq[SUBCONDITION_COL] == 'temporal']
    temporal_agg = temporal_df.groupby(PARTICIPANT_COL).agg({
        ERROR_COL: lambda x: np.abs(x).mean(),  # absolute error
        'HQ_composite': 'first'
    }).reset_index()

    if len(temporal_agg) > 2:
        r, p = stats.pearsonr(temporal_agg['HQ_composite'], temporal_agg[ERROR_COL])
        results['temporal_abs_error'] = {'r': r, 'p': p, 'n': len(temporal_agg)}
        sig = "*" if p < 0.05 else ""
        print(f"\n4. Temporal: HQ × |Error| r = {r:.3f}, p = {p:.3f}, n = {len(temporal_agg)} {sig}")

    # 6. Overlap: HQ × Absolute Error
    overlap_df = df_hq[df_hq[SUBCONDITION_COL] == 'overlap']
    overlap_agg = overlap_df.groupby(PARTICIPANT_COL).agg({
        ERROR_COL: lambda x: np.abs(x).mean(),
        'HQ_composite': 'first'
    }).reset_index()

    if len(overlap_agg) > 2:
        r, p = stats.pearsonr(overlap_agg['HQ_composite'], overlap_agg[ERROR_COL])
        results['overlap_abs_error'] = {'r': r, 'p': p, 'n': len(overlap_agg)}
        sig = "*" if p < 0.05 else ""
        print(f"\n5. Overlap: HQ × |Error| r = {r:.3f}, p = {p:.3f}, n = {len(overlap_agg)} {sig}")

    # 7. Mass+Size: HQ × Directional Error
    masssize_df = df_hq[df_hq[SUBCONDITION_COL] == 'mass+size']
    masssize_agg = masssize_df.groupby(PARTICIPANT_COL).agg({
        ERROR_COL: 'mean',
        'HQ_composite': 'first'
    }).reset_index()

    if len(masssize_agg) > 2:
        r, p = stats.pearsonr(masssize_agg['HQ_composite'], masssize_agg[ERROR_COL])
        results['masssize_dir_error'] = {'r': r, 'p': p, 'n': len(masssize_agg)}
        sig = "*" if p < 0.05 else ""
        print(f"\n6. Mass+Size: HQ × Directional Error r = {r:.3f}, p = {p:.3f}, n = {len(masssize_agg)} {sig}")

    return results


def compare_metrics(before, after):
    """Compare metrics before and after filtering."""

    print("\n" + "="*80)
    print("COMPARISON: BEFORE vs AFTER RT FILTERING")
    print("="*80)

    print(f"\n{'Metric':<25} {'Before r':<12} {'After r':<12} {'Delta r':<12} {'Before p':<12} {'After p':<12}")
    print("-"*85)

    for key in before.keys():
        if key in after:
            b = before[key]
            a = after[key]
            delta_r = a['r'] - b['r']

            # Significance markers
            b_sig = "**" if b['p'] < 0.01 else ("*" if b['p'] < 0.05 else "")
            a_sig = "**" if a['p'] < 0.01 else ("*" if a['p'] < 0.05 else "")

            print(f"{key:<25} {b['r']:>+.3f}{b_sig:<4} {a['r']:>+.3f}{a_sig:<4} {delta_r:>+.3f}      {b['p']:<12.4f} {a['p']:<12.4f}")


def main():
    print("="*80)
    print("REACTION TIME LEVEL-SPECIFIC FILTERING IMPACT ANALYSIS")
    print("="*80)
    print(f"RT Threshold: {RT_THRESHOLD} SD (level-specific)")
    print()

    # Load data
    df = load_data()

    # Compute metrics BEFORE filtering
    print("\n" + "#"*80)
    print("# BEFORE RT FILTERING")
    print("#"*80)
    metrics_before = compute_hq_metrics(df, "BEFORE RT FILTERING")

    # Apply RT filtering
    print("\n" + "#"*80)
    print("# APPLYING RT FILTER")
    print("#"*80)

    df_filtered, n_excluded, exclusion_details, sublevel_details = apply_rt_level_specific_filter(df, RT_THRESHOLD)

    print(f"\nTotal trials excluded: {n_excluded} ({100*n_excluded/len(df):.2f}%)")
    print(f"Trials remaining: {len(df_filtered)}")

    print("\nExclusions by subcondition:")
    print(f"{'Subcondition':<20} {'Excluded':<10} {'Total':<10} {'%':<8}")
    print("-"*50)
    for subcond, details in sorted(exclusion_details.items()):
        print(f"{subcond:<20} {details['excluded']:<10} {details['total']:<10} {details['pct_excluded']:.1f}%")

    print("\nExclusions by level (levels with exclusions):")
    print(f"{'Level':<40} {'Excluded':<10} {'Total':<10} {'Mean RT':<12} {'SD RT':<10}")
    print("-"*85)
    for key, details in sorted(sublevel_details.items()):
        if details['excluded'] > 0:
            print(f"{key:<40} {details['excluded']:<10} {details['total']:<10} {details['mean_rt']:<12.2f} {details['std_rt']:<10.2f}")

    # Analyze participant-level exclusions
    participant_stats = analyze_participant_exclusions(df, df_filtered)

    # Compute metrics AFTER filtering
    print("\n" + "#"*80)
    print("# AFTER RT FILTERING")
    print("#"*80)
    metrics_after = compute_hq_metrics(df_filtered, "AFTER RT FILTERING")

    # Compare before vs after
    compare_metrics(metrics_before, metrics_after)

    # Final summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"RT filtering ({RT_THRESHOLD} SD level-specific) excluded {n_excluded} trials ({100*n_excluded/len(df):.2f}%)")
    print(f"Mean exclusion per participant: {participant_stats['n_excluded'].mean():.1f} trials ({participant_stats['pct_excluded'].mean():.2f}%)")
    print(f"Max exclusion for any participant: {participant_stats['n_excluded'].max()} trials ({participant_stats['pct_excluded'].max():.2f}%)")

    # Key finding check
    if 'egress_15.0' in metrics_before and 'egress_15.0' in metrics_after:
        b = metrics_before['egress_15.0']
        a = metrics_after['egress_15.0']

        print(f"\nKEY FINDING CHECK (|egress| = 15°):")
        print(f"  Before: r = {b['r']:.3f}, p = {b['p']:.4f}")
        print(f"  After:  r = {a['r']:.3f}, p = {a['p']:.4f}")

        if b['p'] < 0.05 and a['p'] >= 0.05:
            print("  WARNING: Effect loses significance after RT filtering!")
        elif b['p'] >= 0.05 and a['p'] < 0.05:
            print("  NOTE: Effect gains significance after RT filtering!")
        else:
            print("  Effect significance unchanged.")

    return df_filtered, participant_stats, metrics_before, metrics_after


if __name__ == '__main__':
    df_filtered, participant_stats, metrics_before, metrics_after = main()
