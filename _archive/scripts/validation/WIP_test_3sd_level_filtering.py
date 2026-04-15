# -*- coding: utf-8 -*-
"""
Test 3SD Level-Specific Filtering
=================================

Compares filtering approaches:
1. Current: 2.5 SD at subcondition level (pooled across all egress values)
2. Proposed: 3 SD at level-specific (within each egress value)

Author: AM
Date: 2025-12-30
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
HQ_PATH = PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv'

print("=" * 80)
print("3SD LEVEL-SPECIFIC FILTERING TEST")
print("=" * 80)

# Load data
df = pd.read_csv(DATA_PATH)

# Check for HQ column - it may already exist in cleaned data
if 'HQ_composite' not in df.columns:
    df_hq = pd.read_csv(HQ_PATH)
    df = df.merge(df_hq[['participant', 'HQ_composite']], on='participant', how='left')

print(f"HQ_composite column present: {'HQ_composite' in df.columns}")

# Filter to egress subconditions
egress_subconditions = ['egress', 'egress+overlap', 'egress+temporal']
df_egress = df[df['subcondition'].isin(egress_subconditions)].copy()

print(f"\nTotal egress trials: {len(df_egress)}")

# ============================================================================
# Function: Apply different filtering methods
# ============================================================================

def apply_subcondition_filter(df, threshold=2.5):
    """Filter by z-score across entire subcondition (pooled egress levels)."""
    df_out = df.copy()

    # Calculate z-scores across all egress values pooled
    mean_val = df_out['error_raw_directional'].mean()
    std_val = df_out['error_raw_directional'].std()
    df_out['zscore'] = (df_out['error_raw_directional'] - mean_val) / std_val

    # Filter
    mask = df_out['zscore'].abs() <= threshold
    excluded = (~mask).sum()

    return df_out[mask].copy(), excluded


def apply_level_filter(df, threshold=3.0):
    """Filter by z-score within each egress level separately."""
    df_out = df.copy()
    excluded_total = 0
    excluded_by_level = {}

    filtered_dfs = []
    for level in df_out['egress'].unique():
        subset = df_out[df_out['egress'] == level].copy()

        mean_val = subset['error_raw_directional'].mean()
        std_val = subset['error_raw_directional'].std()
        subset['zscore'] = (subset['error_raw_directional'] - mean_val) / std_val

        mask = subset['zscore'].abs() <= threshold
        excluded = (~mask).sum()
        excluded_total += excluded
        excluded_by_level[level] = excluded

        filtered_dfs.append(subset[mask])

    return pd.concat(filtered_dfs), excluded_total, excluded_by_level


# ============================================================================
# Compare filtering methods
# ============================================================================
print("\n" + "=" * 80)
print("FILTERING COMPARISON")
print("=" * 80)

# Method 1: Current (2.5 SD subcondition)
df_subcond_25, excl_subcond_25 = apply_subcondition_filter(df_egress, threshold=2.5)
print(f"\n1. Subcondition 2.5 SD (current): {excl_subcond_25} excluded, {len(df_subcond_25)} remaining")

# Method 2: Subcondition 3 SD
df_subcond_30, excl_subcond_30 = apply_subcondition_filter(df_egress, threshold=3.0)
print(f"2. Subcondition 3.0 SD: {excl_subcond_30} excluded, {len(df_subcond_30)} remaining")

# Method 3: Level-specific 2.5 SD
df_level_25, excl_level_25, by_level_25 = apply_level_filter(df_egress, threshold=2.5)
print(f"3. Level-specific 2.5 SD: {excl_level_25} excluded, {len(df_level_25)} remaining")

# Method 4: Level-specific 3.0 SD (PROPOSED)
df_level_30, excl_level_30, by_level_30 = apply_level_filter(df_egress, threshold=3.0)
print(f"4. Level-specific 3.0 SD (proposed): {excl_level_30} excluded, {len(df_level_30)} remaining")

# ============================================================================
# Exclusions by egress level for each method
# ============================================================================
print("\n" + "-" * 80)
print("EXCLUSIONS BY EGRESS LEVEL")
print("-" * 80)

print(f"\n{'Level':<10} {'Subcond 2.5':<15} {'Level 2.5':<15} {'Level 3.0':<15}")
print("-" * 55)

for level in sorted(df_egress['egress'].unique()):
    subset = df_egress[df_egress['egress'] == level]
    n_total = len(subset)

    # Subcondition 2.5 SD exclusions for this level
    mean_all = df_egress['error_raw_directional'].mean()
    std_all = df_egress['error_raw_directional'].std()
    subset_z = (subset['error_raw_directional'] - mean_all) / std_all
    excl_sub25 = (subset_z.abs() > 2.5).sum()

    excl_lev25 = by_level_25.get(level, 0)
    excl_lev30 = by_level_30.get(level, 0)

    print(f"{level:<10.1f} {excl_sub25:<15} {excl_lev25:<15} {excl_lev30:<15}")

# ============================================================================
# HQ Regression comparison at each level
# ============================================================================
print("\n" + "=" * 80)
print("HQ REGRESSIONS BY EGRESS LEVEL (Signed)")
print("=" * 80)

def run_hq_regression(df_subset, level_col='egress'):
    """Run participant-level HQ regression."""
    df_subset = df_subset.copy()

    # Aggregate to participant level - need to include HQ in groupby or use different approach
    df_agg = df_subset.groupby(['participant', level_col]).agg({
        'error_raw_directional': 'mean',
        'HQ_composite': 'first'
    }).reset_index()
    df_agg.columns = ['participant', level_col, 'error_mean', 'hq']

    results = {}
    for level in sorted(df_agg[level_col].unique()):
        subset = df_agg[df_agg[level_col] == level]
        x = subset['hq'].values
        y = subset['error_mean'].values
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]
        if len(x) >= 10:
            r, p = stats.pearsonr(x, y)
            results[level] = {'r': r, 'p': p, 'n': len(x)}
    return results

# No filtering
results_none = run_hq_regression(df_egress)

# Subcondition 2.5 SD
results_sub25 = run_hq_regression(df_subcond_25)

# Level-specific 3.0 SD (proposed)
results_lev30 = run_hq_regression(df_level_30)

print(f"\n{'Level':<10} {'No Filter':^25} {'Subcond 2.5':^25} {'Level 3.0':^25}")
print(f"{'':^10} {'r':>8} {'p':>8} {'n':>6} {'r':>8} {'p':>8} {'n':>6} {'r':>8} {'p':>8} {'n':>6}")
print("-" * 90)

for level in sorted(df_egress['egress'].unique()):
    row = f"{level:<10.1f}"

    for results in [results_none, results_sub25, results_lev30]:
        if level in results:
            r = results[level]['r']
            p = results[level]['p']
            n = results[level]['n']
            sig = '*' if p < 0.05 else ''
            row += f" {r:>+7.3f} {p:>7.3f}{sig} {n:>5}"
        else:
            row += f" {'N/A':>7} {'':>8} {'':>5}"

    print(row)

# ============================================================================
# HQ Regressions by Magnitude (pooled +/-)
# ============================================================================
print("\n" + "=" * 80)
print("HQ REGRESSIONS BY EGRESS MAGNITUDE (Pooled +/-)")
print("=" * 80)

def run_hq_regression_magnitude(df_subset):
    """Run participant-level HQ regression by magnitude."""
    df_subset = df_subset.copy()
    df_subset['magnitude'] = df_subset['egress'].abs()

    df_agg = df_subset.groupby(['participant', 'magnitude']).agg({
        'error_raw_directional': 'mean',
        'HQ_composite': 'first'
    }).reset_index()
    df_agg.columns = ['participant', 'magnitude', 'error_mean', 'hq']

    results = {}
    for mag in sorted(df_agg['magnitude'].unique()):
        if mag == 0:
            continue
        subset = df_agg[df_agg['magnitude'] == mag]
        x = subset['hq'].values
        y = subset['error_mean'].values
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]
        if len(x) >= 10:
            r, p = stats.pearsonr(x, y)
            results[mag] = {'r': r, 'p': p, 'n': len(x)}
    return results

results_mag_none = run_hq_regression_magnitude(df_egress)
results_mag_sub25 = run_hq_regression_magnitude(df_subcond_25)
results_mag_lev30 = run_hq_regression_magnitude(df_level_30)

print(f"\n{'Magnitude':<10} {'No Filter':^25} {'Subcond 2.5':^25} {'Level 3.0':^25}")
print(f"{'':^10} {'r':>8} {'p':>8} {'n':>6} {'r':>8} {'p':>8} {'n':>6} {'r':>8} {'p':>8} {'n':>6}")
print("-" * 90)

for mag in [4.5, 7.5, 15.0]:
    row = f"{mag:<10.1f}"

    for results in [results_mag_none, results_mag_sub25, results_mag_lev30]:
        if mag in results:
            r = results[mag]['r']
            p = results[mag]['p']
            n = results[mag]['n']
            sig = '*' if p < 0.05 else ''
            row += f" {r:>+7.3f} {p:>7.3f}{sig} {n:>5}"
        else:
            row += f" {'N/A':>7} {'':>8} {'':>5}"

    print(row)

# ============================================================================
# Summary recommendation
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print("""
RECOMMENDATION: Use level-specific 3 SD filtering

Rationale:
1. Subcondition filtering creates uneven exclusion rates across levels
   - 4.5 deg: Under-filtered (low variability, no exclusions)
   - 15 deg: Over-filtered (high variability, more exclusions)

2. Level-specific filtering ensures consistent outlier treatment
   - Each level filtered based on its own distribution
   - 3 SD is more conservative than 2.5 SD (fewer false exclusions)

3. 3 SD threshold:
   - Removes only extreme outliers (>99.7% of normal distribution)
   - Reduces bias from removing counter-example trials
   - More appropriate for within-level distributions
""")

print("=" * 80)
print("TEST COMPLETE")
print("=" * 80)
