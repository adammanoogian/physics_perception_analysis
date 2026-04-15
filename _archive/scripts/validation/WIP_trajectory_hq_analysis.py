# -*- coding: utf-8 -*-
"""
Trajectory Category x HQ Analysis
=================================

Re-runs the trajectory category x magnitude x HQ analysis using the
corrected classification (strict 90 deg for perpendicular).

Author: AM
Date: 2025-12-30
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'utils'))

print("=" * 80)
print("TRAJECTORY CATEGORY x HQ ANALYSIS")
print("=" * 80)

# Load data
data_path = PROJECT_ROOT / 'data' / 'human_v5' / 'human_data_cleaned.csv'
df = pd.read_csv(data_path)

# Filter to egress subconditions with trajectory category
egress_subconditions = ['egress', 'egress+overlap', 'egress+temporal']
df_egress = df[df['subcondition'].isin(egress_subconditions)].copy()
df_egress = df_egress[df_egress['trajectory_category'].isin(['Concordant', 'Opposing', 'Perpendicular'])]

print(f"\nLoaded {len(df_egress)} egress trials with trajectory category")
print(f"Categories: {df_egress['trajectory_category'].value_counts().to_dict()}")

# Create magnitude column
df_egress['magnitude'] = df_egress['egress'].abs()

# Merge HQ data
hq_path = PROJECT_ROOT / 'data' / 'hallucinatory_quotient_scores.csv'
df_hq = pd.read_csv(hq_path)
df_egress = df_egress.merge(df_hq[['participant', 'HQ_composite']], on='participant', how='left', suffixes=('', '_hq'))

print(f"After HQ merge: {len(df_egress)} trials")

# ============================================================================
# 1. Trajectory Category x Magnitude x HQ ANCOVA
# ============================================================================
print("\n" + "=" * 80)
print("1. TRAJECTORY x MAGNITUDE x HQ ANCOVA (Trial-level)")
print("=" * 80)

# Subset to Concordant and Perpendicular only (as in report)
df_analysis = df_egress[df_egress['trajectory_category'].isin(['Concordant', 'Perpendicular'])].copy()

# Create categorical variables
df_analysis['magnitude_cat'] = df_analysis['magnitude'].astype(str)
df_analysis['category'] = df_analysis['trajectory_category']

print(f"\nAnalysis subset: {len(df_analysis)} trials")
print(f"Magnitude x Category distribution:")
print(pd.crosstab(df_analysis['magnitude_cat'], df_analysis['category']))

# Run ANCOVA
try:
    model = ols('error_raw_directional ~ C(magnitude_cat) * C(category) * HQ_composite', data=df_analysis).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print("\nANCOVA Results:")
    print(anova_table.round(4))
except Exception as e:
    print(f"ANCOVA failed: {e}")

# ============================================================================
# 2. Participant-level HQ regressions by Magnitude x Category
# ============================================================================
print("\n" + "=" * 80)
print("2. PARTICIPANT-LEVEL HQ REGRESSIONS BY MAGNITUDE x CATEGORY")
print("=" * 80)

# Aggregate to participant level
df_participant = df_egress.groupby(['participant', 'magnitude', 'trajectory_category']).agg({
    'error_raw_directional': 'mean',
    'HQ_composite': 'first'
}).reset_index()

print("\nParticipant-level regressions:")
print("-" * 80)
print(f"{'Magnitude':<10} {'Category':<15} {'r':>8} {'p':>10} {'n':>6} {'Sig':>5}")
print("-" * 80)

results = []
for mag in sorted(df_participant['magnitude'].unique()):
    for cat in ['Concordant', 'Opposing', 'Perpendicular']:
        subset = df_participant[(df_participant['magnitude'] == mag) &
                                (df_participant['trajectory_category'] == cat)]

        if len(subset) >= 10:  # Minimum sample size
            x = subset['HQ_composite'].values
            y = subset['error_raw_directional'].values

            # Remove any NaN
            mask = ~(np.isnan(x) | np.isnan(y))
            x, y = x[mask], y[mask]

            if len(x) >= 10:
                r, p = stats.pearsonr(x, y)
                sig = '*' if p < 0.05 else ''
                print(f"{mag:<10.1f} {cat:<15} {r:>8.3f} {p:>10.4f} {len(x):>6} {sig:>5}")
                results.append({
                    'magnitude': mag,
                    'category': cat,
                    'r': r,
                    'p': p,
                    'n': len(x)
                })

# ============================================================================
# 3. Summary by category (collapsed across magnitude)
# ============================================================================
print("\n" + "=" * 80)
print("3. SUMMARY BY CATEGORY (Collapsed across magnitude)")
print("=" * 80)

df_by_cat = df_egress.groupby(['participant', 'trajectory_category']).agg({
    'error_raw_directional': 'mean',
    'HQ_composite': 'first'
}).reset_index()

print("\nHQ regressions by category (all magnitudes):")
print("-" * 60)
print(f"{'Category':<15} {'r':>8} {'p':>10} {'n':>6} {'Sig':>5}")
print("-" * 60)

for cat in ['Concordant', 'Opposing', 'Perpendicular']:
    subset = df_by_cat[df_by_cat['trajectory_category'] == cat]
    x = subset['HQ_composite'].values
    y = subset['error_raw_directional'].values

    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]

    if len(x) >= 10:
        r, p = stats.pearsonr(x, y)
        sig = '*' if p < 0.05 else ''
        print(f"{cat:<15} {r:>8.3f} {p:>10.4f} {len(x):>6} {sig:>5}")

# ============================================================================
# 4. Summary by magnitude (collapsed across category)
# ============================================================================
print("\n" + "=" * 80)
print("4. SUMMARY BY MAGNITUDE (Collapsed across category)")
print("=" * 80)

df_by_mag = df_egress.groupby(['participant', 'magnitude']).agg({
    'error_raw_directional': 'mean',
    'HQ_composite': 'first'
}).reset_index()

print("\nHQ regressions by magnitude (all categories):")
print("-" * 60)
print(f"{'Magnitude':<15} {'r':>8} {'p':>10} {'n':>6} {'Sig':>5}")
print("-" * 60)

for mag in sorted(df_by_mag['magnitude'].unique()):
    subset = df_by_mag[df_by_mag['magnitude'] == mag]
    x = subset['HQ_composite'].values
    y = subset['error_raw_directional'].values

    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]

    if len(x) >= 10:
        r, p = stats.pearsonr(x, y)
        sig = '*' if p < 0.05 else ''
        print(f"{mag:<15.1f} {r:>8.3f} {p:>10.4f} {len(x):>6} {sig:>5}")

# ============================================================================
# 5. New summary table format for report (Table 7d2)
# ============================================================================
print("\n" + "=" * 80)
print("5. TABLE 7d2 FORMAT (for report)")
print("=" * 80)

print("\n| Magnitude | Category | r | p | n | Sig |")
print("|-----------|----------|-----|-----|-----|-----|")

for mag in sorted(df_participant['magnitude'].unique()):
    for cat in ['Concordant', 'Opposing', 'Perpendicular']:
        subset = df_participant[(df_participant['magnitude'] == mag) &
                                (df_participant['trajectory_category'] == cat)]

        if len(subset) >= 5:  # At least some data
            x = subset['HQ_composite'].values
            y = subset['error_raw_directional'].values

            mask = ~(np.isnan(x) | np.isnan(y))
            x, y = x[mask], y[mask]

            if len(x) >= 5:
                r, p = stats.pearsonr(x, y)
                sig = '*' if p < 0.05 else ''
                print(f"| {mag:.1f} | {cat} | {r:+.3f} | {p:.3f} | {len(x)} | {sig} |")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
