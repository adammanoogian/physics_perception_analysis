# -*- coding: utf-8 -*-
"""
Comprehensive Trajectory Analysis for Document Tables
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
df = pd.read_csv(PROJECT_ROOT / 'data/human_v5/human_data_cleaned.csv')
df_hq = pd.read_csv(PROJECT_ROOT / 'data/hallucinatory_quotient_scores.csv')
df_hq['participant'] = df_hq['participant'].astype(str)
df['participant'] = df['participant'].astype(str)

if 'HQ_composite' not in df.columns:
    df = df.merge(df_hq[['participant', 'HQ_composite']], on='participant', how='left')

def compute_reg(df_sub, metric='error_raw_directional'):
    if len(df_sub) == 0:
        return np.nan, np.nan, 0, 0
    agg = df_sub.groupby('participant').agg({
        metric: 'mean',
        'HQ_composite': 'first'
    }).reset_index().dropna()
    if len(agg) < 3:
        return np.nan, np.nan, len(agg), len(df_sub)
    r, p = stats.pearsonr(agg['HQ_composite'], agg[metric])
    return r, p, len(agg), len(df_sub)

def format_sig(p):
    if np.isnan(p): return ''
    if p < .001: return '***'
    if p < .01: return '**'
    if p < .05: return '*'
    return ''

def fmt(val, is_r=True):
    if np.isnan(val): return '—'
    if is_r: return f'{val:+.3f}'
    return f'{val:.3f}'

print('=' * 120)
print('COMPREHENSIVE HQ REGRESSION ANALYSIS: ERROR AND CONFIDENCE')
print('=' * 120)

# =============================================
# 1. PURE EGRESS - COMBINED ± (BY MAGNITUDE)
# =============================================
print('\n' + '=' * 120)
print('1. PURE EGRESS (COMBINED ±) BY MAGNITUDE')
print('=' * 120)

df_pure = df[df['subcondition'] == 'egress'].copy()
df_pure['egress_magnitude'] = df_pure['egress'].abs()

print(f'\n{"Magnitude":<12} {"Trials":>8} {"n":>6} {"Error r":>10} {"Error p":>10} {"Sig":>5} {"Conf r":>10} {"Conf p":>10} {"Sig":>5}')
print('-' * 95)

for mag in [4.5, 7.5, 15.0]:
    df_mag = df_pure[df_pure['egress_magnitude'] == mag]
    r_err, p_err, n, trials = compute_reg(df_mag, 'error_raw_directional')
    r_conf, p_conf, _, _ = compute_reg(df_mag, 'slider.response')
    print(f'|{mag}°|        {trials:>8} {n:>6} {fmt(r_err):>10} {fmt(p_err, False):>10} {format_sig(p_err):>5} {fmt(r_conf):>10} {fmt(p_conf, False):>10} {format_sig(p_conf):>5}')

# Overall pure egress
r_err, p_err, n, trials = compute_reg(df_pure, 'error_raw_directional')
r_conf, p_conf, _, _ = compute_reg(df_pure, 'slider.response')
print('-' * 95)
print(f'{"Overall":<12} {trials:>8} {n:>6} {fmt(r_err):>10} {fmt(p_err, False):>10} {format_sig(p_err):>5} {fmt(r_conf):>10} {fmt(p_conf, False):>10} {format_sig(p_conf):>5}')

# =============================================
# 2. CROSSOVER CONDITIONS
# =============================================
print('\n' + '=' * 120)
print('2. CROSSOVER CONDITIONS (15° EGRESS ONLY)')
print('=' * 120)

print(f'\n{"Condition":<20} {"Trials":>8} {"n":>6} {"Error r":>10} {"Error p":>10} {"Sig":>5} {"Conf r":>10} {"Conf p":>10} {"Sig":>5}')
print('-' * 100)

for subcond in ['egress+overlap', 'egress+temporal']:
    df_sub = df[df['subcondition'] == subcond]
    r_err, p_err, n, trials = compute_reg(df_sub, 'error_raw_directional')
    r_conf, p_conf, _, _ = compute_reg(df_sub, 'slider.response')
    print(f'{subcond:<20} {trials:>8} {n:>6} {fmt(r_err):>10} {fmt(p_err, False):>10} {format_sig(p_err):>5} {fmt(r_conf):>10} {fmt(p_conf, False):>10} {format_sig(p_conf):>5}')

# =============================================
# 3. TRAJECTORY × MAGNITUDE - PURE EGRESS
# =============================================
print('\n' + '=' * 120)
print('3. TRAJECTORY CATEGORY × MAGNITUDE — PURE EGRESS')
print('=' * 120)

print(f'\n{"Mag":<6} {"Category":<15} {"Trials":>8} {"n":>6} {"Error r":>10} {"Error p":>10} {"Sig":>5} {"Conf r":>10} {"Conf p":>10} {"Sig":>5}')
print('-' * 105)

for mag in [4.5, 7.5, 15.0]:
    df_mag = df_pure[df_pure['egress_magnitude'] == mag]
    for cat in ['Perpendicular', 'Concordant', 'Opposing']:
        df_cat = df_mag[df_mag['trajectory_category'] == cat]
        r_err, p_err, n, trials = compute_reg(df_cat, 'error_raw_directional')
        r_conf, p_conf, _, _ = compute_reg(df_cat, 'slider.response')
        print(f'{mag:<6} {cat:<15} {trials:>8} {n:>6} {fmt(r_err):>10} {fmt(p_err, False):>10} {format_sig(p_err):>5} {fmt(r_conf):>10} {fmt(p_conf, False):>10} {format_sig(p_conf):>5}')
    print()

# =============================================
# 4. TRAJECTORY × MAGNITUDE - POOLED
# =============================================
print('=' * 120)
print('4. TRAJECTORY CATEGORY — POOLED 15° (PURE + CROSSOVER)')
print('=' * 120)

df_pooled_15 = df[
    ((df['subcondition'] == 'egress') & (df['egress'].abs() == 15.0)) |
    ((df['subcondition'] == 'egress+overlap') & (df['egress'].abs() == 15.0)) |
    ((df['subcondition'] == 'egress+temporal') & (df['egress'].abs() == 15.0))
]

print(f'\nPooled 15° total: {len(df_pooled_15)} trials')
print(f'  - Pure egress: {len(df_pooled_15[df_pooled_15["subcondition"] == "egress"])}')
print(f'  - Egress+Overlap: {len(df_pooled_15[df_pooled_15["subcondition"] == "egress+overlap"])}')
print(f'  - Egress+Temporal: {len(df_pooled_15[df_pooled_15["subcondition"] == "egress+temporal"])}')

print(f'\n{"Category":<15} {"Trials":>8} {"n":>6} {"Error r":>10} {"Error p":>10} {"Sig":>5} {"Conf r":>10} {"Conf p":>10} {"Sig":>5}')
print('-' * 95)

for cat in ['Perpendicular', 'Concordant', 'Opposing']:
    df_cat = df_pooled_15[df_pooled_15['trajectory_category'] == cat]
    r_err, p_err, n, trials = compute_reg(df_cat, 'error_raw_directional')
    r_conf, p_conf, _, _ = compute_reg(df_cat, 'slider.response')
    print(f'{cat:<15} {trials:>8} {n:>6} {fmt(r_err):>10} {fmt(p_err, False):>10} {format_sig(p_err):>5} {fmt(r_conf):>10} {fmt(p_conf, False):>10} {format_sig(p_conf):>5}')

print('\n' + '=' * 120)
