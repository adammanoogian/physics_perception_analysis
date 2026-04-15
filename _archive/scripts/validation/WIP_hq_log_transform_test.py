"""
WIP: Test log-transformed HQ vs original HQ on egress regressions.

This script:
1. Diagnoses the current HQ subscale distributions (skewness, normality)
2. Creates HQ_logged using log1p transform on skewed scales
3. Compares regression results (HQ vs error) for original and logged versions

Output: figures/validation/DRAFT_hq_log_transform_comparison.png
"""

import sys
sys.path.insert(0, 'C:/Users/aman0087/Documents/Github/physics_dev')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Paths
HQ_PATH = 'C:/Users/aman0087/Documents/Github/physics_dev/data/hallucinatory_quotient_scores.csv'
DATA_PATH = 'C:/Users/aman0087/Documents/Github/physics_dev/data/human_v5/human_data_cleaned.csv'
OUTPUT_DIR = 'C:/Users/aman0087/Documents/Github/physics_dev/figures/validation'

# Load data
hq_df = pd.read_csv(HQ_PATH)
trial_df = pd.read_csv(DATA_PATH)

# Define the 12 subscales used in HQ computation
SUBSCALES = [
    'PDI_Endorsement', 'PDI_Distress', 'PDI_Preoccupation', 'PDI_Conviction',
    'CAPS_Endorsement', 'CAPS_Distress', 'CAPS_Intensity', 'CAPS_Frequency',
    'SPQ_Paranoid', 'SPQ_Negative', 'SPQ_Disorganized', 'SPQ_CognitivePerceptual'
]

# ============================================================================
# PART 1: DIAGNOSTIC - Analyze current subscale distributions
# ============================================================================

print("=" * 70)
print("PART 1: SUBSCALE DISTRIBUTION DIAGNOSTICS")
print("=" * 70)

diagnostic_results = []

for scale in SUBSCALES:
    if scale not in hq_df.columns:
        print(f"  WARNING: {scale} not found in HQ data")
        continue

    values = hq_df[scale].dropna()

    # Compute statistics
    skewness = stats.skew(values)
    kurtosis = stats.kurtosis(values)

    # Shapiro-Wilk test for normality (null = normal)
    if len(values) >= 3:
        shapiro_stat, shapiro_p = stats.shapiro(values)
    else:
        shapiro_stat, shapiro_p = np.nan, np.nan

    # D'Agostino-Pearson test
    if len(values) >= 20:
        dagostino_stat, dagostino_p = stats.normaltest(values)
    else:
        dagostino_stat, dagostino_p = np.nan, np.nan

    # Percentage of zeros (floor effect)
    pct_zero = (values == 0).mean() * 100

    # Range
    val_min, val_max = values.min(), values.max()

    diagnostic_results.append({
        'scale': scale,
        'mean': values.mean(),
        'std': values.std(),
        'min': val_min,
        'max': val_max,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'shapiro_p': shapiro_p,
        'dagostino_p': dagostino_p,
        'pct_zero': pct_zero,
        'n': len(values)
    })

diag_df = pd.DataFrame(diagnostic_results)

print("\nSubscale Distribution Summary:")
print("-" * 70)
print(f"{'Scale':<25} {'Skew':>8} {'Kurt':>8} {'%Zero':>8} {'Shapiro p':>10} {'Normal?':>8}")
print("-" * 70)

for _, row in diag_df.iterrows():
    is_normal = "Yes" if row['shapiro_p'] > 0.05 else "No"
    print(f"{row['scale']:<25} {row['skewness']:>8.2f} {row['kurtosis']:>8.2f} "
          f"{row['pct_zero']:>8.1f} {row['shapiro_p']:>10.4f} {is_normal:>8}")

print("-" * 70)

# Identify highly skewed scales (|skew| > 1)
skewed_scales = diag_df[diag_df['skewness'].abs() > 1]['scale'].tolist()
print(f"\nHighly skewed scales (|skew| > 1): {skewed_scales}")

# ============================================================================
# PART 2: CREATE HQ_logged
# ============================================================================

print("\n" + "=" * 70)
print("PART 2: CREATING HQ_logged WITH LOG-TRANSFORMED SKEWED SCALES")
print("=" * 70)

# Make a copy for transformation
hq_transformed = hq_df.copy()

# Log-transform skewed scales (using log1p to handle zeros)
print("\nApplying log1p transform to skewed scales:")
for scale in skewed_scales:
    if scale in hq_transformed.columns:
        original_skew = stats.skew(hq_transformed[scale].dropna())
        hq_transformed[f'{scale}_log'] = np.log1p(hq_transformed[scale])
        new_skew = stats.skew(hq_transformed[f'{scale}_log'].dropna())
        print(f"  {scale}: skew {original_skew:.2f} -> {new_skew:.2f}")

# Create feature matrices for both versions
# Original: all raw subscales
X_original = hq_df[SUBSCALES].values

# Logged: use log-transformed version for skewed scales, original for others
logged_cols = []
for scale in SUBSCALES:
    if scale in skewed_scales:
        logged_cols.append(f'{scale}_log')
    else:
        logged_cols.append(scale)

X_logged = hq_transformed[logged_cols].values

# Standardize both
scaler_orig = StandardScaler()
scaler_log = StandardScaler()

X_orig_scaled = scaler_orig.fit_transform(X_original)
X_log_scaled = scaler_log.fit_transform(X_logged)

# Compute composites (sum of z-scores)
HQ_original = X_orig_scaled.sum(axis=1)
HQ_logged = X_log_scaled.sum(axis=1)

# Add to dataframe
hq_transformed['HQ_original'] = HQ_original
hq_transformed['HQ_logged'] = HQ_logged

# Compare distributions
print("\nHQ Composite Comparison:")
print("-" * 50)
print(f"{'Metric':<20} {'Original':>15} {'Logged':>15}")
print("-" * 50)
print(f"{'Mean':<20} {HQ_original.mean():>15.3f} {HQ_logged.mean():>15.3f}")
print(f"{'Std':<20} {HQ_original.std():>15.3f} {HQ_logged.std():>15.3f}")
print(f"{'Skewness':<20} {stats.skew(HQ_original):>15.3f} {stats.skew(HQ_logged):>15.3f}")
print(f"{'Kurtosis':<20} {stats.kurtosis(HQ_original):>15.3f} {stats.kurtosis(HQ_logged):>15.3f}")
print(f"{'Min':<20} {HQ_original.min():>15.3f} {HQ_logged.min():>15.3f}")
print(f"{'Max':<20} {HQ_original.max():>15.3f} {HQ_logged.max():>15.3f}")

# Correlation between versions
r_versions, p_versions = stats.pearsonr(HQ_original, HQ_logged)
print(f"\nCorrelation between HQ_original and HQ_logged: r={r_versions:.3f}, p={p_versions:.2e}")

# ============================================================================
# PART 3: MERGE WITH TRIAL DATA AND RUN EGRESS REGRESSIONS
# ============================================================================

print("\n" + "=" * 70)
print("PART 3: EGRESS REGRESSION COMPARISON")
print("=" * 70)

# Merge HQ scores with trial data
hq_for_merge = hq_transformed[['participant', 'HQ_original', 'HQ_logged', 'HQ_composite']].copy()
trial_merged = trial_df.merge(hq_for_merge, on='participant', how='left')

# Filter to egress subcondition only
egress_df = trial_merged[trial_merged['subcondition'] == 'egress'].copy()
print(f"\nFiltered to egress subcondition: {len(egress_df)} trials")

# Get unique egress levels
egress_levels = sorted(egress_df['egress'].dropna().unique())
print(f"Egress levels: {egress_levels}")

# Run regressions for each egress level
regression_results = []

for level in egress_levels:
    level_df = egress_df[egress_df['egress'] == level].dropna(subset=['HQ_original', 'HQ_logged', 'error_raw_directional'])

    if len(level_df) < 10:
        continue

    # Aggregate to participant means
    agg = level_df.groupby('participant').agg({
        'HQ_original': 'first',
        'HQ_logged': 'first',
        'error_raw_directional': 'mean'
    }).reset_index()

    # Original HQ regression
    r_orig, p_orig = stats.pearsonr(agg['HQ_original'], agg['error_raw_directional'])

    # Logged HQ regression
    r_log, p_log = stats.pearsonr(agg['HQ_logged'], agg['error_raw_directional'])

    regression_results.append({
        'egress_level': level,
        'n_participants': len(agg),
        'r_original': r_orig,
        'p_original': p_orig,
        'r_logged': r_log,
        'p_logged': p_log,
        'r_diff': abs(r_log) - abs(r_orig)
    })

reg_df = pd.DataFrame(regression_results)

print("\nRegression Results (HQ vs Error by Egress Level):")
print("-" * 90)
print(f"{'Egress':>8} {'n':>5} {'r_orig':>10} {'p_orig':>10} {'r_log':>10} {'p_log':>10} {'diff_r':>8}")
print("-" * 90)

for _, row in reg_df.iterrows():
    sig_orig = "*" if row['p_original'] < 0.05 else ""
    sig_log = "*" if row['p_logged'] < 0.05 else ""
    print(f"{row['egress_level']:>8.1f} {row['n_participants']:>5} "
          f"{row['r_original']:>9.3f}{sig_orig} {row['p_original']:>10.4f} "
          f"{row['r_logged']:>9.3f}{sig_log} {row['p_logged']:>10.4f} "
          f"{row['r_diff']:>+8.3f}")

print("-" * 90)
print("* = p < .05")

# Overall regression (pooled across levels)
print("\n\nOVERALL POOLED REGRESSION (all egress levels combined):")
egress_agg = egress_df.dropna(subset=['HQ_original', 'HQ_logged', 'error_raw_directional']).groupby('participant').agg({
    'HQ_original': 'first',
    'HQ_logged': 'first',
    'error_raw_directional': 'mean'
}).reset_index()

r_orig_all, p_orig_all = stats.pearsonr(egress_agg['HQ_original'], egress_agg['error_raw_directional'])
r_log_all, p_log_all = stats.pearsonr(egress_agg['HQ_logged'], egress_agg['error_raw_directional'])

print(f"  Original HQ: r={r_orig_all:.3f}, p={p_orig_all:.4f}")
print(f"  Logged HQ:   r={r_log_all:.3f}, p={p_log_all:.4f}")

# ============================================================================
# PART 4: VISUALIZATION
# ============================================================================

print("\n" + "=" * 70)
print("PART 4: GENERATING COMPARISON FIGURE")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Row 1: Distribution diagnostics
# 1a: Subscale skewness comparison
ax1 = axes[0, 0]
colors = ['#d73027' if s in skewed_scales else '#4575b4' for s in diag_df['scale']]
bars = ax1.barh(diag_df['scale'], diag_df['skewness'], color=colors)
ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
ax1.axvline(x=1, color='gray', linestyle='--', linewidth=0.5, label='|skew|=1 threshold')
ax1.axvline(x=-1, color='gray', linestyle='--', linewidth=0.5)
ax1.set_xlabel('Skewness')
ax1.set_title('Subscale Skewness\n(red = transformed)')
ax1.legend(fontsize=8)

# 1b: HQ distribution comparison
ax2 = axes[0, 1]
ax2.hist(HQ_original, bins=20, alpha=0.5, label=f'Original (skew={stats.skew(HQ_original):.2f})', color='blue')
ax2.hist(HQ_logged, bins=20, alpha=0.5, label=f'Logged (skew={stats.skew(HQ_logged):.2f})', color='orange')
ax2.set_xlabel('HQ Composite')
ax2.set_ylabel('Count')
ax2.set_title('HQ Composite Distribution')
ax2.legend()

# 1c: HQ original vs logged scatter
ax3 = axes[0, 2]
ax3.scatter(HQ_original, HQ_logged, alpha=0.6, edgecolor='black', linewidth=0.5)
ax3.plot([HQ_original.min(), HQ_original.max()], [HQ_original.min(), HQ_original.max()],
         'r--', label='y=x')
ax3.set_xlabel('HQ Original')
ax3.set_ylabel('HQ Logged')
ax3.set_title(f'HQ Original vs Logged\nr={r_versions:.3f}')
ax3.legend()

# Row 2: Regression comparisons
# 2a: Bar chart of r values by egress level
ax4 = axes[1, 0]
x = np.arange(len(reg_df))
width = 0.35
bars1 = ax4.bar(x - width/2, reg_df['r_original'], width, label='Original', color='blue', alpha=0.7)
bars2 = ax4.bar(x + width/2, reg_df['r_logged'], width, label='Logged', color='orange', alpha=0.7)
ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax4.set_xlabel('Egress Level')
ax4.set_ylabel('Correlation (r)')
ax4.set_title('HQ-Error Correlation by Egress Level')
ax4.set_xticks(x)
ax4.set_xticklabels([f'{l:.1f}' for l in reg_df['egress_level']])
ax4.legend()

# Add significance markers
for i, (_, row) in enumerate(reg_df.iterrows()):
    if row['p_original'] < 0.05:
        ax4.text(i - width/2, row['r_original'] + 0.02, '*', ha='center', fontsize=12, color='blue')
    if row['p_logged'] < 0.05:
        ax4.text(i + width/2, row['r_logged'] + 0.02, '*', ha='center', fontsize=12, color='orange')

# 2b: Scatter - Original HQ vs Error (pooled)
ax5 = axes[1, 1]
ax5.scatter(egress_agg['HQ_original'], egress_agg['error_raw_directional'], alpha=0.6, color='blue')
z = np.polyfit(egress_agg['HQ_original'], egress_agg['error_raw_directional'], 1)
p = np.poly1d(z)
x_line = np.linspace(egress_agg['HQ_original'].min(), egress_agg['HQ_original'].max(), 100)
ax5.plot(x_line, p(x_line), 'b-', linewidth=2)
ax5.set_xlabel('HQ Original')
ax5.set_ylabel('Mean Error (directional)')
ax5.set_title(f'Original HQ vs Error\nr={r_orig_all:.3f}, p={p_orig_all:.4f}')

# 2c: Scatter - Logged HQ vs Error (pooled)
ax6 = axes[1, 2]
ax6.scatter(egress_agg['HQ_logged'], egress_agg['error_raw_directional'], alpha=0.6, color='orange')
z = np.polyfit(egress_agg['HQ_logged'], egress_agg['error_raw_directional'], 1)
p = np.poly1d(z)
x_line = np.linspace(egress_agg['HQ_logged'].min(), egress_agg['HQ_logged'].max(), 100)
ax6.plot(x_line, p(x_line), color='orange', linewidth=2)
ax6.set_xlabel('HQ Logged')
ax6.set_ylabel('Mean Error (directional)')
ax6.set_title(f'Logged HQ vs Error\nr={r_log_all:.3f}, p={p_log_all:.4f}')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/DRAFT_hq_log_transform_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"\nFigure saved: {OUTPUT_DIR}/DRAFT_hq_log_transform_comparison.png")

# ============================================================================
# PART 5: SUMMARY AND RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 70)
print("PART 5: SUMMARY AND RECOMMENDATIONS")
print("=" * 70)

print(f"""
FINDINGS:

1. SUBSCALE NORMALITY:
   - {len(skewed_scales)} of 12 subscales are highly skewed (|skew| > 1)
   - Skewed scales: {', '.join(skewed_scales)}
   - Most skew is positive (right-skewed), indicating floor effects

2. LOG TRANSFORMATION EFFECT:
   - HQ_original skewness: {stats.skew(HQ_original):.3f}
   - HQ_logged skewness: {stats.skew(HQ_logged):.3f}
   - Correlation between versions: r={r_versions:.3f}

3. REGRESSION COMPARISON:
   - Overall Original: r={r_orig_all:.3f}, p={p_orig_all:.4f}
   - Overall Logged:   r={r_log_all:.3f}, p={p_log_all:.4f}
   - Mean |r| improvement: {reg_df['r_diff'].mean():.3f}

RECOMMENDATION:
""")

if abs(stats.skew(HQ_logged)) < abs(stats.skew(HQ_original)):
    print("   Log transformation REDUCES skewness in HQ composite.")
else:
    print("   Log transformation does NOT substantially reduce skewness.")

if abs(r_log_all) > abs(r_orig_all):
    print(f"   Log-transformed HQ shows STRONGER correlations with error (diff_r={abs(r_log_all)-abs(r_orig_all):.3f})")
else:
    print(f"   Original HQ shows equal or stronger correlations with error.")

# Check if any effects become significant
orig_sig = (reg_df['p_original'] < 0.05).sum()
log_sig = (reg_df['p_logged'] < 0.05).sum()
print(f"   Significant level-specific effects: Original={orig_sig}, Logged={log_sig}")

print("\n" + "=" * 70)
