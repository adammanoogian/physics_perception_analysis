"""
V4 Data Quality Analysis Report
================================

Analyzes:
1. Normality of error distributions (overall and by subcondition)
2. Skewness and kurtosis
3. Outlier detection (IQR and z-score methods)
4. Participant-level performance aggregation
5. Identification of participants with unusually high/low performance
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data_pipeline.compute_metrics import add_behavioral_metrics

V4_DATA_DIR = PROJECT_ROOT / "data/human_v4"
OUTPUT_DIR = PROJECT_ROOT / "data/human_v4"

print("=" * 100)
print("V4 DATA QUALITY ANALYSIS REPORT")
print("=" * 100)

print("\n1. Loading data...")

df_cleaned = pd.read_csv(V4_DATA_DIR / "human_data_cleaned.csv")
print(
    f"   Loaded {len(df_cleaned)} trials from {df_cleaned['participant'].nunique()} participants"
)

# Load scale data
df_pdi = pd.read_csv(V4_DATA_DIR / "pdi_scale.csv")
df_spq = pd.read_csv(V4_DATA_DIR / "spq_scale.csv")
df_caps = pd.read_csv(V4_DATA_DIR / "caps_scale.csv")

# Merge scale data
pdi_cols = [col for col in df_pdi.columns if "pdi.block_1/q" in col]
df_pdi["total_pdi_score"] = df_pdi[pdi_cols].sum(axis=1)
df_cleaned = pd.merge(
    df_cleaned, df_pdi[["participant", "total_pdi_score"]], on="participant", how="left"
)

spq_cols = [col for col in df_spq.columns if "spu_bru.block_1/q" in col]
df_spq["total_spq_score"] = df_spq[spq_cols].fillna(0).sum(axis=1)
df_cleaned = pd.merge(
    df_cleaned, df_spq[["participant", "total_spq_score"]], on="participant", how="left"
)

caps_cols = [
    col
    for col in df_caps.columns
    if "cape.block_1/q" in col and "_" not in col.split("/")[-1]
]
df_caps["total_caps_score"] = 0
for col in caps_cols:
    if df_caps[col].dtype == "object":
        df_caps["total_caps_score"] += df_caps[col].apply(
            lambda x: 1 if str(x).upper() == "TRUE" else 0
        )
    else:
        df_caps["total_caps_score"] += df_caps[col].fillna(0)
df_cleaned = pd.merge(
    df_cleaned,
    df_caps[["participant", "total_caps_score"]],
    on="participant",
    how="left",
)

# Compute behavioral metrics
print("   Computing behavioral metrics...")
df = add_behavioral_metrics(
    df_cleaned,
    prediction_col="mouse.x",
    aligned_col="physics_aligned_x",
    violating_col="physics_violating_x",
    use_improved_error=True,
)


# Add subcondition labels
def get_subcondition(row):
    """Determine subcondition based on parameter values"""
    # Baseline: all parameters at default
    if (
        (pd.isna(row["overlap"]) or row["overlap"] == 1.0)
        and (pd.isna(row["egress"]) or row["egress"] == 0.0)
        and (pd.isna(row["temporal"]) or row["temporal"] == 0)
        and (pd.isna(row["mass"]) or row["mass"] == 1.0)
        and (pd.isna(row["size"]) or row["size"] == 1.0)
    ):
        return "baseline"

    # Check each manipulation
    if not pd.isna(row["overlap"]) and row["overlap"] != 1.0:
        return "overlap"
    if not pd.isna(row["egress"]) and row["egress"] != 0.0:
        return "egress"
    if not pd.isna(row["temporal"]) and row["temporal"] != 0:
        return "temporal"
    if not pd.isna(row["mass"]) and row["mass"] != 1.0:
        return "mass"
    if not pd.isna(row["size"]) and row["size"] != 1.0:
        return "size"

    return "baseline"


df["subcondition"] = df.apply(get_subcondition, axis=1)

print(f"   Total rows after metrics: {len(df)}")
print(f"   Rows with valid error metrics: {df['error_from_physics'].notna().sum()}")

print("\n" + "=" * 100)
print("2. OVERALL STATISTICS")
print("=" * 100)

metrics = ["error_from_physics", "abs_error_from_physics", "slider.response"]
metric_names = {
    "error_from_physics": "Error from Physics (directional)",
    "abs_error_from_physics": "Absolute Error from Physics",
    "slider.response": "Confidence Rating",
}

for metric in metrics:
    if metric in df.columns:
        valid_data = df[metric].dropna()
        print(f"\n{metric_names[metric]}:")
        print(f"   N: {len(valid_data)}")
        print(f"   Mean: {valid_data.mean():.4f}")
        print(f"   Median: {valid_data.median():.4f}")
        print(f"   Std: {valid_data.std():.4f}")
        print(f"   Min: {valid_data.min():.4f}")
        print(f"   Max: {valid_data.max():.4f}")
        print(f"   Range: {valid_data.max() - valid_data.min():.4f}")

print("\n" + "=" * 100)
print("3. NORMALITY TESTS (Shapiro-Wilk)")
print("=" * 100)

print("\nOverall (all subconditions combined):")
for metric in metrics:
    if metric in df.columns:
        valid_data = df[metric].dropna()
        if len(valid_data) > 3:
            statistic, p_value = stats.shapiro(valid_data)
            is_normal = "YES" if p_value > 0.05 else "NO"
            print(
                f"   {metric_names[metric]}: W={statistic:.4f}, p={p_value:.4f} [{is_normal}]"
            )

print("\nBy Subcondition:")
for subcond in df["subcondition"].unique():
    df_sub = df[df["subcondition"] == subcond]
    print(f"\n{subcond.upper()} (n={len(df_sub)}):")

    for metric in metrics:
        if metric in df_sub.columns:
            valid_data = df_sub[metric].dropna()
            if len(valid_data) > 3:
                statistic, p_value = stats.shapiro(valid_data)
                is_normal = "YES" if p_value > 0.05 else "NO"
                print(
                    f"   {metric_names[metric]}: W={statistic:.4f}, p={p_value:.4f} [{is_normal}]"
                )

print("\n" + "=" * 100)
print("4. SKEWNESS AND KURTOSIS")
print("=" * 100)

print("\nOverall:")
for metric in metrics:
    if metric in df.columns:
        valid_data = df[metric].dropna()
        skewness = stats.skew(valid_data)
        kurtosis_val = stats.kurtosis(valid_data)

        # Interpret skewness
        if abs(skewness) < 0.5:
            skew_interp = "fairly symmetric"
        elif abs(skewness) < 1:
            skew_interp = "moderately skewed"
        else:
            skew_interp = "highly skewed"

        direction = "right" if skewness > 0 else "left"

        print(f"   {metric_names[metric]}:")
        print(f"      Skewness: {skewness:.4f} ({skew_interp} {direction})")
        print(
            f"      Kurtosis: {kurtosis_val:.4f} ({'heavy-tailed' if kurtosis_val > 0 else 'light-tailed'})"
        )

print("\nBy Subcondition:")
for subcond in sorted(df["subcondition"].unique()):
    df_sub = df[df["subcondition"] == subcond]
    print(f"\n{subcond.upper()}:")

    for metric in metrics:
        if metric in df_sub.columns:
            valid_data = df_sub[metric].dropna()
            if len(valid_data) > 3:
                skewness = stats.skew(valid_data)
                kurtosis_val = stats.kurtosis(valid_data)
                print(
                    f"   {metric_names[metric]}: skew={skewness:.3f}, kurtosis={kurtosis_val:.3f}"
                )

print("\n" + "=" * 100)
print("5. OUTLIER DETECTION")
print("=" * 100)


def detect_outliers_iqr(data, multiplier=1.5):
    """Detect outliers using IQR method"""
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    outliers = (data < lower_bound) | (data > upper_bound)
    return outliers, lower_bound, upper_bound


def detect_outliers_zscore(data, threshold=3):
    """Detect outliers using z-score method"""
    z_scores = np.abs(stats.zscore(data, nan_policy="omit"))
    outliers = z_scores > threshold
    return outliers


print("\nIQR Method (1.5 * IQR):")
for metric in ["abs_error_from_physics", "slider.response"]:
    if metric in df.columns:
        valid_data = df[metric].dropna()
        outliers, lower, upper = detect_outliers_iqr(valid_data)
        n_outliers = outliers.sum()
        pct_outliers = 100 * n_outliers / len(valid_data)

        print(f"\n{metric_names[metric]}:")
        print(f"   Bounds: [{lower:.4f}, {upper:.4f}]")
        print(f"   Outliers: {n_outliers}/{len(valid_data)} ({pct_outliers:.1f}%)")

        if n_outliers > 0:
            outlier_values = valid_data[outliers]
            print(
                f"   Outlier range: [{outlier_values.min():.4f}, {outlier_values.max():.4f}]"
            )

print("\n\nZ-Score Method (|z| > 3):")
for metric in ["abs_error_from_physics", "slider.response"]:
    if metric in df.columns:
        valid_data = df[metric].dropna()
        outliers = detect_outliers_zscore(valid_data)
        n_outliers = outliers.sum()
        pct_outliers = 100 * n_outliers / len(valid_data)

        print(f"\n{metric_names[metric]}:")
        print(f"   Outliers: {n_outliers}/{len(valid_data)} ({pct_outliers:.1f}%)")

print("\n" + "=" * 100)
print("6. PARTICIPANT-LEVEL PERFORMANCE")
print("=" * 100)

# Aggregate by participant
participant_stats = (
    df.groupby("participant")
    .agg(
        {
            "abs_error_from_physics": ["mean", "std", "median", "count"],
            "error_from_physics": ["mean", "std"],
            "slider.response": ["mean", "std"],
            "total_pdi_score": "first",
            "total_spq_score": "first",
            "total_caps_score": "first",
        }
    )
    .round(4)
)

# Flatten column names
participant_stats.columns = [
    "_".join(col).strip() for col in participant_stats.columns.values
]
participant_stats = participant_stats.reset_index()

print("\nParticipant Performance Summary:")
print(participant_stats.to_string(index=False))

# Identify high/low performers
mean_abs_error = participant_stats["abs_error_from_physics_mean"].mean()
std_abs_error = participant_stats["abs_error_from_physics_mean"].std()

print(f"\n\nOverall Mean Absolute Error: {mean_abs_error:.4f} +/- {std_abs_error:.4f}")
print(
    f"Range: [{participant_stats['abs_error_from_physics_mean'].min():.4f}, "
    f"{participant_stats['abs_error_from_physics_mean'].max():.4f}]"
)

# Flag participants with unusually high/low performance (>1 SD from mean)
high_performers = participant_stats[
    participant_stats["abs_error_from_physics_mean"] < mean_abs_error - std_abs_error
]
low_performers = participant_stats[
    participant_stats["abs_error_from_physics_mean"] > mean_abs_error + std_abs_error
]

if len(high_performers) > 0:
    print(
        f"\n[LOW ERROR] High Performers (error < {mean_abs_error - std_abs_error:.4f}):"
    )
    for _, row in high_performers.iterrows():
        print(
            f"   {row['participant']}: {row['abs_error_from_physics_mean']:.4f} "
            f"(n={int(row['abs_error_from_physics_count'])})"
        )

if len(low_performers) > 0:
    print(
        f"\n[HIGH ERROR] Low Performers (error > {mean_abs_error + std_abs_error:.4f}):"
    )
    for _, row in low_performers.iterrows():
        print(
            f"   {row['participant']}: {row['abs_error_from_physics_mean']:.4f} "
            f"(n={int(row['abs_error_from_physics_count'])})"
        )

print("\n" + "=" * 100)
print("7. PARTICIPANT PERFORMANCE BY SUBCONDITION")
print("=" * 100)

for subcond in sorted(df["subcondition"].unique()):
    df_sub = df[df["subcondition"] == subcond]

    if len(df_sub) > 0:
        print(f"\n{subcond.upper()}:")

        sub_stats = (
            df_sub.groupby("participant")["abs_error_from_physics"]
            .agg(["mean", "std", "count"])
            .round(4)
        )
        print(sub_stats.to_string())

        mean_val = sub_stats["mean"].mean()
        std_val = sub_stats["mean"].std()
        print(f"\n   Group mean: {mean_val:.4f} +/- {std_val:.4f}")

print("\n" + "=" * 100)
print("8. CORRELATIONS WITH SCALE SCORES")
print("=" * 100)

print("\nCorrelations (Pearson) between participant mean error and scale scores:")
for scale in ["total_pdi_score", "total_spq_score", "total_caps_score"]:
    if scale in participant_stats.columns:
        # Remove NaN values for correlation
        valid_data = participant_stats[["abs_error_from_physics_mean", scale]].dropna()

        if len(valid_data) > 2:
            corr, p_value = stats.pearsonr(
                valid_data["abs_error_from_physics_mean"], valid_data[scale]
            )
            sig = (
                "***"
                if p_value < 0.001
                else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else "ns"))
            )

            scale_name = scale.replace("total_", "").replace("_score", "").upper()
            print(f"   {scale_name}: r={corr:.4f}, p={p_value:.4f} [{sig}]")

print("\n" + "=" * 100)
print("9. SAVING REPORT")
print("=" * 100)

# Save participant-level stats
output_file = OUTPUT_DIR / "participant_performance_summary.csv"
participant_stats.to_csv(output_file, index=False)
print(f"\nSaved participant performance summary: {output_file}")

# Save detailed report
report_file = OUTPUT_DIR / "data_quality_report.txt"
with open(report_file, "w") as f:
    f.write("V4 DATA QUALITY ANALYSIS REPORT\n")
    f.write("=" * 100 + "\n\n")
    f.write(f"Total trials: {len(df)}\n")
    f.write(f"Participants: {df['participant'].nunique()}\n")
    f.write(f"Valid error metrics: {df['error_from_physics'].notna().sum()}\n")
    f.write("\n")

print(f"Saved detailed report: {report_file}")

print("\n" + "=" * 100)
print("ANALYSIS COMPLETE")
print("=" * 100)
