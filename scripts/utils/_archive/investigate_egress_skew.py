"""
Investigate Error Skewing in Egress -4.5 and 4.5 Trials
========================================================

Check if directional_error and abs_error metrics are skewed by
trials where endpoints are very close together (egress ±4.5).

Author: AM
Date: 2025-01-11
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "data_pipeline"))

from compute_metrics import add_behavioral_metrics

print("=" * 80)
print("INVESTIGATING EGRESS SKEWING OF ERROR METRICS")
print("=" * 80)

df = pd.read_csv(PROJECT_ROOT / "data/human_v5/human_data_cleaned.csv")
print(f"\nLoaded {len(df)} trials")

# Add metrics
df = add_behavioral_metrics(
    df,
    prediction_col="mouse.x",
    aligned_col="physics_aligned_x",
    violating_col="physics_violating_x",
    use_improved_error=True,
)

# Filter to egress trials only
df_egress = df[df["egress"].notna()].copy()
print(f"\nTotal egress trials: {len(df_egress)}")

# Check egress values
print("\n" + "=" * 80)
print("EGRESS VALUE DISTRIBUTION")
print("=" * 80)
print(df_egress["egress"].value_counts().sort_index())

# Calculate endpoint separation
df_egress["endpoint_separation"] = np.abs(
    df_egress["physics_aligned_x"] - df_egress["physics_violating_x"]
)

print("\n" + "=" * 80)
print("ENDPOINT SEPARATION BY EGRESS VALUE")
print("=" * 80)
for egress_val in sorted(df_egress["egress"].unique()):
    subset = df_egress[df_egress["egress"] == egress_val]
    sep = subset["endpoint_separation"].values
    print(f"\nEgress {egress_val:+.1f}:")
    print(f"  Mean separation: {sep.mean():.2f} pixels")
    print(f"  Min separation:  {sep.min():.2f} pixels")
    print(f"  Max separation:  {sep.max():.2f} pixels")
    print(f"  N trials: {len(subset)}")

# Compare error metrics for extreme egress vs. other values
print("\n" + "=" * 80)
print("ERROR METRICS: EXTREME EGRESS (±4.5) VS. OTHER VALUES")
print("=" * 80)

extreme_egress = df_egress[df_egress["egress"].abs() >= 4.5].copy()
moderate_egress = df_egress[df_egress["egress"].abs() < 4.5].copy()

print(f"\nExtreme egress (|egress| >= 4.5): {len(extreme_egress)} trials")
print(f"Moderate egress (|egress| < 4.5): {len(moderate_egress)} trials")

metrics = ["directional_error_from_physics", "abs_directional_error_from_physics"]

for metric in metrics:
    print(f"\n{metric}:")
    print("  Extreme egress:")
    print(f"    Mean: {extreme_egress[metric].mean():.3f}")
    print(f"    Median: {extreme_egress[metric].median():.3f}")
    print(f"    Std: {extreme_egress[metric].std():.3f}")
    print(f"    Min: {extreme_egress[metric].min():.3f}")
    print(f"    Max: {extreme_egress[metric].max():.3f}")
    print(f"    25th percentile: {extreme_egress[metric].quantile(0.25):.3f}")
    print(f"    75th percentile: {extreme_egress[metric].quantile(0.75):.3f}")

    print("  Moderate egress:")
    print(f"    Mean: {moderate_egress[metric].mean():.3f}")
    print(f"    Median: {moderate_egress[metric].median():.3f}")
    print(f"    Std: {moderate_egress[metric].std():.3f}")
    print(f"    Min: {moderate_egress[metric].min():.3f}")
    print(f"    Max: {moderate_egress[metric].max():.3f}")
    print(f"    25th percentile: {moderate_egress[metric].quantile(0.25):.3f}")
    print(f"    75th percentile: {moderate_egress[metric].quantile(0.75):.3f}")

# Count outliers
print("\n" + "=" * 80)
print("OUTLIER ANALYSIS")
print("=" * 80)

for metric in metrics:
    print(f"\n{metric}:")

    # Define outliers as beyond 3 SD or beyond ±10
    extreme_vals_extreme = extreme_egress[np.abs(extreme_egress[metric]) > 10]
    extreme_vals_moderate = moderate_egress[np.abs(moderate_egress[metric]) > 10]

    print(f"  Extreme egress trials with |{metric}| > 10:")
    print(
        f"    Count: {len(extreme_vals_extreme)} ({100 * len(extreme_vals_extreme) / len(extreme_egress):.1f}%)"
    )

    print(f"  Moderate egress trials with |{metric}| > 10:")
    print(
        f"    Count: {len(extreme_vals_moderate)} ({100 * len(extreme_vals_moderate) / len(moderate_egress):.1f}%)"
    )

# Show specific examples
print("\n" + "=" * 80)
print("EXAMPLE EXTREME ERRORS FROM EGRESS ±4.5")
print("=" * 80)

extreme_errors = extreme_egress[
    np.abs(extreme_egress["directional_error_from_physics"]) > 10
].sort_values("directional_error_from_physics", ascending=False)

if len(extreme_errors) > 0:
    print("\nShowing top 10 most extreme errors:")
    for idx, row in extreme_errors.head(10).iterrows():
        print(f"\nTrial {idx}:")
        print(f"  Egress: {row['egress']:.2f}")
        print(f"  Prediction: {row['mouse.x']:.2f}")
        print(f"  Aligned: {row['physics_aligned_x']:.2f}")
        print(f"  Violating: {row['physics_violating_x']:.2f}")
        print(f"  Endpoint separation: {row['endpoint_separation']:.2f}")
        print(f"  Directional error: {row['directional_error_from_physics']:.2f}")
        print(f"  Abs error: {row['abs_directional_error_from_physics']:.2f}")

# Recommendations
print("\n" + "=" * 80)
print("RECOMMENDATIONS")
print("=" * 80)

print("\nBased on this analysis:")
print("\n1. PROBLEM SEVERITY:")
if extreme_egress["endpoint_separation"].mean() < 50:
    print("   - Endpoint separation for extreme egress is VERY SMALL (<50 pixels)")
    print("   - This leads to highly inflated error values")
elif extreme_egress["endpoint_separation"].mean() < 100:
    print("   - Endpoint separation for extreme egress is small (<100 pixels)")
    print("   - This may lead to inflated error values")
else:
    print("   - Endpoint separation appears reasonable")

print("\n2. POTENTIAL SOLUTIONS:")
print("   A. Exclude trials with small endpoint separation (<threshold pixels)")
print(
    "   B. Use alternative error metric for close endpoints (e.g., raw pixel distance)"
)
print("   C. Winsorize error values (cap at ±N SD or fixed threshold)")
print("   D. Weight analyses by endpoint separation")
print("   E. Report separate statistics for close vs. far endpoint trials")

print("\n3. RECOMMENDED APPROACH:")
print("   - Filter out trials with endpoint_separation < 50 pixels")
print("   - OR use winsorized errors (cap at ±5 or ±10)")
print("   - Document this exclusion criterion in methods")
