"""Quick investigation of data for understanding egress and error values"""

from __future__ import annotations

import sys

import pandas as pd

sys.path.append("scripts/data_pipeline")
from compute_metrics import add_behavioral_metrics

# Load cleaned data
print("Loading data...")
df = pd.read_csv("data/human_v5/human_data_cleaned.csv")
print(f"Loaded {len(df)} trials")

# Compute metrics
print("\nComputing metrics...")
df = add_behavioral_metrics(
    df,
    prediction_col="mouse.x",
    aligned_col="physics_aligned_x",
    violating_col="physics_violating_x",
    use_improved_error=True,
)

# Check egress values
print("\n" + "=" * 80)
print("EGRESS VALUES")
print("=" * 80)
print("Unique egress values:", sorted(df["egress"].dropna().unique()))
print("\nEgress value counts:")
print(df["egress"].value_counts().sort_index())

# Subcondition filtering
print("\n" + "=" * 80)
print("SUBCONDITION FILTERING")
print("=" * 80)


# Apply the same subcondition logic as in plotting script
def determine_subcondition_combo(row):
    """Determine which physics subconditions are being manipulated (can be multiple)."""
    active = []
    if pd.notna(row.get("overlap")) and row.get("overlap") != 1.0:
        active.append("overlap")
    if pd.notna(row.get("egress")) and row.get("egress") != 0.0:
        active.append("egress")
    if pd.notna(row.get("temporal")) and row.get("temporal") != 0:
        active.append("temporal")
    if pd.notna(row.get("mass")) and row.get("mass") != 1.0:
        active.append("mass")
    if pd.notna(row.get("size")) and row.get("size") != 1.0:
        active.append("size")
    return "+".join(sorted(active)) if active else "baseline"


df["subcondition"] = df.apply(determine_subcondition_combo, axis=1)

print("Subcondition counts:")
print(df["subcondition"].value_counts())

# Check egress-only trials
egress_only = df[df["subcondition"] == "egress"]
print(f"\nTrials with subcondition='egress': {len(egress_only)}")
print("Egress values in egress-only trials:", sorted(egress_only["egress"].unique()))

# Check error metrics
print("\n" + "=" * 80)
print("ERROR METRICS")
print("=" * 80)

# Check what error columns exist
error_cols = [c for c in df.columns if "error" in c.lower()]
print(f"Error columns: {error_cols}")

for col in error_cols:
    if col in df.columns:
        print(f"\n{col} statistics:")
        print(df[col].describe())

        # Check for extreme values
        extreme_low = df[df[col] < -10]
        extreme_high = df[df[col] > 10]
        if len(extreme_low) > 0:
            print(f"\nTrials with {col} < -10: {len(extreme_low)}")
            print(
                extreme_low[
                    ["participant", "egress", "overlap", col, "subcondition"]
                ].head(5)
            )
        if len(extreme_high) > 0:
            print(f"\nTrials with {col} > 10: {len(extreme_high)}")
            print(
                extreme_high[
                    ["participant", "egress", "overlap", col, "subcondition"]
                ].head(5)
            )

# Save example trials with different egress values for inspection
print("\n" + "=" * 80)
print("SAMPLE TRIALS BY EGRESS VALUE")
print("=" * 80)
for egress_val in sorted(egress_only["egress"].unique())[:3]:
    sample = egress_only[egress_only["egress"] == egress_val].iloc[0]
    print(f"\nEgress = {egress_val}:")
    print(
        f"  directional_error_from_physics: {sample.get('directional_error_from_physics', 'N/A')}"
    )
    print(
        f"  abs_directional_error: {sample.get('abs_directional_error_from_physics', 'N/A')}"
    )
    print(
        f"  midpoint_error_from_physics: {sample.get('midpoint_error_from_physics', 'N/A')}"
    )
