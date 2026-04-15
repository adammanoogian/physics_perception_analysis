"""Test control pre/post plots"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "data_pipeline"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))

from compute_metrics import add_behavioral_metrics

df = pd.read_csv(PROJECT_ROOT / "data/human_v5/human_data_cleaned.csv")
print(f"Loaded {len(df)} trials")

# Add metrics
df = add_behavioral_metrics(
    df,
    prediction_col="mouse.x",
    aligned_col="physics_aligned_x",
    violating_col="physics_violating_x",
    use_improved_error=True,
)

print("\nColumns in df:", list(df.columns))

# Filter for control trials
df_control = df[
    (df["overlap"] == 1.0)
    & (df["egress"] == 0.0)
    & (df["temporal"] == 0)
    & (df["mass"] == 1.0)
    & (df["size"] == 1.0)
].copy()

print(f"\nTotal control trials: {len(df_control)}")

# Add pre/post label
df_control["control_phase"] = df_control["PhysicsBlock.thisTrialN"].apply(
    lambda x: "Pre" if x <= 5 else ("Post" if x >= 78 else "Mid")
)

# Filter to only pre and post
df_control = df_control[df_control["control_phase"].isin(["Pre", "Post"])]

print(f"Pre-control trials: {len(df_control[df_control['control_phase'] == 'Pre'])}")
print(f"Post-control trials: {len(df_control[df_control['control_phase'] == 'Post'])}")

# Check columns available
print(
    "\nMetrics available:",
    [c for c in df_control.columns if "error" in c.lower() or "slider" in c.lower()],
)
