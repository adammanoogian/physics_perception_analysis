"""Check actual pixel distances for egress endpoint separations"""

from __future__ import annotations

import numpy as np
import pandas as pd

df = pd.read_csv("data/human_v5/human_data_cleaned.csv")
df_egress = df[df["egress"].notna()].copy()
df_egress["sep"] = np.abs(
    df_egress["physics_aligned_x"] - df_egress["physics_violating_x"]
)

print("=" * 80)
print("ENDPOINT SEPARATION BY EGRESS VALUE (normalized units)")
print("=" * 80)
for eg in sorted(df_egress["egress"].unique()):
    subset = df_egress[df_egress["egress"] == eg]
    print(
        f"  Egress {eg:+5.1f}: mean={subset.sep.mean():.6f}, "
        f"min={subset.sep.min():.6f}, max={subset.sep.max():.6f}"
    )

print("\n" + "=" * 80)
print("CONVERSION TO ACTUAL PIXELS")
print("=" * 80)
print('PsychoPy "height" normalization: 1.0 = screen height')
print("For 1920x1080 screen (16:9 ratio):")
print("  - Height = 1080 pixels")
print("  - 1.0 normalized units = 1080 pixels")
print("  - 0.01 normalized units = 10.8 pixels")
print("  - 0.04 normalized units = 43.2 pixels")
print("  - 0.13 normalized units = 140.4 pixels")

print("\n" + "=" * 80)
print("EGRESS SEPARATIONS IN PIXELS (assuming 1080p screen)")
print("=" * 80)
for eg in sorted(df_egress["egress"].unique()):
    subset = df_egress[df_egress["egress"] == eg]
    mean_norm = subset.sep.mean()
    mean_pix = mean_norm * 1080
    print(f"  Egress {eg:+5.1f}: {mean_pix:6.1f} pixels")

print("\n" + "=" * 80)
print("CURRENT EPSILON THRESHOLD")
print("=" * 80)
print("epsilon_threshold = 0.01 normalized units = 10.8 pixels")
print("\nThis means:")
print("  - Egress ±15°  (140 px separation) -> uses DIRECTIONAL formula")
print("  - Egress ±7.5° ( 70 px separation) -> uses DIRECTIONAL formula")
print("  - Egress ±4.5° ( 43 px separation) -> uses DIRECTIONAL formula")
print("  - Egress 0.0   (  0 px separation) -> uses MIDPOINT formula")
