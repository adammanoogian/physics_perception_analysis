from __future__ import annotations

import pandas as pd

df = pd.read_csv(
    r"C:\Users\aman0087\Documents\Github\physics_v4\data\5987030cfd8cca00015cbc26_physics_v4_2025-11-10_22h29.11.513.csv"
)

# Find all timing related columns
cols = [
    c
    for c in df.columns
    if "time" in c.lower()
    or "start" in c.lower()
    or "stop" in c.lower()
    or "end" in c.lower()
]

print("Relevant columns with timing data:")
print("=" * 80)
for c in cols:
    vals = df[c].dropna()
    if len(vals) > 0:
        print(f"\n{c}:")
        try:
            print(f"  First value: {vals.iloc[0]:.2f}")
            print(f"  Last value: {vals.iloc[-1]:.2f}")
        except:
            print(f"  First value: {vals.iloc[0]}")
            print(f"  Last value: {vals.iloc[-1]}")
        print(f"  Count: {len(vals)}")
