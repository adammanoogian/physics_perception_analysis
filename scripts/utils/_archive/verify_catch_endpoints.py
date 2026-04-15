"""
Verify catch endpoint positions in batch_data.npy
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
batch = np.load(PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy", allow_pickle=True)

print("=" * 80)
print("VERIFYING CATCH ENDPOINT POSITIONS")
print("=" * 80)

# Check sample paths for catch-related keys
sample_path = batch[0]
print("\nAll keys in batch[0]:")
for key in sorted(sample_path.keys()):
    print(f"  {key}")

print("\n" + "=" * 80)
print("CHECKING CATCH VS FINAL POSITIONS")
print("=" * 80)

# Load human_data_cleaned to get path-to-egress mapping
df_human = pd.read_csv(PROJECT_ROOT / "data" / "human_v5" / "human_data_cleaned.csv")
print(f"\nLoaded human_data_cleaned.csv: {len(df_human)} rows")

# Get path numbers with non-zero egress
egress_df = df_human[df_human["egress"] != 0].copy()
print(f"\nNon-zero egress trials: {len(egress_df)}")

# Group by path_number and egress
path_egress = (
    egress_df.groupby(["path_number", "egress"]).size().reset_index(name="count")
)
print(f"\nUnique (path_number, egress) combinations: {len(path_egress)}")

# Sample egress paths
print("\nSample comparison (first 10 path-egress combinations):")
print(
    "Path | Egress | C_catch_x | D_catch_x | C_final_x | D_final_x | Sep(catch) | Sep(final)"
)
print("-" * 95)

for idx in range(min(10, len(path_egress))):
    path_idx = int(path_egress.iloc[idx]["path_number"])
    egress_val = path_egress.iloc[idx]["egress"]
    path = batch[path_idx]
    c_catch = path.get("C_catch_pos", [np.nan, np.nan])[0]
    d_catch = path.get("D_catch_pos", [np.nan, np.nan])[0]
    c_final = path.get("C_pos_final", [np.nan, np.nan])[0]
    d_final = path.get("D_pos_final", [np.nan, np.nan])[0]
    sep_catch = (
        abs(c_catch - d_catch)
        if not np.isnan(c_catch) and not np.isnan(d_catch)
        else np.nan
    )
    sep_final = (
        abs(c_final - d_final)
        if not np.isnan(c_final) and not np.isnan(d_final)
        else np.nan
    )

    print(
        f"{path_idx:4d} | {egress_val:6.1f} | {c_catch:9.4f} | {d_catch:9.4f} | {c_final:9.4f} | {d_final:9.4f} | {sep_catch:.4f} | {sep_final:.4f}"
    )

# Check last non-NaN position in reduced trajectory
print("\n" + "=" * 80)
print("VERIFYING CATCH = LAST NON-NAN IN REDUCED TRAJECTORY")
print("=" * 80)

sample_path_idx = int(path_egress.iloc[0]["path_number"])
sample = batch[sample_path_idx]
print(f"\nPath {sample_path_idx}:")
print(f"  C_catch_pos: {sample.get('C_catch_pos', 'NOT FOUND')}")
print(f"  D_catch_pos: {sample.get('D_catch_pos', 'NOT FOUND')}")

if "C_pos_reduced" in sample:
    c_reduced = np.array(sample["C_pos_reduced"])
    for i in range(len(c_reduced) - 1, -1, -1):
        if not np.isnan(c_reduced[i][0]):
            print(f"  Last non-NaN C_pos_reduced: {c_reduced[i]} at frame {i}")
            break

if "D_pos_reduced" in sample:
    d_reduced = np.array(sample["D_pos_reduced"])
    for i in range(len(d_reduced) - 1, -1, -1):
        if not np.isnan(d_reduced[i][0]):
            print(f"  Last non-NaN D_pos_reduced: {d_reduced[i]} at frame {i}")
            break

# Check if there are any 'catch' flags in the data
print("\n" + "=" * 80)
print("CHECKING FOR CATCH FLAG DATA")
print("=" * 80)

for key in sample_path.keys():
    if "catch" in key.lower():
        print(f"  Found key: {key}")

# Check trial_params for starting_position
print("\n" + "=" * 80)
print("CHECKING FOR STARTING POSITION INFO")
print("=" * 80)

if "trial_params" in sample_path:
    print(f"  trial_params: {sample_path['trial_params']}")
else:
    print("  No trial_params found")

# Check multiple paths for starting_position
for i in range(min(5, len(batch))):
    if "starting_position" in batch[i]:
        print(f"  Path {i} starting_position: {batch[i]['starting_position']}")
