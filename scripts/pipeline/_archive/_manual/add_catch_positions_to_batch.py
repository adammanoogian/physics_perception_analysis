"""
Add catch-triggered endpoint positions to batch_data.

The current C_pos_final and D_pos_final are the LAST positions in the trajectory,
but we need the positions when the 'catch' flag is triggered.

Author: AM
Created: 2025-01-15
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import numpy as np


# Load current batch data
batch_file = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
batch = np.load(batch_file, allow_pickle=True)

print("ADDING CATCH-TRIGGERED ENDPOINT POSITIONS")
print("=" * 70)
print(f"Loaded {len(batch)} trials from batch_data.npy")

# Process each path
updated_batch = []

for path_num in range(len(batch)):
    path_dict = dict(batch[path_num])  # Make a copy

    # Get collision flags
    B_col = path_dict.get("B_col", [])
    C_col = path_dict.get("C_col", [])
    D_col = path_dict.get("D_col", [])
    B_pos = path_dict.get("B_pos", [])
    C_pos = path_dict.get("C_pos", [])
    D_pos = path_dict.get("D_pos", [])

    # Find catch index for B
    B_catch_idx = None
    for i, col in enumerate(B_col):
        if col == "catch":
            B_catch_idx = i
            break

    # Find catch index for C
    C_catch_idx = None
    for i, col in enumerate(C_col):
        if col == "catch":
            C_catch_idx = i
            break

    # Find catch index for D
    D_catch_idx = None
    for i, col in enumerate(D_col):
        if col == "catch":
            D_catch_idx = i
            break

    # Extract catch positions
    if B_catch_idx is not None and B_catch_idx < len(B_pos):
        B_catch_pos = B_pos[B_catch_idx]
    else:
        # Use last position as fallback
        B_catch_pos = B_pos[-1] if len(B_pos) > 0 else [np.nan, np.nan]

    if C_catch_idx is not None and C_catch_idx < len(C_pos):
        C_catch_pos = C_pos[C_catch_idx]
    else:
        # Use last position as fallback
        C_catch_pos = C_pos[-1] if len(C_pos) > 0 else [np.nan, np.nan]

    if D_catch_idx is not None and D_catch_idx < len(D_pos):
        D_catch_pos = D_pos[D_catch_idx]
    else:
        D_catch_pos = D_pos[-1] if len(D_pos) > 0 else [np.nan, np.nan]

    # Add new fields
    path_dict["B_catch_pos"] = np.array(B_catch_pos)
    path_dict["C_catch_pos"] = np.array(C_catch_pos)
    path_dict["D_catch_pos"] = np.array(D_catch_pos)
    path_dict["B_catch_idx"] = B_catch_idx
    path_dict["C_catch_idx"] = C_catch_idx
    path_dict["D_catch_idx"] = D_catch_idx

    updated_batch.append(path_dict)

    # Report for first few paths
    if path_num < 10:
        B_final = path_dict.get("B_pos_final", [np.nan, np.nan])
        C_final = path_dict.get("C_pos_final", [np.nan, np.nan])
        D_final = path_dict.get("D_pos_final", [np.nan, np.nan])

        print(f"\nPath {path_num}:")
        print(f"  B_pos_final (last):  [{B_final[0]:.4f}, {B_final[1]:.4f}]")
        print(
            f"  B_catch_pos (catch): [{B_catch_pos[0]:.4f}, {B_catch_pos[1]:.4f}] at idx {B_catch_idx}"
        )
        print(f"  C_pos_final (last):  [{C_final[0]:.4f}, {C_final[1]:.4f}]")
        print(
            f"  C_catch_pos (catch): [{C_catch_pos[0]:.4f}, {C_catch_pos[1]:.4f}] at idx {C_catch_idx}"
        )
        print(f"  D_pos_final (last):  [{D_final[0]:.4f}, {D_final[1]:.4f}]")
        print(
            f"  D_catch_pos (catch): [{D_catch_pos[0]:.4f}, {D_catch_pos[1]:.4f}] at idx {D_catch_idx}"
        )

# Save updated batch
output_file = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"
np.save(output_file, np.array(updated_batch, dtype=object))

print(f"\n\nUpdated batch_data saved to: {output_file}")

# Also create a summary CSV
import pandas as pd

summary_data = []
for path_num in range(len(updated_batch)):
    path_dict = updated_batch[path_num]

    summary_data.append(
        {
            "path_number": path_num,
            "B_final_x": path_dict["B_pos_final"][0],
            "B_final_y": path_dict["B_pos_final"][1],
            "B_catch_x": path_dict["B_catch_pos"][0],
            "B_catch_y": path_dict["B_catch_pos"][1],
            "B_catch_idx": path_dict["B_catch_idx"],
            "C_final_x": path_dict["C_pos_final"][0],
            "C_final_y": path_dict["C_pos_final"][1],
            "C_catch_x": path_dict["C_catch_pos"][0],
            "C_catch_y": path_dict["C_catch_pos"][1],
            "C_catch_idx": path_dict["C_catch_idx"],
            "D_final_x": path_dict["D_pos_final"][0],
            "D_final_y": path_dict["D_pos_final"][1],
            "D_catch_x": path_dict["D_catch_pos"][0],
            "D_catch_y": path_dict["D_catch_pos"][1],
            "D_catch_idx": path_dict["D_catch_idx"],
        }
    )

summary_df = pd.DataFrame(summary_data)
summary_file = PROJECT_ROOT / "data" / "task_v5" / "catch_positions_summary.csv"
summary_df.to_csv(summary_file, index=False)

print(f"Summary CSV saved to: {summary_file}")

# Report statistics
print("\n\nSTATISTICS:")
print(
    f"  Paths with B catch: {sum(1 for p in updated_batch if p['B_catch_idx'] is not None)}/{len(updated_batch)}"
)
print(
    f"  Paths with C catch: {sum(1 for p in updated_batch if p['C_catch_idx'] is not None)}/{len(updated_batch)}"
)
print(
    f"  Paths with D catch: {sum(1 for p in updated_batch if p['D_catch_idx'] is not None)}/{len(updated_batch)}"
)
