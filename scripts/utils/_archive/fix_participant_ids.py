"""
Fix Participant ID Mapping Issue
Creates consistent unique IDs across all data files
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent

print("=" * 100)
print("FIXING PARTICIPANT ID MAPPING")
print("=" * 100)
print()

# Load valid participants file
valid_file = PROJECT_ROOT / "scripts" / "analysis" / "valid_participants_detailed.csv"
valid_df = pd.read_csv(valid_file)

print(f"Loaded {len(valid_df)} valid participants")
print(f"Unique base IDs: {valid_df['participant_id'].nunique()}")
print(f"Duplicate IDs: {valid_df['participant_id'].duplicated().sum()}\n")


# Create unique IDs based on filename
# Strategy: For duplicates, use filename timestamp as unique identifier
def create_unique_id(row):
    base_id = row["participant_id"]

    # Count how many times we've seen this base_id so far
    mask = (valid_df["participant_id"] == base_id) & (valid_df.index <= row.name)
    count = mask.sum()

    if count == 1:
        return base_id
    else:
        return f"{base_id}_{count}"


valid_df["unique_id"] = valid_df.apply(create_unique_id, axis=1)

print("Sample of ID mappings:")
print("-" * 100)
print(valid_df[["participant_id", "unique_id", "file"]].head(10))
print()

# Check for duplicates in unique_id
print(f"Unique IDs created: {valid_df['unique_id'].nunique()}")
print(f"Duplicates in unique_id: {valid_df['unique_id'].duplicated().sum()}")

# Save updated file
output_file = (
    PROJECT_ROOT / "scripts" / "analysis" / "valid_participants_with_unique_ids.csv"
)
valid_df.to_csv(output_file, index=False)
print(f"\nSaved: {output_file}")

# Show the "physics" IDs as example
physics_ids = valid_df[valid_df["participant_id"] == "physics"][
    ["unique_id", "file", "num_trials"]
]
if len(physics_ids) > 0:
    print(f"\nExample: 'physics' ID mappings ({len(physics_ids)} files):")
    print("-" * 100)
    print(physics_ids.to_string(index=False))

print("\n" + "=" * 100)
print("FIX COMPLETE")
print("=" * 100)
