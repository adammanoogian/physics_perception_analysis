"""
Extract Scale Data from All Valid Participant CSVs (FIXED VERSION)
Uses unique_id from mapping file to ensure consistent IDs across all datasets
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA_DIR = Path(r"C:\Users\aman0087\Documents\Github\physics_v4\data")
OUTPUT_DIR = PROJECT_ROOT / "scales"
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 100)
print("EXTRACTING SCALE DATA FROM PARTICIPANT CSV FILES (FIXED VERSION)")
print("=" * 100)
print()

# Load mapping file with unique IDs
mapping_file = (
    PROJECT_ROOT / "scripts" / "analysis" / "valid_participants_with_unique_ids.csv"
)
mapping_df = pd.read_csv(mapping_file)
print(f"Loaded mapping for {len(mapping_df)} participants with unique IDs\n")

# Create filename -> unique_id lookup
filename_to_id = dict(zip(mapping_df["file"], mapping_df["unique_id"]))

# 1. EXTRACT PDI DATA
print("1. EXTRACTING PDI (Peters Delusion Inventory) DATA")
print("-" * 100)

pdi_data = []

for _, row in mapping_df.iterrows():
    csv_file = RAW_DATA_DIR / row["file"]
    unique_id = row["unique_id"]

    try:
        df = pd.read_csv(csv_file)

        # Check if this file has PDI data
        pdi_cols = [col for col in df.columns if "pdi.block_1/" in col.lower()]

        if len(pdi_cols) == 0:
            print(f"  Warning: No PDI data in {row['file']}")
            continue

        # Extract PDI responses
        pdi_row = {"participant_id": unique_id}

        # Get the row with PDI responses
        for col in pdi_cols:
            values = df[col].dropna()
            if len(values) > 0:
                pdi_row[col] = values.iloc[0]

        # Calculate total score (sum of all items)
        item_cols = [col for col in pdi_row.keys() if col.startswith("pdi.block_1/q")]
        if len(item_cols) > 0:
            # PDI is binary (0/1), so sum gives total "yes" responses
            pdi_row["pdi_total"] = sum(
                [int(pdi_row[col]) for col in item_cols if pd.notna(pdi_row[col])]
            )
            pdi_row["pdi_num_items"] = len(
                [col for col in item_cols if pd.notna(pdi_row[col])]
            )

            pdi_data.append(pdi_row)

    except Exception as e:
        print(f"  Error processing {row['file']}: {e}")

pdi_df = pd.DataFrame(pdi_data)
print(f"Extracted PDI data from {len(pdi_df)} participants")
if len(pdi_df) > 0:
    print(f"PDI items per participant: {pdi_df['pdi_num_items'].iloc[0]}")
    print(
        f"PDI total score range: {pdi_df['pdi_total'].min():.0f} - {pdi_df['pdi_total'].max():.0f}"
    )

# Save PDI data
output_file = OUTPUT_DIR / "pdi_scores.csv"
pdi_df.to_csv(output_file, index=False)
print(f"Saved: {output_file}\n")

# 2. EXTRACT SPQ DATA (spu_bru)
print("2. EXTRACTING SPQ (Schizotypal Personality Questionnaire) DATA")
print("-" * 100)

spq_data = []

for _, row in mapping_df.iterrows():
    csv_file = RAW_DATA_DIR / row["file"]
    unique_id = row["unique_id"]

    try:
        df = pd.read_csv(csv_file)

        # Check if this file has SPQ data (labeled as spu_bru)
        spq_cols = [col for col in df.columns if "spu_bru.block_1/" in col.lower()]

        if len(spq_cols) == 0:
            print(f"  Warning: No SPQ data in {row['file']}")
            continue

        # Extract SPQ responses
        spq_row = {"participant_id": unique_id}

        # Get the row with SPQ responses
        for col in spq_cols:
            values = df[col].dropna()
            if len(values) > 0:
                spq_row[col] = values.iloc[0]

        # Calculate total score (sum of all items, 0-4 scale)
        item_cols = [
            col for col in spq_row.keys() if col.startswith("spu_bru.block_1/q")
        ]
        if len(item_cols) > 0:
            spq_row["spq_total"] = sum(
                [float(spq_row[col]) for col in item_cols if pd.notna(spq_row[col])]
            )
            spq_row["spq_num_items"] = len(
                [col for col in item_cols if pd.notna(spq_row[col])]
            )
            spq_row["spq_mean"] = (
                spq_row["spq_total"] / spq_row["spq_num_items"]
                if spq_row["spq_num_items"] > 0
                else 0
            )

            spq_data.append(spq_row)

    except Exception as e:
        print(f"  Error processing {row['file']}: {e}")

spq_df = pd.DataFrame(spq_data)
print(f"Extracted SPQ data from {len(spq_df)} participants")
if len(spq_df) > 0:
    print(f"SPQ items per participant: {spq_df['spq_num_items'].iloc[0]}")
    print(
        f"SPQ total score range: {spq_df['spq_total'].min():.1f} - {spq_df['spq_total'].max():.1f}"
    )
    print(
        f"SPQ mean score range: {spq_df['spq_mean'].min():.2f} - {spq_df['spq_mean'].max():.2f}"
    )

# Save SPQ data
output_file = OUTPUT_DIR / "spq_scores.csv"
spq_df.to_csv(output_file, index=False)
print(f"Saved: {output_file}\n")

# 3. EXTRACT CAPS DATA (cape)
print("3. EXTRACTING CAPS (Cardiff Anomalous Perceptions Scale) DATA")
print("-" * 100)

caps_data = []

for _, row in mapping_df.iterrows():
    csv_file = RAW_DATA_DIR / row["file"]
    unique_id = row["unique_id"]

    try:
        df = pd.read_csv(csv_file)

        # Check if this file has CAPS data (labeled as cape)
        caps_cols = [col for col in df.columns if "cape.block_1/" in col.lower()]

        if len(caps_cols) == 0:
            print(f"  Warning: No CAPS data in {row['file']}")
            continue

        # Extract CAPS responses
        caps_row = {"participant_id": unique_id}

        # Get the row with CAPS responses
        for col in caps_cols:
            values = df[col].dropna()
            if len(values) > 0:
                caps_row[col] = values.iloc[0]

        # Calculate total score (sum of all items, binary)
        item_cols = [col for col in caps_row.keys() if col.startswith("cape.block_1/q")]
        if len(item_cols) > 0:
            # CAPS is binary (True/False or 0/1), convert to int and sum
            caps_row["caps_total"] = sum(
                [
                    int(caps_row[col])
                    if isinstance(caps_row[col], (int, float, bool))
                    else (1 if str(caps_row[col]).lower() == "true" else 0)
                    for col in item_cols
                    if pd.notna(caps_row[col])
                ]
            )
            caps_row["caps_num_items"] = len(
                [col for col in item_cols if pd.notna(caps_row[col])]
            )

            caps_data.append(caps_row)

    except Exception as e:
        print(f"  Error processing {row['file']}: {e}")

caps_df = pd.DataFrame(caps_data)
print(f"Extracted CAPS data from {len(caps_df)} participants")
if len(caps_df) > 0:
    print(f"CAPS items per participant: {caps_df['caps_num_items'].iloc[0]}")
    print(
        f"CAPS total score range: {caps_df['caps_total'].min():.0f} - {caps_df['caps_total'].max():.0f}"
    )

# Save CAPS data
output_file = OUTPUT_DIR / "caps_scores.csv"
caps_df.to_csv(output_file, index=False)
print(f"Saved: {output_file}\n")

# 4. EXTRACT DEMOGRAPHICS DATA
print("4. EXTRACTING DEMOGRAPHICS DATA")
print("-" * 100)

demo_data = []

for _, row in mapping_df.iterrows():
    csv_file = RAW_DATA_DIR / row["file"]
    unique_id = row["unique_id"]

    try:
        df = pd.read_csv(csv_file)

        # Check if this file has demographics data
        demo_cols = [
            col for col in df.columns if "demographics.block_1/" in col.lower()
        ]

        if len(demo_cols) == 0:
            continue

        # Extract demographics responses
        demo_row = {"participant_id": unique_id}

        # Get the row with demographics responses
        for col in demo_cols:
            values = df[col].dropna()
            if len(values) > 0:
                demo_row[col] = values.iloc[0]

        if len(demo_row) > 1:  # More than just participant_id
            demo_data.append(demo_row)

    except Exception as e:
        print(f"  Error processing {row['file']}: {e}")

demo_df = pd.DataFrame(demo_data)
print(f"Extracted demographics data from {len(demo_df)} participants")
if len(demo_df) > 0:
    print(
        f"Demographics fields: {', '.join([col.split('/')[-1] for col in demo_df.columns if 'demographics' in col])}"
    )

# Save demographics data
output_file = OUTPUT_DIR / "demographics_data.csv"
demo_df.to_csv(output_file, index=False)
print(f"Saved: {output_file}\n")

# 5. CREATE MERGED SCALE SUMMARY
print("5. CREATING MERGED SCALE SUMMARY")
print("-" * 100)

# Start with mapping file to get all participant info
merged = mapping_df[
    [
        "unique_id",
        "participant_id",
        "file",
        "num_trials",
        "physics_duration_min",
        "has_pdi",
        "has_spq",
        "has_caps",
    ]
].copy()
merged = merged.rename(
    columns={"unique_id": "participant_id", "participant_id": "base_id"}
)

# Add task version based on num_trials
merged["task_version"] = merged["num_trials"].apply(
    lambda x: "v4_67trials" if x == 67 else "v4_81trials" if x == 81 else "unknown"
)

# Merge with PDI
if len(pdi_df) > 0:
    merged = merged.merge(
        pdi_df[["participant_id", "pdi_total", "pdi_num_items"]],
        on="participant_id",
        how="left",
    )

# Merge with SPQ
if len(spq_df) > 0:
    merged = merged.merge(
        spq_df[["participant_id", "spq_total", "spq_mean", "spq_num_items"]],
        on="participant_id",
        how="left",
    )

# Merge with CAPS
if len(caps_df) > 0:
    merged = merged.merge(
        caps_df[["participant_id", "caps_total", "caps_num_items"]],
        on="participant_id",
        how="left",
    )

print(f"Merged data for {len(merged)} participants")

# Calculate summary statistics (only for participants with complete data)
complete_data = merged[merged["has_pdi"] & merged["has_spq"] & merged["has_caps"]]
print(f"Participants with complete scale data: {len(complete_data)}")

if len(complete_data) > 0:
    print("\nSummary Statistics (complete data only):")
    print(
        f"  PDI total:  M={complete_data['pdi_total'].mean():.2f}, SD={complete_data['pdi_total'].std():.2f}"
    )
    print(
        f"  SPQ total:  M={complete_data['spq_total'].mean():.2f}, SD={complete_data['spq_total'].std():.2f}"
    )
    print(
        f"  SPQ mean:   M={complete_data['spq_mean'].mean():.2f}, SD={complete_data['spq_mean'].std():.2f}"
    )
    print(
        f"  CAPS total: M={complete_data['caps_total'].mean():.2f}, SD={complete_data['caps_total'].std():.2f}"
    )

# Save merged summary
output_file = OUTPUT_DIR / "scale_summary_all.csv"
merged.to_csv(output_file, index=False)
print(f"\nSaved merged summary: {output_file}")

print("\n" + "=" * 100)
print("SCALE EXTRACTION COMPLETE")
print("=" * 100)
print(f"\nAll files saved to: {OUTPUT_DIR}")
print("\nFiles created:")
print(f"  - pdi_scores.csv ({len(pdi_df)} participants)")
print(f"  - spq_scores.csv ({len(spq_df)} participants)")
print(f"  - caps_scores.csv ({len(caps_df)} participants)")
print(f"  - demographics_data.csv ({len(demo_df)} participants)")
print(f"  - scale_summary_all.csv ({len(merged)} participants)")
