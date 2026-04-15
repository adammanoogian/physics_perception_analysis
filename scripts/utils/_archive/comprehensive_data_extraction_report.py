"""
Comprehensive Data Extraction Report for Task V5
Analyzes all data sources and provides detailed breakdown by participant
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA_DIR = Path(r"C:\Users\aman0087\Documents\Github\physics_v4\data")
V5_DATA_DIR = PROJECT_ROOT / "data" / "task_v5"
SCALES_DIR = PROJECT_ROOT / "scales"

print("=" * 100)
print("COMPREHENSIVE DATA EXTRACTION REPORT - TASK V5")
print("=" * 100)
print()

# 1. ANALYZE RAW CSV FILES
print("1. RAW CSV FILE ANALYSIS")
print("-" * 100)

csv_files = list(RAW_DATA_DIR.glob("*.csv"))
print(f"Total CSV files found: {len(csv_files)}\n")

# Categorize files
valid_data = []
missing_example_started = []
missing_end_started = []
empty_files = []
other_errors = []

required_cols = [
    "example.started",
    "end.started",
    "end.stopped",
    "init_physicsBlock.started",
]

for csv_file in csv_files:
    participant_id = csv_file.stem.split("_")[0]

    try:
        df = pd.read_csv(csv_file)

        if len(df.columns) == 0:
            empty_files.append(
                {
                    "file": csv_file.name,
                    "participant_id": participant_id,
                    "error": "No columns to parse",
                }
            )
            continue

        # Check which required columns are missing
        missing_cols = [col for col in required_cols if col not in df.columns]

        if not missing_cols:
            # All required columns present
            # Check if they have data
            example_start = df["example.started"].dropna()
            end_started = df["end.started"].dropna()
            end_stopped = df["end.stopped"].dropna()
            init_physics = df["init_physicsBlock.started"].dropna()

            if len(example_start) > 0 and len(end_started) > 0:
                physics_duration = end_started.iloc[0] - example_start.iloc[0]

                valid_data.append(
                    {
                        "file": csv_file.name,
                        "participant_id": participant_id,
                        "physics_duration_min": physics_duration / 60,
                        "has_end_stopped": len(end_stopped) > 0,
                        "has_init_physics": len(init_physics) > 0,
                        "num_rows": len(df),
                        "num_trials": len(df[df["trial.started"].notna()])
                        if "trial.started" in df.columns
                        else 0,
                    }
                )
            else:
                other_errors.append(
                    {
                        "file": csv_file.name,
                        "participant_id": participant_id,
                        "error": "Required columns present but no data",
                    }
                )
        else:
            # Some required columns missing
            if "example.started" in missing_cols:
                missing_example_started.append(
                    {
                        "file": csv_file.name,
                        "participant_id": participant_id,
                        "missing": missing_cols,
                    }
                )
            elif "end.started" in missing_cols:
                missing_end_started.append(
                    {
                        "file": csv_file.name,
                        "participant_id": participant_id,
                        "missing": missing_cols,
                    }
                )
            else:
                other_errors.append(
                    {
                        "file": csv_file.name,
                        "participant_id": participant_id,
                        "missing": missing_cols,
                    }
                )

    except Exception as e:
        other_errors.append(
            {"file": csv_file.name, "participant_id": participant_id, "error": str(e)}
        )

print(f"VALID DATA (complete timing data): {len(valid_data)}")
print("  Files with all required columns and valid timing data")
print()

print(f"MISSING 'example.started': {len(missing_example_started)}")
print("  These files likely didn't start the main experiment")
print()

print(f"MISSING 'end.started': {len(missing_end_started)}")
print("  These files didn't reach the end screen (incomplete)")
print()

print(f"EMPTY FILES: {len(empty_files)}")
print("  No data columns at all")
print()

print(f"OTHER ERRORS: {len(other_errors)}")
print("  Various other data issues")
print()

# 2. DETAILED BREAKDOWN BY CATEGORY
print("\n" + "=" * 100)
print("2. DETAILED BREAKDOWN BY CATEGORY")
print("=" * 100)

print(f"\n>>> VALID DATA (n={len(valid_data)})")
print("-" * 100)
if len(valid_data) > 0:
    valid_df = pd.DataFrame(valid_data)
    valid_df = valid_df.sort_values("physics_duration_min")

    print(
        f"{'Participant ID':<30} {'Filename':<50} {'Duration (min)':>15} {'# Trials':>10}"
    )
    print("-" * 100)
    for _, row in valid_df.iterrows():
        print(
            f"{row['participant_id']:<30} {row['file']:<50} {row['physics_duration_min']:>15.2f} {row['num_trials']:>10}"
        )

print(
    f"\n\n>>> MISSING 'example.started' - Never Started Experiment (n={len(missing_example_started)})"
)
print("-" * 100)
if len(missing_example_started) > 0:
    print(f"{'Participant ID':<30} {'Filename':<60}")
    print("-" * 100)
    for item in missing_example_started:
        print(f"{item['participant_id']:<30} {item['file']:<60}")

print(f"\n\n>>> MISSING 'end.started' - Didn't Finish (n={len(missing_end_started)})")
print("-" * 100)
if len(missing_end_started) > 0:
    print(f"{'Participant ID':<30} {'Filename':<60}")
    print("-" * 100)
    for item in missing_end_started:
        print(f"{item['participant_id']:<30} {item['file']:<60}")

print(f"\n\n>>> EMPTY FILES - No Data (n={len(empty_files)})")
print("-" * 100)
if len(empty_files) > 0:
    print(f"{'Participant ID':<30} {'Filename':<60}")
    print("-" * 100)
    for item in empty_files:
        print(f"{item['participant_id']:<30} {item['file']:<60}")

print(f"\n\n>>> OTHER ERRORS (n={len(other_errors)})")
print("-" * 100)
if len(other_errors) > 0:
    print(f"{'Participant ID':<30} {'Filename':<50} {'Error':<40}")
    print("-" * 100)
    for item in other_errors:
        error = item.get("error", str(item.get("missing", "Unknown")))
        if len(error) > 39:
            error = error[:36] + "..."
        print(f"{item['participant_id']:<30} {item['file']:<50} {error:<40}")

# 3. TASK V5 PROCESSED DATA
print("\n\n" + "=" * 100)
print("3. TASK V5 PROCESSED DATA ANALYSIS")
print("=" * 100)

# Check batch_data.npy
if (V5_DATA_DIR / "batch_data.npy").exists():
    batch_data = np.load(V5_DATA_DIR / "batch_data.npy", allow_pickle=True)
    print(f"\nbatch_data.npy: {len(batch_data)} trials loaded")
else:
    print("\nbatch_data.npy: NOT FOUND")
    batch_data = None

# Check trial_metadata.csv
if (V5_DATA_DIR / "trial_metadata.csv").exists():
    trial_metadata = pd.read_csv(V5_DATA_DIR / "trial_metadata.csv")
    print(f"trial_metadata.csv: {len(trial_metadata)} trials")

    if "participant_id" in trial_metadata.columns:
        unique_participants = trial_metadata["participant_id"].unique()
        print(f"  Unique participants: {len(unique_participants)}")
        print(
            f"  Participant IDs: {', '.join(sorted([str(p) for p in unique_participants]))}"
        )

    print("\n  Columns in trial_metadata:")
    for col in trial_metadata.columns:
        print(f"    - {col}")
else:
    print("\ntrial_metadata.csv: NOT FOUND")
    trial_metadata = None

# Check trial_index_mapping.csv
if (V5_DATA_DIR / "trial_index_mapping.csv").exists():
    index_mapping = pd.read_csv(V5_DATA_DIR / "trial_index_mapping.csv")
    print(f"\ntrial_index_mapping.csv: {len(index_mapping)} entries")
else:
    print("\ntrial_index_mapping.csv: NOT FOUND")
    index_mapping = None

# Check paths files
if (V5_DATA_DIR / "reduced_paths.csv").exists():
    reduced_paths = pd.read_csv(V5_DATA_DIR / "reduced_paths.csv")
    print(f"\nreduced_paths.csv: {len(reduced_paths)} rows")
else:
    print("\nreduced_paths.csv: NOT FOUND")
    reduced_paths = None

if (V5_DATA_DIR / "full_paths.csv").exists():
    full_paths = pd.read_csv(V5_DATA_DIR / "full_paths.csv")
    print(f"full_paths.csv: {len(full_paths)} rows")
else:
    print("\nfull_paths.csv: NOT FOUND")
    full_paths = None

# 4. SCALE DATA
print("\n\n" + "=" * 100)
print("4. SCALE DATA (PSYCHOMETRIC MEASURES)")
print("=" * 100)

# Check for demographics.json
if (SCALES_DIR / "demographics.json").exists():
    with open(SCALES_DIR / "demographics.json") as f:
        demographics = json.load(f)
    print(f"\ndemographics.json: {len(demographics)} participants")
    print(f"  Participant IDs: {', '.join(sorted(demographics.keys()))}")
else:
    print("\ndemographics.json: NOT FOUND")
    demographics = {}

# Check for individual scale files
scale_files = {
    "PDI": SCALES_DIR / "pdi_scores.csv",
    "SPQ": SCALES_DIR / "spq_scores.csv",
    "CAPS": SCALES_DIR / "caps_scores.csv",
}

scale_data = {}
for scale_name, scale_path in scale_files.items():
    if scale_path.exists():
        df = pd.read_csv(scale_path)
        scale_data[scale_name] = df
        print(f"\n{scale_name}: {len(df)} participants")
        if "participant_id" in df.columns:
            print(
                f"  Participant IDs: {', '.join(sorted([str(p) for p in df['participant_id'].unique()]))}"
            )
    else:
        print(f"\n{scale_name}: NOT FOUND")

# 5. CROSS-REFERENCE: Which participants have what data?
print("\n\n" + "=" * 100)
print("5. CROSS-REFERENCE: PARTICIPANT DATA COMPLETENESS")
print("=" * 100)

# Collect all unique participant IDs
all_participants = set()

# From valid CSVs
if len(valid_data) > 0:
    all_participants.update([d["participant_id"] for d in valid_data])

# From trial_metadata
if trial_metadata is not None and "participant_id" in trial_metadata.columns:
    all_participants.update([str(p) for p in trial_metadata["participant_id"].unique()])

# From scales
for scale_name, df in scale_data.items():
    if "participant_id" in df.columns:
        all_participants.update([str(p) for p in df["participant_id"].unique()])

all_participants = sorted(list(all_participants))

print(f"\nTotal unique participants across all data sources: {len(all_participants)}\n")

# Create comprehensive table
print(
    f"{'Participant ID':<30} {'CSV':<6} {'V5':<6} {'PDI':<6} {'SPQ':<6} {'CAPS':<6} {'Demo':<6}"
)
print("-" * 100)

for pid in all_participants:
    has_csv = "YES" if any(d["participant_id"] == pid for d in valid_data) else "NO"
    has_v5 = (
        "YES"
        if trial_metadata is not None
        and pid in [str(p) for p in trial_metadata["participant_id"].unique()]
        else "NO"
    )
    has_pdi = (
        "YES"
        if "PDI" in scale_data
        and pid in [str(p) for p in scale_data["PDI"]["participant_id"].unique()]
        else "NO"
    )
    has_spq = (
        "YES"
        if "SPQ" in scale_data
        and pid in [str(p) for p in scale_data["SPQ"]["participant_id"].unique()]
        else "NO"
    )
    has_caps = (
        "YES"
        if "CAPS" in scale_data
        and pid in [str(p) for p in scale_data["CAPS"]["participant_id"].unique()]
        else "NO"
    )
    has_demo = "YES" if pid in demographics else "NO"

    print(
        f"{pid:<30} {has_csv:<6} {has_v5:<6} {has_pdi:<6} {has_spq:<6} {has_caps:<6} {has_demo:<6}"
    )

# 6. SUMMARY STATISTICS
print("\n\n" + "=" * 100)
print("6. SUMMARY STATISTICS")
print("=" * 100)

participants_with_complete_data = []
participants_with_v5_and_scales = []

for pid in all_participants:
    has_csv = any(d["participant_id"] == pid for d in valid_data)
    has_v5 = trial_metadata is not None and pid in [
        str(p) for p in trial_metadata["participant_id"].unique()
    ]
    has_pdi = "PDI" in scale_data and pid in [
        str(p) for p in scale_data["PDI"]["participant_id"].unique()
    ]
    has_spq = "SPQ" in scale_data and pid in [
        str(p) for p in scale_data["SPQ"]["participant_id"].unique()
    ]

    if has_csv and has_v5 and has_pdi and has_spq:
        participants_with_complete_data.append(pid)

    if has_v5 and (has_pdi or has_spq):
        participants_with_v5_and_scales.append(pid)

print(
    f"\nParticipants with COMPLETE data (CSV + V5 + PDI + SPQ): {len(participants_with_complete_data)}"
)
if participants_with_complete_data:
    print(f"  IDs: {', '.join(participants_with_complete_data)}")

print(
    f"\nParticipants with V5 + at least one scale: {len(participants_with_v5_and_scales)}"
)
if participants_with_v5_and_scales:
    print(f"  IDs: {', '.join(participants_with_v5_and_scales)}")

print(
    f"\nParticipants with valid CSV only (no V5 data): {len([p for p in all_participants if any(d['participant_id'] == p for d in valid_data) and not (trial_metadata is not None and p in [str(x) for x in trial_metadata['participant_id'].unique()])])}"
)

print(
    f"\nParticipants with V5 data only (no valid CSV): {len([p for p in all_participants if (trial_metadata is not None and p in [str(x) for x in trial_metadata['participant_id'].unique()]) and not any(d['participant_id'] == p for d in valid_data)])}"
)

# Save comprehensive report
print("\n\n" + "=" * 100)
print("7. SAVING DETAILED REPORTS")
print("=" * 100)

output_dir = PROJECT_ROOT / "scripts" / "analysis"

# Save valid data details
if len(valid_data) > 0:
    valid_df = pd.DataFrame(valid_data)
    output_file = output_dir / "data_extraction_valid_participants.csv"
    valid_df.to_csv(output_file, index=False)
    print(f"\nValid participants details: {output_file}")

# Save cross-reference table
cross_ref = []
for pid in all_participants:
    has_csv = any(d["participant_id"] == pid for d in valid_data)
    has_v5 = trial_metadata is not None and pid in [
        str(p) for p in trial_metadata["participant_id"].unique()
    ]
    has_pdi = "PDI" in scale_data and pid in [
        str(p) for p in scale_data["PDI"]["participant_id"].unique()
    ]
    has_spq = "SPQ" in scale_data and pid in [
        str(p) for p in scale_data["SPQ"]["participant_id"].unique()
    ]
    has_caps = "CAPS" in scale_data and pid in [
        str(p) for p in scale_data["CAPS"]["participant_id"].unique()
    ]
    has_demo = pid in demographics

    cross_ref.append(
        {
            "participant_id": pid,
            "has_csv": has_csv,
            "has_v5": has_v5,
            "has_pdi": has_pdi,
            "has_spq": has_spq,
            "has_caps": has_caps,
            "has_demographics": has_demo,
            "is_complete": has_csv and has_v5 and has_pdi and has_spq,
        }
    )

cross_ref_df = pd.DataFrame(cross_ref)
output_file = output_dir / "data_extraction_cross_reference.csv"
cross_ref_df.to_csv(output_file, index=False)
print(f"Cross-reference table: {output_file}")

# Save problematic files list
problematic = []
for item in missing_example_started + missing_end_started + empty_files + other_errors:
    problematic.append(item)

if problematic:
    prob_df = pd.DataFrame(problematic)
    output_file = output_dir / "data_extraction_problematic_files.csv"
    prob_df.to_csv(output_file, index=False)
    print(f"Problematic files list: {output_file}")

print("\n" + "=" * 100)
print("REPORT COMPLETE")
print("=" * 100)
