"""
Simple Data Extraction Report for Task V5
Focuses on what we actually have in the raw CSV data
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA_DIR = Path(r"C:\Users\aman0087\Documents\Github\physics_v4\data")
V5_DATA_DIR = PROJECT_ROOT / "data" / "task_v5"

print("=" * 100)
print("DATA EXTRACTION REPORT - TASK V5")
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
no_data = []
other_errors = []

required_cols = ["example.started", "end.started"]

for csv_file in csv_files:
    participant_id = csv_file.stem.split("_")[0]

    try:
        df = pd.read_csv(csv_file)

        # Check for empty files
        if len(df.columns) == 0 or len(df) == 0:
            no_data.append(
                {
                    "file": csv_file.name,
                    "participant_id": participant_id,
                    "issue": "Empty file",
                }
            )
            continue

        # Check for required columns
        if "example.started" not in df.columns:
            missing_example_started.append(
                {
                    "file": csv_file.name,
                    "participant_id": participant_id,
                    "issue": "Never started experiment",
                }
            )
            continue

        if "end.started" not in df.columns:
            missing_end_started.append(
                {
                    "file": csv_file.name,
                    "participant_id": participant_id,
                    "issue": "Did not finish (no end screen)",
                }
            )
            continue

        # Get timing and trial info
        example_start = df["example.started"].dropna()
        end_started = df["end.started"].dropna()

        if len(example_start) == 0 or len(end_started) == 0:
            other_errors.append(
                {
                    "file": csv_file.name,
                    "participant_id": participant_id,
                    "issue": "Has columns but no timing data",
                }
            )
            continue

        # Valid data!
        physics_duration = end_started.iloc[0] - example_start.iloc[0]
        num_trials = (
            len(df[df["trial.started"].notna()]) if "trial.started" in df.columns else 0
        )

        # Check for scale data in this file
        # Note: SPQ is labeled as "spu_bru" and CAPS is labeled as "cape" in the data
        has_pdi = any("pdi" in col.lower() for col in df.columns)
        has_spq = any("spu_bru" in col.lower() for col in df.columns)
        has_caps = any("cape" in col.lower() for col in df.columns)

        valid_data.append(
            {
                "file": csv_file.name,
                "participant_id": participant_id,
                "physics_duration_min": physics_duration / 60,
                "num_trials": num_trials,
                "has_pdi": has_pdi,
                "has_spq": has_spq,
                "has_caps": has_caps,
                "num_rows": len(df),
                "num_cols": len(df.columns),
            }
        )

    except Exception as e:
        other_errors.append(
            {"file": csv_file.name, "participant_id": participant_id, "issue": str(e)}
        )

print(f"VALID DATA (complete timing data): {len(valid_data)}")
print(f"MISSING 'example.started' (never started): {len(missing_example_started)}")
print(f"MISSING 'end.started' (didn't finish): {len(missing_end_started)}")
print(f"NO DATA (empty files): {len(no_data)}")
print(f"OTHER ERRORS: {len(other_errors)}")
print()

# 2. VALID PARTICIPANTS BREAKDOWN
print("\n" + "=" * 100)
print("2. VALID PARTICIPANTS - DETAILED BREAKDOWN")
print("=" * 100)

if len(valid_data) > 0:
    valid_df = pd.DataFrame(valid_data)
    valid_df = valid_df.sort_values("physics_duration_min")

    # Check which participants have scale data
    with_scales = valid_df[
        (valid_df["has_pdi"]) | (valid_df["has_spq"]) | (valid_df["has_caps"])
    ]
    without_scales = valid_df[
        ~((valid_df["has_pdi"]) | (valid_df["has_spq"]) | (valid_df["has_caps"]))
    ]

    print(f"\nParticipants WITH scale data embedded in CSV: {len(with_scales)}")
    print(f"Participants WITHOUT scale data in CSV: {len(without_scales)}")

    print(
        f"\n{'Participant ID':<30} {'File':<55} {'Dur(min)':>8} {'Trials':>7} {'PDI':>4} {'SPQ':>4} {'CAPS':>5}"
    )
    print("-" * 100)
    for _, row in valid_df.iterrows():
        pdi = "YES" if row["has_pdi"] else "NO"
        spq = "YES" if row["has_spq"] else "NO"
        caps = "YES" if row["has_caps"] else "NO"

        # Truncate filename if too long
        fname = row["file"]
        if len(fname) > 54:
            fname = fname[:51] + "..."

        print(
            f"{row['participant_id']:<30} {fname:<55} {row['physics_duration_min']:>8.2f} {row['num_trials']:>7} {pdi:>4} {spq:>4} {caps:>5}"
        )

# 3. PROBLEMATIC FILES
print("\n\n" + "=" * 100)
print("3. PROBLEMATIC FILES")
print("=" * 100)

print(f"\n>>> NEVER STARTED EXPERIMENT (n={len(missing_example_started)})")
print("-" * 100)
if missing_example_started:
    print(f"{'Participant ID':<30} {'File':<60}")
    print("-" * 100)
    for item in missing_example_started:
        print(f"{item['participant_id']:<30} {item['file']:<60}")

print(f"\n\n>>> DIDN'T FINISH (n={len(missing_end_started)})")
print("-" * 100)
if missing_end_started:
    print(f"{'Participant ID':<30} {'File':<60}")
    print("-" * 100)
    for item in missing_end_started:
        print(f"{item['participant_id']:<30} {item['file']:<60}")

print(f"\n\n>>> NO DATA / EMPTY (n={len(no_data)})")
print("-" * 100)
if no_data:
    print(f"{'Participant ID':<30} {'File':<60}")
    print("-" * 100)
    for item in no_data:
        print(f"{item['participant_id']:<30} {item['file']:<60}")

print(f"\n\n>>> OTHER ERRORS (n={len(other_errors)})")
print("-" * 100)
if other_errors:
    print(f"{'Participant ID':<30} {'File':<50} {'Issue':<30}")
    print("-" * 100)
    for item in other_errors:
        issue = item["issue"]
        if len(issue) > 29:
            issue = issue[:26] + "..."
        fname = item["file"]
        if len(fname) > 49:
            fname = fname[:46] + "..."
        print(f"{item['participant_id']:<30} {fname:<50} {issue:<30}")

# 4. CHECK ACTUAL SCALE DATA IN ONE VALID FILE
print("\n\n" + "=" * 100)
print("4. SAMPLE SCALE DATA CHECK")
print("=" * 100)

if len(valid_data) > 0:
    # Pick a file to examine
    sample_file = RAW_DATA_DIR / valid_data[0]["file"]
    df = pd.read_csv(sample_file)

    print(f"\nSample file: {valid_data[0]['file']}")
    print(f"Participant: {valid_data[0]['participant_id']}")

    # Look for scale columns (using actual column names in data)
    pdi_cols = [col for col in df.columns if "pdi" in col.lower()]
    spq_cols = [col for col in df.columns if "spu_bru" in col.lower()]
    caps_cols = [col for col in df.columns if "cape" in col.lower()]

    print(f"\nPDI columns found: {len(pdi_cols)}")
    if pdi_cols:
        print(f"  Examples: {pdi_cols[:5]}")

    print(f"\nSPQ (spu_bru) columns found: {len(spq_cols)}")
    if spq_cols:
        print(f"  Examples: {spq_cols[:5]}")

    print(f"\nCAPS (cape) columns found: {len(caps_cols)}")
    if caps_cols:
        print(f"  Examples: {caps_cols[:5]}")

    # Check demographics columns
    demo_cols = [
        col
        for col in df.columns
        if "demographics" in col.lower()
        or "age" in col.lower()
        or "gender" in col.lower()
    ]
    print(f"\nDemographics columns found: {len(demo_cols)}")
    if demo_cols:
        print(f"  Examples: {demo_cols[:10]}")

# 5. V5 PROCESSED DATA
print("\n\n" + "=" * 100)
print("5. TASK V5 PROCESSED DATA")
print("=" * 100)

if (V5_DATA_DIR / "batch_data.npy").exists():
    batch_data = np.load(V5_DATA_DIR / "batch_data.npy", allow_pickle=True)
    print(f"\nbatch_data.npy: {len(batch_data)} trials")
    print(
        "  Note: This contains processed physics trial data only (no participant IDs)"
    )
else:
    print("\nbatch_data.npy: NOT FOUND")

if (V5_DATA_DIR / "trial_metadata.csv").exists():
    trial_metadata = pd.read_csv(V5_DATA_DIR / "trial_metadata.csv")
    print(f"\ntrial_metadata.csv: {len(trial_metadata)} trials")
    print(f"  Columns: {', '.join(trial_metadata.columns.tolist())}")
else:
    print("\ntrial_metadata.csv: NOT FOUND")

# 6. SUMMARY STATISTICS
print("\n\n" + "=" * 100)
print("6. SUMMARY")
print("=" * 100)

if len(valid_data) > 0:
    valid_df = pd.DataFrame(valid_data)

    print(f"\nTotal participants with usable data: {len(valid_df)}")
    print(
        f"  Mean task duration: {valid_df['physics_duration_min'].mean():.2f} minutes"
    )
    print(
        f"  Median task duration: {valid_df['physics_duration_min'].median():.2f} minutes"
    )
    print(
        f"  Range: {valid_df['physics_duration_min'].min():.2f} - {valid_df['physics_duration_min'].max():.2f} minutes"
    )

    # Task version breakdown (based on number of trials)
    v4_67trials = len(valid_df[valid_df["num_trials"] == 67])
    v4_81trials = len(valid_df[valid_df["num_trials"] == 81])

    print("\nTask version breakdown:")
    print(f"  67 trials (older version): {v4_67trials} participants")
    print(f"  81 trials (current v4/v5): {v4_81trials} participants")

    # Fast completers
    fast = valid_df[valid_df["physics_duration_min"] < 5]
    print("\nQuality flags:")
    print(f"  Extremely fast completions (< 5 min): {len(fast)} participants")
    if len(fast) > 0:
        print(f"    IDs: {', '.join(fast['participant_id'].tolist())}")

# Save detailed CSV files
print("\n\n" + "=" * 100)
print("7. SAVING REPORTS")
print("=" * 100)

output_dir = PROJECT_ROOT / "scripts" / "analysis"

if len(valid_data) > 0:
    valid_df = pd.DataFrame(valid_data)
    output_file = output_dir / "valid_participants_detailed.csv"
    valid_df.to_csv(output_file, index=False)
    print(f"\nValid participants: {output_file}")

# Save problematic files
problematic_data = []
for item in missing_example_started:
    problematic_data.append({**item, "category": "never_started"})
for item in missing_end_started:
    problematic_data.append({**item, "category": "didnt_finish"})
for item in no_data:
    problematic_data.append({**item, "category": "no_data"})
for item in other_errors:
    problematic_data.append({**item, "category": "error"})

if problematic_data:
    prob_df = pd.DataFrame(problematic_data)
    output_file = output_dir / "problematic_files.csv"
    prob_df.to_csv(output_file, index=False)
    print(f"Problematic files: {output_file}")

print("\n" + "=" * 100)
print("REPORT COMPLETE")
print("=" * 100)
