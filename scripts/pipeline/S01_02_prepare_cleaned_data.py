"""Prepare cleaned analysis-ready dataset from raw data.

Merges physics values from batch_data.npy, computes error metrics and z-scores,
derives subcondition labels, and adds trajectory categories and HQ scores.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, DATA_DIR

from log import get_logger

log = get_logger(__name__)

import argparse
import ast
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


TASK_DIR = PROJECT_ROOT / "data" / "task_v5"
HQ_FILE = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"


# STEP 1: Load Raw Data


def load_raw_data(data_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """Load human_data_raw.csv."""
    log.info("STEP 1: LOADING RAW DATA")

    raw_path = data_dir / "human_data_raw.csv"
    df = pd.read_csv(raw_path)

    log.info("Loaded: %s", raw_path)
    log.info(f"Trials: {len(df)}")
    log.info(f"Participants: {df['participant'].nunique()}")
    log.info(f"Columns: {len(df.columns)}")

    return df


# STEP 2: Create Physics Lookup from batch_data


def create_physics_lookup(task_dir: Path, verbose: bool = True) -> pd.DataFrame:
    """
    Create path_number -> physics lookup from batch_data.npy and experiment_design.xlsx.

    This is the correct way to get physics values - by path_number, not by row index.
    """
    log.info("STEP 2: CREATING PHYSICS LOOKUP")

    # Load batch_data
    batch_data_path = task_dir / "batch_data.npy"
    batch_data = np.load(batch_data_path, allow_pickle=True)
    log.info(f"Loaded batch_data: {len(batch_data)} paths")

    # Create path_number -> run_index mapping
    path_to_run_index = {}
    for path_num in range(len(batch_data)):
        path = batch_data[path_num]
        run_idx = path.get("run_index")
        if run_idx is not None:
            path_to_run_index[path_num] = run_idx

    # Load experiment design
    design_path = task_dir / "experiment_design.xlsx"
    if design_path.exists():
        design = pd.read_excel(design_path)
    else:
        design_path = task_dir / "experiment_design.csv"
        design = pd.read_csv(design_path, encoding="latin-1")

    log.info(f"Loaded experiment_design: {len(design)} rows")

    # Create physics lookup
    physics_lookup = []
    for path_num, run_idx in path_to_run_index.items():
        row = design[design["run_index"] == run_idx]
        if len(row) > 0:
            row = row.iloc[0]
            physics_lookup.append(
                {
                    "path_number": path_num,
                    "run_index": run_idx,
                    "egress": row["egress"],
                    "overlap": row["overlap"],
                    "temporal": row["temporal"],
                    "mass": row["mass"],
                    "size": row["size"],
                    "condition_group": row["condition_group"],
                    "michotte_angle": row.get("michotte_angle"),
                    "block_type": row.get("block_type"),
                    "occlusion_type": row.get("occlusion_type"),
                    "fixed_speed_factor": row.get("fixed_speed_factor", 1.0),
                }
            )

    df_physics = pd.DataFrame(physics_lookup)
    log.info(f"Created physics lookup: {len(df_physics)} paths")

    return df_physics, batch_data


def extract_endpoints(batch_data, verbose: bool = True) -> pd.DataFrame:
    """
    Extract B (violating) and D (aligned) catch positions from batch_data.
    """
    log.info("Extracting physics endpoints...")

    endpoints = []
    for path_num in range(len(batch_data)):
        path = batch_data[path_num]
        B_catch_pos = path.get("B_catch_pos")
        D_catch_pos = path.get("D_catch_pos")

        endpoints.append(
            {
                "path_number": path_num,
                "B_catch_x": B_catch_pos[0] if B_catch_pos is not None else None,
                "B_catch_y": B_catch_pos[1] if B_catch_pos is not None else None,
                "D_catch_x": D_catch_pos[0] if D_catch_pos is not None else None,
                "D_catch_y": D_catch_pos[1] if D_catch_pos is not None else None,
            }
        )

    df_endpoints = pd.DataFrame(endpoints)
    log.info(f"Extracted endpoints for {len(df_endpoints)} paths")

    return df_endpoints


# STEP 3: Merge Physics and Compute Error Metrics


def merge_physics_and_endpoints(
    df: pd.DataFrame,
    df_physics: pd.DataFrame,
    df_endpoints: pd.DataFrame,
    verbose: bool = True,
) -> pd.DataFrame:
    """Merge physics values and endpoints into trial data."""
    log.info("STEP 3: MERGING PHYSICS VALUES")

    # Merge physics
    df = df.merge(df_physics, on="path_number", how="left")
    n_matched = df["condition_group"].notna().sum()
    log.info(
        f"Physics merge: {n_matched}/{len(df)} trials matched ({100 * n_matched / len(df):.1f}%)"
    )

    # Merge endpoints
    df = df.merge(df_endpoints, on="path_number", how="left")
    log.info("Endpoints merged")

    return df


def parse_final_mouse_x(mouse_x_str):
    """Extract final x position from mouse trajectory string."""
    try:
        if pd.isna(mouse_x_str):
            return np.nan
        trajectory = ast.literal_eval(mouse_x_str)
        if trajectory and len(trajectory) > 0:
            return trajectory[-1]
        return np.nan
    except:
        return np.nan


def compute_error_metrics(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Compute error metrics:
    - response_x: Final mouse x position
    - error_raw_directional: response_x - B_catch_x (positive = toward physics)
    - error_raw_directional_zscore: Z-scored within participant
    - abs_error_raw_directional: Absolute error
    """
    log.info("Computing error metrics...")

    # Parse mouse.x to get final response position
    if "mouse.x" in df.columns:
        df["response_x"] = df["mouse.x"].apply(parse_final_mouse_x)
        n_parsed = df["response_x"].notna().sum()
        log.info(
            f"Parsed mouse trajectories: {n_parsed}/{len(df)} ({100 * n_parsed / len(df):.1f}%)"
        )

    # Compute directional error
    if "response_x" in df.columns and "B_catch_x" in df.columns:
        df["error_raw_directional"] = df["response_x"] - df["B_catch_x"]

        # Z-score within participant
        df["error_raw_directional_zscore"] = df.groupby("participant")[
            "error_raw_directional"
        ].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)

        # Absolute error
        df["abs_error_raw_directional"] = df["error_raw_directional"].abs()

        # Z-score absolute error
        df["abs_error_raw_directional_zscore"] = df.groupby("participant")[
            "abs_error_raw_directional"
        ].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)

        log.info(
            f"Error range: [{df['error_raw_directional'].min():.4f}, {df['error_raw_directional'].max():.4f}]"
        )

    return df


# STEP 4: Derive Subcondition and Classifications


def derive_subcondition(row) -> str:
    """
    Derive subcondition label from condition_group and manipulation values.

    Priority:
    1. condition_group-based labels for combined/special conditions
    2. Manipulation-based labels for single conditions
    """
    cg = row.get("condition_group", "")

    # Handle combined conditions first (from condition_group)
    if cg == "overlap_x_egress":
        return "egress+overlap"
    elif cg == "temporal_x_egress":
        return "egress+temporal"
    elif cg == "size_x_mass":
        if row["mass"] == 1.0 and row["size"] == 1.0:
            return "no_manipulation"
        return "mass+size"
    elif cg == "size_x_mass_slow":
        if row["mass"] == 1.0 and row["size"] == 1.0:
            return "no_manipulation"
        return "mass+size_slow"
    elif cg == "control_natural_physics_start":
        return "control_start"
    elif cg == "control_natural_physics_end":
        return "control_end"
    elif cg == "egress_only_slow":
        if row["egress"] == 0:
            return "no_manipulation"
        return "egress_slow"

    # Handle single manipulation conditions
    if row["overlap"] != 1.0:
        return "overlap"
    elif row["egress"] != 0:
        return "egress"
    elif row["temporal"] != 0:
        return "temporal"
    elif row["mass"] != 1.0:
        return "mass"
    elif row["size"] != 1.0:
        return "size"
    else:
        return "no_manipulation"


def classify_is_deviating(row) -> bool:
    """
    Classify if trial has deviating endpoints.

    is_deviating = True when physics-aligned (D) and physics-violating (B)
    endpoints differ. This occurs for egress, mass, or size manipulations.
    """
    egress = row.get("egress", 0)
    mass = row.get("mass", 1.0)
    size = row.get("size", 1.0)

    return (egress != 0) or (mass != 1.0) or (size != 1.0)


def classify_trajectory_category(michotte_angle, egress) -> str:
    """
    Classify egress trials into trajectory categories.

    Categories:
    - 'Opposing': Egress pushes against initial horizontal bias
    - 'Concordant': Egress pushes with initial horizontal bias
    - 'Perpendicular': Launch was exactly perpendicular (90 deg)
    - 'No Egress': egress = 0
    """
    if pd.isna(michotte_angle) or pd.isna(egress):
        return np.nan

    if egress == 0:
        return "No Egress"

    if michotte_angle == 90.0 or michotte_angle == -90.0:
        return "Perpendicular"

    # Sign matching: same sign = Concordant, opposite = Opposing
    if michotte_angle > 0:
        return "Concordant" if egress > 0 else "Opposing"
    else:
        return "Concordant" if egress < 0 else "Opposing"


def add_derived_columns(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Add subcondition, is_deviating, and trajectory_category columns."""
    log.info("STEP 4: ADDING DERIVED COLUMNS")

    # Subcondition
    df["subcondition"] = df.apply(derive_subcondition, axis=1)
    log.info("Added: subcondition")
    log.info("Distribution:")
    for sub, count in df["subcondition"].value_counts().items():
        log.info("%s: %s", sub, count)

    # is_deviating
    df["is_deviating"] = df.apply(classify_is_deviating, axis=1)
    n_dev = df["is_deviating"].sum()
    log.info("Added: is_deviating")
    log.info(f"Deviating: {n_dev} ({100 * n_dev / len(df):.1f}%)")

    # Trajectory category
    if "michotte_angle" in df.columns:
        df["trajectory_category"] = df.apply(
            lambda row: classify_trajectory_category(
                row["michotte_angle"], row["egress"]
            ),
            axis=1,
        )
        df["abs_egress"] = df["egress"].abs()
        log.info("Added: trajectory_category, abs_egress")

    return df


# STEP 5: Merge HQ Scores


def merge_hq_scores(
    df: pd.DataFrame, hq_path: Path, verbose: bool = True
) -> pd.DataFrame:
    """Merge HQ composite scores and cluster labels."""
    log.info("STEP 5: MERGING HQ SCORES")

    if not hq_path.exists():
        log.info("HQ file not found: %s", hq_path)
        log.info("Skipping HQ merge")
        return df

    df_hq = pd.read_csv(hq_path)
    log.info(f"Loaded HQ scores: {len(df_hq)} participants")

    # Select HQ columns to merge
    hq_cols = [
        "participant",
        "cluster_k3_label",
        "HQ_composite",
        "PDI_Endorsement",
        "PDI_Distress",
        "PDI_Preoccupation",
        "PDI_Conviction",
        "CAPS_Endorsement",
        "CAPS_Distress",
        "CAPS_Frequency",
        "CAPS_Intensity",
        "SPQ_CognitivePerceptual",
        "SPQ_Interpersonal",
        "SPQ_Disorganized",
    ]

    hq_cols = [c for c in hq_cols if c in df_hq.columns]

    # Remove existing HQ columns to avoid conflicts
    existing_hq = [c for c in hq_cols if c in df.columns and c != "participant"]
    if existing_hq:
        df = df.drop(columns=existing_hq)

    df = df.merge(df_hq[hq_cols], on="participant", how="left")

    n_matched = df["HQ_composite"].notna().sum() if "HQ_composite" in df.columns else 0
    log.info(f"Merged {len(hq_cols) - 1} HQ columns")
    log.info(f"Trials with HQ: {n_matched} ({100 * n_matched / len(df):.1f}%)")

    return df


# STEP 6: Extract Reaction Time


def extract_reaction_time(row):
    """
    Extract reaction_time from mouse data.

    reaction_time = time from first click (start physics) to last click (catch prediction)
    """
    try:
        mouse_time = ast.literal_eval(row["mouse.time"])
        mouse_left = ast.literal_eval(row["mouse.leftButton"])

        click_times = []
        for i in range(1, len(mouse_left)):
            if mouse_left[i] == 1 and mouse_left[i - 1] == 0:
                click_times.append(mouse_time[i])

        if len(click_times) >= 2:
            return click_times[-1] - click_times[0]
        return np.nan
    except:
        return np.nan


def add_reaction_time(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Add reaction_time column."""
    log.info("STEP 6: COMPUTING REACTION TIME")

    if "mouse.time" in df.columns and "mouse.leftButton" in df.columns:
        df["reaction_time"] = df.apply(extract_reaction_time, axis=1)
        valid = df["reaction_time"].notna().sum()
        log.info(
            f"Extracted reaction_time: {valid}/{len(df)} ({100 * valid / len(df):.1f}%)"
        )
        log.info(
            f"Mean: {df['reaction_time'].mean():.2f}s, SD: {df['reaction_time'].std():.2f}s"
        )

        # Z-score within participant
        df["reaction_time_zscore"] = df.groupby("participant")[
            "reaction_time"
        ].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)

    return df


def main(
    data_dir: Path = DATA_DIR,
    task_dir: Path = TASK_DIR,
    hq_path: Path = HQ_FILE,
    dry_run: bool = False,
    verbose: bool = True,
):
    """
    Main data preparation pipeline.
    """
    log.info("V5 PIPELINE: PREPARE CLEANED DATA")
    log.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("Data dir: %s", data_dir)
    log.info("Task dir: %s", task_dir)
    log.info(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")

    # Step 1: Load raw data
    df = load_raw_data(data_dir, verbose)

    # Step 2: Create physics lookup
    df_physics, batch_data = create_physics_lookup(task_dir, verbose)
    df_endpoints = extract_endpoints(batch_data, verbose)

    # Step 3: Merge physics and compute error
    df = merge_physics_and_endpoints(df, df_physics, df_endpoints, verbose)
    df = compute_error_metrics(df, verbose)

    # Step 4: Derive columns
    df = add_derived_columns(df, verbose)

    # Step 5: Merge HQ scores
    df = merge_hq_scores(df, hq_path, verbose)

    # Step 6: Add reaction time
    df = add_reaction_time(df, verbose)

    # Summary
    log.info("PREPARATION SUMMARY")
    log.info(f"Participants: {df['participant'].nunique()}")
    log.info(f"Trials: {len(df)}")
    log.info(f"Columns: {len(df.columns)}")

    key_cols = [
        "egress",
        "overlap",
        "temporal",
        "mass",
        "size",
        "error_raw_directional",
        "subcondition",
        "is_deviating",
        "HQ_composite",
        "reaction_time",
    ]
    log.info("Key columns present:")
    for col in key_cols:
        present = col in df.columns
        log.info(f"{col}: {'Yes' if present else 'No'}")

    # Save
    if dry_run:
        log.info("DRY RUN - No files saved")
    else:
        log.info("SAVING FILES")

        output_path = data_dir / "human_data_cleaned.csv"
        df.to_csv(output_path, index=False)
        log.info(
            f"Saved: {output_path.name} ({len(df)} trials, {len(df.columns)} columns)"
        )

    log.info("DATA PREPARATION COMPLETE")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare cleaned data with physics alignment and derived columns",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Standard preparation
    python 02_prepare_cleaned_data.py

    # Preview without saving
    python 02_prepare_cleaned_data.py --dry-run
        """,
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )

    args = parser.parse_args()
    main(dry_run=args.dry_run)
