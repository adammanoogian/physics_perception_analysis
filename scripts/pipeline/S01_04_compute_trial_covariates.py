"""Compute trial-level covariates for use as nuisance regressors in Bayesian GLMMs.

Adds ball_B_speed, trial_number_z, lag1_error_z, and lag1_confidence_z columns
to human_data_filtered.csv for use with S06_01 --covariates.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, DATA_DIR

from log import get_logger

log = get_logger(__name__)

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BATCH_FILE = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"

COVARIATE_COLS = [
    "ball_B_speed",
    "ball_B_speed_z",
    "trial_number_z",
    "lag1_error_z",
    "lag1_confidence_z",
]


def compute_ball_B_speed(batch_file):
    """
    Compute average pre-catch velocity of ball B for each path_number.

    Uses 3 frames before the catch event to compute frame-to-frame speed,
    then averages them.

    Returns
    -------
    dict : {path_number: speed}
    """
    batch = np.load(batch_file, allow_pickle=True)
    speed_lookup = {}

    for path_num in range(len(batch)):
        path_dict = dict(batch[path_num])
        B_pos = path_dict.get("B_pos", [])
        B_col = path_dict.get("B_col", [])

        # Find catch frame index
        catch_idx = None
        for i, c in enumerate(B_col):
            if c == "catch":
                catch_idx = i
                break

        if catch_idx is None or len(B_pos) < 2:
            speed_lookup[path_num] = np.nan
            continue

        # Compute velocity from position deltas over 3 frames before catch
        speeds = []
        for f in range(max(1, catch_idx - 3), catch_idx):
            dx = B_pos[f][0] - B_pos[f - 1][0]
            dy = B_pos[f][1] - B_pos[f - 1][1]
            speeds.append(np.sqrt(dx**2 + dy**2))

        speed_lookup[path_num] = np.mean(speeds) if speeds else np.nan

    return speed_lookup


def zscore_within_participant(series, participant_col, df):
    """Z-score a series within each participant. Returns NaN if std == 0."""
    result = pd.Series(np.nan, index=df.index)
    for pid, group_idx in df.groupby(participant_col).groups.items():
        vals = series.loc[group_idx]
        std = vals.std()
        if std > 0:
            result.loc[group_idx] = (vals - vals.mean()) / std
        else:
            result.loc[group_idx] = 0.0
    return result


def main(dry_run=False):
    log.info("V5 PIPELINE: COMPUTE TRIAL-LEVEL COVARIATES")

    data_file = DATA_DIR / "human_data_filtered.csv"
    log.info("Loading: %s", data_file)
    df = pd.read_csv(data_file)
    log.info(f"Loaded: {df['participant'].nunique()} participants, {len(df)} trials")

    # Drop existing covariate columns for idempotency
    existing = [c for c in COVARIATE_COLS if c in df.columns]
    if existing:
        log.info("Dropping existing covariate columns: %s", existing)
        df = df.drop(columns=existing)

    # --- Ball B speed ---
    log.info("--- Ball B Speed ---")
    speed_lookup = compute_ball_B_speed(BATCH_FILE)
    n_paths = len(speed_lookup)
    n_nan = sum(1 for v in speed_lookup.values() if np.isnan(v))
    log.info("Computed speed for %s paths (%s with NaN)", n_paths, n_nan)

    df["ball_B_speed"] = df["path_number"].map(speed_lookup)
    mean_speed = df["ball_B_speed"].mean()
    std_speed = df["ball_B_speed"].std()
    if std_speed > 0:
        df["ball_B_speed_z"] = (df["ball_B_speed"] - mean_speed) / std_speed
    else:
        df["ball_B_speed_z"] = 0.0
    log.info(f"ball_B_speed: mean={mean_speed:.4f}, std={std_speed:.4f}")

    # --- Trial number (z-scored within participant) ---
    log.info("--- Trial Number ---")
    trial_col = "PhysicsBlock.thisTrialN"
    df["trial_number_z"] = zscore_within_participant(df[trial_col], "participant", df)
    log.info(
        f"trial_number_z: mean={df['trial_number_z'].mean():.4f}, std={df['trial_number_z'].std():.4f}"
    )

    # --- Lag columns ---
    log.info("--- Lag Columns ---")
    # Z-score error and confidence within participant first
    error_z = zscore_within_participant(df["error_raw_directional"], "participant", df)
    confidence_z = zscore_within_participant(df["slider.response"], "participant", df)

    # Sort by participant then trial number for correct lag computation
    df = df.sort_values(["participant", trial_col]).reset_index(drop=True)
    error_z = error_z.loc[df.index]  # Re-align after sort
    confidence_z = confidence_z.loc[df.index]

    # Recompute z-scores on sorted data
    error_z = zscore_within_participant(df["error_raw_directional"], "participant", df)
    confidence_z = zscore_within_participant(df["slider.response"], "participant", df)

    # Shift within participant
    df["lag1_error_z"] = error_z.groupby(df["participant"]).shift(1)
    df["lag1_confidence_z"] = confidence_z.groupby(df["participant"]).shift(1)

    n_lag_nan_error = df["lag1_error_z"].isna().sum()
    n_lag_nan_conf = df["lag1_confidence_z"].isna().sum()
    log.info(
        f"lag1_error_z: {n_lag_nan_error} NaN ({100 * n_lag_nan_error / len(df):.1f}%)"
    )
    log.info(
        f"lag1_confidence_z: {n_lag_nan_conf} NaN ({100 * n_lag_nan_conf / len(df):.1f}%)"
    )

    # --- Summary ---
    log.info("COVARIATE SUMMARY")
    for col in COVARIATE_COLS:
        n_nan = df[col].isna().sum()
        if n_nan < len(df):
            vals = df[col].dropna()
            log.info(
                f"{col:25s}: mean={vals.mean():+.4f}, std={vals.std():.4f}, NaN={n_nan} ({100 * n_nan / len(df):.1f}%)"
            )
        else:
            log.info(f"{col:25s}: ALL NaN")

    # --- Save ---
    if dry_run:
        log.info("[DRY RUN] No files saved.")
    else:
        df.to_csv(data_file, index=False)
        log.info(f"Saved: {data_file} ({len(df)} rows, {len(df.columns)} columns)")

    log.info("Done!")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute trial-level covariates for Bayesian GLMMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python S01_04_compute_trial_covariates.py              # Compute and save
    python S01_04_compute_trial_covariates.py --dry-run    # Preview without saving
        """,
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )
    args = parser.parse_args()
    main(dry_run=args.dry_run)
