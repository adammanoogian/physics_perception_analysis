"""Apply participant- and trial-level quality filters to produce the filtered dataset.

Filters on frame rate, level-specific error SD thresholds, and RT outliers.
Reads human_data_cleaned.csv, writes human_data_filtered.csv for all downstream scripts.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, DATA_DIR

from log import get_logger

log = get_logger(__name__)

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


FIGURES_DIR = PROJECT_ROOT / "figures" / "v5" / "quality_control"

# Default thresholds
DEFAULT_THRESHOLD = 2.5  # Error outlier SD threshold
DEFAULT_RT_THRESHOLD = 3.0  # RT outlier SD threshold
DEFAULT_MIN_FRAMERATE = 30  # Minimum frameRate (Hz)

# Column configuration
ERROR_COL = "error_raw_directional"
RT_COL = "reaction_time"
PARTICIPANT_COL = "participant"
SUBCONDITION_COL = "subcondition"

# Subconditions pooled together for egress-based filtering
EGRESS_POOLED_SUBCONDITIONS = ["egress", "egress+overlap", "egress+temporal"]

# Sublevel column mapping for non-pooled subconditions
SUBLEVEL_COLUMNS = {
    "egress_slow": "egress",
    "overlap": "overlap",
    "temporal": "temporal",
    "mass+size": "mass",
    "mass+size_slow": "mass",
    "no_manipulation": None,
    "control_start": None,
    "control_end": None,
}


# STEP 1: Compute Participant Quality Metrics


def compute_participant_metrics(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Compute participant-level quality metrics.

    Metrics:
    - mean_error, std_error, median_error
    - mean_abs_error, std_abs_error, median_abs_error
    - mean_confidence, std_confidence
    - mean_rt, std_rt, median_rt
    - n_trials
    """
    log.info("STEP 1: COMPUTING PARTICIPANT QUALITY METRICS")

    agg_dict = {}

    # Error metrics
    if ERROR_COL in df.columns:
        agg_dict[ERROR_COL] = ["mean", "std", "median"]

    abs_error_col = f"abs_{ERROR_COL}"
    if abs_error_col in df.columns:
        agg_dict[abs_error_col] = ["mean", "std", "median"]

    # Confidence
    if "slider.response" in df.columns:
        agg_dict["slider.response"] = ["mean", "std"]

    # RT
    if RT_COL in df.columns:
        agg_dict[RT_COL] = ["mean", "std", "median"]

    # Trial count
    agg_dict["path_number"] = "count"

    participant_stats = df.groupby(PARTICIPANT_COL).agg(agg_dict).reset_index()

    # Flatten column names
    new_cols = [PARTICIPANT_COL]
    for col in participant_stats.columns[1:]:
        if isinstance(col, tuple):
            new_cols.append(f"{col[0]}_{col[1]}")
        else:
            new_cols.append(col)
    participant_stats.columns = new_cols

    # Rename for clarity
    rename_map = {
        f"{ERROR_COL}_mean": "mean_error",
        f"{ERROR_COL}_std": "std_error",
        f"{ERROR_COL}_median": "median_error",
        f"{abs_error_col}_mean": "mean_abs_error",
        f"{abs_error_col}_std": "std_abs_error",
        f"{abs_error_col}_median": "median_abs_error",
        "slider.response_mean": "mean_confidence",
        "slider.response_std": "std_confidence",
        f"{RT_COL}_mean": "mean_rt",
        f"{RT_COL}_std": "std_rt",
        f"{RT_COL}_median": "median_rt",
        "path_number_count": "n_trials",
    }
    participant_stats.rename(
        columns={k: v for k, v in rename_map.items() if k in participant_stats.columns},
        inplace=True,
    )

    log.info(f"Computed metrics for {len(participant_stats)} participants")
    if "mean_abs_error" in participant_stats.columns:
        log.info(
            f"Mean abs error range: {participant_stats['mean_abs_error'].min():.4f} - {participant_stats['mean_abs_error'].max():.4f}"
        )

    return participant_stats


def flag_quality_outliers(
    participant_stats: pd.DataFrame, verbose: bool = True
) -> pd.DataFrame:
    """
    Flag participants using multiple QC methods.

    Methods
    -------
    1. Absolute threshold on mean abs error
    2. MAD-based statistical outliers
    3. Percentile-based (top 10% worst)

    Recommendation: Exclude if flagged by >= 2 methods.
    """
    log.info("Flagging quality outliers...")

    if "mean_abs_error" not in participant_stats.columns:
        log.info("No mean_abs_error column - skipping participant QC flags")
        return participant_stats

    # Method 1: Absolute threshold
    ABSOLUTE_THRESHOLD = 0.5
    participant_stats["flag_absolute"] = (
        participant_stats["mean_abs_error"] > ABSOLUTE_THRESHOLD
    )

    # Method 2: MAD-based
    median_val = participant_stats["mean_abs_error"].median()
    mad = np.median(np.abs(participant_stats["mean_abs_error"] - median_val))
    MAD_THRESHOLD = 3.0
    participant_stats["flag_mad"] = participant_stats["mean_abs_error"] > (
        median_val + MAD_THRESHOLD * mad
    )

    # Method 3: Percentile
    PERCENTILE_THRESHOLD = 90
    percentile_cutoff = np.percentile(
        participant_stats["mean_abs_error"], PERCENTILE_THRESHOLD
    )
    participant_stats["flag_percentile"] = (
        participant_stats["mean_abs_error"] > percentile_cutoff
    )

    # Combined flags
    participant_stats["flagged_any"] = (
        participant_stats["flag_absolute"]
        | participant_stats["flag_mad"]
        | participant_stats["flag_percentile"]
    )

    participant_stats["recommended_exclude"] = (
        participant_stats["flag_absolute"].astype(int)
        + participant_stats["flag_mad"].astype(int)
        + participant_stats["flag_percentile"].astype(int)
    ) >= 2

    log.info(
        f"Flagged by absolute (>{ABSOLUTE_THRESHOLD}): {participant_stats['flag_absolute'].sum()}"
    )
    log.info(
        f"Flagged by MAD (>{MAD_THRESHOLD} MADs): {participant_stats['flag_mad'].sum()}"
    )
    log.info(
        f"Flagged by percentile (>{PERCENTILE_THRESHOLD}th): {participant_stats['flag_percentile'].sum()}"
    )
    log.info(
        f"Recommended exclude (>=2 methods): {participant_stats['recommended_exclude'].sum()}"
    )

    return participant_stats


# STEP 2: FrameRate Filtering


def filter_by_framerate(
    df: pd.DataFrame, min_framerate: float, verbose: bool = True
) -> tuple:
    """
    Exclude participants with low frameRate (choppy displays).

    Returns
    -------
    tuple: (filtered_df, excluded_participants, n_trials_excluded)
    """
    log.info("STEP 2: FRAMERATE FILTERING")
    log.info("Minimum frameRate: %s Hz", min_framerate)

    if min_framerate <= 0:
        log.info("FrameRate filtering DISABLED")
        return df, [], 0

    # Check for frameRate data
    framerate_file = DATA_DIR / "participant_framerate_timing.csv"
    if not framerate_file.exists():
        if "frameRate" in df.columns:
            # Use frameRate from trial data
            participant_fr = (
                df.groupby(PARTICIPANT_COL)["frameRate"].first().reset_index()
            )
        else:
            log.info("No frameRate data available - skipping")
            return df, [], 0
    else:
        participant_fr = pd.read_csv(framerate_file)
        participant_fr[PARTICIPANT_COL] = participant_fr[PARTICIPANT_COL].astype(str)

    df[PARTICIPANT_COL] = df[PARTICIPANT_COL].astype(str)

    # Find low frameRate participants
    low_fr = participant_fr[participant_fr["frameRate"] <= min_framerate][
        PARTICIPANT_COL
    ].tolist()
    excluded = [p for p in low_fr if p in df[PARTICIPANT_COL].unique()]

    if excluded:
        log.info(
            f"Excluding {len(excluded)} participants with frameRate <= {min_framerate} Hz:"
        )
        for p in excluded:
            fr_val = participant_fr[participant_fr[PARTICIPANT_COL] == p][
                "frameRate"
            ].iloc[0]
            n_trials = len(df[df[PARTICIPANT_COL] == p])
            log.info(f"{p}: {fr_val:.1f} Hz, {n_trials} trials")

        n_before = len(df)
        df_filtered = df[~df[PARTICIPANT_COL].isin(excluded)].copy()
        n_excluded = n_before - len(df_filtered)
    else:
        log.info("No participants excluded")
        df_filtered = df.copy()
        n_excluded = 0

    log.info(
        f"After filtering: {df_filtered[PARTICIPANT_COL].nunique()} participants, {len(df_filtered)} trials"
    )

    return df_filtered, excluded, n_excluded


# STEP 3: Error Outlier Filtering (Level-Specific)


def filter_error_outliers_level_specific(
    df: pd.DataFrame, threshold: float = 2.5, verbose: bool = True
) -> tuple:
    """
    Remove trial-level error outliers using level-specific SD thresholds.

    For egress-containing subconditions, trials are pooled together before
    filtering by egress level to provide larger sample sizes.

    Returns
    -------
    tuple: (filtered_df, n_excluded, exclusion_details)
    """
    log.info("STEP 3: ERROR OUTLIER FILTERING (LEVEL-SPECIFIC)")
    log.info("Threshold: %s SD", threshold)

    if ERROR_COL not in df.columns:
        log.info("Column %s not found - skipping", ERROR_COL)
        return df, 0, {}

    exclusion_details = {}
    all_indices_to_keep = []
    processed_subconds = set()

    # Part 1: Filter pooled egress subconditions
    egress_pooled_df = df[df[SUBCONDITION_COL].isin(EGRESS_POOLED_SUBCONDITIONS)]

    if len(egress_pooled_df) > 0:
        egress_exclusions = {sc: 0 for sc in EGRESS_POOLED_SUBCONDITIONS}
        egress_totals = {
            sc: len(df[df[SUBCONDITION_COL] == sc])
            for sc in EGRESS_POOLED_SUBCONDITIONS
        }

        for level_val in egress_pooled_df["egress"].unique():
            level_df = egress_pooled_df[egress_pooled_df["egress"] == level_val]
            mean_val = level_df[ERROR_COL].mean()
            std_val = level_df[ERROR_COL].std()

            if std_val > 0:
                z_scores = (level_df[ERROR_COL] - mean_val) / std_val
                keep_mask = z_scores.abs() <= threshold
                indices_keep = level_df[keep_mask].index.tolist()
                indices_exclude = level_df[~keep_mask].index.tolist()

                for idx in indices_exclude:
                    orig_sc = df.loc[idx, SUBCONDITION_COL]
                    egress_exclusions[orig_sc] += 1
            else:
                indices_keep = level_df.index.tolist()

            all_indices_to_keep.extend(indices_keep)

        for sc in EGRESS_POOLED_SUBCONDITIONS:
            total = egress_totals[sc]
            excluded = egress_exclusions[sc]
            exclusion_details[sc] = {
                "total": total,
                "excluded": excluded,
                "pct_excluded": 100 * excluded / total if total > 0 else 0,
            }
            processed_subconds.add(sc)

    # Part 2: Filter remaining subconditions
    for subcond in df[SUBCONDITION_COL].unique():
        if subcond in processed_subconds:
            continue

        subcond_df = df[df[SUBCONDITION_COL] == subcond]
        sublevel_col = SUBLEVEL_COLUMNS.get(subcond)
        subcond_excluded = 0
        subcond_total = len(subcond_df)

        if sublevel_col is None:
            # No sublevel - filter as one group
            mean_val = subcond_df[ERROR_COL].mean()
            std_val = subcond_df[ERROR_COL].std()

            if std_val > 0:
                z_scores = (subcond_df[ERROR_COL] - mean_val) / std_val
                keep_mask = z_scores.abs() <= threshold
                indices_keep = subcond_df[keep_mask].index.tolist()
                subcond_excluded = len(subcond_df) - len(indices_keep)
            else:
                indices_keep = subcond_df.index.tolist()

            all_indices_to_keep.extend(indices_keep)
        else:
            # Level-specific filtering
            for level_val in subcond_df[sublevel_col].unique():
                level_df = subcond_df[subcond_df[sublevel_col] == level_val]
                mean_val = level_df[ERROR_COL].mean()
                std_val = level_df[ERROR_COL].std()

                if std_val > 0:
                    z_scores = (level_df[ERROR_COL] - mean_val) / std_val
                    keep_mask = z_scores.abs() <= threshold
                    indices_keep = level_df[keep_mask].index.tolist()
                    n_excluded = len(level_df) - len(indices_keep)
                else:
                    indices_keep = level_df.index.tolist()
                    n_excluded = 0

                all_indices_to_keep.extend(indices_keep)
                subcond_excluded += n_excluded

        exclusion_details[subcond] = {
            "total": subcond_total,
            "excluded": subcond_excluded,
            "pct_excluded": 100 * subcond_excluded / subcond_total
            if subcond_total > 0
            else 0,
        }

    df_filtered = df.loc[all_indices_to_keep].copy()
    n_total_excluded = len(df) - len(df_filtered)

    log.info(
        f"Trials excluded: {n_total_excluded} ({100 * n_total_excluded / len(df):.1f}%)"
    )
    log.info("By subcondition:")
    for sc, details in sorted(exclusion_details.items()):
        if details["excluded"] > 0:
            log.info(
                f"{sc}: {details['excluded']} / {details['total']} ({details['pct_excluded']:.1f}%)"
            )

    return df_filtered, n_total_excluded, exclusion_details


# STEP 4: RT Outlier Filtering (Level-Specific)


def filter_rt_outliers_level_specific(
    df: pd.DataFrame, threshold: float = 3.0, verbose: bool = True
) -> tuple:
    """
    Remove trial-level RT outliers using level-specific SD thresholds.

    Returns
    -------
    tuple: (filtered_df, n_excluded, exclusion_details)
    """
    log.info("STEP 4: RT OUTLIER FILTERING (LEVEL-SPECIFIC)")
    log.info("Threshold: %s SD", threshold)

    if threshold <= 0:
        log.info("RT filtering DISABLED")
        return df, 0, {}

    if RT_COL not in df.columns:
        log.info("Column %s not found - skipping", RT_COL)
        return df, 0, {}

    # Filter to valid RT
    df_valid = df[df[RT_COL].notna()].copy()
    exclusion_details = {}
    all_indices_to_keep = []
    processed_subconds = set()

    # Part 1: Pooled egress
    egress_pooled = df_valid[
        df_valid[SUBCONDITION_COL].isin(EGRESS_POOLED_SUBCONDITIONS)
    ]

    if len(egress_pooled) > 0:
        egress_exclusions = {sc: 0 for sc in EGRESS_POOLED_SUBCONDITIONS}
        egress_totals = {
            sc: len(df_valid[df_valid[SUBCONDITION_COL] == sc])
            for sc in EGRESS_POOLED_SUBCONDITIONS
        }

        for level_val in egress_pooled["egress"].unique():
            level_df = egress_pooled[egress_pooled["egress"] == level_val]
            mean_rt = level_df[RT_COL].mean()
            std_rt = level_df[RT_COL].std()

            if std_rt > 0:
                z_scores = (level_df[RT_COL] - mean_rt) / std_rt
                keep_mask = z_scores.abs() <= threshold
                indices_keep = level_df[keep_mask].index.tolist()
                indices_exclude = level_df[~keep_mask].index.tolist()

                for idx in indices_exclude:
                    orig_sc = df_valid.loc[idx, SUBCONDITION_COL]
                    egress_exclusions[orig_sc] += 1
            else:
                indices_keep = level_df.index.tolist()

            all_indices_to_keep.extend(indices_keep)

        for sc in EGRESS_POOLED_SUBCONDITIONS:
            total = egress_totals[sc]
            excluded = egress_exclusions[sc]
            exclusion_details[sc] = {
                "total": total,
                "excluded": excluded,
                "pct_excluded": 100 * excluded / total if total > 0 else 0,
            }
            processed_subconds.add(sc)

    # Part 2: Other subconditions
    for subcond in df_valid[SUBCONDITION_COL].unique():
        if subcond in processed_subconds:
            continue

        subcond_df = df_valid[df_valid[SUBCONDITION_COL] == subcond]
        sublevel_col = SUBLEVEL_COLUMNS.get(subcond)
        subcond_excluded = 0
        subcond_total = len(subcond_df)

        if sublevel_col is None:
            mean_rt = subcond_df[RT_COL].mean()
            std_rt = subcond_df[RT_COL].std()

            if std_rt > 0:
                z_scores = (subcond_df[RT_COL] - mean_rt) / std_rt
                keep_mask = z_scores.abs() <= threshold
                indices_keep = subcond_df[keep_mask].index.tolist()
                subcond_excluded = len(subcond_df) - len(indices_keep)
            else:
                indices_keep = subcond_df.index.tolist()

            all_indices_to_keep.extend(indices_keep)
        else:
            for level_val in subcond_df[sublevel_col].unique():
                level_df = subcond_df[subcond_df[sublevel_col] == level_val]
                mean_rt = level_df[RT_COL].mean()
                std_rt = level_df[RT_COL].std()

                if std_rt > 0:
                    z_scores = (level_df[RT_COL] - mean_rt) / std_rt
                    keep_mask = z_scores.abs() <= threshold
                    indices_keep = level_df[keep_mask].index.tolist()
                    n_excluded = len(level_df) - len(indices_keep)
                else:
                    indices_keep = level_df.index.tolist()
                    n_excluded = 0

                all_indices_to_keep.extend(indices_keep)
                subcond_excluded += n_excluded

        exclusion_details[subcond] = {
            "total": subcond_total,
            "excluded": subcond_excluded,
            "pct_excluded": 100 * subcond_excluded / subcond_total
            if subcond_total > 0
            else 0,
        }

    df_filtered = df_valid.loc[all_indices_to_keep].copy()
    n_total_excluded = len(df_valid) - len(df_filtered)

    log.info(
        f"Trials excluded: {n_total_excluded} ({100 * n_total_excluded / len(df_valid):.1f}%)"
    )
    log.info("By subcondition (showing exclusions > 0):")
    for sc, details in sorted(exclusion_details.items()):
        if details["excluded"] > 0:
            log.info(
                f"{sc}: {details['excluded']} / {details['total']} ({details['pct_excluded']:.1f}%)"
            )

    return df_filtered, n_total_excluded, exclusion_details


def main(
    threshold: float = DEFAULT_THRESHOLD,
    rt_threshold: float = DEFAULT_RT_THRESHOLD,
    min_framerate: float = DEFAULT_MIN_FRAMERATE,
    dry_run: bool = False,
    verbose: bool = True,
):
    """
    Main quality filtering pipeline.
    """
    log.info("V5 PIPELINE: APPLY QUALITY FILTERS")
    log.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("Error threshold: %s SD", threshold)
    log.info("RT threshold: %s SD", rt_threshold)
    log.info("Min frameRate: %s Hz", min_framerate)
    log.info(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")

    data_file = DATA_DIR / "human_data_cleaned.csv"
    output_file = DATA_DIR / "human_data_filtered.csv"
    log_file = DATA_DIR / "quality_filter_log.csv"

    log.info("Loading: %s", data_file)
    df = pd.read_csv(data_file)
    n_initial_trials = len(df)
    n_initial_participants = df[PARTICIPANT_COL].nunique()
    initial_sd = df[ERROR_COL].std() if ERROR_COL in df.columns else np.nan

    log.info(
        "Initial: %s participants, %s trials", n_initial_participants, n_initial_trials
    )

    # Step 1: Compute participant metrics
    participant_stats = compute_participant_metrics(df, verbose)
    participant_stats = flag_quality_outliers(participant_stats, verbose)

    # Step 2: FrameRate filtering
    df_step2, excluded_participants, n_fr_excluded = filter_by_framerate(
        df, min_framerate, verbose
    )

    # Step 3: Error outlier filtering
    df_step3, n_error_excluded, error_details = filter_error_outliers_level_specific(
        df_step2, threshold, verbose
    )

    # Step 4: RT outlier filtering
    df_step4, n_rt_excluded, rt_details = filter_rt_outliers_level_specific(
        df_step3, rt_threshold, verbose
    )

    # Summary
    n_final_trials = len(df_step4)
    n_final_participants = df_step4[PARTICIPANT_COL].nunique()
    final_sd = df_step4[ERROR_COL].std() if ERROR_COL in df_step4.columns else np.nan

    log.info("FILTERING SUMMARY")
    log.info(
        f"Initial: {n_initial_participants} participants, {n_initial_trials} trials, SD={initial_sd:.4f}"
    )
    log.info(
        f"Final: {n_final_participants} participants, {n_final_trials} trials, SD={final_sd:.4f}"
    )
    log.info("Trials removed:")
    log.info("FrameRate filter: %s", n_fr_excluded)
    log.info("Error outliers: %s", n_error_excluded)
    log.info("RT outliers: %s", n_rt_excluded)
    log.info(
        f"Total: {n_initial_trials - n_final_trials} ({100 * (n_initial_trials - n_final_trials) / n_initial_trials:.1f}%)"
    )
    log.info(f"SD reduction: {100 * (1 - final_sd / initial_sd):.1f}%")

    # Save files
    if dry_run:
        log.info("DRY RUN - No files saved")
    else:
        log.info("SAVING FILES")

        # Save filtered data (separate file, never overwrites cleaned data)
        df_step4.to_csv(output_file, index=False)
        log.info(f"Filtered data: {output_file.name}")

        # Save participant metrics
        data_output_dir = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"
        data_output_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = data_output_dir / "participant_quality_metrics.csv"
        participant_stats.to_csv(metrics_file, index=False)
        log.info("Participant metrics: %s", metrics_file)

        # Save exclusion log
        log_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error_threshold_sd": threshold,
            "rt_threshold_sd": rt_threshold,
            "min_framerate_hz": min_framerate,
            "initial_participants": n_initial_participants,
            "initial_trials": n_initial_trials,
            "initial_sd": initial_sd,
            "participants_excluded_framerate": len(excluded_participants),
            "trials_excluded_framerate": n_fr_excluded,
            "trials_excluded_error": n_error_excluded,
            "trials_excluded_rt": n_rt_excluded,
            "final_participants": n_final_participants,
            "final_trials": n_final_trials,
            "final_sd": final_sd,
        }
        pd.DataFrame([log_data]).to_csv(log_file, index=False)
        log.info(f"Filter log: {log_file.name}")

    log.info("QUALITY FILTERING COMPLETE")

    return df_step4, participant_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Apply quality filters to human_data_cleaned.csv → human_data_filtered.csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Default filtering
    python 03_apply_quality_filters.py

    # Preview changes
    python 03_apply_quality_filters.py --dry-run

    # Custom thresholds
    python 03_apply_quality_filters.py --threshold 3.0 --rt-threshold 2.5

    # Disable RT filtering
    python 03_apply_quality_filters.py --rt-threshold 0
        """,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"SD threshold for error outliers (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--rt-threshold",
        type=float,
        default=DEFAULT_RT_THRESHOLD,
        help=f"SD threshold for RT outliers (default: {DEFAULT_RT_THRESHOLD})",
    )
    parser.add_argument(
        "--min-framerate",
        type=float,
        default=DEFAULT_MIN_FRAMERATE,
        help=f"Minimum frameRate in Hz (default: {DEFAULT_MIN_FRAMERATE})",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )

    args = parser.parse_args()
    main(
        threshold=args.threshold,
        rt_threshold=args.rt_threshold,
        min_framerate=args.min_framerate,
        dry_run=args.dry_run,
    )
