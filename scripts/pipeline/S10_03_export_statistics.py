"""Export key statistics for the methods/results document.

Single source of truth for document tables: trajectory categories, sublevel
regressions, and sample descriptives.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DATA_FILE = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
HQ_FILE = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "document_statistics"
)


def load_data():
    """Load and prepare data with HQ scores."""
    df = pd.read_csv(DATA_FILE)
    df["participant"] = df["participant"].astype(str)

    df_hq = pd.read_csv(HQ_FILE)
    df_hq["participant"] = df_hq["participant"].astype(str)

    if "HQ_composite" not in df.columns:
        df = df.merge(
            df_hq[["participant", "HQ_composite"]], on="participant", how="left"
        )

    return df, df_hq


def compute_regression(x, y):
    """Compute Pearson correlation and return stats dict."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean, y_clean = x[mask], y[mask]

    if len(x_clean) < 3:
        return {"r": np.nan, "p": np.nan, "n": len(x_clean), "sig": ""}

    r, p = stats.pearsonr(x_clean, y_clean)
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))

    return {"r": r, "p": p, "n": len(x_clean), "sig": sig}


def export_trajectory_category_stats(df):
    """Export trajectory category HQ regression statistics (pure egress + pooled)."""
    if "trajectory_category" not in df.columns:
        log.warning("trajectory_category not found")
        return

    # PURE EGRESS ANALYSIS
    df_egress = df[df["subcondition"] == "egress"].copy()
    df_egress["egress_magnitude"] = df_egress["egress"].abs()

    results_pure_overall = []
    results_pure_by_mag = []

    # Pure egress: overall by category
    for cat in ["Perpendicular", "Concordant", "Opposing"]:
        df_cat = df_egress[df_egress["trajectory_category"] == cat]
        result = _compute_category_stats(df_cat, cat, "pure_egress")
        results_pure_overall.append(result)

    # Pure egress: by magnitude and category
    for mag in [4.5, 7.5, 15.0]:
        for cat in ["Perpendicular", "Concordant", "Opposing"]:
            df_sub = df_egress[
                (df_egress["trajectory_category"] == cat)
                & (df_egress["egress_magnitude"] == mag)
            ]
            result = _compute_category_stats(df_sub, cat, "pure_egress")
            result["magnitude"] = mag
            results_pure_by_mag.append(result)

    # POOLED 15° ANALYSIS (PURE + CROSSOVER)
    df_pooled_15 = df[
        ((df["subcondition"] == "egress") & (df["egress"].abs() == 15.0))
        | ((df["subcondition"] == "egress+overlap") & (df["egress"].abs() == 15.0))
        | ((df["subcondition"] == "egress+temporal") & (df["egress"].abs() == 15.0))
    ].copy()

    results_pooled_15 = []
    for cat in ["Perpendicular", "Concordant", "Opposing"]:
        df_cat = df_pooled_15[df_pooled_15["trajectory_category"] == cat]
        result = _compute_category_stats(df_cat, cat, "pooled_15")
        result["magnitude"] = 15.0
        results_pooled_15.append(result)

    # Save all results
    df_pure_overall = pd.DataFrame(results_pure_overall)
    df_pure_by_mag = pd.DataFrame(results_pure_by_mag)
    df_pooled_15_df = pd.DataFrame(results_pooled_15)

    df_pure_overall.to_csv(
        OUTPUT_DIR / "trajectory_category_pure_overall.csv", index=False
    )
    df_pure_by_mag.to_csv(
        OUTPUT_DIR / "trajectory_category_pure_by_magnitude.csv", index=False
    )
    df_pooled_15_df.to_csv(
        OUTPUT_DIR / "trajectory_category_pooled_15.csv", index=False
    )

    log.info("Saved trajectory category statistics")
    log.info(f"Pure overall: {OUTPUT_DIR / 'trajectory_category_pure_overall.csv'}")
    log.info(
        f"Pure by magnitude: {OUTPUT_DIR / 'trajectory_category_pure_by_magnitude.csv'}"
    )
    log.info(f"Pooled 15°: {OUTPUT_DIR / 'trajectory_category_pooled_15.csv'}")

    return df_pure_overall, df_pure_by_mag, df_pooled_15_df


def _compute_category_stats(df_cat, category, analysis_type):
    """Helper to compute category statistics."""
    if len(df_cat) == 0:
        return {
            "analysis_type": analysis_type,
            "category": category,
            "r": np.nan,
            "p": np.nan,
            "n": 0,
            "sig": "",
            "n_trials": 0,
            "n_participants": 0,
            "trials_per_participant_mean": 0,
            "trials_per_participant_min": 0,
            "trials_per_participant_max": 0,
        }

    # Aggregate to participant level
    agg = (
        df_cat.groupby("participant")
        .agg({"error_raw_directional": "mean", "HQ_composite": "first"})
        .reset_index()
        .dropna()
    )

    trials_per_p = df_cat.groupby("participant").size()

    reg = compute_regression(
        agg["HQ_composite"].values, agg["error_raw_directional"].values
    )

    return {
        "analysis_type": analysis_type,
        "category": category,
        **reg,
        "n_trials": len(df_cat),
        "n_participants": len(trials_per_p),
        "trials_per_participant_mean": trials_per_p.mean(),
        "trials_per_participant_min": trials_per_p.min()
        if len(trials_per_p) > 0
        else 0,
        "trials_per_participant_max": trials_per_p.max()
        if len(trials_per_p) > 0
        else 0,
    }


def export_sublevel_regression_stats(df):
    """Export sublevel regression statistics for all conditions (error + confidence combined)."""
    results = []

    # Configuration for each subcondition
    configs = {
        "egress": {
            "level_col": "egress",
            "levels": [-15, -7.5, -4.5, 4.5, 7.5, 15],
            "error_metric": "error_raw_directional",
            "error_label": "Directional Error",
        },
        "temporal": {
            "level_col": "temporal",
            "levels": [1, 2, 3, 4, 5],
            "error_metric": "abs_error_raw_directional",
            "error_label": "Absolute Error",
        },
        "overlap": {
            "level_col": "overlap",
            "levels": [0.75, 0.90, 1.10, 1.25],
            "error_metric": "abs_error_raw_directional",
            "error_label": "Absolute Error",
        },
    }

    for subcond, cfg in configs.items():
        df_sub = df[df["subcondition"] == subcond].copy()

        if len(df_sub) == 0:
            continue

        for level in cfg["levels"]:
            df_level = df_sub[df_sub[cfg["level_col"]] == level]

            if len(df_level) == 0:
                continue

            # Aggregate to participant level
            agg = (
                df_level.groupby("participant")
                .agg(
                    {
                        cfg["error_metric"]: "mean",
                        "slider.response": "mean",
                        "HQ_composite": "first",
                    }
                )
                .reset_index()
                .dropna()
            )

            # Error regression
            reg_error = compute_regression(
                agg["HQ_composite"].values, agg[cfg["error_metric"]].values
            )

            # Confidence regression
            reg_conf = compute_regression(
                agg["HQ_composite"].values, agg["slider.response"].values
            )

            results.append(
                {
                    "subcondition": subcond,
                    "level": level,
                    "error_metric": cfg["error_label"],
                    "error_r": reg_error["r"],
                    "error_p": reg_error["p"],
                    "error_n": reg_error["n"],
                    "error_sig": reg_error["sig"],
                    "conf_r": reg_conf["r"],
                    "conf_p": reg_conf["p"],
                    "conf_n": reg_conf["n"],
                    "conf_sig": reg_conf["sig"],
                }
            )

    # Save combined table
    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_DIR / "sublevel_regressions.csv", index=False)

    log.info("Saved sublevel regression statistics (error + confidence combined)")
    log.info(f"{OUTPUT_DIR / 'sublevel_regressions.csv'}")

    return df_results


def export_sample_descriptives(df, df_hq):
    """Export sample descriptive statistics."""
    n_participants = df["participant"].nunique()
    n_trials = len(df)

    # Trials by subcondition
    trials_by_subcond = df["subcondition"].value_counts().to_dict()

    # HQ descriptives
    hq_stats = df_hq["HQ_composite"].describe()

    results = {
        "n_participants": n_participants,
        "n_trials": n_trials,
        "hq_mean": hq_stats["mean"],
        "hq_std": hq_stats["std"],
        "hq_min": hq_stats["min"],
        "hq_max": hq_stats["max"],
        **{f"trials_{k}": v for k, v in trials_by_subcond.items()},
    }

    df_desc = pd.DataFrame([results])
    df_desc.to_csv(OUTPUT_DIR / "sample_descriptives.csv", index=False)

    log.info(f"Saved sample descriptives to {OUTPUT_DIR / 'sample_descriptives.csv'}")

    return df_desc


def main():
    log.info("EXPORT DOCUMENT STATISTICS")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading data...")
    df, df_hq = load_data()
    log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

    # Export statistics
    log.info("Exporting trajectory category statistics...")
    export_trajectory_category_stats(df)

    log.info("Exporting sublevel regression statistics...")
    export_sublevel_regression_stats(df)

    log.info("Exporting sample descriptives...")
    export_sample_descriptives(df, df_hq)

    log.info("EXPORT COMPLETE")
    log.info("Output directory: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
