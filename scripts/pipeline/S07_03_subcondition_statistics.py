"""Subcondition statistical analysis: scale group comparisons at each manipulation level.

Runs Welch's t-tests (2-group) or ANOVA with post-hoc tests (k=3 HQ variant)
across all subconditions and behavioral metrics.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


from statistical_tests import (
    aggregate_to_participant_means,
    run_hq_comparisons_by_level,
)

from analysis_config import AnalysisConfig
from analysis_utils import (
    get_v5_metric_config,
)

log.info("SUBCONDITION STATISTICAL ANALYSIS - V5 (All HQ Variants)")

# Load configuration
config = AnalysisConfig()

V5_DATA_DIR = PROJECT_ROOT / "data/human_v5"
df = pd.read_csv(V5_DATA_DIR / "human_data_filtered.csv")
log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# HQ variants to analyze (binary HQ removed, only k=3 exploratory remains)
HQ_VARIANTS = [
    {"name": "HQ-K3", "col": "HQ_k3", "n_groups": 3},
]

# Print HQ group distributions
log.info("HQ Group Distributions:")
for hq in HQ_VARIANTS:
    if hq["col"] in df.columns:
        log.info(f"{hq['name']}: {df[hq['col']].value_counts().to_dict()}")

# Output directory for figures
OUTPUT_DIR = PROJECT_ROOT / "figures/v5/by_subcondition"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Output directory for data CSVs
DATA_OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"
DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Subconditions to analyze (single only - combined not analyzable)
SUBCONDITIONS = ["overlap", "egress", "temporal", "mass", "size"]

# Metrics to analyze
METRIC_NAMES = [
    "error_raw",
    "error_zscore",
    "error_normalized",
    "abs_error",
    "confidence",
    "reaction_time",
    "reaction_time_zscore",
]

# Compute z-scored reaction time if needed
# NOTE: Use reaction_time (physics prediction time: start click -> catch click)
# NOT slider.rt (confidence rating time: how long to move the slider)
if "reaction_time_zscore" not in df.columns:
    rt_col = "reaction_time" if "reaction_time" in df.columns else "slider.rt"
    df["reaction_time_zscore"] = df.groupby("participant")[rt_col].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )


def run_anova_by_level(
    df,
    metric_col,
    subcond_col,
    group_col,
    participant_col="participant",
    correction="fdr_bh",
):
    """
    Run one-way ANOVA comparing 3+ HQ groups at each subcondition level.

    Returns DataFrame with ANOVA results at each level.
    """
    # Aggregate to participant means
    agg_df = aggregate_to_participant_means(
        df, metric_col, subcond_col, group_col, participant_col
    )
    metric_mean_col = "mean_" + metric_col

    if group_col not in agg_df.columns:
        return pd.DataFrame()

    groups = sorted(agg_df[group_col].dropna().unique())
    levels = sorted(agg_df[subcond_col].dropna().unique())

    if len(groups) < 3:
        return pd.DataFrame()

    results = []

    for level in levels:
        level_data = agg_df[agg_df[subcond_col] == level]

        # Get data for each group
        group_data = []
        group_means = {}
        group_ns = {}
        for g in groups:
            g_data = (
                level_data[level_data[group_col] == g][metric_mean_col].dropna().values
            )
            if len(g_data) >= 2:
                group_data.append(g_data)
                group_means[g] = np.mean(g_data)
                group_ns[g] = len(g_data)

        if len(group_data) >= 3:
            # Run one-way ANOVA
            F_stat, p_val = stats.f_oneway(*group_data)

            # Compute eta-squared
            all_data = np.concatenate(group_data)
            grand_mean = np.mean(all_data)
            ss_between = sum(
                len(gd) * (np.mean(gd) - grand_mean) ** 2 for gd in group_data
            )
            ss_total = sum((x - grand_mean) ** 2 for x in all_data)
            eta_sq = ss_between / ss_total if ss_total > 0 else 0

            results.append(
                {
                    "level": level,
                    "groups": ", ".join(groups),
                    "F": F_stat,
                    "p_raw": p_val,
                    "eta_squared": eta_sq,
                    "n_total": sum(group_ns.values()),
                    **{f"mean_{g}": group_means.get(g, np.nan) for g in groups},
                    **{f"n_{g}": group_ns.get(g, 0) for g in groups},
                }
            )

    if len(results) == 0:
        return pd.DataFrame()

    results_df = pd.DataFrame(results)

    # Apply FDR correction
    if correction == "fdr_bh" and len(results_df) > 1:
        from statsmodels.stats.multitest import multipletests

        _, p_corrected, _, _ = multipletests(results_df["p_raw"], method="fdr_bh")
        results_df["p_corrected"] = p_corrected
    else:
        results_df["p_corrected"] = results_df["p_raw"]

    results_df["sig_marker"] = results_df["p_corrected"].apply(
        config.get_significance_marker
    )
    results_df["significant"] = results_df["p_corrected"] < config.ALPHA

    return results_df


all_hq_results = []

log.info("Running HQ comparisons at each subcondition level...")

for subcond in SUBCONDITIONS:
    log.info(f"{subcond.upper()}")

    # Filter to this subcondition (plus no_manipulation catch trials)
    df_sub = df[
        (df["subcondition"] == subcond)
        | ((df["subcondition"] == "no_manipulation") & (df[subcond] == 0))
    ].copy()

    if len(df_sub) == 0:
        log.info("[SKIP] No data")
        continue

    log.info(
        f"N trials: {len(df_sub)}, N participants: {df_sub['participant'].nunique()}"
    )
    log.info(f"Levels: {sorted(df_sub[subcond].unique())}")

    for metric_name in METRIC_NAMES:
        metric_config = get_v5_metric_config(metric_name)
        metric_col = metric_config["column"]

        if metric_col not in df_sub.columns:
            continue

        df_metric = df_sub[df_sub[metric_col].notna()].copy()
        if len(df_metric) < 10:
            continue

        # Run for each HQ variant
        for hq_var in HQ_VARIANTS:
            hq_name = hq_var["name"]
            hq_col = hq_var["col"]
            n_groups = hq_var["n_groups"]

            if hq_col not in df_metric.columns or df_metric[hq_col].isna().all():
                continue

            df_hq = df_metric[df_metric[hq_col].notna()].copy()

            if n_groups == 2:
                # Use t-test for 2 groups
                hq_results = run_hq_comparisons_by_level(
                    df=df_hq,
                    metric_col=metric_col,
                    subcond_col=subcond,
                    group_col=hq_col,
                    participant_col="participant",
                    correction="fdr_bh",
                    config=config,
                )
            else:
                # Use ANOVA for 3+ groups
                hq_results = run_anova_by_level(
                    df=df_hq,
                    metric_col=metric_col,
                    subcond_col=subcond,
                    group_col=hq_col,
                    participant_col="participant",
                    correction="fdr_bh",
                )

            if hq_results is not None and len(hq_results) > 0:
                hq_results = hq_results.copy()
                hq_results["subcondition"] = subcond
                hq_results["metric"] = metric_name
                hq_results["hq_variant"] = hq_name
                hq_results["hq_col"] = hq_col
                hq_results["n_hq_groups"] = n_groups
                all_hq_results.append(hq_results)

                # Report significant findings
                sig = hq_results[hq_results["significant"] == True]
                if len(sig) > 0:
                    for _, row in sig.iterrows():
                        if n_groups == 2:
                            log.info(
                                f"{hq_name} | {metric_name} @ {subcond}={row['level']}: t={row['t']:.2f}, p={row['p_corrected']:.4f}{row['sig_marker']}, d={row['cohens_d']:.2f}"
                            )
                        else:
                            log.info(
                                f"{hq_name} | {metric_name} @ {subcond}={row['level']}: F={row['F']:.2f}, p={row['p_corrected']:.4f}{row['sig_marker']}, eta2={row['eta_squared']:.3f}"
                            )


log.info("Saving results...")

if all_hq_results:
    hq_df = pd.concat(all_hq_results, ignore_index=True)
    hq_path = DATA_OUTPUT_DIR / "hq_comparisons_by_level.csv"
    hq_df.to_csv(hq_path, index=False)
    log.info("Saved: %s", hq_path)
    log.info(f"{len(hq_df)} rows (subcondition × metric × level × HQ variant)")

    # Summary by HQ variant
    log.info("SIGNIFICANT FINDINGS BY HQ VARIANT:")

    for hq_var in HQ_VARIANTS:
        hq_name = hq_var["name"]
        hq_subset = hq_df[hq_df["hq_variant"] == hq_name]
        sig_subset = hq_subset[hq_subset["significant"] == True]

        # Filter out artifact results (zero variance)
        if "t" in sig_subset.columns:
            # For t-tests, check if variance is essentially 0
            real_sig = sig_subset[
                (sig_subset.get("var1", 1) > 1e-10)
                | (sig_subset.get("var2", 1) > 1e-10)
            ]
        else:
            real_sig = sig_subset

        log.info(f"{hq_name}: {len(real_sig)} significant comparisons")
        if len(real_sig) > 0:
            for _, row in real_sig.iterrows():
                if "t" in row and pd.notna(row["t"]):
                    log.info(
                        f"- {row['subcondition']} @ {row['level']} ({row['metric']}): t={row['t']:.2f}, p={row['p_corrected']:.4f}{row['sig_marker']}"
                    )
                elif "F" in row and pd.notna(row["F"]):
                    log.info(
                        f"- {row['subcondition']} @ {row['level']} ({row['metric']}): F={row['F']:.2f}, p={row['p_corrected']:.4f}{row['sig_marker']}"
                    )

log.info("STATISTICAL ANALYSIS COMPLETE!")
