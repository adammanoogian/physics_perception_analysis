"""Comprehensive statistical analysis: condition-effect ANOVAs and HQ x condition ANCOVAs.

Runs egress ANOVA and continuous HQ_composite ANCOVAs across all conditions,
producing summary tables in CSV and markdown format.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


from statistical_tests import get_significance_marker

from analysis_utils import get_v5_metric_config

log.info("COMPREHENSIVE STATISTICAL ANALYSIS - CORRECTED DATA")

DATA_FILE = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
STATS_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"
STATS_DIR.mkdir(parents=True, exist_ok=True)

log.info("Loading data...")
df = pd.read_csv(DATA_FILE)
log.info(f"Loaded {len(df)} trials from {df['participant'].nunique()} participants")

# Use standardized metric configs from analysis_utils.get_v5_metric_config()
# This ensures column names stay in sync with the rest of the pipeline


def get_metrics_to_test():
    """
    Build metrics list from get_v5_metric_config() for consistency.

    References
    ----------
    - analysis_utils.py: get_v5_metric_config() defines authoritative column mappings
    - CLAUDE.md: Documents the metric naming conventions
    """
    metrics = []

    # Error metrics from v5 config
    for metric_name in ["error_raw", "abs_error", "error_zscore"]:
        config = get_v5_metric_config(metric_name)
        metrics.append((config["column"], config["label"]))

    # Confidence - direct column reference (not in v5 metric config)
    metrics.append(("slider.response", "Confidence"))

    # Reaction time - use reaction_time (physics prediction time: start click -> catch click)
    # NOT slider.rt (confidence rating time: how long to move the slider)
    # NOT mouse.time (trajectory data as string array)
    metrics.append(("reaction_time", "Reaction Time (s)"))

    return metrics


all_results = {}

# Use dynamic metric configuration instead of hardcoded column names
metrics_to_test = get_metrics_to_test()

log.info("1. EGRESS EFFECT ANALYSIS")

# Test egress levels
egress_subset = df[df["subcondition"] == "egress"].copy()
egress_levels = sorted(egress_subset["egress"].dropna().unique())

log.info("Egress levels: %s", egress_levels)
log.info(f"Sample sizes: {egress_subset.groupby('egress').size().to_dict()}")

egress_results = {}

for metric, label in metrics_to_test:
    if metric not in egress_subset.columns:
        continue

    # One-way ANOVA
    groups = [
        egress_subset[egress_subset["egress"] == level][metric].dropna().values
        for level in egress_levels
    ]
    groups = [g for g in groups if len(g) > 0]

    if len(groups) < 2:
        continue

    F_stat, p_value = stats.f_oneway(*groups)

    # Effect size (eta-squared)
    grand_mean = egress_subset[metric].mean()
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_total = sum((x - grand_mean) ** 2 for g in groups for x in g)
    eta_squared = ss_between / ss_total if ss_total > 0 else 0

    sig_marker = get_significance_marker(p_value)

    egress_results[metric] = {
        "metric": label,
        "F_stat": F_stat,
        "p_value": p_value,
        "df_between": len(groups) - 1,
        "df_within": sum(len(g) for g in groups) - len(groups),
        "eta_squared": eta_squared,
        "sig_marker": sig_marker,
    }

    log.info("%s:", label)
    log.info(
        f"F({len(groups) - 1}, {sum(len(g) for g in groups) - len(groups)})={F_stat:.3f}, p={p_value:.4f} {sig_marker}, eta^2={eta_squared:.3f}"
    )

all_results["egress_anova"] = egress_results

# Continuous HQ × Level ANCOVAs for each condition
# Uses combined magnitude levels for egress (4.5°, 7.5°, 15°)

log.info("3. HQ × CONDITION ANCOVAs (Table 7)")

try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    # Load HQ scores
    hq_path = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
    df_hq = pd.read_csv(hq_path)
    df_with_hq = df.merge(
        df_hq[["participant", "HQ_composite"]],
        on="participant",
        how="left",
        suffixes=("", "_hq"),
    )

    table7_results = {}

    # ===== EGRESS (Combined Magnitude Levels) =====
    df_egress_ancova = df_with_hq[df_with_hq["subcondition"] == "egress"].copy()
    df_egress_ancova = df_egress_ancova.dropna(
        subset=["error_raw_directional", "HQ_composite", "egress"]
    )
    df_egress_ancova["magnitude"] = df_egress_ancova["egress"].abs()
    df_egress_ancova["magnitude_cat"] = df_egress_ancova["magnitude"].astype(str)

    model_egress = ols(
        "error_raw_directional ~ C(magnitude_cat) + HQ_composite + C(magnitude_cat):HQ_composite",
        data=df_egress_ancova,
    ).fit()
    anova_egress = sm.stats.anova_lm(model_egress, typ=2)

    ss_total_egress = anova_egress["sum_sq"].sum()
    residual_df_egress = int(anova_egress.loc["Residual", "df"])

    table7_results["egress"] = {
        "condition": "Egress",
        "metric": "Directional",
        "n_trials": len(df_egress_ancova),
        "level_effect": {
            "F": anova_egress.loc["C(magnitude_cat)", "F"],
            "df_num": int(anova_egress.loc["C(magnitude_cat)", "df"]),
            "df_den": residual_df_egress,
            "p": anova_egress.loc["C(magnitude_cat)", "PR(>F)"],
            "eta_sq": anova_egress.loc["C(magnitude_cat)", "sum_sq"] / ss_total_egress,
        },
        "hq_main": {
            "F": anova_egress.loc["HQ_composite", "F"],
            "df_num": int(anova_egress.loc["HQ_composite", "df"]),
            "df_den": residual_df_egress,
            "p": anova_egress.loc["HQ_composite", "PR(>F)"],
            "eta_sq": anova_egress.loc["HQ_composite", "sum_sq"] / ss_total_egress,
        },
        "interaction": {
            "F": anova_egress.loc["C(magnitude_cat):HQ_composite", "F"],
            "df_num": int(anova_egress.loc["C(magnitude_cat):HQ_composite", "df"]),
            "df_den": residual_df_egress,
            "p": anova_egress.loc["C(magnitude_cat):HQ_composite", "PR(>F)"],
            "eta_sq": anova_egress.loc["C(magnitude_cat):HQ_composite", "sum_sq"]
            / ss_total_egress,
        },
    }

    log.info("EGRESS (Combined Magnitudes: 4.5deg, 7.5deg, 15deg)")
    log.info(f"N trials: {len(df_egress_ancova)}")
    r = table7_results["egress"]
    log.info(
        f"Level Effect: F({r['level_effect']['df_num']}, {r['level_effect']['df_den']}) = {r['level_effect']['F']:.2f}, p = {r['level_effect']['p']:.4f}, eta^2 = {r['level_effect']['eta_sq']:.3f}"
    )
    log.info(
        f"HQ Main: F({r['hq_main']['df_num']}, {r['hq_main']['df_den']}) = {r['hq_main']['F']:.2f}, p = {r['hq_main']['p']:.4f}, eta^2 = {r['hq_main']['eta_sq']:.3f}"
    )
    log.info(
        f"Interaction: F({r['interaction']['df_num']}, {r['interaction']['df_den']}) = {r['interaction']['F']:.2f}, p = {r['interaction']['p']:.4f}, eta^2 = {r['interaction']['eta_sq']:.3f}"
    )

    df_temporal = df_with_hq[df_with_hq["subcondition"] == "temporal"].copy()
    df_temporal = df_temporal.dropna(
        subset=["abs_error_raw_directional", "HQ_composite", "temporal"]
    )
    df_temporal["temporal_cat"] = df_temporal["temporal"].astype(str)

    model_temporal = ols(
        "abs_error_raw_directional ~ C(temporal_cat) + HQ_composite + C(temporal_cat):HQ_composite",
        data=df_temporal,
    ).fit()
    anova_temporal = sm.stats.anova_lm(model_temporal, typ=2)

    ss_total_temporal = anova_temporal["sum_sq"].sum()
    residual_df_temporal = int(anova_temporal.loc["Residual", "df"])

    table7_results["temporal"] = {
        "condition": "Temporal",
        "metric": "Absolute",
        "n_trials": len(df_temporal),
        "level_effect": {
            "F": anova_temporal.loc["C(temporal_cat)", "F"],
            "df_num": int(anova_temporal.loc["C(temporal_cat)", "df"]),
            "df_den": residual_df_temporal,
            "p": anova_temporal.loc["C(temporal_cat)", "PR(>F)"],
            "eta_sq": anova_temporal.loc["C(temporal_cat)", "sum_sq"]
            / ss_total_temporal,
        },
        "hq_main": {
            "F": anova_temporal.loc["HQ_composite", "F"],
            "df_num": int(anova_temporal.loc["HQ_composite", "df"]),
            "df_den": residual_df_temporal,
            "p": anova_temporal.loc["HQ_composite", "PR(>F)"],
            "eta_sq": anova_temporal.loc["HQ_composite", "sum_sq"] / ss_total_temporal,
        },
        "interaction": {
            "F": anova_temporal.loc["C(temporal_cat):HQ_composite", "F"],
            "df_num": int(anova_temporal.loc["C(temporal_cat):HQ_composite", "df"]),
            "df_den": residual_df_temporal,
            "p": anova_temporal.loc["C(temporal_cat):HQ_composite", "PR(>F)"],
            "eta_sq": anova_temporal.loc["C(temporal_cat):HQ_composite", "sum_sq"]
            / ss_total_temporal,
        },
    }

    log.info("TEMPORAL")
    log.info(f"N trials: {len(df_temporal)}")
    r = table7_results["temporal"]
    log.info(
        f"Level Effect: F({r['level_effect']['df_num']}, {r['level_effect']['df_den']}) = {r['level_effect']['F']:.2f}, p = {r['level_effect']['p']:.4f}, eta^2 = {r['level_effect']['eta_sq']:.3f}"
    )
    log.info(
        f"HQ Main: F({r['hq_main']['df_num']}, {r['hq_main']['df_den']}) = {r['hq_main']['F']:.2f}, p = {r['hq_main']['p']:.4f}, eta^2 = {r['hq_main']['eta_sq']:.3f}"
    )
    log.info(
        f"Interaction: F({r['interaction']['df_num']}, {r['interaction']['df_den']}) = {r['interaction']['F']:.2f}, p = {r['interaction']['p']:.4f}, eta^2 = {r['interaction']['eta_sq']:.3f}"
    )

    df_overlap = df_with_hq[df_with_hq["subcondition"] == "overlap"].copy()
    df_overlap = df_overlap.dropna(
        subset=["abs_error_raw_directional", "HQ_composite", "overlap"]
    )
    df_overlap["overlap_cat"] = df_overlap["overlap"].astype(str)

    model_overlap = ols(
        "abs_error_raw_directional ~ C(overlap_cat) + HQ_composite + C(overlap_cat):HQ_composite",
        data=df_overlap,
    ).fit()
    anova_overlap = sm.stats.anova_lm(model_overlap, typ=2)

    ss_total_overlap = anova_overlap["sum_sq"].sum()
    residual_df_overlap = int(anova_overlap.loc["Residual", "df"])

    table7_results["overlap"] = {
        "condition": "Overlap",
        "metric": "Absolute",
        "n_trials": len(df_overlap),
        "level_effect": {
            "F": anova_overlap.loc["C(overlap_cat)", "F"],
            "df_num": int(anova_overlap.loc["C(overlap_cat)", "df"]),
            "df_den": residual_df_overlap,
            "p": anova_overlap.loc["C(overlap_cat)", "PR(>F)"],
            "eta_sq": anova_overlap.loc["C(overlap_cat)", "sum_sq"] / ss_total_overlap,
        },
        "hq_main": {
            "F": anova_overlap.loc["HQ_composite", "F"],
            "df_num": int(anova_overlap.loc["HQ_composite", "df"]),
            "df_den": residual_df_overlap,
            "p": anova_overlap.loc["HQ_composite", "PR(>F)"],
            "eta_sq": anova_overlap.loc["HQ_composite", "sum_sq"] / ss_total_overlap,
        },
        "interaction": {
            "F": anova_overlap.loc["C(overlap_cat):HQ_composite", "F"],
            "df_num": int(anova_overlap.loc["C(overlap_cat):HQ_composite", "df"]),
            "df_den": residual_df_overlap,
            "p": anova_overlap.loc["C(overlap_cat):HQ_composite", "PR(>F)"],
            "eta_sq": anova_overlap.loc["C(overlap_cat):HQ_composite", "sum_sq"]
            / ss_total_overlap,
        },
    }

    log.info("OVERLAP")
    log.info(f"N trials: {len(df_overlap)}")
    r = table7_results["overlap"]
    log.info(
        f"Level Effect: F({r['level_effect']['df_num']}, {r['level_effect']['df_den']}) = {r['level_effect']['F']:.2f}, p = {r['level_effect']['p']:.4f}, eta^2 = {r['level_effect']['eta_sq']:.3f}"
    )
    log.info(
        f"HQ Main: F({r['hq_main']['df_num']}, {r['hq_main']['df_den']}) = {r['hq_main']['F']:.2f}, p = {r['hq_main']['p']:.4f}, eta^2 = {r['hq_main']['eta_sq']:.3f}"
    )
    log.info(
        f"Interaction: F({r['interaction']['df_num']}, {r['interaction']['df_den']}) = {r['interaction']['F']:.2f}, p = {r['interaction']['p']:.4f}, eta^2 = {r['interaction']['eta_sq']:.3f}"
    )

    # ===== MASS+SIZE (Ratio Categories) =====
    df_mass_size = df_with_hq[df_with_hq["subcondition"] == "mass+size"].copy()
    df_mass_size = df_mass_size.dropna(
        subset=["error_raw_directional", "HQ_composite", "mass", "size"]
    )

    # Create ratio category
    df_mass_size["mass_size_ratio"] = df_mass_size["mass"] / df_mass_size["size"]

    def categorize_ratio(ratio):
        if ratio < 0.8:
            return "Light"
        elif ratio > 1.2:
            return "Heavy"
        else:
            return "Balanced"

    df_mass_size["ratio_cat"] = df_mass_size["mass_size_ratio"].apply(categorize_ratio)

    model_mass_size = ols(
        "error_raw_directional ~ C(ratio_cat) + HQ_composite + C(ratio_cat):HQ_composite",
        data=df_mass_size,
    ).fit()
    anova_mass_size = sm.stats.anova_lm(model_mass_size, typ=2)

    ss_total_mass_size = anova_mass_size["sum_sq"].sum()
    residual_df_mass_size = int(anova_mass_size.loc["Residual", "df"])

    table7_results["mass+size"] = {
        "condition": "Mass+Size",
        "metric": "Directional",
        "n_trials": len(df_mass_size),
        "level_effect": {
            "F": anova_mass_size.loc["C(ratio_cat)", "F"],
            "df_num": int(anova_mass_size.loc["C(ratio_cat)", "df"]),
            "df_den": residual_df_mass_size,
            "p": anova_mass_size.loc["C(ratio_cat)", "PR(>F)"],
            "eta_sq": anova_mass_size.loc["C(ratio_cat)", "sum_sq"]
            / ss_total_mass_size,
        },
        "hq_main": {
            "F": anova_mass_size.loc["HQ_composite", "F"],
            "df_num": int(anova_mass_size.loc["HQ_composite", "df"]),
            "df_den": residual_df_mass_size,
            "p": anova_mass_size.loc["HQ_composite", "PR(>F)"],
            "eta_sq": anova_mass_size.loc["HQ_composite", "sum_sq"]
            / ss_total_mass_size,
        },
        "interaction": {
            "F": anova_mass_size.loc["C(ratio_cat):HQ_composite", "F"],
            "df_num": int(anova_mass_size.loc["C(ratio_cat):HQ_composite", "df"]),
            "df_den": residual_df_mass_size,
            "p": anova_mass_size.loc["C(ratio_cat):HQ_composite", "PR(>F)"],
            "eta_sq": anova_mass_size.loc["C(ratio_cat):HQ_composite", "sum_sq"]
            / ss_total_mass_size,
        },
    }

    log.info("MASS+SIZE (Ratio Categories: Light/Balanced/Heavy)")
    log.info(f"N trials: {len(df_mass_size)}")
    r = table7_results["mass+size"]
    log.info(
        f"Level Effect: F({r['level_effect']['df_num']}, {r['level_effect']['df_den']}) = {r['level_effect']['F']:.2f}, p = {r['level_effect']['p']:.4f}, eta^2 = {r['level_effect']['eta_sq']:.3f}"
    )
    log.info(
        f"HQ Main: F({r['hq_main']['df_num']}, {r['hq_main']['df_den']}) = {r['hq_main']['F']:.2f}, p = {r['hq_main']['p']:.4f}, eta^2 = {r['hq_main']['eta_sq']:.3f}"
    )
    log.info(
        f"Interaction: F({r['interaction']['df_num']}, {r['interaction']['df_den']}) = {r['interaction']['F']:.2f}, p = {r['interaction']['p']:.4f}, eta^2 = {r['interaction']['eta_sq']:.3f}"
    )

    # Print Table 7 markdown format
    log.info("TABLE 7 (Markdown format for V5_SCIENTIFIC_METHODS_RESULTS.md):")
    log.info(
        "| Condition | Metric | Level Effect (eta^2) | HQ Main Effect (eta^2) | HQ x Level Interaction (eta^2) |"
    )
    log.info(
        "|-----------|--------|----------------------|------------------------|--------------------------------|"
    )

    for cond_key in ["egress", "temporal", "overlap", "mass+size"]:
        r = table7_results[cond_key]
        level = r["level_effect"]
        hq = r["hq_main"]
        inter = r["interaction"]

        # Significance markers
        level_sig = "**" if level["p"] < 0.01 else ("*" if level["p"] < 0.05 else "")
        hq_sig = "**" if hq["p"] < 0.01 else ("*" if hq["p"] < 0.05 else "")
        inter_sig = "**" if inter["p"] < 0.01 else ("*" if inter["p"] < 0.05 else "")

        level_str = f"*F*({level['df_num']}, {level['df_den']}) = {level['F']:.2f}{level_sig} ({level['eta_sq']:.3f})"
        hq_str = f"*F*({hq['df_num']}, {hq['df_den']}) = {hq['F']:.2f}, *p* = {hq['p']:.3f} ({hq['eta_sq']:.3f})"
        inter_str = f"*F*({inter['df_num']}, {inter['df_den']}) = {inter['F']:.2f}, *p* = {inter['p']:.3f} ({inter['eta_sq']:.3f})"

        log.info(
            f"| **{r['condition']}** | {r['metric']} | {level_str} | {hq_str} | {inter_str} |"
        )

    all_results["table7_ancova"] = table7_results

except ImportError as e:
    log.info("[WARNING] Could not run Table 7 ANCOVAs: %s", e)
except Exception as e:
    log.info("[ERROR] Table 7 ANCOVAs failed: %s", e)
    import traceback

    traceback.print_exc()

# Save all results
log.info("SAVING RESULTS")

# Save as JSON
json_path = STATS_DIR / "statistical_tests_results.json"
with open(json_path, "w") as f:
    json.dump(all_results, f, indent=2)
log.info("[OK] Saved JSON: %s", json_path)

# Save as CSV (flattened)
stats_rows = []

# Egress ANOVAs
for metric, result in all_results.get("egress_anova", {}).items():
    stats_rows.append(
        {
            "test_type": "egress_anova",
            "subcondition": "egress",
            "metric": result["metric"],
            "F_statistic": result["F_stat"],
            "p_value": result["p_value"],
            "df_between": result["df_between"],
            "df_within": result["df_within"],
            "effect_size": result["eta_squared"],
            "significance": result["sig_marker"],
        }
    )

stats_df = pd.DataFrame(stats_rows)
csv_path = STATS_DIR / "statistical_tests_summary.csv"
stats_df.to_csv(csv_path, index=False)
log.info("[OK] Saved CSV: %s", csv_path)

# Save as markdown table
md_lines = ["# Statistical Test Results (Corrected Data)", ""]
md_lines.append("## Egress Effect (ANOVA)")
md_lines.append("")
md_lines.append("| Metric | F | df | p | eta^2 | Sig |")
md_lines.append("|--------|---|----|----|-------|-----|")

for metric, result in all_results.get("egress_anova", {}).items():
    md_lines.append(
        f"| {result['metric']} | {result['F_stat']:.2f} | "
        f"({result['df_between']}, {result['df_within']}) | "
        f"{result['p_value']:.4f} | {result['eta_squared']:.3f} | "
        f"{result['sig_marker']} |"
    )

md_path = STATS_DIR / "statistical_tests_summary.md"
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines))
log.info("[OK] Saved markdown: %s", md_path)

log.info("ANALYSIS COMPLETE")
log.info("Outputs saved to:")
log.info("Statistics: %s/", STATS_DIR)
log.info("Files generated:")
log.info("- statistical_tests_results.json")
log.info("- statistical_tests_summary.csv")
log.info("- statistical_tests_summary.md")
