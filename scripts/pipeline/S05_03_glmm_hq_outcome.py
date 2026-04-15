#!/usr/bin/env python3
"""Frequentist GLMM: HQ x condition-level interaction on error/confidence.

Model: outcome_z ~ HQ_z * C(level) + (1 | participant)
Supports standard and weighted (inverse-variance) approaches for
heteroscedasticity correction across manipulation levels.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, HQ_PATH

from log import get_logger

log = get_logger(__name__)

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")

DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
OUTPUT_DIR_BASE = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs"
FIGURE_BASE = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"


def _get_output_dirs(outcome):
    """Return (standard_output_dir, weighted_output_dir) for the given outcome."""
    if outcome == "error":
        return (OUTPUT_DIR_BASE / "glmm_hq_error", OUTPUT_DIR_BASE / "glmm_weighted")
    else:
        return (
            OUTPUT_DIR_BASE / "glmm_hq_confidence",
            OUTPUT_DIR_BASE / "glmm_weighted_confidence",
        )


def _get_fig_subdirs(outcome):
    """Return (standard_fig_subdir, weighted_fig_subdir) for the given outcome."""
    if outcome == "error":
        return "glmm_hq_error", "glmm_weighted"
    else:
        return "glmm_hq_confidence", "glmm_weighted_confidence"


def _outcome_label(outcome):
    """Return display label for outcome."""
    return "Error" if outcome == "error" else "Confidence"


# GLMM FUNCTIONS


def run_glmm_hq_by_level(
    df,
    level_col,
    outcome_col,
    condition_name,
    reference_level=None,
    zscore_method="pooled",
):
    """
    GLMM: outcome ~ HQ_z * C(level) + (1 | participant)

    Tests whether HQ effect on outcome varies by condition level.

    IMPORTANT: HQ is a between-subjects variable (constant within participant),
    so random slopes for HQ are NOT appropriate. This model uses random
    intercepts only, which controls for individual differences in baseline
    outcome while correctly treating HQ as a fixed between-subjects predictor.

    Parameters
    ----------
    df : DataFrame
        Trial-level data with participant, HQ_composite, level, and outcome columns
    level_col : str
        Column name for condition level (e.g., 'egress', 'temporal')
    outcome_col : str
        Column name for outcome variable
    condition_name : str
        Name of condition for logging
    reference_level : str, optional
        Level to use as reference for treatment coding. If None, uses first level.
    zscore_method : str
        'pooled' (default): Z-score using all data (preserves magnitude differences)
        'within': Z-score within each level (removes heteroscedasticity)

    Returns
    -------
    result : MixedLMResults
        Fitted model results
    model_type : str
        Always 'random_intercept' (HQ is between-subjects)
    levels : list
        Ordered list of levels (first is reference)
    zscore_method : str
        The z-score method used
    """
    df = df.copy()

    # Z-score HQ (always pooled - it's between-subjects)
    df["HQ_z"] = (df["HQ_composite"] - df["HQ_composite"].mean()) / df[
        "HQ_composite"
    ].std()

    # Z-score outcome based on method
    if zscore_method == "within":
        # Within-level z-scoring: Each level has mean=0, SD=1
        df["outcome_z"] = df.groupby(level_col)[outcome_col].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
        )
    else:
        # Pooled z-scoring (default): All levels contribute to same mean/SD
        df["outcome_z"] = (df[outcome_col] - df[outcome_col].mean()) / df[
            outcome_col
        ].std()

    # Ensure level is categorical with specified reference
    levels = sorted(df[level_col].unique())
    if reference_level is not None:
        levels = [l for l in levels if str(l) == str(reference_level)] + [
            l for l in levels if str(l) != str(reference_level)
        ]
    df["level_cat"] = pd.Categorical(
        df[level_col].astype(str), categories=[str(l) for l in levels]
    )

    # Random intercept ONLY (no random slope for HQ - it's between-subjects)
    model = smf.mixedlm(
        "outcome_z ~ HQ_z * C(level_cat)", data=df, groups=df["participant"]
    )
    result = model.fit(reml=True)
    return result, "random_intercept", levels, zscore_method


def compute_simple_slopes(result, levels):
    """
    Compute the HQ effect at each level from GLMM coefficients.

    Simple slope at level k = beta_HQ + beta_HQ×level_k
    For reference level: just beta_HQ

    Parameters
    ----------
    result : MixedLMResults
        Fitted GLMM model
    levels : list
        List of levels (first is reference)

    Returns
    -------
    DataFrame with simple slopes at each level
    """
    slopes = []

    # Get main HQ effect (this is the effect at reference level)
    hq_main = result.fe_params["HQ_z"]
    hq_main_se = result.bse["HQ_z"]
    hq_main_p = result.pvalues["HQ_z"]

    # Reference level (first in list)
    ref_level = str(levels[0])
    slopes.append(
        {
            "level": ref_level,
            "hq_effect": hq_main,
            "se": hq_main_se,
            "p_value": hq_main_p,
            "significant": hq_main_p < 0.05,
            "is_reference": True,
        }
    )

    # Other levels: add interaction term to main effect
    for level in levels[1:]:
        level_str = str(level)
        interaction_term = f"HQ_z:C(level_cat)[T.{level_str}]"

        if interaction_term in result.fe_params:
            interaction_coef = result.fe_params[interaction_term]
            interaction_se = result.bse[interaction_term]

            # Simple slope = main effect + interaction
            simple_slope = hq_main + interaction_coef

            # Approximate SE for sum (conservative: assumes independence)
            combined_se = np.sqrt(hq_main_se**2 + interaction_se**2)

            # z-test for simple slope
            z_val = simple_slope / combined_se
            p_val = 2 * (1 - stats.norm.cdf(abs(z_val)))

            slopes.append(
                {
                    "level": level_str,
                    "hq_effect": simple_slope,
                    "se": combined_se,
                    "p_value": p_val,
                    "significant": p_val < 0.05,
                    "is_reference": False,
                    "interaction_p": result.pvalues[interaction_term],
                }
            )
        else:
            log.info("Warning: interaction term %s not found", interaction_term)

    return pd.DataFrame(slopes)


def analyze_single_condition(df, config, outcome="error", zscore_method="pooled"):
    """
    Run GLMM for a single condition.

    Returns dict with results or None if insufficient data.
    """
    outcome_col = (
        config["error_col"] if outcome == "error" else config["confidence_col"]
    )
    outcome_lbl = _outcome_label(outcome)

    # Filter and prepare data
    subset = df[config["filter"](df)].copy()
    subset = config["prepare"](subset)
    subset = subset.dropna(subset=["HQ_composite", outcome_col])

    log.info(f"--- {config['description']} [{outcome_lbl}] ---")
    log.info(f"Trials: {len(subset)}, Participants: {subset['participant'].nunique()}")

    if len(subset) < 100:
        log.info("Skipping: insufficient data (n < 100)")
        return None

    result, model_type, levels, zscore_used = run_glmm_hq_by_level(
        subset,
        config["level_col"],
        outcome_col,
        config["name"],
        reference_level=config.get("reference_level"),
        zscore_method=zscore_method,
    )

    # Compute simple slopes at each level
    simple_slopes = compute_simple_slopes(result, levels)

    output = {
        "result": result,
        "model_type": model_type,
        "zscore_method": zscore_used,
        "n_trials": len(subset),
        "n_participants": subset["participant"].nunique(),
        "levels": levels,
        "simple_slopes": simple_slopes,
        "data": subset,
    }

    # Print key coefficients
    log.info("Model type: %s", model_type)
    log.info("Z-score method: %s", zscore_used)
    log.info(f"Reference level: {levels[0]}")
    log.info(
        f"HQ_z main effect (at ref): b = {result.fe_params['HQ_z']:.4f}, p = {result.pvalues['HQ_z']:.4f}"
    )

    # Count significant interactions
    interaction_terms = [k for k in result.pvalues.index if "HQ_z:" in k]
    sig_interactions = sum(1 for t in interaction_terms if result.pvalues[t] < 0.05)
    log.info(
        f"Significant HQ×Level interactions: {sig_interactions}/{len(interaction_terms)}"
    )

    # Print simple slopes at each level
    log.info("Simple Slopes (HQ effect at each level):")
    log.info(f"{'Level':<12} {'HQ Effect':<12} {'SE':<10} {'p-value':<10} {'Sig':<5}")
    log.info(f"{'-' * 50}")
    for _, row in simple_slopes.iterrows():
        sig_marker = "*" if row["significant"] else ""
        ref_marker = " (ref)" if row["is_reference"] else ""
        log.info(
            f"{row['level']:<12} {row['hq_effect']:+.4f} {row['se']:.4f} {row['p_value']:.4f} {sig_marker}{ref_marker}"
        )

    return output


def run_both_methods(df, config, outcome="error"):
    """
    Run GLMM with both pooled and within-level z-scoring.

    Returns dict with both results and consistency assessment.
    """
    outcome_lbl = _outcome_label(outcome)
    log.info(f"{'=' * 80}")
    log.info(f"COMPARING Z-SCORE METHODS: {config['description']} [{outcome_lbl}]")

    results = {}

    # Pooled z-scoring
    log.info("--- POOLED Z-SCORING ---")
    results["pooled"] = analyze_single_condition(
        df, config, outcome=outcome, zscore_method="pooled"
    )

    # Within-level z-scoring
    log.info("--- WITHIN-LEVEL Z-SCORING ---")
    results["within"] = analyze_single_condition(
        df, config, outcome=outcome, zscore_method="within"
    )

    # Assess consistency
    if results["pooled"] and results["within"]:
        pooled_sig = results["pooled"]["result"].pvalues["HQ_z"] < 0.05
        within_sig = results["within"]["result"].pvalues["HQ_z"] < 0.05

        log.info("--- CONSISTENCY CHECK ---")
        log.info("Pooled HQ_z significant: %s", pooled_sig)
        log.info("Within HQ_z significant: %s", within_sig)

        if pooled_sig == within_sig:
            results["consistency"] = "CONSISTENT"
            log.info("Conclusion: Results CONSISTENT across methods")
        else:
            results["consistency"] = "INCONSISTENT"
            log.warning("Results DIFFER between methods!")

    return results


# OUTPUT FUNCTIONS


def save_glmm_results(results, output_dir, condition_name):
    """Save GLMM results to CSV files (coefficients and simple slopes)."""
    result = results["result"]

    # Extract coefficients into dataframe
    terms = result.fe_params.index.tolist()
    ci = result.conf_int()

    rows = []
    for term in terms:
        rows.append(
            {
                "term": term,
                "coefficient": result.fe_params[term],
                "std_error": result.bse[term],
                "z_value": result.tvalues[term],
                "p_value": result.pvalues[term],
                "ci_lower": ci.loc[term, 0],
                "ci_upper": ci.loc[term, 1],
                "significant": result.pvalues[term] < 0.05,
                "model_type": results["model_type"],
                "zscore_method": results.get("zscore_method", "pooled"),
                "n_trials": results["n_trials"],
                "n_participants": results["n_participants"],
            }
        )

    coef_df = pd.DataFrame(rows)
    output_path = output_dir / f"glmm_{condition_name}.csv"
    coef_df.to_csv(output_path, index=False)
    log.info("Saved: %s", output_path)

    # Save simple slopes
    if "simple_slopes" in results:
        slopes_df = results["simple_slopes"].copy()
        slopes_df["condition"] = condition_name
        slopes_df["model_type"] = results["model_type"]
        slopes_df["zscore_method"] = results.get("zscore_method", "pooled")
        slopes_df["n_trials"] = results["n_trials"]
        slopes_df["n_participants"] = results["n_participants"]

        slopes_path = output_dir / f"glmm_simple_slopes_{condition_name}.csv"
        slopes_df.to_csv(slopes_path, index=False)
        log.info("Saved: %s", slopes_path)


def save_method_comparison(comparison_results, output_dir, condition_name):
    """Save comparison of pooled vs within-level methods."""
    rows = []

    for method in ["pooled", "within"]:
        if comparison_results.get(method):
            r = comparison_results[method]
            result = r["result"]

            rows.append(
                {
                    "method": method,
                    "HQ_z_coef": result.fe_params["HQ_z"],
                    "HQ_z_se": result.bse["HQ_z"],
                    "HQ_z_p": result.pvalues["HQ_z"],
                    "HQ_z_significant": result.pvalues["HQ_z"] < 0.05,
                    "n_trials": r["n_trials"],
                    "n_participants": r["n_participants"],
                    "converged": result.converged,
                }
            )

    if rows:
        df = pd.DataFrame(rows)
        df["consistency"] = comparison_results.get("consistency", "N/A")
        output_path = output_dir / f"glmm_method_comparison_{condition_name}.csv"
        df.to_csv(output_path, index=False)
        log.info("Saved: %s", output_path)


def create_hq_level_interaction_figure(
    results, condition_name, output_path, outcome="error"
):
    """Create figure showing HQ × Level interaction."""
    outcome_lbl = _outcome_label(outcome)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"GLMM: HQ × Level Interaction - {condition_name}\n"
        f"Model: {outcome_lbl.lower()} ~ HQ * Level + (1|participant)",
        fontsize=14,
        fontweight="bold",
    )

    data = results["data"]
    level_col = [
        c
        for c in data.columns
        if c.endswith("_magnitude") or c in ["egress", "mass", "temporal", "overlap"]
    ]
    if not level_col:
        plt.close()
        return
    level_col = level_col[0]

    # Z-score HQ for plotting (continuous)
    data["HQ_z"] = (data["HQ_composite"] - data["HQ_composite"].mean()) / data[
        "HQ_composite"
    ].std()

    # Z-score the outcome for plotting (mirroring model internals)
    outcome_col_candidates = [c for c in data.columns if c == "outcome_z"]
    if not outcome_col_candidates:
        # outcome_z not in data (it was computed inside run_glmm_hq_by_level on a copy)
        # Use raw data columns to recreate it
        if outcome == "error":
            raw_col = [
                c
                for c in data.columns
                if "error" in c.lower() and c not in ["error_z", "outcome_z"]
            ]
            raw_col = raw_col[0] if raw_col else None
        else:
            raw_col = "slider.response" if "slider.response" in data.columns else None
        if raw_col:
            data["outcome_z"] = (data[raw_col] - data[raw_col].mean()) / data[
                raw_col
            ].std()
        else:
            plt.close()
            return

    # Left: Mean outcome by level (overall, with participant means as scatter)
    ax = axes[0]
    levels = sorted(data[level_col].unique())
    means = data.groupby(level_col)["outcome_z"].mean()
    sems = data.groupby(level_col)["outcome_z"].sem()

    ax.errorbar(
        means.index,
        means.values,
        yerr=sems.values,
        marker="o",
        color="#2c7bb6",
        capsize=3,
        linewidth=2,
        markersize=6,
        label="Mean",
    )

    ax.set_xlabel("Level")
    ax.set_ylabel(f"{outcome_lbl} (z-scored)")
    ax.set_title(f"Mean {outcome_lbl} by Level")
    ax.legend(loc="best", fontsize=10)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    # Add sample size annotation
    ax.text(
        0.02,
        0.98,
        f"n={results['n_trials']} trials\n{results['n_participants']} participants",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
    )

    # Right: Simple slopes forest plot
    ax = axes[1]
    slopes = results["simple_slopes"]

    y_pos = range(len(slopes))
    colors_forest = ["#ef3b2c" if sig else "#4292c6" for sig in slopes["significant"]]

    ax.barh(
        y_pos,
        slopes["hq_effect"],
        xerr=slopes["se"] * 1.96,
        capsize=3,
        color=colors_forest,
        edgecolor="black",
        alpha=0.7,
    )

    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            f"{l} {'(ref)' if r else ''}"
            for l, r in zip(slopes["level"], slopes["is_reference"])
        ]
    )
    ax.set_xlabel(f"HQ Effect on {outcome_lbl} (simple slope)")
    ax.set_title("Simple Slopes by Level\n(red = p < .05)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_method_comparison_figure(comparison_results, condition_name, output_path):
    """Create figure comparing pooled vs within-level z-scoring results."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Z-Score Method Comparison: {condition_name}", fontsize=14, fontweight="bold"
    )

    pooled = comparison_results.get("pooled")
    within = comparison_results.get("within")

    if not pooled or not within:
        fig.text(0.5, 0.5, "Insufficient data for comparison", ha="center", va="center")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    # Left: Coefficient comparison
    ax = axes[0]
    methods = ["Pooled", "Within-Level"]
    coefs = [pooled["result"].fe_params["HQ_z"], within["result"].fe_params["HQ_z"]]
    ses = [pooled["result"].bse["HQ_z"], within["result"].bse["HQ_z"]]
    pvals = [pooled["result"].pvalues["HQ_z"], within["result"].pvalues["HQ_z"]]

    x = range(len(methods))
    colors_bar = ["#ef3b2c" if p < 0.05 else "#4292c6" for p in pvals]

    ax.bar(
        x,
        coefs,
        yerr=[s * 1.96 for s in ses],
        capsize=5,
        color=colors_bar,
        edgecolor="black",
        alpha=0.8,
    )
    ax.axhline(y=0, color="gray", linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("HQ_z Coefficient")
    ax.set_title("HQ Effect at Reference Level\n(red = p < .05)")

    # Add p-value annotations
    for i, (coef, pval) in enumerate(zip(coefs, pvals)):
        sig = (
            "***"
            if pval < 0.001
            else "**"
            if pval < 0.01
            else "*"
            if pval < 0.05
            else "ns"
        )
        y_offset = 0.02 * abs(max(coefs) - min(coefs)) + ses[i] * 1.96
        ax.text(
            i,
            coef + y_offset * np.sign(coef),
            f"p={pval:.3f} {sig}",
            ha="center",
            va="bottom" if coef >= 0 else "top",
            fontsize=10,
        )

    # Right: Summary table
    ax = axes[1]
    ax.axis("off")

    consistency = comparison_results.get("consistency", "N/A")
    consistency_color = "#d4edda" if consistency == "CONSISTENT" else "#f8d7da"

    table_data = [
        ["HQ_z Coefficient", f"{coefs[0]:.4f}", f"{coefs[1]:.4f}"],
        ["HQ_z SE", f"{ses[0]:.4f}", f"{ses[1]:.4f}"],
        ["HQ_z p-value", f"{pvals[0]:.4f}", f"{pvals[1]:.4f}"],
        [
            "Significant",
            "Yes" if pvals[0] < 0.05 else "No",
            "Yes" if pvals[1] < 0.05 else "No",
        ],
        ["CONSISTENCY", consistency, consistency],
    ]

    table = ax.table(
        cellText=table_data,
        colLabels=["Metric", "Pooled", "Within-Level"],
        cellLoc="center",
        loc="center",
        colWidths=[0.4, 0.3, 0.3],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Color consistency row
    table[(5, 1)].set_facecolor(consistency_color)
    table[(5, 2)].set_facecolor(consistency_color)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# WEIGHTED GLMM FUNCTIONS (merged from 12.4_glmm_weighted_hq_error.py)


def compute_level_variances(df, level_col, outcome_col):
    """Compute variance of participant means at each level."""
    part_means = (
        df.groupby(["participant", level_col])[outcome_col].mean().reset_index()
    )
    level_vars = part_means.groupby(level_col)[outcome_col].var()
    level_ns = part_means.groupby(level_col)[outcome_col].count()
    return level_vars, level_ns


def run_weighted_regression_participant_means(
    df, level_col, outcome_col, hq_scores, condition_name
):
    """
    Approach A: Weighted OLS on participant-level means.
    Weights each level by 1/variance to handle heteroscedasticity.
    """
    log.info("--- APPROACH A: Weighted Regression on Participant Means ---")

    df = df.copy()
    hq_mean = hq_scores["HQ_composite"].mean()
    hq_std = hq_scores["HQ_composite"].std()
    hq_scores = hq_scores.copy()
    hq_scores["HQ_z"] = (hq_scores["HQ_composite"] - hq_mean) / hq_std

    part_means = (
        df.groupby(["participant", level_col])[outcome_col].mean().reset_index()
    )
    part_means = part_means.merge(hq_scores[["participant", "HQ_z"]], on="participant")

    level_vars, level_ns = compute_level_variances(df, level_col, outcome_col)
    inv_vars = 1 / level_vars
    mean_weight = inv_vars.mean()
    normalized_weights = inv_vars / mean_weight

    log.info("Level Variances:")
    log.info(f"{'Level':<12} {'Variance':<12} {'SD':<10} {'n_part':<8} {'Weight':<10}")
    log.info(f"{'-' * 55}")
    for level in sorted(level_vars.index):
        log.info(
            f"{level:<12} {level_vars[level]:.6f} {np.sqrt(level_vars[level]):.4f} {level_ns[level]:<8} {normalized_weights[level]:.3f}"
        )

    results = []
    levels = sorted(df[level_col].unique())

    log.info("Weighted Simple Slopes (HQ effect at each level):")
    log.info(
        f"{'Level':<12} {'Coef':<12} {'SE':<10} {'p-value':<10} {'r':<10} {'Sig':<5}"
    )
    log.info(f"{'-' * 60}")

    for level in levels:
        level_data = part_means[part_means[level_col] == level].copy()
        if len(level_data) < 10:
            continue

        weight = normalized_weights[level]
        slope, intercept, r, p, se = stats.linregress(
            level_data["HQ_z"], level_data[outcome_col]
        )

        sig_marker = "*" if p < 0.05 else ""
        log.info(f"{level:<12} {slope:+.4f} {se:.4f} {p:.4f} {r:+.3f} {sig_marker}")

        results.append(
            {
                "level": level,
                "method": "weighted_participant_means",
                "coefficient": slope,
                "se": se,
                "p_value": p,
                "r": r,
                "n_participants": len(level_data),
                "level_weight": weight,
                "level_variance": level_vars[level],
                "significant": p < 0.05,
            }
        )

    return pd.DataFrame(results)


def run_separate_glmms_per_level(df, level_col, outcome_col, condition_name):
    """
    Approach B: Run GLMM: outcome ~ HQ_z + (1|participant) for each level separately.
    """
    log.info("--- APPROACH B: Separate GLMMs Per Level ---")
    log.info("Model: outcome ~ HQ_z + (1 | participant)")

    df = df.copy()
    df["HQ_z"] = (df["HQ_composite"] - df["HQ_composite"].mean()) / df[
        "HQ_composite"
    ].std()
    # Alias outcome column to formula-safe name (e.g., 'slider.response' has a dot)
    df["_outcome"] = df[outcome_col]

    levels = sorted(df[level_col].unique())
    results = []

    log.info("GLMM Simple Slopes (HQ effect at each level):")
    log.info(
        f"{'Level':<12} {'Coef':<12} {'SE':<10} {'p-value':<10} {'Sig':<5} {'Conv':<6} {'ICC':<8}"
    )
    log.info(f"{'-' * 75}")

    for level in levels:
        level_data = df[df[level_col] == level].copy()
        if len(level_data) < 50:
            continue

        n_participants = level_data["participant"].nunique()
        try:
            model = smf.mixedlm(
                "_outcome ~ HQ_z", data=level_data, groups=level_data["participant"]
            )
            result = model.fit(reml=True)

            coef = result.fe_params["HQ_z"]
            se = result.bse["HQ_z"]
            p = result.pvalues["HQ_z"]
            converged = result.converged

            var_random = (
                result.cov_re.iloc[0, 0]
                if hasattr(result.cov_re, "iloc")
                else result.cov_re
            )
            var_resid = result.scale
            icc = (
                var_random / (var_random + var_resid)
                if (var_random + var_resid) > 0
                else 0
            )

            if se > 1000:
                log.info(f"{level:<12} NUMERICAL ISSUE (SE={se:.1f})")
                results.append(
                    {
                        "level": level,
                        "method": "separate_glmm",
                        "coefficient": np.nan,
                        "se": np.nan,
                        "p_value": np.nan,
                        "converged": False,
                        "significant": False,
                        "icc": icc,
                        "numerical_issue": True,
                        "n_trials": len(level_data),
                        "n_participants": n_participants,
                    }
                )
                continue

            sig_marker = "*" if p < 0.05 else ""
            conv_str = "Yes" if converged else "NO"
            log.info(
                f"{level:<12} {coef:+.4f} {se:.4f} {p:.4f} {sig_marker:<5} {conv_str:<6} {icc:.3f}"
            )

            results.append(
                {
                    "level": level,
                    "method": "separate_glmm",
                    "coefficient": coef,
                    "se": se,
                    "p_value": p,
                    "n_trials": len(level_data),
                    "n_participants": n_participants,
                    "converged": converged,
                    "significant": p < 0.05,
                    "icc": icc,
                    "numerical_issue": False,
                }
            )
        except Exception as e:
            log.info(f"{level:<12} ERROR: {str(e)[:40]}")

    return pd.DataFrame(results)


def run_participant_aggregated_wls(
    df, level_col, outcome_col, hq_scores, condition_name
):
    """Approach C: GLS/WLS on participant-level means with inverse-variance weights."""
    log.info("--- APPROACH C: Participant-Aggregated WLS ---")

    df = df.copy()
    hq_scores = hq_scores.copy()
    hq_scores["HQ_z"] = (
        hq_scores["HQ_composite"] - hq_scores["HQ_composite"].mean()
    ) / hq_scores["HQ_composite"].std()

    part_means = (
        df.groupby(["participant", level_col])[outcome_col].mean().reset_index()
    )
    part_means = part_means.merge(hq_scores[["participant", "HQ_z"]], on="participant")
    level_vars = part_means.groupby(level_col)[outcome_col].var()
    part_means["weight"] = part_means[level_col].map(1 / level_vars)

    levels = sorted(df[level_col].unique())
    results = []

    log.info("WLS Simple Slopes (inverse-variance weighted):")
    log.info(
        f"{'Level':<12} {'Coef':<12} {'SE':<10} {'p-value':<10} {'r':<10} {'Sig':<5}"
    )
    log.info(f"{'-' * 60}")

    for level in levels:
        level_data = part_means[part_means[level_col] == level].copy()
        if len(level_data) < 10:
            continue
        try:
            X = sm.add_constant(level_data["HQ_z"])
            y = level_data[outcome_col]
            model = sm.WLS(y, X, weights=level_data["weight"])
            result = model.fit()
            coef = result.params["HQ_z"]
            se = result.bse["HQ_z"]
            p = result.pvalues["HQ_z"]
            r, _ = stats.pearsonr(level_data["HQ_z"], level_data[outcome_col])

            sig_marker = "*" if p < 0.05 else ""
            log.info(f"{level:<12} {coef:+.4f} {se:.4f} {p:.4f} {r:+.3f} {sig_marker}")

            results.append(
                {
                    "level": level,
                    "method": "wls_aggregated",
                    "coefficient": coef,
                    "se": se,
                    "p_value": p,
                    "r": r,
                    "n_participants": len(level_data),
                    "level_variance": level_vars[level],
                    "significant": p < 0.05,
                }
            )
        except Exception as e:
            log.info(f"{level:<12} ERROR: {str(e)[:40]}")

    return pd.DataFrame(results)


def run_ols_robust_se(df, level_col, outcome_col, hq_scores, condition_name):
    """Approach D: OLS on participant-level means with robust (HC3) standard errors."""
    log.info("--- APPROACH D: OLS with Robust Standard Errors (HC3) ---")

    df = df.copy()
    hq_scores = hq_scores.copy()
    hq_scores["HQ_z"] = (
        hq_scores["HQ_composite"] - hq_scores["HQ_composite"].mean()
    ) / hq_scores["HQ_composite"].std()

    part_means = (
        df.groupby(["participant", level_col])[outcome_col].mean().reset_index()
    )
    part_means = part_means.merge(hq_scores[["participant", "HQ_z"]], on="participant")

    levels = sorted(df[level_col].unique())
    results = []

    log.info("OLS with HC3 Robust SEs:")
    log.info(
        f"{'Level':<12} {'Coef':<12} {'SE(naive)':<12} {'SE(HC3)':<12} {'p(HC3)':<10} {'Sig':<5}"
    )
    log.info(f"{'-' * 70}")

    for level in levels:
        level_data = part_means[part_means[level_col] == level].copy()
        if len(level_data) < 10:
            continue
        try:
            X = sm.add_constant(level_data["HQ_z"])
            y = level_data[outcome_col]
            model = sm.OLS(y, X)
            result_naive = model.fit()
            result_robust = model.fit(cov_type="HC3")

            coef = result_robust.params["HQ_z"]
            se_naive = result_naive.bse["HQ_z"]
            se_robust = result_robust.bse["HQ_z"]
            p_robust = result_robust.pvalues["HQ_z"]

            sig_marker = "*" if p_robust < 0.05 else ""
            log.info(
                f"{level:<12} {coef:+.4f} {se_naive:.4f} {se_robust:.4f} {p_robust:.4f} {sig_marker}"
            )

            results.append(
                {
                    "level": level,
                    "method": "ols_robust_hc3",
                    "coefficient": coef,
                    "se_naive": se_naive,
                    "se_robust": se_robust,
                    "p_value": p_robust,
                    "n_participants": len(level_data),
                    "significant": p_robust < 0.05,
                }
            )
        except Exception as e:
            log.info(f"{level:<12} ERROR: {str(e)[:40]}")

    return pd.DataFrame(results)


def run_individual_regressions(df, level_col, outcome_col, hq_scores, condition_name):
    """Baseline: Individual scipy.linregress on participant means."""
    log.info("--- BASELINE: Individual Regressions (scipy.linregress) ---")

    hq_scores = hq_scores.copy()
    hq_scores["HQ_z"] = (
        hq_scores["HQ_composite"] - hq_scores["HQ_composite"].mean()
    ) / hq_scores["HQ_composite"].std()

    part_means = (
        df.groupby(["participant", level_col])[outcome_col].mean().reset_index()
    )
    part_means = part_means.merge(hq_scores[["participant", "HQ_z"]], on="participant")

    levels = sorted(df[level_col].unique())
    results = []

    log.info("Individual Regressions (participant means):")
    log.info(
        f"{'Level':<12} {'r':<10} {'p-value':<10} {'Slope':<12} {'n':<8} {'Sig':<5}"
    )
    log.info(f"{'-' * 55}")

    for level in levels:
        level_data = part_means[part_means[level_col] == level]
        if len(level_data) < 10:
            continue
        slope, intercept, r, p, se = stats.linregress(
            level_data["HQ_z"], level_data[outcome_col]
        )
        sig_marker = "*" if p < 0.05 else ""
        log.info(
            f"{level:<12} {r:+.3f} {p:.4f} {slope:+.4f} {len(level_data):<8} {sig_marker}"
        )
        results.append(
            {
                "level": level,
                "method": "individual_regression",
                "r": r,
                "p_value": p,
                "slope": slope,
                "se": se,
                "intercept": intercept,
                "n_participants": len(level_data),
                "significant": p < 0.05,
            }
        )

    return pd.DataFrame(results)


def run_current_glmm_simple_slopes(df, level_col, outcome_col, condition_name):
    """Current approach: GLMM with pooled z-scoring (for weighted comparison)."""
    log.info("--- CURRENT: GLMM with Pooled Z-Scoring ---")

    df = df.copy()
    df["HQ_z"] = (df["HQ_composite"] - df["HQ_composite"].mean()) / df[
        "HQ_composite"
    ].std()
    df["outcome_z"] = (df[outcome_col] - df[outcome_col].mean()) / df[outcome_col].std()

    levels = sorted(df[level_col].unique())
    df["level_cat"] = pd.Categorical(
        df[level_col].astype(str), categories=[str(l) for l in levels]
    )

    model = smf.mixedlm(
        "outcome_z ~ HQ_z * C(level_cat)", data=df, groups=df["participant"]
    )
    result = model.fit(reml=True)

    hq_main = result.fe_params["HQ_z"]
    hq_main_se = result.bse["HQ_z"]
    hq_main_p = result.pvalues["HQ_z"]

    results = []

    log.info("Simple Slopes from GLMM (pooled z-scoring):")
    log.info(f"{'Level':<12} {'Coef':<12} {'SE':<10} {'p-value':<10} {'Sig':<5}")
    log.info(f"{'-' * 50}")

    ref_level = str(levels[0])
    sig_marker = "*" if hq_main_p < 0.05 else ""
    log.info(
        f"{ref_level:<12} {hq_main:+.4f} {hq_main_se:.4f} {hq_main_p:.4f} {sig_marker} (ref)"
    )
    results.append(
        {
            "level": ref_level,
            "method": "current_glmm",
            "coefficient": hq_main,
            "se": hq_main_se,
            "p_value": hq_main_p,
            "significant": hq_main_p < 0.05,
            "is_reference": True,
        }
    )

    for level in levels[1:]:
        level_str = str(level)
        interaction_term = f"HQ_z:C(level_cat)[T.{level_str}]"
        if interaction_term in result.fe_params:
            interaction_coef = result.fe_params[interaction_term]
            interaction_se = result.bse[interaction_term]
            simple_slope = hq_main + interaction_coef
            combined_se = np.sqrt(hq_main_se**2 + interaction_se**2)
            z_val = simple_slope / combined_se
            p_val = 2 * (1 - stats.norm.cdf(abs(z_val)))
            sig_marker = "*" if p_val < 0.05 else ""
            log.info(
                f"{level_str:<12} {simple_slope:+.4f} {combined_se:.4f} {p_val:.4f} {sig_marker}"
            )
            results.append(
                {
                    "level": level_str,
                    "method": "current_glmm",
                    "coefficient": simple_slope,
                    "se": combined_se,
                    "p_value": p_val,
                    "significant": p_val < 0.05,
                    "is_reference": False,
                }
            )

    return pd.DataFrame(results)


def create_weighted_comparison_figure(
    individual_results,
    weighted_results,
    separate_glmm_results,
    current_glmm_results,
    condition_name,
    output_path,
    outcome="error",
):
    """Create forest plot comparing all four methods."""
    outcome_lbl = _outcome_label(outcome)
    fig, ax = plt.subplots(figsize=(12, 8))
    levels = sorted(individual_results["level"].unique())

    method_colors = {
        "individual_regression": "#1f77b4",
        "weighted_participant_means": "#2ca02c",
        "separate_glmm": "#ff7f0e",
        "current_glmm": "#d62728",
    }
    method_labels = {
        "individual_regression": "Individual Reg (baseline)",
        "weighted_participant_means": "Weighted P-Means",
        "separate_glmm": "Separate GLMM per Level",
        "current_glmm": "Current GLMM (pooled z)",
    }

    y_positions = {}
    y = 0
    bar_height = 0.18

    for level in levels:
        y_positions[level] = {}
        for i, (method, df_method) in enumerate(
            [
                ("individual_regression", individual_results),
                ("weighted_participant_means", weighted_results),
                ("separate_glmm", separate_glmm_results),
                ("current_glmm", current_glmm_results),
            ]
        ):
            if df_method.empty:
                continue
            row = df_method[df_method["level"].astype(str) == str(level)]
            if len(row) == 0:
                continue
            row = row.iloc[0]
            coef = row.get("coefficient", row.get("slope", None))
            if coef is None:
                continue
            se = row.get("se", 0)
            if pd.isna(se):
                se = 0
            p_val = row["p_value"]
            y_pos = y + i * bar_height
            y_positions[level][method] = y_pos
            color = method_colors[method]
            alpha = 1.0 if p_val < 0.05 else 0.5
            ax.errorbar(
                coef,
                y_pos,
                xerr=se * 1.96,
                fmt="o",
                color=color,
                alpha=alpha,
                capsize=3,
                markersize=8,
            )
            if p_val < 0.05:
                ax.text(
                    coef + se * 1.96 + 0.005,
                    y_pos,
                    "*",
                    fontsize=14,
                    color=color,
                    va="center",
                    fontweight="bold",
                )
        y += 1.2

    for level in levels:
        if y_positions.get(level):
            mean_y = np.mean(list(y_positions[level].values()))
            ax.text(
                -0.15,
                mean_y,
                str(level),
                fontsize=12,
                va="center",
                ha="right",
                fontweight="bold",
            )

    legend_elements = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color,
            markersize=10,
            label=label,
        )
        for color, label in zip(method_colors.values(), method_labels.values())
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7)
    ax.set_xlabel(f"HQ Effect on {outcome_lbl} (coefficient)", fontsize=12)
    ax.set_title(
        f"{condition_name}: Method Comparison\n(* = p < .05, error bars = 95% CI)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def analyze_weighted_condition(
    df, hq_scores, config, output_dir, fig_dir, outcome="error", dry_run=False
):
    """Run all weighted approaches for a single condition and compare."""
    outcome_col = (
        config["error_col"] if outcome == "error" else config["confidence_col"]
    )
    outcome_lbl = _outcome_label(outcome)

    subset = df[config["filter"](df)].copy()
    subset = config["prepare"](subset)
    subset = subset.dropna(subset=["HQ_composite", outcome_col])

    log.info(f"{'=' * 80}")
    log.info(f"WEIGHTED ANALYSIS: {config['description']} [{outcome_lbl}]")
    log.info(f"Trials: {len(subset)}, Participants: {subset['participant'].nunique()}")

    if len(subset) < 100:
        log.info("Skipping: insufficient data (n < 100)")
        return None

    level_col = config["level_col"]
    condition_name = config["name"]

    individual_results = run_individual_regressions(
        subset, level_col, outcome_col, hq_scores, condition_name
    )
    weighted_results = run_weighted_regression_participant_means(
        subset, level_col, outcome_col, hq_scores, condition_name
    )
    separate_glmm_results = run_separate_glmms_per_level(
        subset, level_col, outcome_col, condition_name
    )
    wls_results = run_participant_aggregated_wls(
        subset, level_col, outcome_col, hq_scores, condition_name
    )
    robust_results = run_ols_robust_se(
        subset, level_col, outcome_col, hq_scores, condition_name
    )
    current_glmm_results = run_current_glmm_simple_slopes(
        subset, level_col, outcome_col, condition_name
    )

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        individual_results.to_csv(
            output_dir / f"individual_regression_{condition_name}.csv", index=False
        )
        weighted_results.to_csv(
            output_dir / f"weighted_participant_means_{condition_name}.csv", index=False
        )
        separate_glmm_results.to_csv(
            output_dir / f"separate_glmm_{condition_name}.csv", index=False
        )
        wls_results.to_csv(
            output_dir / f"wls_aggregated_{condition_name}.csv", index=False
        )
        robust_results.to_csv(
            output_dir / f"ols_robust_hc3_{condition_name}.csv", index=False
        )
        current_glmm_results.to_csv(
            output_dir / f"current_glmm_{condition_name}.csv", index=False
        )
        log.info("Saved CSVs to: %s", output_dir)

        fig_dir.mkdir(parents=True, exist_ok=True)
        create_weighted_comparison_figure(
            individual_results,
            weighted_results,
            separate_glmm_results,
            current_glmm_results,
            condition_name,
            fig_dir / "method_comparison.png",
            outcome=outcome,
        )

    return {
        "individual": individual_results,
        "weighted": weighted_results,
        "separate_glmm": separate_glmm_results,
        "wls_aggregated": wls_results,
        "ols_robust": robust_results,
        "current_glmm": current_glmm_results,
    }


# CONDITION CONFIGS


def get_condition_configs():
    """Return configuration for all conditions."""
    return {
        "egress_magnitude": {
            "name": "egress_magnitude",
            "level_col": "egress_magnitude",
            "error_col": "error_raw_directional",
            "confidence_col": "slider.response",
            "filter": lambda d: d["subcondition"] == "egress",
            "prepare": lambda d: d.assign(egress_magnitude=d["egress"].abs()),
            "reference_level": "4.5",
            "description": "Egress (combined magnitudes: |4.5|, |7.5|, |15|)",
            "fig_subdir": "egress",
        },
        "egress_signed": {
            "name": "egress_signed",
            "level_col": "egress",
            "error_col": "error_raw_directional",
            "confidence_col": "slider.response",
            "filter": lambda d: d["subcondition"] == "egress",
            "prepare": lambda d: d,
            "reference_level": None,
            "description": "Egress (signed: -15 to +15)",
            "fig_subdir": "egress",
        },
        "mass_size": {
            "name": "mass_size",
            "level_col": "mass",
            "error_col": "error_raw_directional",
            "confidence_col": "slider.response",
            "filter": lambda d: d["subcondition"] == "mass+size",
            "prepare": lambda d: d,
            "reference_level": "1.0",
            "description": "Mass+Size (mass ratio)",
            "fig_subdir": "mass+size",
        },
        "temporal": {
            "name": "temporal",
            "level_col": "temporal",
            "error_col": "abs_error_raw_directional",
            "confidence_col": "slider.response",
            "filter": lambda d: d["subcondition"] == "temporal",
            "prepare": lambda d: d,
            "reference_level": "1",
            "description": "Temporal (frames)",
            "fig_subdir": "temporal",
        },
        "overlap": {
            "name": "overlap",
            "level_col": "overlap",
            "error_col": "abs_error_raw_directional",
            "confidence_col": "slider.response",
            "filter": lambda d: d["subcondition"] == "overlap",
            "prepare": lambda d: d,
            "reference_level": "1.0",
            "description": "Overlap (ratio)",
            "fig_subdir": "overlap",
        },
    }


def main(
    conditions_to_run=None,
    outcome="error",
    zscore_method="pooled",
    both_methods=False,
    weighted=False,
    both_approaches=False,
    dry_run=False,
):
    """
    Main analysis function.

    Parameters
    ----------
    conditions_to_run : list or None
        List of condition names. If None, runs all.
    outcome : str
        'error', 'confidence', or 'both'
    zscore_method : str
        'pooled' or 'within'
    both_methods : bool
        If True, run both z-score methods and compare
    weighted : bool
        If True, run weighted GLMM approaches (heteroscedasticity correction)
    both_approaches : bool
        If True, run standard THEN weighted, compare
    dry_run : bool
        Preview without saving
    """
    outcomes_to_run = ["error", "confidence"] if outcome == "both" else [outcome]

    for current_outcome in outcomes_to_run:
        _run_for_outcome(
            current_outcome,
            conditions_to_run,
            zscore_method,
            both_methods,
            weighted,
            both_approaches,
            dry_run,
        )


def _run_for_outcome(
    outcome,
    conditions_to_run,
    zscore_method,
    both_methods,
    weighted,
    both_approaches,
    dry_run,
):
    """Run the full analysis pipeline for a single outcome variable."""
    outcome_lbl = _outcome_label(outcome)
    output_dir, weighted_output_dir = _get_output_dirs(outcome)
    std_fig_subdir, wt_fig_subdir = _get_fig_subdirs(outcome)

    log.info("12.2 GLMM: HQ × Level Interaction on %s", outcome_lbl)
    if weighted or both_approaches:
        log.info(
            "Mode: WEIGHTED (heteroscedasticity correction)"
            if weighted
            else "Mode: BOTH APPROACHES (standard + weighted)"
        )
    else:
        log.info("Model: outcome_z ~ HQ_z * C(level) + (1 | participant)")
        log.info("NOTE: Random intercept only (HQ is between-subjects)")

    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)

    if "HQ_composite" not in df.columns:
        df = df.merge(hq[["participant", "HQ_composite"]], on="participant", how="left")

    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    # Get configs
    all_configs = get_condition_configs()

    if conditions_to_run is None:
        conditions_to_run_resolved = list(all_configs.keys())
    else:
        conditions_to_run_resolved = conditions_to_run

    configs = {k: v for k, v in all_configs.items() if k in conditions_to_run_resolved}

    if not configs:
        log.info("No valid conditions specified.")
        return

    # Determine execution mode
    run_standard = not weighted or both_approaches
    run_weighted = weighted or both_approaches

    if run_standard:
        log.info(f"Running standard GLMM for: {', '.join(configs.keys())}")
        if both_methods:
            log.info("Running BOTH pooled and within-level z-scoring")
        else:
            log.info("Z-score method: %s", zscore_method)

    if run_weighted:
        log.info(f"Running weighted GLMM for: {', '.join(configs.keys())}")

    # Ensure output directories exist
    if not dry_run:
        if run_standard:
            output_dir.mkdir(parents=True, exist_ok=True)
        if run_weighted:
            weighted_output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # --- STANDARD GLMM ---
    if run_standard:
        for cond_name, config in configs.items():
            log.info(f"{'=' * 80}")
            log.info(f"CONDITION: {config['description']} [{outcome_lbl}]")

            if cond_name.startswith("egress_"):
                suffix = cond_name.replace("egress_", "")
                fig_dir = FIGURE_BASE / config["fig_subdir"] / std_fig_subdir / suffix
            else:
                fig_dir = FIGURE_BASE / config["fig_subdir"] / std_fig_subdir

            if both_methods:
                comparison = run_both_methods(df, config, outcome=outcome)
                all_results[cond_name] = comparison

                if not dry_run and comparison.get("pooled"):
                    fig_dir.mkdir(parents=True, exist_ok=True)
                    save_glmm_results(
                        comparison["pooled"], output_dir, f"{cond_name}_pooled"
                    )
                    if comparison.get("within"):
                        save_glmm_results(
                            comparison["within"], output_dir, f"{cond_name}_within"
                        )
                        save_method_comparison(comparison, output_dir, cond_name)
                    create_hq_level_interaction_figure(
                        comparison["pooled"],
                        f"{cond_name} (pooled)",
                        fig_dir / "hq_level_interaction_pooled.png",
                        outcome=outcome,
                    )
                    if comparison.get("within"):
                        create_hq_level_interaction_figure(
                            comparison["within"],
                            f"{cond_name} (within-level)",
                            fig_dir / "hq_level_interaction_within.png",
                            outcome=outcome,
                        )
                        create_method_comparison_figure(
                            comparison, cond_name, fig_dir / "method_comparison.png"
                        )
            else:
                result = analyze_single_condition(
                    df, config, outcome=outcome, zscore_method=zscore_method
                )
                all_results[cond_name] = result

                if not dry_run and result:
                    fig_dir.mkdir(parents=True, exist_ok=True)
                    save_glmm_results(result, output_dir, cond_name)
                    create_hq_level_interaction_figure(
                        result,
                        cond_name,
                        fig_dir / "hq_level_interaction.png",
                        outcome=outcome,
                    )

    # --- WEIGHTED GLMM ---
    weighted_results = {}
    if run_weighted:
        log.info(
            "WEIGHTED GLMM APPROACHES [%s] (heteroscedasticity correction)", outcome_lbl
        )

        for cond_name, config in configs.items():
            if cond_name.startswith("egress_"):
                suffix = cond_name.replace("egress_", "")
                fig_dir = FIGURE_BASE / config["fig_subdir"] / wt_fig_subdir / suffix
            else:
                fig_dir = FIGURE_BASE / config["fig_subdir"] / wt_fig_subdir

            result = analyze_weighted_condition(
                df,
                hq,
                config,
                weighted_output_dir,
                fig_dir,
                outcome=outcome,
                dry_run=dry_run,
            )
            weighted_results[cond_name] = result

    # Print summary
    log.info("SUMMARY [%s]", outcome_lbl)

    if run_standard:
        log.info("--- Standard GLMM [%s] ---", outcome_lbl)
        for cond_name, results in all_results.items():
            if both_methods:
                if results.get("pooled"):
                    p_pooled = results["pooled"]["result"].pvalues["HQ_z"]
                    p_within = (
                        results["within"]["result"].pvalues["HQ_z"]
                        if results.get("within")
                        else np.nan
                    )
                    consistency = results.get("consistency", "N/A")

                    log.info("%s:", cond_name)
                    log.info(
                        f"Pooled: HQ_z p = {p_pooled:.4f} {'*' if p_pooled < 0.05 else 'ns'}"
                    )
                    log.info(
                        f"Within: HQ_z p = {p_within:.4f} {'*' if p_within < 0.05 else 'ns'}"
                    )
                    log.info("Consistency: %s", consistency)
            else:
                if results:
                    p_val = results["result"].pvalues["HQ_z"]
                    sig_levels = results["simple_slopes"][
                        results["simple_slopes"]["significant"]
                    ]["level"].tolist()

                    log.info("%s:", cond_name)
                    log.info(
                        f"HQ_z main effect: p = {p_val:.4f} {'*' if p_val < 0.05 else 'ns'}"
                    )
                    log.info(
                        f"Significant at levels: {', '.join(sig_levels) if sig_levels else 'None'}"
                    )

    if run_weighted and weighted_results:
        log.info("--- Weighted GLMM [%s] ---", outcome_lbl)
        for cond_name, results in weighted_results.items():
            if results is None:
                continue
            log.info("%s:", cond_name)
            individual = results.get("individual", pd.DataFrame())
            for _, row in individual.iterrows():
                sig = "*" if row["significant"] else ""
                log.info(
                    f"Level {row['level']}: r={row['r']:+.3f}, p={row['p_value']:.3f}{sig}"
                )

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combined GLMM: standard + weighted approaches for HQ × Level on outcome (error or confidence)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 12.2_glmm_hq_outcome.py                              # Run all conditions, error (default)
  python 12.2_glmm_hq_outcome.py --outcome confidence         # Predict confidence instead
  python 12.2_glmm_hq_outcome.py --outcome both               # Run error then confidence
  python 12.2_glmm_hq_outcome.py --egress-mag                 # Egress magnitude only
  python 12.2_glmm_hq_outcome.py --within-level               # Use within-level z-scoring
  python 12.2_glmm_hq_outcome.py --both-methods               # Compare pooled vs within
  python 12.2_glmm_hq_outcome.py --weighted --all             # Weighted approaches, all conditions
  python 12.2_glmm_hq_outcome.py --both-approaches            # Standard + weighted comparison
  python 12.2_glmm_hq_outcome.py --outcome confidence --weighted --egress-mag  # Weighted confidence
  python 12.2_glmm_hq_outcome.py --dry-run                    # Preview mode

Approaches:
  Default:            Standard GLMM (outcome_z ~ HQ_z * C(level) + (1|participant))
  --weighted:         Weighted GLMM approaches (4 methods handling heteroscedasticity)
  --both-approaches:  Run standard THEN weighted, compare results
        """,
    )
    parser.add_argument(
        "--outcome",
        choices=["error", "confidence", "both"],
        default="error",
        help="Outcome variable (default: error)",
    )
    parser.add_argument(
        "--egress-mag", action="store_true", help="Run for egress magnitude"
    )
    parser.add_argument(
        "--egress-signed", action="store_true", help="Run for egress signed"
    )
    parser.add_argument("--mass-size", action="store_true", help="Run for mass+size")
    parser.add_argument("--temporal", action="store_true", help="Run for temporal")
    parser.add_argument("--overlap", action="store_true", help="Run for overlap")
    parser.add_argument("--all", action="store_true", help="Run all conditions")
    parser.add_argument(
        "--within-level", action="store_true", help="Use within-level z-scoring"
    )
    parser.add_argument(
        "--both-methods",
        action="store_true",
        help="Run both z-score methods and compare",
    )
    parser.add_argument(
        "--weighted", action="store_true", help="Run weighted GLMM approaches"
    )
    parser.add_argument(
        "--both-approaches",
        action="store_true",
        help="Run standard + weighted, compare",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")
    args = parser.parse_args()

    # Determine conditions
    conditions = []
    if args.egress_mag:
        conditions.append("egress_magnitude")
    if args.egress_signed:
        conditions.append("egress_signed")
    if args.mass_size:
        conditions.append("mass_size")
    if args.temporal:
        conditions.append("temporal")
    if args.overlap:
        conditions.append("overlap")

    if not conditions or args.all:
        conditions = None

    # Determine z-score method
    zscore_method = "within" if args.within_level else "pooled"

    main(
        conditions_to_run=conditions,
        outcome=args.outcome,
        zscore_method=zscore_method,
        both_methods=args.both_methods,
        weighted=args.weighted,
        both_approaches=args.both_approaches,
        dry_run=args.dry_run,
    )
