#!/usr/bin/env python3
"""Heteroscedasticity diagnostics for GLMM models testing HQ x level interactions.

Runs Levene's test, Bartlett's test, variance ratios, residual plots, and Q-Q plots
to assess whether pooled vs within-level z-scoring is appropriate.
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
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")

DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "glmm_diagnostics"
)
FIGURE_BASE = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"


# DIAGNOSTIC FUNCTIONS


def compute_variance_by_level(df, level_col, error_col):
    """
    Compute variance statistics for each level.

    Returns DataFrame with:
    - level, n, mean, std, variance, sem, min, max
    """
    stats_list = []
    levels = sorted(df[level_col].dropna().unique())

    for level in levels:
        subset = df[df[level_col] == level][error_col].dropna()

        if len(subset) > 0:
            stats_list.append(
                {
                    "level": level,
                    "n": len(subset),
                    "mean": subset.mean(),
                    "std": subset.std(),
                    "variance": subset.var(),
                    "sem": subset.sem(),
                    "min": subset.min(),
                    "max": subset.max(),
                    "iqr": np.percentile(subset, 75) - np.percentile(subset, 25),
                }
            )

    return pd.DataFrame(stats_list)


def run_levene_test(df, level_col, error_col):
    """
    Run Levene's test for equality of variances across levels.

    Levene's test is robust to departures from normality.

    Returns
    -------
    - statistic: F-test statistic
    - p_value: p-value
    - interpretation: string describing result
    """
    levels = sorted(df[level_col].dropna().unique())
    groups = [df[df[level_col] == level][error_col].dropna().values for level in levels]

    # Remove empty groups
    groups = [g for g in groups if len(g) > 0]

    if len(groups) < 2:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
            "interpretation": "Insufficient groups",
        }

    stat, p_val = stats.levene(*groups)

    if p_val < 0.001:
        interpretation = "Severe heteroscedasticity (p < .001)"
    elif p_val < 0.01:
        interpretation = "Moderate heteroscedasticity (p < .01)"
    elif p_val < 0.05:
        interpretation = "Mild heteroscedasticity (p < .05)"
    else:
        interpretation = "Homoscedasticity assumption holds (p >= .05)"

    return {
        "statistic": stat,
        "p_value": p_val,
        "interpretation": interpretation,
        "n_groups": len(groups),
        "n_total": sum(len(g) for g in groups),
    }


def run_bartlett_test(df, level_col, error_col):
    """
    Run Bartlett's test for equality of variances across levels.

    Bartlett's test assumes normality and is more powerful when data is normal,
    but less robust to non-normality than Levene's.

    Returns dict with statistic, p_value, interpretation
    """
    levels = sorted(df[level_col].dropna().unique())
    groups = [df[df[level_col] == level][error_col].dropna().values for level in levels]
    groups = [g for g in groups if len(g) > 0]

    if len(groups) < 2:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
            "interpretation": "Insufficient groups",
        }

    stat, p_val = stats.bartlett(*groups)

    if p_val < 0.001:
        interpretation = "Severe heteroscedasticity (p < .001)"
    elif p_val < 0.01:
        interpretation = "Moderate heteroscedasticity (p < .01)"
    elif p_val < 0.05:
        interpretation = "Mild heteroscedasticity (p < .05)"
    else:
        interpretation = "Homoscedasticity assumption holds (p >= .05)"

    return {"statistic": stat, "p_value": p_val, "interpretation": interpretation}


def compute_variance_ratios(variance_df):
    """
    Compute variance ratios between levels.

    Returns DataFrame with:
    - max_to_min_ratio: Largest variance / smallest variance
    - interpretation based on common thresholds
    """
    if len(variance_df) == 0:
        return {"max_to_min_ratio": np.nan, "interpretation": "No data"}

    variances = variance_df["variance"].dropna()
    if len(variances) < 2:
        return {"max_to_min_ratio": np.nan, "interpretation": "Insufficient levels"}

    max_var = variances.max()
    min_var = variances.min()

    if min_var == 0:
        return {
            "max_to_min_ratio": np.inf,
            "interpretation": "Zero variance in one level",
        }

    ratio = max_var / min_var

    # Standard thresholds for variance ratios
    if ratio < 2:
        interpretation = "Acceptable (ratio < 2:1)"
    elif ratio < 4:
        interpretation = "Borderline (ratio 2:1 - 4:1)"
    else:
        interpretation = "Severe (ratio > 4:1) - consider alternative methods"

    return {
        "max_to_min_ratio": ratio,
        "max_variance_level": variance_df.loc[variances.idxmax(), "level"],
        "min_variance_level": variance_df.loc[variances.idxmin(), "level"],
        "interpretation": interpretation,
    }


def run_normality_tests(df, level_col, error_col):
    """
    Run Shapiro-Wilk normality tests for each level.

    Returns DataFrame with level, statistic, p_value, normal (bool)
    """
    results = []
    levels = sorted(df[level_col].dropna().unique())

    for level in levels:
        subset = df[df[level_col] == level][error_col].dropna()

        if len(subset) < 3:
            results.append(
                {
                    "level": level,
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "normal": np.nan,
                    "n": len(subset),
                }
            )
            continue

        # Shapiro-Wilk has sample size limits; subsample if needed
        if len(subset) > 5000:
            subset = subset.sample(n=5000, random_state=42)

        stat, p_val = stats.shapiro(subset)

        results.append(
            {
                "level": level,
                "statistic": stat,
                "p_value": p_val,
                "normal": p_val >= 0.05,
                "n": len(subset),
            }
        )

    return pd.DataFrame(results)


def extract_residuals(df, level_col, error_col):
    """
    Fit GLMM and extract residuals for diagnostic plots.

    Model: error_z ~ HQ_z * C(level) + (1|participant)

    Returns DataFrame with:
    - fitted values
    - residuals
    - level
    - HQ_z
    """
    df = df.copy()

    # Z-score predictors (pooled)
    df["HQ_z"] = (df["HQ_composite"] - df["HQ_composite"].mean()) / df[
        "HQ_composite"
    ].std()
    df["error_z"] = (df[error_col] - df[error_col].mean()) / df[error_col].std()

    # Ensure level is categorical
    levels = sorted(df[level_col].unique())
    df["level_cat"] = pd.Categorical(
        df[level_col].astype(str), categories=[str(l) for l in levels]
    )

    # Fit model
    try:
        model = smf.mixedlm(
            "error_z ~ HQ_z * C(level_cat)", data=df, groups=df["participant"]
        )
        result = model.fit(reml=True)

        # Extract fitted values and residuals
        df["fitted"] = result.fittedvalues
        df["residuals"] = result.resid

        return df[
            [
                "participant",
                level_col,
                "level_cat",
                "HQ_z",
                "error_z",
                "fitted",
                "residuals",
            ]
        ]

    except Exception as e:
        log.info("Model fitting failed: %s", e)
        return None


def compare_zscore_methods(df, level_col, error_col):
    """
    Run GLMM with both pooled and within-level z-scoring.

    Compares:
    1. Pooled z-scoring (current): error_z = (error - mean) / std (all data)
    2. Within-level z-scoring: error_z = (error - level_mean) / level_std

    Returns dict with model comparison results.
    """
    df = df.copy()

    # Z-score HQ (always pooled - it's between-subjects)
    df["HQ_z"] = (df["HQ_composite"] - df["HQ_composite"].mean()) / df[
        "HQ_composite"
    ].std()

    # Method 1: Pooled z-scoring
    df["error_z_pooled"] = (df[error_col] - df[error_col].mean()) / df[error_col].std()

    # Method 2: Within-level z-scoring
    df["error_z_within"] = df.groupby(level_col)[error_col].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )

    # Ensure level is categorical
    levels = sorted(df[level_col].unique())
    df["level_cat"] = pd.Categorical(
        df[level_col].astype(str), categories=[str(l) for l in levels]
    )

    results = {}

    # Fit pooled model
    try:
        model_pooled = smf.mixedlm(
            "error_z_pooled ~ HQ_z * C(level_cat)", data=df, groups=df["participant"]
        )
        result_pooled = model_pooled.fit(reml=True)
        results["pooled"] = {
            "HQ_z_coef": result_pooled.fe_params["HQ_z"],
            "HQ_z_pval": result_pooled.pvalues["HQ_z"],
            "HQ_z_se": result_pooled.bse["HQ_z"],
            "aic": result_pooled.aic if hasattr(result_pooled, "aic") else np.nan,
            "bic": result_pooled.bic if hasattr(result_pooled, "bic") else np.nan,
            "converged": result_pooled.converged,
            "model": result_pooled,
        }
    except Exception as e:
        log.info("Pooled model failed: %s", e)
        results["pooled"] = None

    # Fit within-level model
    try:
        model_within = smf.mixedlm(
            "error_z_within ~ HQ_z * C(level_cat)", data=df, groups=df["participant"]
        )
        result_within = model_within.fit(reml=True)
        results["within"] = {
            "HQ_z_coef": result_within.fe_params["HQ_z"],
            "HQ_z_pval": result_within.pvalues["HQ_z"],
            "HQ_z_se": result_within.bse["HQ_z"],
            "aic": result_within.aic if hasattr(result_within, "aic") else np.nan,
            "bic": result_within.bic if hasattr(result_within, "bic") else np.nan,
            "converged": result_within.converged,
            "model": result_within,
        }
    except Exception as e:
        log.info("Within-level model failed: %s", e)
        results["within"] = None

    return results


# VISUALIZATION FUNCTIONS


def plot_variance_by_level(variance_df, condition_name, output_path):
    """
    Bar plot showing SD at each level with variance ratio annotation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Variance Diagnostics: {condition_name}", fontsize=14, fontweight="bold"
    )

    # Left: Bar plot of SD by level
    ax = axes[0]
    x = range(len(variance_df))
    bars = ax.bar(
        x, variance_df["std"], color="steelblue", edgecolor="black", alpha=0.8
    )

    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in variance_df["level"]], rotation=45, ha="right")
    ax.set_xlabel("Level")
    ax.set_ylabel("Standard Deviation")
    ax.set_title("SD by Level")

    # Add n labels on bars
    for i, (bar, n) in enumerate(zip(bars, variance_df["n"])):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"n={n}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Right: Variance ratio visualization
    ax = axes[1]
    variance_ratios = compute_variance_ratios(variance_df)

    # Create a simple variance ratio comparison
    max_level = variance_ratios.get("max_variance_level", "N/A")
    min_level = variance_ratios.get("min_variance_level", "N/A")
    ratio = variance_ratios.get("max_to_min_ratio", np.nan)

    ax.bar(
        [0, 1], [1, ratio], color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.8
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Min Var\n({min_level})", f"Max Var\n({max_level})"])
    ax.set_ylabel("Variance Ratio (relative to min)")
    ax.set_title(f"Variance Ratio: {ratio:.2f}:1")

    # Add threshold lines
    ax.axhline(y=2, color="orange", linestyle="--", label="Borderline (2:1)")
    ax.axhline(y=4, color="red", linestyle="--", label="Severe (4:1)")
    ax.legend(loc="upper right", fontsize=9)

    # Add interpretation
    interp = variance_ratios.get("interpretation", "")
    ax.text(
        0.5,
        0.95,
        interp,
        transform=ax.transAxes,
        fontsize=10,
        ha="center",
        va="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def plot_levene_results(levene_results, bartlett_results, condition_name, output_path):
    """
    Visualization of Levene's and Bartlett's test results.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        f"Variance Equality Tests: {condition_name}", fontsize=14, fontweight="bold"
    )

    # Create comparison table
    data = [
        [
            "Levene's Test",
            levene_results["statistic"],
            levene_results["p_value"],
            levene_results["interpretation"],
        ],
        [
            "Bartlett's Test",
            bartlett_results["statistic"],
            bartlett_results["p_value"],
            bartlett_results["interpretation"],
        ],
    ]

    # Hide axis
    ax.axis("off")

    # Create table
    table = ax.table(
        cellText=[[d[0], f"{d[1]:.3f}", f"{d[2]:.4f}", d[3]] for d in data],
        colLabels=["Test", "Statistic", "p-value", "Interpretation"],
        cellLoc="center",
        loc="center",
        colWidths=[0.2, 0.15, 0.15, 0.5],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2)

    # Color cells based on p-value
    for i, row in enumerate(data):
        p_val = row[2]
        if p_val < 0.001:
            color = "#ffcccc"  # Light red
        elif p_val < 0.05:
            color = "#fff3cd"  # Light yellow
        else:
            color = "#d4edda"  # Light green

        for j in range(4):
            table[(i + 1, j)].set_facecolor(color)

    # Add note
    ax.text(
        0.5,
        0.1,
        "Note: Levene's test is robust to non-normality;\n"
        "Bartlett's test assumes normality but is more powerful when data is normal.",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def plot_residual_diagnostics(residual_df, condition_name, output_path):
    """
    Q-Q plots and residual vs fitted plots by level.
    """
    if residual_df is None:
        log.info("No residual data available for plotting")
        return

    levels = sorted(residual_df["level_cat"].unique())
    n_levels = len(levels)

    fig, axes = plt.subplots(2, n_levels, figsize=(4 * n_levels, 8))
    fig.suptitle(
        f"Residual Diagnostics: {condition_name}", fontsize=14, fontweight="bold"
    )

    if n_levels == 1:
        axes = axes.reshape(2, 1)

    for i, level in enumerate(levels):
        subset = residual_df[residual_df["level_cat"] == level]

        # Top row: Q-Q plots
        ax = axes[0, i]
        stats.probplot(subset["residuals"].dropna(), dist="norm", plot=ax)
        ax.set_title(f"Level {level}")
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")

        # Bottom row: Residuals vs Fitted
        ax = axes[1, i]
        ax.scatter(subset["fitted"], subset["residuals"], alpha=0.3, s=10)
        ax.axhline(y=0, color="red", linestyle="--")
        ax.set_xlabel("Fitted Values")
        ax.set_ylabel("Residuals")
        ax.set_title(f"Level {level}")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def plot_error_distributions(df, level_col, error_col, condition_name, output_path):
    """
    Violin plots + KDE overlays showing error distributions by level.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Error Distributions by Level: {condition_name}",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Violin plot
    ax = axes[0]
    levels = sorted(df[level_col].dropna().unique())
    df_plot = df[df[level_col].isin(levels)].copy()
    df_plot["level_str"] = df_plot[level_col].astype(str)

    sns.violinplot(
        data=df_plot,
        x="level_str",
        y=error_col,
        ax=ax,
        palette="coolwarm",
        cut=0,
        inner="box",
        order=[str(l) for l in levels],
    )
    ax.set_xlabel("Level")
    ax.set_ylabel("Error")
    ax.set_title("Violin Plots (with embedded boxplots)")
    ax.tick_params(axis="x", rotation=45)

    # Right: KDE overlay
    ax = axes[1]
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(levels)))

    for level, color in zip(levels, colors):
        subset = df[df[level_col] == level][error_col].dropna()
        if len(subset) > 10:
            sns.kdeplot(subset, ax=ax, label=f"{level}", color=color, linewidth=2)

    ax.set_xlabel("Error")
    ax.set_ylabel("Density")
    ax.set_title("KDE Overlays")
    ax.legend(title="Level", loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def plot_zscore_comparison(comparison_results, condition_name, output_path):
    """
    Compare GLMM results between pooled and within-level z-scoring.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Z-Score Method Comparison: {condition_name}", fontsize=14, fontweight="bold"
    )

    # Extract results
    pooled = comparison_results.get("pooled")
    within = comparison_results.get("within")

    if pooled is None and within is None:
        fig.text(
            0.5, 0.5, "Model fitting failed", ha="center", va="center", fontsize=14
        )
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    # Left: Coefficient comparison
    ax = axes[0]
    methods = []
    coefs = []
    ses = []
    pvals = []

    if pooled:
        methods.append("Pooled")
        coefs.append(pooled["HQ_z_coef"])
        ses.append(pooled["HQ_z_se"])
        pvals.append(pooled["HQ_z_pval"])

    if within:
        methods.append("Within-Level")
        coefs.append(within["HQ_z_coef"])
        ses.append(within["HQ_z_se"])
        pvals.append(within["HQ_z_pval"])

    x = range(len(methods))
    ax.bar(
        x,
        coefs,
        yerr=[s * 1.96 for s in ses],
        capsize=5,
        color=["steelblue", "coral"][: len(methods)],
        edgecolor="black",
        alpha=0.8,
    )
    ax.axhline(y=0, color="gray", linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("HQ_z Coefficient")
    ax.set_title("HQ Effect (Reference Level)")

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
        ax.text(
            i,
            coef + 0.02 * np.sign(coef),
            f"p={pval:.3f} {sig}",
            ha="center",
            va="bottom" if coef >= 0 else "top",
            fontsize=10,
        )

    # Right: Summary table
    ax = axes[1]
    ax.axis("off")

    table_data = []
    cols = ["Metric", "Pooled", "Within-Level"]

    if pooled and within:
        table_data = [
            [
                "HQ_z Coefficient",
                f"{pooled['HQ_z_coef']:.4f}",
                f"{within['HQ_z_coef']:.4f}",
            ],
            ["HQ_z SE", f"{pooled['HQ_z_se']:.4f}", f"{within['HQ_z_se']:.4f}"],
            [
                "HQ_z p-value",
                f"{pooled['HQ_z_pval']:.4f}",
                f"{within['HQ_z_pval']:.4f}",
            ],
            ["Converged", str(pooled["converged"]), str(within["converged"])],
        ]

    table = ax.table(
        cellText=table_data,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        colWidths=[0.4, 0.3, 0.3],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Color significant p-values
    for i, row in enumerate(table_data):
        if "p-value" in row[0]:
            for j, val in enumerate(row[1:], 1):
                try:
                    p = float(val)
                    if p < 0.05:
                        table[(i + 1, j)].set_facecolor("#d4edda")
                except:
                    pass

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# MAIN ANALYSIS


def run_diagnostics(df, level_col, error_col, condition_name, fig_dir, dry_run=False):
    """
    Run all diagnostics for a single condition.

    Returns dict with all diagnostic results.
    """
    log.info(f"{'=' * 80}")
    log.info("DIAGNOSTICS: %s", condition_name)
    log.info("Level column: %s, Error column: %s", level_col, error_col)

    results = {"condition": condition_name}

    # 1. Variance by level
    log.info("1. Computing variance by level...")
    variance_df = compute_variance_by_level(df, level_col, error_col)
    results["variance_by_level"] = variance_df
    log.info(variance_df.to_string(index=False))

    # 2. Variance ratios
    log.info("2. Computing variance ratios...")
    variance_ratios = compute_variance_ratios(variance_df)
    results["variance_ratios"] = variance_ratios
    log.info(f"Max/Min ratio: {variance_ratios['max_to_min_ratio']:.2f}")
    log.info(f"Interpretation: {variance_ratios['interpretation']}")

    # 3. Levene's test
    log.info("3. Running Levene's test...")
    levene = run_levene_test(df, level_col, error_col)
    results["levene"] = levene
    log.info(f"F = {levene['statistic']:.3f}, p = {levene['p_value']:.4f}")
    log.info(f"{levene['interpretation']}")

    # 4. Bartlett's test
    log.info("4. Running Bartlett's test...")
    bartlett = run_bartlett_test(df, level_col, error_col)
    results["bartlett"] = bartlett
    log.info(f"Chi2 = {bartlett['statistic']:.3f}, p = {bartlett['p_value']:.4f}")
    log.info(f"{bartlett['interpretation']}")

    # 5. Normality tests
    log.info("5. Running normality tests (Shapiro-Wilk)...")
    normality = run_normality_tests(df, level_col, error_col)
    results["normality"] = normality
    n_normal = normality["normal"].sum()
    n_total = len(normality)
    log.info("%s/%s levels pass normality test (p >= .05)", n_normal, n_total)

    # 6. Extract residuals
    log.info("6. Extracting model residuals...")
    residual_df = extract_residuals(df, level_col, error_col)
    results["residuals"] = residual_df
    if residual_df is not None:
        log.info(f"Extracted {len(residual_df)} residual values")

    # 7. Compare z-score methods
    log.info("7. Comparing z-score methods...")
    zscore_comparison = compare_zscore_methods(df, level_col, error_col)
    results["zscore_comparison"] = zscore_comparison

    if zscore_comparison.get("pooled") and zscore_comparison.get("within"):
        pooled_p = zscore_comparison["pooled"]["HQ_z_pval"]
        within_p = zscore_comparison["within"]["HQ_z_pval"]
        pooled_sig = pooled_p < 0.05
        within_sig = within_p < 0.05

        log.info(f"Pooled:  HQ_z p = {pooled_p:.4f} {'*' if pooled_sig else 'ns'}")
        log.info(f"Within:  HQ_z p = {within_p:.4f} {'*' if within_sig else 'ns'}")

        if pooled_sig == within_sig:
            log.info("Conclusion: Results CONSISTENT across methods")
            results["consistency"] = "CONSISTENT"
        else:
            log.warning("Results DIFFER between methods!")
            results["consistency"] = "INCONSISTENT"

    # Create plots
    if not dry_run:
        fig_dir.mkdir(parents=True, exist_ok=True)

        # Variance by level
        plot_variance_by_level(
            results["variance_by_level"],
            condition_name,
            fig_dir / "variance_by_level.png",
        )

        # Levene's test results
        plot_levene_results(
            results["levene"],
            results["bartlett"],
            condition_name,
            fig_dir / "levene_bartlett.png",
        )

        # Residual diagnostics
        if results["residuals"] is not None:
            plot_residual_diagnostics(
                results["residuals"], condition_name, fig_dir / "residual_qq.png"
            )

        # Error distributions
        plot_error_distributions(
            df,
            level_col,
            error_col,
            condition_name,
            fig_dir / "error_distributions.png",
        )

        # Z-score method comparison
        plot_zscore_comparison(
            results["zscore_comparison"],
            condition_name,
            fig_dir / "zscore_comparison.png",
        )

    return results


def save_diagnostic_results(all_results, output_path):
    """
    Save diagnostic results to CSV.
    """
    rows = []

    for condition, results in all_results.items():
        row = {
            "condition": condition,
            "variance_ratio": results["variance_ratios"].get(
                "max_to_min_ratio", np.nan
            ),
            "variance_interpretation": results["variance_ratios"].get(
                "interpretation", ""
            ),
            "levene_statistic": results["levene"].get("statistic", np.nan),
            "levene_p": results["levene"].get("p_value", np.nan),
            "levene_interpretation": results["levene"].get("interpretation", ""),
            "bartlett_statistic": results["bartlett"].get("statistic", np.nan),
            "bartlett_p": results["bartlett"].get("p_value", np.nan),
            "bartlett_interpretation": results["bartlett"].get("interpretation", ""),
            "consistency": results.get("consistency", ""),
        }

        # Add z-score comparison
        zscore = results.get("zscore_comparison", {})
        if zscore.get("pooled"):
            row["pooled_HQ_coef"] = zscore["pooled"]["HQ_z_coef"]
            row["pooled_HQ_p"] = zscore["pooled"]["HQ_z_pval"]
        if zscore.get("within"):
            row["within_HQ_coef"] = zscore["within"]["HQ_z_coef"]
            row["within_HQ_p"] = zscore["within"]["HQ_z_pval"]

        rows.append(row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(output_path, index=False)
    log.info("Saved: %s", output_path)


def get_condition_config():
    """Return configuration for all conditions."""
    return {
        "egress_magnitude": {
            "filter": lambda d: d["subcondition"] == "egress",
            "level_col": "egress_magnitude",
            "error_col": "error_raw_directional",
            "prepare": lambda d: d.assign(egress_magnitude=d["egress"].abs()),
            "fig_subdir": "egress",
        },
        "egress_signed": {
            "filter": lambda d: d["subcondition"] == "egress",
            "level_col": "egress",
            "error_col": "error_raw_directional",
            "prepare": lambda d: d,
            "fig_subdir": "egress",
        },
        "mass_size": {
            "filter": lambda d: d["subcondition"] == "mass+size",
            "level_col": "mass",
            "error_col": "error_raw_directional",
            "prepare": lambda d: d,
            "fig_subdir": "mass+size",
        },
        "temporal": {
            "filter": lambda d: d["subcondition"] == "temporal",
            "level_col": "temporal",
            "error_col": "abs_error_raw_directional",
            "prepare": lambda d: d,
            "fig_subdir": "temporal",
        },
        "overlap": {
            "filter": lambda d: d["subcondition"] == "overlap",
            "level_col": "overlap",
            "error_col": "abs_error_raw_directional",
            "prepare": lambda d: d,
            "fig_subdir": "overlap",
        },
    }


def main(conditions_to_run=None, dry_run=False):
    """
    Main analysis function.

    Parameters
    ----------
    conditions_to_run : list or None
        List of condition names to run. If None, runs all.
    dry_run : bool
        Preview without saving files
    """
    log.info("12.1 GLMM HETEROSCEDASTICITY DIAGNOSTICS")

    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)

    # Merge HQ scores
    if "HQ_composite" not in df.columns:
        df = df.merge(hq[["participant", "HQ_composite"]], on="participant", how="left")

    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    # Get condition configs
    all_conditions = get_condition_config()

    # Filter to requested conditions
    if conditions_to_run is None:
        conditions_to_run = list(all_conditions.keys())

    conditions = {k: v for k, v in all_conditions.items() if k in conditions_to_run}

    if not conditions:
        log.info("No valid conditions specified.")
        return

    log.info(f"Running diagnostics for: {', '.join(conditions.keys())}")

    # Ensure output directory exists
    if not dry_run:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for cond_name, config in conditions.items():
        # Filter and prepare data
        subset = df[config["filter"](df)].copy()
        subset = config["prepare"](subset)
        subset = subset.dropna(subset=["HQ_composite", config["error_col"]])

        if len(subset) < 100:
            log.info(f"Skipping {cond_name}: insufficient data (n={len(subset)})")
            continue

        # Determine figure output directory
        # Use condition-specific subfolder for egress variants
        if cond_name.startswith("egress_"):
            suffix = cond_name.replace("egress_", "")
            fig_dir = FIGURE_BASE / config["fig_subdir"] / "glmm_diagnostics" / suffix
        else:
            fig_dir = FIGURE_BASE / config["fig_subdir"] / "glmm_diagnostics"

        # Run diagnostics
        results = run_diagnostics(
            subset,
            config["level_col"],
            config["error_col"],
            cond_name,
            fig_dir,
            dry_run=dry_run,
        )
        all_results[cond_name] = results

    # Save summary results
    if not dry_run and all_results:
        save_diagnostic_results(
            all_results, OUTPUT_DIR / "glmm_variance_diagnostics.csv"
        )

    # Print summary
    log.info("SUMMARY")

    for cond_name, results in all_results.items():
        vr = results["variance_ratios"]
        lev = results["levene"]
        consistency = results.get("consistency", "N/A")

        log.info("%s:", cond_name)
        log.info(
            f"Variance ratio: {vr['max_to_min_ratio']:.2f}:1 - {vr['interpretation']}"
        )
        log.info(f"Levene's test: F = {lev['statistic']:.2f}, p = {lev['p_value']:.4f}")
        log.info("Z-score methods: %s", consistency)

    # Decision guidance
    log.info("DECISION GUIDANCE")

    for cond_name, results in all_results.items():
        ratio = results["variance_ratios"]["max_to_min_ratio"]
        levene_p = results["levene"]["p_value"]

        log.info("%s:", cond_name)

        if ratio < 2 and levene_p >= 0.05:
            log.info(
                "RECOMMENDATION: Keep pooled z-scoring (heteroscedasticity is mild)"
            )
        elif ratio < 4 or levene_p >= 0.01:
            log.info("RECOMMENDATION: Run both methods, report consistency")
        else:
            log.info(
                "RECOMMENDATION: Use within-level z-scoring (heteroscedasticity is severe)"
            )
            log.info("OR implement Bayesian GLMM with level-specific sigma")

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GLMM Heteroscedasticity Diagnostics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 12.1_glmm_assumption_checks.py                  # Run all conditions
  python 12.1_glmm_assumption_checks.py --egress-mag    # Egress magnitude only
  python 12.1_glmm_assumption_checks.py --egress-signed # Egress signed only
  python 12.1_glmm_assumption_checks.py --mass-size     # Mass+Size only
  python 12.1_glmm_assumption_checks.py --temporal      # Temporal only
  python 12.1_glmm_assumption_checks.py --overlap       # Overlap only
  python 12.1_glmm_assumption_checks.py --dry-run       # Preview mode
        """,
    )
    parser.add_argument(
        "--egress-mag",
        action="store_true",
        help="Run for egress magnitude (|4.5|, |7.5|, |15|)",
    )
    parser.add_argument(
        "--egress-signed",
        action="store_true",
        help="Run for egress signed (-15 to +15)",
    )
    parser.add_argument(
        "--mass-size", action="store_true", help="Run for mass+size condition"
    )
    parser.add_argument(
        "--temporal", action="store_true", help="Run for temporal condition"
    )
    parser.add_argument(
        "--overlap", action="store_true", help="Run for overlap condition"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run for all conditions (default if none specified)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without saving files"
    )
    args = parser.parse_args()

    # Determine which conditions to run
    conditions_to_run = []
    if args.egress_mag:
        conditions_to_run.append("egress_magnitude")
    if args.egress_signed:
        conditions_to_run.append("egress_signed")
    if args.mass_size:
        conditions_to_run.append("mass_size")
    if args.temporal:
        conditions_to_run.append("temporal")
    if args.overlap:
        conditions_to_run.append("overlap")

    # If no specific conditions or --all, run all
    if not conditions_to_run or args.all:
        conditions_to_run = None  # None means all

    main(conditions_to_run=conditions_to_run, dry_run=args.dry_run)
