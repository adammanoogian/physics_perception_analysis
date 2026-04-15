"""
PC-Based Regression Analysis
=============================

Regression models using principal components as predictors.

Advantages over raw metrics:
- No multicollinearity (PCs are orthogonal)
- Interpretable latent constructs
- No VIF issues

Pipeline:
1. Load data with PC scores (from 02.4c)
2. Select number of PCs to use
3. Run regression models (OLS/Mixed-effects)
4. Model comparison
5. Visualizations

Author: AM
Date: 2025-01-08
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.formula.api import ols
from statsmodels.regression.mixed_linear_model import MixedLM

warnings.filterwarnings("ignore")


# Output directories
OUTPUT_DIR = PROJECT_ROOT / "validation/outputs/statistics"
FIG_DIR = PROJECT_ROOT / "figures/v5/mouse_metrics/pc_regression"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fit_pc_model(df, dv, pc_list, group_var="participant", use_mixed=False):
    """
    Fit regression model using PCs as predictors.

    Args:
        df: DataFrame with PC scores and DV
        dv: Dependent variable name
        pc_list: List of PC column names (e.g., ['PC1', 'PC2', 'PC3'])
        group_var: Grouping variable for mixed effects
        use_mixed: Whether to use mixed-effects model

    Returns
    -------
        Fitted model object
    """
    # Create formula
    formula = f"{dv} ~ {' + '.join(pc_list)}"

    # Check if all required columns exist
    required_cols = [dv] + pc_list + [group_var]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"   Missing columns: {missing_cols}")
        return None

    # Clean data
    df_clean = df[[dv] + pc_list + [group_var]].dropna().reset_index(drop=True)

    if len(df_clean) < 20:
        print(f"   Insufficient data: {len(df_clean)} rows")
        return None

    # Check if we should use mixed effects
    n_participants = df_clean[group_var].nunique()
    trials_per_participant = df_clean.groupby(group_var).size().mean()

    # Use OLS if insufficient structure for mixed effects
    if n_participants < 10 or trials_per_participant < 2 or not use_mixed:
        try:
            model = ols(formula, df_clean)
            result = model.fit()
            result._is_ols = True
            result._df_clean = df_clean
            return result
        except Exception as e:
            print(f"   Error fitting OLS: {e}")
            return None

    # Try mixed-effects
    try:
        model = MixedLM.from_formula(formula, df_clean, groups=df_clean[group_var])
        result = model.fit(reml=True, method="lbfgs")
        result._is_ols = False
        result._df_clean = df_clean

        # Check for singular covariance
        if hasattr(result, "cov_re") and np.isclose(result.cov_re, 0, atol=1e-6):
            print("   Singular random effects, using OLS instead")
            model = ols(formula, df_clean)
            result = model.fit()
            result._is_ols = True
            result._df_clean = df_clean

        return result
    except Exception as e:
        print(f"   Mixed-effects failed ({e}), using OLS")
        try:
            model = ols(formula, df_clean)
            result = model.fit()
            result._is_ols = True
            result._df_clean = df_clean
            return result
        except Exception as e2:
            print(f"   Error fitting OLS: {e2}")
            return None


def forward_pc_selection(
    df, dv, max_pcs=10, group_var="participant", aic_threshold=2.0
):
    """
    Forward selection: Add PCs one at a time, keep if improves AIC by threshold.

    Returns
    -------
        (selected_pcs, selection_path)
    """
    available_pcs = [f"PC{i}" for i in range(1, max_pcs + 1) if f"PC{i}" in df.columns]

    selected_pcs = []
    selection_path = []

    print(f"\n   Forward PC selection (max {len(available_pcs)} PCs)...")

    # Start with first PC (intercept-only model doesn't work with formula API)
    first_model = fit_pc_model(df, dv, [available_pcs[0]], group_var, use_mixed=False)
    if first_model is None:
        return [], []

    selected_pcs = [available_pcs[0]]
    current_aic = first_model.aic
    print(
        f"   Step 1: Added {available_pcs[0]}, AIC = {current_aic:.2f}, R² = {first_model.rsquared:.3f}"
    )

    selection_path.append(
        {
            "step": 1,
            "added": available_pcs[0],
            "pcs_included": selected_pcs.copy(),
            "AIC": current_aic,
            "R2": first_model.rsquared,
        }
    )

    for step in range(2, len(available_pcs) + 1):
        best_aic = current_aic
        best_pc = None
        best_model = None

        # Try adding each remaining PC
        for pc in available_pcs:
            if pc in selected_pcs:
                continue

            test_pcs = selected_pcs + [pc]
            test_model = fit_pc_model(df, dv, test_pcs, group_var, use_mixed=False)

            if test_model is None:
                continue

            if test_model.aic < best_aic:
                best_aic = test_model.aic
                best_pc = pc
                best_model = test_model

        # If no improvement (or improvement < threshold), stop
        aic_improvement = current_aic - best_aic
        if best_pc is None or aic_improvement < aic_threshold:
            if best_pc is None:
                print(f"   Step {step}: No valid models, stopping")
            else:
                print(
                    f"   Step {step}: AIC improvement ({aic_improvement:.2f}) < threshold ({aic_threshold}), stopping"
                )
            break

        # Add best PC
        selected_pcs.append(best_pc)
        current_aic = best_aic

        selection_path.append(
            {
                "step": step,
                "added": best_pc,
                "pcs_included": selected_pcs.copy(),
                "AIC": current_aic,
                "R2": best_model.rsquared,
            }
        )

        print(
            f"   Step {step}: Added {best_pc}, AIC = {current_aic:.2f}, R² = {best_model.rsquared:.3f}"
        )

    print(f"   Final: {len(selected_pcs)} PCs selected")

    return selected_pcs, selection_path


def extract_model_summary(model, model_name="Model"):
    """
    Extract model statistics.
    """
    if model is None:
        return None

    summary_df = pd.DataFrame(
        {
            "model": model_name,
            "predictor": model.params.index,
            "coefficient": model.params.values,
            "std_err": model.bse.values,
            "t_value": model.tvalues.values,
            "p_value": model.pvalues.values,
            "ci_lower": model.conf_int()[0].values,
            "ci_upper": model.conf_int()[1].values,
        }
    )

    summary_df["sig"] = summary_df["p_value"].apply(
        lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    )

    return summary_df


def plot_coefficient_forest(model_summary, dv_name, output_path):
    """
    Forest plot of PC coefficients.
    """
    data = model_summary[model_summary["predictor"] != "Intercept"].copy()

    if len(data) == 0:
        return

    data = data.sort_values("coefficient")

    fig, ax = plt.subplots(figsize=(10, max(6, len(data) * 0.5)))

    y_pos = np.arange(len(data))

    # Plot coefficients with error bars (one at a time for color control)
    for i, row in enumerate(data.itertuples()):
        color = "red" if row.p_value < 0.05 else "gray"
        ax.errorbar(
            row.coefficient,
            i,
            xerr=[[row.coefficient - row.ci_lower], [row.ci_upper - row.coefficient]],
            fmt="o",
            markersize=10,
            capsize=5,
            capthick=2,
            linewidth=2,
            color=color,
        )

    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data["predictor"], fontsize=11)
    ax.set_xlabel("Coefficient (95% CI)", fontsize=12)
    ax.set_title(
        f"PC Regression Coefficients: {dv_name}", fontsize=14, fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.3)

    # Add p-values
    for i, row in enumerate(data.itertuples()):
        if row.sig:
            ax.text(
                row.ci_upper + 0.02,
                i,
                row.sig,
                va="center",
                fontsize=12,
                color="red",
                fontweight="bold",
            )
        ax.text(
            row.ci_upper + 0.15,
            i,
            f"p={row.p_value:.3f}",
            va="center",
            fontsize=9,
            color="black",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def plot_model_comparison(results_df, output_path):
    """
    Compare models with different numbers of PCs.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    x = results_df["n_pcs"]

    # Plot 1: AIC comparison
    ax = axes[0, 0]
    ax.plot(x, results_df["AIC"], "o-", linewidth=2, markersize=8, color="steelblue")
    ax.set_xlabel("Number of PCs", fontsize=12)
    ax.set_ylabel("AIC (lower is better)", fontsize=12)
    ax.set_title("Model Selection: AIC", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)

    # Mark minimum
    min_idx = results_df["AIC"].idxmin()
    ax.scatter(
        results_df.loc[min_idx, "n_pcs"],
        results_df.loc[min_idx, "AIC"],
        s=200,
        color="red",
        marker="*",
        zorder=5,
        label="Best AIC",
    )
    ax.legend()

    # Plot 2: R² comparison
    ax = axes[0, 1]
    ax.plot(x, results_df["R2"], "o-", linewidth=2, markersize=8, color="green")
    ax.set_xlabel("Number of PCs", fontsize=12)
    ax.set_ylabel("R² (higher is better)", fontsize=12)
    ax.set_title("Model Selection: R²", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.set_ylim([0, results_df["R2"].max() * 1.1])

    # Mark maximum
    max_idx = results_df["R2"].idxmax()
    ax.scatter(
        results_df.loc[max_idx, "n_pcs"],
        results_df.loc[max_idx, "R2"],
        s=200,
        color="red",
        marker="*",
        zorder=5,
        label="Best R²",
    )
    ax.legend()

    # Plot 3: BIC comparison (if available)
    ax = axes[1, 0]
    if "BIC" in results_df.columns:
        ax.plot(x, results_df["BIC"], "o-", linewidth=2, markersize=8, color="purple")
        ax.set_xlabel("Number of PCs", fontsize=12)
        ax.set_ylabel("BIC (lower is better)", fontsize=12)
        ax.set_title("Model Selection: BIC", fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3)

        # Mark minimum
        min_idx_bic = results_df["BIC"].idxmin()
        ax.scatter(
            results_df.loc[min_idx_bic, "n_pcs"],
            results_df.loc[min_idx_bic, "BIC"],
            s=200,
            color="red",
            marker="*",
            zorder=5,
            label="Best BIC",
        )
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "BIC not available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Model Selection: BIC (N/A)", fontsize=13, fontweight="bold")

    # Plot 4: Adjusted R² comparison (if available)
    ax = axes[1, 1]
    if "Adj_R2" in results_df.columns or "R2_adj" in results_df.columns:
        adj_r2_col = "Adj_R2" if "Adj_R2" in results_df.columns else "R2_adj"
        ax.plot(
            x, results_df[adj_r2_col], "o-", linewidth=2, markersize=8, color="orange"
        )
        ax.set_xlabel("Number of PCs", fontsize=12)
        ax.set_ylabel("Adjusted R² (higher is better)", fontsize=12)
        ax.set_title("Model Selection: Adjusted R²", fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3)

        # Mark maximum
        max_idx_adj = results_df[adj_r2_col].idxmax()
        ax.scatter(
            results_df.loc[max_idx_adj, "n_pcs"],
            results_df.loc[max_idx_adj, adj_r2_col],
            s=200,
            color="red",
            marker="*",
            zorder=5,
            label="Best Adj R²",
        )
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "Adjusted R² not available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title(
            "Model Selection: Adjusted R² (N/A)", fontsize=13, fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def plot_predicted_vs_actual(model, dv, output_path):
    """
    Predicted vs actual scatter plot.
    """
    df_clean = model._df_clean
    predictions = model.fittedvalues
    actual = df_clean[dv]

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(actual, predictions, alpha=0.4, s=30, color="steelblue")

    # Perfect prediction line
    min_val = min(actual.min(), predictions.min())
    max_val = max(actual.max(), predictions.max())
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect prediction",
    )

    # R²
    r2 = model.rsquared

    ax.set_xlabel(f"Actual {dv}", fontsize=12)
    ax.set_ylabel(f"Predicted {dv}", fontsize=12)
    ax.set_title(
        f"Predicted vs Actual: {dv}\nR² = {r2:.3f}", fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def main():
    print("=" * 100)
    print("PC-BASED REGRESSION ANALYSIS")
    print("=" * 100)

    # 1. LOAD DATA WITH PCS
    print("\n1. Loading data with PC scores...")

    data_path = OUTPUT_DIR / "mouse_metrics_with_pcs.csv"
    if not data_path.exists():
        print(f"   ERROR: PC data not found at {data_path}")
        print("   Please run 02.4c_pca_analysis.py first")
        return

    df = pd.read_csv(data_path)
    print(f"   Loaded: {len(df)} trials")

    # Check available PCs
    pc_cols = [col for col in df.columns if col.startswith("PC") and col[2:].isdigit()]
    print(f"   Available PCs: {len(pc_cols)} ({', '.join(pc_cols[:10])}...)")

    # Check DVs
    dvs = ["abs_error_from_physics", "error_from_physics"]
    available_dvs = [dv for dv in dvs if dv in df.columns]
    print(f"   Dependent variables: {', '.join(available_dvs)}")

    # 2. MODEL SELECTION
    print("\n" + "=" * 100)
    print("MODEL SELECTION")
    print("=" * 100)

    all_results = []

    for dv in available_dvs:
        print(f"\n{'-' * 100}")
        print(f"DEPENDENT VARIABLE: {dv}")
        print(f"{'-' * 100}")

        # Forward selection
        selected_pcs, selection_path = forward_pc_selection(df, dv, max_pcs=10)

        # Save selection path
        selection_df = pd.DataFrame(selection_path)
        selection_df["dv"] = dv
        selection_df.to_csv(OUTPUT_DIR / f"pc_selection_path_{dv}.csv", index=False)

        if len(selected_pcs) == 0:
            print("   No PCs selected, skipping...")
            continue

        # 3. FIT FINAL MODEL
        print(
            f"\n   Fitting final model with {len(selected_pcs)} PCs: {', '.join(selected_pcs)}"
        )

        final_model = fit_pc_model(df, dv, selected_pcs, use_mixed=False)

        if final_model is None:
            print("   ERROR: Could not fit final model")
            continue

        # Model statistics
        print("\n   FINAL MODEL RESULTS:")
        print(f"     Model type: {'OLS' if final_model._is_ols else 'Mixed-effects'}")
        print(f"     AIC: {final_model.aic:.2f}")
        print(f"     BIC: {final_model.bic:.2f}")
        print(f"     R²: {final_model.rsquared:.3f}")
        print(f"     Adj. R²: {final_model.rsquared_adj:.3f}")
        print(
            f"     F-statistic: {final_model.fvalue:.2f}, p={final_model.f_pvalue:.4f}"
        )

        # Extract coefficients
        model_summary = extract_model_summary(final_model, dv)
        print("\n   Coefficients:")
        print(
            model_summary[
                ["predictor", "coefficient", "std_err", "t_value", "p_value", "sig"]
            ].to_string(index=False)
        )

        # Save
        model_summary.to_csv(
            OUTPUT_DIR / f"pc_regression_coefficients_{dv}.csv", index=False
        )

        # Store results
        all_results.append(
            {
                "dv": dv,
                "n_pcs": len(selected_pcs),
                "pcs": ", ".join(selected_pcs),
                "AIC": final_model.aic,
                "BIC": final_model.bic,
                "R2": final_model.rsquared,
                "R2_adj": final_model.rsquared_adj,
                "F_stat": final_model.fvalue,
                "F_pvalue": final_model.f_pvalue,
            }
        )

        # 4. VISUALIZATIONS
        print("\n   Creating visualizations...")

        # Coefficient forest plot
        plot_coefficient_forest(
            model_summary, dv, FIG_DIR / f"pc_coefficients_{dv}.png"
        )

        # Predicted vs actual
        plot_predicted_vs_actual(
            final_model, dv, FIG_DIR / f"pc_predicted_vs_actual_{dv}.png"
        )

        # Model comparison (if we tested multiple)
        if len(selection_path) > 1:
            comparison_df = pd.DataFrame(selection_path)
            # Add n_pcs column
            comparison_df["n_pcs"] = comparison_df["pcs_included"].apply(len)
            plot_model_comparison(
                comparison_df, FIG_DIR / f"pc_model_comparison_{dv}.png"
            )

    # 5. COMPARE MULTIPLE PC MODELS
    print("\n" + "=" * 100)
    print("COMPARING PC MODELS (1-10 PCs)")
    print("=" * 100)

    for dv in available_dvs:
        print(f"\n{dv}:")

        comparison_results = []

        for n_pcs in range(1, 11):
            pcs = [f"PC{i}" for i in range(1, n_pcs + 1)]

            # Check if all PCs exist
            if not all(pc in df.columns for pc in pcs):
                break

            model = fit_pc_model(df, dv, pcs, use_mixed=False)

            if model is None:
                continue

            comparison_results.append(
                {
                    "n_pcs": n_pcs,
                    "AIC": model.aic,
                    "BIC": model.bic,
                    "R2": model.rsquared,
                    "R2_adj": model.rsquared_adj,
                }
            )

            print(f"   {n_pcs} PCs: R²={model.rsquared:.3f}, AIC={model.aic:.2f}")

        # Save comparison
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df.to_csv(OUTPUT_DIR / f"pc_model_comparison_{dv}.csv", index=False)

        # Plot
        plot_model_comparison(
            comparison_df, FIG_DIR / f"pc_model_comparison_1to10_{dv}.png"
        )

    # 6. SUMMARY
    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)

    results_df = pd.DataFrame(all_results)
    print("\nFinal Models Summary:")
    print(results_df.to_string(index=False))

    results_df.to_csv(OUTPUT_DIR / "pc_regression_summary.csv", index=False)

    print("\nOutputs saved to:")
    print(f"  - Statistics: {OUTPUT_DIR}")
    print(f"  - Figures: {FIG_DIR}")

    print("\nFiles created:")
    for f in OUTPUT_DIR.glob("pc_*.csv"):
        print(f"  - {f.name}")
    for f in FIG_DIR.glob("*.png"):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
