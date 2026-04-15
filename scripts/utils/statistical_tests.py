"""
Statistical Testing Module
===========================

Comprehensive statistical testing for human behavioral data analysis.

Key Functions:
--------------
- run_anova(): One-way, repeated measures, or mixed ANOVA
- run_posthoc_tests(): Pairwise comparisons with corrections
- compute_effect_size(): Cohen's d, eta-squared, partial eta-squared
- format_p_value(): Convert p-values to significance markers
- add_significance_bars(): Add significance brackets to plots

Author: AM
Last Updated: 2025-01-25
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from analysis_config import AnalysisConfig


def run_one_way_anova(
    df: pd.DataFrame, dv: str, iv: str, config: AnalysisConfig = None
) -> dict:
    """
    Run one-way ANOVA.

    Args:
        df: DataFrame containing data
        dv: Dependent variable (e.g., 'error_from_physics')
        iv: Independent variable (e.g., 'overlap', 'caps_group')
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with test results
    """
    if config is None:
        config = AnalysisConfig()

    # Get groups
    groups = df.groupby(iv)[dv].apply(list)

    # Run ANOVA
    F_stat, p_value = stats.f_oneway(*groups)

    # Compute eta-squared (effect size)
    grand_mean = df[dv].mean()
    ss_between = sum(
        len(group) * (np.mean(group) - grand_mean) ** 2 for group in groups
    )
    ss_total = sum((x - grand_mean) ** 2 for group in groups for x in group)
    eta_squared = ss_between / ss_total if ss_total > 0 else 0

    result = {
        "test": "one_way_anova",
        "dv": dv,
        "iv": iv,
        "F": F_stat,
        "p": p_value,
        "eta_squared": eta_squared,
        "n_groups": len(groups),
        "df_between": len(groups) - 1,
        "df_within": len(df) - len(groups),
        "significant": p_value < config.ALPHA,
        "sig_marker": config.get_significance_marker(p_value),
    }

    return result


def run_repeated_measures_anova(
    df: pd.DataFrame,
    dv: str,
    within_factor: str,
    subject_id: str = "participant",
    config: AnalysisConfig = None,
) -> dict:
    """
    Run repeated measures ANOVA using statsmodels (if available).

    Args:
        df: DataFrame containing data
        dv: Dependent variable
        within_factor: Within-subjects factor
        subject_id: Subject identifier column
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with test results
    """
    try:
        from statsmodels.stats.anova import AnovaRM

        if config is None:
            config = AnalysisConfig()

        # Run repeated measures ANOVA
        aovrm = AnovaRM(df, dv, subject_id, within=[within_factor])
        res = aovrm.fit()

        # Extract results
        anova_table = res.anova_table
        F_stat = anova_table["F Value"].iloc[0]
        p_value = anova_table["Pr > F"].iloc[0]

        result = {
            "test": "repeated_measures_anova",
            "dv": dv,
            "within_factor": within_factor,
            "F": F_stat,
            "p": p_value,
            "df_num": anova_table["Num DF"].iloc[0],
            "df_den": anova_table["Den DF"].iloc[0],
            "significant": p_value < config.ALPHA,
            "sig_marker": config.get_significance_marker(p_value),
            "anova_table": anova_table,
        }

        return result

    except ImportError:
        warnings.warn("statsmodels not installed. Falling back to one-way ANOVA.")
        return run_one_way_anova(df, dv, within_factor, config)


def run_mixed_anova(
    df: pd.DataFrame,
    dv: str,
    within_factor: str,
    between_factor: str,
    subject_id: str = "participant",
    config: AnalysisConfig = None,
) -> dict:
    """
    Run mixed ANOVA with one within-subjects and one between-subjects factor.

    Args:
        df: DataFrame containing data
        dv: Dependent variable
        within_factor: Within-subjects factor
        between_factor: Between-subjects factor
        subject_id: Subject identifier column
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with test results
    """
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        if config is None:
            config = AnalysisConfig()

        # Create formula
        formula = f"{dv} ~ C({between_factor}) * C({within_factor})"

        # Fit model
        model = ols(formula, data=df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)

        results = {
            "test": "mixed_anova",
            "dv": dv,
            "within_factor": within_factor,
            "between_factor": between_factor,
            "anova_table": anova_table,
        }

        # Extract main effects and interaction
        for factor in [
            between_factor,
            within_factor,
            f"C({between_factor}):C({within_factor})",
        ]:
            if factor in anova_table.index:
                F_stat = anova_table.loc[factor, "F"]
                p_value = anova_table.loc[factor, "PR(>F)"]
                results[factor] = {
                    "F": F_stat,
                    "p": p_value,
                    "significant": p_value < config.ALPHA,
                    "sig_marker": config.get_significance_marker(p_value),
                }

        return results

    except ImportError:
        warnings.warn("statsmodels not installed. Cannot run mixed ANOVA.")
        return None


def test_caps_interaction(
    df: pd.DataFrame,
    dv: str,
    subcondition_col: str,
    caps_col: str = "caps_group",
    config: AnalysisConfig = None,
) -> dict:
    """
    Test for interaction between subcondition value and CAPS group using 2-way ANOVA.

    This tests whether the effect of subcondition depends on CAPS group membership.

    Args:
        df: DataFrame containing data
        dv: Dependent variable (e.g., 'error_from_physics')
        subcondition_col: Column with subcondition values (e.g., 'overlap', 'mass')
        caps_col: Column with CAPS group labels
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with interaction test results including:
        - F-statistic, p-value, degrees of freedom
        - Significance marker
        - Formatted string for display
    """
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        if config is None:
            config = AnalysisConfig()

        # Filter to only rows with valid CAPS and subcondition data
        df_test = df[[subcondition_col, caps_col, dv]].dropna()

        if len(df_test) < 10:
            return {
                "test": "caps_interaction",
                "significant": False,
                "sig_marker": "ns",
                "error": "Insufficient data",
            }

        # Create formula for 2-way ANOVA
        formula = f"{dv} ~ C({subcondition_col}) * C({caps_col})"

        # Fit model
        model = ols(formula, data=df_test).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)

        # Extract interaction term
        interaction_term = f"C({subcondition_col}):C({caps_col})"

        if interaction_term in anova_table.index:
            F_stat = anova_table.loc[interaction_term, "F"]
            p_value = anova_table.loc[interaction_term, "PR(>F)"]
            df_num = anova_table.loc[interaction_term, "df"]
            df_den = anova_table.loc["Residual", "df"]

            sig_marker = config.get_significance_marker(p_value)
            significant = p_value < config.ALPHA

            # Format display string
            display_str = f"Interaction: F({df_num:.0f},{df_den:.0f}) = {F_stat:.3f}, p = {p_value:.4f} {sig_marker}"

            results = {
                "test": "caps_interaction",
                "dv": dv,
                "subcondition": subcondition_col,
                "caps_col": caps_col,
                "F": F_stat,
                "p": p_value,
                "df_num": df_num,
                "df_den": df_den,
                "significant": significant,
                "sig_marker": sig_marker,
                "display_str": display_str,
                "anova_table": anova_table,
            }
        else:
            results = {
                "test": "caps_interaction",
                "significant": False,
                "sig_marker": "ns",
                "error": "Interaction term not found in ANOVA table",
            }

        return results

    except ImportError:
        warnings.warn("statsmodels not installed. Cannot run interaction test.")
        return {
            "test": "caps_interaction",
            "significant": False,
            "sig_marker": "ns",
            "error": "statsmodels not installed",
        }
    except Exception as e:
        warnings.warn(f"Error running interaction test: {e!s}")
        return {
            "test": "caps_interaction",
            "significant": False,
            "sig_marker": "ns",
            "error": str(e),
        }


def test_pdi_interaction(
    df: pd.DataFrame,
    dv: str,
    subcondition_col: str,
    pdi_col: str = "pdi_group",
    config: AnalysisConfig = None,
) -> dict:
    """
    Test for interaction between subcondition value and PDI group using 2-way ANOVA.

    This tests whether the effect of subcondition depends on PDI group membership.

    Args:
        df: DataFrame containing data
        dv: Dependent variable (e.g., 'error_from_physics')
        subcondition_col: Column with subcondition values (e.g., 'overlap', 'mass')
        pdi_col: Column with PDI group labels
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with interaction test results including:
        - F-statistic, p-value, degrees of freedom
        - Significance marker
        - Formatted string for display
    """
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols

        if config is None:
            config = AnalysisConfig()

        # Filter to only rows with valid PDI and subcondition data
        df_test = df[[subcondition_col, pdi_col, dv]].dropna()

        if len(df_test) < 10:
            return {
                "test": "pdi_interaction",
                "significant": False,
                "sig_marker": "ns",
                "error": "Insufficient data",
            }

        # Create formula for 2-way ANOVA
        formula = f"{dv} ~ C({subcondition_col}) * C({pdi_col})"

        # Fit model
        model = ols(formula, data=df_test).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)

        # Extract interaction term
        interaction_term = f"C({subcondition_col}):C({pdi_col})"

        if interaction_term in anova_table.index:
            F_stat = anova_table.loc[interaction_term, "F"]
            p_value = anova_table.loc[interaction_term, "PR(>F)"]
            df_num = anova_table.loc[interaction_term, "df"]
            df_den = anova_table.loc["Residual", "df"]

            sig_marker = config.get_significance_marker(p_value)
            significant = p_value < config.ALPHA

            # Format display string
            display_str = f"Interaction: F({df_num:.0f},{df_den:.0f}) = {F_stat:.3f}, p = {p_value:.4f} {sig_marker}"

            results = {
                "test": "pdi_interaction",
                "dv": dv,
                "subcondition": subcondition_col,
                "pdi_col": pdi_col,
                "F": F_stat,
                "p": p_value,
                "df_num": df_num,
                "df_den": df_den,
                "significant": significant,
                "sig_marker": sig_marker,
                "display_str": display_str,
                "anova_table": anova_table,
            }
        else:
            results = {
                "test": "pdi_interaction",
                "significant": False,
                "sig_marker": "ns",
                "error": "Interaction term not found in ANOVA table",
            }

        return results

    except ImportError:
        warnings.warn("statsmodels not installed. Cannot run interaction test.")
        return {
            "test": "pdi_interaction",
            "significant": False,
            "sig_marker": "ns",
            "error": "statsmodels not installed",
        }
    except Exception as e:
        warnings.warn(f"Error running interaction test: {e!s}")
        return {
            "test": "pdi_interaction",
            "significant": False,
            "sig_marker": "ns",
            "error": str(e),
        }


def run_pairwise_ttests(
    df: pd.DataFrame,
    dv: str,
    groups: list,
    group_col: str,
    paired: bool = False,
    correction: str = "bonferroni",
    config: AnalysisConfig = None,
) -> pd.DataFrame:
    """
    Run pairwise t-tests with multiple comparison correction.

    Args:
        df: DataFrame containing data
        dv: Dependent variable
        groups: List of group values to compare
        group_col: Column containing group labels
        paired: Whether to use paired t-test
        correction: Correction method ('bonferroni', 'fdr_bh', 'none')
        config: AnalysisConfig instance

    Returns
    -------
        DataFrame with pairwise comparison results
    """
    if config is None:
        config = AnalysisConfig()

    results = []

    # Run all pairwise comparisons
    for i, group1 in enumerate(groups):
        for group2 in groups[i + 1 :]:
            data1 = df[df[group_col] == group1][dv].dropna()
            data2 = df[df[group_col] == group2][dv].dropna()

            if len(data1) > 0 and len(data2) > 0:
                if paired:
                    t_stat, p_value = stats.ttest_rel(data1, data2)
                else:
                    t_stat, p_value = stats.ttest_ind(data1, data2)

                # Compute Cohen's d
                pooled_std = np.sqrt(
                    (
                        (len(data1) - 1) * data1.std() ** 2
                        + (len(data2) - 1) * data2.std() ** 2
                    )
                    / (len(data1) + len(data2) - 2)
                )
                cohens_d = (
                    (data1.mean() - data2.mean()) / pooled_std if pooled_std > 0 else 0
                )

                results.append(
                    {
                        "group1": group1,
                        "group2": group2,
                        "mean1": data1.mean(),
                        "mean2": data2.mean(),
                        "mean_diff": data1.mean() - data2.mean(),
                        "t": t_stat,
                        "p": p_value,
                        "cohens_d": cohens_d,
                        "n1": len(data1),
                        "n2": len(data2),
                    }
                )

    results_df = pd.DataFrame(results)

    if len(results_df) == 0:
        return results_df

    # Apply correction
    if correction == "bonferroni":
        results_df["p_corrected"] = results_df["p"] * len(results_df)
        results_df["p_corrected"] = results_df["p_corrected"].clip(upper=1.0)
    elif correction == "fdr_bh":
        from statsmodels.stats.multitest import multipletests

        _, p_corrected, _, _ = multipletests(results_df["p"], method="fdr_bh")
        results_df["p_corrected"] = p_corrected
    else:
        results_df["p_corrected"] = results_df["p"]

    # Add significance markers
    results_df["significant"] = results_df["p_corrected"] < config.ALPHA
    results_df["sig_marker"] = results_df["p_corrected"].apply(
        config.get_significance_marker
    )

    return results_df


def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Compute Cohen's d effect size for two independent groups.

    Args:
        group1: Data from group 1
        group2: Data from group 2

    Returns
    -------
        Cohen's d value
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    # Cohen's d
    d = (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0

    return d


def compute_eta_squared(df: pd.DataFrame, dv: str, iv: str) -> float:
    """
    Compute eta-squared effect size for ANOVA.

    Args:
        df: DataFrame containing data
        dv: Dependent variable
        iv: Independent variable

    Returns
    -------
        Eta-squared value
    """
    grand_mean = df[dv].mean()
    groups = df.groupby(iv)[dv]

    # Between-group sum of squares
    ss_between = sum(
        len(group) * (group.mean() - grand_mean) ** 2 for _, group in groups
    )

    # Total sum of squares
    ss_total = sum((x - grand_mean) ** 2 for x in df[dv])

    eta_squared = ss_between / ss_total if ss_total > 0 else 0

    return eta_squared


def interpret_effect_size(
    effect_size: float, measure: str = "cohens_d", config: AnalysisConfig = None
) -> str:
    """
    Interpret effect size magnitude.

    Args:
        effect_size: Effect size value
        measure: Type of effect size ('cohens_d', 'eta_squared')
        config: AnalysisConfig instance

    Returns
    -------
        String interpretation ('small', 'medium', 'large')
    """
    if config is None:
        config = AnalysisConfig()

    if measure == "cohens_d":
        if abs(effect_size) < config.EFFECT_SIZE_SMALL:
            return "negligible"
        elif abs(effect_size) < config.EFFECT_SIZE_MEDIUM:
            return "small"
        elif abs(effect_size) < config.EFFECT_SIZE_LARGE:
            return "medium"
        else:
            return "large"
    elif measure == "eta_squared":
        if effect_size < 0.01:
            return "negligible"
        elif effect_size < 0.06:
            return "small"
        elif effect_size < 0.14:
            return "medium"
        else:
            return "large"
    else:
        return "unknown"


def format_p_value(p: float, show_exact: bool = False, decimal_places: int = 3) -> str:
    """
    Format p-value for reporting.

    Args:
        p: P-value
        show_exact: If True, show exact p-value; otherwise use threshold format
        decimal_places: Number of decimal places

    Returns
    -------
        Formatted p-value string
    """
    if show_exact:
        return f"p = {p:.{decimal_places}f}"
    else:
        if p < 0.001:
            return "p < 0.001"
        elif p < 0.01:
            return "p < 0.01"
        elif p < 0.05:
            return "p < 0.05"
        else:
            return f"p = {p:.{decimal_places}f}"


def get_significance_marker(p: float, config: AnalysisConfig = None) -> str:
    """
    Get significance marker (asterisks) for p-value.

    Args:
        p: P-value
        config: AnalysisConfig instance

    Returns
    -------
        Significance marker string
    """
    if config is None:
        config = AnalysisConfig()

    return config.get_significance_marker(p)


def add_significance_bar(
    ax,
    x1: float,
    x2: float,
    y: float,
    p_value: float,
    height: float = 0.02,
    config: AnalysisConfig = None,
):
    """
    Add significance bar to matplotlib axis.

    Args:
        ax: Matplotlib axis object
        x1: X-coordinate of left bar end
        x2: X-coordinate of right bar end
        y: Y-coordinate of bar
        p_value: P-value to display
        height: Height of bar ticks as fraction of plot height
        config: AnalysisConfig instance
    """
    if config is None:
        config = AnalysisConfig()

    # Get significance marker
    marker = get_significance_marker(p_value, config)

    if marker == "ns":
        return  # Don't draw non-significant comparisons

    # Draw horizontal line
    ax.plot([x1, x2], [y, y], "k-", linewidth=config.SIG_BRACKET_LINEWIDTH)

    # Draw vertical ticks
    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    tick_height = y_range * height

    ax.plot(
        [x1, x1], [y, y - tick_height], "k-", linewidth=config.SIG_BRACKET_LINEWIDTH
    )
    ax.plot(
        [x2, x2], [y, y - tick_height], "k-", linewidth=config.SIG_BRACKET_LINEWIDTH
    )

    # Add text
    ax.text(
        (x1 + x2) / 2,
        y,
        marker,
        ha="center",
        va="bottom",
        fontsize=config.SIG_MARKER_FONTSIZE,
    )


def add_significance_stars_above_bars(
    ax,
    x_positions: list[float],
    p_values: list[float],
    bar_heights: list[float],
    config: AnalysisConfig = None,
):
    """
    Add significance stars above bar plots.

    Args:
        ax: Matplotlib axis object
        x_positions: X-coordinates of bars
        p_values: P-values for each bar
        bar_heights: Heights of bars
        config: AnalysisConfig instance
    """
    if config is None:
        config = AnalysisConfig()

    for x, p, height in zip(x_positions, p_values, bar_heights):
        marker = get_significance_marker(p, config)

        if marker != "ns":
            y_offset = height * 0.05  # 5% above bar
            ax.text(
                x,
                height + y_offset,
                marker,
                ha="center",
                va="bottom",
                fontsize=config.SIG_MARKER_FONTSIZE,
            )


def run_comprehensive_tests(
    df: pd.DataFrame,
    dv: str,
    subconditions: list[str],
    caps_group_col: str = "caps_group",
    subject_id: str = "participant",
    config: AnalysisConfig = None,
) -> dict:
    """
    Run comprehensive suite of statistical tests.

    Args:
        df: DataFrame containing data
        dv: Dependent variable to analyze
        subconditions: List of subcondition variables
        caps_group_col: Column name for CAPS groups
        subject_id: Subject identifier column
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with all test results
    """
    if config is None:
        config = AnalysisConfig()

    results = {
        "dv": dv,
        "n_subjects": df[subject_id].nunique(),
        "n_trials": len(df),
        "tests": {},
    }

    print(f"\n--- Running comprehensive tests for {dv} ---")

    # 1. Main effects of each subcondition
    print("\n1. Main effects of subconditions:")
    for subcond in subconditions:
        if subcond in df.columns:
            anova_result = run_one_way_anova(df, dv, subcond, config)
            results["tests"][f"main_effect_{subcond}"] = anova_result

            print(
                f"   {subcond}: F({anova_result['df_between']},{anova_result['df_within']}) = {anova_result['F']:.3f}, "
                f"p = {anova_result['p']:.4f} {anova_result['sig_marker']}"
            )

    # 2. CAPS group comparison
    if caps_group_col in df.columns:
        print("\n2. CAPS group comparison:")
        caps_anova = run_one_way_anova(df, dv, caps_group_col, config)
        results["tests"]["caps_group_effect"] = caps_anova

        print(
            f"   CAPS groups: F({caps_anova['df_between']},{caps_anova['df_within']}) = {caps_anova['F']:.3f}, "
            f"p = {caps_anova['p']:.4f} {caps_anova['sig_marker']}"
        )

        # Post-hoc pairwise comparisons
        if caps_anova["significant"]:
            caps_groups = sorted(df[caps_group_col].dropna().unique())
            posthoc = run_pairwise_ttests(
                df,
                dv,
                caps_groups,
                caps_group_col,
                paired=False,
                correction="bonferroni",
                config=config,
            )
            results["tests"]["caps_group_posthoc"] = posthoc

            print("   Post-hoc comparisons (Bonferroni corrected):")
            for _, row in posthoc.iterrows():
                print(
                    f"     {row['group1']} vs {row['group2']}: "
                    f"t = {row['t']:.3f}, p = {row['p_corrected']:.4f} {row['sig_marker']}, "
                    f"d = {row['cohens_d']:.2f}"
                )

    return results


def aggregate_to_participant_means(
    df: pd.DataFrame,
    metric_col: str,
    subcond_col: str,
    group_col: str = None,
    participant_col: str = "participant",
) -> pd.DataFrame:
    """
    Aggregate trial-level data to participant means.

    This is essential for avoiding pseudoreplication when participants
    contribute multiple trials per condition.

    Args:
        df: DataFrame with trial-level data
        metric_col: Column with the dependent variable
        subcond_col: Column with subcondition levels (e.g., 'egress')
        group_col: Optional between-subjects grouping column (e.g., 'caps_group')
        participant_col: Column with participant identifier

    Returns
    -------
        DataFrame with participant-level means
    """
    group_by_cols = [participant_col, subcond_col]
    if group_col and group_col in df.columns:
        group_by_cols.append(group_col)

    # Aggregate to participant means
    agg_df = df.groupby(group_by_cols)[metric_col].mean().reset_index()
    agg_df.columns = group_by_cols + ["mean_" + metric_col]

    return agg_df


def run_mixed_anova_subcondition(
    df: pd.DataFrame,
    metric_col: str,
    subcond_col: str,
    group_col: str = "caps_group",
    participant_col: str = "participant",
    config: AnalysisConfig = None,
) -> dict:
    """
    Run mixed ANOVA for subcondition analysis.

    Tests:
    - Main effect of subcondition level (within-subjects)
    - Main effect of scale group (between-subjects)
    - Subcondition × group interaction

    Args:
        df: DataFrame with trial-level data
        metric_col: Column with the dependent variable
        subcond_col: Column with subcondition levels
        group_col: Between-subjects grouping column
        participant_col: Column with participant identifier
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with ANOVA results
    """
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import mixedlm
        from statsmodels.stats.anova import AnovaRM

        if config is None:
            config = AnalysisConfig()

        # Aggregate to participant means first
        agg_df = aggregate_to_participant_means(
            df, metric_col, subcond_col, group_col, participant_col
        )
        metric_mean_col = "mean_" + metric_col

        # Ensure we have data
        if len(agg_df) == 0:
            return {"error": "No data after aggregation"}

        # Get unique values
        subcond_values = sorted(agg_df[subcond_col].dropna().unique())
        n_levels = len(subcond_values)

        # Get sample sizes
        if group_col in agg_df.columns:
            group_ns = agg_df.groupby(group_col)[participant_col].nunique().to_dict()
        else:
            group_ns = {"all": agg_df[participant_col].nunique()}

        results = {
            "test": "mixed_anova_subcondition",
            "metric": metric_col,
            "subcondition": subcond_col,
            "group": group_col,
            "n_levels": n_levels,
            "levels": subcond_values,
            "group_ns": group_ns,
            "n_total": agg_df[participant_col].nunique(),
        }

        # Try running repeated measures ANOVA with between-subjects factor
        try:
            # Need balanced data for AnovaRM - pivot to wide format
            wide_df = agg_df.pivot_table(
                index=[participant_col, group_col]
                if group_col in agg_df.columns
                else [participant_col],
                columns=subcond_col,
                values=metric_mean_col,
            ).reset_index()

            # Drop participants with missing levels
            wide_df = wide_df.dropna()

            if len(wide_df) < 5:
                results["error"] = f"Insufficient complete cases ({len(wide_df)})"
                return results

            # Melt back for RM ANOVA
            id_vars = (
                [participant_col, group_col]
                if group_col in wide_df.columns
                else [participant_col]
            )
            melt_df = wide_df.melt(
                id_vars=id_vars, var_name=subcond_col, value_name=metric_mean_col
            )

            # Run repeated measures ANOVA
            aovrm = AnovaRM(
                melt_df, metric_mean_col, participant_col, within=[subcond_col]
            )
            rm_result = aovrm.fit()

            # Extract main effect of subcondition
            rm_table = rm_result.anova_table
            results["subcond_effect"] = {
                "F": rm_table["F Value"].iloc[0],
                "p": rm_table["Pr > F"].iloc[0],
                "df_num": rm_table["Num DF"].iloc[0],
                "df_den": rm_table["Den DF"].iloc[0],
                "sig_marker": config.get_significance_marker(
                    rm_table["Pr > F"].iloc[0]
                ),
            }

            # Run between-subjects test for group effect
            if group_col in melt_df.columns:
                # Aggregate across subcondition levels for group comparison
                group_means = (
                    melt_df.groupby([participant_col, group_col])[metric_mean_col]
                    .mean()
                    .reset_index()
                )

                groups = group_means[group_col].unique()
                if len(groups) == 2:
                    g1_data = group_means[group_means[group_col] == groups[0]][
                        metric_mean_col
                    ].values
                    g2_data = group_means[group_means[group_col] == groups[1]][
                        metric_mean_col
                    ].values

                    # Welch's t-test for unequal variances
                    t_stat, p_val = stats.ttest_ind(g1_data, g2_data, equal_var=False)

                    results["group_effect"] = {
                        "t": t_stat,
                        "p": p_val,
                        "n1": len(g1_data),
                        "n2": len(g2_data),
                        "mean1": np.mean(g1_data),
                        "mean2": np.mean(g2_data),
                        "cohens_d": compute_cohens_d(g1_data, g2_data),
                        "sig_marker": config.get_significance_marker(p_val),
                    }

            results["success"] = True

        except Exception as e:
            results["error"] = str(e)
            results["success"] = False

        return results

    except ImportError as e:
        return {"error": f"Missing dependency: {e}", "success": False}


def compute_linear_trend(
    df: pd.DataFrame,
    metric_col: str,
    subcond_col: str,
    participant_col: str = "participant",
    config: AnalysisConfig = None,
) -> dict:
    """
    Compute linear trend across subcondition levels.

    Uses correlation between subcondition level (numeric) and metric.

    Args:
        df: DataFrame with trial-level data
        metric_col: Column with the dependent variable
        subcond_col: Column with subcondition levels (must be numeric)
        participant_col: Column with participant identifier
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with trend statistics
    """
    if config is None:
        config = AnalysisConfig()

    # Aggregate to participant means
    agg_df = aggregate_to_participant_means(
        df, metric_col, subcond_col, None, participant_col
    )
    metric_mean_col = "mean_" + metric_col

    # Check that subcondition is numeric
    try:
        x_vals = pd.to_numeric(agg_df[subcond_col])
        y_vals = agg_df[metric_mean_col]
    except (ValueError, TypeError):
        return {"error": "Subcondition values are not numeric", "success": False}

    # Remove NaNs
    valid_mask = ~(x_vals.isna() | y_vals.isna())
    x_vals = x_vals[valid_mask].values
    y_vals = y_vals[valid_mask].values

    if len(x_vals) < 3:
        return {"error": "Insufficient data for trend analysis", "success": False}

    # Compute correlation and linear regression
    r, p_val = stats.pearsonr(x_vals, y_vals)
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_vals, y_vals)

    results = {
        "test": "linear_trend",
        "r": r,
        "r_squared": r**2,
        "p": p_val,
        "slope": slope,
        "intercept": intercept,
        "std_err": std_err,
        "n": len(x_vals),
        "sig_marker": config.get_significance_marker(p_val),
        "success": True,
    }

    return results


def run_hq_comparisons_by_level(
    df: pd.DataFrame,
    metric_col: str,
    subcond_col: str,
    group_col: str = "caps_group",
    participant_col: str = "participant",
    correction: str = "fdr_bh",
    config: AnalysisConfig = None,
) -> pd.DataFrame:
    """
    Run scale group comparisons at each subcondition level.

    Args:
        df: DataFrame with trial-level data
        metric_col: Column with the dependent variable
        subcond_col: Column with subcondition levels
        group_col: Between-subjects grouping column (e.g., 'caps_group')
        participant_col: Column with participant identifier
        correction: Multiple comparison correction method ('fdr_bh', 'bonferroni', 'none')
        config: AnalysisConfig instance

    Returns
    -------
        DataFrame with comparison results at each level
    """
    if config is None:
        config = AnalysisConfig()

    # Aggregate to participant means
    agg_df = aggregate_to_participant_means(
        df, metric_col, subcond_col, group_col, participant_col
    )
    metric_mean_col = "mean_" + metric_col

    if group_col not in agg_df.columns:
        return pd.DataFrame()

    # Get unique groups and levels
    groups = sorted(agg_df[group_col].dropna().unique())
    levels = sorted(agg_df[subcond_col].dropna().unique())

    if len(groups) != 2:
        return pd.DataFrame()  # Need exactly 2 groups for t-test

    results = []

    for level in levels:
        level_data = agg_df[agg_df[subcond_col] == level]

        g1_data = (
            level_data[level_data[group_col] == groups[0]][metric_mean_col]
            .dropna()
            .values
        )
        g2_data = (
            level_data[level_data[group_col] == groups[1]][metric_mean_col]
            .dropna()
            .values
        )

        if len(g1_data) >= 2 and len(g2_data) >= 2:
            # Welch's t-test for means (handles unequal variances)
            t_stat, p_val = stats.ttest_ind(g1_data, g2_data, equal_var=False)
            d = compute_cohens_d(g1_data, g2_data)

            # Levene's test for equality of variances
            # Uses median (Brown-Forsythe) for robustness to non-normality
            levene_stat, levene_p = stats.levene(g1_data, g2_data, center="median")

            # Compute variance ratio (effect size for variance difference)
            var1 = np.var(g1_data, ddof=1)
            var2 = np.var(g2_data, ddof=1)
            var_ratio = var1 / var2 if var2 > 0 else np.nan

            results.append(
                {
                    "level": level,
                    "comparison": f"{groups[0]} vs {groups[1]}",
                    "group1": groups[0],
                    "group2": groups[1],
                    "mean1": np.mean(g1_data),
                    "mean2": np.mean(g2_data),
                    "mean_diff": np.mean(g1_data) - np.mean(g2_data),
                    "var1": var1,
                    "var2": var2,
                    "var_ratio": var_ratio,
                    "n1": len(g1_data),
                    "n2": len(g2_data),
                    # Mean comparison (Welch's t-test)
                    "t": t_stat,
                    "p_raw": p_val,
                    "cohens_d": d,
                    # Variance comparison (Levene's test)
                    "levene_stat": levene_stat,
                    "levene_p_raw": levene_p,
                }
            )

    if len(results) == 0:
        return pd.DataFrame()

    results_df = pd.DataFrame(results)

    # Apply multiple comparison correction for MEANS (Welch's t-test)
    if correction == "fdr_bh" and len(results_df) > 1:
        from statsmodels.stats.multitest import multipletests

        _, p_corrected, _, _ = multipletests(results_df["p_raw"], method="fdr_bh")
        results_df["p_corrected"] = p_corrected
    elif correction == "bonferroni" and len(results_df) > 1:
        results_df["p_corrected"] = (results_df["p_raw"] * len(results_df)).clip(
            upper=1.0
        )
    else:
        results_df["p_corrected"] = results_df["p_raw"]

    # Apply multiple comparison correction for VARIANCES (Levene's test)
    if correction == "fdr_bh" and len(results_df) > 1:
        from statsmodels.stats.multitest import multipletests

        _, levene_p_corrected, _, _ = multipletests(
            results_df["levene_p_raw"], method="fdr_bh"
        )
        results_df["levene_p_corrected"] = levene_p_corrected
    elif correction == "bonferroni" and len(results_df) > 1:
        results_df["levene_p_corrected"] = (
            results_df["levene_p_raw"] * len(results_df)
        ).clip(upper=1.0)
    else:
        results_df["levene_p_corrected"] = results_df["levene_p_raw"]

    # Add significance markers for means
    results_df["sig_marker"] = results_df["p_corrected"].apply(
        config.get_significance_marker
    )
    results_df["significant"] = results_df["p_corrected"] < config.ALPHA

    # Add significance markers for variances
    results_df["levene_sig_marker"] = results_df["levene_p_corrected"].apply(
        config.get_significance_marker
    )
    results_df["levene_significant"] = results_df["levene_p_corrected"] < config.ALPHA

    return results_df


def run_all_pairwise_level_comparisons(
    df: pd.DataFrame,
    metric_col: str,
    subcond_col: str,
    participant_col: str = "participant",
    correction: str = "fdr_bh",
    config: AnalysisConfig = None,
) -> pd.DataFrame:
    """
    Run all pairwise comparisons between subcondition levels.

    Uses paired t-tests on participant means (since each participant
    experiences multiple levels).

    Args:
        df: DataFrame with trial-level data
        metric_col: Column with the dependent variable
        subcond_col: Column with subcondition levels
        participant_col: Column with participant identifier
        correction: Multiple comparison correction method
        config: AnalysisConfig instance

    Returns
    -------
        DataFrame with pairwise comparison results
    """
    if config is None:
        config = AnalysisConfig()

    # Aggregate to participant means
    agg_df = aggregate_to_participant_means(
        df, metric_col, subcond_col, None, participant_col
    )
    metric_mean_col = "mean_" + metric_col

    # Pivot to wide format for paired comparisons
    wide_df = agg_df.pivot_table(
        index=participant_col, columns=subcond_col, values=metric_mean_col
    )

    levels = sorted(wide_df.columns)

    if len(levels) < 2:
        return pd.DataFrame()

    results = []

    # All pairwise comparisons
    for i, level1 in enumerate(levels):
        for level2 in levels[i + 1 :]:
            # Get paired data (participants with both levels)
            paired_data = wide_df[[level1, level2]].dropna()

            if len(paired_data) >= 3:
                data1 = paired_data[level1].values
                data2 = paired_data[level2].values

                # Paired t-test
                t_stat, p_val = stats.ttest_rel(data1, data2)

                # Cohen's d for paired data
                diff = data1 - data2
                d = (
                    np.mean(diff) / np.std(diff, ddof=1)
                    if np.std(diff, ddof=1) > 0
                    else 0
                )

                results.append(
                    {
                        "level1": level1,
                        "level2": level2,
                        "comparison": f"{level1} vs {level2}",
                        "mean1": np.mean(data1),
                        "mean2": np.mean(data2),
                        "mean_diff": np.mean(data1) - np.mean(data2),
                        "n_pairs": len(paired_data),
                        "t": t_stat,
                        "p_raw": p_val,
                        "cohens_d": d,
                    }
                )

    if len(results) == 0:
        return pd.DataFrame()

    results_df = pd.DataFrame(results)

    # Apply multiple comparison correction
    if correction == "fdr_bh" and len(results_df) > 1:
        from statsmodels.stats.multitest import multipletests

        _, p_corrected, _, _ = multipletests(results_df["p_raw"], method="fdr_bh")
        results_df["p_corrected"] = p_corrected
    elif correction == "bonferroni" and len(results_df) > 1:
        results_df["p_corrected"] = (results_df["p_raw"] * len(results_df)).clip(
            upper=1.0
        )
    else:
        results_df["p_corrected"] = results_df["p_raw"]

    # Add significance markers
    results_df["sig_marker"] = results_df["p_corrected"].apply(
        config.get_significance_marker
    )
    results_df["significant"] = results_df["p_corrected"] < config.ALPHA

    return results_df


def run_subcondition_analysis(
    df: pd.DataFrame,
    metric_col: str,
    subcond_col: str,
    subcond_name: str,
    group_col: str = "caps_group",
    participant_col: str = "participant",
    correction: str = "fdr_bh",
    config: AnalysisConfig = None,
) -> dict:
    """
    Run comprehensive subcondition analysis.

    Orchestrates all statistical tests for one subcondition/metric combination:
    1. Mixed ANOVA (subcondition × HQ)
    2. Linear trend analysis
    3. HQ comparisons at each level
    4. All pairwise level comparisons

    Args:
        df: DataFrame with trial-level data
        metric_col: Column with the dependent variable
        subcond_col: Column with subcondition values (numeric)
        subcond_name: Name of the subcondition (for output)
        group_col: Between-subjects grouping column
        participant_col: Column with participant identifier
        correction: Multiple comparison correction method
        config: AnalysisConfig instance

    Returns
    -------
        Dictionary with all analysis results
    """
    if config is None:
        config = AnalysisConfig()

    results = {
        "subcondition": subcond_name,
        "metric": metric_col,
        "subcond_col": subcond_col,
    }

    # 1. Mixed ANOVA
    results["mixed_anova"] = run_mixed_anova_subcondition(
        df, metric_col, subcond_col, group_col, participant_col, config
    )

    # 2. Linear trend
    results["linear_trend"] = compute_linear_trend(
        df, metric_col, subcond_col, participant_col, config
    )

    # 3. HQ comparisons at each level
    results["hq_by_level"] = run_hq_comparisons_by_level(
        df, metric_col, subcond_col, group_col, participant_col, correction, config
    )

    # 4. All pairwise level comparisons
    results["pairwise_levels"] = run_all_pairwise_level_comparisons(
        df, metric_col, subcond_col, participant_col, correction, config
    )

    return results


if __name__ == "__main__":
    # Test statistical functions
    from analysis_config import AnalysisConfig

    config = AnalysisConfig()

    print("=" * 80)
    print("STATISTICAL TESTS MODULE TEST")
    print("=" * 80)

    # Generate sample data
    np.random.seed(42)
    n_subjects = 20
    n_trials_per_subject = 50

    df_test = pd.DataFrame(
        {
            "participant": np.repeat(range(n_subjects), n_trials_per_subject),
            "error_from_physics": np.random.randn(n_subjects * n_trials_per_subject)
            * 0.3
            + 0.1,
            "overlap": np.random.choice(
                [0.5, 0.75, 1.0, 1.25, 1.5], n_subjects * n_trials_per_subject
            ),
            "caps_group": np.repeat(
                np.random.choice(["low", "mid-low", "mid-high", "high"], n_subjects),
                n_trials_per_subject,
            ),
        }
    )

    # Test ANOVA
    print("\n1. Testing one-way ANOVA:")
    anova_result = run_one_way_anova(df_test, "error_from_physics", "overlap", config)
    print(
        f"   F = {anova_result['F']:.3f}, p = {anova_result['p']:.4f} {anova_result['sig_marker']}"
    )

    # Test pairwise comparisons
    print("\n2. Testing pairwise t-tests:")
    groups = sorted(df_test["caps_group"].unique())
    posthoc = run_pairwise_ttests(
        df_test, "error_from_physics", groups, "caps_group", config=config
    )
    print(f"   Completed {len(posthoc)} comparisons")

    # Test effect size
    print("\n3. Testing effect size calculations:")
    group1 = df_test[df_test["caps_group"] == "low"]["error_from_physics"].values
    group2 = df_test[df_test["caps_group"] == "high"]["error_from_physics"].values
    d = compute_cohens_d(group1, group2)
    print(f"   Cohen's d = {d:.3f} ({interpret_effect_size(d, 'cohens_d', config)})")

    print("\nTest complete!")
