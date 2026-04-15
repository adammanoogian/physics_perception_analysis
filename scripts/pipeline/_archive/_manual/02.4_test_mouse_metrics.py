"""
Statistical Testing for Mouse Movement Metrics
================================================

Runs comprehensive statistical tests to identify significant predictors:
1. Condition effects (ANOVA/Kruskal-Wallis)
2. Scale correlations (Pearson/Spearman)
3. Performance correlations

Author: AM
Date: 2025-01-08
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def test_condition_effects(df, metric, grouping_col):
    """
    Test if metric varies by condition using Kruskal-Wallis (non-parametric ANOVA).

    Returns: (statistic, p_value, effect_size, n_groups)
    """
    # Remove NaN values
    df_clean = df[[metric, grouping_col]].dropna()

    if len(df_clean) < 10:
        return np.nan, np.nan, np.nan, 0

    # Get groups
    groups = df_clean[grouping_col].unique()
    if len(groups) < 2:
        return np.nan, np.nan, np.nan, len(groups)

    # Extract data for each group
    group_data = [df_clean[df_clean[grouping_col] == g][metric].values for g in groups]

    # Filter out empty groups
    group_data = [g for g in group_data if len(g) > 0]

    if len(group_data) < 2:
        return np.nan, np.nan, np.nan, len(group_data)

    # Kruskal-Wallis test (non-parametric)
    try:
        statistic, p_value = stats.kruskal(*group_data)

        # Effect size: epsilon-squared (for Kruskal-Wallis)
        n = len(df_clean)
        k = len(group_data)
        epsilon_sq = (statistic - k + 1) / (n - k) if n > k else np.nan

        return statistic, p_value, epsilon_sq, len(groups)
    except:
        return np.nan, np.nan, np.nan, len(groups)


def test_correlation(df, metric1, metric2, method="spearman"):
    """
    Test correlation between two metrics.

    Returns: (correlation, p_value, n)
    """
    df_clean = df[[metric1, metric2]].dropna()

    if len(df_clean) < 10:
        return np.nan, np.nan, 0

    try:
        if method == "spearman":
            corr, p_value = stats.spearmanr(df_clean[metric1], df_clean[metric2])
        else:  # pearson
            corr, p_value = stats.pearsonr(df_clean[metric1], df_clean[metric2])

        return corr, p_value, len(df_clean)
    except:
        return np.nan, np.nan, 0


def main():
    print("=" * 100)
    print("STATISTICAL TESTING FOR MOUSE MOVEMENT METRICS")
    print("=" * 100)

    # Load mouse metrics
    print("\n1. Loading mouse metrics...")
    metrics_path = PROJECT_ROOT / "validation/outputs/data/mouse_movement_metrics.csv"
    df_metrics = pd.read_csv(metrics_path)
    print(f"   Loaded {len(df_metrics)} trials with mouse metrics")

    # Load behavioral data
    print("\n2. Loading behavioral data...")
    behav_path = PROJECT_ROOT / "data/human_v4/human_data_cleaned.csv"
    df_behav = pd.read_csv(behav_path)
    print(f"   Loaded {len(df_behav)} behavioral trials")

    # Merge datasets
    print("\n3. Merging datasets...")
    df = pd.merge(
        df_metrics,
        df_behav,
        left_on=["participant", "trial_num"],
        right_on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
    )
    print(f"   Merged: {len(df)} trials")

    # Add subcondition detection
    def determine_subcondition(row):
        if pd.notna(row.get("overlap")) and row["overlap"] != 1.0:
            return "overlap"
        elif pd.notna(row.get("egress")) and row["egress"] != 0.0:
            return "egress"
        elif pd.notna(row.get("temporal")) and row["temporal"] != 0:
            return "temporal"
        elif pd.notna(row.get("mass")) and row["mass"] != 1.0:
            return "mass"
        elif pd.notna(row.get("size")) and row["size"] != 1.0:
            return "size"
        else:
            return "baseline"

    if all(
        col in df.columns for col in ["overlap", "egress", "temporal", "mass", "size"]
    ):
        df["subcondition"] = df.apply(determine_subcondition, axis=1)

    # Compute behavioral metrics using v2 approach
    print("\n4. Computing behavioral metrics...")
    from compute_metrics import add_behavioral_metrics

    df = add_behavioral_metrics(
        df,
        prediction_col="mouse.x",
        aligned_col="physics_aligned_x",
        violating_col="physics_violating_x",
        use_improved_error=True,
    )

    # Load scale data
    print("\n5. Loading scale data...")

    # PDI
    pdi_path = PROJECT_ROOT / "data/human_v4/pdi_scale.csv"
    if pdi_path.exists():
        df_pdi = pd.read_csv(pdi_path)
        pdi_cols = [col for col in df_pdi.columns if "pdi.block_1/q" in col]
        df_pdi["total_pdi_score"] = 0
        for col in pdi_cols:
            if df_pdi[col].dtype == "object":
                df_pdi["total_pdi_score"] += df_pdi[col].apply(
                    lambda x: 1 if str(x).upper() == "TRUE" else 0
                )
            else:
                df_pdi["total_pdi_score"] += df_pdi[col].fillna(0)

        df = pd.merge(
            df, df_pdi[["participant", "total_pdi_score"]], on="participant", how="left"
        )
        print(f"   PDI: {df_pdi['participant'].nunique()} participants")

    # SPQ
    spq_path = PROJECT_ROOT / "data/human_v4/spq_scale.csv"
    if spq_path.exists():
        df_spq = pd.read_csv(spq_path)
        spq_cols = [col for col in df_spq.columns if "spu_bru.block_1/q" in col]
        df_spq["total_spq_score"] = df_spq[spq_cols].fillna(0).sum(axis=1)

        df = pd.merge(
            df, df_spq[["participant", "total_spq_score"]], on="participant", how="left"
        )
        print(f"   SPQ: {df_spq['participant'].nunique()} participants")

    # CAPS
    caps_path = PROJECT_ROOT / "data/human_v4/caps_scale.csv"
    if caps_path.exists():
        df_caps = pd.read_csv(caps_path)
        caps_cols = [
            col
            for col in df_caps.columns
            if "cape.block_1/q" in col and "_" not in col.split("/")[-1]
        ]

        df_caps["total_caps_score"] = 0
        for col in caps_cols:
            if df_caps[col].dtype == "object":
                df_caps["total_caps_score"] += df_caps[col].apply(
                    lambda x: 1 if str(x).upper() == "TRUE" else 0
                )
            else:
                df_caps["total_caps_score"] += df_caps[col].fillna(0)

        df = pd.merge(
            df,
            df_caps[["participant", "total_caps_score"]],
            on="participant",
            how="left",
        )
        print(f"   CAPS: {df_caps['participant'].nunique()} participants")

    # Define metrics to test
    mouse_metrics = [
        "total_tracking_duration",
        "post_collision_rt",
        "post_occlusion_rt",
        "dwell_time_vertical",
        "dwell_time_distance",
        "initial_pause_duration",
        "mean_velocity",
        "mean_velocity_post_dwell",
        "peak_velocity",
        "path_length",
        "path_efficiency",
        "pre_collision_angle_aligned",
        "post_collision_angle_aligned",
        "pre_collision_angle_violating",
        "post_collision_angle_violating",
        "pre_collision_directional_bias",
        "post_collision_directional_bias",
    ]

    # TEST 1: CONDITION EFFECTS
    print("\n" + "=" * 100)
    print("TEST 1: CONDITION EFFECTS (Kruskal-Wallis)")
    print("=" * 100)

    condition_results = []

    # Check for block_type column
    if "block_type" in df.columns:
        print("\n  Testing by block_type...")
        for metric in mouse_metrics:
            stat, p, effect, n_groups = test_condition_effects(df, metric, "block_type")
            condition_results.append(
                {
                    "metric": metric,
                    "test_type": "condition_effect",
                    "grouping": "block_type",
                    "statistic": stat,
                    "p_value": p,
                    "effect_size": effect,
                    "n_groups": n_groups,
                    "significant": p < 0.05 if not np.isnan(p) else False,
                }
            )

            if not np.isnan(p) and p < 0.05:
                print(f"    {metric:35s}: H={stat:6.2f}, p={p:.4f} ***")

    # Test by occlusion_type
    if "occlusion_type" in df.columns:
        print("\n  Testing by occlusion_type...")
        for metric in mouse_metrics:
            stat, p, effect, n_groups = test_condition_effects(
                df, metric, "occlusion_type"
            )
            condition_results.append(
                {
                    "metric": metric,
                    "test_type": "condition_effect",
                    "grouping": "occlusion_type",
                    "statistic": stat,
                    "p_value": p,
                    "effect_size": effect,
                    "n_groups": n_groups,
                    "significant": p < 0.05 if not np.isnan(p) else False,
                }
            )

            if not np.isnan(p) and p < 0.05:
                print(f"    {metric:35s}: H={stat:6.2f}, p={p:.4f} ***")

    # Test by subcondition
    if "subcondition" in df.columns:
        print("\n  Testing by subcondition...")
        for metric in mouse_metrics:
            stat, p, effect, n_groups = test_condition_effects(
                df, metric, "subcondition"
            )
            condition_results.append(
                {
                    "metric": metric,
                    "test_type": "condition_effect",
                    "grouping": "subcondition",
                    "statistic": stat,
                    "p_value": p,
                    "effect_size": effect,
                    "n_groups": n_groups,
                    "significant": p < 0.05 if not np.isnan(p) else False,
                }
            )

            if not np.isnan(p) and p < 0.05:
                print(f"    {metric:35s}: H={stat:6.2f}, p={p:.4f} ***")

    # TEST 2: SCALE CORRELATIONS
    print("\n" + "=" * 100)
    print("TEST 2: SCALE CORRELATIONS (Spearman)")
    print("=" * 100)

    scale_results = []
    scales = []

    if "total_pdi_score" in df.columns:
        scales.append(("total_pdi_score", "PDI"))
    if "total_spq_score" in df.columns:
        scales.append(("total_spq_score", "SPQ"))
    if "total_caps_score" in df.columns:
        scales.append(("total_caps_score", "CAPS"))

    for scale_col, scale_name in scales:
        print(f"\n  Testing {scale_name} correlations...")
        for metric in mouse_metrics:
            corr, p, n = test_correlation(df, metric, scale_col, method="spearman")
            scale_results.append(
                {
                    "metric": metric,
                    "test_type": "scale_correlation",
                    "scale": scale_name,
                    "correlation": corr,
                    "p_value": p,
                    "n": n,
                    "significant": p < 0.05 if not np.isnan(p) else False,
                }
            )

            if not np.isnan(p) and p < 0.05:
                print(f"    {metric:35s}: r={corr:6.3f}, p={p:.4f} ***")

    # TEST 3: PERFORMANCE CORRELATIONS
    print("\n" + "=" * 100)
    print("TEST 3: PERFORMANCE CORRELATIONS (Spearman)")
    print("=" * 100)

    performance_results = []
    performance_metrics = []

    if "error_from_physics" in df.columns:
        performance_metrics.append(("error_from_physics", "Error"))
    if "abs_error_from_physics" in df.columns:
        performance_metrics.append(("abs_error_from_physics", "Abs Error"))
    if "slider.response" in df.columns:
        performance_metrics.append(("slider.response", "Confidence"))

    for perf_col, perf_name in performance_metrics:
        print(f"\n  Testing {perf_name} correlations...")
        for metric in mouse_metrics:
            corr, p, n = test_correlation(df, metric, perf_col, method="spearman")
            performance_results.append(
                {
                    "metric": metric,
                    "test_type": "performance_correlation",
                    "performance_metric": perf_name,
                    "correlation": corr,
                    "p_value": p,
                    "n": n,
                    "significant": p < 0.05 if not np.isnan(p) else False,
                }
            )

            if not np.isnan(p) and p < 0.05:
                print(f"    {metric:35s}: r={corr:6.3f}, p={p:.4f} ***")

    print("\n" + "=" * 100)
    print("SAVING RESULTS")
    print("=" * 100)

    # Combine all results
    df_condition = pd.DataFrame(condition_results)
    df_scale = pd.DataFrame(scale_results)
    df_performance = pd.DataFrame(performance_results)

    # Save to files
    output_dir = PROJECT_ROOT / "validation/outputs/statistics"
    output_dir.mkdir(parents=True, exist_ok=True)

    condition_path = output_dir / "mouse_metrics_condition_tests.csv"
    scale_path = output_dir / "mouse_metrics_scale_tests.csv"
    performance_path = output_dir / "mouse_metrics_performance_tests.csv"

    df_condition.to_csv(condition_path, index=False)
    df_scale.to_csv(scale_path, index=False)
    df_performance.to_csv(performance_path, index=False)

    print(f"\n  Condition tests: {condition_path}")
    print(f"  Scale tests: {scale_path}")
    print(f"  Performance tests: {performance_path}")

    # Print summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)

    n_condition_sig = df_condition["significant"].sum() if len(df_condition) > 0 else 0
    n_scale_sig = df_scale["significant"].sum() if len(df_scale) > 0 else 0
    n_performance_sig = (
        df_performance["significant"].sum() if len(df_performance) > 0 else 0
    )

    print(f"\n  Significant condition effects: {n_condition_sig}/{len(df_condition)}")
    print(f"  Significant scale correlations: {n_scale_sig}/{len(df_scale)}")
    print(
        f"  Significant performance correlations: {n_performance_sig}/{len(df_performance)}"
    )

    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
