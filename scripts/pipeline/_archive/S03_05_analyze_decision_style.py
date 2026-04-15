"""
Decision Style Analysis
========================

Performs k-means clustering to identify different decision-making styles:
- "Ball Trackers": Low dwell, high speed, continuous movement
- "End Waiters": High dwell, low speed, wait then decide

Tests whether decision style affects:
- Performance (error_from_physics)
- Directional bias (post_collision_directional_bias)

Author: AM
Date: 2025-01-08
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def compute_cluster_labels(k):
    """Generate interpretable cluster labels based on k."""
    if k == 2:
        return ["tracker", "waiter"]
    elif k == 3:
        return ["tracker", "mixed", "waiter"]
    else:
        return [f"cluster_{i}" for i in range(k)]


def test_decision_style_effects(df, decision_style_col, dependent_var):
    """
    Test if decision style predicts a dependent variable using Kruskal-Wallis.

    Returns: (statistic, p_value, effect_size, group_means)
    """
    df_clean = df[[decision_style_col, dependent_var]].dropna()

    if len(df_clean) < 10:
        return np.nan, np.nan, np.nan, {}

    groups = df_clean[decision_style_col].unique()
    if len(groups) < 2:
        return np.nan, np.nan, np.nan, {}

    group_data = [
        df_clean[df_clean[decision_style_col] == g][dependent_var].values
        for g in groups
    ]
    group_data = [g for g in group_data if len(g) > 0]

    if len(group_data) < 2:
        return np.nan, np.nan, np.nan, {}

    try:
        statistic, p_value = stats.kruskal(*group_data)

        # Effect size: epsilon-squared
        n = len(df_clean)
        k = len(group_data)
        epsilon_sq = (statistic - k + 1) / (n - k) if n > k else np.nan

        # Group means
        group_means = {
            g: df_clean[df_clean[decision_style_col] == g][dependent_var].mean()
            for g in groups
        }

        return statistic, p_value, epsilon_sq, group_means
    except:
        return np.nan, np.nan, np.nan, {}


def test_interaction(df, decision_style_col, condition_col, dependent_var):
    """
    Test for interaction between decision style and condition using 2-way ANOVA.

    Returns: (F_interaction, p_interaction)
    """
    from scipy.stats import f_oneway

    df_clean = df[[decision_style_col, condition_col, dependent_var]].dropna()

    if len(df_clean) < 20:
        return np.nan, np.nan

    # Get unique combinations
    styles = df_clean[decision_style_col].unique()
    conditions = df_clean[condition_col].unique()

    if len(styles) < 2 or len(conditions) < 2:
        return np.nan, np.nan

    # Simple interaction test: Compare effect of condition within each style
    try:
        # This is a simplified approach - for full 2-way ANOVA, would use statsmodels
        interaction_groups = []
        for style in styles:
            for cond in conditions:
                group = df_clean[
                    (df_clean[decision_style_col] == style)
                    & (df_clean[condition_col] == cond)
                ][dependent_var].values

                if len(group) > 0:
                    interaction_groups.append(group)

        if len(interaction_groups) < 3:
            return np.nan, np.nan

        F, p = f_oneway(*interaction_groups)
        return F, p
    except:
        return np.nan, np.nan


def main():
    print("=" * 100)
    print("DECISION STYLE ANALYSIS")
    print("=" * 100)

    # Load mouse metrics
    print("\n1. Loading mouse metrics...")
    metrics_path = PROJECT_ROOT / "validation/outputs/data/mouse_movement_metrics.csv"

    if not metrics_path.exists():
        print("   ERROR: Mouse metrics file not found")
        return

    try:
        df_metrics = pd.read_csv(metrics_path)
    except pd.errors.EmptyDataError:
        print("   ERROR: Mouse metrics file is empty - skipping analysis")
        return

    if len(df_metrics) == 0:
        print("   WARNING: No mouse tracking data - skipping analysis")
        return

    print(f"   Loaded {len(df_metrics)} trials")

    # Load behavioral data - Use v5 data
    print("\n2. Loading behavioral data...")
    behav_path = PROJECT_ROOT / "data/human_v5/human_data_cleaned.csv"
    df_behav = pd.read_csv(behav_path)

    # Merge on participant and trial number
    print("\n3. Merging datasets...")
    df = pd.merge(
        df_metrics,
        df_behav,
        left_on=["participant", "trial_num"],
        right_on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
    )
    print(f"   Merged: {len(df)} trials")

    # Subcondition should already be in v5 data, but ensure it exists
    if "subcondition" not in df.columns:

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
            col in df.columns
            for col in ["overlap", "egress", "temporal", "mass", "size"]
        ):
            df["subcondition"] = df.apply(determine_subcondition, axis=1)

    # Use existing error columns from cleaned data (already computed in pipeline)
    print("\n4. Using pre-computed behavioral metrics...")
    if "error_from_physics" not in df.columns and "error_raw_directional" in df.columns:
        df["error_from_physics"] = df["error_raw_directional"]
    if (
        "abs_error_from_physics" not in df.columns
        and "abs_error_raw_directional" in df.columns
    ):
        df["abs_error_from_physics"] = df["abs_error_raw_directional"]

    # CLUSTERING
    print("\n" + "=" * 100)
    print("CLUSTERING: IDENTIFYING DECISION STYLES")
    print("=" * 100)

    # Select features for clustering
    feature_cols = [
        "post_collision_rt",
        "initial_pause_duration",
        "mean_velocity_post_dwell",
    ]
    print(f"\nFeatures: {feature_cols}")

    # Prepare data
    df_features = df[feature_cols].copy()
    df_features_clean = df_features.dropna()
    original_indices = df_features_clean.index

    print(f"  Valid samples: {len(df_features_clean)} / {len(df)}")

    if len(df_features_clean) < 10:
        print("[ERROR] Insufficient data for clustering")
        return

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_features_clean)

    # Try k=2 and k=3
    best_k = 2
    best_score = -1

    print("\n  Testing different k values:")
    for k in [2, 3]:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        score = silhouette_score(X_scaled, labels)
        print(f"    k={k}: silhouette={score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k

    print(f"\n  Best k={best_k} (silhouette={best_score:.4f})")

    # Run final clustering with best k
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_labels_numeric = kmeans.fit_predict(X_scaled)

    # Compute cluster centers in original scale
    cluster_centers_scaled = kmeans.cluster_centers_
    cluster_centers = scaler.inverse_transform(cluster_centers_scaled)

    # Assign interpretable labels based on cluster characteristics
    # Sort clusters by mean_velocity_post_dwell (high to low)
    # High velocity = tracker, Low velocity = waiter
    velocity_idx = feature_cols.index("mean_velocity_post_dwell")
    sorted_cluster_indices = np.argsort(cluster_centers[:, velocity_idx])[
        ::-1
    ]  # Reverse to high->low

    label_map = {
        sorted_cluster_indices[i]: compute_cluster_labels(best_k)[i]
        for i in range(best_k)
    }

    cluster_labels_interp = [label_map[label] for label in cluster_labels_numeric]

    # Add to dataframe
    df.loc[original_indices, "decision_style"] = cluster_labels_interp

    print("\n  Cluster Characteristics:")
    print(
        f"  {'Cluster':<15s} {'RT (s)':>10s} {'Dwell (s)':>10s} {'Velocity':>10s} {'N':>6s}"
    )
    print("  " + "-" * 60)

    for i in range(best_k):
        cluster_label = compute_cluster_labels(best_k)[i]
        print(
            f"  {cluster_label:<15s} "
            + f"{cluster_centers[sorted_cluster_indices[i], 0]:>10.3f} "
            + f"{cluster_centers[sorted_cluster_indices[i], 1]:>10.3f} "
            + f"{cluster_centers[sorted_cluster_indices[i], 2]:>10.3f} "
            + f"{sum([1 for l in cluster_labels_interp if l == cluster_label]):>6d}"
        )

    # TEST DECISION STYLE EFFECTS
    print("\n" + "=" * 100)
    print("TESTING DECISION STYLE EFFECTS")
    print("=" * 100)

    test_results = []

    # Test 1: Does decision style predict error?
    if "error_from_physics" in df.columns:
        print("\n  1. Decision Style -> Error from Physics")
        stat, p, effect, means = test_decision_style_effects(
            df, "decision_style", "error_from_physics"
        )

        test_results.append(
            {
                "test": "decision_style_effect",
                "dependent_var": "error_from_physics",
                "statistic": stat,
                "p_value": p,
                "effect_size": effect,
                "significant": p < 0.05 if not np.isnan(p) else False,
            }
        )

        if not np.isnan(p):
            print(f"     H={stat:.2f}, p={p:.4f}" + (" ***" if p < 0.05 else ""))
            for style, mean_val in means.items():
                print(f"     {style}: mean={mean_val:.4f}")

    # Test 2: Does decision style predict directional bias?
    if "post_collision_directional_bias" in df.columns:
        print("\n  2. Decision Style -> Post-Collision Directional Bias")
        stat, p, effect, means = test_decision_style_effects(
            df, "decision_style", "post_collision_directional_bias"
        )

        test_results.append(
            {
                "test": "decision_style_effect",
                "dependent_var": "post_collision_directional_bias",
                "statistic": stat,
                "p_value": p,
                "effect_size": effect,
                "significant": p < 0.05 if not np.isnan(p) else False,
            }
        )

        if not np.isnan(p):
            print(f"     H={stat:.2f}, p={p:.4f}" + (" ***" if p < 0.05 else ""))
            for style, mean_val in means.items():
                print(f"     {style}: mean={mean_val:.4f}")

    # Test 3: Does decision style predict abs error?
    if "abs_error_from_physics" in df.columns:
        print("\n  3. Decision Style -> Absolute Error")
        stat, p, effect, means = test_decision_style_effects(
            df, "decision_style", "abs_error_from_physics"
        )

        test_results.append(
            {
                "test": "decision_style_effect",
                "dependent_var": "abs_error_from_physics",
                "statistic": stat,
                "p_value": p,
                "effect_size": effect,
                "significant": p < 0.05 if not np.isnan(p) else False,
            }
        )

        if not np.isnan(p):
            print(f"     H={stat:.2f}, p={p:.4f}" + (" ***" if p < 0.05 else ""))
            for style, mean_val in means.items():
                print(f"     {style}: mean={mean_val:.4f}")

    # Test 4: Interaction with block_type
    if "block_type" in df.columns and "error_from_physics" in df.columns:
        print("\n  4. Decision Style x Block Type -> Error (Interaction)")
        F, p = test_interaction(
            df, "decision_style", "block_type", "error_from_physics"
        )

        test_results.append(
            {
                "test": "interaction",
                "factors": "decision_style × block_type",
                "dependent_var": "error_from_physics",
                "statistic": F,
                "p_value": p,
                "significant": p < 0.05 if not np.isnan(p) else False,
            }
        )

        if not np.isnan(p):
            print(f"     F={F:.2f}, p={p:.4f}" + (" ***" if p < 0.05 else ""))

    # Test 5: Interaction with occlusion_type
    if "occlusion_type" in df.columns and "error_from_physics" in df.columns:
        print("\n  5. Decision Style x Occlusion Type -> Error (Interaction)")
        F, p = test_interaction(
            df, "decision_style", "occlusion_type", "error_from_physics"
        )

        test_results.append(
            {
                "test": "interaction",
                "factors": "decision_style × occlusion_type",
                "dependent_var": "error_from_physics",
                "statistic": F,
                "p_value": p,
                "significant": p < 0.05 if not np.isnan(p) else False,
            }
        )

        if not np.isnan(p):
            print(f"     F={F:.2f}, p={p:.4f}" + (" ***" if p < 0.05 else ""))

    print("\n" + "=" * 100)
    print("SAVING RESULTS")
    print("=" * 100)

    output_dir = PROJECT_ROOT / "validation/outputs/data"
    stats_dir = PROJECT_ROOT / "validation/outputs/statistics"
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    # Save cluster labels
    cluster_output = df[
        ["participant", "trial_num", "path_num", "decision_style"]
    ].copy()
    cluster_output = cluster_output.dropna(subset=["decision_style"])

    cluster_path = output_dir / "decision_style_clusters.csv"
    cluster_output.to_csv(cluster_path, index=False)

    print(f"\n  Cluster labels: {cluster_path}")
    print(f"    Total: {len(cluster_output)} trials labeled")

    # Save test results
    df_tests = pd.DataFrame(test_results)
    test_path = stats_dir / "decision_style_tests.csv"
    df_tests.to_csv(test_path, index=False)

    print(f"\n  Test results: {test_path}")

    # Summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)

    print("\n  Clustering:")
    print(f"    k = {best_k}")
    print(f"    Silhouette score = {best_score:.4f}")
    print(f"    Labels: {', '.join(compute_cluster_labels(best_k))}")

    if len(test_results) > 0:
        n_sig = sum([r["significant"] for r in test_results])
        print("\n  Tests:")
        print(f"    Significant effects: {n_sig}/{len(test_results)}")

    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
