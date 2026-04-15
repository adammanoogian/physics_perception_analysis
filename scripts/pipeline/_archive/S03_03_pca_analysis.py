"""
Principal Component Analysis of Mouse Metrics
==============================================

Dimensionality reduction and structure analysis of mouse movement metrics.

Pipeline:
1. Load and preprocess mouse metrics
2. Standardize metrics
3. Run PCA
4. Analyze component loadings
5. Variance explained analysis
6. Visualizations (scree plot, biplot, loading heatmap)
7. Optional: Use PCs to predict performance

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
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# Output directories
OUTPUT_DIR = PROJECT_ROOT / "validation/outputs/statistics"
FIG_DIR = PROJECT_ROOT / "figures/v5/mouse_metrics/pca"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_scree(pca, output_path):
    """
    Create scree plot showing variance explained by each PC.
    """
    n_components = len(pca.explained_variance_ratio_)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Variance explained per component
    ax = axes[0, 0]
    ax.bar(range(1, n_components + 1), pca.explained_variance_ratio_ * 100)
    ax.set_xlabel("Principal Component", fontsize=12)
    ax.set_ylabel("Variance Explained (%)", fontsize=12)
    ax.set_title("Scree Plot: Variance per Component", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    # Add values on bars
    for i, v in enumerate(pca.explained_variance_ratio_ * 100):
        ax.text(i + 1, v + 1, f"{v:.1f}%", ha="center", fontsize=9)

    # Plot 2: Cumulative variance
    ax = axes[0, 1]
    cumsum = np.cumsum(pca.explained_variance_ratio_ * 100)
    ax.plot(
        range(1, n_components + 1),
        cumsum,
        "o-",
        linewidth=2,
        markersize=8,
        color="green",
    )
    ax.axhline(80, color="red", linestyle="--", label="80% threshold")
    ax.axhline(90, color="orange", linestyle="--", label="90% threshold")
    ax.set_xlabel("Number of Components", fontsize=12)
    ax.set_ylabel("Cumulative Variance Explained (%)", fontsize=12)
    ax.set_title("Cumulative Variance Explained", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 105])

    # Plot 3: Eigenvalues (Kaiser criterion)
    ax = axes[1, 0]
    eigenvalues = pca.explained_variance_
    ax.bar(range(1, n_components + 1), eigenvalues, color="purple", alpha=0.7)
    ax.axhline(
        1, color="red", linestyle="--", linewidth=2, label="Kaiser criterion (λ=1)"
    )
    ax.set_xlabel("Principal Component", fontsize=12)
    ax.set_ylabel("Eigenvalue", fontsize=12)
    ax.set_title("Eigenvalues (Kaiser Criterion)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # Plot 4: Scree plot with elbow detection
    ax = axes[1, 1]
    ax.plot(
        range(1, n_components + 1),
        pca.explained_variance_ratio_ * 100,
        "o-",
        linewidth=2,
        markersize=10,
        color="coral",
    )

    # Simple elbow detection: find where second derivative changes most
    variance_pct = pca.explained_variance_ratio_ * 100
    if len(variance_pct) >= 3:
        # Calculate second differences
        first_diff = np.diff(variance_pct)
        second_diff = np.diff(first_diff)
        elbow_idx = np.argmax(np.abs(second_diff)) + 2  # +2 because of double diff
        ax.axvline(
            elbow_idx,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Elbow at PC{elbow_idx}",
        )

    ax.set_xlabel("Principal Component", fontsize=12)
    ax.set_ylabel("Variance Explained (%)", fontsize=12)
    ax.set_title("Scree Plot with Elbow Point", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def plot_loadings_heatmap(pca, feature_names, output_path, n_components=None):
    """
    Create heatmap of component loadings.
    """
    if n_components is None:
        n_components = pca.n_components_

    # Get loadings (components matrix)
    loadings = pca.components_[:n_components, :]

    # Create DataFrame
    loadings_df = pd.DataFrame(
        loadings,
        columns=feature_names,
        index=[f"PC{i + 1}" for i in range(n_components)],
    )

    fig, ax = plt.subplots(figsize=(12, max(6, n_components * 0.8)))

    sns.heatmap(
        loadings_df,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Loading"},
        ax=ax,
        vmin=-1,
        vmax=1,
    )

    ax.set_title("PCA Component Loadings", fontsize=14, fontweight="bold")
    ax.set_xlabel("Mouse Metrics", fontsize=12)
    ax.set_ylabel("Principal Components", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")

    return loadings_df


def plot_biplot(pca_data, pca, feature_names, output_path, pc1=0, pc2=1):
    """
    Create biplot showing data points and variable loadings.
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    # Plot data points
    ax.scatter(
        pca_data[:, pc1],
        pca_data[:, pc2],
        alpha=0.3,
        s=20,
        c="steelblue",
        label="Trials",
    )

    # Plot loading vectors
    loadings = pca.components_
    scaling = 3  # Scale arrows for visibility

    for i, feature in enumerate(feature_names):
        ax.arrow(
            0,
            0,
            loadings[pc1, i] * scaling,
            loadings[pc2, i] * scaling,
            head_width=0.1,
            head_length=0.1,
            fc="red",
            ec="red",
            alpha=0.7,
            linewidth=2,
        )
        ax.text(
            loadings[pc1, i] * scaling * 1.15,
            loadings[pc2, i] * scaling * 1.15,
            feature.replace("_trans", "").replace("_", "\n"),
            fontsize=10,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
        )

    # Labels
    variance_pc1 = pca.explained_variance_ratio_[pc1] * 100
    variance_pc2 = pca.explained_variance_ratio_[pc2] * 100

    ax.set_xlabel(f"PC{pc1 + 1} ({variance_pc1:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC{pc2 + 1} ({variance_pc2:.1f}% variance)", fontsize=12)
    ax.set_title(
        f"PCA Biplot: PC{pc1 + 1} vs PC{pc2 + 1}", fontsize=14, fontweight="bold"
    )
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.axvline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def plot_pc_distributions(pca_data, pca, output_path, n_components=4):
    """
    Plot distributions of principal component scores.
    """
    n_components = min(n_components, pca_data.shape[1])

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i in range(n_components):
        ax = axes[i]

        # Histogram
        ax.hist(
            pca_data[:, i], bins=30, alpha=0.7, color="steelblue", edgecolor="black"
        )

        # Add normal curve
        mu, std = pca_data[:, i].mean(), pca_data[:, i].std()
        x = np.linspace(pca_data[:, i].min(), pca_data[:, i].max(), 100)
        ax.plot(
            x,
            stats.norm.pdf(x, mu, std)
            * len(pca_data[:, i])
            * (pca_data[:, i].max() - pca_data[:, i].min())
            / 30,
            "r-",
            linewidth=2,
            label="Normal",
        )

        variance = pca.explained_variance_ratio_[i] * 100
        ax.set_xlabel(f"PC{i + 1} Score", fontsize=11)
        ax.set_ylabel("Frequency", fontsize=11)
        ax.set_title(
            f"PC{i + 1} Distribution ({variance:.1f}% variance)",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend()
        ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def analyze_pc_correlations(pca_data, df_merged, performance_vars, output_path):
    """
    Correlate PCs with performance metrics.
    """
    results = []

    for i in range(pca_data.shape[1]):
        pc_name = f"PC{i + 1}"

        for perf_var in performance_vars:
            if perf_var not in df_merged.columns:
                continue

            # Get clean data
            pc_scores = pca_data[:, i]
            perf_scores = df_merged[perf_var].values

            # Remove NaN
            mask = ~np.isnan(perf_scores)
            pc_clean = pc_scores[mask]
            perf_clean = perf_scores[mask]

            if len(pc_clean) < 10:
                continue

            # Correlation
            corr, p = stats.spearmanr(pc_clean, perf_clean)

            results.append(
                {
                    "PC": pc_name,
                    "performance_variable": perf_var,
                    "correlation": corr,
                    "p_value": p,
                    "n": len(pc_clean),
                    "significant": p < 0.05,
                }
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"   Saved: {output_path.name}")

    return results_df


def plot_pc_performance_heatmap(corr_df, output_path):
    """
    Heatmap of PC-performance correlations.
    """
    # Pivot to wide format
    pivot = corr_df.pivot(
        index="PC", columns="performance_variable", values="correlation"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        pivot,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Spearman Correlation"},
        ax=ax,
        vmin=-0.5,
        vmax=0.5,
    )

    ax.set_title(
        "Principal Components vs Performance Metrics", fontsize=14, fontweight="bold"
    )
    ax.set_xlabel("Performance Variable", fontsize=12)
    ax.set_ylabel("Principal Component", fontsize=12)

    # Mark significant correlations
    for i, pc in enumerate(pivot.index):
        for j, var in enumerate(pivot.columns):
            p_val = corr_df[
                (corr_df["PC"] == pc) & (corr_df["performance_variable"] == var)
            ]["p_value"].values
            if len(p_val) > 0 and p_val[0] < 0.05:
                ax.text(
                    j + 0.5,
                    i + 0.15,
                    "*",
                    ha="center",
                    va="center",
                    fontsize=20,
                    color="black",
                    fontweight="bold",
                )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {output_path.name}")


def main():
    print("=" * 100)
    print("PRINCIPAL COMPONENT ANALYSIS - MOUSE METRICS")
    print("=" * 100)

    # 1. LOAD DATA
    print("\n1. Loading data...")

    # Mouse metrics
    metrics_path = PROJECT_ROOT / "validation/outputs/data/mouse_movement_metrics.csv"

    if not metrics_path.exists():
        print("   ERROR: Mouse metrics file not found")
        print("   Please run 02.3_compute_mouse_metrics.py first")
        return

    try:
        df_metrics = pd.read_csv(metrics_path)
    except pd.errors.EmptyDataError:
        print("   ERROR: Mouse metrics file is empty")
        print("   No mouse tracking data available")
        return

    if len(df_metrics) == 0:
        print("   WARNING: No mouse tracking data available")
        print("   Skipping PCA analysis...")
        return

    print(f"   Mouse metrics: {len(df_metrics)} trials")

    # Behavioral data (for performance metrics) - Use v5 data
    behav_path = PROJECT_ROOT / "data/human_v5/human_data_cleaned.csv"
    df_behav = pd.read_csv(behav_path)

    # Merge on participant and trial number
    df = pd.merge(
        df_metrics,
        df_behav,
        left_on=["participant", "trial_num"],
        right_on=["participant", "PhysicsBlock.thisTrialN"],
        how="inner",
    )

    # Use existing error columns from cleaned data (already computed in pipeline)
    # Map column names for compatibility
    if "error_from_physics" not in df.columns and "error_raw_directional" in df.columns:
        df["error_from_physics"] = df["error_raw_directional"]
    if (
        "abs_error_from_physics" not in df.columns
        and "abs_error_raw_directional" in df.columns
    ):
        df["abs_error_from_physics"] = df["abs_error_raw_directional"]

    print(f"   Merged: {len(df)} trials")

    # 2. SELECT METRICS FOR PCA
    print("\n2. Selecting mouse metrics for PCA...")

    # All mouse metrics
    all_mouse_metrics = [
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

    # Check which are available
    available_metrics = [m for m in all_mouse_metrics if m in df.columns]
    print(f"   Available metrics: {len(available_metrics)}")

    # Get clean data
    df_clean = df[available_metrics].dropna()
    print(f"   Clean data: {len(df_clean)} trials (after dropping NaN)")

    if len(df_clean) < 10:
        print("   ERROR: Insufficient data for PCA")
        return

    # 3. STANDARDIZE AND RUN PCA
    print("\n3. Running PCA...")

    # Standardize (z-score)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean)

    # Run PCA (all components)
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)

    print(f"   Number of components: {pca.n_components_}")
    print(
        f"   Total variance explained: {pca.explained_variance_ratio_.sum() * 100:.1f}%"
    )

    # 4. VARIANCE ANALYSIS
    print("\n4. Variance explained by each component:")
    print("   " + "-" * 60)

    cumsum = 0
    for i, var in enumerate(pca.explained_variance_ratio_):
        cumsum += var
        print(f"   PC{i + 1:2d}: {var * 100:6.2f}%  (cumulative: {cumsum * 100:6.2f}%)")

        if cumsum >= 0.90 and i < 10:  # Stop printing after 90% or 10 components
            n_for_90 = i + 1

    print(
        f"\n   Components needed for 80% variance: {np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.80) + 1}"
    )
    print(
        f"   Components needed for 90% variance: {np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.90) + 1}"
    )

    # 5. COMPONENT LOADINGS ANALYSIS
    print("\n5. Analyzing component loadings...")

    # Top 4 components
    n_top = min(4, pca.n_components_)

    for i in range(n_top):
        print(
            f"\n   PC{i + 1} ({pca.explained_variance_ratio_[i] * 100:.1f}% variance):"
        )

        # Get absolute loadings
        loadings = pca.components_[i, :]
        abs_loadings = np.abs(loadings)

        # Sort by importance
        indices = np.argsort(abs_loadings)[::-1][:5]  # Top 5

        for idx in indices:
            metric = available_metrics[idx]
            loading = loadings[idx]
            print(f"      {metric:40s}: {loading:7.3f}")

    # 6. SAVE LOADINGS TABLE
    loadings_df = pd.DataFrame(
        pca.components_,
        columns=available_metrics,
        index=[f"PC{i + 1}" for i in range(pca.n_components_)],
    )
    loadings_df.to_csv(OUTPUT_DIR / "pca_loadings.csv")
    print("\n   Saved loadings to: pca_loadings.csv")

    # Save variance explained
    variance_df = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(pca.n_components_)],
            "variance_explained": pca.explained_variance_ratio_,
            "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    variance_df.to_csv(OUTPUT_DIR / "pca_variance_explained.csv", index=False)
    print("   Saved variance to: pca_variance_explained.csv")

    # 7. MERGE PC SCORES BACK TO DATA
    print("\n6. Merging PC scores back to data...")

    # Add PC scores to dataframe
    df_with_pcs = df_clean.copy()
    for i in range(min(10, pca.n_components_)):  # Save top 10 PCs
        df_with_pcs[f"PC{i + 1}"] = X_pca[:, i]

    # Merge with full df to get performance metrics
    df_merged = df.loc[df_clean.index].copy()
    for i in range(min(10, pca.n_components_)):
        df_merged[f"PC{i + 1}"] = X_pca[:, i]

    # Save
    df_merged.to_csv(OUTPUT_DIR / "mouse_metrics_with_pcs.csv", index=False)
    print("   Saved data with PCs to: mouse_metrics_with_pcs.csv")

    # 8. CORRELATE PCS WITH PERFORMANCE
    print("\n7. Correlating PCs with performance metrics...")

    performance_vars = [
        "abs_error_from_physics",
        "error_from_physics",
        "slider.response",
    ]

    corr_df = analyze_pc_correlations(
        X_pca,
        df_merged,
        performance_vars,
        OUTPUT_DIR / "pca_performance_correlations.csv",
    )

    # Print significant correlations
    sig_corrs = corr_df[corr_df["significant"]].sort_values("p_value")
    if len(sig_corrs) > 0:
        print("\n   Significant PC-Performance Correlations:")
        for _, row in sig_corrs.iterrows():
            print(
                f"      {row['PC']:5s} vs {row['performance_variable']:25s}: r={row['correlation']:6.3f}, p={row['p_value']:.4f}"
            )
    else:
        print("   No significant correlations found")

    # 9. VISUALIZATIONS
    print("\n8. Creating visualizations...")

    # Scree plot
    plot_scree(pca, FIG_DIR / "scree_plot.png")

    # Loadings heatmap
    plot_loadings_heatmap(
        pca,
        available_metrics,
        FIG_DIR / "loadings_heatmap.png",
        n_components=min(6, pca.n_components_),
    )

    # Biplot
    plot_biplot(
        X_pca, pca, available_metrics, FIG_DIR / "biplot_pc1_pc2.png", pc1=0, pc2=1
    )
    if pca.n_components_ >= 3:
        plot_biplot(
            X_pca, pca, available_metrics, FIG_DIR / "biplot_pc1_pc3.png", pc1=0, pc2=2
        )

    # PC distributions
    plot_pc_distributions(X_pca, pca, FIG_DIR / "pc_distributions.png")

    # PC-Performance heatmap
    if len(corr_df) > 0:
        plot_pc_performance_heatmap(
            corr_df, FIG_DIR / "pc_performance_correlations.png"
        )

    # 10. SUMMARY
    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)

    print("\nPCA Summary:")
    print(f"  - Input: {len(available_metrics)} mouse metrics")
    print(f"  - Samples: {len(df_clean)} trials")
    print(f"  - Components: {pca.n_components_}")
    print(
        f"  - Top 3 PCs explain: {np.sum(pca.explained_variance_ratio_[:3]) * 100:.1f}% variance"
    )
    print(f"  - Significant PC-performance correlations: {len(sig_corrs)}")

    print("\nOutputs saved to:")
    print(f"  - Statistics: {OUTPUT_DIR}")
    print(f"  - Figures: {FIG_DIR}")

    print("\nFiles created:")
    for f in OUTPUT_DIR.glob("pca_*.csv"):
        print(f"  - {f.name}")
    for f in OUTPUT_DIR.glob("mouse_metrics_with_pcs.csv"):
        print(f"  - {f.name}")
    for f in FIG_DIR.glob("*.png"):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
