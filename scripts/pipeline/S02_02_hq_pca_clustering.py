"""K-means clustering on SPQ, PDI, and CAPS subscales to compute HQ composite scores.

Produces hallucinatory_quotient_scores.csv with continuous HQ_composite and
cluster assignments used by all downstream HQ-dependent analyses.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def load_scale_data():
    """
    Load SPQ, PDI, and CAPS scale data from v5 dataset.

    IMPORTANT: Uses _FULL.csv files which contain subscale columns (_a, _b, _c).
    The non-FULL files only have yes/no responses without subscale ratings.
    """
    V5_DATA_DIR = PROJECT_ROOT / "data" / "human_v5"

    # Load SPQ (FULL version has all items)
    spq_path = V5_DATA_DIR / "spq_scale_FULL.csv"
    if not spq_path.exists():
        spq_path = V5_DATA_DIR / "spq_scale.csv"
    df_spq = pd.read_csv(spq_path) if spq_path.exists() else None

    # Load PDI (FULL version has subscale columns _a, _b, _c)
    pdi_path = V5_DATA_DIR / "pdi_scale_FULL.csv"
    if not pdi_path.exists():
        pdi_path = V5_DATA_DIR / "pdi_scale.csv"
    df_pdi = pd.read_csv(pdi_path) if pdi_path.exists() else None

    # Load CAPS (FULL version has subscale columns _a, _b, _c)
    caps_path = V5_DATA_DIR / "caps_scale_FULL.csv"
    if not caps_path.exists():
        caps_path = V5_DATA_DIR / "caps_scale.csv"
    df_caps = pd.read_csv(caps_path) if caps_path.exists() else None

    log.info(f"Loaded SPQ: {len(df_spq) if df_spq is not None else 0} participants")
    log.info(f"Loaded PDI: {len(df_pdi) if df_pdi is not None else 0} participants")
    log.info(f"Loaded CAPS: {len(df_caps) if df_caps is not None else 0} participants")

    return df_spq, df_pdi, df_caps


def load_subscales_from_cleaned_data():
    """
    Load pre-computed subscales from human_data_filtered.csv.
    This uses the properly extracted subscales from the data pipeline.

    Returns: DataFrame with participant-level subscale scores
    """
    V5_DATA_DIR = PROJECT_ROOT / "data" / "human_v5"
    cleaned_path = V5_DATA_DIR / "human_data_filtered.csv"

    if not cleaned_path.exists():
        log.error(f"{cleaned_path} not found")
        return None

    df = pd.read_csv(cleaned_path)
    log.info(f"Loaded {len(df)} trials from cleaned data")

    # Get unique participant-level subscales
    # These are already computed by 01.3_extract_and_integrate_scales.py
    # Column names are uppercase (e.g., PDI_Distress, CAPS_Endorsement)

    # PDI subscales (uppercase format)
    pdi_cols = [
        "PDI_Endorsement",
        "PDI_Distress",
        "PDI_Preoccupation",
        "PDI_Conviction",
    ]
    available_pdi = [c for c in pdi_cols if c in df.columns]

    # CAPS subscales (uppercase format) - note: Intensity not Intrusiveness
    caps_cols = [
        "CAPS_Endorsement",
        "CAPS_Distress",
        "CAPS_Frequency",
        "CAPS_Intensity",
    ]
    available_caps = [c for c in caps_cols if c in df.columns]

    # SPQ subscales (Raine 3-factor model)
    spq_cols = [
        "SPQ_CognitivePerceptual",
        "SPQ_Interpersonal",
        "SPQ_Disorganized",
    ]
    available_spq = [c for c in spq_cols if c in df.columns]

    all_subscale_cols = available_pdi + available_caps + available_spq

    if not all_subscale_cols:
        log.error("No subscale columns found in cleaned data")
        log.info(
            f"Available columns: {[c for c in df.columns if any(x in c for x in ['PDI', 'CAPS', 'SPQ'])]}"
        )
        return None

    # Get unique participant-level values (subscales are constant per participant)
    df_participant = df.groupby("participant")[all_subscale_cols].first().reset_index()

    log.info(f"Found {len(df_participant)} participants with subscales:")
    log.info("PDI subscales: %s", available_pdi)
    log.info("CAPS subscales: %s", available_caps)
    log.info("SPQ subscales: %s", available_spq)

    # Verify subscale values are correct (not all zeros)
    for col in available_pdi + available_caps:
        nonzero = (df_participant[col] > 0).sum()
        if nonzero == 0:
            log.warning(
                f"{col} has all zeros - subscales may not be extracted correctly"
            )

    return df_participant


def compute_spq_subscales(df_spq):
    """Compute SPQ-BRU subscales using the Raine (1991) 3-factor model.

    The 32 SPQ-BRU items map to 8 original SPQ subscales (4 items each),
    which group into 3 Raine factors:

    Cognitive-Perceptual (14 items)
        q1-q4   Ideas of Reference
        q5-q6   Suspiciousness (primary loading on CP)
        q21-q24 Magical Thinking
        q29-q32 Unusual Perceptual Experiences

    Interpersonal (10 items)
        q7-q12  No Close Friends + Constricted Affect
        q17-q20 Social Anxiety

    Disorganized (8 items)
        q13-q16 Eccentric Behavior
        q25-q28 Odd Speech

    Output columns: SPQ_CognitivePerceptual, SPQ_Interpersonal,
    SPQ_Disorganized, SPQ_Total.

    References
    ----------
    Raine, A. (1991). The SPQ: A scale for the assessment of schizotypal
    personality based on DSM-III-R criteria. Schizophrenia Bulletin, 17(4).

    Davidson, C. A., et al. (2016). SPQ-BRU: Schizotypal Personality
    Questionnaire -- Brief Revised Updated.
    """
    spq_cols = [col for col in df_spq.columns if "spu_bru.block_1/q" in col]

    # Extract question numbers
    q_cols = []
    for col in spq_cols:
        parts = col.split("/")
        if len(parts) > 1:
            q_num = parts[1].replace("q", "")
            if q_num.isdigit():
                q_cols.append((int(q_num), col))

    q_cols.sort()

    # Raine (1991) 3-factor mapping for SPQ-BRU 32 items.
    # Non-consecutive item assignments based on original subscale groupings.
    subscales = {
        "CognitivePerceptual": (
            list(range(1, 7)) + list(range(21, 25)) + list(range(29, 33))
        ),  # 14 items: IR(q1-4) + SU(q5-6) + MT(q21-24) + UP(q29-32)
        "Interpersonal": (
            list(range(7, 13)) + list(range(17, 21))
        ),  # 10 items: NCF+CA(q7-12) + SA(q17-20)
        "Disorganized": (
            list(range(13, 17)) + list(range(25, 29))
        ),  # 8 items: EB(q13-16) + OS(q25-28)
    }

    subscale_scores = {"participant": df_spq["participant"]}

    total = None
    for subscale_name, q_items in subscales.items():
        subscale_cols = [col for q_num, col in q_cols if q_num in q_items]
        if subscale_cols:
            score = df_spq[subscale_cols].sum(axis=1)
            subscale_scores[f"SPQ_{subscale_name}"] = score
            total = score if total is None else total + score
            log.info(f"SPQ {subscale_name}: {len(subscale_cols)} items")

    # SPQ_Total = sum of all 3 subscales (all 32 items)
    if total is not None:
        subscale_scores["SPQ_Total"] = total

    return pd.DataFrame(subscale_scores)


def compute_pdi_subscales(df_pdi):
    """
    Compute PDI scores.

    PDI measures delusion proneness with:
    - Yes/No responses (presence)
    - Distress, Preoccupation, Conviction ratings (if yes)
    """
    pdi_cols = [
        col
        for col in df_pdi.columns
        if "pdi.block_1/q" in col and not col.endswith(("_a", "_b", "_c"))
    ]

    # Total endorsement (number of "yes" responses)
    pdi_endorsement = 0
    pdi_distress = []
    pdi_preoccupation = []
    pdi_conviction = []

    for col in pdi_cols:
        q_num = col.split("/")[-1]

        # Endorsement (yes/no)
        if col in df_pdi.columns:
            # Convert boolean/string to numeric
            endorsed = df_pdi[col].apply(lambda x: 1 if str(x).upper() == "TRUE" else 0)
            pdi_endorsement += endorsed

            # Ratings (if endorsed)
            distress_col = col + "_a"
            preoccupation_col = col + "_b"
            conviction_col = col + "_c"

            if distress_col in df_pdi.columns:
                pdi_distress.append(df_pdi[distress_col].fillna(0))
            if preoccupation_col in df_pdi.columns:
                pdi_preoccupation.append(df_pdi[preoccupation_col].fillna(0))
            if conviction_col in df_pdi.columns:
                pdi_conviction.append(df_pdi[conviction_col].fillna(0))

    subscale_scores = {
        "participant": df_pdi["participant"],
        "PDI_Endorsement": pdi_endorsement,
        "PDI_Distress": pd.concat(pdi_distress, axis=1).sum(axis=1)
        if pdi_distress
        else 0,
        "PDI_Preoccupation": pd.concat(pdi_preoccupation, axis=1).sum(axis=1)
        if pdi_preoccupation
        else 0,
        "PDI_Conviction": pd.concat(pdi_conviction, axis=1).sum(axis=1)
        if pdi_conviction
        else 0,
    }

    log.info("PDI subscales: Endorsement, Distress, Preoccupation, Conviction")

    return pd.DataFrame(subscale_scores)


def compute_caps_subscales(df_caps):
    """
    Compute CAPS scores.

    CAPS measures anomalous perceptual experiences with:
    - Yes/No responses (presence)
    - Distress, Intensity, Frequency ratings (if yes)
    """
    caps_cols = [
        col
        for col in df_caps.columns
        if "cape.block_1/q" in col and not col.endswith(("_a", "_b", "_c"))
    ]

    # Total endorsement (number of "yes" responses)
    caps_endorsement = 0
    caps_distress = []
    caps_intensity = []
    caps_frequency = []

    for col in caps_cols:
        q_num = col.split("/")[-1]

        # Endorsement (yes/no)
        if col in df_caps.columns:
            endorsed = df_caps[col].apply(
                lambda x: 1 if str(x).upper() == "TRUE" else 0
            )
            caps_endorsement += endorsed

            # Ratings (if endorsed)
            distress_col = col + "_a"
            intensity_col = col + "_b"
            frequency_col = col + "_c"

            if distress_col in df_caps.columns:
                caps_distress.append(df_caps[distress_col].fillna(0))
            if intensity_col in df_caps.columns:
                caps_intensity.append(df_caps[intensity_col].fillna(0))
            if frequency_col in df_caps.columns:
                caps_frequency.append(df_caps[frequency_col].fillna(0))

    subscale_scores = {
        "participant": df_caps["participant"],
        "CAPS_Endorsement": caps_endorsement,
        "CAPS_Distress": pd.concat(caps_distress, axis=1).sum(axis=1)
        if caps_distress
        else 0,
        "CAPS_Intensity": pd.concat(caps_intensity, axis=1).sum(axis=1)
        if caps_intensity
        else 0,
        "CAPS_Frequency": pd.concat(caps_frequency, axis=1).sum(axis=1)
        if caps_frequency
        else 0,
    }

    log.info("CAPS subscales: Endorsement, Distress, Intensity, Frequency")

    return pd.DataFrame(subscale_scores)


def perform_pca_analysis(df_subscales, output_dir):
    """
    Perform PCA on scale subscales.
    """
    # Prepare data
    feature_cols = [col for col in df_subscales.columns if col != "participant"]
    X = df_subscales[feature_cols].values

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA()
    pca_scores = pca.fit_transform(X_scaled)

    log.info("PCA Results:")
    log.info(f"Number of components: {pca.n_components_}")
    log.info(f"Explained variance ratio: {pca.explained_variance_ratio_[:5]}")
    log.info(f"Cumulative variance: {np.cumsum(pca.explained_variance_ratio_)[:5]}")

    # Create DataFrame with PC scores
    df_pca = df_subscales[["participant"]].copy()
    for i in range(min(5, pca.n_components_)):
        df_pca[f"PC{i + 1}"] = pca_scores[:, i]

    # Plot scree plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Scree plot
    ax = axes[0, 0]
    n_components = min(10, pca.n_components_)
    ax.bar(range(1, n_components + 1), pca.explained_variance_ratio_[:n_components])
    ax.set_xlabel("Principal Component", fontsize=12)
    ax.set_ylabel("Variance Explained", fontsize=12)
    ax.set_title("Scree Plot", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")

    # Plot 2: Cumulative variance
    ax = axes[0, 1]
    cumsum = np.cumsum(pca.explained_variance_ratio_[:n_components])
    ax.plot(
        range(1, n_components + 1),
        cumsum,
        "o-",
        linewidth=2,
        markersize=8,
        color="green",
    )
    ax.axhline(0.8, color="red", linestyle="--", label="80% threshold")
    ax.set_xlabel("Number of Components", fontsize=12)
    ax.set_ylabel("Cumulative Variance Explained", fontsize=12)
    ax.set_title("Cumulative Variance Explained", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 3: Loadings heatmap (first 5 PCs)
    ax = axes[1, 0]
    n_pcs_to_show = min(5, pca.n_components_)
    loadings = pca.components_[:n_pcs_to_show, :]

    im = ax.imshow(loadings, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
    ax.set_yticks(range(n_pcs_to_show))
    ax.set_yticklabels([f"PC{i + 1}" for i in range(n_pcs_to_show)])
    ax.set_xticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha="right", fontsize=9)
    ax.set_title("PCA Loadings Heatmap", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Loading")

    # Plot 4: PC1 vs PC2 scatter
    ax = axes[1, 1]
    ax.scatter(
        pca_scores[:, 0],
        pca_scores[:, 1],
        alpha=0.6,
        s=50,
        edgecolors="black",
        linewidth=0.5,
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)", fontsize=12)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)", fontsize=12)
    ax.set_title("PC1 vs PC2", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    plt.tight_layout()
    output_path = output_dir / "pca_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved: %s", output_path)
    plt.close()

    return pca, pca_scores, X_scaled, feature_cols, df_pca


def determine_optimal_clusters(X, output_dir, max_k=10):
    """
    Determine optimal number of clusters using elbow method and silhouette score.
    """
    inertias = []
    silhouette_scores = []
    K_range = range(2, min(max_k + 1, len(X)))

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Elbow plot
    ax = axes[0]
    ax.plot(K_range, inertias, "o-", linewidth=2, markersize=8, color="blue")
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel("Inertia (Within-cluster sum of squares)", fontsize=12)
    ax.set_title("Elbow Method for Optimal k", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)

    # Silhouette plot
    ax = axes[1]
    ax.plot(K_range, silhouette_scores, "o-", linewidth=2, markersize=8, color="green")
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel("Silhouette Score", fontsize=12)
    ax.set_title("Silhouette Score for Optimal k", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)

    # Mark maximum silhouette score
    max_idx = np.argmax(silhouette_scores)
    optimal_k = list(K_range)[max_idx]
    ax.scatter(
        [optimal_k],
        [silhouette_scores[max_idx]],
        s=200,
        color="red",
        marker="*",
        zorder=5,
        label=f"Optimal k={optimal_k}",
    )
    ax.legend()

    plt.tight_layout()
    output_path = output_dir / "optimal_clusters.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved: %s", output_path)
    plt.close()

    log.info("Optimal k (by silhouette): %s", optimal_k)
    log.info("Silhouette scores: %s", silhouette_scores)

    return optimal_k


def perform_kmeans_clustering(pca_scores, n_clusters, output_dir):
    """
    Perform k-means clustering on PCA scores.
    """
    # Use first few PCs (capturing 80% variance)
    n_pcs_to_use = 3  # Typically 2-4 PCs
    X_pca = pca_scores[:, :n_pcs_to_use]

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)

    log.info("K-means Clustering:")
    log.info("Number of clusters: %s", n_clusters)
    log.info(f"Silhouette score: {silhouette_score(X_pca, cluster_labels):.3f}")
    log.info(f"Cluster sizes: {np.bincount(cluster_labels)}")

    return cluster_labels, kmeans


def create_radar_plot(df_subscales, cluster_labels, feature_cols, output_dir):
    """
    Create radar plot showing the profile of each cluster.
    """
    n_clusters = len(np.unique(cluster_labels))

    # Compute cluster centroids (normalized)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_subscales[feature_cols].values)

    cluster_profiles = []
    for cluster_id in range(n_clusters):
        mask = cluster_labels == cluster_id
        cluster_mean = X_scaled[mask].mean(axis=0)
        cluster_profiles.append(cluster_mean)

    # Create radar plot
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection="polar"))

    # Angles for each subscale
    angles = np.linspace(0, 2 * np.pi, len(feature_cols), endpoint=False).tolist()
    angles += angles[:1]  # Close the plot

    # Plot each cluster
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
    for i, profile in enumerate(cluster_profiles):
        values = profile.tolist()
        values += values[:1]  # Close the plot

        ax.plot(
            angles,
            values,
            "o-",
            linewidth=2,
            label=f"Cluster {i + 1} (n={np.sum(cluster_labels == i)})",
            color=colors[i % len(colors)],
        )
        ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

    # Labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feature_cols, fontsize=10)
    ax.set_ylim(-2, 2)
    ax.set_title(
        "Cluster Profiles: Radar Plot\n(Standardized Scores)",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)

    plt.tight_layout()
    output_path = output_dir / "cluster_radar_plot.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info("Saved: %s", output_path)
    plt.close()


def main():
    """Main analysis pipeline."""
    log.info("HALLUCINATORY QUOTIENT: K-MEANS CLUSTERING ANALYSIS")

    # ALWAYS compute from raw scale files to avoid circular dependency
    # (human_data_filtered.csv depends on HQ scores, so we can't read from it)
    log.info("1. Loading scale data from raw files...")
    log.info(
        "NOTE: Always computing from raw *_scale_FULL.csv files to avoid circular dependency"
    )
    df_spq, df_pdi, df_caps = load_scale_data()

    # Compute subscales from raw data
    log.info("2. Computing subscales from raw scale files...")
    df_spq_sub = compute_spq_subscales(df_spq) if df_spq is not None else None
    df_pdi_sub = compute_pdi_subscales(df_pdi) if df_pdi is not None else None
    df_caps_sub = compute_caps_subscales(df_caps) if df_caps is not None else None

    # Deduplicate each scale file (keep first occurrence per participant)
    if df_spq_sub is not None:
        n_before = len(df_spq_sub)
        df_spq_sub = df_spq_sub.drop_duplicates(subset=["participant"], keep="first")
        if len(df_spq_sub) < n_before:
            log.info(f"SPQ: Deduplicated {n_before} -> {len(df_spq_sub)} participants")

    if df_pdi_sub is not None:
        n_before = len(df_pdi_sub)
        df_pdi_sub = df_pdi_sub.drop_duplicates(subset=["participant"], keep="first")
        if len(df_pdi_sub) < n_before:
            log.info(f"PDI: Deduplicated {n_before} -> {len(df_pdi_sub)} participants")

    if df_caps_sub is not None:
        n_before = len(df_caps_sub)
        df_caps_sub = df_caps_sub.drop_duplicates(subset=["participant"], keep="first")
        if len(df_caps_sub) < n_before:
            log.info(
                f"CAPS: Deduplicated {n_before} -> {len(df_caps_sub)} participants"
            )

    # Merge all subscales (outer join to keep all participants, then filter NaNs later)
    log.info("3. Merging subscales...")
    df_subscales = df_spq_sub
    if df_pdi_sub is not None and df_subscales is not None:
        df_subscales = df_subscales.merge(df_pdi_sub, on="participant", how="outer")
    elif df_pdi_sub is not None:
        df_subscales = df_pdi_sub
    if df_caps_sub is not None and df_subscales is not None:
        df_subscales = df_subscales.merge(df_caps_sub, on="participant", how="outer")
    elif df_caps_sub is not None:
        df_subscales = df_caps_sub

    log.info(
        f"Merged dataset: {len(df_subscales)} participants with {len(df_subscales.columns) - 1} subscales"
    )

    output_dir = PROJECT_ROOT / "figures" / "v5" / "hallucinatory_quotient"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Drop rows with NaN values (some participants may have missing scale data)
    log.info("4. Checking for missing data...")
    feature_cols = [col for col in df_subscales.columns if col != "participant"]
    n_before = len(df_subscales)
    df_subscales = df_subscales.dropna(subset=feature_cols)
    n_after = len(df_subscales)
    if n_before > n_after:
        log.info(
            f"Dropped {n_before - n_after} participants with missing subscale data"
        )
    log.info(f"Final clean dataset: {len(df_subscales)} participants")

    # Standardize subscales for clustering
    log.info("5. Standardizing subscales...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_subscales[feature_cols])
    log.info(f"Standardized {len(feature_cols)} subscales")

    # Determine optimal clusters on standardized subscales
    log.info("5. Determining optimal number of clusters...")
    optimal_k = determine_optimal_clusters(X_scaled, output_dir)

    # Perform k-means clustering directly on standardized subscales
    log.info("6. Performing k-means clustering on subscales...")

    # K=2 clustering (default/optimal)
    log.info("Running k=2 clustering...")
    kmeans_k2 = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels_k2 = kmeans_k2.fit_predict(X_scaled)
    df_subscales["cluster_k2"] = labels_k2
    log.info(f"K=2 cluster sizes: {np.bincount(labels_k2)}")

    # K=3 clustering
    log.info("Running k=3 clustering...")
    kmeans_k3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels_k3 = kmeans_k3.fit_predict(X_scaled)
    df_subscales["cluster_k3"] = labels_k3
    # Temporarily store numeric labels - will assign proper labels after HQ_composite is computed
    df_subscales["cluster_k3_label"] = labels_k3  # Will be updated below
    log.info(f"K=3 cluster sizes: {np.bincount(labels_k3)}")

    # Compute composite HQ score (sum of all subscale z-scores)
    log.info("7. Computing composite HQ score...")
    df_subscales["HQ_composite"] = X_scaled.sum(axis=1)
    log.info(
        f"HQ composite range: [{df_subscales['HQ_composite'].min():.2f}, {df_subscales['HQ_composite'].max():.2f}]"
    )

    # ---- 7b. Compute HQ variant composites ----
    log.info("7b. Computing HQ variant composites...")

    # Define subscale column name groups
    pdi_col_names = [
        "PDI_Endorsement",
        "PDI_Distress",
        "PDI_Preoccupation",
        "PDI_Conviction",
    ]
    caps_col_names = [
        "CAPS_Endorsement",
        "CAPS_Distress",
        "CAPS_Frequency",
        "CAPS_Intensity",
    ]
    spq_col_names = [
        "SPQ_CognitivePerceptual",
        "SPQ_Interpersonal",
        "SPQ_Disorganized",
    ]

    def _zscore(x):
        """Z-score a Series (mean=0, std=1)."""
        return (x - x.mean()) / x.std()

    # 1. pdi_caps_composite: sum of 8 PDI+CAPS z-scored subscales, then z-score
    pdi_caps_idx = [feature_cols.index(c) for c in pdi_col_names + caps_col_names]
    df_subscales["pdi_caps_composite"] = _zscore(X_scaled[:, pdi_caps_idx].sum(axis=1))

    # 2. pc1_score: first principal component of all 12 subscales, then z-score
    pca_variant = PCA(n_components=1)
    pc1_raw = pca_variant.fit_transform(X_scaled)[:, 0]
    df_subscales["pc1_score"] = _zscore(pc1_raw)
    log.info(
        f"  PC1 explained variance: {pca_variant.explained_variance_ratio_[0]:.3f}"
    )

    # 3. pdi_total: sum of 4 PDI z-scored subscales, then z-score
    pdi_idx = [feature_cols.index(c) for c in pdi_col_names]
    df_subscales["pdi_total"] = _zscore(X_scaled[:, pdi_idx].sum(axis=1))

    # 4. caps_total: sum of 4 CAPS z-scored subscales, then z-score
    caps_idx = [feature_cols.index(c) for c in caps_col_names]
    df_subscales["caps_total"] = _zscore(X_scaled[:, caps_idx].sum(axis=1))

    # 5. spq_total: sum of 3 SPQ z-scored subscales (Raine 3-factor), then z-score
    spq_idx = [feature_cols.index(c) for c in spq_col_names]
    df_subscales["spq_total"] = _zscore(X_scaled[:, spq_idx].sum(axis=1))

    # 6. perceptual_composite: z(CAPS_Total_raw) + z(SPQ_CogPerc_raw), then z-score
    caps_total_raw = df_subscales[caps_col_names].sum(axis=1)
    spq_cogperc_raw = df_subscales["SPQ_CognitivePerceptual"]
    df_subscales["perceptual_composite"] = _zscore(
        _zscore(caps_total_raw) + _zscore(spq_cogperc_raw)
    )

    # 7. belief_composite: z(PDI_Total_raw) + z(SPQ_Interpersonal + SPQ_Disorganized)
    #    SPQ_other = non-CP SPQ items (Raine Interpersonal + Disorganized factors)
    pdi_total_raw = df_subscales[pdi_col_names].sum(axis=1)
    spq_other_raw = (
        df_subscales["SPQ_Interpersonal"] + df_subscales["SPQ_Disorganized"]
    )
    df_subscales["belief_composite"] = _zscore(
        _zscore(pdi_total_raw) + _zscore(spq_other_raw)
    )

    # 8. spq_cogperceptual: standalone SPQ CognitivePerceptual subscale, z-scored
    df_subscales["spq_cogperceptual"] = _zscore(
        df_subscales["SPQ_CognitivePerceptual"]
    )

    # 9. spq_disorganized: standalone SPQ Disorganized subscale, z-scored
    df_subscales["spq_disorganized"] = _zscore(df_subscales["SPQ_Disorganized"])

    # 10. pc2_score: second principal component (SPQ vs PDI contrast), z-scored
    pca_2 = PCA(n_components=2)
    pc2_raw = pca_2.fit_transform(X_scaled)[:, 1]
    df_subscales["pc2_score"] = _zscore(pc2_raw)
    log.info(
        f"  PC2 explained variance: {pca_2.explained_variance_ratio_[1]:.3f}"
    )

    # Log variant statistics and correlations with HQ_composite
    variant_cols = [
        "pdi_caps_composite",
        "pc1_score",
        "pdi_total",
        "caps_total",
        "spq_total",
        "perceptual_composite",
        "belief_composite",
        "spq_cogperceptual",
        "spq_disorganized",
        "pc2_score",
    ]
    for vc in variant_cols:
        r = df_subscales[vc].corr(df_subscales["HQ_composite"])
        log.info(
            f"  {vc}: mean={df_subscales[vc].mean():.3f}, "
            f"std={df_subscales[vc].std():.3f}, "
            f"range=[{df_subscales[vc].min():.2f}, {df_subscales[vc].max():.2f}], "
            f"r(HQ_composite)={r:.3f}"
        )

    # Assign labels to k=3 clusters
    k3_means = df_subscales.groupby("cluster_k3")["HQ_composite"].mean().sort_values()
    k3_label_map = {
        k3_means.index[0]: "Low HQ",
        k3_means.index[1]: "Medium HQ",
        k3_means.index[2]: "High HQ",
    }
    df_subscales["cluster_k3_label"] = df_subscales["cluster_k3"].map(k3_label_map)

    # Create radar plot using k=2 numeric clusters for visualization
    cluster_labels = labels_k2
    log.info("8. Creating radar plot...")
    create_radar_plot(df_subscales, cluster_labels, feature_cols, output_dir)

    # Save results (subscales + all cluster assignments)
    output_csv = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"
    df_subscales.to_csv(output_csv, index=False)
    log.info("10. Saved subscale scores and cluster assignments to %s", output_csv)
    log.info(f"Columns saved: {list(df_subscales.columns)}")

    log.info("ANALYSIS COMPLETE")
    log.info("Key findings:")
    log.info("- Identified %s distinct participant types", optimal_k)
    log.info(f"- Clustering based on {len(feature_cols)} subscale dimensions")
    log.info("Outputs saved to: %s", output_dir)


if __name__ == "__main__":
    main()
