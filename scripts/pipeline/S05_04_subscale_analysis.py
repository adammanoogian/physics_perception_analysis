#!/usr/bin/env python3
"""Subscale-level analysis: 13 psychometric subscales x 15 conditions correlations and PCA.

Tests which individual subscales (PDI, CAPS, SPQ) drive behavioral associations
beyond the HQ composite, with correlation heatmaps and combined PCA.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_FILE = PROJECT_ROOT / "data/human_v5/human_data_filtered.csv"
HQ_FILE = PROJECT_ROOT / "data/hallucinatory_quotient_scores.csv"
FIGURES_DIR = PROJECT_ROOT / "figures/v5/subscale_analysis"
DATA_OUTPUT_DIR = PROJECT_ROOT / "data/human_v5/analysis_outputs"

# === CONFIG ===
SUBSCALES = [
    "HQ_composite",
    "PDI_Endorsement",
    "PDI_Distress",
    "PDI_Preoccupation",
    "PDI_Conviction",
    "CAPS_Endorsement",
    "CAPS_Distress",
    "CAPS_Intensity",
    "CAPS_Frequency",
    "SPQ_Paranoid",
    "SPQ_Negative",
    "SPQ_Disorganized",
    "SPQ_CognitivePerceptual",
]

SUBSCALE_LABELS = {
    "HQ_composite": "HQ Composite",
    "PDI_Endorsement": "PDI: Endorse",
    "PDI_Distress": "PDI: Distress",
    "PDI_Preoccupation": "PDI: Preoccup",
    "PDI_Conviction": "PDI: Convict",
    "CAPS_Endorsement": "CAPS: Endorse",
    "CAPS_Distress": "CAPS: Distress",
    "CAPS_Intensity": "CAPS: Intensity",
    "CAPS_Frequency": "CAPS: Frequency",
    "SPQ_Paranoid": "SPQ: Paranoid",
    "SPQ_Negative": "SPQ: Negative",
    "SPQ_Disorganized": "SPQ: Disorg",
    "SPQ_CognitivePerceptual": "SPQ: CogPerc",
}

SUBSCALE_SHORT = {
    "PDI_Endorsement": "PDI_End",
    "PDI_Distress": "PDI_Dis",
    "PDI_Preoccupation": "PDI_Pre",
    "PDI_Conviction": "PDI_Con",
    "CAPS_Endorsement": "CAPS_End",
    "CAPS_Distress": "CAPS_Dis",
    "CAPS_Intensity": "CAPS_Int",
    "CAPS_Frequency": "CAPS_Frq",
    "SPQ_Paranoid": "SPQ_Par",
    "SPQ_Negative": "SPQ_Neg",
    "SPQ_Disorganized": "SPQ_Dis",
    "SPQ_CognitivePerceptual": "SPQ_Cog",
}

CONDITION_CONFIG = {
    "egress": {
        "subcondition": "egress",
        "level_col": "egress_abs",
        "levels": [4.5, 7.5, 15.0],
        "error_metric": "abs_error_raw_directional",
    },
    "temporal": {
        "subcondition": "temporal",
        "level_col": "temporal",
        "levels": [1, 2, 3, 4, 5],
        "error_metric": "abs_error_raw_directional",
    },
    "overlap": {
        "subcondition": "overlap",
        "level_col": "overlap",
        "levels": [0.75, 0.9, 1.1, 1.25],
        "error_metric": "abs_error_raw_directional",
    },
    "mass_size": {
        "subcondition": "mass+size",
        "level_col": "mass_size_ratio",
        "levels": ["light", "balanced", "heavy"],
        "error_metric": "abs_error_raw_directional",
    },
}

CONDITION_LABELS = {
    ("egress", 4.5): "Egress |4.5|",
    ("egress", 7.5): "Egress |7.5|",
    ("egress", 15.0): "Egress |15|",
    ("temporal", 1): "Temporal 1f",
    ("temporal", 2): "Temporal 2f",
    ("temporal", 3): "Temporal 3f",
    ("temporal", 4): "Temporal 4f",
    ("temporal", 5): "Temporal 5f",
    ("overlap", 0.75): "Overlap 0.75",
    ("overlap", 0.9): "Overlap 0.9",
    ("overlap", 1.1): "Overlap 1.1",
    ("overlap", 1.25): "Overlap 1.25",
    ("mass_size", "light"): "Mass/Size: Light",
    ("mass_size", "balanced"): "Mass/Size: Balanced",
    ("mass_size", "heavy"): "Mass/Size: Heavy",
}

CONDITION_ORDER = [
    "Egress |4.5|",
    "Egress |7.5|",
    "Egress |15|",
    "Temporal 1f",
    "Temporal 2f",
    "Temporal 3f",
    "Temporal 4f",
    "Temporal 5f",
    "Overlap 0.75",
    "Overlap 0.9",
    "Overlap 1.1",
    "Overlap 1.25",
    "Mass/Size: Light",
    "Mass/Size: Balanced",
    "Mass/Size: Heavy",
]


def load_data():
    """Load behavioral data and prepare subscales."""
    log.info("Loading data...")
    df = pd.read_csv(DATA_FILE)
    log.info(f"Loaded: {len(df)} trials, {df['participant'].nunique()} participants")

    # Compute derived columns
    df["abs_error_raw_directional"] = df["error_raw_directional"].abs()
    df["egress_abs"] = df["egress"].abs()
    df["mass_size_ratio"] = "balanced"
    df.loc[df["mass"] < 1, "mass_size_ratio"] = "light"
    df.loc[df["mass"] > 1, "mass_size_ratio"] = "heavy"

    # Z-score the subscales at participant level
    log.info("Z-scoring subscales...")
    subscale_cols = [s for s in SUBSCALES if s in df.columns]

    # Get unique participant-level subscale values
    participant_subscales = (
        df.groupby("participant")[subscale_cols].first().reset_index()
    )

    # Z-score each subscale
    for col in subscale_cols:
        mean_val = participant_subscales[col].mean()
        std_val = participant_subscales[col].std()
        if std_val > 0:
            participant_subscales[f"{col}_z"] = (
                participant_subscales[col] - mean_val
            ) / std_val

    # Merge z-scored values back
    z_cols = ["participant"] + [
        f"{s}_z" for s in subscale_cols if f"{s}_z" in participant_subscales.columns
    ]
    df = df.merge(participant_subscales[z_cols], on="participant", how="left")

    return df, subscale_cols


# CORRELATION ANALYSIS


def compute_participant_level_metrics(df, config, level):
    """Aggregate to participant level for a specific condition/level."""
    mask = df["subcondition"] == config["subcondition"]
    level_col = config["level_col"]

    if level_col == "mass_size_ratio":
        mask = mask & (df[level_col] == level)
    else:
        mask = mask & (np.isclose(df[level_col], level, atol=0.01))

    subset = df[mask].copy()
    if len(subset) < 10:
        return None

    # Aggregate behavioral metrics
    agg_dict = {config["error_metric"]: "mean", "slider.response": "mean"}

    # Add z-scored subscales
    for subscale in SUBSCALES:
        z_col = f"{subscale}_z"
        if z_col in subset.columns:
            agg_dict[z_col] = "first"

    result = subset.groupby("participant").agg(agg_dict).reset_index()
    result = result.rename(
        columns={
            config["error_metric"]: "mean_error",
            "slider.response": "mean_confidence",
        }
    )
    return result


def compute_all_correlations(df, subscale_cols):
    """Compute correlations for all conditions/levels using z-scored subscales."""
    log.info("Computing correlations...")
    results = []

    for condition, config in CONDITION_CONFIG.items():
        for level in config["levels"]:
            participant_df = compute_participant_level_metrics(df, config, level)
            if participant_df is None:
                continue

            key = (condition, level)
            label = CONDITION_LABELS.get(key, f"{condition}_{level}")

            # Compute correlations with z-scored subscales
            for subscale in subscale_cols:
                z_col = f"{subscale}_z"
                if z_col not in participant_df.columns:
                    continue

                valid = participant_df[
                    [z_col, "mean_error", "mean_confidence"]
                ].dropna()
                if len(valid) < 10:
                    continue

                r_err, p_err = stats.pearsonr(valid[z_col], valid["mean_error"])
                r_conf, p_conf = stats.pearsonr(valid[z_col], valid["mean_confidence"])

                results.append(
                    {
                        "condition": condition,
                        "level": level,
                        "label": label,
                        "subscale": subscale,
                        "r_error": r_err,
                        "p_error": p_err,
                        "r_confidence": r_conf,
                        "p_confidence": p_conf,
                        "n": len(valid),
                    }
                )

    return pd.DataFrame(results)


def create_correlation_heatmap(df, output_path=None):
    """Create heatmap showing r-values by subscale x condition."""
    log.info("Creating correlation heatmap...")
    r_col = "r_error"
    p_col = "p_error"

    # Filter to subscales in our order
    df_filtered = df[df["subscale"].isin(SUBSCALES)]

    # Create pivot table
    pivot_r = df_filtered.pivot(index="label", columns="subscale", values=r_col)
    pivot_p = df_filtered.pivot(index="label", columns="subscale", values=p_col)

    # Reorder columns and rows
    cols_present = [s for s in SUBSCALES if s in pivot_r.columns]
    rows_present = [c for c in CONDITION_ORDER if c in pivot_r.index]

    pivot_r = pivot_r.loc[rows_present, cols_present]
    pivot_p = pivot_p.loc[rows_present, cols_present]

    # Create annotation matrix with significance stars
    annot = pivot_r.copy().astype(str)
    for i in range(len(pivot_r)):
        for j in range(len(pivot_r.columns)):
            r_val = pivot_r.iloc[i, j]
            p_val = pivot_p.iloc[i, j]
            if pd.isna(r_val):
                annot.iloc[i, j] = ""
            elif p_val < 0.001:
                annot.iloc[i, j] = f"{r_val:.2f}***"
            elif p_val < 0.01:
                annot.iloc[i, j] = f"{r_val:.2f}**"
            elif p_val < 0.05:
                annot.iloc[i, j] = f"{r_val:.2f}*"
            else:
                annot.iloc[i, j] = f"{r_val:.2f}"

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 10))

    # Plot heatmap
    sns.heatmap(
        pivot_r,
        cmap="RdBu_r",
        center=0,
        vmin=-0.45,
        vmax=0.45,
        annot=annot,
        fmt="",
        ax=ax,
        annot_kws={"fontsize": 8},
        cbar_kws={"label": "Pearson r (error)", "shrink": 0.8},
    )

    # Update column labels
    col_labels = [SUBSCALE_LABELS.get(c, c) for c in cols_present]
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)

    # Add vertical lines to separate scale groups
    hq_end = 1 if "HQ_composite" in cols_present else 0
    pdi_end = hq_end + sum(1 for c in cols_present if c.startswith("PDI"))
    caps_end = pdi_end + sum(1 for c in cols_present if c.startswith("CAPS"))

    for x in [hq_end, pdi_end, caps_end]:
        if 0 < x < len(cols_present):
            ax.axvline(x=x, color="black", linewidth=2)

    # Add horizontal lines to separate condition types
    n_egress = sum(1 for c in rows_present if c.startswith("Egress"))
    n_temporal = sum(1 for c in rows_present if c.startswith("Temporal"))
    n_overlap = sum(1 for c in rows_present if c.startswith("Overlap"))

    for y in [n_egress, n_egress + n_temporal, n_egress + n_temporal + n_overlap]:
        if 0 < y < len(rows_present):
            ax.axhline(y=y, color="black", linewidth=1.5)

    ax.set_title(
        "Subscale x Condition Correlations: Absolute Error\n"
        "(* p<.05, ** p<.01, *** p<.001)",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax.set_ylabel("Condition", fontsize=11)
    ax.set_xlabel("Psychometric Subscale", fontsize=11)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        log.info("Saved: %s", output_path)

    plt.close(fig)
    return fig


def create_forest_plot(df, output_path=None):
    """Create forest plot of top significant effects with confidence intervals."""
    log.info("Creating forest plot...")
    r_col = "r_error"
    p_col = "p_error"
    n_top = 20

    # Filter to significant effects and sort by |r|
    sig_df = df[df[p_col] < 0.05].copy()
    sig_df["abs_r"] = sig_df[r_col].abs()
    sig_df = sig_df.sort_values("abs_r", ascending=False).head(n_top)

    if len(sig_df) == 0:
        log.info("No significant error correlations found")
        return None

    # Compute confidence intervals (Fisher z transformation)
    def compute_ci(r, n, alpha=0.05):
        z = np.arctanh(r)
        se = 1 / np.sqrt(n - 3)
        z_crit = stats.norm.ppf(1 - alpha / 2)
        z_lower = z - z_crit * se
        z_upper = z + z_crit * se
        r_lower = np.tanh(z_lower)
        r_upper = np.tanh(z_upper)
        return r_lower, r_upper

    sig_df["r_lower"] = sig_df.apply(lambda x: compute_ci(x[r_col], x["n"])[0], axis=1)
    sig_df["r_upper"] = sig_df.apply(lambda x: compute_ci(x[r_col], x["n"])[1], axis=1)

    # Create labels
    sig_df["label_full"] = sig_df.apply(
        lambda x: f"{x['label']} x {SUBSCALE_LABELS.get(x['subscale'], x['subscale'])}",
        axis=1,
    )

    # Determine colors by subscale family
    def get_color(subscale):
        if subscale == "HQ_composite":
            return "#7f7f7f"
        elif subscale.startswith("PDI"):
            return "#d62728"
        elif subscale.startswith("CAPS"):
            return "#1f77b4"
        elif subscale.startswith("SPQ"):
            return "#2ca02c"
        return "#333333"

    sig_df["color"] = sig_df["subscale"].apply(get_color)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, max(8, n_top * 0.4)))

    # Plot forest plot
    for i, (idx, row) in enumerate(sig_df.iterrows()):
        y = len(sig_df) - 1 - i

        ax.errorbar(
            row[r_col],
            y,
            xerr=[[row[r_col] - row["r_lower"]], [row["r_upper"] - row[r_col]]],
            fmt="o",
            color=row["color"],
            markersize=8,
            capsize=4,
            capthick=1.5,
            elinewidth=1.5,
        )

        if row[p_col] < 0.001:
            stars = "***"
        elif row[p_col] < 0.01:
            stars = "**"
        else:
            stars = "*"

        ax.text(
            row["r_upper"] + 0.02, y, stars, va="center", fontsize=10, fontweight="bold"
        )

    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_yticks(range(len(sig_df)))
    ax.set_yticklabels(sig_df["label_full"].values[::-1], fontsize=9)

    ax.set_xlabel("Pearson r (95% CI)", fontsize=11)
    ax.set_xlim(-0.1, 0.55)

    ax.set_title(
        f"Top {len(sig_df)} Significant Subscale-Error Correlations\n"
        "(* p<.05, ** p<.01, *** p<.001)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="#7f7f7f", label="HQ Composite"),
        Patch(facecolor="#d62728", label="PDI subscales"),
        Patch(facecolor="#1f77b4", label="CAPS subscales"),
        Patch(facecolor="#2ca02c", label="SPQ subscales"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        log.info("Saved: %s", output_path)

    plt.close(fig)
    return fig


def run_correlation_analysis(df, subscale_cols, dry_run=False):
    """Run full correlation analysis."""
    log.info("SUBSCALE CORRELATION ANALYSIS")

    results_df = compute_all_correlations(df, subscale_cols)

    if not dry_run:
        results_path = DATA_OUTPUT_DIR / "subscale_correlations_summary.csv"
        results_df.to_csv(results_path, index=False)
        log.info("Saved: %s", results_path)

        # Create figures
        create_correlation_heatmap(
            results_df, output_path=FIGURES_DIR / "subscale_correlations_heatmap.png"
        )

        create_forest_plot(
            results_df,
            output_path=FIGURES_DIR / "subscale_correlations_top_effects.png",
        )

    # Print summary
    n_sig_error = (results_df["p_error"] < 0.05).sum()
    n_sig_conf = (results_df["p_confidence"] < 0.05).sum()
    n_total = len(results_df)

    log.info("Total correlation tests: %s", n_total)
    log.info(
        f"Significant error correlations: {n_sig_error} ({100 * n_sig_error / n_total:.1f}%)"
    )
    log.info(
        f"Significant confidence correlations: {n_sig_conf} ({100 * n_sig_conf / n_total:.1f}%)"
    )

    log.info("Top subscales by # significant error correlations:")
    for subscale in SUBSCALES:
        n_sig = (
            (results_df["subscale"] == subscale) & (results_df["p_error"] < 0.05)
        ).sum()
        n_conds = (results_df["subscale"] == subscale).sum()
        if n_sig > 0:
            log.info(f"{SUBSCALE_LABELS.get(subscale, subscale)}: {n_sig}/{n_conds}")

    return results_df


# PCA ANALYSIS


def create_pca_feature_matrix(df):
    """Create participant-level feature matrix with subscales + behavioral metrics."""
    log.info("Creating PCA feature matrix...")
    participants = df["participant"].unique()
    feature_dict = {p: {} for p in participants}

    # Get subscales (first value per participant)
    for p in participants:
        p_data = df[df["participant"] == p].iloc[0]
        for subscale in SUBSCALES[1:]:  # Skip HQ_composite for PCA
            if subscale in df.columns:
                feature_dict[p][subscale] = p_data[subscale]

    # Get behavioral metrics by condition/level
    for condition, config in CONDITION_CONFIG.items():
        subcondition = config["subcondition"]
        level_col = config["level_col"]
        error_metric = config["error_metric"]

        for level in config["levels"]:
            # Filter to this condition/level
            mask = df["subcondition"] == subcondition
            if level_col == "mass_size_ratio":
                mask = mask & (df[level_col] == level)
            else:
                mask = mask & (np.isclose(df[level_col], level, atol=0.01))

            subset = df[mask]

            # Create column names
            level_str = str(level).replace(".", "_").replace("-", "n")
            err_col = f"err_{condition[:3]}_{level_str}"
            conf_col = f"conf_{condition[:3]}_{level_str}"

            # Aggregate per participant
            for p in participants:
                p_trials = subset[subset["participant"] == p]
                if len(p_trials) > 0:
                    feature_dict[p][err_col] = p_trials[error_metric].mean()
                    feature_dict[p][conf_col] = p_trials["slider.response"].mean()
                else:
                    feature_dict[p][err_col] = np.nan
                    feature_dict[p][conf_col] = np.nan

    # Convert to dataframe
    feature_df = pd.DataFrame.from_dict(feature_dict, orient="index")
    feature_df.index.name = "participant"
    feature_df = feature_df.reset_index()

    subscale_count = len([c for c in feature_df.columns if c in SUBSCALES[1:]])
    behavioral_count = feature_df.shape[1] - 1 - subscale_count
    log.info(f"Feature matrix shape: {feature_df.shape}")
    log.info("Subscales: %s, Behavioral: %s", subscale_count, behavioral_count)

    return feature_df


def run_pca_analysis_internal(feature_df, n_components=10):
    """Run PCA on combined subscale + behavioral feature matrix."""
    # Get feature columns (exclude participant)
    feature_cols = [c for c in feature_df.columns if c != "participant"]

    subscale_cols = [c for c in feature_cols if c in SUBSCALES[1:]]
    behavioral_cols = [c for c in feature_cols if c not in SUBSCALES[1:]]

    # Handle missing values - impute with column means
    valid_df = feature_df.copy()
    for col in feature_cols:
        valid_df[col] = valid_df[col].fillna(valid_df[col].mean())

    # Extract features and standardize
    X = valid_df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Run PCA
    pca = PCA(n_components=min(n_components, len(feature_cols)))
    pca_scores = pca.fit_transform(X_scaled)

    # Create loadings dataframe
    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_cols,
        columns=[f"PC{i + 1}" for i in range(pca.n_components_)],
    )

    var_explained = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(var_explained)

    log.info("Variance explained by top 5 components:")
    for i in range(min(5, len(var_explained))):
        log.info(
            f"PC{i + 1}: {var_explained[i] * 100:.1f}% (cumulative: {cumulative_var[i] * 100:.1f}%)"
        )

    return (
        pca,
        loadings,
        var_explained,
        feature_cols,
        subscale_cols,
        behavioral_cols,
        valid_df,
    )


def create_scree_plot(var_explained, output_path=None):
    """Create scree plot showing variance explained."""
    log.info("Creating scree plot...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    n_components = len(var_explained)
    x = range(1, n_components + 1)

    # Individual variance
    axes[0].bar(x, var_explained * 100, color="steelblue", alpha=0.7)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Variance Explained (%)")
    axes[0].set_title("Scree Plot")
    axes[0].set_xticks(x)

    # Cumulative variance
    cumulative = np.cumsum(var_explained) * 100
    axes[1].plot(x, cumulative, "bo-", linewidth=2, markersize=8)
    axes[1].axhline(y=80, color="red", linestyle="--", alpha=0.7, label="80% threshold")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Variance Explained (%)")
    axes[1].set_title("Cumulative Variance")
    axes[1].set_xticks(x)
    axes[1].legend()
    axes[1].set_ylim(0, 105)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        log.info("Saved: %s", output_path)

    plt.close(fig)
    return fig


def create_loadings_heatmap(
    loadings, subscale_cols, behavioral_cols, var_explained, output_path=None
):
    """Create heatmap of PCA loadings, organized by variable type."""
    log.info("Creating loadings heatmap...")
    # Reorder rows: subscales first, then error, then confidence
    err_cols = sorted([c for c in behavioral_cols if c.startswith("err_")])
    conf_cols = sorted([c for c in behavioral_cols if c.startswith("conf_")])
    ordered_cols = subscale_cols + err_cols + conf_cols

    loadings_ordered = loadings.loc[ordered_cols]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 16))

    # Plot heatmap (first 6 PCs)
    n_pcs = min(6, loadings.shape[1])
    sns.heatmap(
        loadings_ordered.iloc[:, :n_pcs],
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=0.5,
        annot=True,
        fmt=".2f",
        ax=ax,
        cbar_kws={"label": "Loading"},
    )

    # Add horizontal lines to separate variable types
    ax.axhline(y=len(subscale_cols), color="black", linewidth=2)
    ax.axhline(y=len(subscale_cols) + len(err_cols), color="black", linewidth=2)

    # Add labels for sections
    ax.text(
        -0.5,
        len(subscale_cols) / 2,
        "SUBSCALES",
        ha="right",
        va="center",
        fontsize=10,
        fontweight="bold",
        rotation=90,
    )
    ax.text(
        -0.5,
        len(subscale_cols) + len(err_cols) / 2,
        "ERROR",
        ha="right",
        va="center",
        fontsize=10,
        fontweight="bold",
        rotation=90,
    )
    ax.text(
        -0.5,
        len(subscale_cols) + len(err_cols) + len(conf_cols) / 2,
        "CONFIDENCE",
        ha="right",
        va="center",
        fontsize=10,
        fontweight="bold",
        rotation=90,
    )

    # Update x-axis labels with variance explained
    xlabels = [f"PC{i + 1}\n({var_explained[i] * 100:.1f}%)" for i in range(n_pcs)]
    ax.set_xticklabels(xlabels)

    # Shorten y-axis labels
    ylabels = []
    for c in ordered_cols:
        if c in SUBSCALE_SHORT:
            ylabels.append(SUBSCALE_SHORT[c])
        else:
            ylabels.append(c.replace("err_", "E:").replace("conf_", "C:"))
    ax.set_yticklabels(ylabels, fontsize=8)

    ax.set_title(
        "PCA Loadings: Subscales + Behavioral Metrics\n(variables grouped by type)",
        fontsize=12,
        fontweight="bold",
    )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        log.info("Saved: %s", output_path)

    plt.close(fig)
    return fig


def create_biplot(
    pca, loadings, var_explained, feature_cols, subscale_cols, output_path=None
):
    """Create biplot showing PC1 vs PC2 with variable loadings as arrows."""
    log.info("Creating biplot...")
    fig, ax = plt.subplots(figsize=(14, 12))

    # Get loadings for PC1 and PC2
    pc1_loadings = loadings["PC1"].values
    pc2_loadings = loadings["PC2"].values

    scale = 3

    # Plot arrows for each variable
    for i, col in enumerate(feature_cols):
        if col in subscale_cols:
            if col.startswith("PDI"):
                color = "#e41a1c"
                alpha = 0.8
            elif col.startswith("CAPS"):
                color = "#377eb8"
                alpha = 0.8
            else:
                color = "#4daf4a"
                alpha = 0.8
        elif col.startswith("err_"):
            color = "#ff7f00"
            alpha = 0.6
        else:
            color = "#984ea3"
            alpha = 0.6

        ax.arrow(
            0,
            0,
            pc1_loadings[i] * scale,
            pc2_loadings[i] * scale,
            head_width=0.05,
            head_length=0.03,
            fc=color,
            ec=color,
            alpha=alpha,
        )

        label = SUBSCALE_SHORT.get(
            col, col.replace("err_", "E:").replace("conf_", "C:")
        )

        offset = 1.1
        ax.text(
            pc1_loadings[i] * scale * offset,
            pc2_loadings[i] * scale * offset,
            label,
            fontsize=7,
            ha="center",
            va="center",
            alpha=0.9,
        )

    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="#e41a1c", label="PDI subscales"),
        Patch(facecolor="#377eb8", label="CAPS subscales"),
        Patch(facecolor="#4daf4a", label="SPQ subscales"),
        Patch(facecolor="#ff7f00", label="Error metrics"),
        Patch(facecolor="#984ea3", label="Confidence metrics"),
    ]
    ax.legend(handles=legend_elements, loc="upper left")

    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel(f"PC1 ({var_explained[0] * 100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_explained[1] * 100:.1f}% variance)", fontsize=12)
    ax.set_title(
        "PCA Biplot: Subscales and Behavioral Metrics\n(arrows show variable loadings)",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        log.info("Saved: %s", output_path)

    plt.close(fig)
    return fig


def run_pca_analysis(df, dry_run=False):
    """Run full PCA analysis."""
    log.info("COMBINED PCA ANALYSIS")

    feature_df = create_pca_feature_matrix(df)

    if not dry_run:
        # Save feature matrix
        feature_path = DATA_OUTPUT_DIR / "pca_feature_matrix.csv"
        feature_df.to_csv(feature_path, index=False)
        log.info("Saved: %s", feature_path)

    # Run PCA
    (
        pca,
        loadings,
        var_explained,
        feature_cols,
        subscale_cols,
        behavioral_cols,
        valid_df,
    ) = run_pca_analysis_internal(feature_df)

    if not dry_run:
        # Save loadings
        loadings_path = DATA_OUTPUT_DIR / "pca_loadings.csv"
        loadings.to_csv(loadings_path)
        log.info("Saved: %s", loadings_path)

        # Create visualizations
        create_scree_plot(var_explained, output_path=FIGURES_DIR / "pca_scree.png")

        create_loadings_heatmap(
            loadings,
            subscale_cols,
            behavioral_cols,
            var_explained,
            output_path=FIGURES_DIR / "pca_loadings_heatmap.png",
        )

        create_biplot(
            pca,
            loadings,
            var_explained,
            feature_cols,
            subscale_cols,
            output_path=FIGURES_DIR / "pca_biplot.png",
        )

    return pca, loadings, var_explained


def main():
    parser = argparse.ArgumentParser(description="Subscale-level analysis")
    parser.add_argument(
        "--correlations", action="store_true", help="Run correlation analysis only"
    )
    parser.add_argument("--pca", action="store_true", help="Run PCA analysis only")
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview mode (no file output)"
    )
    args = parser.parse_args()

    # Default: run both
    run_corr = args.correlations or (not args.correlations and not args.pca)
    run_pca = args.pca or (not args.correlations and not args.pca)

    log.info("SUBSCALE-LEVEL ANALYSIS")

    if args.dry_run:
        log.info("** DRY RUN MODE - No files will be saved **")
    else:
        # Create output directories
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, subscale_cols = load_data()

    if run_corr:
        run_correlation_analysis(df, subscale_cols, dry_run=args.dry_run)

    if run_pca:
        run_pca_analysis(df, dry_run=args.dry_run)

    log.info("ANALYSIS COMPLETE")

    if not args.dry_run:
        log.info("Outputs:")
        log.info("Figures: %s", FIGURES_DIR)
        log.info("Data: %s", DATA_OUTPUT_DIR)


if __name__ == "__main__":
    main()
