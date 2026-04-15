#!/usr/bin/env python3
"""Combined hierarchical Bayesian GLMM pooling HQ slopes across conditions.

Model: theta[cl] = mu_global + tau_theta * theta_raw (non-centered partial pooling)
Pools condition-level HQ slopes to estimate overall HQ effect (mu_global) on
error/confidence, with separate deviating and non-deviating model groups.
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

warnings.filterwarnings("ignore")

import pymc as pm
from scipy.stats import gaussian_kde

DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
FIG_DIR = PROJECT_ROOT / "figures" / "v5" / "bayesian_summary"


from S06_01_bayesian_glmm_hq_outcome import (
    EGRESS_BASED_CONDITIONS,
    HQ_VARIANTS,
    get_condition_configs,
    normalize_confidence,
    print_diagnostics,
    run_diagnostics,
    sample_model,
)

# CONDITION-LEVEL MAPS

DEVIATING_CONDITIONS = [
    "egress_magnitude",
    "mass_size",
    "egress_temporal",
    "egress_overlap",
]
NON_DEVIATING_CONDITIONS = ["temporal", "overlap"]

# Flat condition-level index maps for each group
DEVIATING_CL_MAP = [
    # cl, condition, level, label
    (0, "egress_magnitude", 4.5, "|4.5|"),
    (1, "egress_magnitude", 7.5, "|7.5|"),
    (2, "egress_magnitude", 15.0, "|15|"),
    (3, "mass_size", 0.6, "Light (0.6)"),
    (4, "mass_size", 1.0, "Balanced (1.0)"),
    (5, "mass_size", 1.4, "Heavy (1.4)"),
    (6, "egress_temporal", 2, "2 frames"),
    (7, "egress_temporal", 5, "5 frames"),
    (8, "egress_overlap", 0.75, "0.75 ratio"),
    (9, "egress_overlap", 1.25, "1.25 ratio"),
]

NON_DEVIATING_CL_MAP = [
    (0, "temporal", 1, "1 frame"),
    (1, "temporal", 2, "2 frames"),
    (2, "temporal", 3, "3 frames"),
    (3, "temporal", 4, "4 frames"),
    (4, "temporal", 5, "5 frames"),
    (5, "overlap", 0.75, "0.75"),
    (6, "overlap", 0.9, "0.90"),
    (7, "overlap", 1.1, "1.10"),
    (8, "overlap", 1.25, "1.25"),
]

MODEL_GROUPS = {
    "deviating": {
        "conditions": DEVIATING_CONDITIONS,
        "cl_map": DEVIATING_CL_MAP,
        "n_cls": 10,
        "description": "Deviating conditions (egress_mag, mass_size, egress+temporal, egress+overlap)",
    },
    "non_deviating": {
        "conditions": NON_DEVIATING_CONDITIONS,
        "cl_map": NON_DEVIATING_CL_MAP,
        "n_cls": 9,
        "description": "Non-deviating conditions (temporal, overlap)",
    },
}

# Condition display names (for figure labels)
CONDITION_DISPLAY = {
    "egress_magnitude": "Egress",
    "temporal": "Temporal",
    "overlap": "Overlap",
    "mass_size": "Mass+Size",
    "egress_temporal": "Egress+Temporal",
    "egress_overlap": "Egress+Overlap",
}


# DATA PREPARATION


def prepare_combined_data(df, hq, group, outcome="error", covariates=False, hq_variant="HQ_composite"):
    """
    Stack all conditions in a group, z-score outcomes within each condition-level,
    and create shared participant indices.

    Parameters
    ----------
    df : DataFrame
        Main data (human_data_filtered.csv)
    hq : DataFrame
        HQ scores
    group : str
        'deviating' or 'non_deviating'
    outcome : str
        'error' or 'confidence'
    covariates : bool
        If True, include trial-level covariates
    hq_variant : str
        HQ predictor column name (default: HQ_composite)

    Returns
    -------
    data : DataFrame
        Stacked, z-scored data with cl_idx, participant_idx, HQ_z, outcome_z
    n_participants : int
    n_cl : int
    cl_info : list of dict
        Per-cl metadata (condition, level, label, n_obs, outcome_mean, outcome_std)
    """
    group_info = MODEL_GROUPS[group]
    cl_map = group_info["cl_map"]
    n_cl = group_info["n_cls"]

    all_configs = get_condition_configs()

    # Merge HQ variant column once
    hq_col = hq_variant
    if hq_col not in df.columns:
        if hq_col not in hq.columns:
            raise ValueError(
                f"HQ variant '{hq_col}' not found in HQ scores CSV. "
                f"Available: {[c for c in hq.columns if c != 'participant']}"
            )
        df = df.merge(hq[["participant", hq_col]], on="participant", how="left")

    # Normalize confidence if needed
    if outcome == "confidence" and "conf_norm" not in df.columns:
        df["conf_norm"] = df.groupby("participant", group_keys=False).apply(
            normalize_confidence
        )

    stacked = []
    cl_info = []

    for cl_idx, cond_name, level_val, level_label in cl_map:
        config = all_configs[cond_name]

        # Filter to subcondition
        cond_data = df[df["subcondition"] == config["subcondition"]].copy()
        cond_data = config["create_level"](cond_data)

        # Filter to specific level
        level_col = config["level_col"]
        cond_data = cond_data[cond_data[level_col] == level_val].copy()

        # Select outcome column
        if outcome == "error":
            outcome_col = config["error_col"]
        else:
            outcome_col = "conf_norm"

        # Drop missing
        cond_data = cond_data.dropna(subset=[hq_col, outcome_col])

        if len(cond_data) == 0:
            log.warning(f"No data for cl={cl_idx} ({cond_name} {level_label})")
            continue

        # Store raw outcome and z-score within this condition-level
        raw_vals = cond_data[outcome_col].values
        raw_mean = raw_vals.mean()
        raw_std = raw_vals.std()
        if raw_std > 0:
            cond_data["outcome_z"] = (raw_vals - raw_mean) / raw_std
        else:
            cond_data["outcome_z"] = 0.0

        cond_data["cl_idx"] = cl_idx
        cond_data["_condition"] = cond_name
        cond_data["_level"] = level_val
        cond_data["_level_label"] = level_label

        stacked.append(cond_data)
        cl_info.append(
            {
                "cl_idx": cl_idx,
                "condition": cond_name,
                "level": level_val,
                "label": level_label,
                "n_obs": len(cond_data),
                "outcome_mean": raw_mean,
                "outcome_std": raw_std,
            }
        )

    data = pd.concat(stacked, ignore_index=True)

    # Z-score HQ variant globally across the stacked data
    hq_mean = data[hq_col].mean()
    hq_std = data[hq_col].std()
    data["HQ_z"] = (data[hq_col] - hq_mean) / hq_std

    # Log correlation with HQ_composite if using a variant
    if hq_col != "HQ_composite" and "HQ_composite" in data.columns:
        r = data[hq_col].corr(data["HQ_composite"])
        log.info("Correlation %s vs HQ_composite: r=%.3f", hq_col, r)

    # Create shared participant index across all conditions in the group
    participants = data["participant"].unique()
    participant_map = {p: i for i, p in enumerate(participants)}
    data["participant_idx"] = data["participant"].map(participant_map)
    n_participants = len(participants)

    # Covariates
    covariate_cols = None
    if covariates:
        cov_universal = ["ball_B_speed_z", "trial_number_z"]
        lag_col = "lag1_error_z" if outcome == "error" else "lag1_confidence_z"
        covariate_cols = cov_universal + [lag_col]

        # trajectory_category dummies (set to 0 for non-egress rows)
        data["tc_opposing"] = 0.0
        data["tc_concordant"] = 0.0
        for cond_name in EGRESS_BASED_CONDITIONS:
            mask = data["_condition"] == cond_name
            if "trajectory_category" in data.columns:
                data.loc[mask, "tc_opposing"] = (
                    data.loc[mask, "trajectory_category"] == "Opposing"
                ).astype(float)
                data.loc[mask, "tc_concordant"] = (
                    data.loc[mask, "trajectory_category"] == "Concordant"
                ).astype(float)
        covariate_cols.extend(["tc_opposing", "tc_concordant"])

        # Check columns exist
        missing = [c for c in covariate_cols if c not in data.columns]
        if missing:
            raise ValueError(
                f"Missing covariate columns: {missing}. "
                "Run S01_04_compute_trial_covariates.py first."
            )

        # Drop rows with NaN in lag column
        n_before = len(data)
        data = data.dropna(subset=[lag_col]).copy()
        n_dropped = n_before - len(data)
        log.info("Covariates enabled: %s", covariate_cols)
        log.info(
            f"Dropped {n_dropped} rows with NaN lag ({100 * n_dropped / n_before:.1f}%)"
        )

        # Re-index participants after dropping
        participants = data["participant"].unique()
        participant_map = {p: i for i, p in enumerate(participants)}
        data["participant_idx"] = data["participant"].map(participant_map)
        n_participants = len(participants)

    data["cl_idx"] = data["cl_idx"].astype(int)
    data["participant_idx"] = data["participant_idx"].astype(int)

    log.info(
        f"Stacked data: {len(data)} trials, {n_participants} participants, {n_cl} condition-levels"
    )
    for info in cl_info:
        log.info(
            f"cl={info['cl_idx']:2d} | {CONDITION_DISPLAY.get(info['condition'], info['condition']):>15s} {info['label']:>15s} | N={info['n_obs']:5d} | mean={info['outcome_mean']:+.4f} std={info['outcome_std']:.4f}"
        )

    return data, n_participants, n_cl, cl_info, covariate_cols


# MODEL BUILDING


def build_combined_model(
    data, n_participants, n_cl, wide_priors=False, covariate_cols=None
):
    """
    Build combined hierarchical PyMC model with non-centered parameterization.

    Parameters
    ----------
    data : DataFrame
        Stacked data with outcome_z, HQ_z, cl_idx, participant_idx
    n_participants : int
    n_cl : int
        Number of condition-levels
    wide_priors : bool
        Double all prior SDs
    covariate_cols : list of str or None
    """
    cl_idx = data["cl_idx"].values
    participant_idx = data["participant_idx"].values
    hq_z = data["HQ_z"].values
    observed = data["outcome_z"].values

    # Prior SDs
    mu_global_sd = 0.2
    tau_theta_sd = 0.1
    alpha_sd = 0.5
    sigma_sd = 0.5
    tau_u_sd = 0.3
    beta_cov_sd = 0.2

    if wide_priors:
        mu_global_sd *= 2
        tau_theta_sd *= 2
        alpha_sd *= 2
        sigma_sd *= 2
        tau_u_sd *= 2
        beta_cov_sd *= 2
        log.info("[WIDE PRIORS] All prior SDs doubled")

    coords = {
        "cl": range(n_cl),
        "participant": range(n_participants),
        "obs": range(len(data)),
    }

    with pm.Model(coords=coords) as model:
        # === DATA ===
        cl_idx_data = pm.Data("cl_idx", cl_idx, dims="obs")
        participant_idx_data = pm.Data("participant_idx", participant_idx, dims="obs")
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # === HIERARCHICAL HQ SLOPES (non-centered) ===
        mu_global = pm.Normal("mu_global", mu=0, sigma=mu_global_sd)
        tau_theta = pm.HalfNormal("tau_theta", sigma=tau_theta_sd)
        theta_raw = pm.Normal("theta_raw", mu=0, sigma=1, dims="cl")
        theta = pm.Deterministic("theta", mu_global + tau_theta * theta_raw, dims="cl")

        # === PER-CL INTERCEPTS ===
        alpha = pm.Normal("alpha", mu=0, sigma=alpha_sd, dims="cl")

        # === PER-CL RESIDUAL SDs ===
        sigma = pm.HalfNormal("sigma", sigma=sigma_sd, dims="cl")

        # === SHARED PARTICIPANT RANDOM INTERCEPTS (non-centered) ===
        tau_u = pm.HalfNormal("tau_u", sigma=tau_u_sd)
        u_raw = pm.Normal("u_raw", mu=0, sigma=1, dims="participant")
        u = pm.Deterministic("u", tau_u * u_raw, dims="participant")

        # === LINEAR PREDICTOR ===
        mu = (
            alpha[cl_idx_data]
            + theta[cl_idx_data] * hq_z_data
            + u[participant_idx_data]
        )

        # === COVARIATES ===
        if covariate_cols:
            for cov_name in covariate_cols:
                cov_data = pm.Data(f"cov_{cov_name}", data[cov_name].values, dims="obs")
                beta_cov = pm.Normal(f"beta_cov_{cov_name}", mu=0, sigma=beta_cov_sd)
                mu = mu + beta_cov * cov_data

        # === LIKELIHOOD ===
        y = pm.Normal(
            "y", mu=mu, sigma=sigma[cl_idx_data], observed=observed, dims="obs"
        )

    return model, coords


# POSTERIOR EXTRACTION


def extract_global_posterior(trace):
    """Extract mu_global posterior summary."""
    samples = trace.posterior["mu_global"].values.flatten()
    return {
        "parameter": "mu_global",
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples)),
        "ci_2.5": float(np.percentile(samples, 2.5)),
        "ci_97.5": float(np.percentile(samples, 97.5)),
        "ci_5": float(np.percentile(samples, 5)),
        "ci_95": float(np.percentile(samples, 95)),
        "prob_positive": float(np.mean(samples > 0)),
        "prob_negative": float(np.mean(samples < 0)),
    }


def extract_heterogeneity(trace):
    """Extract tau_theta posterior and compute I² analog."""
    tau_samples = trace.posterior["tau_theta"].values.flatten()

    # I² analog: proportion of total variance due to between-cl heterogeneity
    # I² = tau² / (tau² + median(sigma²/n_per_cl))
    # Approximation: use sigma posterior means
    sigma_samples = trace.posterior["sigma"].values
    sigma_means = sigma_samples.mean(axis=(0, 1))  # mean sigma per cl
    median_within = float(np.median(sigma_means**2))

    tau_sq = tau_samples**2
    i_squared = tau_sq / (tau_sq + median_within)

    return {
        "tau_theta_mean": float(np.mean(tau_samples)),
        "tau_theta_std": float(np.std(tau_samples)),
        "tau_theta_ci_2.5": float(np.percentile(tau_samples, 2.5)),
        "tau_theta_ci_97.5": float(np.percentile(tau_samples, 97.5)),
        "I2_mean": float(np.mean(i_squared)),
        "I2_ci_2.5": float(np.percentile(i_squared, 2.5)),
        "I2_ci_97.5": float(np.percentile(i_squared, 97.5)),
        "median_within_var": median_within,
    }


def extract_shrunk_slopes(trace, n_cl):
    """Extract per-cl theta posteriors as DataFrame."""
    theta_samples = trace.posterior["theta"].values  # (chains, draws, n_cl)
    theta_flat = theta_samples.reshape(-1, n_cl)

    rows = []
    for cl in range(n_cl):
        samples = theta_flat[:, cl]
        rows.append(
            {
                "cl_idx": cl,
                "shrunk_mean": float(np.mean(samples)),
                "shrunk_std": float(np.std(samples)),
                "shrunk_ci_2.5": float(np.percentile(samples, 2.5)),
                "shrunk_ci_97.5": float(np.percentile(samples, 97.5)),
                "prob_positive": float(np.mean(samples > 0)),
                "prob_negative": float(np.mean(samples < 0)),
            }
        )

    return pd.DataFrame(rows)


def compute_condition_means(trace, cl_map):
    """Compute condition-level averages from theta posteriors (post-hoc)."""
    theta_samples = trace.posterior["theta"].values.reshape(-1, len(cl_map))

    # Group cl indices by condition
    cond_cls = {}
    for cl_idx, cond_name, level_val, label in cl_map:
        cond_cls.setdefault(cond_name, []).append(cl_idx)

    rows = []
    for cond_name, cl_indices in cond_cls.items():
        # Average theta samples across cls within this condition
        cond_samples = theta_samples[:, cl_indices].mean(axis=1)
        rows.append(
            {
                "condition": cond_name,
                "condition_display": CONDITION_DISPLAY.get(cond_name, cond_name),
                "n_cls": len(cl_indices),
                "mean": float(np.mean(cond_samples)),
                "std": float(np.std(cond_samples)),
                "ci_2.5": float(np.percentile(cond_samples, 2.5)),
                "ci_97.5": float(np.percentile(cond_samples, 97.5)),
                "prob_positive": float(np.mean(cond_samples > 0)),
                "prob_negative": float(np.mean(cond_samples < 0)),
            }
        )

    return pd.DataFrame(rows)


def load_unshrunken_estimates(group, outcome):
    """
    Load S06_01 simple slopes CSVs as unshrunken estimates.

    Returns DataFrame with columns: cl_idx, condition, level, label,
    unshrunk_mean, unshrunk_ci_2.5, unshrunk_ci_97.5
    """
    cl_map = MODEL_GROUPS[group]["cl_map"]

    prefix = (
        "bayesian_simple_slopes"
        if outcome == "error"
        else "bayesian_confidence_simple_slopes"
    )

    rows = []
    for cl_idx, cond_name, level_val, level_label in cl_map:
        csv_path = OUTPUT_DIR / f"{prefix}_{cond_name}.csv"
        if not csv_path.exists():
            log.warning(f"Missing unshrunken estimates: {csv_path.name}")
            rows.append(
                {
                    "cl_idx": cl_idx,
                    "condition": cond_name,
                    "level": level_val,
                    "label": level_label,
                    "unshrunk_mean": np.nan,
                    "unshrunk_ci_2.5": np.nan,
                    "unshrunk_ci_97.5": np.nan,
                }
            )
            continue

        df_slopes = pd.read_csv(csv_path)
        # Match by level value
        match = df_slopes[df_slopes["level"] == level_val]
        if len(match) == 0:
            # Try approximate match for floats
            match = df_slopes[
                np.isclose(df_slopes["level"].values, level_val, atol=0.01)
            ]

        if len(match) > 0:
            row = match.iloc[0]
            rows.append(
                {
                    "cl_idx": cl_idx,
                    "condition": cond_name,
                    "level": level_val,
                    "label": level_label,
                    "unshrunk_mean": float(row["mean"]),
                    "unshrunk_ci_2.5": float(row["ci_2.5"]),
                    "unshrunk_ci_97.5": float(row["ci_97.5"]),
                }
            )
        else:
            log.warning(f"Level {level_val} not found in {csv_path.name}")
            rows.append(
                {
                    "cl_idx": cl_idx,
                    "condition": cond_name,
                    "level": level_val,
                    "label": level_label,
                    "unshrunk_mean": np.nan,
                    "unshrunk_ci_2.5": np.nan,
                    "unshrunk_ci_97.5": np.nan,
                }
            )

    return pd.DataFrame(rows)


def compute_comparison(trace_error, trace_confidence):
    """
    Compute error vs confidence comparison within a group.

    Returns posterior summary for delta = mu_global_error - mu_global_confidence.
    """
    mu_error = trace_error.posterior["mu_global"].values.flatten()
    mu_conf = trace_confidence.posterior["mu_global"].values.flatten()

    # Align sample sizes (take min)
    n = min(len(mu_error), len(mu_conf))
    delta = mu_error[:n] - mu_conf[:n]

    return {
        "delta_mean": float(np.mean(delta)),
        "delta_std": float(np.std(delta)),
        "delta_ci_2.5": float(np.percentile(delta, 2.5)),
        "delta_ci_97.5": float(np.percentile(delta, 97.5)),
        "prob_delta_positive": float(np.mean(delta > 0)),
        "prob_delta_negative": float(np.mean(delta < 0)),
        "mu_error_mean": float(np.mean(mu_error)),
        "mu_confidence_mean": float(np.mean(mu_conf)),
    }


# FIGURES


def create_shrinkage_forest_plot(
    shrunk_df,
    unshrunk_df,
    cl_map,
    global_post,
    group,
    outcome,
    output_path,
    dry_run=False,
):
    """
    Forest plot comparing unshrunken vs shrunk estimates with connecting lines.
    """
    if dry_run:
        log.info("[DRY-RUN] Would save: %s", output_path)
        return

    n_cl = len(cl_map)
    fig, ax = plt.subplots(1, 1, figsize=(10, max(6, n_cl * 0.6 + 2)))

    y_pos = np.arange(n_cl)

    # Merge data
    merged = shrunk_df.merge(unshrunk_df, on="cl_idx", how="left")

    # Unshrunken (blue circles)
    has_unshrunk = ~merged["unshrunk_mean"].isna()
    if has_unshrunk.any():
        ax.errorbar(
            merged.loc[has_unshrunk, "unshrunk_mean"],
            y_pos[has_unshrunk.values] - 0.12,
            xerr=[
                merged.loc[has_unshrunk, "unshrunk_mean"]
                - merged.loc[has_unshrunk, "unshrunk_ci_2.5"],
                merged.loc[has_unshrunk, "unshrunk_ci_97.5"]
                - merged.loc[has_unshrunk, "unshrunk_mean"],
            ],
            fmt="o",
            color="#4292c6",
            capsize=4,
            markersize=7,
            label="Unshrunken (S06_01)",
            linewidth=1.5,
            zorder=3,
        )

    # Shrunk (red squares)
    ax.errorbar(
        merged["shrunk_mean"],
        y_pos + 0.12,
        xerr=[
            merged["shrunk_mean"] - merged["shrunk_ci_2.5"],
            merged["shrunk_ci_97.5"] - merged["shrunk_mean"],
        ],
        fmt="s",
        color="#ef3b2c",
        capsize=4,
        markersize=7,
        label="Shrunk (combined model)",
        linewidth=1.5,
        zorder=3,
    )

    # Connecting lines
    for i, row in merged.iterrows():
        if not np.isnan(row["unshrunk_mean"]):
            ax.plot(
                [row["unshrunk_mean"], row["shrunk_mean"]],
                [i - 0.12, i + 0.12],
                "k--",
                alpha=0.3,
                linewidth=0.8,
            )

    # mu_global reference band
    ax.axvline(
        global_post["mean"],
        color="#2ca02c",
        linewidth=1.5,
        alpha=0.7,
        label=f"mu_global = {global_post['mean']:.4f}",
    )
    ax.axvspan(
        global_post["ci_2.5"], global_post["ci_97.5"], color="#2ca02c", alpha=0.08
    )

    # Zero reference
    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)

    # Y-axis labels: condition + level
    labels = []
    prev_cond = None
    for cl_idx, cond_name, level_val, level_label in cl_map:
        cond_display = CONDITION_DISPLAY.get(cond_name, cond_name)
        if cond_name != prev_cond:
            labels.append(f"{cond_display}: {level_label}")
            prev_cond = cond_name
        else:
            labels.append(f"  {level_label}")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()

    outcome_label = "Error" if outcome == "error" else "Confidence"
    group_label = group.replace("_", "-").title()
    ax.set_xlabel("HQ Effect on Outcome (z-scored)", fontsize=11)
    ax.set_title(
        f"Shrinkage Forest Plot: {group_label} {outcome_label}\n"
        f"mu_global = {global_post['mean']:.4f} "
        f"[{global_post['ci_2.5']:.4f}, {global_post['ci_97.5']:.4f}], "
        f"P(>0) = {global_post['prob_positive']:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_global_posterior_figure(
    global_error,
    global_conf,
    hetero_error,
    hetero_conf,
    trace_error,
    trace_conf,
    group,
    output_path,
    dry_run=False,
):
    """
    2-panel figure: mu_global densities (error vs confidence) + tau_theta densities.
    """
    if dry_run:
        log.info("[DRY-RUN] Would save: %s", output_path)
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: mu_global densities
    ax = axes[0]
    if trace_error is not None:
        mu_err = trace_error.posterior["mu_global"].values.flatten()
        kde_err = gaussian_kde(mu_err)
        x_err = np.linspace(mu_err.min(), mu_err.max(), 300)
        ax.fill_between(
            x_err, kde_err(x_err), alpha=0.3, color="#d62728", label="Error"
        )
        ax.plot(x_err, kde_err(x_err), color="#d62728", linewidth=1.5)

    if trace_conf is not None:
        mu_conf = trace_conf.posterior["mu_global"].values.flatten()
        kde_conf = gaussian_kde(mu_conf)
        x_conf = np.linspace(mu_conf.min(), mu_conf.max(), 300)
        ax.fill_between(
            x_conf, kde_conf(x_conf), alpha=0.3, color="#1f77b4", label="Confidence"
        )
        ax.plot(x_conf, kde_conf(x_conf), color="#1f77b4", linewidth=1.5)

    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("mu_global (overall HQ effect)", fontsize=11)
    ax.set_ylabel("Posterior density", fontsize=11)
    ax.set_title("A. Global HQ Effect", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)

    # Panel B: tau_theta densities
    ax = axes[1]
    if trace_error is not None:
        tau_err = trace_error.posterior["tau_theta"].values.flatten()
        kde_tau_err = gaussian_kde(tau_err)
        x_tau_err = np.linspace(0, np.percentile(tau_err, 99.5), 300)
        ax.fill_between(
            x_tau_err, kde_tau_err(x_tau_err), alpha=0.3, color="#d62728", label="Error"
        )
        ax.plot(x_tau_err, kde_tau_err(x_tau_err), color="#d62728", linewidth=1.5)

    if trace_conf is not None:
        tau_conf = trace_conf.posterior["tau_theta"].values.flatten()
        kde_tau_conf = gaussian_kde(tau_conf)
        x_tau_conf = np.linspace(0, np.percentile(tau_conf, 99.5), 300)
        ax.fill_between(
            x_tau_conf,
            kde_tau_conf(x_tau_conf),
            alpha=0.3,
            color="#1f77b4",
            label="Confidence",
        )
        ax.plot(x_tau_conf, kde_tau_conf(x_tau_conf), color="#1f77b4", linewidth=1.5)

    ax.set_xlabel("tau_theta (between-CL heterogeneity)", fontsize=11)
    ax.set_ylabel("Posterior density", fontsize=11)
    ax.set_title("B. Heterogeneity", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)

    group_label = group.replace("_", "-").title()
    fig.suptitle(
        f"Combined GLMM: {group_label} Conditions",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_comparison_figure(
    comparison, trace_error, trace_confidence, group, output_path, dry_run=False
):
    """
    Density plot of delta = mu_global_error - mu_global_confidence.
    """
    if dry_run:
        log.info("[DRY-RUN] Would save: %s", output_path)
        return

    mu_err = trace_error.posterior["mu_global"].values.flatten()
    mu_conf = trace_confidence.posterior["mu_global"].values.flatten()
    n = min(len(mu_err), len(mu_conf))
    delta = mu_err[:n] - mu_conf[:n]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    kde = gaussian_kde(delta)
    x = np.linspace(delta.min(), delta.max(), 300)
    ax.fill_between(x, kde(x), alpha=0.3, color="#9467bd")
    ax.plot(x, kde(x), color="#9467bd", linewidth=2)

    # CI shading
    ci_lo, ci_hi = np.percentile(delta, [2.5, 97.5])
    mask = (x >= ci_lo) & (x <= ci_hi)
    ax.fill_between(x[mask], kde(x[mask]), alpha=0.15, color="#9467bd")

    ax.axvline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.axvline(
        np.mean(delta),
        color="#9467bd",
        linewidth=2,
        linestyle="-",
        label=f"Mean = {np.mean(delta):.4f}",
    )

    ax.set_xlabel("Delta (mu_global_error - mu_global_confidence)", fontsize=11)
    ax.set_ylabel("Posterior density", fontsize=11)

    group_label = group.replace("_", "-").title()
    ax.set_title(
        f"Error vs Confidence Comparison: {group_label}\n"
        f"Delta = {comparison['delta_mean']:.4f} "
        f"[{comparison['delta_ci_2.5']:.4f}, {comparison['delta_ci_97.5']:.4f}], "
        f"P(delta>0) = {comparison['prob_delta_positive']:.3f}",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def save_results(
    global_post,
    hetero,
    shrunk_df,
    cond_means_df,
    diagnostics_dict,
    passed,
    cl_map,
    unshrunk_df,
    group,
    outcome,
    dry_run=False,
    output_dir=None,
):
    """Save all CSV outputs for one group+outcome."""
    tag = f"{group}_{outcome}"
    if output_dir is None:
        output_dir = OUTPUT_DIR

    if dry_run:
        log.info("[DRY-RUN] Would save CSVs for %s in %s", tag, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Global posterior
    pd.DataFrame([global_post]).to_csv(
        output_dir / f"bayesian_combined_{tag}_global.csv", index=False
    )

    # Heterogeneity
    pd.DataFrame([hetero]).to_csv(
        output_dir / f"bayesian_combined_{tag}_heterogeneity.csv", index=False
    )

    # Shrunk slopes with cl metadata and unshrunken comparison
    cl_meta = pd.DataFrame(
        [
            {"cl_idx": cl, "condition": cond, "level": lvl, "label": lbl}
            for cl, cond, lvl, lbl in cl_map
        ]
    )
    shrunk_out = shrunk_df.merge(cl_meta, on="cl_idx", how="left")
    if unshrunk_df is not None:
        shrunk_out = shrunk_out.merge(
            unshrunk_df[
                ["cl_idx", "unshrunk_mean", "unshrunk_ci_2.5", "unshrunk_ci_97.5"]
            ],
            on="cl_idx",
            how="left",
        )
        # Compute shrinkage percentage
        shrunk_out["shrinkage_pct"] = shrunk_out.apply(
            lambda r: (
                100 * (1 - abs(r["shrunk_mean"]) / abs(r["unshrunk_mean"]))
                if abs(r.get("unshrunk_mean", 0)) > 0.0001
                else 0
            ),
            axis=1,
        )
    shrunk_out.to_csv(
        output_dir / f"bayesian_combined_{tag}_shrunk_slopes.csv", index=False
    )

    # Condition means
    cond_means_df.to_csv(
        output_dir / f"bayesian_combined_{tag}_condition_means.csv", index=False
    )

    # Diagnostics
    diag_row = {**diagnostics_dict, "all_pass": passed}
    pd.DataFrame([diag_row]).to_csv(
        output_dir / f"bayesian_combined_{tag}_diagnostics.csv", index=False
    )

    log.info("Saved CSVs for %s", tag)


def save_comparison(comparison, group, dry_run=False, output_dir=None):
    """Save error vs confidence comparison CSV."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    if dry_run:
        log.info("[DRY-RUN] Would save comparison CSV for %s in %s", group, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([comparison]).to_csv(
        output_dir / f"bayesian_combined_{group}_comparison.csv", index=False
    )
    log.info("Saved comparison CSV for %s", group)


# SINGLE GROUP+OUTCOME ANALYSIS


def analyze_group_outcome(
    df,
    hq,
    group,
    outcome,
    draws=2000,
    tune=2000,
    chains=4,
    wide_priors=False,
    covariates=False,
    nuts_sampler="numpyro",
    dry_run=False,
    hq_variant="HQ_composite",
):
    """
    Run combined hierarchical model for one group + one outcome.

    Returns trace (or None if dry_run).
    """
    group_info = MODEL_GROUPS[group]
    cl_map = group_info["cl_map"]
    n_cl_expected = group_info["n_cls"]

    outcome_label = outcome.capitalize()
    group_label = group.replace("_", "-").title()

    # Variant-aware output routing
    if hq_variant != "HQ_composite":
        output_dir = OUTPUT_DIR / hq_variant
        fig_dir = FIG_DIR / hq_variant
    else:
        output_dir = OUTPUT_DIR
        fig_dir = FIG_DIR

    log.info("COMBINED HIERARCHICAL GLMM: %s - %s", group_label, outcome_label)
    log.info("Model: outcome_z ~ theta[cl] * HQ_z + alpha[cl] + u[participant]")
    log.info("theta[cl] = mu_global + tau_theta * theta_raw[cl]  (non-centered)")
    log.info(
        f"{n_cl_expected} condition-levels, {len(group_info['conditions'])} conditions"
    )

    # Prepare data
    log.info("Preparing combined data...")
    data, n_participants, n_cl, cl_info, covariate_cols = prepare_combined_data(
        df, hq, group, outcome, covariates=covariates, hq_variant=hq_variant
    )

    if n_cl != n_cl_expected:
        log.warning(f"Expected {n_cl_expected} condition-levels, got {n_cl}")

    if dry_run:
        log.info(
            "[DRY-RUN] Would build and sample model (%s draws, %s tune, %s chains)",
            draws,
            tune,
            chains,
        )
        # Load unshrunken for preview
        unshrunk_df = load_unshrunken_estimates(group, outcome)
        log.info(f"Unshrunken estimates loaded: {len(unshrunk_df)} rows")
        log.info(unshrunk_df.to_string(index=False))
        return None

    # Build model
    log.info("Building model...")
    model, coords = build_combined_model(
        data,
        n_participants,
        n_cl,
        wide_priors=wide_priors,
        covariate_cols=covariate_cols,
    )

    # Sample
    log.info(
        "Sampling posterior (%s draws, %s tune, %s chains)...", draws, tune, chains
    )
    trace = sample_model(
        model, draws=draws, tune=tune, chains=chains, nuts_sampler=nuts_sampler
    )

    # Diagnostics
    diagnostics, passed = run_diagnostics(trace)
    print_diagnostics(diagnostics, passed)

    # Extract posteriors
    global_post = extract_global_posterior(trace)
    hetero = extract_heterogeneity(trace)
    shrunk_df = extract_shrunk_slopes(trace, n_cl)
    cond_means_df = compute_condition_means(trace, cl_map)
    unshrunk_df = load_unshrunken_estimates(group, outcome)

    # Print summary
    log.info(f"{'=' * 60}")
    log.info("RESULTS: %s %s", group_label, outcome_label)
    log.info(
        f"mu_global = {global_post['mean']:.4f} [{global_post['ci_2.5']:.4f}, {global_post['ci_97.5']:.4f}] P(>0) = {global_post['prob_positive']:.3f}"
    )
    log.info(
        f"tau_theta = {hetero['tau_theta_mean']:.4f} [{hetero['tau_theta_ci_2.5']:.4f}, {hetero['tau_theta_ci_97.5']:.4f}]"
    )
    log.info(
        f"I² = {hetero['I2_mean']:.3f} [{hetero['I2_ci_2.5']:.3f}, {hetero['I2_ci_97.5']:.3f}]"
    )

    log.info("Per-condition averages:")
    for _, row in cond_means_df.iterrows():
        log.info(
            f"{row['condition_display']:>15s}: {row['mean']:+.4f} [{row['ci_2.5']:+.4f}, {row['ci_97.5']:+.4f}] P(>0) = {row['prob_positive']:.3f}"
        )

    # Save
    save_results(
        global_post,
        hetero,
        shrunk_df,
        cond_means_df,
        diagnostics,
        passed,
        cl_map,
        unshrunk_df,
        group,
        outcome,
        dry_run=dry_run,
        output_dir=output_dir,
    )

    # Shrinkage forest plot
    fig_dir.mkdir(parents=True, exist_ok=True)
    create_shrinkage_forest_plot(
        shrunk_df,
        unshrunk_df,
        cl_map,
        global_post,
        group,
        outcome,
        fig_dir / f"bayesian_combined_shrinkage_{group}_{outcome}.png",
        dry_run=dry_run,
    )

    return trace


def main(
    groups=None,
    outcomes=None,
    compare=False,
    draws=2000,
    tune=2000,
    chains=4,
    wide_priors=False,
    covariates=False,
    nuts_sampler="numpyro",
    dry_run=False,
    hq_variant="HQ_composite",
):
    """Main analysis function."""
    if groups is None:
        groups = ["deviating", "non_deviating"]
    if outcomes is None:
        outcomes = ["error", "confidence"]

    # Variant-aware figure routing
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s", hq_variant)
        fig_dir = FIG_DIR / hq_variant
        output_dir = OUTPUT_DIR / hq_variant
    else:
        fig_dir = FIG_DIR
        output_dir = OUTPUT_DIR

    # Load data once
    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    for group in groups:
        traces = {}
        for outcome in outcomes:
            trace = analyze_group_outcome(
                df,
                hq,
                group,
                outcome,
                draws=draws,
                tune=tune,
                chains=chains,
                wide_priors=wide_priors,
                covariates=covariates,
                nuts_sampler=nuts_sampler,
                dry_run=dry_run,
                hq_variant=hq_variant,
            )
            if trace is not None:
                traces[outcome] = trace

        # Global posterior figure (both outcomes)
        if "error" in traces or "confidence" in traces:
            global_err = (
                extract_global_posterior(traces["error"]) if "error" in traces else None
            )
            global_conf = (
                extract_global_posterior(traces["confidence"])
                if "confidence" in traces
                else None
            )
            hetero_err = (
                extract_heterogeneity(traces["error"]) if "error" in traces else None
            )
            hetero_conf = (
                extract_heterogeneity(traces["confidence"])
                if "confidence" in traces
                else None
            )

            create_global_posterior_figure(
                global_err,
                global_conf,
                hetero_err,
                hetero_conf,
                traces.get("error"),
                traces.get("confidence"),
                group,
                fig_dir / f"bayesian_combined_global_posterior_{group}.png",
                dry_run=dry_run,
            )

        # Error vs confidence comparison
        if compare and "error" in traces and "confidence" in traces:
            log.info(f"{'=' * 60}")
            log.info(
                f"ERROR vs CONFIDENCE COMPARISON: {group.replace('_', '-').title()}"
            )

            comparison = compute_comparison(traces["error"], traces["confidence"])
            log.info("delta = mu_error - mu_confidence")
            log.info(
                f"delta = {comparison['delta_mean']:.4f} [{comparison['delta_ci_2.5']:.4f}, {comparison['delta_ci_97.5']:.4f}]"
            )
            log.info(f"P(delta > 0) = {comparison['prob_delta_positive']:.3f}")

            save_comparison(comparison, group, dry_run=dry_run, output_dir=output_dir)

            create_comparison_figure(
                comparison,
                traces["error"],
                traces["confidence"],
                group,
                fig_dir / f"bayesian_combined_comparison_{group}.png",
                dry_run=dry_run,
            )

    log.info("COMBINED HIERARCHICAL GLMM COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combined Hierarchical Bayesian GLMM Across Conditions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python S06_05_bayesian_combined_glmm.py --dry-run                  # Preview
  python S06_05_bayesian_combined_glmm.py --group deviating          # Deviating only
  python S06_05_bayesian_combined_glmm.py --outcome error            # Error only
  python S06_05_bayesian_combined_glmm.py --compare                  # With error vs confidence comparison
  python S06_05_bayesian_combined_glmm.py --group both --outcome both --compare  # Full run
  python S06_05_bayesian_combined_glmm.py --covariates               # With trial-level covariates
  python S06_05_bayesian_combined_glmm.py --wide-priors              # Sensitivity analysis
  python S06_05_bayesian_combined_glmm.py --samples 500 --chains 2   # Quick test
        """,
    )

    # Group and outcome selection
    parser.add_argument(
        "--group",
        type=str,
        default="both",
        choices=["deviating", "non_deviating", "both"],
        help="Model group (default: both)",
    )
    parser.add_argument(
        "--outcome",
        type=str,
        default="both",
        choices=["error", "confidence", "both"],
        help="Outcome to model (default: both)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Error vs confidence comparison per group",
    )

    # Model options
    parser.add_argument(
        "--covariates",
        action="store_true",
        help="Include trial-level covariates (ball speed, trial order, lag)",
    )
    parser.add_argument(
        "--wide-priors",
        action="store_true",
        help="Double all prior SDs for sensitivity analysis",
    )

    # Sampling parameters
    parser.add_argument(
        "--samples", type=int, default=2000, help="Posterior draws (default: 2000)"
    )
    parser.add_argument(
        "--tune", type=int, default=2000, help="Warmup iterations (default: 2000)"
    )
    parser.add_argument(
        "--chains", type=int, default=4, help="MCMC chains (default: 4)"
    )
    parser.add_argument(
        "--nuts-sampler",
        type=str,
        default="numpyro",
        choices=["pymc", "numpyro", "blackjax"],
        help="NUTS sampler backend (default: numpyro, JAX-based, fast)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help="HQ predictor column (default: HQ_composite)",
    )

    args = parser.parse_args()

    # Determine groups
    if args.group == "both":
        groups = ["deviating", "non_deviating"]
    else:
        groups = [args.group]

    # Determine outcomes
    if args.outcome == "both":
        outcomes = ["error", "confidence"]
    else:
        outcomes = [args.outcome]

    main(
        groups=groups,
        outcomes=outcomes,
        compare=args.compare,
        draws=args.samples,
        tune=args.tune,
        chains=args.chains,
        wide_priors=args.wide_priors,
        covariates=args.covariates,
        nuts_sampler=args.nuts_sampler,
        dry_run=args.dry_run,
        hq_variant=args.hq_variant,
    )
