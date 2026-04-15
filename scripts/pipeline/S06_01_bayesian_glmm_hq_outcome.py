#!/usr/bin/env python3
"""Bayesian GLMM: HQ x condition-level interaction on error/confidence/RT.

Model: mu_ij = beta_0 + beta_hq * HQ_z + beta_level[j] + beta_hq_level[j] * HQ_z + u_i
Supports level-specific residual variance, HQ-dependent variance, and
Beta regression for confidence. Includes forest plot and sensitivity analyses.
RT outcome uses log-transform (Lognormal on raw scale).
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

# PyMC imports
import arviz as az
import pymc as pm
from scipy.stats import gaussian_kde

DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
FIGURE_BASE = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"

# Colors for continuous HQ visualization (low/high = -1/+1 SD)
COLOR_LOW_HQ_SD = "#4292c6"  # Blue for -1 SD HQ
COLOR_HIGH_HQ_SD = "#ef3b2c"  # Red for +1 SD HQ

# Conditions that support HQ-variance modeling (no crossovers)
HQ_VARIANCE_CONDITIONS = ["egress_magnitude", "temporal", "overlap", "mass_size"]

# All conditions including crossovers
ALL_CONDITIONS = [
    "egress_magnitude",
    "temporal",
    "overlap",
    "mass_size",
    "egress_temporal",
    "egress_overlap",
]

# Valid HQ predictor columns (from hallucinatory_quotient_scores.csv)
HQ_VARIANTS = [
    "HQ_composite",          # default (12 subscale z-sum)
    "pdi_caps_composite",    # 8 PDI+CAPS z-scored subscales
    "pc1_score",             # PC1 from PCA on 12 subscales
    "pc2_score",             # PC2 (SPQ vs PDI contrast)
    "pdi_total",             # 4 PDI z-scored subscales
    "caps_total",            # 4 CAPS z-scored subscales
    "spq_total",             # 4 SPQ z-scored subscales
    "spq_cogperceptual",     # SPQ CognitivePerceptual subscale
    "spq_disorganized",      # SPQ Disorganized subscale
    "perceptual_composite",  # z(z(CAPS_Total) + z(SPQ_CogPerc))
    "belief_composite",      # z(z(PDI_Total) + z(SPQ_Paranoid))
]

# Conditions where trajectory_category dummies are relevant (egress-based)
EGRESS_BASED_CONDITIONS = ["egress_magnitude", "egress_temporal", "egress_overlap"]


# CONDITION CONFIGURATIONS


def get_condition_configs():
    """
    Return configuration for all conditions, supporting both error and
    confidence outcomes.

    Each config has:
      - error_col: column for error outcome
      - confidence_col: always 'conf_norm' (computed at runtime)
      - error_ols_results: OLS p-values for error outcome
      - confidence_ols_results: OLS p-values for confidence outcome
    """
    return {
        "egress_magnitude": {
            "name": "egress_magnitude",
            "subcondition": "egress",
            "level_col": "egress_magnitude",
            "error_col": "error_raw_directional",
            "confidence_col": "conf_norm",
            "create_level": lambda d: d.assign(egress_magnitude=d["egress"].abs()),
            "levels": [4.5, 7.5, 15.0],
            "level_labels": ["|4.5|", "|7.5|", "|15|"],
            "description": "Egress Magnitude (combined +/-)",
            "fig_subdir": "egress/bayesian_glmm/magnitude",
            "error_ols_results": {4.5: 0.328, 7.5: 0.868, 15.0: 0.012},
            "confidence_ols_results": {4.5: 0.044, 7.5: 0.020, 15.0: 0.168},
        },
        "temporal": {
            "name": "temporal",
            "subcondition": "temporal",
            "level_col": "temporal",
            "error_col": "abs_error_raw_directional",
            "confidence_col": "conf_norm",
            "create_level": lambda d: d,
            "levels": [1, 2, 3, 4, 5],
            "level_labels": ["1 frame", "2 frames", "3 frames", "4 frames", "5 frames"],
            "description": "Temporal Delay (frames)",
            "fig_subdir": "temporal/bayesian_glmm",
            "error_ols_results": {1: 0.051, 2: 0.005, 3: 0.001, 4: 0.216, 5: 0.010},
            "confidence_ols_results": {1: 0.10, 2: 0.15, 3: 0.08, 4: 0.12, 5: 0.09},
        },
        "overlap": {
            "name": "overlap",
            "subcondition": "overlap",
            "level_col": "overlap",
            "error_col": "abs_error_raw_directional",
            "confidence_col": "conf_norm",
            "create_level": lambda d: d,
            "levels": [0.75, 0.9, 1.1, 1.25],
            "level_labels": ["0.75", "0.90", "1.10", "1.25"],
            "description": "Overlap Ratio",
            "fig_subdir": "overlap/bayesian_glmm",
            "error_ols_results": {0.75: 0.30, 0.9: 0.034, 1.1: 0.018, 1.25: 0.020},
            "confidence_ols_results": {0.75: 0.20, 0.9: 0.034, 1.1: 0.15, 1.25: 0.10},
        },
        "mass_size": {
            "name": "mass_size",
            "subcondition": "mass+size",
            "level_col": "mass",
            "error_col": "error_raw_directional",
            "confidence_col": "conf_norm",
            "create_level": lambda d: d,
            "levels": [0.6, 1.0, 1.4],
            "level_labels": ["Light (0.6)", "Balanced (1.0)", "Heavy (1.4)"],
            "description": "Mass Ratio",
            "fig_subdir": "mass+size/bayesian_glmm",
            "error_ols_results": {0.6: 0.614, 1.0: 0.011, 1.4: 0.094},
            "confidence_ols_results": {0.6: 0.50, 1.0: 0.30, 1.4: 0.40},
        },
        "egress_temporal": {
            "name": "egress_temporal",
            "subcondition": "egress+temporal",
            "level_col": "temporal",
            "error_col": "error_raw_directional",
            "confidence_col": "conf_norm",
            "create_level": lambda d: d,
            "levels": [2, 5],
            "level_labels": ["2 frames", "5 frames"],
            "description": "Egress + Temporal (combined)",
            "fig_subdir": "egress+temporal/bayesian_glmm",
            "error_ols_results": {},
            "confidence_ols_results": {},
        },
        "egress_overlap": {
            "name": "egress_overlap",
            "subcondition": "egress+overlap",
            "level_col": "overlap",
            "error_col": "error_raw_directional",
            "confidence_col": "conf_norm",
            "create_level": lambda d: d,
            "levels": [0.75, 1.25],
            "level_labels": ["0.75 ratio", "1.25 ratio"],
            "description": "Egress + Overlap (combined)",
            "fig_subdir": "egress+overlap/bayesian_glmm",
            "error_ols_results": {},
            "confidence_ols_results": {},
        },
    }


# DATA PREPARATION


def normalize_confidence(group):
    """Compute within-participant normalized confidence (0-1 scale)."""
    min_c = group["slider.response"].min()
    max_c = group["slider.response"].max()
    if max_c == min_c:
        return pd.Series([0.5] * len(group), index=group.index)
    return (group["slider.response"] - min_c) / (max_c - min_c)


def prepare_condition_data(
    df, hq, config, outcome="error", include_control=False, hq_variant="HQ_composite"
):
    """
    Prepare data for any condition and outcome type.

    Parameters
    ----------
    df : DataFrame
        Main data
    hq : DataFrame
        HQ scores
    config : dict
        Condition configuration
    outcome : str
        'error', 'confidence', or 'rt'
    include_control : bool
        If True, include no_manipulation catch trials as a control/baseline level
    hq_variant : str
        HQ predictor column name (default: HQ_composite)

    Returns
    -------
    data : DataFrame
        Prepared data with level_idx, participant_idx, HQ_z, outcome columns
    participants : array
        Unique participants
    levels : list
        Ordered levels
    """
    # Merge HQ variant column if needed
    hq_col = hq_variant
    if hq_col not in df.columns:
        if hq_col not in hq.columns:
            raise ValueError(
                f"HQ variant '{hq_col}' not found in HQ scores CSV. "
                f"Available: {[c for c in hq.columns if c != 'participant']}"
            )
        df = df.merge(hq[["participant", hq_col]], on="participant", how="left")

    # Create normalized confidence if needed and outcome is confidence
    if outcome == "confidence" and "conf_norm" not in df.columns:
        df["conf_norm"] = df.groupby("participant", group_keys=False).apply(
            normalize_confidence
        )

    # Filter to subcondition
    data = df[df["subcondition"] == config["subcondition"]].copy()

    # Apply level creation transform if needed
    data = config["create_level"](data)

    if include_control:
        # Get catch trials (no_manipulation) and apply same level transform
        catch = df[df["subcondition"] == "no_manipulation"].copy()
        catch = config["create_level"](catch)
        data = pd.concat([catch, data], ignore_index=True)

    # Get the appropriate outcome column
    if outcome == "error":
        outcome_col = config["error_col"]
    elif outcome == "rt":
        # Log-transform RT (equivalent to Lognormal on raw scale)
        rt_col = "reaction_time" if "reaction_time" in data.columns else "slider.rt"
        data = data.dropna(subset=[rt_col])
        data = data[data[rt_col] > 0]  # Ensure positive for log
        data["log_rt"] = np.log(data[rt_col])
        outcome_col = "log_rt"
    else:
        outcome_col = config["confidence_col"]

    # Remove rows with missing values
    data = data.dropna(subset=[hq_col, outcome_col, config["level_col"]])

    # Z-score HQ (between-subjects, so always pooled)
    data["HQ_z"] = (data[hq_col] - data[hq_col].mean()) / data[hq_col].std()

    # Log correlation with HQ_composite if using a variant
    if hq_col != "HQ_composite" and "HQ_composite" in data.columns:
        r = data[hq_col].corr(data["HQ_composite"])
        log.info("Correlation %s vs HQ_composite: r=%.3f", hq_col, r)

    # Create level index
    levels = config["levels"]
    level_map = {level: i for i, level in enumerate(levels)}
    data["level_idx"] = data[config["level_col"]].map(level_map)

    # Drop any rows where level mapping failed
    data = data.dropna(subset=["level_idx"])
    data["level_idx"] = data["level_idx"].astype(int)

    # Copy outcome to standard column names for downstream compatibility
    data["outcome"] = data[outcome_col]
    data["error"] = data[outcome_col]  # For backward compatibility with error figures

    # Create participant index
    participants = data["participant"].unique()
    participant_map = {p: i for i, p in enumerate(participants)}
    data["participant_idx"] = data["participant"].map(participant_map)

    return data, participants, levels


# BAYESIAN MODELS


def build_heteroscedastic_model(
    data,
    n_participants,
    n_levels,
    outcome="error",
    wide_priors=False,
    covariate_cols=None,
):
    """
    Build PyMC model with level-specific residual variance.

    Model:
        outcome_ij ~ Normal(mu_ij, sigma_level[j])
        mu_ij = beta_0 + beta_hq * HQ_z + sum(beta_level_k * I(level=k))
                + sum(beta_hq_level_k * HQ_z * I(level=k)) + u_i
                + sum(beta_cov_c * X_c)   [if covariate_cols]
        u_i ~ Normal(0, tau)

    Reference level: first level (index 0)

    Parameters
    ----------
    data : DataFrame
        Prepared data
    n_participants : int
        Number of unique participants
    n_levels : int
        Number of manipulation levels
    outcome : str
        'error', 'confidence', or 'rt' (affects prior widths)
    wide_priors : bool
        If True, double all prior SDs for sensitivity analysis
    covariate_cols : list of str or None
        Column names to include as main-effect covariates (noise absorption)
    """
    # Extract arrays
    level_idx = data["level_idx"].values
    participant_idx = data["participant_idx"].values
    hq_z = data["HQ_z"].values
    observed = data["outcome"].values

    # Create indicator variables for levels (reference = level 0)
    level_indicators = {}
    for k in range(1, n_levels):
        level_indicators[k] = (level_idx == k).astype(float)

    # Coordinates for interpretability
    coords = {
        "level": range(n_levels),
        "participant": range(n_participants),
        "obs": range(len(data)),
    }

    # Outcome-specific priors
    # Note: sigma_prior_sd=0.3 for error accommodates empirical SDs ranging from
    # ~0.055 (|4.5|) to ~0.164 (|15|). HalfNormal(0.3) has 95% mass below ~0.59,
    # easily covering all empirical SDs while still regularizing.
    if outcome == "confidence":
        sigma_prior_sd = 0.2
        intercept_mu = 0.5
        intercept_sd = 0.2
        beta_hq_sd = 0.1
        beta_level_sd = 0.2
        beta_hq_level_sd = 0.1
        tau_prior_sd = 0.1
    elif outcome == "rt":
        # Log-scale priors: log(2.0s) ≈ 0.7 matches empirical RT mean
        sigma_prior_sd = 0.3
        intercept_mu = 0.7
        intercept_sd = 0.5
        beta_hq_sd = 0.15
        beta_level_sd = 0.3
        beta_hq_level_sd = 0.15
        tau_prior_sd = 0.3
    else:
        sigma_prior_sd = 0.3
        intercept_mu = 0
        intercept_sd = 0.5
        beta_hq_sd = 0.2
        beta_level_sd = 0.5
        beta_hq_level_sd = 0.2
        tau_prior_sd = 0.3

    # Wide priors sensitivity check: double all prior SDs
    if wide_priors:
        prior_multiplier = 2.0
        sigma_prior_sd *= prior_multiplier
        intercept_sd *= prior_multiplier
        beta_hq_sd *= prior_multiplier
        beta_level_sd *= prior_multiplier
        beta_hq_level_sd *= prior_multiplier
        tau_prior_sd *= prior_multiplier
        log.info(
            "[WIDE PRIORS] All prior SDs doubled (multiplier=%s)", prior_multiplier
        )

    with pm.Model(coords=coords) as model:
        # === DATA ===
        level_idx_data = pm.Data("level_idx", level_idx, dims="obs")
        participant_idx_data = pm.Data("participant_idx", participant_idx, dims="obs")
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # Level indicators
        level_ind_data = {}
        for k in range(1, n_levels):
            level_ind_data[k] = pm.Data(
                f"is_level_{k}", level_indicators[k], dims="obs"
            )

        # === LEVEL-SPECIFIC VARIANCE ===
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior_sd, dims="level")

        # === FIXED EFFECTS ===
        beta_intercept = pm.Normal(
            "beta_intercept", mu=intercept_mu, sigma=intercept_sd
        )
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=beta_hq_sd)

        # Level main effects and HQ interactions
        beta_level = {}
        beta_hq_level = {}
        for k in range(1, n_levels):
            beta_level[k] = pm.Normal(f"beta_level_{k}", mu=0, sigma=beta_level_sd)
            beta_hq_level[k] = pm.Normal(
                f"beta_hq_level_{k}", mu=0, sigma=beta_hq_level_sd
            )

        # === RANDOM EFFECTS ===
        tau = pm.HalfNormal("tau", sigma=tau_prior_sd)
        u = pm.Normal("u", mu=0, sigma=tau, dims="participant")

        # === LINEAR PREDICTOR ===
        mu = beta_intercept + beta_hq * hq_z_data + u[participant_idx_data]

        # Add level effects and interactions
        for k in range(1, n_levels):
            mu = mu + beta_level[k] * level_ind_data[k]
            mu = mu + beta_hq_level[k] * hq_z_data * level_ind_data[k]

        # === COVARIATE MAIN EFFECTS (noise absorption) ===
        if covariate_cols:
            for cov_name in covariate_cols:
                cov_data = pm.Data(f"cov_{cov_name}", data[cov_name].values, dims="obs")
                beta_cov = pm.Normal(f"beta_cov_{cov_name}", mu=0, sigma=beta_hq_sd)
                mu = mu + beta_cov * cov_data

        # === LIKELIHOOD WITH LEVEL-SPECIFIC SIGMA ===
        y = pm.Normal(
            "y", mu=mu, sigma=sigma[level_idx_data], observed=observed, dims="obs"
        )

    return model, coords


def build_beta_regression_model(data, n_participants, n_levels):
    """
    Build PyMC Beta regression model for bounded [0,1] confidence.

    Model:
        confidence_ij ~ Beta(mu_ij, phi_j)

        logit(mu_ij) = gamma_0 + gamma_hq * HQ_z + gamma_level[j]
                       + gamma_hq_level[j] * HQ_z + v_i
        v_i ~ Normal(0, tau_v)

    Where:
        - mu is the mean of Beta (0,1), linked via logit
        - phi is per-level precision (higher = less variance)
        - gamma_hq is the key parameter: HQ effect on logit scale

    Reference level: first level (index 0)
    """
    # Extract arrays
    level_idx = data["level_idx"].values
    participant_idx = data["participant_idx"].values
    hq_z = data["HQ_z"].values
    conf_beta = data["conf_beta"].values  # Squished to (0,1)

    # Create indicator variables for levels (reference = level 0)
    level_indicators = {}
    for k in range(1, n_levels):
        level_indicators[k] = (level_idx == k).astype(float)

    # Coordinates for interpretability
    coords = {
        "level": range(n_levels),
        "participant": range(n_participants),
        "obs": range(len(data)),
    }

    with pm.Model(coords=coords) as model:
        # === DATA ===
        level_idx_data = pm.Data("level_idx", level_idx, dims="obs")
        participant_idx_data = pm.Data("participant_idx", participant_idx, dims="obs")
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # Level indicators
        level_ind_data = {}
        for k in range(1, n_levels):
            level_ind_data[k] = pm.Data(
                f"is_level_{k}", level_indicators[k], dims="obs"
            )

        # === PRIORS ON LOGIT SCALE ===
        # Intercept: logit(0.5) = 0, so prior centered at 0
        gamma_0 = pm.Normal("gamma_0", mu=0, sigma=2)
        gamma_hq = pm.Normal("gamma_hq", mu=0, sigma=1)  # Main HQ effect at reference

        # Level main effects and HQ interactions
        gamma_level = {}
        gamma_hq_level = {}
        for k in range(1, n_levels):
            gamma_level[k] = pm.Normal(f"gamma_level_{k}", mu=0, sigma=1)
            gamma_hq_level[k] = pm.Normal(f"gamma_hq_level_{k}", mu=0, sigma=0.5)

        # === RANDOM EFFECTS ===
        tau_v = pm.HalfNormal("tau_v", sigma=0.5)
        v = pm.Normal("v", mu=0, sigma=tau_v, dims="participant")

        # === PER-LEVEL PRECISION ===
        # phi controls variance: higher phi = less variance
        phi = pm.HalfNormal("phi", sigma=50, dims="level")

        # === LINEAR PREDICTOR (LOGIT SCALE) ===
        eta = gamma_0 + gamma_hq * hq_z_data + v[participant_idx_data]

        # Add level effects and interactions
        for k in range(1, n_levels):
            eta = eta + gamma_level[k] * level_ind_data[k]
            eta = eta + gamma_hq_level[k] * hq_z_data * level_ind_data[k]

        # === MEAN ON (0,1) SCALE ===
        mu = pm.math.invlogit(eta)

        # === BETA LIKELIHOOD (mu-phi parameterization) ===
        # PyMC Beta: alpha = mu * phi, beta = (1-mu) * phi
        alpha_param = mu * phi[level_idx_data]
        beta_param = (1 - mu) * phi[level_idx_data]

        y = pm.Beta(
            "y", alpha=alpha_param, beta=beta_param, observed=conf_beta, dims="obs"
        )

    return model, coords


def build_hq_variance_model(
    data, n_participants, n_levels, tight_prior=False, wide_priors=False
):
    """
    Build PyMC model with HQ-dependent residual variance.

    Model:
        error_ij ~ Normal(mu_ij, sigma_ij)

        Mean structure (same as base model):
        mu_ij = beta_0 + beta_hq * HQ_z + sum(beta_level_k * I(level=k))
                + sum(beta_hq_level_k * HQ_z * I(level=k)) + u_i
        u_i ~ Normal(0, tau)

        Variance structure:
        log(sigma_ij) = log_sigma_0[j] + beta_sigma_hq * HQ_z

    Parameters
    ----------
    data : DataFrame
        Prepared data
    n_participants : int
        Number of unique participants
    n_levels : int
        Number of manipulation levels
    tight_prior : bool
        If True, use tighter prior on beta_sigma_hq (for convergence issues)
    wide_priors : bool
        If True, double all prior SDs for sensitivity analysis

    Returns
    -------
    model : pm.Model
        PyMC model
    coords : dict
        Coordinate mappings
    """
    # Extract arrays
    level_idx = data["level_idx"].values
    participant_idx = data["participant_idx"].values
    hq_z = data["HQ_z"].values
    observed = data["outcome"].values

    # Create indicator variables for levels (reference = level 0)
    level_indicators = {}
    for k in range(1, n_levels):
        level_indicators[k] = (level_idx == k).astype(float)

    # Coordinates for interpretability
    coords = {
        "level": range(n_levels),
        "participant": range(n_participants),
        "obs": range(len(data)),
    }

    # Prior width for beta_sigma_hq (tighter if convergence issues)
    beta_sigma_hq_sd = 0.3 if tight_prior else 0.5
    tau_sd = 0.3
    intercept_sd = 0.5
    beta_hq_main_sd = 0.2
    beta_level_main_sd = 0.5
    beta_hq_level_main_sd = 0.2
    log_sigma_base_sd = 1.0

    if wide_priors:
        beta_sigma_hq_sd *= 2.0
        tau_sd *= 2.0
        intercept_sd *= 2.0
        beta_hq_main_sd *= 2.0
        beta_level_main_sd *= 2.0
        beta_hq_level_main_sd *= 2.0
        log_sigma_base_sd *= 2.0
        log.info("[WIDE PRIORS] All prior SDs doubled for HQ-variance model")

    with pm.Model(coords=coords) as model:
        # === DATA ===
        level_idx_data = pm.Data("level_idx", level_idx, dims="obs")
        participant_idx_data = pm.Data("participant_idx", participant_idx, dims="obs")
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # Level indicators
        level_ind_data = {}
        for k in range(1, n_levels):
            level_ind_data[k] = pm.Data(
                f"is_level_{k}", level_indicators[k], dims="obs"
            )

        # === HQ-DEPENDENT VARIANCE (key innovation) ===
        # Baseline log-sigma for each level
        log_sigma_base = pm.Normal(
            "log_sigma_base", mu=-2, sigma=log_sigma_base_sd, dims="level"
        )
        # HQ effect on log(sigma) - THE KEY PARAMETER
        beta_sigma_hq = pm.Normal("beta_sigma_hq", mu=0, sigma=beta_sigma_hq_sd)
        # Compute sigma with log link
        log_sigma = log_sigma_base[level_idx_data] + beta_sigma_hq * hq_z_data
        sigma = pm.math.exp(log_sigma)

        # === FIXED EFFECTS (mean structure) ===
        beta_intercept = pm.Normal("beta_intercept", mu=0, sigma=intercept_sd)
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=beta_hq_main_sd)

        # Level main effects and HQ interactions
        beta_level = {}
        beta_hq_level = {}
        for k in range(1, n_levels):
            beta_level[k] = pm.Normal(f"beta_level_{k}", mu=0, sigma=beta_level_main_sd)
            beta_hq_level[k] = pm.Normal(
                f"beta_hq_level_{k}", mu=0, sigma=beta_hq_level_main_sd
            )

        # === RANDOM EFFECTS ===
        tau = pm.HalfNormal("tau", sigma=tau_sd)
        u = pm.Normal("u", mu=0, sigma=tau, dims="participant")

        # === LINEAR PREDICTOR (mean) ===
        mu = beta_intercept + beta_hq * hq_z_data + u[participant_idx_data]

        # Add level effects and interactions
        for k in range(1, n_levels):
            mu = mu + beta_level[k] * level_ind_data[k]
            mu = mu + beta_hq_level[k] * hq_z_data * level_ind_data[k]

        # === LIKELIHOOD WITH HQ-DEPENDENT SIGMA ===
        y = pm.Normal("y", mu=mu, sigma=sigma, observed=observed, dims="obs")

    return model, coords


def _check_sampler_backend(nuts_sampler):
    """Verify the selected NUTS sampler backend is functional. Refuse slow fallbacks."""
    if nuts_sampler == "pymc":
        # Check if pytensor has C compilation available
        try:
            import pytensor.configdefaults

            cxx = pytensor.config.cxx
            if not cxx:
                raise RuntimeError(
                    "pymc backend selected but no C++ compiler available — NUTS would "
                    "fall back to pure Python (~100x slower). Use --nuts-sampler numpyro "
                    "(recommended) or install g++ (conda install -c conda-forge cxx-compiler)."
                )
        except (ImportError, AttributeError):
            pass  # Can't check; proceed and hope for the best
    elif nuts_sampler in ("numpyro", "blackjax"):
        try:
            import jax  # noqa: F401
        except ImportError:
            raise RuntimeError(
                f"{nuts_sampler} backend selected but JAX is not installed. "
                f"Install with: pip install jax jaxlib numpyro"
            )
        if nuts_sampler == "numpyro":
            try:
                import numpyro  # noqa: F401
            except ImportError:
                raise RuntimeError(
                    "numpyro backend selected but numpyro is not installed. "
                    "Install with: pip install numpyro"
                )


def sample_model(
    model, draws=2000, tune=1000, chains=4, target_accept=0.95, nuts_sampler="numpyro"
):
    """Sample from the posterior distribution."""
    _check_sampler_backend(nuts_sampler)
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
            progressbar=True,
            random_seed=42,
            nuts_sampler=nuts_sampler,
        )
    return trace


# DIAGNOSTICS


def run_diagnostics(trace, relaxed=False):
    """
    Run MCMC diagnostics.

    Parameters
    ----------
    trace : InferenceData
        Posterior trace
    relaxed : bool
        If True, use relaxed thresholds (for HQ-variance model):
        R-hat < 1.05, divergences <= 10
    """
    diagnostics = {}

    rhat_threshold = 1.05 if relaxed else 1.01
    divergence_threshold = 10 if relaxed else 0

    # R-hat
    rhat = az.rhat(trace)
    max_rhat = max(rhat.max().values())
    diagnostics["max_rhat"] = float(max_rhat)
    diagnostics["rhat_pass"] = max_rhat < rhat_threshold

    # ESS bulk (should be > 400)
    ess_bulk = az.ess(trace, method="bulk")
    min_ess_bulk = min(ess_bulk.min().values())
    diagnostics["min_ess_bulk"] = float(min_ess_bulk)
    diagnostics["ess_bulk_pass"] = min_ess_bulk > 400

    # ESS tail (should be > 400)
    ess_tail = az.ess(trace, method="tail")
    min_ess_tail = min(ess_tail.min().values())
    diagnostics["min_ess_tail"] = float(min_ess_tail)
    diagnostics["ess_tail_pass"] = min_ess_tail > 400

    # Divergences
    n_divergences = trace.sample_stats["diverging"].sum().values
    diagnostics["n_divergences"] = int(n_divergences)
    diagnostics["divergences_pass"] = n_divergences <= divergence_threshold

    passed = all(
        [
            diagnostics["rhat_pass"],
            diagnostics["ess_bulk_pass"],
            diagnostics["ess_tail_pass"],
            diagnostics["divergences_pass"],
        ]
    )

    return diagnostics, passed


def print_diagnostics(diagnostics, passed, relaxed=False):
    """Print diagnostic results."""
    rhat_target = "< 1.05" if relaxed else "< 1.01"
    div_target = "<= 10" if relaxed else "= 0"

    log.info("MCMC DIAGNOSTICS")

    status = "PASS" if passed else "ISSUES DETECTED"
    log.info("Overall: %s", status)

    metrics = [
        ("R-hat (max)", "max_rhat", rhat_target, "rhat_pass"),
        ("ESS bulk (min)", "min_ess_bulk", "> 400", "ess_bulk_pass"),
        ("ESS tail (min)", "min_ess_tail", "> 400", "ess_tail_pass"),
        ("Divergences", "n_divergences", div_target, "divergences_pass"),
    ]

    for label, key, target, pass_key in metrics:
        value = diagnostics[key]
        passed_metric = diagnostics[pass_key]
        status = "PASS" if passed_metric else "FAIL"
        log.info(f"{label:<20}: {value:>8.2f}  (target: {target})  [{status}]")


# SIMPLE SLOPES


def compute_simple_slopes_posterior(trace, n_levels):
    """
    Compute posterior distributions for HQ effect at each level.

    Simple slopes:
        Level 0 (reference): beta_hq
        Level k: beta_hq + beta_hq_level_k
    """
    posterior = trace.posterior

    # Extract posterior samples (flatten chains)
    beta_hq = posterior["beta_hq"].values.flatten()

    simple_slopes = {0: beta_hq}

    for k in range(1, n_levels):
        param_name = f"beta_hq_level_{k}"
        if param_name in posterior:
            beta_hq_k = posterior[param_name].values.flatten()
            simple_slopes[k] = beta_hq + beta_hq_k

    # Compute summary statistics
    rows = []
    for level_idx, samples in simple_slopes.items():
        mean = np.mean(samples)
        std = np.std(samples)
        ci_lower, ci_upper = np.percentile(samples, [2.5, 97.5])
        prob_positive = np.mean(samples > 0)
        prob_negative = np.mean(samples < 0)

        rows.append(
            {
                "level_idx": level_idx,
                "mean": mean,
                "std": std,
                "ci_2.5": ci_lower,
                "ci_97.5": ci_upper,
                "prob_positive": prob_positive,
                "prob_negative": prob_negative,
            }
        )

    summary = pd.DataFrame(rows)
    return simple_slopes, summary


def compute_beta_simple_slopes_posterior(trace, n_levels):
    """
    Compute posterior distributions for HQ effect at each level (Beta model).

    Simple slopes on logit scale:
        Level 0 (reference): gamma_hq
        Level k: gamma_hq + gamma_hq_level_k

    Also computes probability-scale effects for interpretation.
    """
    posterior = trace.posterior

    # Extract posterior samples (flatten chains)
    gamma_0 = posterior["gamma_0"].values.flatten()
    gamma_hq = posterior["gamma_hq"].values.flatten()

    simple_slopes_logit = {0: gamma_hq}
    intercepts_logit = {0: gamma_0}

    for k in range(1, n_levels):
        param_name = f"gamma_hq_level_{k}"
        level_param = f"gamma_level_{k}"
        if param_name in posterior:
            gamma_hq_k = posterior[param_name].values.flatten()
            gamma_level_k = posterior[level_param].values.flatten()
            simple_slopes_logit[k] = gamma_hq + gamma_hq_k
            intercepts_logit[k] = gamma_0 + gamma_level_k

    # Compute summary statistics (logit scale + probability scale)
    rows = []
    for level_idx in range(n_levels):
        slope_logit = simple_slopes_logit[level_idx]
        intercept_logit = intercepts_logit[level_idx]

        # Logit scale statistics
        mean_logit = np.mean(slope_logit)
        std_logit = np.std(slope_logit)
        ci_lower_logit, ci_upper_logit = np.percentile(slope_logit, [2.5, 97.5])

        # Back-transform to probability scale
        # Marginal effect: P(conf | HQ=+1sd) - P(conf | HQ=0)
        def invlogit(x):
            return 1 / (1 + np.exp(-x))

        prob_at_hq0 = invlogit(intercept_logit)
        prob_at_hq1 = invlogit(intercept_logit + slope_logit)
        marginal_effect = prob_at_hq1 - prob_at_hq0

        mean_prob = np.mean(marginal_effect)
        std_prob = np.std(marginal_effect)
        ci_lower_prob, ci_upper_prob = np.percentile(marginal_effect, [2.5, 97.5])

        prob_positive = np.mean(slope_logit > 0)
        prob_negative = np.mean(slope_logit < 0)

        rows.append(
            {
                "level_idx": level_idx,
                # Logit scale (for statistical inference)
                "mean_logit": mean_logit,
                "std_logit": std_logit,
                "ci_2.5_logit": ci_lower_logit,
                "ci_97.5_logit": ci_upper_logit,
                # Probability scale (for interpretation)
                "mean_prob": mean_prob,
                "std_prob": std_prob,
                "ci_2.5_prob": ci_lower_prob,
                "ci_97.5_prob": ci_upper_prob,
                # Credibility
                "prob_positive": prob_positive,
                "prob_negative": prob_negative,
                # For compatibility with existing code
                "mean": mean_logit,
                "std": std_logit,
                "ci_2.5": ci_lower_logit,
                "ci_97.5": ci_upper_logit,
            }
        )

    summary = pd.DataFrame(rows)
    return simple_slopes_logit, summary


def extract_sigma_posterior(trace, n_levels):
    """Extract level-specific sigma estimates."""
    posterior = trace.posterior
    sigma = posterior["sigma"].values  # shape: (chains, draws, levels)
    sigma_flat = sigma.reshape(-1, n_levels)

    rows = []
    for i in range(n_levels):
        samples = sigma_flat[:, i]
        rows.append(
            {
                "level_idx": i,
                "mean": np.mean(samples),
                "std": np.std(samples),
                "ci_2.5": np.percentile(samples, 2.5),
                "ci_97.5": np.percentile(samples, 97.5),
            }
        )

    return pd.DataFrame(rows)


def extract_phi_posterior(trace, n_levels):
    """Extract level-specific phi (precision) estimates for Beta model."""
    posterior = trace.posterior
    phi = posterior["phi"].values  # shape: (chains, draws, levels)
    phi_flat = phi.reshape(-1, n_levels)

    rows = []
    for i in range(n_levels):
        samples = phi_flat[:, i]
        rows.append(
            {
                "level_idx": i,
                "mean": np.mean(samples),
                "std": np.std(samples),
                "ci_2.5": np.percentile(samples, 2.5),
                "ci_97.5": np.percentile(samples, 97.5),
            }
        )

    return pd.DataFrame(rows)


def extract_covariate_posteriors(trace, covariate_cols):
    """
    Extract posterior summaries for covariate coefficients.

    Returns DataFrame with mean, std, 95% CI, and directional probabilities.
    """
    posterior = trace.posterior
    rows = []
    for cov_name in covariate_cols:
        param_name = f"beta_cov_{cov_name}"
        if param_name not in posterior:
            continue
        samples = posterior[param_name].values.flatten()
        rows.append(
            {
                "covariate": cov_name,
                "mean": np.mean(samples),
                "std": np.std(samples),
                "ci_2.5": np.percentile(samples, 2.5),
                "ci_97.5": np.percentile(samples, 97.5),
                "prob_positive": np.mean(samples > 0),
                "prob_negative": np.mean(samples < 0),
            }
        )
    return pd.DataFrame(rows)


# HQ-VARIANCE SPECIFIC EXTRACTION


def extract_beta_sigma_hq_posterior(trace):
    """Extract posterior for the key HQ-variance parameter."""
    posterior = trace.posterior
    samples = posterior["beta_sigma_hq"].values.flatten()

    mean = np.mean(samples)
    std = np.std(samples)
    ci_lower, ci_upper = np.percentile(samples, [2.5, 97.5])
    prob_positive = np.mean(samples > 0)
    prob_negative = np.mean(samples < 0)

    return {
        "parameter": "beta_sigma_hq",
        "mean": mean,
        "std": std,
        "ci_2.5": ci_lower,
        "ci_97.5": ci_upper,
        "prob_positive": prob_positive,
        "prob_negative": prob_negative,
        "samples": samples,
    }


def extract_log_sigma_base_posterior(trace, n_levels):
    """Extract level-specific baseline log-sigma estimates."""
    posterior = trace.posterior
    log_sigma_base = posterior[
        "log_sigma_base"
    ].values  # shape: (chains, draws, levels)
    log_sigma_flat = log_sigma_base.reshape(-1, n_levels)

    rows = []
    for i in range(n_levels):
        samples = log_sigma_flat[:, i]
        rows.append(
            {
                "level_idx": i,
                "log_sigma_mean": np.mean(samples),
                "log_sigma_std": np.std(samples),
                "log_sigma_ci_2.5": np.percentile(samples, 2.5),
                "log_sigma_ci_97.5": np.percentile(samples, 97.5),
                # Convert to sigma scale
                "sigma_mean": np.mean(np.exp(samples)),
                "sigma_ci_2.5": np.percentile(np.exp(samples), 2.5),
                "sigma_ci_97.5": np.percentile(np.exp(samples), 97.5),
            }
        )

    return pd.DataFrame(rows)


def compute_sigma_at_hq_levels(trace, n_levels):
    """
    Compute estimated sigma at low HQ (-1 SD) vs high HQ (+1 SD) for each level.

    Returns DataFrame with sigma estimates for interpreting the HQ-variance
    relationship.
    """
    posterior = trace.posterior

    # Get posterior samples
    log_sigma_base = posterior["log_sigma_base"].values.reshape(-1, n_levels)
    beta_sigma_hq = posterior["beta_sigma_hq"].values.flatten()

    rows = []
    for level_idx in range(n_levels):
        log_sigma_0 = log_sigma_base[:, level_idx]

        # Sigma at low HQ (HQ_z = -1)
        log_sigma_low = log_sigma_0 + beta_sigma_hq * (-1)
        sigma_low = np.exp(log_sigma_low)

        # Sigma at high HQ (HQ_z = +1)
        log_sigma_high = log_sigma_0 + beta_sigma_hq * (+1)
        sigma_high = np.exp(log_sigma_high)

        # Ratio: high / low
        sigma_ratio = sigma_high / sigma_low

        rows.append(
            {
                "level_idx": level_idx,
                "sigma_low_hq_mean": np.mean(sigma_low),
                "sigma_low_hq_ci_2.5": np.percentile(sigma_low, 2.5),
                "sigma_low_hq_ci_97.5": np.percentile(sigma_low, 97.5),
                "sigma_high_hq_mean": np.mean(sigma_high),
                "sigma_high_hq_ci_2.5": np.percentile(sigma_high, 2.5),
                "sigma_high_hq_ci_97.5": np.percentile(sigma_high, 97.5),
                "sigma_ratio_mean": np.mean(sigma_ratio),
                "sigma_ratio_ci_2.5": np.percentile(sigma_ratio, 2.5),
                "sigma_ratio_ci_97.5": np.percentile(sigma_ratio, 97.5),
                "prob_ratio_gt_1": np.mean(sigma_ratio > 1),
            }
        )

    return pd.DataFrame(rows)


# FIGURES - BASE MODEL (ERROR AND CONFIDENCE)


def _draw_half_eye(ax, samples, y_center, color, height=0.35):
    """Draw a half-eye glyph: KDE density polygon above, point-interval below."""
    kde = gaussian_kde(samples)
    lo, hi = np.percentile(samples, [0.5, 99.5])
    x_grid = np.linspace(lo, hi, 300)
    density = kde(x_grid)
    density_scaled = density / density.max() * height

    # Upper half: filled KDE density polygon
    ax.fill_between(
        x_grid,
        y_center,
        y_center + density_scaled,
        color=color,
        alpha=0.35,
        linewidth=0,
    )
    ax.plot(x_grid, y_center + density_scaled, color=color, linewidth=0.8, alpha=0.6)

    # Lower half: point-interval
    ci95_lo, ci95_hi = np.percentile(samples, [2.5, 97.5])
    ci80_lo, ci80_hi = np.percentile(samples, [10, 90])
    mean_val = np.mean(samples)

    offset = -0.06
    ax.plot(
        [ci95_lo, ci95_hi],
        [y_center + offset, y_center + offset],
        color=color,
        linewidth=1.2,
        solid_capstyle="round",
    )
    ax.plot(
        [ci80_lo, ci80_hi],
        [y_center + offset, y_center + offset],
        color=color,
        linewidth=3.0,
        solid_capstyle="round",
    )
    ax.plot(
        mean_val,
        y_center + offset,
        "o",
        color="white",
        markeredgecolor=color,
        markeredgewidth=1.5,
        markersize=6,
        zorder=5,
    )


def create_summary_figure(
    data,
    simple_slopes,
    summary,
    variance_df,
    config,
    output_path,
    outcome="error",
    beta_mode=False,
):
    """Create comprehensive summary figure for a condition."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    levels = config["levels"]
    level_labels = config["level_labels"]
    n_levels = len(levels)

    # Generate distinct colors
    cmap = plt.cm.viridis
    colors = [cmap(i / max(n_levels - 1, 1)) for i in range(n_levels)]

    if outcome == "confidence":
        outcome_label = "Confidence"
    elif outcome == "rt":
        outcome_label = "log(RT)"
    else:
        outcome_label = "Error"

    # === Panel A: Variance parameter by level ===
    ax = axes[0, 0]
    y_pos = range(n_levels)
    ax.barh(
        y_pos,
        variance_df["mean"],
        xerr=[
            variance_df["mean"] - variance_df["ci_2.5"],
            variance_df["ci_97.5"] - variance_df["mean"],
        ],
        color=colors,
        edgecolor="black",
        alpha=0.8,
        capsize=5,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(level_labels)
    if beta_mode:
        ax.set_xlabel("phi (precision)")
        ax.set_title("A. Level-Specific Precision (Beta)")
    else:
        ax.set_xlabel("sigma (residual SD)")
        ax.set_title("A. Level-Specific Variance")
    ax.grid(axis="x", alpha=0.3)

    # === Panel B: Half-eye plot of posterior distributions ===
    ax = axes[0, 1]

    for i, (level_idx, samples) in enumerate(simple_slopes.items()):
        row = summary[summary["level_idx"] == i].iloc[0]
        prob = row["prob_positive"]
        if prob > 0.95:
            cred_color = "#ef3b2c"
        elif row["prob_negative"] > 0.95:
            cred_color = "#4292c6"
        else:
            cred_color = "#999999"

        _draw_half_eye(ax, samples, y_center=i, color=cred_color)

        # Annotate with P(b>0)
        ci_hi = np.percentile(samples, 99.5)
        ax.text(ci_hi + 0.002, i, f"{prob * 100:.1f}%", va="center", fontsize=9)

    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7, linewidth=2)
    ax.set_yticks(range(n_levels))
    ax.set_yticklabels(level_labels)
    ax.set_xlabel(f"HQ Effect on {outcome_label}")
    ax.set_title("B. Posterior: HQ Effect by Level")

    # === Panel C: Regression lines (error ~ HQ by level) ===
    ax = axes[1, 0]

    VIOLATION_COLORS = {
        "egress_magnitude": {4.5: "#74add1", 7.5: "#4575b4", 15.0: "#313695"},
        "temporal": {
            1: "#9e9ac8",
            2: "#807dba",
            3: "#6a51a3",
            4: "#54278f",
            5: "#3f007d",
        },
        "overlap": {0.75: "#fc8d59", 0.9: "#ef6548", 1.1: "#d7301f", 1.25: "#990000"},
        "mass_size": {0.6: "#91cf60", 1.0: "#1a9850", 1.4: "#006837"},
        "egress_temporal": {2: "#807dba", 5: "#3f007d"},
        "egress_overlap": {0.75: "#fc8d59", 1.25: "#990000"},
    }
    cond_colors = VIOLATION_COLORS.get(config["name"], {})

    participant_means = (
        data.groupby(["participant", "level_idx"])
        .agg({"outcome": "mean", "HQ_z": "first"})
        .reset_index()
    )

    hq_min, hq_max = data["HQ_z"].min(), data["HQ_z"].max()
    x_line = np.linspace(hq_min, hq_max, 100)

    reg_handles, reg_labels = [], []
    for i, (level, label) in enumerate(zip(levels, level_labels)):
        slope_samples = simple_slopes[i]
        slope_mean = np.mean(slope_samples)
        slope_ci_low, slope_ci_high = np.percentile(slope_samples, [2.5, 97.5])

        summary_row = summary[summary["level_idx"] == i].iloc[0]
        prob = summary_row["prob_positive"]

        level_data = participant_means[participant_means["level_idx"] == i]
        if len(level_data) == 0:
            continue

        intercept = level_data["outcome"].mean()
        y_mean = intercept + slope_mean * x_line
        y_low = intercept + slope_ci_low * x_line
        y_high = intercept + slope_ci_high * x_line

        color = cond_colors.get(level, plt.cm.viridis(i / max(n_levels - 1, 1)))
        is_credible = prob > 0.95 or prob < 0.05
        linestyle = "-" if is_credible else "--"
        linewidth = 2.5 if is_credible else 1.5
        alpha_fill = 0.25 if is_credible else 0.1

        ax.fill_between(x_line, y_low, y_high, alpha=alpha_fill, color=color)
        (line,) = ax.plot(
            x_line, y_mean, color=color, linestyle=linestyle, linewidth=linewidth
        )

        cred_str = f"P(b>0)={prob * 100:.0f}%"
        if is_credible:
            cred_str += "*"
        reg_handles.append(line)
        reg_labels.append(f"{label}: {cred_str}")

    ref_y = 0.5 if outcome == "confidence" else 0
    ax.axhline(y=ref_y, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.set_xlabel("HQ Composite (z-scored)")
    reg_outcome_label = (
        "Normalized Confidence" if outcome == "confidence" else "Directional Error"
    )
    ax.set_ylabel(reg_outcome_label)
    ax.set_title("C. HQ-Outcome Regression by Level")
    ax.legend(
        reg_handles, reg_labels, loc="best", fontsize=7, frameon=True, fancybox=True
    )

    # === Panel D: Overlapping posterior distributions ===
    ax = axes[1, 1]
    for i, (level_idx, samples) in enumerate(simple_slopes.items()):
        ax.hist(
            samples,
            bins=40,
            alpha=0.5,
            color=colors[i],
            label=level_labels[i],
            density=True,
            edgecolor="black",
            linewidth=0.3,
        )
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=2)
    ax.set_xlabel(f"HQ Effect on {outcome_label}")
    ax.set_ylabel("Density")
    ax.set_title("D. Posterior Distributions")
    ax.legend(loc="upper right", fontsize=8)

    outcome_upper = outcome_label.upper()
    fig.suptitle(
        f"Bayesian GLMM: {config['description']} - {outcome_upper}\n"
        f"Model: {outcome.lower()} ~ HQ * Level + (1|participant) with level-specific sigma",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_bayesian_regression_panel(
    data, simple_slopes, summary, config, output_path, outcome="error"
):
    """
    Create regression panel matching sublevel_regression_panel.png style.
    Uses Bayesian posterior mean + 95% CI bands.

    Style:
    - Solid lines for credible effects (P(b>0) > 95% or P(b<0) > 95%)
    - Dashed lines for non-credible effects
    - Shaded CI bands around regression lines
    - Color scheme matching existing OLS panels
    """
    levels = config["levels"]
    level_labels = config["level_labels"]
    n_levels = len(levels)

    if outcome == "confidence":
        outcome_label = "Normalized Confidence"
    elif outcome == "rt":
        outcome_label = "log(Reaction Time)"
    else:
        outcome_label = "Directional Error"

    # Condition-specific color schemes matching existing panels
    VIOLATION_COLORS = {
        "egress_magnitude": {4.5: "#74add1", 7.5: "#4575b4", 15.0: "#313695"},
        "temporal": {
            1: "#9e9ac8",
            2: "#807dba",
            3: "#6a51a3",
            4: "#54278f",
            5: "#3f007d",
        },
        "overlap": {0.75: "#fc8d59", 0.9: "#ef6548", 1.1: "#d7301f", 1.25: "#990000"},
        "mass_size": {0.6: "#91cf60", 1.0: "#1a9850", 1.4: "#006837"},
        "egress_temporal": {2: "#807dba", 5: "#3f007d"},
        "egress_overlap": {0.75: "#fc8d59", 1.25: "#990000"},
    }

    cond_colors = VIOLATION_COLORS.get(config["name"], {})

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Compute participant-level means
    participant_means = (
        data.groupby(["participant", "level_idx"])
        .agg({"outcome": "mean", "HQ_z": "first"})
        .reset_index()
    )

    # X-range for regression lines
    hq_min = data["HQ_z"].min()
    hq_max = data["HQ_z"].max()
    x_line = np.linspace(hq_min, hq_max, 100)

    legend_handles = []
    legend_labels_list = []

    for i, (level, label) in enumerate(zip(levels, level_labels)):
        # Get Bayesian estimates
        slope_samples = simple_slopes[i]
        slope_mean = np.mean(slope_samples)
        slope_ci_low, slope_ci_high = np.percentile(slope_samples, [2.5, 97.5])

        summary_row = summary[summary["level_idx"] == i].iloc[0]
        prob = summary_row["prob_positive"]

        # Get level data for intercept
        level_data = participant_means[participant_means["level_idx"] == i]
        if len(level_data) == 0:
            continue

        intercept = level_data["outcome"].mean()

        # Compute regression lines
        y_mean = intercept + slope_mean * x_line
        y_low = intercept + slope_ci_low * x_line
        y_high = intercept + slope_ci_high * x_line

        # Color and style based on credibility
        color = cond_colors.get(level, plt.cm.viridis(i / (n_levels - 1)))
        is_credible = prob > 0.95 or prob < 0.05
        linestyle = "-" if is_credible else "--"
        linewidth = 2.5 if is_credible else 1.5
        alpha_fill = 0.25 if is_credible else 0.1

        # Draw CI band
        ax.fill_between(x_line, y_low, y_high, alpha=alpha_fill, color=color)

        # Draw regression line
        (line,) = ax.plot(
            x_line, y_mean, color=color, linestyle=linestyle, linewidth=linewidth
        )

        # Legend entry
        cred_str = f"P(b>0)={prob * 100:.0f}%"
        if is_credible:
            cred_str += "*"
        legend_handles.append(line)
        legend_labels_list.append(f"{label}: {cred_str}")

    # Reference lines
    ref_y = 0.5 if outcome == "confidence" else 0
    ax.axhline(y=ref_y, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.5, linewidth=1)

    # Labels and legend
    ax.set_xlabel("HQ Composite (z-scored)", fontsize=11)
    ax.set_ylabel(outcome_label, fontsize=11)
    ax.set_title(
        f"Bayesian GLMM: {config['description']} - {outcome.capitalize()}\n"
        f"Solid = credible (P > 95%), Dashed = not credible",
        fontsize=12,
    )

    ax.legend(
        legend_handles,
        legend_labels_list,
        loc="upper left",
        fontsize=9,
        frameon=True,
        fancybox=True,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_scatter_by_level(
    data, simple_slopes, summary, config, output_path, outcome="error"
):
    """Create scatter plot showing HQ vs outcome at each level."""
    levels = config["levels"]
    level_labels = config["level_labels"]
    n_levels = len(levels)

    if outcome == "confidence":
        outcome_label = "Confidence (norm)"
    elif outcome == "rt":
        outcome_label = "log(RT)"
    else:
        outcome_label = "Error"

    # Determine grid size
    n_cols = min(3, n_levels)
    n_rows = (n_levels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_levels == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    # Compute participant-level means
    participant_means = (
        data.groupby(["participant", "level_idx"])
        .agg({"outcome": "mean", "HQ_z": "first"})
        .reset_index()
    )

    for i, (level, label) in enumerate(zip(levels, level_labels)):
        ax = axes[i]
        level_data = participant_means[participant_means["level_idx"] == i]

        if len(level_data) == 0:
            ax.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes
            )
            ax.set_title(label)
            continue

        # Get Bayesian estimates
        slope_samples = simple_slopes[i]
        slope_mean = np.mean(slope_samples)
        slope_ci_low, slope_ci_high = np.percentile(slope_samples, [2.5, 97.5])

        summary_row = summary[summary["level_idx"] == i].iloc[0]
        prob = summary_row["prob_positive"]

        # Scatter plot
        ax.scatter(
            level_data["HQ_z"],
            level_data["outcome"],
            alpha=0.6,
            s=50,
            c="#333333",
            edgecolors="white",
            linewidths=0.5,
        )

        # Regression line
        x_range = np.linspace(level_data["HQ_z"].min(), level_data["HQ_z"].max(), 100)
        intercept = level_data["outcome"].mean()

        y_mean = intercept + slope_mean * x_range
        y_low = intercept + slope_ci_low * x_range
        y_high = intercept + slope_ci_high * x_range

        if prob > 0.95:
            line_color, fill_color, line_style = "#ef3b2c", "#fee0d2", "-"
        elif prob < 0.05:
            line_color, fill_color, line_style = "#4292c6", "#deebf7", "-"
        else:
            line_color, fill_color, line_style = "#999999", "#e0e0e0", "--"

        ax.fill_between(x_range, y_low, y_high, alpha=0.3, color=fill_color)
        ax.plot(x_range, y_mean, color=line_color, linewidth=2, linestyle=line_style)

        ref_y = 0.5 if outcome == "confidence" else 0
        ax.axhline(y=ref_y, color="gray", linestyle=":", alpha=0.5)
        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.5)

        ax.set_xlabel("HQ (z-scored)")
        ax.set_ylabel(outcome_label)
        ax.set_title(f"{label}\nP(b>0) = {prob * 100:.1f}%")

        # Annotation
        slope_text = f"b = {slope_mean:+.4f}"
        ax.text(
            0.05,
            0.95,
            slope_text,
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    # Hide unused axes
    for j in range(n_levels, len(axes)):
        axes[j].set_visible(False)

    outcome_upper = outcome.capitalize()
    fig.suptitle(
        f"Bayesian GLMM: HQ vs {outcome_upper} - {config['description']}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# FIGURES - HQ-VARIANCE MODEL


def create_hq_variance_posterior_figure(beta_sigma_hq_result, config, output_path):
    """Create posterior density of beta_sigma_hq with 95% CI shading."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    samples = beta_sigma_hq_result["samples"]
    mean = beta_sigma_hq_result["mean"]
    ci_low = beta_sigma_hq_result["ci_2.5"]
    ci_high = beta_sigma_hq_result["ci_97.5"]
    prob_pos = beta_sigma_hq_result["prob_positive"]

    # Histogram
    ax.hist(
        samples,
        bins=50,
        density=True,
        alpha=0.7,
        color="#4292c6",
        edgecolor="black",
        linewidth=0.3,
    )

    # CI shading
    ax.axvline(
        x=ci_low,
        color="#ef3b2c",
        linestyle="--",
        linewidth=2,
        label=f"95% CI: [{ci_low:.3f}, {ci_high:.3f}]",
    )
    ax.axvline(x=ci_high, color="#ef3b2c", linestyle="--", linewidth=2)
    ax.axvspan(ci_low, ci_high, alpha=0.2, color="#ef3b2c")

    # Mean and zero reference
    ax.axvline(
        x=mean, color="#2171b5", linestyle="-", linewidth=2.5, label=f"Mean: {mean:.3f}"
    )
    ax.axvline(x=0, color="gray", linestyle=":", linewidth=2, label="Zero")

    # Labels
    ax.set_xlabel("beta_sigma_hq (HQ effect on log(sigma))", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(
        f"HQ-Dependent Variance Model: {config['description']}\n"
        f"P(beta_sigma_hq > 0) = {prob_pos * 100:.1f}%",
        fontsize=12,
        fontweight="bold",
    )

    ax.legend(loc="upper right")

    # Annotation
    interpretation = (
        "Higher HQ = MORE variable" if mean > 0 else "Higher HQ = LESS variable"
    )
    credible = "CREDIBLE" if prob_pos > 0.95 or prob_pos < 0.05 else "NOT CREDIBLE"
    ax.text(
        0.02,
        0.98,
        f"{interpretation}\n{credible}",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_sigma_by_hq_figure(sigma_comparison_df, config, output_path):
    """Create figure showing estimated sigma at each level for low vs high HQ."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    levels = config["levels"]
    level_labels = config["level_labels"]
    n_levels = len(levels)

    x = np.arange(n_levels)
    width = 0.35

    # HQ -1 SD bars
    low_means = sigma_comparison_df["sigma_low_hq_mean"].values
    low_err_low = low_means - sigma_comparison_df["sigma_low_hq_ci_2.5"].values
    low_err_high = sigma_comparison_df["sigma_low_hq_ci_97.5"].values - low_means

    bars1 = ax.bar(
        x - width / 2,
        low_means,
        width,
        label="HQ -1 SD",
        color=COLOR_LOW_HQ_SD,
        alpha=0.8,
        yerr=[low_err_low, low_err_high],
        capsize=5,
        edgecolor="black",
    )

    # HQ +1 SD bars
    high_means = sigma_comparison_df["sigma_high_hq_mean"].values
    high_err_low = high_means - sigma_comparison_df["sigma_high_hq_ci_2.5"].values
    high_err_high = sigma_comparison_df["sigma_high_hq_ci_97.5"].values - high_means

    bars2 = ax.bar(
        x + width / 2,
        high_means,
        width,
        label="HQ +1 SD",
        color=COLOR_HIGH_HQ_SD,
        alpha=0.8,
        yerr=[high_err_low, high_err_high],
        capsize=5,
        edgecolor="black",
    )

    # Add ratio annotations
    for i, row in sigma_comparison_df.iterrows():
        ratio = row["sigma_ratio_mean"]
        prob = row["prob_ratio_gt_1"]
        y_pos = max(low_means[i], high_means[i]) + 0.02
        ratio_str = f"{ratio:.2f}x"
        if prob > 0.95:
            ratio_str += "*"
        ax.text(i, y_pos, ratio_str, ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Level", fontsize=11)
    ax.set_ylabel("sigma (residual SD)", fontsize=11)
    ax.set_title(
        f"Response Variance by HQ Level: {config['description']}\n"
        f"(* = P(ratio > 1) > 95%)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(level_labels)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_trace_plot(trace, config, output_path):
    """Create trace plot for key parameters."""
    # Select key parameters
    var_names = ["beta_sigma_hq", "beta_hq", "log_sigma_base", "tau"]

    fig = plt.figure(figsize=(12, 10))
    az.plot_trace(trace, var_names=var_names, figsize=(12, 10))
    plt.suptitle(
        f"Trace Plot: {config['description']}", fontsize=12, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# OUTPUT FUNCTIONS


def save_error_results(
    summary, sigma_df, diagnostics, config, output_dir, suffix="", simple_slopes=None
):
    """Save error outcome results to CSV files (preserves 12.5 filenames)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cond_name = config["name"]

    levels = config["levels"]
    level_labels = config["level_labels"]

    summary_out = summary.copy()
    summary_out["level"] = [levels[int(i)] for i in summary_out["level_idx"]]
    summary_out["level_label"] = [
        level_labels[int(i)] for i in summary_out["level_idx"]
    ]
    summary_out["condition"] = cond_name

    sigma_out = sigma_df.copy()
    sigma_out["level"] = [levels[int(i)] for i in sigma_out["level_idx"]]
    sigma_out["level_label"] = [level_labels[int(i)] for i in sigma_out["level_idx"]]
    sigma_out["condition"] = cond_name

    # Save with original 12.5 filenames
    summary_out.to_csv(
        output_dir / f"bayesian_simple_slopes_{cond_name}{suffix}.csv", index=False
    )
    sigma_out.to_csv(
        output_dir / f"bayesian_sigma_by_level_{cond_name}{suffix}.csv", index=False
    )

    diag_df = pd.DataFrame([diagnostics])
    diag_df["condition"] = cond_name
    diag_df.to_csv(
        output_dir / f"bayesian_diagnostics_{cond_name}{suffix}.csv", index=False
    )

    # Save raw posterior samples for plot-only reuse
    if simple_slopes is not None:
        samples_dict = {f"level_{k}": v for k, v in simple_slopes.items()}
        np.savez(
            output_dir / f"bayesian_posterior_samples_{cond_name}{suffix}.npz",
            **samples_dict,
        )

    log.info("Saved error results for %s%s", cond_name, suffix)


def save_confidence_results(
    summary, variance_df, diagnostics, config, output_dir, suffix="", simple_slopes=None
):
    """Save confidence outcome results to CSV files (preserves 12.6 filenames)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cond_name = config["name"]

    levels = config["levels"]
    level_labels = config["level_labels"]

    summary_out = summary.copy()
    summary_out["level"] = [levels[int(i)] for i in summary_out["level_idx"]]
    summary_out["level_label"] = [
        level_labels[int(i)] for i in summary_out["level_idx"]
    ]
    summary_out["condition"] = cond_name
    summary_out["outcome"] = "confidence"

    variance_out = variance_df.copy()
    variance_out["level"] = [levels[int(i)] for i in variance_out["level_idx"]]
    variance_out["level_label"] = [
        level_labels[int(i)] for i in variance_out["level_idx"]
    ]
    variance_out["condition"] = cond_name
    variance_out["outcome"] = "confidence"

    # Save with original 12.6 filenames
    summary_out.to_csv(
        output_dir / f"bayesian_confidence_simple_slopes_{cond_name}{suffix}.csv",
        index=False,
    )
    variance_out.to_csv(
        output_dir / f"bayesian_confidence_variance_by_level_{cond_name}{suffix}.csv",
        index=False,
    )

    diag_df = pd.DataFrame([diagnostics])
    diag_df["condition"] = cond_name
    diag_df["outcome"] = "confidence"
    diag_df.to_csv(
        output_dir / f"bayesian_confidence_diagnostics_{cond_name}{suffix}.csv",
        index=False,
    )

    # Save raw posterior samples for plot-only reuse
    if simple_slopes is not None:
        samples_dict = {f"level_{k}": v for k, v in simple_slopes.items()}
        np.savez(
            output_dir
            / f"bayesian_confidence_posterior_samples_{cond_name}{suffix}.npz",
            **samples_dict,
        )

    log.info("Saved confidence results for %s%s", cond_name, suffix)


def save_hq_variance_results(
    beta_sigma_hq_result,
    sigma_comparison_df,
    diagnostics,
    config,
    output_dir,
    convergence_note=None,
):
    """Save HQ-variance model results to CSV files (preserves 12.10 filenames)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cond_name = config["name"]
    levels = config["levels"]
    level_labels = config["level_labels"]

    # Main summary with beta_sigma_hq
    summary_row = {
        "condition": cond_name,
        "parameter": "beta_sigma_hq",
        "mean": beta_sigma_hq_result["mean"],
        "std": beta_sigma_hq_result["std"],
        "ci_2.5": beta_sigma_hq_result["ci_2.5"],
        "ci_97.5": beta_sigma_hq_result["ci_97.5"],
        "prob_positive": beta_sigma_hq_result["prob_positive"],
        "prob_negative": beta_sigma_hq_result["prob_negative"],
        "interpretation": "Higher HQ = MORE variable"
        if beta_sigma_hq_result["mean"] > 0
        else "Higher HQ = LESS variable",
        "credible": beta_sigma_hq_result["prob_positive"] > 0.95
        or beta_sigma_hq_result["prob_negative"] > 0.95,
        # Diagnostics
        "max_rhat": diagnostics["max_rhat"],
        "min_ess_bulk": diagnostics["min_ess_bulk"],
        "min_ess_tail": diagnostics["min_ess_tail"],
        "n_divergences": diagnostics["n_divergences"],
        "convergence_note": convergence_note if convergence_note else "",
    }
    summary_df = pd.DataFrame([summary_row])
    summary_df.to_csv(output_dir / f"bayesian_hq_variance_{cond_name}.csv", index=False)

    # Sigma by level comparison
    sigma_out = sigma_comparison_df.copy()
    sigma_out["level"] = [levels[int(i)] for i in sigma_out["level_idx"]]
    sigma_out["level_label"] = [level_labels[int(i)] for i in sigma_out["level_idx"]]
    sigma_out["condition"] = cond_name
    sigma_out.to_csv(
        output_dir / f"bayesian_hq_variance_sigma_by_level_{cond_name}.csv", index=False
    )

    log.info("Saved HQ-variance results for %s", cond_name)


# MAIN ANALYSIS FUNCTION


def analyze_condition(
    df,
    hq,
    config,
    outcome="error",
    draws=2000,
    tune=1000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    beta_likelihood=False,
    hq_variance=False,
    wide_priors=False,
    nuts_sampler="numpyro",
    include_control=False,
    covariates=False,
    hq_variant="HQ_composite",
):
    """
    Run Bayesian GLMM for a single condition.

    Parameters
    ----------
    df : DataFrame
        Main data
    hq : DataFrame
        HQ scores
    config : dict
        Condition configuration
    outcome : str
        'error' or 'confidence'
    draws : int
        Posterior samples
    tune : int
        Tuning iterations
    chains : int
        MCMC chains
    dry_run : bool
        Preview without saving
    regression_panels : bool
        Generate regression panel figures
    beta_likelihood : bool
        Use Beta regression for confidence
    hq_variance : bool
        Also run HQ-dependent variance model
    wide_priors : bool
        If True, double all prior SDs for sensitivity analysis
    include_control : bool
        If True, include no_manipulation catch trials as control/baseline level
    covariates : bool
        If True, include trial-level covariates as main effects
    hq_variant : str
        HQ predictor column name (default: HQ_composite)

    Returns
    -------
    dict with analysis results
    """
    # If include_control, create a config copy with control level prepended
    if include_control:
        config = dict(config)  # Shallow copy to avoid mutating original
        control_values = {
            "egress_magnitude": (0.0, "Control (0)"),
            "temporal": (0, "Control (0)"),
            "overlap": (1.0, "Control (1.0)"),
        }
        if config["name"] not in control_values:
            # mass_size: control value (mass=1.0) collides with existing Balanced (1.0) level;
            # crossovers don't have a single control axis. Skip control for these.
            log.info(
                f"NOTE: --include-control not applicable to {config['name']}, running without control."
            )
            include_control = False
        else:
            ctrl_val, ctrl_label = control_values[config["name"]]
            config["levels"] = [ctrl_val] + list(config["levels"])
            config["level_labels"] = [ctrl_label] + list(config["level_labels"])
            # Control trials have no OLS results; copy dicts to avoid mutation
            for ols_key in ("error_ols_results", "confidence_ols_results"):
                config[ols_key] = dict(config.get(ols_key, {}))

    cond_name = config["name"]

    # --- BASE MODEL (error, confidence, or rt) ---
    if outcome == "confidence":
        model_type = "Beta" if beta_likelihood else "Normal"
        suffix = "_beta" if beta_likelihood else ""
    elif outcome == "rt":
        model_type = "Lognormal"
        suffix = "_rt"
    else:
        model_type = "Normal"
        suffix = ""

    # Append _with_control suffix to all output files
    if include_control:
        suffix += "_with_control"

    # Variant-aware output routing
    if hq_variant != "HQ_composite":
        output_dir = OUTPUT_DIR / hq_variant
        fig_subdir = config["fig_subdir"] + f"/{hq_variant}"
    else:
        output_dir = OUTPUT_DIR
        fig_subdir = config["fig_subdir"]

    outcome_label = outcome.capitalize()

    ctrl_note = " [+CONTROL]" if include_control else ""
    log.info(
        f"CONDITION: {config['description']} - {outcome_label.upper()} ({model_type} likelihood){ctrl_note}"
    )

    # Prepare data
    log.info("Preparing data...")
    data, participants, levels = prepare_condition_data(
        df, hq, config, outcome=outcome, include_control=include_control,
        hq_variant=hq_variant,
    )
    n_participants = len(participants)
    n_levels = len(levels)

    log.info(f"Trials: {len(data)}, Participants: {n_participants}, Levels: {n_levels}")
    if include_control:
        n_ctrl = len(data[data["level_idx"] == 0])
        log.info("Control trials (level 0): %s", n_ctrl)

    if len(data) < 100:
        log.info("Skipping: insufficient data")
        return None

    # Covariate preparation
    covariate_cols = None
    if covariates:
        covariate_cols = ["ball_B_speed_z"]

        # Add trajectory_category dummies for egress-based conditions
        # (skip for RT — trajectory direction is non-directional for timing)
        cond_name_for_cov = config["name"]
        if cond_name_for_cov in EGRESS_BASED_CONDITIONS and outcome != "rt":
            if "trajectory_category" in data.columns:
                # Perpendicular as reference category
                data["tc_opposing"] = (
                    data["trajectory_category"] == "Opposing"
                ).astype(float)
                data["tc_concordant"] = (
                    data["trajectory_category"] == "Concordant"
                ).astype(float)
                covariate_cols.extend(["tc_opposing", "tc_concordant"])

        # Check columns exist
        missing = [c for c in covariate_cols if c not in data.columns]
        if missing:
            raise ValueError(
                f"Missing covariate columns: {missing}. "
                "Run S01_04_compute_trial_covariates.py first."
            )

        log.info("Covariates enabled: %s", covariate_cols)

    # For Beta regression, squish confidence to (0,1) open interval
    if outcome == "confidence" and beta_likelihood:
        eps = 0.001
        data["conf_beta"] = data["outcome"] * (1 - 2 * eps) + eps
        log.info(f"Beta regression: squished confidence to ({eps}, {1 - eps}) interval")

    # Print variance structure
    level_labels = config["level_labels"]
    log.info("Observed variance structure (%s):", outcome)
    for i, level in enumerate(levels):
        level_data = data[data["level_idx"] == i]["outcome"]
        log.info(
            f"{level_labels[i]}: Mean = {level_data.mean():.4f}, SD = {level_data.std():.4f}, N = {len(level_data)}"
        )

    # Build model
    if outcome == "confidence" and beta_likelihood:
        log.info("Building Beta regression model (logit link)...")
        model, coords = build_beta_regression_model(data, n_participants, n_levels)
    else:
        log.info("Building heteroscedastic Normal model (%s)...", outcome)
        model, coords = build_heteroscedastic_model(
            data,
            n_participants,
            n_levels,
            outcome=outcome,
            wide_priors=wide_priors,
            covariate_cols=covariate_cols,
        )

    log.info("Sampling posterior...")
    trace = sample_model(
        model, draws=draws, tune=tune, chains=chains, nuts_sampler=nuts_sampler
    )

    # Diagnostics
    diagnostics, passed = run_diagnostics(trace)
    if outcome == "confidence" and beta_likelihood:
        diagnostics["model_type"] = "Beta"
    elif outcome == "rt":
        diagnostics["model_type"] = "Lognormal"
    else:
        diagnostics["model_type"] = "Normal"
    print_diagnostics(diagnostics, passed)

    if not passed:
        log.warning("Some diagnostics failed.")

    # Extract results
    if outcome == "confidence" and beta_likelihood:
        phi_df = extract_phi_posterior(trace, n_levels)
        simple_slopes, summary = compute_beta_simple_slopes_posterior(trace, n_levels)
        variance_df = phi_df
        variance_df["param_type"] = "phi (precision)"
    else:
        variance_df = extract_sigma_posterior(trace, n_levels)
        variance_df["param_type"] = "sigma (SD)"
        simple_slopes, summary = compute_simple_slopes_posterior(trace, n_levels)

    # Print results
    log.info(
        "SIMPLE SLOPES: HQ Effect on %s at Each Level (%s)", outcome_label, model_type
    )

    if outcome == "confidence" and beta_likelihood:
        log.info(
            f"{'Level':<15} {'Logit':>10} {'Prob Scale':>12} {'95% CI (logit)':>25} {'P(b>0)':>10}"
        )
        for i, row in summary.iterrows():
            level_idx = int(row["level_idx"])
            label = config["level_labels"][level_idx]
            ci_str = f"[{row['ci_2.5_logit']:+.4f}, {row['ci_97.5_logit']:+.4f}]"
            prob_str = f"{row['prob_positive'] * 100:.1f}%"
            if row["prob_positive"] > 0.95 or row["prob_negative"] > 0.95:
                prob_str += " *"
            log.info(
                f"{label:<15} {row['mean_logit']:+.4f} {row['mean_prob']:+.4f} {ci_str} {prob_str}"
            )
    else:
        log.info(f"{'Level':<15} {'Mean':>10} {'95% CI':>25} {'P(b>0)':>10}")
        for i, row in summary.iterrows():
            level_idx = int(row["level_idx"])
            label = config["level_labels"][level_idx]
            ci_str = f"[{row['ci_2.5']:+.4f}, {row['ci_97.5']:+.4f}]"
            prob_str = f"{row['prob_positive'] * 100:.1f}%"
            if row["prob_positive"] > 0.95 or row["prob_negative"] > 0.95:
                prob_str += " *"
            log.info(f"{label:<15} {row['mean']:+.4f}     {ci_str}   {prob_str}")

    # Print covariate summaries if applicable
    covariate_df = None
    if covariate_cols:
        covariate_df = extract_covariate_posteriors(trace, covariate_cols)
        if len(covariate_df) > 0:
            log.info("COVARIATE EFFECTS (%s)", outcome_label)
            log.info(f"{'Covariate':<25} {'Mean':>10} {'95% CI':>25} {'P(b>0)':>10}")
            for _, row in covariate_df.iterrows():
                ci_str = f"[{row['ci_2.5']:+.4f}, {row['ci_97.5']:+.4f}]"
                prob_str = f"{row['prob_positive'] * 100:.1f}%"
                if row["prob_positive"] > 0.95 or row["prob_negative"] > 0.95:
                    prob_str += " *"
                log.info(
                    f"{row['covariate']:<25} {row['mean']:+.4f} {ci_str} {prob_str}"
                )

            if not dry_run:
                output_dir.mkdir(parents=True, exist_ok=True)
                cov_file = output_dir / f"bayesian_covariates_{cond_name}{suffix}.csv"
                covariate_df.to_csv(cov_file, index=False)
                log.info("Saved: %s", cov_file)

    # Compare with OLS (no OLS baseline for RT)
    if outcome == "confidence":
        ols_key = "confidence_ols_results"
    elif outcome == "rt":
        ols_key = "rt_ols_results"
    else:
        ols_key = "error_ols_results"
    ols_results = config.get(ols_key, {})
    if ols_results:
        log.info("COMPARISON WITH OLS")
        log.info(f"{'Level':<15} {'OLS p':>12} {'Bayes P(b>0)':>15} {'Agree?':>10}")

        for i, row in summary.iterrows():
            level_idx = int(row["level_idx"])
            level = levels[level_idx]
            label = config["level_labels"][level_idx]
            ols_p = ols_results.get(level, np.nan)
            bayes_prob = row["prob_positive"]

            ols_sig = ols_p < 0.05 if not np.isnan(ols_p) else None
            bayes_sig = bayes_prob > 0.95

            if ols_sig is not None:
                agree = "Yes" if ols_sig == bayes_sig else "NO"
                ols_str = f"{ols_p:.3f}{'*' if ols_sig else ''}"
            else:
                agree = "N/A"
                ols_str = "N/A"

            log.info(
                f"{label:<15} {ols_str:>12} {bayes_prob * 100:>13.1f}%   {agree:>10}"
            )

    # Save and create figures
    if not dry_run:
        fig_dir = FIGURE_BASE / fig_subdir
        fig_dir.mkdir(parents=True, exist_ok=True)

        if outcome == "error":
            save_error_results(
                summary,
                variance_df,
                diagnostics,
                config,
                output_dir,
                suffix=suffix,
                simple_slopes=simple_slopes,
            )
            create_summary_figure(
                data,
                simple_slopes,
                summary,
                variance_df,
                config,
                fig_dir / f"bayesian_summary{suffix}.png",
                outcome="error",
            )
            create_scatter_by_level(
                data,
                simple_slopes,
                summary,
                config,
                fig_dir / f"hq_error_scatter{suffix}.png",
                outcome="error",
            )
            if regression_panels:
                create_bayesian_regression_panel(
                    data,
                    simple_slopes,
                    summary,
                    config,
                    fig_dir / f"bayesian_regression_panel{suffix}.png",
                    outcome="error",
                )
        elif outcome == "rt":
            save_error_results(
                summary,
                variance_df,
                diagnostics,
                config,
                output_dir,
                suffix=suffix,
                simple_slopes=simple_slopes,
            )
            create_summary_figure(
                data,
                simple_slopes,
                summary,
                variance_df,
                config,
                fig_dir / f"bayesian_rt_summary{suffix}.png",
                outcome="rt",
            )
            create_scatter_by_level(
                data,
                simple_slopes,
                summary,
                config,
                fig_dir / f"hq_rt_scatter{suffix}.png",
                outcome="rt",
            )
            if regression_panels:
                create_bayesian_regression_panel(
                    data,
                    simple_slopes,
                    summary,
                    config,
                    fig_dir / f"bayesian_rt_regression_panel{suffix}.png",
                    outcome="rt",
                )
        else:
            save_confidence_results(
                summary,
                variance_df,
                diagnostics,
                config,
                output_dir,
                suffix=suffix,
                simple_slopes=simple_slopes,
            )
            create_summary_figure(
                data,
                simple_slopes,
                summary,
                variance_df,
                config,
                fig_dir / f"bayesian_confidence_summary{suffix}.png",
                outcome="confidence",
                beta_mode=beta_likelihood,
            )
            create_scatter_by_level(
                data,
                simple_slopes,
                summary,
                config,
                fig_dir / f"hq_confidence_scatter{suffix}.png",
                outcome="confidence",
            )
            if regression_panels:
                create_bayesian_regression_panel(
                    data,
                    simple_slopes,
                    summary,
                    config,
                    fig_dir / f"bayesian_confidence_regression_panel{suffix}.png",
                    outcome="confidence",
                )

    base_result = {
        "config": config,
        "summary": summary,
        "variance_df": variance_df,
        "diagnostics": diagnostics,
        "simple_slopes": simple_slopes,
        "n_trials": len(data),
        "n_participants": n_participants,
        "model_type": model_type,
        "outcome": outcome,
    }

    # --- HQ-VARIANCE MODEL (optional, error only, no crossovers) ---
    hq_var_result = None
    if hq_variance and cond_name in HQ_VARIANCE_CONDITIONS:
        hq_var_result = _run_hq_variance(
            data,
            config,
            n_participants,
            n_levels,
            draws,
            tune,
            chains,
            dry_run,
            wide_priors=wide_priors,
            nuts_sampler=nuts_sampler,
            output_dir=output_dir,
            fig_subdir=fig_subdir,
        )

    if hq_var_result is not None:
        base_result["hq_variance"] = hq_var_result

    return base_result


def _run_hq_variance(
    data,
    config,
    n_participants,
    n_levels,
    draws,
    tune,
    chains,
    dry_run,
    wide_priors=False,
    nuts_sampler="numpyro",
    output_dir=None,
    fig_subdir=None,
):
    """
    Run HQ-dependent variance model for a condition (internal helper).

    This models log(sigma_ij) = log_sigma_0[j] + beta_sigma_hq * HQ_z
    to test whether response VARIANCE depends on HQ.
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    if fig_subdir is None:
        fig_subdir = config["fig_subdir"]
    cond_name = config["name"]

    log.info(f"HQ-DEPENDENT VARIANCE MODEL: {config['description']}")

    # Build and sample model (attempt 1)
    log.info("Building HQ-dependent variance model...")
    model, coords = build_hq_variance_model(
        data, n_participants, n_levels, tight_prior=False, wide_priors=wide_priors
    )

    log.info("Sampling posterior (attempt 1)...")
    trace = sample_model(
        model, draws=draws, tune=tune, chains=chains, nuts_sampler=nuts_sampler
    )

    # Diagnostics (relaxed thresholds for this model)
    diagnostics, passed = run_diagnostics(trace, relaxed=True)
    print_diagnostics(diagnostics, passed, relaxed=True)

    convergence_note = None

    # If failed, try with tighter prior (attempt 2)
    if not passed:
        log.info("Convergence issues detected. Retrying with tighter prior...")
        model, coords = build_hq_variance_model(
            data, n_participants, n_levels, tight_prior=True, wide_priors=wide_priors
        )
        trace = sample_model(
            model, draws=draws, tune=tune, chains=chains, nuts_sampler=nuts_sampler
        )
        diagnostics, passed = run_diagnostics(trace, relaxed=True)
        print_diagnostics(diagnostics, passed, relaxed=True)

        if not passed:
            convergence_note = f"Convergence issues after 2 attempts: R-hat={diagnostics['max_rhat']:.3f}, divergences={diagnostics['n_divergences']}"
            log.warning(f"{convergence_note}")
            log.info("Proceeding with current results despite convergence issues.")

    # Extract results
    beta_sigma_hq_result = extract_beta_sigma_hq_posterior(trace)
    sigma_comparison_df = compute_sigma_at_hq_levels(trace, n_levels)
    simple_slopes, slopes_summary = compute_simple_slopes_posterior(trace, n_levels)

    # Print key result
    log.info("KEY RESULT: HQ Effect on Response VARIANCE")
    log.info(f"beta_sigma_hq = {beta_sigma_hq_result['mean']:+.4f}")
    log.info(
        f"95% CI: [{beta_sigma_hq_result['ci_2.5']:+.4f}, {beta_sigma_hq_result['ci_97.5']:+.4f}]"
    )
    log.info(f"P(beta > 0) = {beta_sigma_hq_result['prob_positive'] * 100:.1f}%")

    if beta_sigma_hq_result["mean"] > 0:
        log.info("Interpretation: Higher-HQ individuals have MORE variable responses")
    else:
        log.info("Interpretation: Higher-HQ individuals have LESS variable responses")

    if beta_sigma_hq_result["prob_positive"] > 0.95:
        log.info("Evidence: CREDIBLE positive effect (confirms frequentist r=+.28)")
    elif beta_sigma_hq_result["prob_negative"] > 0.95:
        log.info("Evidence: CREDIBLE negative effect (challenges frequentist r=+.28)")
    else:
        log.info("Evidence: NOT CREDIBLE (uncertain direction)")

    # Print sigma comparison by level
    log.info("SIGMA AT LOW vs HIGH HQ BY LEVEL")
    log.info(
        f"{'Level':<15} {'HQ -1 SD':<15} {'HQ +1 SD':<15} {'Ratio':>10} {'P(>1)':>10}"
    )

    for i, row in sigma_comparison_df.iterrows():
        level_idx = int(row["level_idx"])
        label = config["level_labels"][level_idx]
        low_str = f"{row['sigma_low_hq_mean']:.3f}"
        high_str = f"{row['sigma_high_hq_mean']:.3f}"
        ratio_str = f"{row['sigma_ratio_mean']:.2f}x"
        prob_str = f"{row['prob_ratio_gt_1'] * 100:.1f}%"
        if row["prob_ratio_gt_1"] > 0.95:
            prob_str += " *"
        log.info(
            f"{label:<15} {low_str:<15} {high_str:<15} {ratio_str:>10} {prob_str:>10}"
        )

    # Save and create figures
    if not dry_run:
        fig_dir = FIGURE_BASE / fig_subdir
        fig_dir.mkdir(parents=True, exist_ok=True)

        save_hq_variance_results(
            beta_sigma_hq_result,
            sigma_comparison_df,
            diagnostics,
            config,
            output_dir,
            convergence_note=convergence_note,
        )

        create_hq_variance_posterior_figure(
            beta_sigma_hq_result, config, fig_dir / "hq_variance_posterior.png"
        )
        create_sigma_by_hq_figure(
            sigma_comparison_df, config, fig_dir / "hq_variance_sigma_by_hq.png"
        )
        create_trace_plot(trace, config, fig_dir / "hq_variance_trace.png")

    return {
        "beta_sigma_hq": beta_sigma_hq_result,
        "sigma_comparison": sigma_comparison_df,
        "diagnostics": diagnostics,
        "passed": passed,
        "convergence_note": convergence_note,
    }


def replot_from_saved(
    conditions_to_run=None, outcome="error", beta_likelihood=False,
    hq_variant="HQ_composite",
):
    """Regenerate summary figures from saved CSV/NPZ files without re-running Bayesian models."""
    suffix = "_beta" if (outcome == "confidence" and beta_likelihood) else ""

    # Variant-aware directory routing
    if hq_variant != "HQ_composite":
        replot_output_dir = OUTPUT_DIR / hq_variant
    else:
        replot_output_dir = OUTPUT_DIR

    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    all_configs = get_condition_configs()

    if conditions_to_run is None:
        conditions_to_run = ["egress_magnitude"]
    configs = {k: v for k, v in all_configs.items() if k in conditions_to_run}

    for cond_name, config in configs.items():
        log.info(f"{'=' * 60}")
        log.info(f"REPLOT: {config['description']} - {outcome.upper()}")

        # Load saved summary and variance CSVs
        if outcome == "error":
            summary_path = replot_output_dir / f"bayesian_simple_slopes_{cond_name}.csv"
            variance_path = replot_output_dir / f"bayesian_sigma_by_level_{cond_name}.csv"
            samples_path = replot_output_dir / f"bayesian_posterior_samples_{cond_name}.npz"
        else:
            summary_path = (
                replot_output_dir
                / f"bayesian_confidence_simple_slopes_{cond_name}{suffix}.csv"
            )
            variance_path = (
                replot_output_dir
                / f"bayesian_confidence_variance_by_level_{cond_name}{suffix}.csv"
            )
            samples_path = (
                replot_output_dir
                / f"bayesian_confidence_posterior_samples_{cond_name}{suffix}.npz"
            )

        if not summary_path.exists():
            log.info("Skipping %s: no saved results at %s", cond_name, summary_path)
            continue
        if not samples_path.exists():
            log.info(
                "Skipping %s: no saved posterior samples at %s", cond_name, samples_path
            )
            log.info("Re-run the full analysis once to generate .npz files.")
            continue

        summary = pd.read_csv(summary_path)
        variance_df = pd.read_csv(variance_path)

        # Reconstruct simple_slopes dict from saved .npz
        npz = np.load(samples_path)
        simple_slopes = {int(k.replace("level_", "")): npz[k] for k in npz.files}

        # Prepare trial-level data for regression panel (Panel C)
        data, _, _ = prepare_condition_data(
            df, hq, config, outcome=outcome, hq_variant=hq_variant
        )

        if hq_variant != "HQ_composite":
            fig_dir = FIGURE_BASE / config["fig_subdir"] / hq_variant
        else:
            fig_dir = FIGURE_BASE / config["fig_subdir"]
        fig_dir.mkdir(parents=True, exist_ok=True)

        if outcome == "error":
            create_summary_figure(
                data,
                simple_slopes,
                summary,
                variance_df,
                config,
                fig_dir / "bayesian_summary.png",
                outcome="error",
            )
        else:
            create_summary_figure(
                data,
                simple_slopes,
                summary,
                variance_df,
                config,
                fig_dir / f"bayesian_confidence_summary{suffix}.png",
                outcome="confidence",
                beta_mode=beta_likelihood,
            )

    log.info("Replot complete.")


def main(
    conditions_to_run=None,
    outcome="error",
    draws=2000,
    tune=1000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    beta_likelihood=False,
    hq_variance=False,
    forest_plot=False,
    wide_priors=False,
    nuts_sampler="numpyro",
    include_control=False,
    covariates=False,
    hq_variant="HQ_composite",
):
    """Main analysis function."""
    outcomes_to_run = []
    if outcome == "both":
        outcomes_to_run = ["error", "confidence"]
    else:
        outcomes_to_run = [outcome]

    for current_outcome in outcomes_to_run:
        _run_main_for_outcome(
            conditions_to_run=conditions_to_run,
            outcome=current_outcome,
            draws=draws,
            tune=tune,
            chains=chains,
            dry_run=dry_run,
            regression_panels=regression_panels,
            beta_likelihood=beta_likelihood,
            hq_variance=hq_variance,
            wide_priors=wide_priors,
            nuts_sampler=nuts_sampler,
            include_control=include_control,
            covariates=covariates,
            hq_variant=hq_variant,
        )

    # Generate cross-condition forest plot if requested or if running --all with --outcome both
    should_forest = forest_plot or (
        outcome == "both" and conditions_to_run and len(conditions_to_run) > 1
    )
    if should_forest:
        log.info("CROSS-CONDITION FOREST PLOT")
        try:
            # Import from utils - add parent dir to path if needed
            import sys

            from analysis_utils import create_cross_condition_forest_plot

            create_cross_condition_forest_plot(dry_run=dry_run)
        except Exception as e:
            log.info("Warning: Could not generate forest plot: %s", e)
            log.info("(Ensure 12.5 and 12.6 have been run for all conditions first)")


def _run_main_for_outcome(
    conditions_to_run=None,
    outcome="error",
    draws=2000,
    tune=1000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    beta_likelihood=False,
    hq_variance=False,
    wide_priors=False,
    nuts_sampler="numpyro",
    include_control=False,
    covariates=False,
    hq_variant="HQ_composite",
):
    """Run the full analysis pipeline for a single outcome type."""
    outcome_label = outcome.upper() if outcome == "rt" else outcome.capitalize()
    if outcome == "confidence" and beta_likelihood:
        model_type = "Beta"
    elif outcome == "rt":
        model_type = "Lognormal"
    else:
        model_type = "Normal"
    suffix = "_beta" if (outcome == "confidence" and beta_likelihood) else ""

    log.info(
        f"S06_01 BAYESIAN GLMM: HQ x Level -> {outcome_label.upper()} ({model_type} likelihood)"
    )
    if include_control:
        log.info("+ CONTROL LEVEL (no_manipulation catch trials)")
    if hq_variance:
        log.info("+ HQ-DEPENDENT VARIANCE MODEL")
    if wide_priors:
        log.info("+ WIDE PRIORS (sensitivity analysis: all SDs doubled)")
    if covariates:
        log.info("+ TRIAL-LEVEL COVARIATES (ball speed; trajectory dummies for egress)")
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s (sensitivity analysis)", hq_variant)
    log.info("Sampling: %s draws, %s tune, %s chains", draws, tune, chains)
    if outcome == "confidence" and beta_likelihood:
        log.info("Model: Beta regression with logit link for bounded [0,1] confidence")
    elif outcome == "rt":
        log.info("Model: Normal on log(RT) — equivalent to Lognormal on raw scale")

    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    # Get configs
    all_configs = get_condition_configs()

    if conditions_to_run is None:
        conditions_to_run = ["egress_magnitude"]  # Default

    configs = {k: v for k, v in all_configs.items() if k in conditions_to_run}

    if not configs:
        log.info("No valid conditions specified.")
        return

    all_results = {}

    for cond_name, config in configs.items():
        result = analyze_condition(
            df,
            hq,
            config,
            outcome=outcome,
            draws=draws,
            tune=tune,
            chains=chains,
            dry_run=dry_run,
            regression_panels=regression_panels,
            beta_likelihood=beta_likelihood,
            hq_variance=hq_variance,
            wide_priors=wide_priors,
            nuts_sampler=nuts_sampler,
            include_control=include_control,
            covariates=covariates,
            hq_variant=hq_variant,
        )
        if result:
            all_results[cond_name] = result

    # Final summary
    log.info(f"FINAL SUMMARY: ALL CONDITIONS - {outcome_label.upper()} ({model_type})")

    summary_rows = []
    for cond_name, result in all_results.items():
        config = result["config"]
        summary = result["summary"]
        levels = config["levels"]
        level_labels = config["level_labels"]
        if outcome == "confidence":
            ols_key = "confidence_ols_results"
        elif outcome == "rt":
            ols_key = "rt_ols_results"
        else:
            ols_key = "error_ols_results"
        ols_results = config.get(ols_key, {})

        for _, row in summary.iterrows():
            level_idx = int(row["level_idx"])
            level = levels[level_idx]
            label = level_labels[level_idx]
            ols_p = ols_results.get(level, np.nan)

            row_data = {
                "condition": cond_name,
                "level": label,
                "ols_p": ols_p,
                "ols_sig": ols_p < 0.05 if not np.isnan(ols_p) else None,
                "bayes_prob": row["prob_positive"],
                "bayes_credible": row["prob_positive"] > 0.95,
                "bayes_mean": row["mean"],
                "bayes_ci_low": row["ci_2.5"],
                "bayes_ci_high": row["ci_97.5"],
                "outcome": outcome,
                "model_type": model_type,
            }
            # Add probability-scale effects for Beta model
            if beta_likelihood and "mean_prob" in row:
                row_data["bayes_mean_prob"] = row["mean_prob"]
                row_data["bayes_ci_low_prob"] = row["ci_2.5_prob"]
                row_data["bayes_ci_high_prob"] = row["ci_97.5_prob"]
            summary_rows.append(row_data)

    summary_df = pd.DataFrame(summary_rows)

    log.info(
        f"{'Condition':<20} {'Level':<15} {'OLS p':>10} {'Bayes P(b>0)':>15} {'Agree':>8}"
    )

    for _, row in summary_df.iterrows():
        ols_str = f"{row['ols_p']:.3f}" if not np.isnan(row["ols_p"]) else "N/A"
        if row["ols_sig"]:
            ols_str += "*"

        bayes_str = f"{row['bayes_prob'] * 100:.1f}%"
        if row["bayes_credible"]:
            bayes_str += "*"

        if row["ols_sig"] is not None:
            agree = "Yes" if row["ols_sig"] == row["bayes_credible"] else "DIFF"
        else:
            agree = "N/A"

        log.info(
            f"{row['condition']:<20} {row['level']:<15} {ols_str:>10} {bayes_str:>15} {agree:>8}"
        )

    # Save combined summary
    ctrl_suffix = "_with_control" if include_control else ""
    if not dry_run:
        if hq_variant != "HQ_composite":
            summary_output_dir = OUTPUT_DIR / hq_variant
        else:
            summary_output_dir = OUTPUT_DIR
        summary_output_dir.mkdir(parents=True, exist_ok=True)
        if outcome == "error":
            fname = f"bayesian_all_conditions_summary{ctrl_suffix}.csv"
            summary_df.to_csv(summary_output_dir / fname, index=False)
            log.info(f"Saved: {summary_output_dir / fname}")
        else:
            fname = (
                f"bayesian_confidence_all_conditions_summary{suffix}{ctrl_suffix}.csv"
            )
            summary_df.to_csv(summary_output_dir / fname, index=False)
            log.info(f"Saved: {summary_output_dir / fname}")

    # HQ-variance summary (if any conditions ran it)
    if hq_variance:
        hq_var_results = {
            k: v["hq_variance"] for k, v in all_results.items() if "hq_variance" in v
        }
        if hq_var_results:
            log.info("HQ-DEPENDENT VARIANCE SUMMARY")
            log.info(
                f"{'Condition':<20} {'beta_sigma_hq':>15} {'95% CI':>25} {'P(>0)':>10} {'Credible':>10}"
            )

            for cond_name, result in hq_var_results.items():
                bsh = result["beta_sigma_hq"]
                ci_str = f"[{bsh['ci_2.5']:+.3f}, {bsh['ci_97.5']:+.3f}]"
                prob_str = f"{bsh['prob_positive'] * 100:.1f}%"
                credible = (
                    "YES"
                    if bsh["prob_positive"] > 0.95 or bsh["prob_negative"] > 0.95
                    else "NO"
                )
                log.info(
                    f"{cond_name:<20} {bsh['mean']:+.4f} {ci_str} {prob_str:>10} {credible:>10}"
                )

            # Summary interpretation
            log.info("INTERPRETATION")
            credible_positive = sum(
                1
                for r in hq_var_results.values()
                if r["beta_sigma_hq"]["prob_positive"] > 0.95
            )
            credible_negative = sum(
                1
                for r in hq_var_results.values()
                if r["beta_sigma_hq"]["prob_negative"] > 0.95
            )
            total = len(hq_var_results)

            if credible_positive > 0:
                log.info(
                    "%s/%s conditions show CREDIBLE positive HQ-variance relationship",
                    credible_positive,
                    total,
                )
                log.info(
                    "-> High-HQ individuals have MORE variable responses (confirms frequentist r=+.28)"
                )
            elif credible_negative > 0:
                log.info(
                    "%s/%s conditions show CREDIBLE negative HQ-variance relationship",
                    credible_negative,
                    total,
                )
                log.info(
                    "-> High-HQ individuals have LESS variable responses (challenges frequentist r=+.28)"
                )
            else:
                log.info(
                    "0/%s conditions show credible HQ-variance relationship", total
                )
                log.info("-> Variance appears independent of HQ (uncertain direction)")

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bayesian GLMM predicting outcomes (error/confidence/RT) from HQ",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python S06_01_bayesian_glmm_hq_outcome.py                            # Default: error, egress_magnitude
  python S06_01_bayesian_glmm_hq_outcome.py --outcome confidence       # Confidence outcome
  python S06_01_bayesian_glmm_hq_outcome.py --outcome rt --all         # RT outcome (log-transformed), all conditions
  python S06_01_bayesian_glmm_hq_outcome.py --outcome both --all       # Error + confidence, all conditions
  python S06_01_bayesian_glmm_hq_outcome.py --outcome confidence --beta-likelihood  # Beta regression
  python S06_01_bayesian_glmm_hq_outcome.py --hq-variance --all        # Add HQ-dependent variance
  python S06_01_bayesian_glmm_hq_outcome.py --temporal                 # Temporal only
  python S06_01_bayesian_glmm_hq_outcome.py --all                      # All conditions
  python S06_01_bayesian_glmm_hq_outcome.py --samples 4000             # More samples
  python S06_01_bayesian_glmm_hq_outcome.py --dry-run                  # Preview mode
  python S06_01_bayesian_glmm_hq_outcome.py --regression-panels        # Add regression panel figures
  python S06_01_bayesian_glmm_hq_outcome.py --plot-only --egress-mag   # Regenerate figures from saved data
  python S06_01_bayesian_glmm_hq_outcome.py --plot-only --all          # Replot all conditions
        """,
    )

    # Outcome selection
    parser.add_argument(
        "--outcome",
        type=str,
        default="error",
        choices=["error", "confidence", "rt", "both"],
        help="Outcome to model: error (default), confidence, rt (log-transformed), or both (error+confidence)",
    )
    parser.add_argument(
        "--hq-variance",
        action="store_true",
        help="Also model HQ-dependent variance (adds variance component)",
    )
    parser.add_argument(
        "--beta-likelihood",
        action="store_true",
        help="Use Beta regression for bounded [0,1] confidence (default: Normal)",
    )
    parser.add_argument(
        "--regression-panels",
        action="store_true",
        help="Generate OLS-style regression panels with Bayesian CIs",
    )
    parser.add_argument(
        "--forest-plot",
        action="store_true",
        help="Generate cross-condition forest plot (auto-enabled with --outcome both --all)",
    )
    parser.add_argument(
        "--wide-priors",
        action="store_true",
        help="Double all prior SDs for sensitivity analysis",
    )
    parser.add_argument(
        "--include-control",
        action="store_true",
        help="Include no_manipulation catch trials as control/baseline level",
    )
    parser.add_argument(
        "--covariates",
        action="store_true",
        help="Include trial-level covariates as main effects (ball speed; trajectory dummies for egress conditions)",
    )
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help="HQ predictor column (default: HQ_composite). Must exist in hallucinatory_quotient_scores.csv",
    )

    # Condition flags
    parser.add_argument(
        "--egress-mag", action="store_true", help="Run for egress magnitude"
    )
    parser.add_argument("--temporal", action="store_true", help="Run for temporal")
    parser.add_argument("--overlap", action="store_true", help="Run for overlap")
    parser.add_argument("--mass-size", action="store_true", help="Run for mass+size")
    parser.add_argument(
        "--egress-temporal",
        action="store_true",
        help="Run for egress+temporal crossover",
    )
    parser.add_argument(
        "--egress-overlap", action="store_true", help="Run for egress+overlap crossover"
    )
    parser.add_argument("--all", action="store_true", help="Run all conditions")

    # Sampling parameters
    parser.add_argument(
        "--samples", type=int, default=2000, help="Posterior samples (default: 2000)"
    )
    parser.add_argument(
        "--tune", type=int, default=1000, help="Tuning iterations (default: 1000)"
    )
    parser.add_argument(
        "--chains", type=int, default=4, help="MCMC chains (default: 4)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate figures from saved CSV/NPZ without re-running Bayesian models",
    )
    parser.add_argument(
        "--nuts-sampler",
        type=str,
        default="numpyro",
        choices=["pymc", "numpyro", "blackjax"],
        help="NUTS sampler backend: numpyro (default, JAX, fast), pymc, blackjax (JAX)",
    )

    args = parser.parse_args()

    # Determine conditions
    conditions = []
    if args.egress_mag:
        conditions.append("egress_magnitude")
    if args.temporal:
        conditions.append("temporal")
    if args.overlap:
        conditions.append("overlap")
    if args.mass_size:
        conditions.append("mass_size")
    if args.egress_temporal:
        conditions.append("egress_temporal")
    if args.egress_overlap:
        conditions.append("egress_overlap")

    if args.all:
        conditions = list(ALL_CONDITIONS)
    elif not conditions:
        conditions = ["egress_magnitude"]  # Default

    # Filter crossovers from HQ-variance if --all used
    # (HQ-variance only supports 4 main conditions, but the filtering
    #  happens inside analyze_condition based on HQ_VARIANCE_CONDITIONS)

    if args.plot_only:
        replot_from_saved(
            conditions_to_run=conditions,
            outcome=args.outcome if args.outcome != "both" else "error",
            beta_likelihood=args.beta_likelihood,
            hq_variant=args.hq_variant,
        )
    else:
        main(
            conditions_to_run=conditions,
            outcome=args.outcome,
            draws=args.samples,
            tune=args.tune,
            chains=args.chains,
            dry_run=args.dry_run,
            regression_panels=args.regression_panels,
            beta_likelihood=args.beta_likelihood,
            hq_variance=args.hq_variance,
            forest_plot=args.forest_plot,
            wide_priors=args.wide_priors,
            nuts_sampler=args.nuts_sampler,
            include_control=args.include_control,
            covariates=args.covariates,
            hq_variant=args.hq_variant,
        )
