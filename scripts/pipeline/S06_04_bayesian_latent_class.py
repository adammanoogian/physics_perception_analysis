#!/usr/bin/env python3
"""Bayesian latent class mixture models for identifying discrete subgroups.

Fits K-class mixtures (error-confidence, hq-error, hq-confidence) with WAIC
comparison and psychometric subscale analysis of class membership.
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
import pytensor.tensor as pt
from scipy import stats
from sklearn.linear_model import LogisticRegression

DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
FIGURE_BASE = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"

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

# Colors for latent classes
CLASS_COLORS = ["#4292c6", "#ef3b2c", "#fd8d3c", "#41ab5d"]  # Blue, Red, Orange, Green

# Subscale names (CRITICAL - use CAPS_Intensity, not CAPS_Intrusiveness)
SUBSCALES = [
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

# Valid conditions per model type
VALID_CONDITIONS = {
    "error-confidence": {"egress_magnitude", "temporal"},
    "hq-error": {"temporal", "overlap"},
    "hq-confidence": {"egress_magnitude"},
}

# Output filename prefixes per model type (to preserve existing file naming)
OUTPUT_PREFIX = {
    "error-confidence": "bayesian_latent_class",
    "hq-error": "bayesian_latent_class_hq_error",
    "hq-confidence": "bayesian_latent_class_hq_confidence",
}

# Figure filename prefixes per model type
FIGURE_PREFIX = {
    "error-confidence": "latent_class",
    "hq-error": "latent_class_hq_error",
    "hq-confidence": "latent_class_hq_confidence",
}

# Model type display labels
MODEL_LABELS = {
    "error-confidence": "Error-Confidence",
    "hq-error": "HQ->Error",
    "hq-confidence": "HQ->Confidence",
}


# CONDITION CONFIGURATIONS


def get_condition_configs():
    """
    Return configuration for all conditions with validity flags per model type.

    Each condition config includes:
    - Standard fields (name, subcondition, level_col, error_col, etc.)
    - valid_for: set of model types this condition supports
    """
    return {
        "egress_magnitude": {
            "name": "egress_magnitude",
            "subcondition": "egress",
            "level_col": "egress_magnitude",
            "error_col": "error_raw_directional",
            "create_level": lambda d: d.assign(egress_magnitude=d["egress"].abs()),
            "levels": [4.5, 7.5, 15.0],
            "level_labels": ["|4.5|", "|7.5|", "|15|"],
            "description": "Egress Magnitude (combined +/-)",
            "fig_subdir": "egress/bayesian_glmm/magnitude",
            "valid_for": {"error-confidence", "hq-confidence"},
        },
        "temporal": {
            "name": "temporal",
            "subcondition": "temporal",
            "level_col": "temporal",
            "error_col": "abs_error_raw_directional",
            "create_level": lambda d: d,
            "levels": [1, 2, 3, 4, 5],
            "level_labels": ["1 frame", "2 frames", "3 frames", "4 frames", "5 frames"],
            "description": "Temporal Delay (frames)",
            "fig_subdir": "temporal/bayesian_glmm",
            "valid_for": {"error-confidence", "hq-error"},
        },
        "overlap": {
            "name": "overlap",
            "subcondition": "overlap",
            "level_col": "overlap",
            "error_col": "abs_error_raw_directional",
            "create_level": lambda d: d,
            "levels": [0.75, 0.9, 1.1, 1.25],
            "level_labels": ["0.75", "0.90", "1.10", "1.25"],
            "description": "Overlap Ratio",
            "fig_subdir": "overlap/bayesian_glmm",
            "valid_for": {"hq-error"},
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


def prepare_participant_level_data(df, hq, config, model_type, hq_variant="HQ_composite"):
    """
    Prepare PARTICIPANT-LEVEL aggregated data for mixture model.

    Data prep varies by model type:
    - error-confidence: needs both error_z and conf_norm
    - hq-error: needs error_z only
    - hq-confidence: needs conf_norm only
    """
    hq_col = hq_variant

    # Merge HQ variant column if needed
    if hq_col not in df.columns:
        if hq_col not in hq.columns:
            raise ValueError(
                f"HQ variant '{hq_col}' not found in HQ scores CSV. "
                f"Available: {[c for c in hq.columns if c != 'participant']}"
            )
        df = df.merge(hq[["participant", hq_col]], on="participant", how="left")

    # Create normalized confidence if needed for this model type
    needs_confidence = model_type in ("error-confidence", "hq-confidence")
    if needs_confidence and "conf_norm" not in df.columns:
        df["conf_norm"] = df.groupby("participant", group_keys=False).apply(
            normalize_confidence
        )

    # Filter to subcondition
    data = df[df["subcondition"] == config["subcondition"]].copy()

    # Apply level creation transform if needed
    data = config["create_level"](data)

    # Get error column
    error_col = config["error_col"]

    # Remove rows with missing values (varies by what we need)
    required_cols = [hq_col, config["level_col"]]
    if model_type in ("error-confidence", "hq-error"):
        required_cols.append(error_col)
    if needs_confidence:
        required_cols.append("conf_norm")
    data = data.dropna(subset=required_cols)

    # Create level index
    levels = config["levels"]
    level_map = {level: i for i, level in enumerate(levels)}
    data["level_idx"] = data[config["level_col"]].map(level_map)

    # Drop any rows where level mapping failed
    data = data.dropna(subset=["level_idx"])
    data["level_idx"] = data["level_idx"].astype(int)

    # Copy error to standard column name and z-score within level
    if model_type in ("error-confidence", "hq-error"):
        data["error_raw"] = data[error_col]
        data["error_z"] = data.groupby("level_idx")["error_raw"].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
        )

    # Aggregate to participant level
    agg_dict = {hq_col: "first"}
    if model_type in ("error-confidence", "hq-error"):
        agg_dict["error_z"] = "mean"
    if needs_confidence:
        agg_dict["conf_norm"] = "mean"

    participant_data = data.groupby("participant").agg(agg_dict).reset_index()

    # Z-score HQ
    participant_data["HQ_z"] = (
        participant_data[hq_col] - participant_data[hq_col].mean()
    ) / participant_data[hq_col].std()

    # Log correlation with HQ_composite if using a variant
    if hq_col != "HQ_composite" and "HQ_composite" in participant_data.columns:
        r = participant_data[hq_col].corr(participant_data["HQ_composite"])
        log.info("Correlation %s vs HQ_composite: r=%.3f", hq_col, r)

    # Alias variant to HQ_composite so downstream references work unchanged
    if hq_col != "HQ_composite":
        participant_data["HQ_composite"] = participant_data[hq_col]

    # Create participant index
    participant_data["participant_idx"] = range(len(participant_data))

    return participant_data, data


# BAYESIAN MIXTURE MODELS (per model type)


def build_error_confidence_model(participant_data, n_classes, simple=False):
    """
    Build PyMC mixture model for error-confidence relationship.

    Model:
        conf_i | z_i=k ~ Normal(alpha_k + beta_error_k * error_z_i + beta_hq_k * HQ_z_i, sigma)

    Parameters
    ----------
    participant_data : DataFrame
        Participant-level aggregated data
    n_classes : int
        Number of latent classes
    simple : bool
        If True, use simpler model (error slope only, no HQ)
    """
    n_obs = len(participant_data)
    error_z = participant_data["error_z"].values
    hq_z = participant_data["HQ_z"].values
    conf = participant_data["conf_norm"].values

    coords = {"class": range(n_classes), "obs": range(n_obs)}

    with pm.Model(coords=coords) as model:
        # === DATA ===
        error_z_data = pm.Data("error_z", error_z, dims="obs")
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # === MIXING WEIGHTS ===
        w = pm.Dirichlet("w", a=np.ones(n_classes))

        # === CLASS-SPECIFIC PARAMETERS ===
        # Intercepts - ordered via cumulative sum of positive increments
        if n_classes == 2:
            alpha_base = pm.Normal("alpha_base", mu=0.4, sigma=0.15)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.15)
            alpha = pm.Deterministic(
                "alpha", pt.stack([alpha_base, alpha_base + alpha_inc])
            )
        elif n_classes == 3:
            alpha_base = pm.Normal("alpha_base", mu=0.35, sigma=0.15)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.15, shape=2)
            alpha = pm.Deterministic(
                "alpha",
                pt.stack(
                    [
                        alpha_base,
                        alpha_base + alpha_inc[0],
                        alpha_base + alpha_inc[0] + alpha_inc[1],
                    ]
                ),
            )
        else:  # n_classes == 4
            alpha_base = pm.Normal("alpha_base", mu=0.3, sigma=0.15)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.12, shape=3)
            alpha = pm.Deterministic(
                "alpha",
                pt.stack(
                    [
                        alpha_base,
                        alpha_base + alpha_inc[0],
                        alpha_base + alpha_inc[0] + alpha_inc[1],
                        alpha_base + alpha_inc[0] + alpha_inc[1] + alpha_inc[2],
                    ]
                ),
            )

        # Error slopes (class-specific metacognition)
        beta_error = pm.Normal("beta_error", mu=0, sigma=0.15, dims="class")

        # HQ slopes (class-specific HQ effect) - skip in simple mode
        if not simple:
            beta_hq = pm.Normal("beta_hq", mu=0, sigma=0.1, dims="class")
        else:
            beta_hq = None

        # Shared sigma across classes for identifiability
        sigma = pm.HalfNormal("sigma", sigma=0.15)

        # === COMPUTE MIXTURE COMPONENTS ===
        mu_components = []
        for k in range(n_classes):
            if simple or beta_hq is None:
                mu_k = alpha[k] + beta_error[k] * error_z_data
            else:
                mu_k = alpha[k] + beta_error[k] * error_z_data + beta_hq[k] * hq_z_data
            mu_components.append(mu_k)

        mu_stacked = pt.stack(mu_components, axis=1)

        # === LIKELIHOOD ===
        y = pm.NormalMixture("y", w=w, mu=mu_stacked, sigma=sigma, observed=conf)

    return model


def build_hq_error_model(participant_data, n_classes):
    """
    Build PyMC mixture model for HQ->Error relationship.

    Model:
        error_i | z_i=k ~ Normal(alpha_k + beta_hq_k * HQ_z_i, sigma)
    """
    n_obs = len(participant_data)
    hq_z = participant_data["HQ_z"].values
    error = participant_data["error_z"].values

    coords = {"class": range(n_classes), "obs": range(n_obs)}

    with pm.Model(coords=coords) as model:
        # === DATA ===
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # === MIXING WEIGHTS ===
        w = pm.Dirichlet("w", a=np.ones(n_classes))

        # === CLASS-SPECIFIC PARAMETERS ===
        # Error is z-scored, so intercepts centered ~0
        if n_classes == 2:
            alpha_base = pm.Normal("alpha_base", mu=-0.1, sigma=0.3)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.3)
            alpha = pm.Deterministic(
                "alpha", pt.stack([alpha_base, alpha_base + alpha_inc])
            )
        elif n_classes == 3:
            alpha_base = pm.Normal("alpha_base", mu=-0.2, sigma=0.3)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.2, shape=2)
            alpha = pm.Deterministic(
                "alpha",
                pt.stack(
                    [
                        alpha_base,
                        alpha_base + alpha_inc[0],
                        alpha_base + alpha_inc[0] + alpha_inc[1],
                    ]
                ),
            )
        else:  # n_classes == 4
            alpha_base = pm.Normal("alpha_base", mu=-0.3, sigma=0.3)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.2, shape=3)
            alpha = pm.Deterministic(
                "alpha",
                pt.stack(
                    [
                        alpha_base,
                        alpha_base + alpha_inc[0],
                        alpha_base + alpha_inc[0] + alpha_inc[1],
                        alpha_base + alpha_inc[0] + alpha_inc[1] + alpha_inc[2],
                    ]
                ),
            )

        # HQ slopes (class-specific HQ-to-error effect - THE KEY PARAMETER)
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=0.3, dims="class")

        # Shared sigma across classes for identifiability
        sigma = pm.HalfNormal("sigma", sigma=0.3)

        # === COMPUTE MIXTURE COMPONENTS ===
        mu_components = []
        for k in range(n_classes):
            mu_k = alpha[k] + beta_hq[k] * hq_z_data
            mu_components.append(mu_k)

        mu_stacked = pt.stack(mu_components, axis=1)

        # === LIKELIHOOD ===
        y = pm.NormalMixture("y", w=w, mu=mu_stacked, sigma=sigma, observed=error)

    return model


def build_hq_confidence_model(participant_data, n_classes):
    """
    Build PyMC mixture model for HQ->Confidence relationship.

    Model:
        conf_i | z_i=k ~ Normal(alpha_k + beta_hq_k * HQ_z_i, sigma)
    """
    n_obs = len(participant_data)
    hq_z = participant_data["HQ_z"].values
    conf = participant_data["conf_norm"].values

    coords = {"class": range(n_classes), "obs": range(n_obs)}

    with pm.Model(coords=coords) as model:
        # === DATA ===
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        # === MIXING WEIGHTS ===
        w = pm.Dirichlet("w", a=np.ones(n_classes))

        # === CLASS-SPECIFIC PARAMETERS ===
        # Confidence is normalized to [0,1], so intercepts centered ~0.5
        if n_classes == 2:
            alpha_base = pm.Normal("alpha_base", mu=0.4, sigma=0.15)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.15)
            alpha = pm.Deterministic(
                "alpha", pt.stack([alpha_base, alpha_base + alpha_inc])
            )
        elif n_classes == 3:
            alpha_base = pm.Normal("alpha_base", mu=0.35, sigma=0.15)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.15, shape=2)
            alpha = pm.Deterministic(
                "alpha",
                pt.stack(
                    [
                        alpha_base,
                        alpha_base + alpha_inc[0],
                        alpha_base + alpha_inc[0] + alpha_inc[1],
                    ]
                ),
            )
        else:  # n_classes == 4
            alpha_base = pm.Normal("alpha_base", mu=0.3, sigma=0.15)
            alpha_inc = pm.HalfNormal("alpha_inc", sigma=0.12, shape=3)
            alpha = pm.Deterministic(
                "alpha",
                pt.stack(
                    [
                        alpha_base,
                        alpha_base + alpha_inc[0],
                        alpha_base + alpha_inc[0] + alpha_inc[1],
                        alpha_base + alpha_inc[0] + alpha_inc[1] + alpha_inc[2],
                    ]
                ),
            )

        # HQ slopes (class-specific HQ-to-confidence effect - THE KEY PARAMETER)
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=0.1, dims="class")

        # Shared sigma across classes for identifiability
        sigma = pm.HalfNormal("sigma", sigma=0.15)

        # === COMPUTE MIXTURE COMPONENTS ===
        mu_components = []
        for k in range(n_classes):
            mu_k = alpha[k] + beta_hq[k] * hq_z_data
            mu_components.append(mu_k)

        mu_stacked = pt.stack(mu_components, axis=1)

        # === LIKELIHOOD ===
        y = pm.NormalMixture("y", w=w, mu=mu_stacked, sigma=sigma, observed=conf)

    return model


def build_mixture_model(model_type, participant_data, n_classes, simple=False):
    """
    Dispatcher that calls the appropriate model builder based on model_type.

    Parameters
    ----------
    model_type : str
        One of 'error-confidence', 'hq-error', 'hq-confidence'
    participant_data : DataFrame
        Participant-level aggregated data
    n_classes : int
        Number of latent classes
    simple : bool
        If True and model_type='error-confidence', omit HQ predictor
    """
    if model_type == "error-confidence":
        return build_error_confidence_model(participant_data, n_classes, simple=simple)
    elif model_type == "hq-error":
        return build_hq_error_model(participant_data, n_classes)
    elif model_type == "hq-confidence":
        return build_hq_confidence_model(participant_data, n_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def sample_model(model, draws=2000, tune=1500, chains=4, target_accept=0.99):
    """Sample from the posterior distribution with mixture-specific settings."""
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
            progressbar=True,
            random_seed=42,
            idata_kwargs={"log_likelihood": True},
            nuts_sampler="numpyro",
        )
    return trace


# DIAGNOSTICS


def run_diagnostics(trace):
    """Run MCMC diagnostics with relaxed thresholds for mixture models."""
    diagnostics = {}

    # R-hat (relaxed to 1.1 for mixture models)
    rhat = az.rhat(trace)
    max_rhat = max(rhat.max().values())
    diagnostics["max_rhat"] = float(max_rhat)
    diagnostics["rhat_pass"] = max_rhat < 1.1

    # ESS bulk (relaxed to 200 for mixture models)
    ess_bulk = az.ess(trace, method="bulk")
    min_ess_bulk = min(ess_bulk.min().values())
    diagnostics["min_ess_bulk"] = float(min_ess_bulk)
    diagnostics["ess_bulk_pass"] = min_ess_bulk > 200

    # ESS tail
    ess_tail = az.ess(trace, method="tail")
    min_ess_tail = min(ess_tail.min().values())
    diagnostics["min_ess_tail"] = float(min_ess_tail)
    diagnostics["ess_tail_pass"] = min_ess_tail > 200

    # Divergences (allow up to 50 for mixture models)
    n_divergences = trace.sample_stats["diverging"].sum().values
    diagnostics["n_divergences"] = int(n_divergences)
    diagnostics["divergences_pass"] = n_divergences <= 50

    passed = all(
        [
            diagnostics["rhat_pass"],
            diagnostics["ess_bulk_pass"],
            diagnostics["ess_tail_pass"],
            diagnostics["divergences_pass"],
        ]
    )

    return diagnostics, passed


def print_diagnostics(diagnostics, passed, k):
    """Print diagnostic results for a K-class model."""
    status = "PASS" if passed else "ISSUES DETECTED"
    log.info("[K=%s] MCMC Diagnostics: %s", k, status)

    metrics = [
        ("R-hat (max)", "max_rhat", "< 1.1", "rhat_pass"),
        ("ESS bulk (min)", "min_ess_bulk", "> 200", "ess_bulk_pass"),
        ("ESS tail (min)", "min_ess_tail", "> 200", "ess_tail_pass"),
        ("Divergences", "n_divergences", "<= 50", "divergences_pass"),
    ]

    for label, key, target, pass_key in metrics:
        value = diagnostics[key]
        passed_metric = diagnostics[pass_key]
        status_str = "PASS" if passed_metric else "FAIL"
        log.info(f"{label:<20}: {value:>8.2f}  (target: {target})  [{status_str}]")


# POSTERIOR EXTRACTION


def extract_class_posterior(trace, n_classes, model_type):
    """
    Extract class-specific parameter posteriors.

    Returns dict with keys depending on model_type:
    - error-confidence: w, alpha, beta_error, beta_hq, sigma
    - hq-error: w, alpha, beta_hq, sigma
    - hq-confidence: w, alpha, beta_hq, sigma
    """
    posterior = trace.posterior

    results = {"w": {}, "alpha": {}, "sigma": {}}

    # Add model-type-specific keys
    if model_type == "error-confidence":
        results["beta_error"] = {}
        results["beta_hq"] = {}
    else:
        results["beta_hq"] = {}

    # Mixing weights
    w_samples = posterior["w"].values.reshape(-1, n_classes)
    for k in range(n_classes):
        results["w"][k] = {
            "mean": np.mean(w_samples[:, k]),
            "std": np.std(w_samples[:, k]),
            "ci_2.5": np.percentile(w_samples[:, k], 2.5),
            "ci_97.5": np.percentile(w_samples[:, k], 97.5),
            "samples": w_samples[:, k],
        }

    # Intercepts
    alpha_samples = posterior["alpha"].values.reshape(-1, n_classes)
    for k in range(n_classes):
        results["alpha"][k] = {
            "mean": np.mean(alpha_samples[:, k]),
            "std": np.std(alpha_samples[:, k]),
            "ci_2.5": np.percentile(alpha_samples[:, k], 2.5),
            "ci_97.5": np.percentile(alpha_samples[:, k], 97.5),
            "samples": alpha_samples[:, k],
        }

    # Error slopes (error-confidence model only)
    if model_type == "error-confidence":
        beta_error_samples = posterior["beta_error"].values.reshape(-1, n_classes)
        for k in range(n_classes):
            samples = beta_error_samples[:, k]
            results["beta_error"][k] = {
                "mean": np.mean(samples),
                "std": np.std(samples),
                "ci_2.5": np.percentile(samples, 2.5),
                "ci_97.5": np.percentile(samples, 97.5),
                "prob_negative": np.mean(samples < 0),
                "prob_positive": np.mean(samples > 0),
                "samples": samples,
            }

    # HQ slopes
    if "beta_hq" in posterior:
        beta_hq_samples = posterior["beta_hq"].values.reshape(-1, n_classes)
        for k in range(n_classes):
            samples = beta_hq_samples[:, k]
            results["beta_hq"][k] = {
                "mean": np.mean(samples),
                "std": np.std(samples),
                "ci_2.5": np.percentile(samples, 2.5),
                "ci_97.5": np.percentile(samples, 97.5),
                "prob_positive": np.mean(samples > 0),
                "prob_negative": np.mean(samples < 0),
                "samples": samples,
            }
    else:
        # Simple mode (error-confidence without HQ) - fill with zeros
        for k in range(n_classes):
            results["beta_hq"][k] = {
                "mean": 0,
                "std": 0,
                "ci_2.5": 0,
                "ci_97.5": 0,
                "prob_positive": 0.5,
                "prob_negative": 0.5,
                "samples": np.zeros(1),
            }

    # Sigma (shared, not class-specific)
    sigma_samples = posterior["sigma"].values.flatten()
    sigma_stats = {
        "mean": np.mean(sigma_samples),
        "std": np.std(sigma_samples),
        "ci_2.5": np.percentile(sigma_samples, 2.5),
        "ci_97.5": np.percentile(sigma_samples, 97.5),
        "samples": sigma_samples,
    }
    # Copy to each class for compatibility
    for k in range(n_classes):
        results["sigma"][k] = sigma_stats.copy()

    return results


def compute_class_membership(participant_data, trace, n_classes, model_type):
    """
    Compute posterior class membership probabilities for each participant.

    Uses MAP estimate from mixture model to assign soft class probabilities.
    """
    posterior = trace.posterior

    # Get posterior means
    w = posterior["w"].values.mean(axis=(0, 1))
    alpha = posterior["alpha"].values.mean(axis=(0, 1))

    # HQ slope always present
    beta_hq = posterior["beta_hq"].values.mean(axis=(0, 1))

    # Error slope only for error-confidence model
    if model_type == "error-confidence" and "beta_error" in posterior:
        beta_error = posterior["beta_error"].values.mean(axis=(0, 1))
    else:
        beta_error = np.zeros(n_classes)

    # Sigma is shared (scalar)
    sigma = float(posterior["sigma"].values.mean())

    # Compute log-likelihood for each participant under each class
    n_obs = len(participant_data)
    log_probs = np.zeros((n_obs, n_classes))

    for i in range(n_obs):
        hq_z_i = participant_data.iloc[i]["HQ_z"]

        # Get observed value depending on model type
        if model_type == "error-confidence":
            error_z_i = participant_data.iloc[i]["error_z"]
            obs_i = participant_data.iloc[i]["conf_norm"]
        elif model_type == "hq-error":
            error_z_i = 0  # not used
            obs_i = participant_data.iloc[i]["error_z"]
        else:  # hq-confidence
            error_z_i = 0  # not used
            obs_i = participant_data.iloc[i]["conf_norm"]

        for k in range(n_classes):
            if model_type == "error-confidence":
                mu_k = alpha[k] + beta_error[k] * error_z_i + beta_hq[k] * hq_z_i
            else:
                mu_k = alpha[k] + beta_hq[k] * hq_z_i
            log_lik = stats.norm.logpdf(obs_i, loc=mu_k, scale=sigma)
            log_probs[i, k] = np.log(w[k]) + log_lik

    # Normalize to get posterior probabilities
    log_probs_max = log_probs.max(axis=1, keepdims=True)
    probs = np.exp(log_probs - log_probs_max)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Add to dataframe
    membership_df = participant_data.copy()
    for k in range(n_classes):
        membership_df[f"prob_class_{k}"] = probs[:, k]

    # Most likely class
    membership_df["assigned_class"] = probs.argmax(axis=1)

    return membership_df


# SUBSCALE ANALYSIS


def analyze_subscale_predictors(
    membership_df, hq_df, condition, best_k, model_type, output_dir, fig_dir
):
    """
    Analyze which subscales predict class membership.

    For K classes, compute:
    1. Cohen's d effect sizes for each subscale between classes
    2. Multinomial logistic regression coefficients
    3. Subscale profile visualization
    """
    log.info("SUBSCALE-LEVEL CLASS MEMBERSHIP ANALYSIS")

    model_label = MODEL_LABELS[model_type]
    prefix = OUTPUT_PREFIX[model_type]
    fig_prefix = FIGURE_PREFIX[model_type]

    # Merge membership with subscale data
    merged = membership_df.merge(
        hq_df[["participant"] + SUBSCALES], on="participant", how="left"
    )

    # Check for missing subscales
    missing = [s for s in SUBSCALES if s not in merged.columns]
    if missing:
        log.warning(f"Missing subscales: {missing}")
        available_subscales = [s for s in SUBSCALES if s in merged.columns]
    else:
        available_subscales = SUBSCALES

    if len(available_subscales) < 4:
        log.info("Insufficient subscales for analysis. Skipping.")
        return None, None, None

    # Z-score all subscales
    for sub in available_subscales:
        merged[f"{sub}_z"] = (merged[sub] - merged[sub].mean()) / merged[sub].std()

    # === 1. Effect sizes (Cohen's d) for K=2 case ===
    effect_sizes = None
    d_values = {}
    if best_k == 2:
        for sub in available_subscales:
            class_0 = merged[merged["assigned_class"] == 0][sub].dropna()
            class_1 = merged[merged["assigned_class"] == 1][sub].dropna()

            if len(class_0) > 1 and len(class_1) > 1:
                mean_diff = class_1.mean() - class_0.mean()
                pooled_std = np.sqrt((class_0.std() ** 2 + class_1.std() ** 2) / 2)
                d_values[sub] = mean_diff / pooled_std if pooled_std > 0 else 0
            else:
                d_values[sub] = 0

        effect_sizes = pd.DataFrame(
            {
                "subscale": available_subscales,
                "cohens_d": [d_values[s] for s in available_subscales],
            }
        )
        effect_sizes = effect_sizes.sort_values("cohens_d", key=abs, ascending=False)

        log.info("Effect sizes (Cohen's d) between Class 0 and Class 1:")
        log.info(f"{'Subscale':<30} {'Cohen d':>10}")
        for _, row in effect_sizes.iterrows():
            d_str = f"{row['cohens_d']:+.3f}"
            marker = "*" if abs(row["cohens_d"]) >= 0.5 else ""
            log.info(f"{row['subscale']:<30} {d_str:>10} {marker}")

        # Save effect sizes
        effect_sizes["condition"] = condition
        effect_sizes.to_csv(
            output_dir / f"{prefix}_subscale_effects_{condition}.csv", index=False
        )

    # === 2. Subscale means per class ===
    class_means = merged.groupby("assigned_class")[available_subscales].mean()
    class_stds = merged.groupby("assigned_class")[available_subscales].std()
    class_counts = merged.groupby("assigned_class").size()

    log.info(f"Class sizes: {dict(class_counts)}")
    log.info("Subscale means by class (z-scored for display):")

    # Z-score the class means for display
    class_means_z = class_means.copy()
    for sub in available_subscales:
        overall_mean = merged[sub].mean()
        overall_std = merged[sub].std()
        class_means_z[sub] = (class_means[sub] - overall_mean) / overall_std

    # Save subscale means
    class_means_out = class_means.reset_index()
    class_means_out["condition"] = condition
    class_means_out.to_csv(
        output_dir / f"{prefix}_subscale_means_{condition}.csv", index=False
    )

    # === 3. Multinomial logistic regression ===
    coef_df = None
    if best_k >= 2 and len(class_counts) >= 2:
        X = merged[[f"{sub}_z" for sub in available_subscales]].values
        y = merged["assigned_class"].values

        # Remove NaN rows
        valid_mask = ~np.isnan(X).any(axis=1)
        X = X[valid_mask]
        y = y[valid_mask]

        if len(np.unique(y)) >= 2 and len(X) > 20:
            try:
                clf = LogisticRegression(
                    multi_class="multinomial", solver="lbfgs", max_iter=1000, C=1.0
                )
                clf.fit(X, y)

                coef_df = pd.DataFrame(
                    clf.coef_,
                    columns=available_subscales,
                    index=[f"class_{k}" for k in range(best_k)],
                )
                coef_df["condition"] = condition
                coef_df.to_csv(
                    output_dir / f"{prefix}_subscale_predictors_{condition}.csv"
                )

                log.info("Multinomial logistic regression coefficients:")
                log.info(coef_df.drop(columns=["condition"]).round(3).to_string())
            except Exception as e:
                log.info("Multinomial regression failed: %s", e)

    # === 4. Create subscale profile figure ===
    create_subscale_profile_figure(
        merged, available_subscales, best_k, condition, model_type, fig_dir
    )

    # === 5. Create effect sizes figure (if K=2, error-confidence only) ===
    if effect_sizes is not None and model_type == "error-confidence":
        create_subscale_effects_figure(effect_sizes, condition, fig_dir)

    # === 6. Compare HQ composite vs subscale-level ===
    log.info("HQ COMPOSITE vs SUBSCALE-LEVEL COMPARISON")

    if best_k == 2:
        hq_d = compute_cohens_d(
            merged[merged["assigned_class"] == 0]["HQ_composite"],
            merged[merged["assigned_class"] == 1]["HQ_composite"],
        )
        log.info(f"HQ composite effect size: d = {hq_d:+.3f}")

        if effect_sizes is not None:
            top_3 = effect_sizes.head(3)["subscale"].tolist()
            top_3_d = [d_values[s] for s in top_3]
            log.info(
                f"Top 3 subscales: {', '.join([f'{s} (d={d:+.2f})' for s, d in zip(top_3, top_3_d)])}"
            )

            if max(abs(d) for d in d_values.values()) > abs(hq_d) * 1.2:
                log.info(
                    "-> Subscale-level analysis reveals stronger differentiation than HQ composite"
                )
            else:
                log.info("-> HQ composite captures class differentiation adequately")

    return effect_sizes, class_means_out, coef_df


def compute_cohens_d(group1, group2):
    """Compute Cohen's d effect size."""
    g1 = group1.dropna()
    g2 = group2.dropna()
    if len(g1) < 2 or len(g2) < 2:
        return 0
    mean_diff = g2.mean() - g1.mean()
    pooled_std = np.sqrt((g1.std() ** 2 + g2.std() ** 2) / 2)
    return mean_diff / pooled_std if pooled_std > 0 else 0


def create_subscale_profile_figure(
    merged, subscales, best_k, condition, model_type, fig_dir
):
    """Create bar chart showing subscale profile per class + HQ distribution."""
    model_label = MODEL_LABELS[model_type]
    fig_prefix = FIGURE_PREFIX[model_type]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: Bar chart of z-scored means per class
    ax = axes[0]
    n_subs = len(subscales)
    x = np.arange(n_subs)
    width = 0.8 / best_k

    # Compute z-scored means
    for k in range(best_k):
        class_data = merged[merged["assigned_class"] == k]
        means_z = []
        for sub in subscales:
            overall_mean = merged[sub].mean()
            overall_std = merged[sub].std()
            class_mean = class_data[sub].mean()
            means_z.append(
                (class_mean - overall_mean) / overall_std if overall_std > 0 else 0
            )

        offset = (k - (best_k - 1) / 2) * width
        ax.bar(
            x + offset,
            means_z,
            width,
            label=f"Class {k} (n={len(class_data)})",
            color=CLASS_COLORS[k],
            alpha=0.8,
            edgecolor="black",
        )

    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [s.replace("_", "\n") for s in subscales], rotation=45, ha="right", fontsize=8
    )
    ax.set_ylabel("Z-scored subscale mean")
    ax.set_title(f"Subscale Profiles by Class\n{condition} ({model_label})")
    ax.legend(loc="upper right")

    # Right panel: HQ distribution by class
    ax = axes[1]
    for k in range(best_k):
        class_data = merged[merged["assigned_class"] == k]["HQ_composite"].dropna()
        ax.hist(
            class_data,
            bins=20,
            alpha=0.5,
            color=CLASS_COLORS[k],
            label=f"Class {k} (n={len(class_data)})",
            density=True,
        )

    ax.set_xlabel("HQ Composite")
    ax.set_ylabel("Density")
    ax.set_title("HQ Distribution by Class")
    ax.legend(loc="upper right")

    plt.tight_layout()
    output_path = fig_dir / f"{fig_prefix}_subscale_profile.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_subscale_effects_figure(effect_sizes, condition, fig_dir):
    """Create horizontal bar plot of effect sizes (error-confidence model only)."""
    fig, ax = plt.subplots(figsize=(10, 8))

    effect_sizes_sorted = effect_sizes.sort_values("cohens_d", key=abs, ascending=True)

    y = np.arange(len(effect_sizes_sorted))
    colors = [
        "#ef3b2c" if d > 0 else "#4292c6" for d in effect_sizes_sorted["cohens_d"]
    ]

    ax.barh(
        y, effect_sizes_sorted["cohens_d"], color=colors, alpha=0.8, edgecolor="black"
    )
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7)
    ax.axvline(x=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(x=-0.5, color="gray", linestyle=":", alpha=0.5)

    ax.set_yticks(y)
    ax.set_yticklabels(effect_sizes_sorted["subscale"])
    ax.set_xlabel("Cohen's d (Class 1 - Class 0)")
    ax.set_title(
        f"Subscale Effect Sizes Between Classes\n{condition}\n(dashed = medium effect |d|=0.5)"
    )

    plt.tight_layout()
    output_path = fig_dir / "latent_class_subscale_effects.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# FIGURES (model-type-specific scatter plots)


def create_model_comparison_figure(waic_results, config, model_type, output_path):
    """Create WAIC comparison bar plot for K=2,3,4."""
    model_label = MODEL_LABELS[model_type]

    fig, ax = plt.subplots(figsize=(8, 5))

    k_values = [r["k"] for r in waic_results]
    waic_values = [r["waic"] for r in waic_results]
    se_values = [r["waic_se"] for r in waic_results]

    x = np.arange(len(k_values))
    bars = ax.bar(
        x,
        waic_values,
        yerr=se_values,
        capsize=5,
        color="#4292c6",
        alpha=0.8,
        edgecolor="black",
    )

    # Highlight best (lowest WAIC)
    best_idx = np.argmin(waic_values)
    bars[best_idx].set_color("#ef3b2c")

    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in k_values])
    ax.set_xlabel("Number of Classes")
    ax.set_ylabel("WAIC (lower is better)")
    ax.set_title(
        f"Model Comparison ({model_label}): {config['description']}\n(Best: K={k_values[best_idx]})"
    )

    # Add value annotations
    for i, (w, se) in enumerate(zip(waic_values, se_values)):
        ax.text(i, w + se + 0.5, f"{w:.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_error_confidence_scatter(
    participant_data, membership_df, class_results, config, output_path
):
    """Create error vs confidence scatter colored by class (error-confidence model)."""
    fig, ax = plt.subplots(figsize=(10, 8))

    n_classes = max(membership_df["assigned_class"]) + 1

    for k in range(n_classes):
        class_mask = membership_df["assigned_class"] == k
        class_data = membership_df[class_mask]

        ax.scatter(
            class_data["error_z"],
            class_data["conf_norm"],
            c=CLASS_COLORS[k],
            alpha=0.6,
            s=50,
            label=f"Class {k} (n={len(class_data)})",
            edgecolors="white",
            linewidths=0.5,
        )

        # Add regression line for this class
        beta_error = class_results["beta_error"][k]["mean"]
        beta_hq = class_results["beta_hq"][k]["mean"]
        alpha_val = class_results["alpha"][k]["mean"]

        x_range = np.linspace(
            class_data["error_z"].min(), class_data["error_z"].max(), 100
        )
        # At average HQ (HQ_z = 0)
        y_pred = alpha_val + beta_error * x_range
        ax.plot(
            x_range,
            y_pred,
            color=CLASS_COLORS[k],
            linewidth=2.5,
            linestyle="-",
            label=f"Class {k}: b_error={beta_error:+.3f}",
        )

    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.4)
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4)

    ax.set_xlabel("Mean Error (z-scored)", fontsize=11)
    ax.set_ylabel("Mean Confidence (normalized)", fontsize=11)
    ax.set_title(
        f"Latent Classes: {config['description']}\n"
        f"Error-Confidence Relationship by Class",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_hq_error_scatter(
    participant_data, membership_df, class_results, config, output_path
):
    """Create HQ vs error scatter colored by class (hq-error model)."""
    fig, ax = plt.subplots(figsize=(10, 8))

    n_classes = max(membership_df["assigned_class"]) + 1

    for k in range(n_classes):
        class_mask = membership_df["assigned_class"] == k
        class_data = membership_df[class_mask]

        ax.scatter(
            class_data["HQ_z"],
            class_data["error_z"],
            c=CLASS_COLORS[k],
            alpha=0.6,
            s=50,
            label=f"Class {k} (n={len(class_data)})",
            edgecolors="white",
            linewidths=0.5,
        )

        # Add regression line for this class
        beta_hq = class_results["beta_hq"][k]["mean"]
        alpha_val = class_results["alpha"][k]["mean"]

        x_range = np.linspace(
            membership_df["HQ_z"].min(), membership_df["HQ_z"].max(), 100
        )
        y_pred = alpha_val + beta_hq * x_range
        ax.plot(
            x_range,
            y_pred,
            color=CLASS_COLORS[k],
            linewidth=2.5,
            linestyle="-",
            label=f"Class {k}: b_hq={beta_hq:+.3f}",
        )

    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.4)
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4)

    ax.set_xlabel("HQ Composite (z-scored)", fontsize=11)
    ax.set_ylabel("Mean Error (z-scored)", fontsize=11)
    ax.set_title(
        f"Latent Classes: {config['description']}\nHQ-to-Error Relationship by Class",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_hq_confidence_scatter(
    participant_data, membership_df, class_results, config, output_path
):
    """Create HQ vs confidence scatter colored by class (hq-confidence model)."""
    fig, ax = plt.subplots(figsize=(10, 8))

    n_classes = max(membership_df["assigned_class"]) + 1

    for k in range(n_classes):
        class_mask = membership_df["assigned_class"] == k
        class_data = membership_df[class_mask]

        ax.scatter(
            class_data["HQ_z"],
            class_data["conf_norm"],
            c=CLASS_COLORS[k],
            alpha=0.6,
            s=50,
            label=f"Class {k} (n={len(class_data)})",
            edgecolors="white",
            linewidths=0.5,
        )

        # Add regression line for this class
        beta_hq = class_results["beta_hq"][k]["mean"]
        alpha_val = class_results["alpha"][k]["mean"]

        x_range = np.linspace(
            membership_df["HQ_z"].min(), membership_df["HQ_z"].max(), 100
        )
        y_pred = alpha_val + beta_hq * x_range
        ax.plot(
            x_range,
            y_pred,
            color=CLASS_COLORS[k],
            linewidth=2.5,
            linestyle="-",
            label=f"Class {k}: b_hq={beta_hq:+.3f}",
        )

    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.4)
    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4)

    ax.set_xlabel("HQ Composite (z-scored)", fontsize=11)
    ax.set_ylabel("Mean Confidence (normalized)", fontsize=11)
    ax.set_title(
        f"Latent Classes: {config['description']}\n"
        f"HQ-to-Confidence Relationship by Class",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_class_scatter_figure(
    participant_data, membership_df, class_results, config, model_type, output_path
):
    """Dispatcher for model-type-specific scatter plots."""
    if model_type == "error-confidence":
        create_error_confidence_scatter(
            participant_data, membership_df, class_results, config, output_path
        )
    elif model_type == "hq-error":
        create_hq_error_scatter(
            participant_data, membership_df, class_results, config, output_path
        )
    elif model_type == "hq-confidence":
        create_hq_confidence_scatter(
            participant_data, membership_df, class_results, config, output_path
        )


def create_hq_distribution_figure(membership_df, config, model_type, output_path):
    """Create HQ distribution per class (box + histogram)."""
    model_label = MODEL_LABELS[model_type]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    n_classes = max(membership_df["assigned_class"]) + 1

    # Left: Box plot
    ax = axes[0]
    data_by_class = [
        membership_df[membership_df["assigned_class"] == k]["HQ_composite"].dropna()
        for k in range(n_classes)
    ]
    bp = ax.boxplot(data_by_class, patch_artist=True)
    for patch, color in zip(bp["boxes"], CLASS_COLORS[:n_classes]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticklabels([f"Class {k}" for k in range(n_classes)])
    ax.set_ylabel("HQ Composite")
    ax.set_title("HQ Distribution by Class")

    # Right: Histogram overlay
    ax = axes[1]
    for k in range(n_classes):
        class_hq = membership_df[membership_df["assigned_class"] == k][
            "HQ_composite"
        ].dropna()
        ax.hist(
            class_hq,
            bins=15,
            alpha=0.5,
            color=CLASS_COLORS[k],
            label=f"Class {k} (n={len(class_hq)})",
            density=True,
        )

    ax.set_xlabel("HQ Composite")
    ax.set_ylabel("Density")
    ax.set_title("HQ Distribution Overlay")
    ax.legend()

    fig.suptitle(
        f"HQ by Latent Class ({model_label}): {config['description']}",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# OUTPUT FUNCTIONS


def save_model_comparison(waic_results, config, model_type, output_dir):
    """Save WAIC model comparison results."""
    prefix = OUTPUT_PREFIX[model_type]
    df = pd.DataFrame(waic_results)
    df["condition"] = config["name"]
    df.to_csv(
        output_dir / f"{prefix}_{config['name']}_model_comparison.csv", index=False
    )


def save_class_summary(
    class_results, best_k, diagnostics, config, model_type, output_dir
):
    """Save class-specific parameter summary."""
    prefix = OUTPUT_PREFIX[model_type]
    rows = []
    for k in range(best_k):
        row = {
            "condition": config["name"],
            "class": k,
            "weight_mean": class_results["w"][k]["mean"],
            "weight_ci_2.5": class_results["w"][k]["ci_2.5"],
            "weight_ci_97.5": class_results["w"][k]["ci_97.5"],
            "alpha_mean": class_results["alpha"][k]["mean"],
        }

        # Model-type-specific parameters
        if model_type == "error-confidence":
            row["beta_error_mean"] = class_results["beta_error"][k]["mean"]
            row["beta_error_ci_2.5"] = class_results["beta_error"][k]["ci_2.5"]
            row["beta_error_ci_97.5"] = class_results["beta_error"][k]["ci_97.5"]
            row["beta_error_prob_negative"] = class_results["beta_error"][k][
                "prob_negative"
            ]
            row["beta_hq_mean"] = class_results["beta_hq"][k]["mean"]
            row["beta_hq_ci_2.5"] = class_results["beta_hq"][k]["ci_2.5"]
            row["beta_hq_ci_97.5"] = class_results["beta_hq"][k]["ci_97.5"]
        else:
            row["beta_hq_mean"] = class_results["beta_hq"][k]["mean"]
            row["beta_hq_ci_2.5"] = class_results["beta_hq"][k]["ci_2.5"]
            row["beta_hq_ci_97.5"] = class_results["beta_hq"][k]["ci_97.5"]
            row["beta_hq_prob_positive"] = class_results["beta_hq"][k]["prob_positive"]

        row["sigma_mean"] = class_results["sigma"][k]["mean"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(
        output_dir / f"{prefix}_{config['name']}_K{best_k}_summary.csv", index=False
    )


def save_membership(membership_df, config, best_k, model_type, output_dir):
    """Save per-participant class membership."""
    prefix = OUTPUT_PREFIX[model_type]

    # Build column list based on model type
    if model_type == "error-confidence":
        cols = [
            "participant",
            "error_z",
            "conf_norm",
            "HQ_z",
            "HQ_composite",
            "assigned_class",
        ]
    elif model_type == "hq-error":
        cols = ["participant", "error_z", "HQ_z", "HQ_composite", "assigned_class"]
    else:  # hq-confidence
        cols = ["participant", "conf_norm", "HQ_z", "HQ_composite", "assigned_class"]

    cols += [f"prob_class_{k}" for k in range(best_k)]

    out_df = membership_df[cols].copy()
    out_df["condition"] = config["name"]
    out_df.to_csv(
        output_dir / f"{prefix}_{config['name']}_K{best_k}_membership.csv", index=False
    )


# MAIN ANALYSIS FUNCTION


def analyze_condition(
    df,
    hq,
    config,
    model_type,
    max_classes=4,
    draws=2000,
    tune=1500,
    chains=4,
    dry_run=False,
    hq_variant="HQ_composite",
):
    """
    Run latent class mixture model for a single condition.

    Fits K=2, K=3, K=4 models (up to max_classes) and selects best via WAIC.
    """
    model_label = MODEL_LABELS[model_type]
    prefix = OUTPUT_PREFIX[model_type]
    fig_prefix = FIGURE_PREFIX[model_type]
    cond_name = config["name"]

    log.info(
        f"CONDITION: {config['description']} - LATENT CLASS {model_label.upper()} MODEL"
    )

    # Prepare participant-level data
    log.info("Preparing participant-level data...")
    participant_data, trial_data = prepare_participant_level_data(
        df, hq, config, model_type, hq_variant=hq_variant,
    )
    n_participants = len(participant_data)

    log.info("Participants: %s", n_participants)

    # Print ranges depending on model type
    if model_type in ("error-confidence", "hq-error"):
        log.info(
            f"Mean error_z range: [{participant_data['error_z'].min():.2f}, {participant_data['error_z'].max():.2f}]"
        )
    if model_type in ("error-confidence", "hq-confidence"):
        log.info(
            f"Mean conf_norm range: [{participant_data['conf_norm'].min():.2f}, {participant_data['conf_norm'].max():.2f}]"
        )
    if model_type in ("hq-error", "hq-confidence"):
        log.info(
            f"HQ_z range: [{participant_data['HQ_z'].min():.2f}, {participant_data['HQ_z'].max():.2f}]"
        )

    if n_participants < 50:
        log.info("Skipping: insufficient participants for mixture model")
        return None

    if dry_run:
        log.info("[DRY RUN] Would fit K=2 to K=%s mixture models", max_classes)
        log.info("[DRY RUN] Would compute WAIC for model comparison")
        log.info("[DRY RUN] Would extract class membership and subscale analysis")
        if model_type == "error-confidence":
            log.info("[DRY RUN] Outcome: mean conf_norm, Predictors: error_z + HQ_z")
            log.info(
                "[DRY RUN] Key parameter: beta_error_k (class-specific error-confidence slope)"
            )
        elif model_type == "hq-error":
            log.info("[DRY RUN] Outcome: mean error_z (NOT confidence)")
            log.info(
                "[DRY RUN] Key parameter: beta_hq_k (class-specific HQ-to-error slope)"
            )
        else:
            log.info("[DRY RUN] Outcome: mean conf_norm (NOT error)")
            log.info(
                "[DRY RUN] Key parameter: beta_hq_k (class-specific HQ-to-confidence slope)"
            )
        return {"dry_run": True, "config": config, "n_participants": n_participants}

    # Fit K=2, K=3, K=4 models
    waic_results = []
    fitted_models = {}

    for k in range(2, max_classes + 1):
        log.info(f"{'=' * 60}")
        log.info("Fitting K=%s mixture model...", k)

        try:
            model = build_mixture_model(model_type, participant_data, k)
            trace = sample_model(model, draws=draws, tune=tune, chains=chains)

            # Diagnostics
            diagnostics, passed = run_diagnostics(trace)
            print_diagnostics(diagnostics, passed, k)

            # If failed, try with more tuning (attempt 2)
            if not passed:
                log.info("Convergence issues for K=%s. Retrying with more tuning...", k)
                trace = sample_model(model, draws=1000, tune=2500, chains=chains)
                diagnostics, passed = run_diagnostics(trace)
                print_diagnostics(diagnostics, passed, k)

                if not passed:
                    log.info(
                        "K=%s model failed to converge after 2 attempts. Skipping.", k
                    )
                    continue

            # Compute WAIC
            waic = az.waic(trace)
            waic_results.append(
                {
                    "k": k,
                    "waic": float(-2 * waic.elpd_waic),
                    "waic_se": float(2 * waic.se),
                    "p_waic": float(waic.p_waic),
                    "passed": passed,
                    "diagnostics": diagnostics,
                }
            )

            fitted_models[k] = {
                "trace": trace,
                "diagnostics": diagnostics,
                "passed": passed,
                "waic": waic,
            }

            log.info(
                f"K={k}: WAIC = {-2 * waic.elpd_waic:.2f} (SE = {2 * waic.se:.2f})"
            )

        except Exception as e:
            log.info("K=%s model failed: %s", k, e)
            continue

    if not waic_results:
        log.info("No models converged. Cannot proceed with analysis.")
        return None

    # Select best K
    best_k = min(waic_results, key=lambda x: x["waic"])["k"]
    log.info(f"{'=' * 80}")
    best_waic = -2 * fitted_models[best_k]["waic"].elpd_waic
    log.info(f"BEST MODEL: K={best_k} (WAIC = {best_waic:.2f})")

    # Extract results for best model
    best_trace = fitted_models[best_k]["trace"]
    class_results = extract_class_posterior(best_trace, best_k, model_type)
    membership_df = compute_class_membership(
        participant_data, best_trace, best_k, model_type
    )

    # Print class-specific results (format varies by model type)
    log.info("CLASS-SPECIFIC PARAMETERS:")
    if model_type == "error-confidence":
        log.info(
            f"{'Class':<8} {'Weight':>10} {'alpha':>10} {'beta_error':>12} {'beta_hq':>10} {'sigma':>10}"
        )
        for k in range(best_k):
            w = class_results["w"][k]["mean"]
            alpha_val = class_results["alpha"][k]["mean"]
            beta_err = class_results["beta_error"][k]["mean"]
            beta_hq = class_results["beta_hq"][k]["mean"]
            sigma = class_results["sigma"][k]["mean"]
            log.info(
                f"{k:<6} {w:>10.3f} {alpha_val:>10.3f} {beta_err:>+12.4f} {beta_hq:>+10.4f} {sigma:>10.4f}"
            )
    else:
        log.info(
            f"{'Class':<8} {'Weight':>10} {'alpha':>10} {'beta_hq':>12} {'sigma':>10}"
        )
        for k in range(best_k):
            w = class_results["w"][k]["mean"]
            alpha_val = class_results["alpha"][k]["mean"]
            beta_hq = class_results["beta_hq"][k]["mean"]
            sigma = class_results["sigma"][k]["mean"]
            log.info(
                f"{k:<6} {w:>10.3f} {alpha_val:>10.3f} {beta_hq:>+12.4f} {sigma:>10.4f}"
            )

    # Key interpretation (varies by model type)
    if model_type == "error-confidence":
        log.info("KEY FINDING: Error-Confidence Slopes by Class (beta_error)")

        beta_errors = [class_results["beta_error"][k]["mean"] for k in range(best_k)]
        slope_range = max(beta_errors) - min(beta_errors)

        for k in range(best_k):
            be = class_results["beta_error"][k]
            w = class_results["w"][k]["mean"]
            prob_neg = be["prob_negative"]

            interp = (
                "good metacognition"
                if be["mean"] < -0.05
                else (
                    "poor metacognition" if be["mean"] > 0.05 else "weak metacognition"
                )
            )

            log.info(
                f"Class {k} ({w * 100:.1f}% of participants): beta_error = {be['mean']:+.4f}"
            )
            log.info(f"95% CI: [{be['ci_2.5']:+.4f}, {be['ci_97.5']:+.4f}]")
            log.info(f"P(negative) = {prob_neg * 100:.1f}% -> {interp}")

        if slope_range < 0.1:
            log.info("-> Classes show SIMILAR error-confidence slopes")
            log.info("-> Single-population model may be adequate")
        else:
            log.info("-> Classes show DIFFERENT error-confidence slopes")
            log.info("-> Subgroup heterogeneity in metacognition detected")
    else:
        outcome_name = "Error" if model_type == "hq-error" else "Confidence"
        log.info("KEY FINDING: HQ-to-%s Slopes by Class (beta_hq)", outcome_name)

        beta_hqs = [class_results["beta_hq"][k]["mean"] for k in range(best_k)]
        slope_range = max(beta_hqs) - min(beta_hqs)

        for k in range(best_k):
            bh = class_results["beta_hq"][k]
            w = class_results["w"][k]["mean"]
            prob_pos = bh["prob_positive"]

            if model_type == "hq-error":
                interp = (
                    "strong HQ-error link"
                    if bh["mean"] > 0.1
                    else (
                        "weak/no HQ-error link"
                        if abs(bh["mean"]) < 0.05
                        else "moderate HQ-error link"
                    )
                )
            else:
                interp = (
                    "strong HQ-confidence link"
                    if bh["mean"] > 0.05
                    else (
                        "weak/no HQ-confidence link"
                        if abs(bh["mean"]) < 0.02
                        else "moderate HQ-confidence link"
                    )
                )

            log.info(
                f"Class {k} ({w * 100:.1f}% of participants): beta_hq = {bh['mean']:+.4f}"
            )
            log.info(f"95% CI: [{bh['ci_2.5']:+.4f}, {bh['ci_97.5']:+.4f}]")
            log.info(f"P(positive) = {prob_pos * 100:.1f}% -> {interp}")

        threshold = 0.1 if model_type == "hq-error" else 0.05
        if slope_range < threshold:
            log.info(f"-> Classes show SIMILAR HQ-{outcome_name.lower()} slopes")
            log.info("-> Single-population model may be adequate")
        else:
            log.info(f"-> Classes show DIFFERENT HQ-{outcome_name.lower()} slopes")
            log.info(
                f"-> Subgroup heterogeneity in HQ-{outcome_name.lower()} relationship detected"
            )

    if hq_variant != "HQ_composite":
        fig_dir = FIGURE_BASE / config["fig_subdir"] / hq_variant
        output_dir = OUTPUT_DIR / hq_variant
    else:
        fig_dir = FIGURE_BASE / config["fig_subdir"]
        output_dir = OUTPUT_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_model_comparison(waic_results, config, model_type, output_dir)
    save_class_summary(
        class_results,
        best_k,
        fitted_models[best_k]["diagnostics"],
        config,
        model_type,
        output_dir,
    )
    save_membership(membership_df, config, best_k, model_type, output_dir)

    # Create figures
    create_model_comparison_figure(
        waic_results, config, model_type, fig_dir / f"{fig_prefix}_model_comparison.png"
    )
    create_class_scatter_figure(
        participant_data,
        membership_df,
        class_results,
        config,
        model_type,
        fig_dir / f"{fig_prefix}_scatter.png",
    )
    create_hq_distribution_figure(
        membership_df, config, model_type, fig_dir / f"{fig_prefix}_hq_distribution.png"
    )

    # Subscale analysis
    effect_sizes, class_means, coef_df = analyze_subscale_predictors(
        membership_df, hq, cond_name, best_k, model_type, output_dir, fig_dir
    )

    return {
        "config": config,
        "n_participants": n_participants,
        "waic_results": waic_results,
        "best_k": best_k,
        "class_results": class_results,
        "membership_df": membership_df,
        "subscale_effects": effect_sizes,
        "diagnostics": fitted_models[best_k]["diagnostics"],
    }


def main(
    model_type="error-confidence",
    conditions_to_run=None,
    max_classes=4,
    draws=2000,
    tune=1500,
    chains=4,
    dry_run=False,
    hq_variant="HQ_composite",
):
    """Main analysis function."""
    model_label = MODEL_LABELS[model_type]
    valid_conds = VALID_CONDITIONS[model_type]

    log.info(f"12.9 BAYESIAN LATENT CLASS MIXTURE MODEL ({model_label.upper()})")
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s (sensitivity analysis)", hq_variant)

    if model_type == "error-confidence":
        log.info(
            "Question: Do discrete subgroups with different error-confidence patterns exist?"
        )
    elif model_type == "hq-error":
        log.info(
            "Question: Do discrete subgroups differ in how strongly HQ predicts error?"
        )
    else:
        log.info(
            "Question: Do discrete subgroups differ in how strongly HQ predicts confidence?"
        )

    log.info(
        "Approach: Fit K=2,3,4 mixture models, select via WAIC, analyze subscale predictors"
    )
    log.info(
        "Sampling: %s draws, %s tune, %s chains (mixture settings)", draws, tune, chains
    )
    log.info(f"Valid conditions for {model_type}: {', '.join(sorted(valid_conds))}")

    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")
    log.info(f"HQ scores for {len(hq)} participants")

    # Get configs
    all_configs = get_condition_configs()

    if conditions_to_run is None:
        # Default to first valid condition for this model type
        conditions_to_run = [sorted(valid_conds)[0]]

    # Filter to requested conditions and validate
    configs = {}
    for cond_name in conditions_to_run:
        if cond_name not in all_configs:
            log.warning(f"Unknown condition '{cond_name}'. Skipping.")
            continue
        if cond_name not in valid_conds:
            log.warning(
                f"Condition '{cond_name}' is not valid for model type '{model_type}'. Valid conditions: {', '.join(sorted(valid_conds))}. Skipping."
            )
            continue
        configs[cond_name] = all_configs[cond_name]

    if not configs:
        log.info("No valid conditions to run.")
        log.info(f"Valid conditions for {model_type}: {', '.join(sorted(valid_conds))}")
        return

    all_results = {}

    for cond_name, config in configs.items():
        result = analyze_condition(
            df,
            hq,
            config,
            model_type,
            max_classes=max_classes,
            draws=draws,
            tune=tune,
            chains=chains,
            dry_run=dry_run,
            hq_variant=hq_variant,
        )
        if result:
            all_results[cond_name] = result

    # Final summary
    log.info(f"FINAL SUMMARY: LATENT CLASS {model_label.upper()} ANALYSIS")

    for cond_name, result in all_results.items():
        if result.get("dry_run"):
            log.info("%s: [DRY RUN]", cond_name)
            continue

        best_k = result["best_k"]
        waic = min(r["waic"] for r in result["waic_results"])

        log.info("%s:", cond_name)
        log.info(f"Best model: K={best_k} (WAIC = {waic:.2f})")

        # Report class-specific key parameter
        class_results = result["class_results"]
        if model_type == "error-confidence":
            log.info("Class beta_error slopes:")
            for k in range(best_k):
                be = class_results["beta_error"][k]["mean"]
                w = class_results["w"][k]["mean"]
                log.info(f"Class {k} ({w * 100:.1f}%): {be:+.4f}")
        else:
            log.info("Class beta_hq slopes:")
            for k in range(best_k):
                bh = class_results["beta_hq"][k]["mean"]
                w = class_results["w"][k]["mean"]
                log.info(f"Class {k} ({w * 100:.1f}%): {bh:+.4f}")

        # Report top subscale predictors if available
        if result["subscale_effects"] is not None:
            top_sub = result["subscale_effects"].iloc[0]
            log.info(
                f"Top subscale predictor: {top_sub['subscale']} (d={top_sub['cohens_d']:+.2f})"
            )

    # Interpretation
    log.info("INTERPRETATION")

    for cond_name, result in all_results.items():
        if result.get("dry_run"):
            continue

        best_k = result["best_k"]

        if model_type == "error-confidence":
            beta_vals = [
                result["class_results"]["beta_error"][k]["mean"] for k in range(best_k)
            ]
        else:
            beta_vals = [
                result["class_results"]["beta_hq"][k]["mean"] for k in range(best_k)
            ]

        slope_range = max(beta_vals) - min(beta_vals)
        threshold = 0.1 if model_type in ("error-confidence", "hq-error") else 0.05

        if slope_range < threshold:
            log.info(
                "%s: Classes show similar slopes -> single-population adequate",
                cond_name,
            )
        else:
            log.info(
                f"{cond_name}: Classes differ by {slope_range:.3f} -> subgroup heterogeneity"
            )

    # Model-type-specific caveats
    if model_type == "hq-error":
        log.info(
            "CAVEAT: These conditions use absolute error. See BIAS_VARIANCE_DECOMPOSITION.md"
        )
        log.info(
            "for discussion of how mean |error| effects may partially reflect variance effects."
        )

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bayesian Latent Class Mixture Model (unified)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Model types:
  error-confidence  Classes by error->confidence slope (default)
                    Valid conditions: temporal, egress_magnitude
  hq-error          Classes by HQ->error slope
                    Valid conditions: temporal, overlap
  hq-confidence     Classes by HQ->confidence slope
                    Valid conditions: egress_magnitude

Examples:
  python 12.9_bayesian_latent_class_mixture.py                                  # Default: error-confidence, temporal
  python 12.9_bayesian_latent_class_mixture.py --model-type hq-error --temporal # HQ->error, temporal
  python 12.9_bayesian_latent_class_mixture.py --model-type hq-error --all      # HQ->error, all valid
  python 12.9_bayesian_latent_class_mixture.py --model-type hq-confidence       # HQ->confidence, egress_magnitude
  python 12.9_bayesian_latent_class_mixture.py --egress-mag                     # Error-confidence, egress magnitude
  python 12.9_bayesian_latent_class_mixture.py --all                            # Error-confidence, all valid
  python 12.9_bayesian_latent_class_mixture.py --max-classes 3                  # Cap at K=3
  python 12.9_bayesian_latent_class_mixture.py --samples 3000                   # More samples
  python 12.9_bayesian_latent_class_mixture.py --dry-run                        # Preview mode
        """,
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="error-confidence",
        choices=["error-confidence", "hq-error", "hq-confidence"],
        help="Model type (default: error-confidence)",
    )
    parser.add_argument("--temporal", action="store_true", help="Run for temporal")
    parser.add_argument(
        "--egress-mag", action="store_true", help="Run for egress magnitude"
    )
    parser.add_argument("--overlap", action="store_true", help="Run for overlap")
    parser.add_argument("--mass-size", action="store_true", help="Run for mass+size")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all valid conditions for chosen model type",
    )
    parser.add_argument(
        "--max-classes", type=int, default=4, help="Maximum classes to fit (default: 4)"
    )
    parser.add_argument(
        "--samples", type=int, default=2000, help="Posterior samples (default: 2000)"
    )
    parser.add_argument(
        "--tune", type=int, default=1500, help="Tuning iterations (default: 1500)"
    )
    parser.add_argument(
        "--chains", type=int, default=4, help="MCMC chains (default: 4)"
    )
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help="HQ predictor column (default: HQ_composite)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")

    args = parser.parse_args()

    model_type = args.model_type
    valid_conds = VALID_CONDITIONS[model_type]

    # Determine conditions
    conditions = []
    if args.temporal:
        conditions.append("temporal")
    if args.egress_mag:
        conditions.append("egress_magnitude")
    if args.overlap:
        conditions.append("overlap")
    if args.mass_size:
        conditions.append("mass_size")

    if args.all:
        conditions = sorted(valid_conds)
    elif not conditions:
        # Default: first valid condition for this model type
        conditions = [sorted(valid_conds)[0]]

    main(
        model_type=model_type,
        conditions_to_run=conditions,
        max_classes=args.max_classes,
        draws=args.samples,
        tune=args.tune,
        chains=args.chains,
        dry_run=args.dry_run,
        hq_variant=args.hq_variant,
    )
