#!/usr/bin/env python3
"""Joint bivariate Bayesian model for error-confidence correlation (rho).

Model: [error_z, conf_norm]_ij ~ MvNormal(mu_ij, Sigma)
Key parameter: rho estimates residual error-confidence correlation after
accounting for HQ, providing a direct test of metacognitive calibration.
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


# CONDITION CONFIGURATIONS


def get_condition_configs():
    """Return configuration for all conditions (4 main conditions for bivariate)."""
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
        },
        "mass_size": {
            "name": "mass_size",
            "subcondition": "mass+size",
            "level_col": "mass",
            "error_col": "error_raw_directional",
            "create_level": lambda d: d,
            "levels": [0.6, 1.0, 1.4],
            "level_labels": ["Light (0.6)", "Balanced (1.0)", "Heavy (1.4)"],
            "description": "Mass Ratio",
            "fig_subdir": "mass+size/bayesian_glmm",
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


def prepare_condition_data(df, hq, config, hq_variant="HQ_composite"):
    """
    Prepare data for a condition with per-level error z-scoring.

    Parameters
    ----------
    df : DataFrame
        Main data
    hq : DataFrame
        HQ scores
    config : dict
        Condition configuration
    hq_variant : str
        HQ predictor column name (default: HQ_composite)

    Returns
    -------
    data : DataFrame
        Prepared data with HQ_z, error_z (within-level), conf_norm, participant_idx
    participants : array
        Unique participants
    levels : list
        Ordered levels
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

    # Create normalized confidence if not present
    if "conf_norm" not in df.columns:
        df["conf_norm"] = df.groupby("participant", group_keys=False).apply(
            normalize_confidence
        )

    # Filter to subcondition
    data = df[df["subcondition"] == config["subcondition"]].copy()

    # Apply level creation transform if needed
    data = config["create_level"](data)

    # Get error column
    error_col = config["error_col"]

    # Remove rows with missing values
    data = data.dropna(
        subset=[hq_col, error_col, config["level_col"], "conf_norm"]
    )

    # Z-score HQ (pooled across all trials in condition)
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

    # Copy error to standard column name
    data["error_raw"] = data[error_col]

    # Z-score error WITHIN each level (important for fair comparison)
    data["error_z"] = data.groupby("level_idx")["error_raw"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )

    # Create participant index
    participants = data["participant"].unique()
    participant_map = {p: i for i, p in enumerate(participants)}
    data["participant_idx"] = data["participant"].map(participant_map)

    return data, participants, levels


# BIVARIATE BAYESIAN MODEL (PER-LEVEL)


def build_bivariate_model(level_data, n_participants):
    """
    Build PyMC bivariate model for a SINGLE LEVEL.

    Model:
        [error_z, conf_norm]_ij ~ MvNormal(mu_ij, Sigma)

        mu_e = beta_e0 + beta_e_hq * HQ_z + u_e[participant]
        mu_c = beta_c0 + beta_c_hq * HQ_z + u_c[participant]

        Sigma = [[sd_e^2,           rho * sd_e * sd_c],
                 [rho * sd_e * sd_c, sd_c^2         ]]

    KEY: rho is the residual error-confidence correlation

    Parameters
    ----------
    level_data : DataFrame
        Data for a single level with error_z, HQ_z, conf_norm, participant_idx
    n_participants : int
        Number of unique participants at this level

    Returns
    -------
    model : pm.Model
    """
    # Extract arrays
    error_z = level_data["error_z"].values
    conf_norm = level_data["conf_norm"].values
    hq_z = level_data["HQ_z"].values
    participant_idx = level_data["participant_idx"].values

    # Stack outcomes: shape (N, 2)
    outcomes = np.column_stack([error_z, conf_norm])

    coords = {
        "participant": range(n_participants),
        "obs": range(len(level_data)),
        "outcome": ["error", "confidence"],
    }

    with pm.Model(coords=coords) as model:
        # === DATA ===
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")
        participant_idx_data = pm.Data("participant_idx", participant_idx, dims="obs")

        # === FIXED EFFECTS ===
        # Error model
        beta_e0 = pm.Normal(
            "beta_e0", mu=0, sigma=0.5
        )  # Error intercept (near 0 since z-scored)
        beta_e_hq = pm.Normal("beta_e_hq", mu=0, sigma=0.2)  # HQ effect on error

        # Confidence model
        beta_c0 = pm.Normal("beta_c0", mu=0.5, sigma=0.2)  # Confidence intercept
        beta_c_hq = pm.Normal("beta_c_hq", mu=0, sigma=0.1)  # HQ effect on confidence

        # === RANDOM INTERCEPTS (independent for now) ===
        tau_e = pm.HalfNormal("tau_e", sigma=0.1)
        tau_c = pm.HalfNormal("tau_c", sigma=0.1)
        u_e = pm.Normal("u_e", mu=0, sigma=tau_e, dims="participant")
        u_c = pm.Normal("u_c", mu=0, sigma=tau_c, dims="participant")

        # === MEANS ===
        mu_e = beta_e0 + beta_e_hq * hq_z_data + u_e[participant_idx_data]
        mu_c = beta_c0 + beta_c_hq * hq_z_data + u_c[participant_idx_data]

        # Stack means: shape (N, 2)
        mu = pm.math.stack([mu_e, mu_c], axis=1)

        # === RESIDUAL COVARIANCE ===
        sd_e = pm.HalfNormal("sd_e", sigma=0.5)  # Error residual SD
        sd_c = pm.HalfNormal("sd_c", sigma=0.3)  # Confidence residual SD

        # KEY PARAMETER: Error-confidence correlation
        rho = pm.Uniform("rho", lower=-1, upper=1)

        # Build covariance matrix
        # Sigma = [[sd_e^2,           rho * sd_e * sd_c],
        #          [rho * sd_e * sd_c, sd_c^2         ]]
        cov_diag = pm.math.stack([sd_e**2, sd_c**2])
        cov_off = rho * sd_e * sd_c

        # Manual covariance matrix construction for PyMC
        # Using pm.math.stack to build 2x2 matrix
        cov_row1 = pm.math.stack([sd_e**2, cov_off])
        cov_row2 = pm.math.stack([cov_off, sd_c**2])
        cov_matrix = pm.math.stack([cov_row1, cov_row2])

        # === BIVARIATE LIKELIHOOD ===
        y = pm.MvNormal(
            "y", mu=mu, cov=cov_matrix, observed=outcomes, dims=("obs", "outcome")
        )

    return model


def build_fallback_model(level_data, n_participants):
    """
    Fallback model with correlated random effects (if MvNormal fails).

    Uses separate Normal likelihoods but correlates random effects.
    This is easier to fit but still captures the correlation structure.

    Model:
        error_z ~ Normal(mu_e, sigma_e)
        conf_norm ~ Normal(mu_c, sigma_c)

        mu_e = beta_e0 + beta_e_hq * HQ_z + u_e[participant]
        mu_c = beta_c0 + beta_c_hq * HQ_z + u_c[participant]

        [u_e, u_c] ~ MvNormal(0, Sigma_u)  <- correlated random effects

    KEY: rho_u is the correlation between participant-level random effects
    """
    # Extract arrays
    error_z = level_data["error_z"].values
    conf_norm = level_data["conf_norm"].values
    hq_z = level_data["HQ_z"].values
    participant_idx = level_data["participant_idx"].values

    coords = {
        "participant": range(n_participants),
        "obs": range(len(level_data)),
        "outcome": ["error", "confidence"],
    }

    with pm.Model(coords=coords) as model:
        # === DATA ===
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")
        participant_idx_data = pm.Data("participant_idx", participant_idx, dims="obs")

        # === FIXED EFFECTS ===
        beta_e0 = pm.Normal("beta_e0", mu=0, sigma=0.5)
        beta_e_hq = pm.Normal("beta_e_hq", mu=0, sigma=0.2)
        beta_c0 = pm.Normal("beta_c0", mu=0.5, sigma=0.2)
        beta_c_hq = pm.Normal("beta_c_hq", mu=0, sigma=0.1)

        # === CORRELATED RANDOM INTERCEPTS ===
        # LKJ prior for correlation matrix
        tau_e = pm.HalfNormal("tau_e", sigma=0.2)
        tau_c = pm.HalfNormal("tau_c", sigma=0.2)

        # Correlation between random effects
        rho = pm.Uniform("rho", lower=-1, upper=1)

        # Build covariance matrix for random effects
        cov_row1 = pm.math.stack([tau_e**2, rho * tau_e * tau_c])
        cov_row2 = pm.math.stack([rho * tau_e * tau_c, tau_c**2])
        cov_u = pm.math.stack([cov_row1, cov_row2])

        # Joint random effects
        u = pm.MvNormal("u", mu=np.zeros(2), cov=cov_u, dims=("participant", "outcome"))

        # Extract participant-specific effects
        u_e = u[:, 0]
        u_c = u[:, 1]

        # === MEANS ===
        mu_e = beta_e0 + beta_e_hq * hq_z_data + u_e[participant_idx_data]
        mu_c = beta_c0 + beta_c_hq * hq_z_data + u_c[participant_idx_data]

        # === RESIDUAL VARIANCE ===
        sigma_e = pm.HalfNormal("sigma_e", sigma=0.5)
        sigma_c = pm.HalfNormal("sigma_c", sigma=0.3)

        # === SEPARATE LIKELIHOODS ===
        y_e = pm.Normal("y_e", mu=mu_e, sigma=sigma_e, observed=error_z, dims="obs")
        y_c = pm.Normal("y_c", mu=mu_c, sigma=sigma_c, observed=conf_norm, dims="obs")

    return model


def sample_model(model, draws=1000, tune=1000, chains=4, target_accept=0.95):
    """Sample from the posterior distribution."""
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
            progressbar=True,
            random_seed=42,
            nuts_sampler="numpyro",
        )
    return trace


# DIAGNOSTICS


def run_diagnostics(trace):
    """Run MCMC diagnostics."""
    diagnostics = {}

    # R-hat (should be < 1.01)
    rhat = az.rhat(trace)
    max_rhat = max(rhat.max().values())
    diagnostics["max_rhat"] = float(max_rhat)
    diagnostics["rhat_pass"] = bool(max_rhat < 1.01)

    # ESS bulk (should be > 400)
    ess_bulk = az.ess(trace, method="bulk")
    min_ess_bulk = min(ess_bulk.min().values())
    diagnostics["min_ess_bulk"] = float(min_ess_bulk)
    diagnostics["ess_bulk_pass"] = bool(min_ess_bulk > 400)

    # ESS tail (should be > 400)
    ess_tail = az.ess(trace, method="tail")
    min_ess_tail = min(ess_tail.min().values())
    diagnostics["min_ess_tail"] = float(min_ess_tail)
    diagnostics["ess_tail_pass"] = bool(min_ess_tail > 400)

    # Divergences (should be 0)
    n_divergences = trace.sample_stats["diverging"].sum().values
    diagnostics["n_divergences"] = int(n_divergences)
    diagnostics["divergences_pass"] = n_divergences == 0

    passed = all(
        [
            diagnostics["rhat_pass"],
            diagnostics["ess_bulk_pass"],
            diagnostics["ess_tail_pass"],
            diagnostics["divergences_pass"],
        ]
    )

    return diagnostics, passed


def print_diagnostics(diagnostics, passed, level_label):
    """Print diagnostic results for a level."""
    status = "PASS" if passed else "ISSUES DETECTED"
    log.info("[%s] MCMC Diagnostics: %s", level_label, status)

    metrics = [
        ("R-hat (max)", "max_rhat", "< 1.01", "rhat_pass"),
        ("ESS bulk (min)", "min_ess_bulk", "> 400", "ess_bulk_pass"),
        ("ESS tail (min)", "min_ess_tail", "> 400", "ess_tail_pass"),
        ("Divergences", "n_divergences", "= 0", "divergences_pass"),
    ]

    for label, key, target, pass_key in metrics:
        value = diagnostics[key]
        passed_metric = diagnostics[pass_key]
        status_str = "PASS" if passed_metric else "FAIL"
        log.info(f"{label:<20}: {value:>8.2f}  (target: {target})  [{status_str}]")


# POSTERIOR EXTRACTION


def compute_bivariate_posterior(trace):
    """
    Extract posterior samples for all parameters.

    Returns
    -------
    posteriors : dict
        Dict of parameter name -> posterior samples array
    summary : dict
        Dict of parameter name -> {mean, std, ci_2.5, ci_97.5, prob_positive}
    """
    posterior = trace.posterior
    params = [
        "beta_e0",
        "beta_e_hq",
        "beta_c0",
        "beta_c_hq",
        "rho",
        "sd_e",
        "sd_c",
        "tau_e",
        "tau_c",
    ]

    # Some params may be named differently in fallback model
    param_variants = {"sd_e": ["sd_e", "sigma_e"], "sd_c": ["sd_c", "sigma_c"]}

    posteriors = {}
    summary = {}

    for param in params:
        # Try primary name first, then variants
        names_to_try = param_variants.get(param, [param])
        samples = None

        for name in names_to_try:
            if name in posterior:
                samples = posterior[name].values.flatten()
                break

        if samples is None:
            continue

        posteriors[param] = samples

        mean = np.mean(samples)
        std = np.std(samples)
        ci_lower, ci_upper = np.percentile(samples, [2.5, 97.5])

        # For rho, prob_negative is more meaningful (negative = good calibration)
        prob_positive = np.mean(samples > 0)
        prob_negative = np.mean(samples < 0)

        summary[param] = {
            "mean": mean,
            "std": std,
            "ci_2.5": ci_lower,
            "ci_97.5": ci_upper,
            "prob_positive": prob_positive,
            "prob_negative": prob_negative,
        }

    return posteriors, summary


# ANALYSIS FUNCTION


def analyze_condition(
    df, hq, config, draws=1000, tune=1000, chains=4, dry_run=False,
    hq_variant="HQ_composite",
):
    """
    Run per-level bivariate Bayesian model for a single condition.

    For each level, fits a bivariate model:
        [error_z, conf_norm] ~ MvNormal with correlation rho
    """
    cond_name = config["name"]
    log.info(
        f"CONDITION: {config['description']} - BIVARIATE (Error-Confidence Correlation)"
    )

    # Prepare data
    log.info("Preparing data...")
    data, participants, levels = prepare_condition_data(df, hq, config, hq_variant=hq_variant)
    n_participants_total = len(participants)
    n_levels = len(levels)

    log.info(
        f"Total trials: {len(data)}, Participants: {n_participants_total}, Levels: {n_levels}"
    )

    if len(data) < 100:
        log.info("Skipping: insufficient data")
        return None

    # Print variance structure
    log.info("Observed data structure per level:")
    for i, level in enumerate(levels):
        level_data = data[data["level_idx"] == i]
        error_sd = level_data["error_raw"].std()
        conf_mean = level_data["conf_norm"].mean()
        conf_sd = level_data["conf_norm"].std()
        # Empirical correlation
        emp_corr = level_data["error_z"].corr(level_data["conf_norm"])
        n_part = level_data["participant"].nunique()
        log.info(
            f"{config['level_labels'][i]}: N={len(level_data)}, n_part={n_part}, error_SD={error_sd:.4f}, conf_mean={conf_mean:.4f}, emp_corr={emp_corr:+.3f}"
        )

    # Run per-level models
    all_level_results = {}

    for i, level in enumerate(levels):
        level_label = config["level_labels"][i]
        log.info(f"{'=' * 60}")
        log.info(f"Level {i + 1}/{n_levels}: {level_label}")

        # Filter to this level
        level_data = data[data["level_idx"] == i].copy()

        if len(level_data) < 50:
            log.info(
                f"Skipping {level_label}: insufficient data ({len(level_data)} trials)"
            )
            continue

        # Re-index participants for this level
        level_participants = level_data["participant"].unique()
        n_part_level = len(level_participants)
        part_map = {p: j for j, p in enumerate(level_participants)}
        level_data["participant_idx"] = level_data["participant"].map(part_map)

        log.info(f"Trials: {len(level_data)}, Participants: {n_part_level}")

        # Compute empirical correlation
        emp_corr = level_data["error_z"].corr(level_data["conf_norm"])
        log.info(f"Empirical error-confidence correlation: {emp_corr:+.3f}")

        if dry_run:
            log.info(
                "[DRY RUN] Would build and sample bivariate model for %s", level_label
            )
            # Create placeholder results for dry run
            placeholder_summary = {
                "rho": {
                    "mean": 0,
                    "std": 0,
                    "ci_2.5": -0.1,
                    "ci_97.5": 0.1,
                    "prob_positive": 0.5,
                    "prob_negative": 0.5,
                },
                "beta_e_hq": {
                    "mean": 0,
                    "std": 0,
                    "ci_2.5": -0.1,
                    "ci_97.5": 0.1,
                    "prob_positive": 0.5,
                    "prob_negative": 0.5,
                },
                "beta_c_hq": {
                    "mean": 0,
                    "std": 0,
                    "ci_2.5": -0.1,
                    "ci_97.5": 0.1,
                    "prob_positive": 0.5,
                    "prob_negative": 0.5,
                },
            }
            all_level_results[i] = {
                "level": level,
                "level_label": level_label,
                "n_trials": len(level_data),
                "n_participants": n_part_level,
                "posteriors": None,
                "summary": placeholder_summary,
                "diagnostics": {
                    "max_rhat": 1.0,
                    "min_ess_bulk": 1000,
                    "min_ess_tail": 1000,
                    "n_divergences": 0,
                    "rhat_pass": True,
                    "ess_bulk_pass": True,
                    "ess_tail_pass": True,
                    "divergences_pass": True,
                },
                "diag_passed": True,
                "level_data": level_data,
                "emp_corr": emp_corr,
                "model_type": "bivariate",
            }
            continue

        # Attempt 1: Primary bivariate model
        log.info("Building bivariate model (Attempt 1)...")
        try:
            model = build_bivariate_model(level_data, n_part_level)
            log.info(
                "Sampling posterior (%s draws, %s tune, %s chains, target_accept=0.95)...",
                draws,
                tune,
                chains,
            )
            trace = sample_model(
                model, draws=draws, tune=tune, chains=chains, target_accept=0.95
            )
            diagnostics, diag_passed = run_diagnostics(trace)
            print_diagnostics(diagnostics, diag_passed, level_label)
            model_type = "bivariate"

            # If failed, try higher target_accept
            if not diag_passed:
                log.info("Attempt 2: Increasing target_accept to 0.99, tune to 1500...")
                trace = sample_model(
                    model, draws=draws, tune=1500, chains=chains, target_accept=0.99
                )
                diagnostics, diag_passed = run_diagnostics(trace)
                print_diagnostics(diagnostics, diag_passed, level_label)

        except Exception as e:
            log.info("Bivariate model failed: %s", e)
            log.info("Trying fallback model (correlated random effects)...")
            try:
                model = build_fallback_model(level_data, n_part_level)
                log.info("Sampling fallback model...")
                trace = sample_model(
                    model, draws=draws, tune=tune, chains=chains, target_accept=0.95
                )
                diagnostics, diag_passed = run_diagnostics(trace)
                print_diagnostics(diagnostics, diag_passed, level_label)
                model_type = "fallback"
            except Exception as e2:
                log.info("Fallback model also failed: %s", e2)
                log.info("Skipping %s", level_label)
                continue

        # Extract posteriors
        posteriors, summary = compute_bivariate_posterior(trace)

        # Print key results
        log.info("Results for %s:", level_label)
        if "rho" in summary:
            s = summary["rho"]
            prob_neg_str = f"{s['prob_negative'] * 100:.1f}%"
            if s["prob_negative"] > 0.95:
                prob_neg_str += " *"
            log.info(
                f"rho (error-conf corr): mean={s['mean']:+.4f}, 95% CI=[{s['ci_2.5']:+.4f}, {s['ci_97.5']:+.4f}], P(rho<0)={prob_neg_str}"
            )

        for param in ["beta_e_hq", "beta_c_hq"]:
            if param in summary:
                s = summary[param]
                prob_str = f"{s['prob_positive'] * 100:.1f}%"
                if s["prob_positive"] > 0.95 or s["prob_positive"] < 0.05:
                    prob_str += " *"
                log.info(
                    f"{param:<15}: mean={s['mean']:+.4f}, 95% CI=[{s['ci_2.5']:+.4f}, {s['ci_97.5']:+.4f}], P(b>0)={prob_str}"
                )

        all_level_results[i] = {
            "level": level,
            "level_label": level_label,
            "n_trials": len(level_data),
            "n_participants": n_part_level,
            "posteriors": posteriors,
            "summary": summary,
            "diagnostics": diagnostics,
            "diag_passed": diag_passed,
            "level_data": level_data,
            "emp_corr": emp_corr,
            "model_type": model_type,
        }

    if not all_level_results:
        log.info("No levels had sufficient data.")
        return None

    # Print summary table
    log.info(f"BIVARIATE SUMMARY: {config['description']}")
    log.info("Focal parameter: rho (error-confidence residual correlation)")
    log.info(
        f"{'Level':<15} {'rho':>10} {'95% CI':>25} {'P(rho<0)':>12} {'Emp. r':>10}"
    )

    for i, result in all_level_results.items():
        label = result["level_label"]
        if "rho" in result["summary"]:
            s = result["summary"]["rho"]
            prob_str = f"{s['prob_negative'] * 100:.1f}%"
            if s["prob_negative"] > 0.95:
                prob_str += " *"
            ci_str = f"[{s['ci_2.5']:+.4f}, {s['ci_97.5']:+.4f}]"
        else:
            prob_str = "N/A"
            ci_str = "N/A"
            s = {"mean": np.nan}
        emp_str = f"{result['emp_corr']:+.3f}"
        log.info(f"{label:<15} {s['mean']:+.4f} {ci_str} {prob_str:>12} {emp_str:>10}")

    # Save and create figures
    if not dry_run:
        if hq_variant != "HQ_composite":
            fig_dir = FIGURE_BASE / config["fig_subdir"] / hq_variant
            output_dir = OUTPUT_DIR / hq_variant
        else:
            fig_dir = FIGURE_BASE / config["fig_subdir"]
            output_dir = OUTPUT_DIR
        fig_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        save_results(all_level_results, config, output_dir)

        create_correlation_forest(
            all_level_results, config, fig_dir / "bivariate_correlation_forest.png"
        )

        create_bivariate_scatter(
            data, all_level_results, config, fig_dir / "bivariate_scatter.png"
        )

    return {
        "config": config,
        "level_results": all_level_results,
        "n_trials": len(data),
        "n_participants": n_participants_total,
    }


# FIGURES


def create_correlation_forest(level_results, config, output_path):
    """
    Create forest plot of rho (error-confidence correlation) by level.

    Shows:
    - Posterior mean and 95% CI for rho at each level
    - Color coding: blue for credible negative (good calibration), gray otherwise
    - Reference line at rho=0
    - Empirical correlation for comparison
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    level_labels = [r["level_label"] for r in level_results.values()]
    n_levels = len(level_labels)
    y_pos = np.arange(n_levels)

    means = []
    ci_lows = []
    ci_highs = []
    bar_colors = []
    emp_corrs = []

    for r in level_results.values():
        emp_corrs.append(r["emp_corr"])
        if "rho" in r["summary"]:
            s = r["summary"]["rho"]
            means.append(s["mean"])
            ci_lows.append(s["mean"] - s["ci_2.5"])
            ci_highs.append(s["ci_97.5"] - s["mean"])

            # Color by credibility (negative = good calibration)
            if s["prob_negative"] > 0.95:
                bar_colors.append("#4292c6")  # Blue for credible negative
            elif s["prob_positive"] > 0.95:
                bar_colors.append("#ef3b2c")  # Red for credible positive
            else:
                bar_colors.append("#999999")  # Gray for non-credible
        else:
            means.append(np.nan)
            ci_lows.append(0)
            ci_highs.append(0)
            bar_colors.append("#999999")

    # Plot posterior rho
    ax.barh(
        y_pos,
        means,
        xerr=[ci_lows, ci_highs],
        color=bar_colors,
        edgecolor="black",
        alpha=0.8,
        capsize=5,
        label="Bayesian rho",
    )

    # Add empirical correlation markers
    ax.scatter(
        emp_corrs, y_pos, marker="d", s=80, c="black", zorder=5, label="Empirical r"
    )

    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7, linewidth=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(level_labels)
    ax.set_xlabel("Error-Confidence Correlation (rho)", fontsize=11)
    ax.set_title(
        f"Bivariate Model: {config['description']}\n"
        f"rho < 0 = good metacognitive calibration (blue = credible)",
        fontsize=12,
        fontweight="bold",
    )

    # Add probability annotations
    for i, r in enumerate(level_results.values()):
        if "rho" in r["summary"]:
            s = r["summary"]["rho"]
            prob_str = f"P(rho<0)={s['prob_negative'] * 100:.0f}%"
            x_pos = s["ci_97.5"] + 0.02
            ax.text(x_pos, i, prob_str, va="center", fontsize=9)

    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_bivariate_scatter(data, level_results, config, output_path):
    """
    Create scatter plot of error vs confidence by level, colored by continuous HQ_z.

    Shows:
    - Participant-level means as points, colored by continuous HQ_z
    - Bivariate ellipses showing the correlation structure
    """
    n_levels = len(level_results)
    n_cols = min(3, n_levels)
    n_rows = (n_levels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if n_levels == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    for plot_idx, (level_idx, result) in enumerate(level_results.items()):
        ax = axes[plot_idx]
        level_label = result["level_label"]
        level_data = result["level_data"]

        # Compute participant-level means
        part_means = (
            level_data.groupby("participant")
            .agg({"error_z": "mean", "conf_norm": "mean", "HQ_z": "first"})
            .reset_index()
        )

        # Scatter colored by continuous HQ_z
        scatter = ax.scatter(
            part_means["error_z"],
            part_means["conf_norm"],
            c=part_means["HQ_z"],
            cmap="RdBu_r",
            alpha=0.6,
            s=50,
            edgecolors="white",
            linewidths=0.5,
            vmin=-2,
            vmax=2,
        )

        # Add reference lines
        ax.axhline(
            y=level_data["conf_norm"].mean(), color="gray", linestyle=":", alpha=0.4
        )
        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4)

        # Annotation with rho
        if "rho" in result["summary"]:
            s = result["summary"]["rho"]
            rho_str = (
                f"rho = {s['mean']:+.3f}\nP(rho<0) = {s['prob_negative'] * 100:.0f}%"
            )
        else:
            rho_str = "rho = N/A"

        ax.text(
            0.05,
            0.95,
            rho_str,
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.set_xlabel("Error (z-scored)", fontsize=10)
        ax.set_ylabel("Confidence (normalized)", fontsize=10)
        ax.set_title(f"{level_label}  (N={result['n_trials']})", fontsize=11)

    # Hide unused axes
    for j in range(len(level_results), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        f"Bivariate Error-Confidence: {config['description']}\n"
        f"Participant means (color = HQ_z)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# OUTPUT FUNCTIONS


def save_results(level_results, config, output_dir):
    """Save per-condition results to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cond_name = config["name"]

    # Per-condition summary: one row per level
    rows = []
    diag_rows = []

    for level_idx, result in level_results.items():
        summary = result["summary"]

        row = {
            "condition": cond_name,
            "level": result["level"],
            "level_label": result["level_label"],
            "n_trials": result["n_trials"],
            "n_participants": result["n_participants"],
            "emp_corr": result["emp_corr"],
            "model_type": result.get("model_type", "bivariate"),
        }

        # Add rho estimates (KEY parameter)
        if "rho" in summary:
            s = summary["rho"]
            row["rho_mean"] = s["mean"]
            row["rho_std"] = s["std"]
            row["rho_ci_2.5"] = s["ci_2.5"]
            row["rho_ci_97.5"] = s["ci_97.5"]
            row["rho_prob_negative"] = s["prob_negative"]
            row["rho_credible_negative"] = s["prob_negative"] > 0.95

        # Add HQ effects
        for param in ["beta_e_hq", "beta_c_hq"]:
            if param in summary:
                s = summary[param]
                row[f"{param}_mean"] = s["mean"]
                row[f"{param}_ci_2.5"] = s["ci_2.5"]
                row[f"{param}_ci_97.5"] = s["ci_97.5"]
                row[f"{param}_prob_positive"] = s["prob_positive"]

        rows.append(row)

        # Diagnostics
        diag_row = {
            "condition": cond_name,
            "level": result["level"],
            "level_label": result["level_label"],
        }
        diag_row.update(result["diagnostics"])
        diag_rows.append(diag_row)

    # Save per-condition CSVs
    pd.DataFrame(rows).to_csv(
        output_dir / f"bayesian_bivariate_{cond_name}.csv", index=False
    )
    pd.DataFrame(diag_rows).to_csv(
        output_dir / f"bayesian_bivariate_diagnostics_{cond_name}.csv", index=False
    )

    log.info("Saved bivariate results for %s", cond_name)


def main(conditions_to_run=None, draws=1000, tune=1000, chains=4, dry_run=False,
         hq_variant="HQ_composite"):
    """Main analysis function."""
    log.info("12.7 BAYESIAN BIVARIATE: Joint Error-Confidence Model")
    log.info("Model: [error_z, conf_norm] ~ MvNormal with correlation rho")
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s (sensitivity analysis)", hq_variant)
    log.info("Sampling: %s draws, %s tune, %s chains", draws, tune, chains)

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
            df, hq, config, draws=draws, tune=tune, chains=chains, dry_run=dry_run,
            hq_variant=hq_variant,
        )
        if result:
            all_results[cond_name] = result

    # Final cross-condition summary
    log.info("FINAL SUMMARY: ALL CONDITIONS - BIVARIATE")
    log.info("Focal parameter: rho (error-confidence residual correlation)")

    summary_rows = []
    for cond_name, result in all_results.items():
        config = result["config"]
        level_results = result["level_results"]

        for level_idx, lr in level_results.items():
            row_data = {
                "condition": cond_name,
                "level": lr["level"],
                "level_label": lr["level_label"],
                "n_trials": lr["n_trials"],
                "n_participants": lr["n_participants"],
                "emp_corr": lr["emp_corr"],
            }

            if "rho" in lr["summary"]:
                s = lr["summary"]["rho"]
                row_data["rho_mean"] = s["mean"]
                row_data["rho_ci_2.5"] = s["ci_2.5"]
                row_data["rho_ci_97.5"] = s["ci_97.5"]
                row_data["rho_prob_negative"] = s["prob_negative"]
                row_data["rho_credible_negative"] = s["prob_negative"] > 0.95

            summary_rows.append(row_data)

    summary_df = pd.DataFrame(summary_rows)

    log.info(
        f"{'Condition':<20} {'Level':<15} {'rho':>10} {'P(rho<0)':>12} {'Credible':>10} {'Emp. r':>10}"
    )

    for _, row in summary_df.iterrows():
        if "rho_mean" in row:
            rho_str = f"{row['rho_mean']:+.4f}"
            prob_str = f"{row['rho_prob_negative'] * 100:.1f}%"
            if row["rho_credible_negative"]:
                prob_str += "*"
            cred_str = "YES" if row["rho_credible_negative"] else "no"
        else:
            rho_str = "N/A"
            prob_str = "N/A"
            cred_str = "N/A"
        emp_str = f"{row['emp_corr']:+.3f}"
        log.info(
            f"{row['condition']:<20} {row['level_label']:<15} {rho_str:>10} {prob_str:>12} {cred_str:>10} {emp_str:>10}"
        )

    # Save combined summary
    if not dry_run:
        if hq_variant != "HQ_composite":
            summary_output_dir = OUTPUT_DIR / hq_variant
        else:
            summary_output_dir = OUTPUT_DIR
        summary_output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(
            summary_output_dir / "bayesian_bivariate_all_conditions_summary.csv",
            index=False,
        )
        log.info(
            "Saved: %s",
            summary_output_dir / "bayesian_bivariate_all_conditions_summary.csv",
        )

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bayesian Bivariate Model: Joint Error-Confidence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 12.7_bayesian_bivariate_error_confidence.py                    # Default: egress_magnitude
  python 12.7_bayesian_bivariate_error_confidence.py --temporal         # Temporal only
  python 12.7_bayesian_bivariate_error_confidence.py --overlap          # Overlap only
  python 12.7_bayesian_bivariate_error_confidence.py --mass-size        # Mass+Size only
  python 12.7_bayesian_bivariate_error_confidence.py --all              # All 4 conditions
  python 12.7_bayesian_bivariate_error_confidence.py --samples 2000     # More samples
  python 12.7_bayesian_bivariate_error_confidence.py --dry-run          # Preview mode
        """,
    )
    parser.add_argument(
        "--egress-mag", action="store_true", help="Run for egress magnitude"
    )
    parser.add_argument("--temporal", action="store_true", help="Run for temporal")
    parser.add_argument("--overlap", action="store_true", help="Run for overlap")
    parser.add_argument("--mass-size", action="store_true", help="Run for mass+size")
    parser.add_argument("--all", action="store_true", help="Run all 4 main conditions")
    parser.add_argument(
        "--samples", type=int, default=1000, help="Posterior samples (default: 1000)"
    )
    parser.add_argument(
        "--tune", type=int, default=1000, help="Tuning iterations (default: 1000)"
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

    if args.all:
        conditions = ["egress_magnitude", "temporal", "overlap", "mass_size"]
    elif not conditions:
        conditions = ["egress_magnitude"]  # Default

    main(
        conditions_to_run=conditions,
        draws=args.samples,
        tune=args.tune,
        chains=args.chains,
        dry_run=args.dry_run,
        hq_variant=args.hq_variant,
    )
