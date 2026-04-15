#!/usr/bin/env python3
"""Bayesian metacognitive calibration: error x HQ -> confidence.

Model: conf_ij ~ Normal(b0 + b_err*error_z + b_hq*HQ_z + b_int*error_z*HQ_z + u_i, sigma)
Key parameter: beta_error_hq tests whether high-HQ individuals show poorer
error-confidence calibration. Supports per-level and hierarchical approaches.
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

# Crossover conditions (only available for per-level mode)
CROSSOVER_CONDITIONS = {"egress_temporal", "egress_overlap"}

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


def get_condition_configs(include_crossovers=True):
    """
    Return configuration for all conditions.

    Parameters
    ----------
    include_crossovers : bool
        If True, include egress_temporal and egress_overlap crossover conditions.
        Set to False for hierarchical mode (sample sizes too small).

    Returns
    -------
    configs : dict
        Configuration dict keyed by condition name.
    """
    configs = {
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

    if include_crossovers:
        configs["egress_temporal"] = {
            "name": "egress_temporal",
            "subcondition": "egress+temporal",
            "level_col": "temporal",
            "error_col": "error_raw_directional",
            "create_level": lambda d: d,
            "levels": [2, 5],
            "level_labels": ["2 frames", "5 frames"],
            "description": "Egress + Temporal (combined)",
            "fig_subdir": "egress+temporal/bayesian_glmm",
        }
        configs["egress_overlap"] = {
            "name": "egress_overlap",
            "subcondition": "egress+overlap",
            "level_col": "overlap",
            "error_col": "error_raw_directional",
            "create_level": lambda d: d,
            "levels": [0.75, 1.25],
            "level_labels": ["0.75 ratio", "1.25 ratio"],
            "description": "Egress + Overlap (combined)",
            "fig_subdir": "egress+overlap/bayesian_glmm",
        }

    return configs


# DATA PREPARATION (shared by both modes)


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
        Prepared data with HQ_z, error_z (within-level), conf_norm, participant_idx,
        level_idx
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


# SHARED DIAGNOSTICS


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


# PER-LEVEL MODEL (former 12.7)


def build_per_level_metacog_model(level_data, n_participants):
    """
    Build PyMC model for a SINGLE LEVEL.

    Model:
        confidence_ij ~ Normal(mu_ij, sigma)
        mu_ij = beta_0 + beta_error * error_z_ij + beta_hq * HQ_z_i
                + beta_error_hq * error_z_ij * HQ_z_i + u_i
        u_i ~ Normal(0, tau)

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
    coords = {"participant": range(n_participants), "obs": range(len(level_data))}

    with pm.Model(coords=coords) as model:
        # === DATA ===
        error_z_data = pm.Data("error_z", level_data["error_z"].values, dims="obs")
        hq_z_data = pm.Data("hq_z", level_data["HQ_z"].values, dims="obs")
        participant_idx_data = pm.Data(
            "participant_idx", level_data["participant_idx"].values, dims="obs"
        )

        # === FIXED EFFECTS ===
        # Intercept centered at 0.5 (midpoint of normalized confidence)
        beta_intercept = pm.Normal("beta_intercept", mu=0.5, sigma=0.2)
        # Error main effect (calibration: more error -> less confidence)
        beta_error = pm.Normal("beta_error", mu=0, sigma=0.2)
        # HQ main effect on confidence
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=0.1)
        # KEY: Error x HQ interaction (metacognitive moderation)
        beta_error_hq = pm.Normal("beta_error_hq", mu=0, sigma=0.1)

        # === RANDOM INTERCEPT ===
        tau = pm.HalfNormal("tau", sigma=0.1)
        u = pm.Normal("u", mu=0, sigma=tau, dims="participant")

        # === RESIDUAL VARIANCE ===
        sigma = pm.HalfNormal("sigma", sigma=0.2)

        # === LINEAR PREDICTOR ===
        mu = (
            beta_intercept
            + beta_error * error_z_data
            + beta_hq * hq_z_data
            + beta_error_hq * error_z_data * hq_z_data
            + u[participant_idx_data]
        )

        # === LIKELIHOOD ===
        y = pm.Normal(
            "y", mu=mu, sigma=sigma, observed=level_data["conf_norm"].values, dims="obs"
        )

    return model


def sample_per_level_model(model, draws=2000, tune=1000, chains=4, target_accept=0.95):
    """Sample from the posterior distribution for per-level model."""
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


def print_per_level_diagnostics(diagnostics, passed, level_label):
    """Print diagnostic results for a per-level model."""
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


def compute_per_level_posterior(trace):
    """
    Extract posterior samples for all fixed effects from a per-level model.

    Returns
    -------
    posteriors : dict
        Dict of parameter name -> posterior samples array
    summary : dict
        Dict of parameter name -> {mean, std, ci_2.5, ci_97.5, prob_positive}
    """
    posterior = trace.posterior
    params = ["beta_intercept", "beta_error", "beta_hq", "beta_error_hq"]

    posteriors = {}
    summary = {}

    for param in params:
        samples = posterior[param].values.flatten()
        posteriors[param] = samples

        mean = np.mean(samples)
        std = np.std(samples)
        ci_lower, ci_upper = np.percentile(samples, [2.5, 97.5])
        prob_positive = np.mean(samples > 0)

        summary[param] = {
            "mean": mean,
            "std": std,
            "ci_2.5": ci_lower,
            "ci_97.5": ci_upper,
            "prob_positive": prob_positive,
            "prob_negative": 1 - prob_positive,
        }

    return posteriors, summary


def analyze_condition_per_level(
    df,
    hq,
    config,
    draws=2000,
    tune=1000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    hq_variant="HQ_composite",
):
    """
    Run per-level Bayesian GLMM for a single condition.

    For each level, fits a separate model:
        confidence ~ error_z * HQ_z + (1|participant)
    """
    cond_name = config["name"]
    log.info(f"CONDITION: {config['description']} - METACOGNITION (Per-Level)")
    log.info("Model: confidence ~ error_z * HQ_z + (1|participant) per level")

    # Variant-aware output routing
    if hq_variant != "HQ_composite":
        output_dir = OUTPUT_DIR / hq_variant
        fig_subdir = config["fig_subdir"] + f"/{hq_variant}"
    else:
        output_dir = OUTPUT_DIR
        fig_subdir = config["fig_subdir"]

    # Prepare data
    log.info("Preparing data...")
    data, participants, levels = prepare_condition_data(
        df, hq, config, hq_variant=hq_variant
    )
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
        n_part = level_data["participant"].nunique()
        log.info(
            f"{config['level_labels'][i]}: N={len(level_data)}, n_part={n_part}, error_SD={error_sd:.4f}, conf_mean={conf_mean:.4f}, conf_SD={conf_sd:.4f}"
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

        if dry_run:
            log.info("[DRY RUN] Would build and sample model for %s", level_label)
            # Create placeholder results for dry run
            placeholder_summary = {
                param: {
                    "mean": 0,
                    "std": 0,
                    "ci_2.5": 0,
                    "ci_97.5": 0,
                    "prob_positive": 0.5,
                    "prob_negative": 0.5,
                }
                for param in [
                    "beta_intercept",
                    "beta_error",
                    "beta_hq",
                    "beta_error_hq",
                ]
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
            }
            continue

        # Build and sample model
        log.info("Building metacognition model...")
        model = build_per_level_metacog_model(level_data, n_part_level)

        log.info(
            "Sampling posterior (%s draws, %s tune, %s chains)...", draws, tune, chains
        )
        trace = sample_per_level_model(model, draws=draws, tune=tune, chains=chains)

        # Diagnostics
        diagnostics, diag_passed = run_diagnostics(trace)
        print_per_level_diagnostics(diagnostics, diag_passed, level_label)

        # Extract posteriors
        posteriors, summary = compute_per_level_posterior(trace)

        # Print key results
        log.info("Results for %s:", level_label)
        for param in ["beta_error", "beta_hq", "beta_error_hq"]:
            s = summary[param]
            prob_str = f"{s['prob_positive'] * 100:.1f}%"
            if s["prob_positive"] > 0.95 or s["prob_positive"] < 0.05:
                prob_str += " *"
            log.info(
                f"{param:<20}: mean={s['mean']:+.4f}, 95% CI=[{s['ci_2.5']:+.4f}, {s['ci_97.5']:+.4f}], P(b>0)={prob_str}"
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
        }

    if not all_level_results:
        log.info("No levels had sufficient data.")
        return None

    # Print summary table
    log.info(f"METACOGNITION SUMMARY (Per-Level): {config['description']}")
    log.info("Focal parameter: beta_error_hq (Error x HQ interaction)")
    log.info(
        f"{'Level':<15} {'beta_error_hq':>15} {'95% CI':>30} {'P(b>0)':>12} {'N_trials':>10}"
    )

    for i, result in all_level_results.items():
        label = result["level_label"]
        s = result["summary"]["beta_error_hq"]
        prob_str = f"{s['prob_positive'] * 100:.1f}%"
        if s["prob_positive"] > 0.95 or s["prob_positive"] < 0.05:
            prob_str += " *"
        ci_str = f"[{s['ci_2.5']:+.4f}, {s['ci_97.5']:+.4f}]"
        log.info(
            f"{label:<15} {s['mean']:+.4f} {ci_str} {prob_str:>12} {result['n_trials']:>10}"
        )

    # Save and create figures
    if not dry_run:
        fig_dir = FIGURE_BASE / fig_subdir
        fig_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        save_per_level_results(all_level_results, config, output_dir)

        create_per_level_summary_figure(
            all_level_results, config, fig_dir / "bayesian_metacog_summary.png"
        )

        if regression_panels:
            create_per_level_regression_panel(
                data,
                all_level_results,
                config,
                fig_dir / "bayesian_metacog_regression_panel.png",
            )

    return {
        "config": config,
        "level_results": all_level_results,
        "n_trials": len(data),
        "n_participants": n_participants_total,
    }


# PER-LEVEL FIGURES


def create_per_level_summary_figure(level_results, config, output_path):
    """
    Create 2x2 summary figure for per-level metacognition analysis.

    Panel A: Forest plot of error x HQ interaction (beta_error_hq) by level
    Panel B: Forest plot of error main effect (beta_error) by level
    Panel C: Posterior distributions of beta_error_hq overlaid for all levels
    Panel D: P(beta_error_hq > 0) bar chart by level with 95% threshold
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    level_labels = [r["level_label"] for r in level_results.values()]
    n_levels = len(level_labels)
    y_pos = range(n_levels)

    # Generate distinct colors
    cmap = plt.cm.viridis
    colors = [cmap(i / max(n_levels - 1, 1)) for i in range(n_levels)]

    # === Panel A: Forest plot of beta_error_hq (the KEY parameter) ===
    ax = axes[0, 0]
    means = []
    ci_lows = []
    ci_highs = []
    bar_colors = []

    for r in level_results.values():
        s = r["summary"]["beta_error_hq"]
        means.append(s["mean"])
        ci_lows.append(s["mean"] - s["ci_2.5"])
        ci_highs.append(s["ci_97.5"] - s["mean"])
        if s["prob_positive"] > 0.95:
            bar_colors.append("#ef3b2c")  # Red for credible positive
        elif s["prob_positive"] < 0.05:
            bar_colors.append("#4292c6")  # Blue for credible negative
        else:
            bar_colors.append("#999999")  # Gray for non-credible

    ax.barh(
        y_pos,
        means,
        xerr=[ci_lows, ci_highs],
        color=bar_colors,
        edgecolor="black",
        alpha=0.8,
        capsize=5,
    )
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7, linewidth=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(level_labels)
    ax.set_xlabel("Error x HQ Interaction (95% CI)")
    ax.set_title("A. Metacognitive Moderation (red/blue = credible)")

    # Add probability annotations
    for i, r in enumerate(level_results.values()):
        s = r["summary"]["beta_error_hq"]
        prob_str = f"P={s['prob_positive'] * 100:.1f}%"
        x_pos = s["ci_97.5"] + abs(s["ci_97.5"] - s["ci_2.5"]) * 0.1
        ax.text(x_pos, i, prob_str, va="center", fontsize=9)

    # === Panel B: Forest plot of beta_error (calibration strength) ===
    ax = axes[0, 1]
    means_err = []
    ci_lows_err = []
    ci_highs_err = []
    bar_colors_err = []

    for r in level_results.values():
        s = r["summary"]["beta_error"]
        means_err.append(s["mean"])
        ci_lows_err.append(s["mean"] - s["ci_2.5"])
        ci_highs_err.append(s["ci_97.5"] - s["mean"])
        if s["prob_positive"] > 0.95:
            bar_colors_err.append("#ef3b2c")
        elif s["prob_positive"] < 0.05:
            bar_colors_err.append("#4292c6")
        else:
            bar_colors_err.append("#999999")

    ax.barh(
        y_pos,
        means_err,
        xerr=[ci_lows_err, ci_highs_err],
        color=bar_colors_err,
        edgecolor="black",
        alpha=0.8,
        capsize=5,
    )
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.7, linewidth=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(level_labels)
    ax.set_xlabel("Error Main Effect (95% CI)")
    ax.set_title("B. Calibration Strength (error -> confidence)")

    for i, r in enumerate(level_results.values()):
        s = r["summary"]["beta_error"]
        prob_str = f"P={s['prob_positive'] * 100:.1f}%"
        x_pos = s["ci_97.5"] + abs(s["ci_97.5"] - s["ci_2.5"]) * 0.1
        ax.text(x_pos, i, prob_str, va="center", fontsize=9)

    # === Panel C: Posterior distributions of beta_error_hq ===
    ax = axes[1, 0]
    for i, r in enumerate(level_results.values()):
        if r["posteriors"] is not None:
            samples = r["posteriors"]["beta_error_hq"]
            ax.hist(
                samples,
                bins=40,
                alpha=0.5,
                color=colors[i],
                label=r["level_label"],
                density=True,
                edgecolor="black",
                linewidth=0.3,
            )
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=2)
    ax.set_xlabel("Error x HQ Interaction")
    ax.set_ylabel("Density")
    ax.set_title("C. Posterior Distributions (beta_error_hq)")
    ax.legend(loc="upper right", fontsize=8)

    # === Panel D: P(beta_error_hq > 0) bar chart ===
    ax = axes[1, 1]
    probs = [
        r["summary"]["beta_error_hq"]["prob_positive"] for r in level_results.values()
    ]

    x = np.arange(n_levels)
    bar_cols = [
        "#ef3b2c" if p > 0.95 else ("#4292c6" if p < 0.05 else "#999999") for p in probs
    ]
    ax.bar(x, probs, color=bar_cols, edgecolor="black", alpha=0.8)
    ax.axhline(
        y=0.95,
        color="#ef3b2c",
        linestyle="--",
        linewidth=2,
        alpha=0.7,
        label="95% threshold",
    )
    ax.axhline(
        y=0.05,
        color="#4292c6",
        linestyle="--",
        linewidth=2,
        alpha=0.7,
        label="5% threshold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(level_labels, rotation=45, ha="right")
    ax.set_ylabel("P(beta_error_hq > 0)")
    ax.set_title("D. Posterior Probability of Positive Interaction")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=9)

    # Add value annotations
    for i, p in enumerate(probs):
        ax.text(i, p + 0.02, f"{p * 100:.0f}%", ha="center", va="bottom", fontsize=9)

    fig.suptitle(
        f"Bayesian Metacognition (Per-Level): {config['description']}\n"
        f"Model: confidence ~ error_z * HQ_z + (1|participant) per level",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_per_level_regression_panel(data, level_results, config, output_path):
    """
    Create regression panel figure for per-level analysis.

    One subplot per level showing:
    - X-axis = error_z (z-scored error)
    - Y-axis = conf_norm (normalized confidence)
    - Mean regression line with CI band (from posterior samples)
    - Scatter of participant-level means colored by continuous HQ_z
    - Annotation: P(beta_error_hq) value
    """
    n_levels = len(level_results)
    n_cols = min(3, n_levels)
    n_rows = (n_levels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_levels == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    for plot_idx, (level_idx, result) in enumerate(level_results.items()):
        ax = axes[plot_idx]
        level_label = result["level_label"]
        level_data = result["level_data"]
        summary = result["summary"]

        if result["posteriors"] is None:
            # Dry run - show placeholder
            ax.text(
                0.5,
                0.5,
                f"{level_label}\n(dry run)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(level_label)
            continue

        posteriors = result["posteriors"]

        # Compute participant-level means for scatter
        part_means = (
            level_data.groupby("participant")
            .agg({"error_z": "mean", "conf_norm": "mean", "HQ_z": "first"})
            .reset_index()
        )

        # Plot scatter colored by continuous HQ_z
        scatter = ax.scatter(
            part_means["error_z"],
            part_means["conf_norm"],
            c=part_means["HQ_z"],
            cmap="RdBu_r",
            alpha=0.5,
            s=30,
            edgecolors="white",
            linewidths=0.3,
            vmin=-2,
            vmax=2,
            label=None,
        )

        # X range for regression lines
        x_range = np.linspace(
            level_data["error_z"].min(), level_data["error_z"].max(), 100
        )

        # Compute regression line at mean HQ_z (=0) from posterior samples
        beta_intercept_samples = posteriors["beta_intercept"]
        beta_error_samples = posteriors["beta_error"]

        # Mean HQ line (HQ_z=0): slope = beta_error, intercept = beta_intercept
        mean_intercepts = beta_intercept_samples
        mean_slopes = beta_error_samples

        # Generate predicted values for each posterior sample (subsample for efficiency)
        n_samples = min(500, len(mean_intercepts))
        idx_samp = np.random.choice(len(mean_intercepts), n_samples, replace=False)

        y_samples = np.array(
            [mean_intercepts[j] + mean_slopes[j] * x_range for j in idx_samp]
        )
        y_mean = np.mean(y_samples, axis=0)
        y_ci_low = np.percentile(y_samples, 2.5, axis=0)
        y_ci_high = np.percentile(y_samples, 97.5, axis=0)

        # Plot overall regression line
        ax.fill_between(x_range, y_ci_low, y_ci_high, alpha=0.15, color="#2C3E50")
        slope_mean = np.mean(mean_slopes)
        ax.plot(
            x_range,
            y_mean,
            color="#2C3E50",
            linewidth=2.5,
            label=f"Mean (b={slope_mean:+.3f})",
        )

        # Reference lines
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.4, linewidth=1)
        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4, linewidth=1)

        # Annotations
        s = summary["beta_error_hq"]
        prob_str = f"P(b_int>0)={s['prob_positive'] * 100:.1f}%"
        if s["prob_positive"] > 0.95 or s["prob_positive"] < 0.05:
            prob_str += " *"

        ax.text(
            0.05,
            0.95,
            prob_str,
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.set_xlabel("Error (z-scored)", fontsize=10)
        ax.set_ylabel("Confidence (normalized)", fontsize=10)
        ax.set_title(f"{level_label}  (N={result['n_trials']})", fontsize=11)
        ax.legend(loc="lower left", fontsize=8, frameon=True)

    # Hide unused axes
    for j in range(len(level_results), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        f"Metacognitive Calibration (Per-Level): {config['description']}\n"
        f"Error vs Confidence (Bayesian posterior)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# PER-LEVEL OUTPUT


def save_per_level_results(level_results, config, output_dir):
    """Save per-level per-condition results to CSV files."""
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
        }

        # Add all parameter estimates
        for param in ["beta_error", "beta_hq", "beta_error_hq"]:
            s = summary[param]
            row[f"{param}_mean"] = s["mean"]
            row[f"{param}_std"] = s["std"]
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
        output_dir / f"bayesian_metacog_simple_slopes_{cond_name}.csv", index=False
    )
    pd.DataFrame(diag_rows).to_csv(
        output_dir / f"bayesian_metacog_diagnostics_{cond_name}.csv", index=False
    )

    log.info("Saved per-level results for %s", cond_name)


# HIERARCHICAL MODEL (former 12.9)


def build_hierarchical_metacog_model(data, n_participants, n_levels):
    """
    Build PyMC HIERARCHICAL model for metacognition across ALL LEVELS.

    Uses NON-CENTERED parameterization to avoid funnel geometry issues.

    Model:
        confidence_ij ~ Normal(mu_ij, sigma_level[j])
        mu_ij = beta_0 + beta_error * error_z_ij + beta_hq * HQ_z_i
                + beta_error_hq * error_z_ij * HQ_z_i
                + beta_level[j] + beta_error_level[j] * error_z_ij
                + beta_hq_level[j] * HQ_z_i
                + beta_error_hq_level[j] * error_z_ij * HQ_z_i
                + u_i
        u_i ~ Normal(0, tau)

    Hierarchical priors (NON-CENTERED):
        beta_level_raw[j] ~ Normal(0, 1)
        beta_level[j] = sigma_level_intercept * beta_level_raw[j]
        (similarly for other level offsets)

    Parameters
    ----------
    data : DataFrame
        Prepared data with error_z, HQ_z, conf_norm, participant_idx, level_idx
    n_participants : int
        Number of unique participants
    n_levels : int
        Number of manipulation levels

    Returns
    -------
    model : pm.Model
    """
    coords = {
        "level": range(n_levels),
        "participant": range(n_participants),
        "obs": range(len(data)),
    }

    with pm.Model(coords=coords) as model:
        # === DATA ===
        error_z_data = pm.Data("error_z", data["error_z"].values, dims="obs")
        hq_z_data = pm.Data("hq_z", data["HQ_z"].values, dims="obs")
        participant_idx_data = pm.Data(
            "participant_idx", data["participant_idx"].values.astype(int), dims="obs"
        )
        level_idx_data = pm.Data(
            "level_idx", data["level_idx"].values.astype(int), dims="obs"
        )

        # === GLOBAL FIXED EFFECTS ===
        # Intercept centered at 0.5 (midpoint of normalized confidence)
        beta_intercept = pm.Normal("beta_intercept", mu=0.5, sigma=0.2)
        # Error main effect (calibration: more error -> less confidence)
        beta_error = pm.Normal("beta_error", mu=0, sigma=0.2)
        # HQ main effect on confidence
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=0.1)
        # KEY: Global Error x HQ interaction (metacognitive moderation)
        beta_error_hq = pm.Normal("beta_error_hq", mu=0, sigma=0.1)

        # === HIERARCHICAL LEVEL-SPECIFIC EFFECTS (NON-CENTERED PARAMETERIZATION) ===
        # Hyperpriors for shrinkage strength
        sigma_level_intercept = pm.HalfNormal("sigma_level_intercept", sigma=0.1)
        sigma_level_error = pm.HalfNormal("sigma_level_error", sigma=0.05)
        sigma_level_hq = pm.HalfNormal("sigma_level_hq", sigma=0.05)
        sigma_level_error_hq = pm.HalfNormal("sigma_level_error_hq", sigma=0.05)  # KEY

        # Non-centered raw parameters (standard normal)
        beta_level_raw = pm.Normal("beta_level_raw", mu=0, sigma=1, dims="level")
        beta_error_level_raw = pm.Normal(
            "beta_error_level_raw", mu=0, sigma=1, dims="level"
        )
        beta_hq_level_raw = pm.Normal("beta_hq_level_raw", mu=0, sigma=1, dims="level")
        beta_error_hq_level_raw = pm.Normal(
            "beta_error_hq_level_raw", mu=0, sigma=1, dims="level"
        )

        # Transform to actual level offsets
        beta_level = pm.Deterministic(
            "beta_level", sigma_level_intercept * beta_level_raw, dims="level"
        )
        beta_error_level = pm.Deterministic(
            "beta_error_level", sigma_level_error * beta_error_level_raw, dims="level"
        )
        beta_hq_level = pm.Deterministic(
            "beta_hq_level", sigma_level_hq * beta_hq_level_raw, dims="level"
        )
        beta_error_hq_level = pm.Deterministic(
            "beta_error_hq_level",
            sigma_level_error_hq * beta_error_hq_level_raw,
            dims="level",
        )

        # === RANDOM INTERCEPT (PARTICIPANT) - NON-CENTERED ===
        tau = pm.HalfNormal("tau", sigma=0.1)
        u_raw = pm.Normal("u_raw", mu=0, sigma=1, dims="participant")
        u = pm.Deterministic("u", tau * u_raw, dims="participant")

        # === LEVEL-SPECIFIC RESIDUAL VARIANCE (matching 12.5 pattern) ===
        sigma = pm.HalfNormal("sigma", sigma=0.2, dims="level")

        # === LINEAR PREDICTOR ===
        mu = (
            beta_intercept
            + beta_error * error_z_data
            + beta_hq * hq_z_data
            + beta_error_hq * error_z_data * hq_z_data
            + beta_level[level_idx_data]
            + beta_error_level[level_idx_data] * error_z_data
            + beta_hq_level[level_idx_data] * hq_z_data
            + beta_error_hq_level[level_idx_data] * error_z_data * hq_z_data
            + u[participant_idx_data]
        )

        # === LIKELIHOOD ===
        y = pm.Normal(
            "y",
            mu=mu,
            sigma=sigma[level_idx_data],
            observed=data["conf_norm"].values,
            dims="obs",
        )

    return model


def sample_hierarchical_model(
    model, draws=2000, tune=2000, chains=4, target_accept=0.99
):
    """Sample from the posterior distribution with high target_accept for hierarchical model."""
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


def print_hierarchical_diagnostics(diagnostics, passed):
    """Print diagnostic results for hierarchical model."""
    log.info("MCMC DIAGNOSTICS")

    status = "PASS" if passed else "ISSUES DETECTED"
    log.info("Overall: %s", status)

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


def compute_hierarchical_posteriors(trace, n_levels):
    """
    Extract posterior samples for all parameters from hierarchical model.

    Level-specific Error x HQ interaction = beta_error_hq + beta_error_hq_level[j]

    Returns
    -------
    posteriors : dict
        Dict of parameter name -> posterior samples
    level_results : list of dict
        Per-level summary with total interaction estimates
    global_summary : dict
        Global parameter summary
    """
    posterior = trace.posterior

    # Global parameters
    beta_intercept = posterior["beta_intercept"].values.flatten()
    beta_error = posterior["beta_error"].values.flatten()
    beta_hq = posterior["beta_hq"].values.flatten()
    beta_error_hq = posterior["beta_error_hq"].values.flatten()

    # Level-specific offsets (shape: chains x draws x levels)
    beta_error_hq_level = posterior["beta_error_hq_level"].values
    beta_error_hq_level_flat = beta_error_hq_level.reshape(-1, n_levels)

    # Level-specific error slope offsets
    beta_error_level = posterior["beta_error_level"].values
    beta_error_level_flat = beta_error_level.reshape(-1, n_levels)

    # Hyperpriors
    sigma_level_error_hq = posterior["sigma_level_error_hq"].values.flatten()
    sigma_level_error = posterior["sigma_level_error"].values.flatten()

    # Compute global summary
    global_summary = {}
    for name, samples in [
        ("beta_intercept", beta_intercept),
        ("beta_error", beta_error),
        ("beta_hq", beta_hq),
        ("beta_error_hq", beta_error_hq),
        ("sigma_level_error_hq", sigma_level_error_hq),
        ("sigma_level_error", sigma_level_error),
    ]:
        global_summary[name] = {
            "mean": np.mean(samples),
            "std": np.std(samples),
            "ci_2.5": np.percentile(samples, 2.5),
            "ci_97.5": np.percentile(samples, 97.5),
            "prob_positive": np.mean(samples > 0),
        }

    # Compute per-level total interaction: beta_error_hq + beta_error_hq_level[j]
    level_results = []
    for j in range(n_levels):
        offset_samples = beta_error_hq_level_flat[:, j]
        total_samples = beta_error_hq + offset_samples

        level_results.append(
            {
                "level_idx": j,
                "offset_mean": np.mean(offset_samples),
                "offset_std": np.std(offset_samples),
                "offset_ci_2.5": np.percentile(offset_samples, 2.5),
                "offset_ci_97.5": np.percentile(offset_samples, 97.5),
                "total_mean": np.mean(total_samples),
                "total_std": np.std(total_samples),
                "total_ci_2.5": np.percentile(total_samples, 2.5),
                "total_ci_97.5": np.percentile(total_samples, 97.5),
                "total_prob_positive": np.mean(total_samples > 0),
                "total_samples": total_samples,  # Store for plotting
            }
        )

    # Compute per-level total error slope: beta_error + beta_error_level[j]
    error_slope_results = []
    for j in range(n_levels):
        offset = beta_error_level_flat[:, j]
        total = beta_error + offset
        error_slope_results.append(
            {
                "level_idx": j,
                "offset_mean": np.mean(offset),
                "offset_std": np.std(offset),
                "offset_ci_2.5": np.percentile(offset, 2.5),
                "offset_ci_97.5": np.percentile(offset, 97.5),
                "total_mean": np.mean(total),
                "total_std": np.std(total),
                "total_ci_2.5": np.percentile(total, 2.5),
                "total_ci_97.5": np.percentile(total, 97.5),
                "total_prob_negative": float(np.mean(total < 0)),
                "total_samples": total,
            }
        )

    posteriors = {
        "beta_intercept": beta_intercept,
        "beta_error": beta_error,
        "beta_hq": beta_hq,
        "beta_error_hq": beta_error_hq,
        "beta_error_hq_level": beta_error_hq_level_flat,
        "beta_error_level": beta_error_level_flat,
        "sigma_level_error_hq": sigma_level_error_hq,
        "sigma_level_error": sigma_level_error,
    }

    return posteriors, level_results, global_summary, error_slope_results


def extract_sigma_posterior(trace, n_levels):
    """Extract level-specific sigma estimates from hierarchical model."""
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


# SHRINKAGE COMPARISON (hierarchical vs per-level)


def load_per_level_estimates(cond_name, output_dir=None):
    """
    Load per-level estimates from previously saved per-level results for shrinkage comparison.

    Returns None if CSVs not found.
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    csv_path = output_dir / f"bayesian_metacog_simple_slopes_{cond_name}.csv"
    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    if "beta_error_hq_mean" not in df.columns:
        return None

    return df


def compute_shrinkage(hierarchical_results, per_level_df, config):
    """
    Compare hierarchical vs per-level estimates to quantify shrinkage.

    Shrinkage = (per_level - hierarchical) / per_level
    Positive shrinkage means hierarchical estimate is pulled toward zero.
    """
    if per_level_df is None:
        return None

    levels = config["levels"]
    level_labels = config["level_labels"]

    rows = []
    for j, result in enumerate(hierarchical_results):
        level = levels[j]
        label = level_labels[j]

        # Get per-level estimate
        per_level_row = per_level_df[per_level_df["level"] == level]
        if len(per_level_row) == 0:
            continue

        per_level_mean = per_level_row["beta_error_hq_mean"].values[0]
        per_level_ci_low = per_level_row["beta_error_hq_ci_2.5"].values[0]
        per_level_ci_high = per_level_row["beta_error_hq_ci_97.5"].values[0]
        per_level_prob = per_level_row["beta_error_hq_prob_positive"].values[0]

        hierarchical_mean = result["total_mean"]
        hierarchical_ci_low = result["total_ci_2.5"]
        hierarchical_ci_high = result["total_ci_97.5"]
        hierarchical_prob = result["total_prob_positive"]

        # Shrinkage toward zero
        if abs(per_level_mean) > 0.0001:
            shrinkage_pct = 100 * (1 - abs(hierarchical_mean) / abs(per_level_mean))
        else:
            shrinkage_pct = 0

        rows.append(
            {
                "level": level,
                "level_label": label,
                "per_level_mean": per_level_mean,
                "per_level_ci_2.5": per_level_ci_low,
                "per_level_ci_97.5": per_level_ci_high,
                "per_level_prob_positive": per_level_prob,
                "hierarchical_mean": hierarchical_mean,
                "hierarchical_ci_2.5": hierarchical_ci_low,
                "hierarchical_ci_97.5": hierarchical_ci_high,
                "hierarchical_prob_positive": hierarchical_prob,
                "shrinkage_pct": shrinkage_pct,
            }
        )

    return pd.DataFrame(rows) if rows else None


def analyze_condition_hierarchical(
    df,
    hq,
    config,
    draws=2000,
    tune=2000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    hq_variant="HQ_composite",
):
    """
    Run SINGLE hierarchical Bayesian GLMM for a condition.

    Unlike per-level mode which fits separate models per level, this fits ONE model
    with level as a hierarchical factor providing partial pooling.
    """
    cond_name = config["name"]
    log.info(f"CONDITION: {config['description']} - HIERARCHICAL METACOGNITION")
    log.info(
        "Model: confidence ~ error_z * HQ_z + (level-specific offsets) + (1|participant)"
    )

    # Variant-aware output routing
    if hq_variant != "HQ_composite":
        output_dir = OUTPUT_DIR / hq_variant
        fig_subdir = config["fig_subdir"] + f"/{hq_variant}"
    else:
        output_dir = OUTPUT_DIR
        fig_subdir = config["fig_subdir"]

    # Prepare data
    log.info("Preparing data...")
    data, participants, levels = prepare_condition_data(
        df, hq, config, hq_variant=hq_variant
    )
    n_participants = len(participants)
    n_levels = len(levels)

    log.info(
        f"Total trials: {len(data)}, Participants: {n_participants}, Levels: {n_levels}"
    )

    if len(data) < 100:
        log.info("Skipping: insufficient data")
        return None

    # Print data structure
    log.info("Observed data structure per level:")
    for i, level in enumerate(levels):
        level_data = data[data["level_idx"] == i]
        error_sd = level_data["error_raw"].std()
        conf_mean = level_data["conf_norm"].mean()
        conf_sd = level_data["conf_norm"].std()
        n_part = level_data["participant"].nunique()
        log.info(
            f"{config['level_labels'][i]}: N={len(level_data)}, n_part={n_part}, error_SD={error_sd:.4f}, conf_mean={conf_mean:.4f}, conf_SD={conf_sd:.4f}"
        )

    if dry_run:
        log.info(
            "[DRY RUN] Would build and sample hierarchical model for %s", cond_name
        )
        log.info("- %s levels as hierarchical factor", n_levels)
        log.info("- %s participants with random intercepts", n_participants)
        log.info(f"- {len(data)} total observations")
        return {
            "config": config,
            "level_results": [],
            "error_slope_results": [],
            "global_summary": {},
            "posteriors": None,
            "diagnostics": {},
            "n_trials": len(data),
            "n_participants": n_participants,
            "data": data,
            "dry_run": True,
        }

    # Build and sample hierarchical model
    log.info("Building hierarchical metacognition model...")
    model = build_hierarchical_metacog_model(data, n_participants, n_levels)

    log.info(
        "Sampling posterior (%s draws, %s tune, %s chains)...", draws, tune, chains
    )
    trace = sample_hierarchical_model(model, draws=draws, tune=tune, chains=chains)

    # Diagnostics
    diagnostics, diag_passed = run_diagnostics(trace)
    print_hierarchical_diagnostics(diagnostics, diag_passed)

    # Extract posteriors
    posteriors, level_results, global_summary, error_slope_results = (
        compute_hierarchical_posteriors(trace, n_levels)
    )
    sigma_df = extract_sigma_posterior(trace, n_levels)

    # Print global results
    log.info("GLOBAL PARAMETER ESTIMATES")
    for param in ["beta_error", "beta_hq", "beta_error_hq", "sigma_level_error_hq", "sigma_level_error"]:
        s = global_summary[param]
        prob_str = f"{s['prob_positive'] * 100:.1f}%"
        log.info(
            f"{param:<25}: mean={s['mean']:+.4f}, 95% CI=[{s['ci_2.5']:+.4f}, {s['ci_97.5']:+.4f}], P(b>0)={prob_str}"
        )

    # Print per-level results
    log.info("LEVEL-SPECIFIC Error x HQ INTERACTION (Total = global + offset)")
    log.info(
        f"{'Level':<15} {'Total Mean':>12} {'95% CI':>30} {'P(>0)':>12} {'Credible':>10}"
    )

    for j, result in enumerate(level_results):
        label = config["level_labels"][j]
        ci_str = f"[{result['total_ci_2.5']:+.4f}, {result['total_ci_97.5']:+.4f}]"
        prob = result["total_prob_positive"]
        prob_str = f"{prob * 100:.1f}%"
        credible = "YES" if prob > 0.95 or prob < 0.05 else "no"
        if credible == "YES":
            prob_str += " *"
        log.info(
            f"{label:<15} {result['total_mean']:+.4f} {ci_str} {prob_str:>12} {credible:>10}"
        )

    # Print per-level error -> confidence slopes
    log.info("LEVEL-SPECIFIC ERROR -> CONFIDENCE SLOPE (Total = beta_error + beta_error_level[j])")
    log.info(
        f"{'Level':<15} {'Total Mean':>12} {'95% CI':>30} {'P(<0)':>12} {'Credible':>10}"
    )

    for j, result in enumerate(error_slope_results):
        label = config["level_labels"][j]
        ci_str = f"[{result['total_ci_2.5']:+.4f}, {result['total_ci_97.5']:+.4f}]"
        prob_neg = result["total_prob_negative"]
        prob_str = f"{prob_neg * 100:.1f}%"
        credible = "YES" if prob_neg > 0.95 or prob_neg < 0.05 else "no"
        if credible == "YES":
            prob_str += " *"
        log.info(
            f"{label:<15} {result['total_mean']:+.4f} {ci_str} {prob_str:>12} {credible:>10}"
        )

    # Shrinkage comparison with per-level estimates
    per_level_df = load_per_level_estimates(cond_name, output_dir=output_dir)
    shrinkage_df = compute_shrinkage(level_results, per_level_df, config)

    if shrinkage_df is not None:
        log.info("SHRINKAGE COMPARISON: Hierarchical vs Per-Level")
        log.info(
            f"{'Level':<15} {'Per-Level':>12} {'Hierarchical':>14} {'Shrinkage':>12}"
        )

        for _, row in shrinkage_df.iterrows():
            log.info(
                f"{row['level_label']:<15} {row['per_level_mean']:+.4f} {row['hierarchical_mean']:+.4f} {row['shrinkage_pct']:+.1f}%"
            )
    else:
        log.info("[INFO] Per-level estimates not found - skipping shrinkage comparison")
        log.info("Run with --per-level first to enable shrinkage comparison.")
        shrinkage_df = None

    # Save and create figures
    fig_dir = FIGURE_BASE / fig_subdir
    fig_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_hierarchical_results(
        level_results,
        global_summary,
        sigma_df,
        diagnostics,
        shrinkage_df,
        config,
        output_dir,
        error_slope_results=error_slope_results,
    )

    create_hierarchical_forest_plot(
        level_results,
        global_summary,
        config,
        fig_dir / "hierarchical_metacog_forest.png",
    )

    create_hierarchical_trace_plot(
        trace, config, fig_dir / "hierarchical_metacog_trace.png"
    )

    if shrinkage_df is not None:
        create_shrinkage_plot(
            shrinkage_df, config, fig_dir / "hierarchical_metacog_shrinkage.png"
        )

    if regression_panels:
        create_hierarchical_regression_panel(
            data,
            posteriors,
            level_results,
            config,
            fig_dir / "hierarchical_metacog_regression_panel.png",
        )

    return {
        "config": config,
        "level_results": level_results,
        "error_slope_results": error_slope_results,
        "global_summary": global_summary,
        "posteriors": posteriors,
        "diagnostics": diagnostics,
        "diag_passed": diag_passed,
        "shrinkage_df": shrinkage_df,
        "n_trials": len(data),
        "n_participants": n_participants,
        "data": data,
        "dry_run": False,
    }


# HIERARCHICAL FIGURES


def create_hierarchical_forest_plot(level_results, global_summary, config, output_path):
    """
    Create forest plot of level-specific Error x HQ estimates.

    Shows:
    - Global beta_error_hq estimate at top
    - Level-specific total estimates (global + offset)
    - Credible intervals
    - Reference line at zero
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    level_labels = config["level_labels"]
    n_levels = len(level_labels)

    # Y positions: global at top, then levels
    y_labels = ["Global"] + level_labels
    y_pos = list(range(len(y_labels)))

    # Colors: red for credible positive, blue for credible negative, gray otherwise
    means = []
    ci_lows = []
    ci_highs = []
    colors = []

    # Global estimate
    g = global_summary["beta_error_hq"]
    means.append(g["mean"])
    ci_lows.append(g["mean"] - g["ci_2.5"])
    ci_highs.append(g["ci_97.5"] - g["mean"])
    if g["prob_positive"] > 0.95:
        colors.append("#ef3b2c")
    elif g["prob_positive"] < 0.05:
        colors.append("#4292c6")
    else:
        colors.append("#333333")

    # Level-specific estimates
    for result in level_results:
        means.append(result["total_mean"])
        ci_lows.append(result["total_mean"] - result["total_ci_2.5"])
        ci_highs.append(result["total_ci_97.5"] - result["total_mean"])
        prob = result["total_prob_positive"]
        if prob > 0.95:
            colors.append("#ef3b2c")
        elif prob < 0.05:
            colors.append("#4292c6")
        else:
            colors.append("#999999")

    # Plot horizontal bars
    ax.barh(
        y_pos,
        means,
        xerr=[ci_lows, ci_highs],
        color=colors,
        edgecolor="black",
        alpha=0.8,
        capsize=5,
        height=0.6,
    )

    # Reference line at zero
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=2, alpha=0.7)

    # Horizontal line separating global from levels
    ax.axhline(y=0.5, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    # Labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Error x HQ Interaction (95% CI)", fontsize=11)
    ax.set_title(
        f"Hierarchical Metacognition: {config['description']}\n"
        f"Level-specific Error x HQ estimates (red = P > 95%, blue = P < 5%)",
        fontsize=12,
        fontweight="bold",
    )

    # Add probability annotations
    for i, (mean, prob) in enumerate(
        [(g["prob_positive"], g["prob_positive"])]
        + [(r["total_prob_positive"], r["total_prob_positive"]) for r in level_results]
    ):
        ci_high = ci_highs[i]
        mean_val = means[i]
        x_pos = mean_val + ci_high + 0.01
        prob_str = f"P={prob * 100:.1f}%"
        ax.text(x_pos, i, prob_str, va="center", fontsize=9)

    ax.invert_yaxis()  # Global at top
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_hierarchical_trace_plot(trace, config, output_path):
    """Create trace plots for key parameters of hierarchical model."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    params = ["beta_error_hq", "sigma_level_error_hq", "beta_error", "beta_hq"]
    titles = [
        "Global Error x HQ",
        "Hyperprior SD (level variation)",
        "Global Error Effect",
        "Global HQ Effect",
    ]

    for ax, param, title in zip(axes.flatten(), params, titles):
        samples = trace.posterior[param].values.flatten()
        ax.plot(samples, alpha=0.5, linewidth=0.5)
        ax.axhline(y=np.mean(samples), color="red", linewidth=2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(param)

    fig.suptitle(
        f"Trace Plots: {config['description']}", fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_shrinkage_plot(shrinkage_df, config, output_path):
    """
    Create shrinkage comparison plot.

    Shows per-level vs hierarchical estimates with connecting lines.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    n_levels = len(shrinkage_df)
    y_pos = np.arange(n_levels)

    # Per-level estimates in blue
    ax.errorbar(
        shrinkage_df["per_level_mean"],
        y_pos - 0.1,
        xerr=[
            shrinkage_df["per_level_mean"] - shrinkage_df["per_level_ci_2.5"],
            shrinkage_df["per_level_ci_97.5"] - shrinkage_df["per_level_mean"],
        ],
        fmt="o",
        color="#4292c6",
        capsize=5,
        markersize=8,
        label="Per-Level",
        linewidth=2,
    )

    # Hierarchical estimates in red
    ax.errorbar(
        shrinkage_df["hierarchical_mean"],
        y_pos + 0.1,
        xerr=[
            shrinkage_df["hierarchical_mean"] - shrinkage_df["hierarchical_ci_2.5"],
            shrinkage_df["hierarchical_ci_97.5"] - shrinkage_df["hierarchical_mean"],
        ],
        fmt="s",
        color="#ef3b2c",
        capsize=5,
        markersize=8,
        label="Hierarchical",
        linewidth=2,
    )

    # Connecting lines to show shrinkage
    for i, row in shrinkage_df.iterrows():
        ax.plot(
            [row["per_level_mean"], row["hierarchical_mean"]],
            [i - 0.1, i + 0.1],
            "k--",
            alpha=0.4,
            linewidth=1,
        )

    # Reference line
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=2, alpha=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(shrinkage_df["level_label"])
    ax.set_xlabel("Error x HQ Interaction (95% CI)", fontsize=11)
    ax.set_title(
        f"Shrinkage Comparison: {config['description']}\n"
        f"Hierarchical estimates pulled toward global mean (partial pooling)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=10)

    # Add shrinkage percentage annotations
    for i, row in shrinkage_df.iterrows():
        mid_x = (row["per_level_mean"] + row["hierarchical_mean"]) / 2
        ax.text(
            mid_x,
            i + 0.25,
            f"{row['shrinkage_pct']:+.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="gray",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_hierarchical_regression_panel(
    data, posteriors, level_results, config, output_path
):
    """
    Create regression panel showing Error vs Confidence at each level.

    Uses hierarchical posterior estimates for lines and CI bands.
    """
    levels = config["levels"]
    level_labels = config["level_labels"]
    n_levels = len(levels)

    n_cols = min(3, n_levels)
    n_rows = (n_levels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_levels == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    for j in range(n_levels):
        ax = axes[j]
        label = level_labels[j]
        result = level_results[j]

        level_data = data[data["level_idx"] == j]

        if len(level_data) == 0:
            ax.text(
                0.5,
                0.5,
                f"{label}\n(no data)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(label)
            continue

        # Compute participant-level means for scatter
        part_means = (
            level_data.groupby("participant")
            .agg({"error_z": "mean", "conf_norm": "mean", "HQ_z": "first"})
            .reset_index()
        )

        # Plot scatter colored by continuous HQ_z
        ax.scatter(
            part_means["error_z"],
            part_means["conf_norm"],
            c=part_means["HQ_z"],
            cmap="RdBu_r",
            alpha=0.5,
            s=30,
            edgecolors="white",
            linewidths=0.3,
            vmin=-2,
            vmax=2,
        )

        # X range for regression lines
        x_range = np.linspace(
            level_data["error_z"].min(), level_data["error_z"].max(), 100
        )

        # Get posterior samples for this level
        # Total effect = global + level offset
        beta_intercept_h = posteriors["beta_intercept"]
        beta_error_h = posteriors["beta_error"]

        # Compute regression line at mean HQ_z (=0) from posterior samples
        mean_intercepts = beta_intercept_h
        mean_slopes = beta_error_h

        # Generate predicted values (subsample for efficiency)
        n_samples = min(500, len(mean_intercepts))
        idx_samp = np.random.choice(len(mean_intercepts), n_samples, replace=False)

        y_samples = np.array(
            [mean_intercepts[k] + mean_slopes[k] * x_range for k in idx_samp]
        )
        y_mean = np.mean(y_samples, axis=0)
        y_ci_low = np.percentile(y_samples, 2.5, axis=0)
        y_ci_high = np.percentile(y_samples, 97.5, axis=0)

        # Plot overall regression line
        ax.fill_between(x_range, y_ci_low, y_ci_high, alpha=0.15, color="#2C3E50")
        slope_mean = np.mean(mean_slopes)
        ax.plot(
            x_range,
            y_mean,
            color="#2C3E50",
            linewidth=2.5,
            label=f"Mean (b={slope_mean:+.3f})",
        )

        # Reference lines
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.4, linewidth=1)
        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4, linewidth=1)

        # Annotations
        prob = result["total_prob_positive"]
        prob_str = f"P(b_int>0)={prob * 100:.1f}%"
        if prob > 0.95 or prob < 0.05:
            prob_str += " *"

        ax.text(
            0.05,
            0.95,
            prob_str,
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.set_xlabel("Error (z-scored)", fontsize=10)
        ax.set_ylabel("Confidence (normalized)", fontsize=10)
        ax.set_title(f"{label}  (N={len(level_data)})", fontsize=11)
        ax.legend(loc="lower left", fontsize=8, frameon=True)

    # Hide unused axes
    for k in range(n_levels, len(axes)):
        axes[k].set_visible(False)

    fig.suptitle(
        f"Hierarchical Metacognition: {config['description']}\n"
        f"Error vs Confidence (partial pooling)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# HIERARCHICAL OUTPUT


def save_hierarchical_results(
    level_results,
    global_summary,
    sigma_df,
    diagnostics,
    shrinkage_df,
    config,
    output_dir,
    error_slope_results=None,
):
    """Save hierarchical per-condition results to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cond_name = config["name"]
    levels = config["levels"]
    level_labels = config["level_labels"]

    # Per-level summary
    rows = []
    for j, result in enumerate(level_results):
        rows.append(
            {
                "condition": cond_name,
                "level": levels[j],
                "level_label": level_labels[j],
                "offset_mean": result["offset_mean"],
                "offset_std": result["offset_std"],
                "offset_ci_2.5": result["offset_ci_2.5"],
                "offset_ci_97.5": result["offset_ci_97.5"],
                "total_mean": result["total_mean"],
                "total_std": result["total_std"],
                "total_ci_2.5": result["total_ci_2.5"],
                "total_ci_97.5": result["total_ci_97.5"],
                "total_prob_positive": result["total_prob_positive"],
                "credible": result["total_prob_positive"] > 0.95
                or result["total_prob_positive"] < 0.05,
            }
        )

    pd.DataFrame(rows).to_csv(
        output_dir / f"bayesian_hierarchical_metacog_{cond_name}.csv", index=False
    )

    # Error -> confidence slopes by level
    if error_slope_results is not None:
        slope_rows = []
        for j, result in enumerate(error_slope_results):
            slope_rows.append(
                {
                    "condition": cond_name,
                    "level": levels[j],
                    "level_label": level_labels[j],
                    "offset_mean": result["offset_mean"],
                    "offset_std": result["offset_std"],
                    "offset_ci_2.5": result["offset_ci_2.5"],
                    "offset_ci_97.5": result["offset_ci_97.5"],
                    "total_mean": result["total_mean"],
                    "total_std": result["total_std"],
                    "total_ci_2.5": result["total_ci_2.5"],
                    "total_ci_97.5": result["total_ci_97.5"],
                    "total_prob_negative": result["total_prob_negative"],
                    "credible": result["total_prob_negative"] > 0.95
                    or result["total_prob_negative"] < 0.05,
                }
            )
        pd.DataFrame(slope_rows).to_csv(
            output_dir / f"bayesian_hierarchical_metacog_error_slopes_{cond_name}.csv",
            index=False,
        )
        log.info(
            "Saved error slopes: %s",
            output_dir / f"bayesian_hierarchical_metacog_error_slopes_{cond_name}.csv",
        )

    # Global summary
    global_rows = []
    for param, summary in global_summary.items():
        global_rows.append(
            {
                "condition": cond_name,
                "parameter": param,
                "mean": summary["mean"],
                "std": summary["std"],
                "ci_2.5": summary["ci_2.5"],
                "ci_97.5": summary["ci_97.5"],
                "prob_positive": summary["prob_positive"],
            }
        )

    pd.DataFrame(global_rows).to_csv(
        output_dir / f"bayesian_hierarchical_metacog_global_{cond_name}.csv",
        index=False,
    )

    # Sigma by level
    sigma_out = sigma_df.copy()
    sigma_out["level"] = [levels[int(i)] for i in sigma_out["level_idx"]]
    sigma_out["level_label"] = [level_labels[int(i)] for i in sigma_out["level_idx"]]
    sigma_out["condition"] = cond_name
    sigma_out.to_csv(
        output_dir / f"bayesian_hierarchical_metacog_sigma_{cond_name}.csv", index=False
    )

    # Diagnostics
    diag_df = pd.DataFrame([diagnostics])
    diag_df["condition"] = cond_name
    diag_df.to_csv(
        output_dir / f"bayesian_hierarchical_metacog_diagnostics_{cond_name}.csv",
        index=False,
    )

    # Shrinkage comparison (if available)
    if shrinkage_df is not None:
        shrinkage_df["condition"] = cond_name
        shrinkage_df.to_csv(
            output_dir / f"bayesian_hierarchical_metacog_shrinkage_{cond_name}.csv",
            index=False,
        )

    log.info("Saved hierarchical results for %s", cond_name)


# MAIN FUNCTIONS


def main_per_level(
    conditions_to_run=None,
    draws=2000,
    tune=1000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    hq_variant="HQ_composite",
):
    """Main analysis function for per-level mode."""
    log.info("12.6 BAYESIAN METACOGNITION (Per-Level Mode)")
    log.info("Model: confidence ~ error_z * HQ_z + (1|participant) per level")
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s (sensitivity analysis)", hq_variant)
    log.info("Sampling: %s draws, %s tune, %s chains", draws, tune, chains)

    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    # Get configs (include crossovers for per-level)
    all_configs = get_condition_configs(include_crossovers=True)

    if conditions_to_run is None:
        conditions_to_run = ["egress_magnitude"]  # Default

    configs = {k: v for k, v in all_configs.items() if k in conditions_to_run}

    if not configs:
        log.info("No valid conditions specified.")
        return

    all_results = {}

    for cond_name, config in configs.items():
        result = analyze_condition_per_level(
            df,
            hq,
            config,
            draws=draws,
            tune=tune,
            chains=chains,
            dry_run=dry_run,
            regression_panels=regression_panels,
            hq_variant=hq_variant,
        )
        if result:
            all_results[cond_name] = result

    # Final cross-condition summary
    log.info("FINAL SUMMARY: ALL CONDITIONS - PER-LEVEL METACOGNITION")
    log.info("Focal parameter: beta_error_hq (Error x HQ interaction)")

    summary_rows = []
    for cond_name, result in all_results.items():
        config = result["config"]
        level_results = result["level_results"]

        for level_idx, lr in level_results.items():
            s = lr["summary"]["beta_error_hq"]
            s_error = lr["summary"]["beta_error"]

            summary_rows.append(
                {
                    "condition": cond_name,
                    "level": lr["level"],
                    "level_label": lr["level_label"],
                    "n_trials": lr["n_trials"],
                    "n_participants": lr["n_participants"],
                    "beta_error_hq_mean": s["mean"],
                    "beta_error_hq_ci_2.5": s["ci_2.5"],
                    "beta_error_hq_ci_97.5": s["ci_97.5"],
                    "beta_error_hq_prob_positive": s["prob_positive"],
                    "beta_error_hq_credible": s["prob_positive"] > 0.95
                    or s["prob_positive"] < 0.05,
                    "beta_error_mean": s_error["mean"],
                    "beta_error_prob_positive": s_error["prob_positive"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)

    log.info(
        f"{'Condition':<20} {'Level':<15} {'beta_error_hq':>15} {'P(b>0)':>12} {'Credible':>10}"
    )

    for _, row in summary_df.iterrows():
        prob_str = f"{row['beta_error_hq_prob_positive'] * 100:.1f}%"
        if row["beta_error_hq_credible"]:
            prob_str += "*"
        cred_str = "YES" if row["beta_error_hq_credible"] else "no"
        log.info(
            f"{row['condition']:<20} {row['level_label']:<15} {row['beta_error_hq_mean']:+.4f} {prob_str:>12} {cred_str:>10}"
        )

    # Save combined summary
    if not dry_run:
        if hq_variant != "HQ_composite":
            summary_output_dir = OUTPUT_DIR / hq_variant
        else:
            summary_output_dir = OUTPUT_DIR
        summary_output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(
            summary_output_dir / "bayesian_metacog_all_conditions_summary.csv",
            index=False,
        )
        log.info(
            "Saved: %s",
            summary_output_dir / "bayesian_metacog_all_conditions_summary.csv",
        )

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")
    return all_results


def main_hierarchical(
    conditions_to_run=None,
    draws=2000,
    tune=2000,
    chains=4,
    dry_run=False,
    regression_panels=False,
    hq_variant="HQ_composite",
):
    """Main analysis function for hierarchical mode."""
    log.info("12.6 BAYESIAN METACOGNITION (Hierarchical Mode)")
    log.info(
        "Model: confidence ~ error_z * HQ_z + (level-specific offsets) + (1|participant)"
    )
    log.info("Key innovation: Partial pooling across levels via hierarchical priors")
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s (sensitivity analysis)", hq_variant)
    log.info("Sampling: %s draws, %s tune, %s chains", draws, tune, chains)

    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    log.info(f"Loaded {len(df)} trials, {df['participant'].nunique()} participants")

    # Get configs (no crossovers for hierarchical)
    all_configs = get_condition_configs(include_crossovers=False)

    if conditions_to_run is None:
        conditions_to_run = ["temporal"]  # Default to fastest

    configs = {k: v for k, v in all_configs.items() if k in conditions_to_run}

    if not configs:
        log.info("No valid conditions specified.")
        return

    all_results = {}

    for cond_name, config in configs.items():
        result = analyze_condition_hierarchical(
            df,
            hq,
            config,
            draws=draws,
            tune=tune,
            chains=chains,
            dry_run=dry_run,
            regression_panels=regression_panels,
            hq_variant=hq_variant,
        )
        if result:
            all_results[cond_name] = result

    # Final summary
    log.info("FINAL SUMMARY: ALL CONDITIONS - HIERARCHICAL METACOGNITION")
    log.info("Focal parameter: Total Error x HQ interaction per level")

    summary_rows = []
    for cond_name, result in all_results.items():
        if result.get("dry_run"):
            log.info("%s: [DRY RUN]", cond_name)
            continue

        config = result["config"]
        level_results = result["level_results"]
        global_summary = result["global_summary"]

        log.info("%s:", cond_name)
        log.info(
            f"Global Error x HQ: {global_summary['beta_error_hq']['mean']:+.4f} (P={global_summary['beta_error_hq']['prob_positive'] * 100:.1f}%)"
        )
        log.info(
            f"sigma_level_error_hq: {global_summary['sigma_level_error_hq']['mean']:.4f}"
        )

        for j, lr in enumerate(level_results):
            label = config["level_labels"][j]
            level = config["levels"][j]
            prob = lr["total_prob_positive"]
            credible = "YES" if prob > 0.95 or prob < 0.05 else "no"

            summary_rows.append(
                {
                    "condition": cond_name,
                    "level": level,
                    "level_label": label,
                    "total_mean": lr["total_mean"],
                    "total_ci_2.5": lr["total_ci_2.5"],
                    "total_ci_97.5": lr["total_ci_97.5"],
                    "total_prob_positive": prob,
                    "credible": credible == "YES",
                }
            )

            log.info(
                f"{label}: {lr['total_mean']:+.4f} [P={prob * 100:.1f}%] {credible}"
            )

    if summary_rows and not dry_run:
        summary_df = pd.DataFrame(summary_rows)
        if hq_variant != "HQ_composite":
            summary_output_dir = OUTPUT_DIR / hq_variant
        else:
            summary_output_dir = OUTPUT_DIR
        summary_output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(
            summary_output_dir
            / "bayesian_hierarchical_metacog_all_conditions_summary.csv",
            index=False,
        )
        log.info(
            "Saved: %s",
            summary_output_dir
            / "bayesian_hierarchical_metacog_all_conditions_summary.csv",
        )

    if dry_run:
        log.info("[DRY RUN] No files saved.")

    log.info("Done!")
    return all_results


# CLI ENTRY POINT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bayesian Metacognition: Error x HQ -> Confidence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Models:
  --per-level       Separate model per level (former 12.7 approach)
  --hierarchical    Single model with partial pooling (default, former 12.9 approach)

Examples:
  python 12.6_bayesian_metacognition.py                           # Default: hierarchical, temporal
  python 12.6_bayesian_metacognition.py --per-level               # Per-level mode, egress_magnitude
  python 12.6_bayesian_metacognition.py --hierarchical --all      # Hierarchical, all 4 conditions
  python 12.6_bayesian_metacognition.py --per-level --all         # Per-level, all 6 conditions
  python 12.6_bayesian_metacognition.py --per-level --temporal    # Per-level, temporal only
  python 12.6_bayesian_metacognition.py --egress-mag              # Hierarchical, egress magnitude
  python 12.6_bayesian_metacognition.py --samples 4000            # More samples
  python 12.6_bayesian_metacognition.py --regression-panels       # Add regression panels
  python 12.6_bayesian_metacognition.py --dry-run                 # Preview mode
        """,
    )

    # Model selection
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--per-level",
        action="store_true",
        help="Separate model per level (former 12.7)",
    )
    model_group.add_argument(
        "--hierarchical",
        action="store_true",
        help="Single hierarchical model (default, former 12.9)",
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
        help="Run for egress+temporal crossover (per-level only)",
    )
    parser.add_argument(
        "--egress-overlap",
        action="store_true",
        help="Run for egress+overlap crossover (per-level only)",
    )
    parser.add_argument("--all", action="store_true", help="Run all conditions")

    # Sampling parameters
    parser.add_argument(
        "--samples", type=int, default=2000, help="Posterior samples (default: 2000)"
    )
    parser.add_argument(
        "--tune",
        type=int,
        default=None,
        help="Tuning iterations (default: 1000 per-level, 2000 hierarchical)",
    )
    parser.add_argument(
        "--chains", type=int, default=4, help="MCMC chains (default: 4)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")
    parser.add_argument(
        "--regression-panels",
        action="store_true",
        help="Generate error vs confidence regression panels",
    )
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help="HQ predictor column (default: HQ_composite). Must exist in hallucinatory_quotient_scores.csv",
    )

    args = parser.parse_args()

    # Determine mode (default: hierarchical)
    use_per_level = args.per_level
    # If neither specified, default to hierarchical
    # (args.hierarchical is True, or neither is True -> hierarchical)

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

    if use_per_level:
        # Per-level mode: all 6 conditions available
        if args.all:
            conditions = [
                "egress_magnitude",
                "temporal",
                "overlap",
                "mass_size",
                "egress_temporal",
                "egress_overlap",
            ]
        elif not conditions:
            conditions = ["egress_magnitude"]  # Default for per-level

        tune = args.tune if args.tune is not None else 1000

        main_per_level(
            conditions_to_run=conditions,
            draws=args.samples,
            tune=tune,
            chains=args.chains,
            dry_run=args.dry_run,
            regression_panels=args.regression_panels,
            hq_variant=args.hq_variant,
        )
    else:
        # Hierarchical mode: only 4 main conditions
        # Check for crossover requests and warn
        crossover_requested = []
        if "egress_temporal" in conditions:
            crossover_requested.append("egress_temporal")
        if "egress_overlap" in conditions:
            crossover_requested.append("egress_overlap")

        if crossover_requested:
            for cond in crossover_requested:
                log.warning(
                    f"--{cond.replace('_', '-')} is not supported in hierarchical mode (sample sizes too small for hierarchical benefits). Skipping."
                )
                conditions.remove(cond)

        if args.all:
            conditions = ["egress_magnitude", "temporal", "overlap", "mass_size"]
        elif not conditions:
            conditions = ["temporal"]  # Default for hierarchical

        tune = args.tune if args.tune is not None else 2000

        main_hierarchical(
            conditions_to_run=conditions,
            draws=args.samples,
            tune=tune,
            chains=args.chains,
            dry_run=args.dry_run,
            regression_panels=args.regression_panels,
            hq_variant=args.hq_variant,
        )
