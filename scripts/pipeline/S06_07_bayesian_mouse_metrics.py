#!/usr/bin/env python3
"""Bayesian random-intercept model for mouse movement metrics and HQ.

Model: log(metric_ij) ~ Normal(mu_ij, sigma)
       mu_ij = beta_0 + beta_HQ * HQ_z + u_i
       u_i ~ Normal(0, tau)

Replaces trial-level OLS correlations (which ignore participant nesting)
with proper Bayesian multilevel models.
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

import arviz as az
import pymc as pm

DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
MOUSE_METRICS_PATH = PROJECT_ROOT / "data" / "task_v5" / "mouse_metrics.csv"
OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
)
FIGURE_DIR = PROJECT_ROOT / "figures" / "v5" / "by_subcondition" / "egress" / "bayesian_glmm"

# Valid HQ predictor columns (matches S06_01)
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

METRICS = {
    "mean_velocity": {
        "label": "Mean Velocity",
        "expected_direction": "negative",  # Higher HQ → slower
    },
    "initial_pause_duration": {
        "label": "Initial Pause Duration",
        "expected_direction": "positive",  # Higher HQ → longer pause
    },
    "total_tracking_duration": {
        "label": "Total Tracking Duration",
        "expected_direction": "positive",  # Higher HQ → longer tracking
    },
    "path_length": {
        "label": "Path Length",
        "expected_direction": "none",  # No expected effect
    },
}


def load_data(hq_variant: str = "HQ_composite"):
    """Load and merge filtered data with mouse metrics and HQ scores.

    Parameters
    ----------
    hq_variant : str
        HQ predictor column to load and z-score (default: HQ_composite).
    """
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    metrics = pd.read_csv(MOUSE_METRICS_PATH)

    # Merge HQ variant column if not already in filtered data
    if hq_variant not in df.columns:
        df = df.merge(hq[["participant", hq_variant]], on="participant", how="left")

    # Merge mouse metrics
    df = df.merge(
        metrics,
        left_on=["participant", "PhysicsBlock.thisTrialN"],
        right_on=["participant", "trial_num"],
        how="left",
    )

    # Filter to egress subcondition (matches original OLS analysis)
    df = df[df["subcondition"] == "egress"].copy()

    # Drop missing HQ
    df = df.dropna(subset=[hq_variant])

    # Z-score HQ variant
    hq_mean = df[hq_variant].mean()
    hq_std = df[hq_variant].std()
    df["HQ_z"] = (df[hq_variant] - hq_mean) / hq_std

    # Participant index
    participants = df["participant"].unique()
    pmap = {p: i for i, p in enumerate(participants)}
    df["participant_idx"] = df["participant"].map(pmap)

    n_participants = len(participants)
    log.info(
        "Loaded %d trials from %d participants (egress subcondition)",
        len(df),
        n_participants,
    )

    return df, n_participants


def _summarize(samples, name):
    """Summarize posterior samples."""
    return {
        f"{name}_mean": float(np.mean(samples)),
        f"{name}_std": float(np.std(samples)),
        f"{name}_ci_2.5": float(np.percentile(samples, 2.5)),
        f"{name}_ci_97.5": float(np.percentile(samples, 97.5)),
        f"{name}_prob_positive": float(np.mean(samples > 0)),
        f"{name}_prob_negative": float(np.mean(samples < 0)),
    }


def build_model(data, n_participants, metric_name):
    """Build Bayesian random-intercept model for a mouse metric.

    log(metric_ij) ~ Normal(beta_0 + beta_HQ * HQ_z + u_i, sigma)
    """
    # Prepare data
    metric_data = data[[metric_name, "HQ_z", "participant_idx"]].dropna()

    if len(metric_data) < 50:
        log.warning("Insufficient data for %s (%d rows)", metric_name, len(metric_data))
        return None, None, None

    # Log-transform (ensure positive)
    raw_vals = metric_data[metric_name].values
    raw_vals = raw_vals[raw_vals > 0]
    if len(raw_vals) < 50:
        log.warning("Too few positive values for %s", metric_name)
        return None, None, None

    metric_data = metric_data[metric_data[metric_name] > 0].copy()
    log_metric = np.log(metric_data[metric_name].values)
    hq_z = metric_data["HQ_z"].values
    pid = metric_data["participant_idx"].values

    n_obs = len(metric_data)
    log.info(
        "%s: %d observations, log-scale mean=%.3f, sd=%.3f",
        metric_name,
        n_obs,
        np.mean(log_metric),
        np.std(log_metric),
    )

    coords = {
        "participant": range(n_participants),
        "obs": range(n_obs),
    }

    with pm.Model(coords=coords) as model:
        # Data
        hq_data = pm.Data("hq_z", hq_z, dims="obs")
        pid_data = pm.Data("pid", pid, dims="obs")

        # Priors
        beta_0 = pm.Normal("beta_0", mu=np.mean(log_metric), sigma=1.0)
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=0.2)

        # Random intercepts (non-centered)
        tau = pm.HalfNormal("tau", sigma=0.3)
        u_raw = pm.Normal("u_raw", mu=0, sigma=1, dims="participant")
        u = pm.Deterministic("u", tau * u_raw, dims="participant")

        # Residual
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        # Linear predictor
        mu = beta_0 + beta_hq * hq_data + u[pid_data]

        # Likelihood
        pm.Normal("y", mu=mu, sigma=sigma, observed=log_metric, dims="obs")

    return model, coords, metric_data


def check_diagnostics(trace, label):
    """Check MCMC diagnostics."""
    rhat = az.rhat(trace)
    max_rhat = float(max(rhat.max().values()))

    ess_bulk = az.ess(trace, method="bulk")
    min_ess_bulk = float(min(ess_bulk.min().values()))

    ess_tail = az.ess(trace, method="tail")
    min_ess_tail = float(min(ess_tail.min().values()))

    n_div = int(trace.sample_stats["diverging"].sum().values)

    passed = max_rhat < 1.01 and min_ess_bulk > 400 and min_ess_tail > 400 and n_div == 0

    log.info(
        "[%s] R-hat=%.4f, ESS(bulk)=%d, ESS(tail)=%d, divergences=%d %s",
        label,
        max_rhat,
        int(min_ess_bulk),
        int(min_ess_tail),
        n_div,
        "PASS" if passed else "FAIL",
    )

    return {
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess_bulk,
        "min_ess_tail": min_ess_tail,
        "n_divergences": n_div,
        "passed": passed,
    }, passed


def run_metric(data, n_participants, metric_name, draws, tune, chains):
    """Run Bayesian model for a single metric."""
    log.info("--- %s ---", METRICS[metric_name]["label"])

    model, coords, metric_data = build_model(data, n_participants, metric_name)
    if model is None:
        return None

    # Sample
    log.info("Sampling: %d draws, %d tune, %d chains", draws, tune, chains)
    with model:
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=0.95,
            return_inferencedata=True,
            progressbar=True,
            random_seed=42,
            nuts_sampler="numpyro",
        )

    # Diagnostics
    diagnostics, passed = check_diagnostics(trace, metric_name)

    # Extract posteriors
    posterior = trace.posterior
    beta_hq_samples = posterior["beta_hq"].values.flatten()
    beta_0_samples = posterior["beta_0"].values.flatten()
    tau_samples = posterior["tau"].values.flatten()
    sigma_samples = posterior["sigma"].values.flatten()

    result = {
        "metric": metric_name,
        "label": METRICS[metric_name]["label"],
        "n_trials": len(metric_data),
        "n_participants": metric_data["participant_idx"].nunique(),
    }
    result.update(_summarize(beta_hq_samples, "beta_hq"))
    result.update(_summarize(beta_0_samples, "beta_0"))
    result.update(_summarize(tau_samples, "tau"))
    result.update(_summarize(sigma_samples, "sigma"))
    result.update(diagnostics)

    # Print summary
    prob_pos = result["beta_hq_prob_positive"]
    prob_neg = result["beta_hq_prob_negative"]
    credible = prob_pos > 0.95 or prob_neg > 0.95
    direction = "positive" if prob_pos > prob_neg else "negative"
    prob_dir = max(prob_pos, prob_neg)

    log.info(
        "  beta_HQ = %.4f [%.4f, %.4f], P(%s) = %.1f%% %s",
        result["beta_hq_mean"],
        result["beta_hq_ci_2.5"],
        result["beta_hq_ci_97.5"],
        direction,
        prob_dir * 100,
        "CREDIBLE" if credible else "",
    )
    log.info("  tau = %.4f, sigma = %.4f", result["tau_mean"], result["sigma_mean"])

    return result


def create_forest_plot(results, output_path):
    """Create forest plot comparing HQ effects across mouse metrics."""
    fig, ax = plt.subplots(figsize=(8, 5))

    y_positions = list(range(len(results)))
    labels = []

    for i, result in enumerate(results):
        mean = result["beta_hq_mean"]
        ci_low = result["beta_hq_ci_2.5"]
        ci_high = result["beta_hq_ci_97.5"]
        prob_pos = result["beta_hq_prob_positive"]
        prob_neg = result["beta_hq_prob_negative"]
        credible = prob_pos > 0.95 or prob_neg > 0.95

        color = "#d73027" if credible else "#999999"
        linewidth = 2.5 if credible else 1.5

        # CI line
        ax.plot([ci_low, ci_high], [i, i], color=color, linewidth=linewidth)
        # Mean point
        ax.plot(
            mean,
            i,
            "o",
            color=color,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=5,
        )

        # Build label
        prob_dir = max(prob_pos, prob_neg)
        direction = "+" if prob_pos > prob_neg else "-"
        cred_str = " *" if credible else ""
        label = f"{result['label']} (P={prob_dir:.1%}{cred_str})"
        labels.append(label)

    # Reference line
    ax.axvline(x=0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r"$\beta_{HQ}$ (log scale)")
    ax.set_title("HQ Effect on Mouse Metrics (Bayesian Random-Intercept)")
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bayesian random-intercept model for mouse metrics and HQ",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python S06_07_bayesian_mouse_metrics.py                    # All 4 metrics
  python S06_07_bayesian_mouse_metrics.py --metric mean_velocity
  python S06_07_bayesian_mouse_metrics.py --metric initial_pause_duration
  python S06_07_bayesian_mouse_metrics.py --dry-run          # Preview mode
        """,
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="all",
        choices=["mean_velocity", "initial_pause_duration", "total_tracking_duration", "path_length", "all"],
        help="Metric to model (default: all)",
    )
    parser.add_argument("--samples", type=int, default=2000, help="Posterior draws (default: 2000)")
    parser.add_argument("--tune", type=int, default=1000, help="Tuning iterations (default: 1000)")
    parser.add_argument("--chains", type=int, default=4, help="MCMC chains (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help="HQ predictor column (default: HQ_composite)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    hq_variant = args.hq_variant

    log.info("S06_07 BAYESIAN MOUSE METRICS: HQ -> Mouse Movement")
    log.info("Sampling: %d draws, %d tune, %d chains", args.samples, args.tune, args.chains)
    if hq_variant != "HQ_composite":
        log.info("HQ variant: %s", hq_variant)

    # Load data
    data, n_participants = load_data(hq_variant=hq_variant)

    # Determine metrics to run
    if args.metric == "all":
        metrics_to_run = list(METRICS.keys())
    else:
        metrics_to_run = [args.metric]

    # Variant-aware output directories
    output_dir = OUTPUT_DIR / hq_variant if hq_variant != "HQ_composite" else OUTPUT_DIR
    figure_dir = FIGURE_DIR / hq_variant if hq_variant != "HQ_composite" else FIGURE_DIR

    # Run models
    all_results = []
    for metric_name in metrics_to_run:
        result = run_metric(
            data, n_participants, metric_name,
            draws=args.samples, tune=args.tune, chains=args.chains,
        )
        if result is not None:
            all_results.append(result)

    if not all_results:
        log.info("No results to save.")
        return

    # Summary
    log.info("=== SUMMARY ===")
    log.info("%-30s %10s %25s %10s", "Metric", "beta_HQ", "95% CI", "P(dir)")
    for r in all_results:
        prob_pos = r["beta_hq_prob_positive"]
        prob_neg = r["beta_hq_prob_negative"]
        credible = prob_pos > 0.95 or prob_neg > 0.95
        prob_dir = max(prob_pos, prob_neg)
        ci_str = f"[{r['beta_hq_ci_2.5']:+.4f}, {r['beta_hq_ci_97.5']:+.4f}]"
        cred_str = " *" if credible else ""
        log.info(
            "%-30s %+10.4f %25s %9.1f%%%s",
            r["label"], r["beta_hq_mean"], ci_str, prob_dir * 100, cred_str,
        )

    # Save
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        figure_dir.mkdir(parents=True, exist_ok=True)

        results_df = pd.DataFrame(all_results)
        csv_path = output_dir / "bayesian_mouse_metrics.csv"
        results_df.to_csv(csv_path, index=False)
        log.info("Saved: %s", csv_path)

        if len(all_results) > 1:
            create_forest_plot(
                all_results,
                figure_dir / "bayesian_mouse_metrics_forest.png",
            )


if __name__ == "__main__":
    main()
