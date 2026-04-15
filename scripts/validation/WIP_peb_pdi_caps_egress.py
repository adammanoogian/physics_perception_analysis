"""PEB analysis of PDI and CAPS on egress error and confidence.

Loads existing posterior simple slopes from S06_01 runs (pdi_total, caps_total)
and fits a Parametric Empirical Bayes (PEB) model pooling across egress
magnitude levels (|4.5|, |7.5|, |15|).

The PEB model treats each level's simple slope as drawn from a common
distribution: beta_k ~ N(mu_global, tau), estimating the global effect
and between-level heterogeneity.

Usage:
    python scripts/validation/WIP_peb_pdi_caps_egress.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
BAYESIAN_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
OUT_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "validation"
FIG_DIR = ROOT / "figures" / "validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = ["pdi_total", "caps_total"]
OUTCOMES = ["error", "confidence"]
LEVEL_LABELS = ["|4.5°|", "|7.5°|", "|15°|"]
CONDITION = "egress_magnitude"

DRAWS = 4000
TUNE = 2000
CHAINS = 4
TARGET_ACCEPT = 0.95


def load_posterior_samples(
    variant: str, outcome: str
) -> np.ndarray:
    """Load posterior simple slope samples for each egress level.

    Parameters
    ----------
    variant : str
        HQ variant name (pdi_total, caps_total).
    outcome : str
        'error' or 'confidence'.

    Returns
    -------
    np.ndarray
        Shape (n_levels, n_samples) = (3, 8000).
    """
    prefix = "bayesian_confidence_posterior_samples" if outcome == "confidence" else "bayesian_posterior_samples"
    path = BAYESIAN_DIR / variant / f"{prefix}_{CONDITION}.npz"
    data = np.load(path, allow_pickle=True)
    n_levels = len(data.files)
    samples = np.stack([data[f"level_{k}"] for k in range(n_levels)])
    return samples


def load_summary_csv(variant: str, outcome: str) -> pd.DataFrame:
    """Load the per-level summary CSV."""
    prefix = "bayesian_confidence_simple_slopes" if outcome == "confidence" else "bayesian_simple_slopes"
    path = BAYESIAN_DIR / variant / f"{prefix}_{CONDITION}.csv"
    return pd.read_csv(path)


def fit_peb_model(
    level_means: np.ndarray,
    level_sds: np.ndarray,
    level_labels: list[str],
) -> az.InferenceData:
    """Fit a PEB (random-effects meta-analysis) model.

    Parameters
    ----------
    level_means : np.ndarray
        Per-level posterior means (K,).
    level_sds : np.ndarray
        Per-level posterior SDs (K,).
    level_labels : list[str]
        Labels for each level.

    Returns
    -------
    az.InferenceData
        Posterior samples from the PEB model.
    """
    K = len(level_means)

    with pm.Model() as peb:
        # Hyperpriors: global mean and between-level heterogeneity
        mu_global = pm.Normal("mu_global", mu=0, sigma=0.05)
        tau = pm.HalfNormal("tau", sigma=0.02)

        # Level-specific true effects (non-centered)
        level_offset = pm.Normal("level_offset", mu=0, sigma=1, shape=K)
        theta = pm.Deterministic("theta", mu_global + tau * level_offset)

        # Observed level means with known measurement error
        pm.Normal(
            "obs",
            mu=theta,
            sigma=level_sds,
            observed=level_means,
        )

        # Derived: probability global effect > 0
        pm.Deterministic("prob_positive", pm.math.gt(mu_global, 0).astype("float64"))

        # Shrinkage factor per level: tau^2 / (tau^2 + se_k^2)
        shrinkage = tau**2 / (tau**2 + level_sds**2)
        pm.Deterministic("shrinkage", shrinkage)

        trace = pm.sample(
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            target_accept=TARGET_ACCEPT,
            random_seed=42,
            progressbar=True,
        )

    return trace


def save_peb_samples(
    trace: az.InferenceData, variant: str, outcome: str
) -> None:
    """Save PEB posterior samples for downstream plotting."""
    posterior = trace.posterior
    mu_samples = posterior["mu_global"].values.flatten()
    theta_samples = posterior["theta"].values.reshape(-1, 3)  # (n, K=3)
    tau_samples = posterior["tau"].values.flatten()

    out_path = OUT_DIR / f"peb_samples_{variant}_{outcome}.npz"
    np.savez(
        out_path,
        mu_global=mu_samples,
        theta_level_0=theta_samples[:, 0],
        theta_level_1=theta_samples[:, 1],
        theta_level_2=theta_samples[:, 2],
        tau=tau_samples,
    )
    print(f"  PEB samples saved: {out_path.name}")


def summarize_peb(
    trace: az.InferenceData,
    variant: str,
    outcome: str,
    level_means: np.ndarray,
    level_sds: np.ndarray,
) -> dict:
    """Extract summary statistics from PEB trace."""
    posterior = trace.posterior

    mu_samples = posterior["mu_global"].values.flatten()
    tau_samples = posterior["tau"].values.flatten()
    theta_samples = posterior["theta"].values  # (chains, draws, K)
    theta_flat = theta_samples.reshape(-1, theta_samples.shape[-1])  # (n, K)

    mu_mean = float(np.mean(mu_samples))
    mu_ci = np.percentile(mu_samples, [2.5, 97.5])
    prob_pos = float(np.mean(mu_samples > 0))
    tau_mean = float(np.mean(tau_samples))
    tau_ci = np.percentile(tau_samples, [2.5, 97.5])

    result = {
        "variant": variant,
        "outcome": outcome,
        "mu_global_mean": mu_mean,
        "mu_global_ci_lo": mu_ci[0],
        "mu_global_ci_hi": mu_ci[1],
        "mu_prob_positive": prob_pos,
        "tau_mean": tau_mean,
        "tau_ci_lo": tau_ci[0],
        "tau_ci_hi": tau_ci[1],
    }

    # Per-level shrunk estimates
    for k, label in enumerate(LEVEL_LABELS):
        theta_k = theta_flat[:, k]
        result[f"theta_{label}_mean"] = float(np.mean(theta_k))
        result[f"theta_{label}_ci_lo"] = float(np.percentile(theta_k, 2.5))
        result[f"theta_{label}_ci_hi"] = float(np.percentile(theta_k, 97.5))
        result[f"theta_{label}_prob_pos"] = float(np.mean(theta_k > 0))
        # Shrinkage: how much the PEB pulls level estimate toward global mean
        result[f"shrinkage_{label}"] = float(
            np.mean(posterior["shrinkage"].values.reshape(-1, 3)[:, k])
        )

    return result


def plot_peb_comparison(results: list[dict]) -> None:
    """Create a comparison figure: per-level vs PEB-shrunk estimates."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "PEB Pooling: PDI vs CAPS on Egress Error & Confidence",
        fontsize=14,
        fontweight="bold",
    )

    for col, outcome in enumerate(OUTCOMES):
        for row, variant in enumerate(VARIANTS):
            ax = axes[row, col]
            r = [
                x
                for x in results
                if x["variant"] == variant and x["outcome"] == outcome
            ][0]

            # Load original per-level estimates
            csv = load_summary_csv(variant, outcome)

            y_pos = np.arange(len(LEVEL_LABELS))

            # Original per-level estimates (gray)
            ax.errorbar(
                csv["mean"].values,
                y_pos + 0.1,
                xerr=[
                    csv["mean"].values - csv["ci_2.5"].values,
                    csv["ci_97.5"].values - csv["mean"].values,
                ],
                fmt="o",
                color="gray",
                alpha=0.6,
                label="Per-level (S06_01)",
                capsize=4,
            )

            # PEB-shrunk estimates (colored)
            color = "#d62728" if variant == "pdi_total" else "#1f77b4"
            shrunk_means = [r[f"theta_{l}_mean"] for l in LEVEL_LABELS]
            shrunk_lo = [r[f"theta_{l}_ci_lo"] for l in LEVEL_LABELS]
            shrunk_hi = [r[f"theta_{l}_ci_hi"] for l in LEVEL_LABELS]

            ax.errorbar(
                shrunk_means,
                y_pos - 0.1,
                xerr=[
                    [m - lo for m, lo in zip(shrunk_means, shrunk_lo)],
                    [hi - m for m, hi in zip(shrunk_means, shrunk_hi)],
                ],
                fmt="s",
                color=color,
                label="PEB-shrunk",
                capsize=4,
            )

            # Global mean (dashed line)
            ax.axvline(
                r["mu_global_mean"],
                color=color,
                linestyle="--",
                alpha=0.7,
                label=f"Global μ={r['mu_global_mean']:.4f} (P={r['mu_prob_positive']:.1%})",
            )

            # Zero reference
            ax.axvline(0, color="black", linestyle=":", alpha=0.3)

            ax.set_yticks(y_pos)
            ax.set_yticklabels(LEVEL_LABELS)
            ax.set_xlabel("HQ → " + ("Error" if outcome == "error" else "Confidence"))
            ax.set_title(f"{variant.upper()} — {outcome.title()}")
            ax.legend(fontsize=8, loc="lower right")

            # Annotate shrinkage
            for k, label in enumerate(LEVEL_LABELS):
                shrink_pct = r[f"shrinkage_{label}"] * 100
                ax.annotate(
                    f"shrink={shrink_pct:.0f}%",
                    xy=(shrunk_means[k], y_pos[k] - 0.1),
                    xytext=(10, -5),
                    textcoords="offset points",
                    fontsize=7,
                    color=color,
                    alpha=0.8,
                )

    plt.tight_layout()
    out_path = FIG_DIR / "DRAFT_peb_pdi_caps_egress_comparison.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {out_path}")


def main() -> None:
    """Run PEB analysis for PDI and CAPS on egress error and confidence."""
    print("=" * 70)
    print("PEB Analysis: PDI & CAPS on Egress Error/Confidence")
    print("=" * 70)

    all_results = []

    for variant in VARIANTS:
        for outcome in OUTCOMES:
            print(f"\n{'─' * 50}")
            print(f"Variant: {variant} | Outcome: {outcome}")
            print(f"{'─' * 50}")

            # Load existing per-level posterior summaries
            csv = load_summary_csv(variant, outcome)
            level_means = csv["mean"].values
            level_sds = csv["std"].values

            print(f"Per-level estimates (from S06_01):")
            for k, label in enumerate(LEVEL_LABELS):
                prob = csv["prob_positive"].iloc[k]
                credible = "✓" if prob > 0.95 or prob < 0.05 else " "
                print(
                    f"  {label}: β={level_means[k]:+.5f} ± {level_sds[k]:.5f}  "
                    f"P(>0)={prob:.3f} {credible}"
                )

            # Fit PEB model
            print(f"\nFitting PEB model (draws={DRAWS}, chains={CHAINS})...")
            trace = fit_peb_model(level_means, level_sds, LEVEL_LABELS)

            # Check convergence
            summary = az.summary(trace, var_names=["mu_global", "tau"])
            print(f"\nConvergence diagnostics:")
            print(summary[["mean", "sd", "hdi_3%", "hdi_97%", "r_hat", "ess_bulk"]])

            # Save posterior samples for halfeye plotting
            save_peb_samples(trace, variant, outcome)

            # Summarize
            result = summarize_peb(trace, variant, outcome, level_means, level_sds)
            all_results.append(result)

            print(f"\nPEB Results:")
            print(
                f"  Global μ = {result['mu_global_mean']:+.5f} "
                f"[{result['mu_global_ci_lo']:+.5f}, {result['mu_global_ci_hi']:+.5f}]"
            )
            print(f"  P(μ > 0) = {result['mu_prob_positive']:.3f}")
            print(
                f"  τ (heterogeneity) = {result['tau_mean']:.5f} "
                f"[{result['tau_ci_lo']:.5f}, {result['tau_ci_hi']:.5f}]"
            )

            print(f"\n  PEB-shrunk level estimates:")
            for label in LEVEL_LABELS:
                m = result[f"theta_{label}_mean"]
                lo = result[f"theta_{label}_ci_lo"]
                hi = result[f"theta_{label}_ci_hi"]
                pp = result[f"theta_{label}_prob_pos"]
                sh = result[f"shrinkage_{label}"]
                credible = "✓" if pp > 0.95 or pp < 0.05 else " "
                print(
                    f"    {label}: β={m:+.5f} [{lo:+.5f}, {hi:+.5f}] "
                    f"P(>0)={pp:.3f} shrinkage={sh:.1%} {credible}"
                )

    # Save results table
    results_df = pd.DataFrame(all_results)
    out_csv = OUT_DIR / "peb_pdi_caps_egress_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nResults saved: {out_csv}")

    # Print comparison table
    print("\n" + "=" * 70)
    print("COMPARISON: Global PEB Effects on Egress")
    print("=" * 70)
    print(f"{'Variant':<12} {'Outcome':<12} {'μ_global':>10} {'95% CI':>24} {'P(>0)':>8} {'τ':>8}")
    print("-" * 70)
    for r in all_results:
        ci = f"[{r['mu_global_ci_lo']:+.5f}, {r['mu_global_ci_hi']:+.5f}]"
        print(
            f"{r['variant']:<12} {r['outcome']:<12} {r['mu_global_mean']:+10.5f} "
            f"{ci:>24} {r['mu_prob_positive']:8.3f} {r['tau_mean']:8.5f}"
        )

    # Plot comparison
    plot_peb_comparison(all_results)

    print("\nDone.")


if __name__ == "__main__":
    main()
