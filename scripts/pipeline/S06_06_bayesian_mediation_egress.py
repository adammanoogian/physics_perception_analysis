#!/usr/bin/env python3
"""Bayesian mediation analysis: does error mediate HQ -> confidence in egress?

For each egress magnitude level (|4.5|, |7.5|, |15|), fits a 1-1-1 mediation:

  Path a:   error_z   = a0 + a_hq * HQ_z + u_e_i + eps_e
  Path b+c': conf_norm = b0 + b_error * error_z + c_prime * HQ_z + u_c_i + eps_c

Derived quantities (computed from posterior samples):
  indirect  = a_hq * b_error        (HQ -> Error -> Confidence)
  direct    = c_prime                (HQ -> Confidence, bypassing error)
  total     = c_prime + a_hq * b_error
  prop_med  = indirect / total

Outputs:
  CSV:  data/human_v5/analysis_outputs/bayesian_glmm/bayesian_mediation_egress_magnitude.csv
  Fig1: figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/mediation_path_diagram.png
  Fig2: figures/v5/by_subcondition/egress/bayesian_glmm/magnitude/mediation_forest.png
"""

from __future__ import annotations

from _paths import PROJECT_ROOT, HQ_PATH

from log import get_logger

log = get_logger(__name__)

import argparse
import warnings

from S06_01_bayesian_glmm_hq_outcome import HQ_VARIANTS

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import arviz as az
import pymc as pm

# --- Paths ---
DATA_PATH = PROJECT_ROOT / "data" / "human_v5" / "human_data_filtered.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
FIGURE_DIR = PROJECT_ROOT / "figures" / "v5" / "by_subcondition" / "egress" / "bayesian_glmm" / "magnitude"

# --- Egress config ---
LEVELS = [4.5, 7.5, 15.0]
LEVEL_LABELS = ["|4.5|", "|7.5|", "|15|"]


# ── Data preparation ─────────────────────────────────────────────────────────


def normalize_confidence(group):
    """Within-participant min-max normalization of confidence to [0, 1]."""
    min_c = group["slider.response"].min()
    max_c = group["slider.response"].max()
    if max_c == min_c:
        return pd.Series([0.5] * len(group), index=group.index)
    return (group["slider.response"] - min_c) / (max_c - min_c)


def load_and_prepare_data(hq_variant="HQ_composite"):
    """Load filtered data and HQ, return egress subset ready for modelling.

    Parameters
    ----------
    hq_variant : str
        HQ predictor column name (default: HQ_composite)
    """
    log.info("Loading data...")
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)
    log.info("Loaded %d trials, %d participants", len(df), df["participant"].nunique())

    # Merge HQ variant column (only if not already present)
    hq_col = hq_variant
    if hq_col not in df.columns:
        if hq_col not in hq.columns:
            raise ValueError(
                f"HQ variant '{hq_col}' not found in HQ scores CSV. "
                f"Available: {[c for c in hq.columns if c != 'participant']}"
            )
        df = df.merge(hq[["participant", hq_col]], on="participant", how="left")

    # Normalized confidence (within-participant)
    df["conf_norm"] = df.groupby("participant", group_keys=False).apply(
        normalize_confidence
    )

    # Filter to egress subcondition
    df = df[df["subcondition"] == "egress"].copy()
    df["egress_magnitude"] = df["egress"].abs()

    # Keep only the three target levels
    df = df[df["egress_magnitude"].isin(LEVELS)].copy()

    # Drop missing
    df = df.dropna(subset=[hq_col, "error_raw_directional", "conf_norm"])

    # Z-score HQ pooled across all egress trials
    hq_mean = df[hq_col].mean()
    hq_std = df[hq_col].std()
    df["HQ_z"] = (df[hq_col] - hq_mean) / hq_std

    # Log correlation with HQ_composite if using a variant
    if hq_col != "HQ_composite" and "HQ_composite" in df.columns:
        r = df[hq_col].corr(df["HQ_composite"])
        log.info("Correlation %s vs HQ_composite: r=%.3f", hq_col, r)

    # Z-score error within each level
    df["error_z"] = df.groupby("egress_magnitude")["error_raw_directional"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )

    # Participant index (pooled so indices are consistent)
    participants = df["participant"].unique()
    pmap = {p: i for i, p in enumerate(participants)}
    df["participant_idx"] = df["participant"].map(pmap)

    log.info(
        "Egress subset: %d trials, %d participants", len(df), len(participants)
    )
    for lev, lab in zip(LEVELS, LEVEL_LABELS):
        sub = df[df["egress_magnitude"] == lev]
        log.info(
            "  %s: %d trials, %d participants",
            lab, len(sub), sub["participant"].nunique(),
        )

    return df, len(participants)


# ── PyMC mediation model ─────────────────────────────────────────────────────


def build_mediation_model(df_level, n_participants):
    """Build two-equation Bayesian mediation model for a single egress level.

    Path a:   error_z   = a0 + a_hq * HQ_z + u_e[i] + eps_e
    Path b+c': conf_norm = b0 + b_error * error_z + c_prime * HQ_z + u_c[i] + eps_c
    """
    hq_z = df_level["HQ_z"].values
    error_z = df_level["error_z"].values
    conf_norm = df_level["conf_norm"].values
    pid = df_level["participant_idx"].values.astype(int)

    coords = {"participant": np.arange(n_participants), "obs": np.arange(len(df_level))}

    with pm.Model(coords=coords) as model:
        # Shared data
        hq_data = pm.Data("hq_z", hq_z, dims="obs")
        error_obs = pm.Data("error_obs", error_z, dims="obs")
        conf_obs_data = pm.Data("conf_obs", conf_norm, dims="obs")
        pid_data = pm.Data("pid", pid, dims="obs")

        # ── Path a: HQ -> Error ──
        a0 = pm.Normal("a0", mu=0, sigma=0.5)
        a_hq = pm.Normal("a_hq", mu=0, sigma=0.2)

        # Participant RE for error equation (non-centered)
        tau_e = pm.HalfNormal("tau_e", sigma=0.2)
        u_e_raw = pm.Normal("u_e_raw", mu=0, sigma=1, dims="participant")
        u_e = pm.Deterministic("u_e", tau_e * u_e_raw, dims="participant")

        sigma_e = pm.HalfNormal("sigma_e", sigma=0.5)

        mu_error = a0 + a_hq * hq_data + u_e[pid_data]
        pm.Normal("error_lik", mu=mu_error, sigma=sigma_e, observed=error_obs, dims="obs")

        # ── Path b + c': Error + HQ -> Confidence ──
        b0 = pm.Normal("b0", mu=0.5, sigma=0.2)
        b_error = pm.Normal("b_error", mu=0, sigma=0.2)
        c_prime = pm.Normal("c_prime", mu=0, sigma=0.1)

        # Participant RE for confidence equation (non-centered)
        tau_c = pm.HalfNormal("tau_c", sigma=0.1)
        u_c_raw = pm.Normal("u_c_raw", mu=0, sigma=1, dims="participant")
        u_c = pm.Deterministic("u_c", tau_c * u_c_raw, dims="participant")

        sigma_c = pm.HalfNormal("sigma_c", sigma=0.2)

        mu_conf = b0 + b_error * error_obs + c_prime * hq_data + u_c[pid_data]
        pm.Normal("conf_lik", mu=mu_conf, sigma=sigma_c, observed=conf_obs_data, dims="obs")

    return model


# ── Diagnostics ───────────────────────────────────────────────────────────────


def check_diagnostics(trace, level_label):
    """Check rhat, ESS, divergences; return (diagnostics_dict, passed)."""
    rhat = az.rhat(trace)
    max_rhat = max(rhat.max().values())

    ess_bulk = az.ess(trace, method="bulk")
    min_ess_bulk = min(ess_bulk.min().values())

    ess_tail = az.ess(trace, method="tail")
    min_ess_tail = min(ess_tail.min().values())

    n_div = int(trace.sample_stats["diverging"].sum().values)

    passed = max_rhat < 1.01 and min_ess_bulk > 400 and min_ess_tail > 400 and n_div == 0
    status = "PASS" if passed else "ISSUES"

    log.info(
        "  Diagnostics [%s]: rhat_max=%.4f, ESS_bulk_min=%.0f, ESS_tail_min=%.0f, divergences=%d  [%s]",
        level_label, max_rhat, min_ess_bulk, min_ess_tail, n_div, status,
    )
    return {
        "max_rhat": float(max_rhat),
        "min_ess_bulk": float(min_ess_bulk),
        "min_ess_tail": float(min_ess_tail),
        "n_divergences": n_div,
        "passed": passed,
    }, passed


# ── Posterior effect computation ──────────────────────────────────────────────


def _summarize(samples, name):
    """Return summary dict for a 1-D array of posterior samples."""
    return {
        f"{name}_mean": np.mean(samples),
        f"{name}_std": np.std(samples),
        f"{name}_ci_2.5": np.percentile(samples, 2.5),
        f"{name}_ci_97.5": np.percentile(samples, 97.5),
        f"{name}_prob_positive": float(np.mean(samples > 0)),
        f"{name}_prob_negative": float(np.mean(samples < 0)),
    }


def compute_mediation_effects(trace):
    """Derive indirect, direct, total, and proportion mediated from trace."""
    posterior = trace.posterior
    a_hq = posterior["a_hq"].values.flatten()
    b_error = posterior["b_error"].values.flatten()
    c_prime = posterior["c_prime"].values.flatten()

    indirect = a_hq * b_error
    total = c_prime + indirect
    # Proportion mediated (only meaningful when total != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prop_med = np.where(np.abs(total) > 1e-8, indirect / total, np.nan)

    result = {}
    result.update(_summarize(a_hq, "a_hq"))
    result.update(_summarize(b_error, "b_error"))
    result.update(_summarize(c_prime, "c_prime"))
    result.update(_summarize(indirect, "indirect"))
    result.update(_summarize(total, "total"))

    # Proportion mediated: use only valid samples
    valid = prop_med[~np.isnan(prop_med)]
    if len(valid) > 100:
        result.update(_summarize(valid, "prop_mediated"))
    else:
        for suffix in ["_mean", "_std", "_ci_2.5", "_ci_97.5", "_prob_positive", "_prob_negative"]:
            result[f"prop_mediated{suffix}"] = np.nan

    return result


# ── CSV output ────────────────────────────────────────────────────────────────


def save_results(all_results, output_path):
    """Save per-level mediation results to CSV."""
    df = pd.DataFrame(all_results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info("Saved: %s", output_path)


# ── Figures ───────────────────────────────────────────────────────────────────


def create_path_diagram(all_results, output_path):
    """Three-panel path diagram (one per level) showing coefficients on arrows."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, res in zip(axes, all_results):
        label = res["level_label"]
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(-0.3, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"Egress {label}", fontsize=13, fontweight="bold")

        # Nodes
        node_kw = dict(
            fontsize=11, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", linewidth=1.5),
        )
        ax.text(0.0, 1.0, "HQ (z)", **node_kw)
        ax.text(0.5, 0.0, "Error (z)", **node_kw)
        ax.text(1.0, 1.0, "Confidence", **node_kw)

        # Arrow helpers
        def _fmt(key):
            m = res[f"{key}_mean"]
            lo = res[f"{key}_ci_2.5"]
            hi = res[f"{key}_ci_97.5"]
            p_pos = res[f"{key}_prob_positive"]
            p_neg = res[f"{key}_prob_negative"]
            credible = p_pos > 0.95 or p_neg > 0.95
            return f"{m:+.3f}\n[{lo:+.3f}, {hi:+.3f}]", credible

        # Path a: HQ -> Error
        txt_a, cred_a = _fmt("a_hq")
        color_a = "#ef3b2c" if cred_a else "#999999"
        ax.annotate(
            "", xy=(0.38, 0.08), xytext=(0.12, 0.88),
            arrowprops=dict(arrowstyle="->", color=color_a, lw=2.5 if cred_a else 1.5),
        )
        ax.text(0.15, 0.45, f"a\n{txt_a}", fontsize=8, color=color_a, ha="center")

        # Path b: Error -> Confidence
        txt_b, cred_b = _fmt("b_error")
        color_b = "#ef3b2c" if cred_b else "#999999"
        ax.annotate(
            "", xy=(0.88, 0.88), xytext=(0.62, 0.08),
            arrowprops=dict(arrowstyle="->", color=color_b, lw=2.5 if cred_b else 1.5),
        )
        ax.text(0.85, 0.45, f"b\n{txt_b}", fontsize=8, color=color_b, ha="center")

        # Path c': HQ -> Confidence (direct)
        txt_c, cred_c = _fmt("c_prime")
        color_c = "#4292c6" if cred_c else "#999999"
        ax.annotate(
            "", xy=(0.85, 1.0), xytext=(0.15, 1.0),
            arrowprops=dict(arrowstyle="->", color=color_c, lw=2.5 if cred_c else 1.5),
        )
        ax.text(0.5, 1.08, f"c'\n{txt_c}", fontsize=8, color=color_c, ha="center")

        # Indirect effect annotation
        ind_m = res["indirect_mean"]
        ind_lo = res["indirect_ci_2.5"]
        ind_hi = res["indirect_ci_97.5"]
        ind_cred = res["indirect_prob_positive"] > 0.95 or res["indirect_prob_negative"] > 0.95
        ind_color = "#ef3b2c" if ind_cred else "#999999"
        ax.text(
            0.5, -0.25,
            f"indirect = {ind_m:+.4f}  [{ind_lo:+.4f}, {ind_hi:+.4f}]",
            fontsize=9, ha="center", color=ind_color, fontweight="bold" if ind_cred else "normal",
        )

    fig.suptitle(
        "Bayesian Mediation: HQ -> Error -> Confidence (egress)",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


def create_forest_plot(all_results, output_path):
    """Forest plot: indirect vs direct effects across levels."""
    fig, ax = plt.subplots(figsize=(10, 5))

    y_labels = []
    y_positions = []
    means = []
    ci_lows = []
    ci_highs = []
    colors = []

    y = 0
    for res in all_results:
        label = res["level_label"]
        for effect, display_name, base_color in [
            ("indirect", "Indirect (a*b)", "#ef3b2c"),
            ("c_prime", "Direct (c')", "#4292c6"),
        ]:
            m = res[f"{effect}_mean"]
            lo = res[f"{effect}_ci_2.5"]
            hi = res[f"{effect}_ci_97.5"]
            p_pos = res[f"{effect}_prob_positive"]
            p_neg = res[f"{effect}_prob_negative"]
            credible = p_pos > 0.95 or p_neg > 0.95

            y_labels.append(f"{label} {display_name}")
            y_positions.append(y)
            means.append(m)
            ci_lows.append(m - lo)
            ci_highs.append(hi - m)
            colors.append(base_color if credible else "#999999")
            y += 1
        y += 0.5  # gap between levels

    ax.errorbar(
        means, y_positions, xerr=[ci_lows, ci_highs],
        fmt="o", capsize=4, markersize=7, linewidth=1.5,
        ecolor="black", elinewidth=1.2,
    )
    for i, (m, yp, c) in enumerate(zip(means, y_positions, colors)):
        ax.plot(m, yp, "o", color=c, markersize=8, zorder=5)

    ax.axvline(0, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Effect size (95% CI)", fontsize=11)
    ax.set_title(
        "Mediation Effects by Egress Level\n"
        "Red = indirect (mediated), Blue = direct, Gray = not credible",
        fontsize=12, fontweight="bold",
    )
    ax.invert_yaxis()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved: %s", output_path)


# ── CLI & main ────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bayesian mediation: HQ -> Error -> Confidence (egress)"
    )
    parser.add_argument("--samples", type=int, default=1000, help="Posterior draws per chain")
    parser.add_argument("--tune", type=int, default=1000, help="Tuning steps per chain")
    parser.add_argument("--chains", type=int, default=4, help="Number of MCMC chains")
    parser.add_argument("--dry-run", action="store_true", help="Preview without sampling")
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help="HQ predictor column (default: HQ_composite)",
    )
    return parser.parse_args()


def main(samples=1000, tune=1000, chains=4, dry_run=False, hq_variant="HQ_composite"):
    """Main mediation analysis function."""
    log.info("=" * 70)
    log.info("BAYESIAN MEDIATION ANALYSIS: HQ -> Error -> Confidence (Egress)")
    log.info("=" * 70)

    # Variant-aware output routing
    if hq_variant != "HQ_composite":
        log.info("HQ VARIANT: %s", hq_variant)
        output_dir = OUTPUT_DIR / hq_variant
        fig_dir = FIGURE_DIR / hq_variant
    else:
        output_dir = OUTPUT_DIR
        fig_dir = FIGURE_DIR

    df, n_participants = load_and_prepare_data(hq_variant=hq_variant)

    all_results = []
    for level, label in zip(LEVELS, LEVEL_LABELS):
        log.info("-" * 60)
        log.info("LEVEL: %s  (egress magnitude = %s)", label, level)
        log.info("-" * 60)

        df_level = df[df["egress_magnitude"] == level].copy()
        n_trials = len(df_level)
        n_part = df_level["participant"].nunique()
        log.info("  Trials: %d, Participants: %d", n_trials, n_part)

        if dry_run:
            log.info("  [DRY RUN] Would build and sample mediation model")
            all_results.append({
                "level": level, "level_label": label,
                "n_trials": n_trials, "n_participants": n_part,
            })
            continue

        # Build model
        log.info("  Building mediation model...")
        model = build_mediation_model(df_level, n_participants)

        # Sample
        log.info(
            "  Sampling: %d draws, %d tune, %d chains, target_accept=0.95",
            samples, tune, chains,
        )
        with model:
            trace = pm.sample(
                draws=samples,
                tune=tune,
                chains=chains,
                target_accept=0.95,
                return_inferencedata=True,
                progressbar=True,
                random_seed=42,
                nuts_sampler="numpyro",
            )

        # Diagnostics
        check_diagnostics(trace, label)

        # Compute effects
        effects = compute_mediation_effects(trace)
        effects["level"] = level
        effects["level_label"] = label
        effects["n_trials"] = n_trials
        effects["n_participants"] = n_part

        # Print summary
        log.info("  MEDIATION SUMMARY for %s:", label)
        for key in ["a_hq", "b_error", "c_prime", "indirect", "total"]:
            m = effects[f"{key}_mean"]
            lo = effects[f"{key}_ci_2.5"]
            hi = effects[f"{key}_ci_97.5"]
            pp = effects[f"{key}_prob_positive"]
            pn = effects[f"{key}_prob_negative"]
            credible = "YES" if (pp > 0.95 or pn > 0.95) else "no"
            log.info(
                "    %-12s: %+.4f  [%+.4f, %+.4f]  P(>0)=%.1f%%  Credible: %s",
                key, m, lo, hi, pp * 100, credible,
            )

        prop_m = effects.get("prop_mediated_mean", np.nan)
        if not np.isnan(prop_m):
            log.info("    prop_med   : %.1f%%", prop_m * 100)

        all_results.append(effects)

    if dry_run:
        log.info("[DRY RUN] Skipping save/figures.")
        return

    # Save CSV
    csv_path = output_dir / "bayesian_mediation_egress_magnitude.csv"
    save_results(all_results, csv_path)

    # Figures
    create_path_diagram(all_results, fig_dir / "mediation_path_diagram.png")
    create_forest_plot(all_results, fig_dir / "mediation_forest.png")

    log.info("=" * 70)
    log.info("DONE. 3 levels analyzed, CSV + 2 figures saved.")
    log.info("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    main(
        samples=args.samples,
        tune=args.tune,
        chains=args.chains,
        dry_run=args.dry_run,
        hq_variant=args.hq_variant,
    )
