"""Refit egress heteroscedastic GLMM with sqrt-transformed PDI and CAPS.

Compares the raw-sum vs sqrt(raw-sum) transformation of PDI and CAPS
as predictors in the S06_01-style heteroscedastic GLMM for the egress
magnitude condition. Tests whether fixing input-side non-normality
changes the credibility pattern of level-specific HQ effects.

Model (matches S06_01 build_heteroscedastic_model, no covariates):
    y_ij ~ Normal(mu_ij, sigma_level[j])
    mu_ij = beta_0 + beta_hq * HQ_z
            + sum(beta_level_k * I(level=k))
            + sum(beta_hq_level_k * HQ_z * I(level=k))
            + u_i
    u_i ~ Normal(0, tau)
    sigma_level ~ HalfNormal(prior_sd)

Predictors tested:
    - pdi_sqrt = z-score(sqrt(PDI raw sum))
    - caps_sqrt = z-score(sqrt(CAPS raw sum))

Outcomes: error (error_raw_directional), confidence (conf_norm)
Condition: egress magnitude only, levels = [|4.5|, |7.5|, |15|]

Saves posterior samples for downstream halfeye plotting.

Usage:
    python scripts/validation/WIP_pdi_caps_sqrt_egress_glmm.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "human_v5" / "human_data_filtered.csv"
HQ_PATH = ROOT / "data" / "hallucinatory_quotient_scores.csv"
OUT_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ────────────────────────────────────────────────────────────────
LEVELS = [4.5, 7.5, 15.0]
LEVEL_LABELS = ["|4.5|", "|7.5|", "|15|"]
N_LEVELS = len(LEVELS)

DRAWS = 2000
TUNE = 1000
CHAINS = 4
TARGET_ACCEPT = 0.95
SEED = 42

PDI_COLS = ["PDI_Endorsement", "PDI_Distress", "PDI_Preoccupation", "PDI_Conviction"]
CAPS_COLS = [
    "CAPS_Endorsement",
    "CAPS_Distress",
    "CAPS_Intensity",
    "CAPS_Frequency",
]


def normalize_confidence(group: pd.DataFrame) -> pd.Series:
    """Min-max normalize slider.response within participant."""
    s = group["slider.response"]
    if s.max() == s.min():
        return pd.Series(0.5, index=group.index)
    return (s - s.min()) / (s.max() - s.min())


def prepare_data(
    predictor_name: str, outcome: str
) -> tuple[pd.DataFrame, dict]:
    """Prepare egress-magnitude data with the given predictor and outcome.

    Parameters
    ----------
    predictor_name : str
        'pdi_sqrt' or 'caps_sqrt'
    outcome : str
        'error' or 'confidence'

    Returns
    -------
    data : DataFrame with columns: level_idx, participant_idx, HQ_z, outcome
    meta : dict with n_participants, n_levels
    """
    df = pd.read_csv(DATA_PATH)
    hq = pd.read_csv(HQ_PATH)

    # Compute raw PDI and CAPS sums, then sqrt transform
    hq["pdi_raw_sum"] = hq[PDI_COLS].sum(axis=1)
    hq["caps_raw_sum"] = hq[CAPS_COLS].sum(axis=1)
    hq["pdi_sqrt"] = np.sqrt(hq["pdi_raw_sum"])
    hq["caps_sqrt"] = np.sqrt(hq["caps_raw_sum"])

    # Merge predictor
    df = df.merge(hq[["participant", predictor_name]], on="participant", how="left")

    # Compute normalized confidence if needed
    if outcome == "confidence" and "conf_norm" not in df.columns:
        df["conf_norm"] = df.groupby("participant", group_keys=False).apply(
            normalize_confidence
        )

    # Filter to egress subcondition
    data = df[df["subcondition"] == "egress"].copy()

    # Create egress_magnitude
    data["egress_magnitude"] = data["egress"].abs()

    # Pick outcome column
    outcome_col = "error_raw_directional" if outcome == "error" else "conf_norm"

    # Drop missing
    data = data.dropna(subset=[predictor_name, outcome_col, "egress_magnitude"])

    # Z-score predictor
    data["HQ_z"] = (
        data[predictor_name] - data[predictor_name].mean()
    ) / data[predictor_name].std()

    # Create level_idx
    level_map = {lv: i for i, lv in enumerate(LEVELS)}
    data["level_idx"] = data["egress_magnitude"].map(level_map)
    data = data.dropna(subset=["level_idx"])
    data["level_idx"] = data["level_idx"].astype(int)

    # Standard outcome column
    data["outcome"] = data[outcome_col]

    # Participant index
    participants = data["participant"].unique()
    participant_map = {p: i for i, p in enumerate(participants)}
    data["participant_idx"] = data["participant"].map(participant_map)

    meta = {
        "n_participants": len(participants),
        "n_levels": N_LEVELS,
        "predictor_mean": data[predictor_name].mean(),
        "predictor_sd": data[predictor_name].std(),
    }
    return data, meta


def build_and_fit_model(
    data: pd.DataFrame, meta: dict, outcome: str
) -> az.InferenceData:
    """Build and sample the heteroscedastic GLMM (matches S06_01 spec, no covariates)."""
    n_levels = meta["n_levels"]
    n_participants = meta["n_participants"]

    # Outcome-specific priors (matching S06_01)
    if outcome == "confidence":
        sigma_prior_sd = 0.2
        intercept_mu = 0.5
        intercept_sd = 0.2
        beta_hq_sd = 0.1
        beta_level_sd = 0.2
        beta_hq_level_sd = 0.1
        tau_prior_sd = 0.1
    else:  # error
        sigma_prior_sd = 0.3
        intercept_mu = 0
        intercept_sd = 0.5
        beta_hq_sd = 0.2
        beta_level_sd = 0.5
        beta_hq_level_sd = 0.2
        tau_prior_sd = 0.3

    level_idx = data["level_idx"].values
    participant_idx = data["participant_idx"].values
    hq_z = data["HQ_z"].values
    observed = data["outcome"].values

    level_indicators = {}
    for k in range(1, n_levels):
        level_indicators[k] = (level_idx == k).astype(float)

    coords = {
        "level": range(n_levels),
        "participant": range(n_participants),
        "obs": range(len(data)),
    }

    with pm.Model(coords=coords) as model:
        level_idx_data = pm.Data("level_idx", level_idx, dims="obs")
        participant_idx_data = pm.Data(
            "participant_idx", participant_idx, dims="obs"
        )
        hq_z_data = pm.Data("hq_z", hq_z, dims="obs")

        level_ind_data = {}
        for k in range(1, n_levels):
            level_ind_data[k] = pm.Data(
                f"is_level_{k}", level_indicators[k], dims="obs"
            )

        sigma = pm.HalfNormal("sigma", sigma=sigma_prior_sd, dims="level")

        beta_intercept = pm.Normal(
            "beta_intercept", mu=intercept_mu, sigma=intercept_sd
        )
        beta_hq = pm.Normal("beta_hq", mu=0, sigma=beta_hq_sd)

        beta_level = {}
        beta_hq_level = {}
        for k in range(1, n_levels):
            beta_level[k] = pm.Normal(
                f"beta_level_{k}", mu=0, sigma=beta_level_sd
            )
            beta_hq_level[k] = pm.Normal(
                f"beta_hq_level_{k}", mu=0, sigma=beta_hq_level_sd
            )

        tau = pm.HalfNormal("tau", sigma=tau_prior_sd)
        u = pm.Normal("u", mu=0, sigma=tau, dims="participant")

        mu_expr = (
            beta_intercept + beta_hq * hq_z_data + u[participant_idx_data]
        )
        for k in range(1, n_levels):
            mu_expr = mu_expr + beta_level[k] * level_ind_data[k]
            mu_expr = mu_expr + beta_hq_level[k] * hq_z_data * level_ind_data[k]

        pm.Normal(
            "y",
            mu=mu_expr,
            sigma=sigma[level_idx_data],
            observed=observed,
            dims="obs",
        )

        trace = pm.sample(
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            target_accept=TARGET_ACCEPT,
            random_seed=SEED,
            progressbar=True,
            nuts_sampler="numpyro",
        )

    return trace


def compute_simple_slopes(trace: az.InferenceData) -> np.ndarray:
    """Extract per-level simple slopes from posterior.

    Returns
    -------
    np.ndarray
        Shape (n_levels, n_samples). Each row is the HQ effect at that level.
    """
    posterior = trace.posterior
    beta_hq = posterior["beta_hq"].values.flatten()  # reference level

    simple_slopes = np.zeros((N_LEVELS, len(beta_hq)))
    simple_slopes[0] = beta_hq  # level 0 = reference

    for k in range(1, N_LEVELS):
        beta_hq_k = posterior[f"beta_hq_level_{k}"].values.flatten()
        simple_slopes[k] = beta_hq + beta_hq_k

    return simple_slopes


def summarize_slopes(slopes: np.ndarray) -> pd.DataFrame:
    """Summarize per-level simple slopes."""
    rows = []
    for k, label in enumerate(LEVEL_LABELS):
        s = slopes[k]
        rows.append(
            {
                "level_idx": k,
                "level_label": label,
                "level": LEVELS[k],
                "mean": float(np.mean(s)),
                "std": float(np.std(s)),
                "ci_2.5": float(np.percentile(s, 2.5)),
                "ci_97.5": float(np.percentile(s, 97.5)),
                "prob_positive": float(np.mean(s > 0)),
                "prob_negative": float(np.mean(s < 0)),
            }
        )
    return pd.DataFrame(rows)


def save_samples(
    slopes: np.ndarray, predictor: str, outcome: str
) -> None:
    """Save per-level posterior samples to npz for halfeye plotting."""
    out = OUT_DIR / f"sqrt_glmm_samples_{predictor}_{outcome}.npz"
    np.savez(
        out,
        level_0=slopes[0],
        level_1=slopes[1],
        level_2=slopes[2],
    )
    print(f"  Samples saved: {out.name}")


def main() -> None:
    """Fit heteroscedastic GLMM for sqrt-transformed PDI and CAPS."""
    print("=" * 70)
    print("Sqrt-transformed PDI/CAPS → Egress Heteroscedastic GLMM")
    print("=" * 70)

    all_summaries = []

    for predictor in ["pdi_sqrt", "caps_sqrt"]:
        for outcome in ["error", "confidence"]:
            print(f"\n{'─' * 50}")
            print(f"Predictor: {predictor} | Outcome: {outcome}")
            print(f"{'─' * 50}")

            data, meta = prepare_data(predictor, outcome)
            print(
                f"N participants: {meta['n_participants']}, "
                f"N trials: {len(data)}"
            )
            print(
                f"Predictor (pre-zscore) mean={meta['predictor_mean']:.3f}, "
                f"sd={meta['predictor_sd']:.3f}"
            )

            print("\nFitting heteroscedastic GLMM...")
            trace = build_and_fit_model(data, meta, outcome)

            # Convergence check
            summary = az.summary(
                trace,
                var_names=["beta_hq", "beta_hq_level_1", "beta_hq_level_2"],
            )
            print("\nConvergence:")
            print(summary[["mean", "sd", "r_hat", "ess_bulk"]])

            # Simple slopes
            slopes = compute_simple_slopes(trace)
            slope_df = summarize_slopes(slopes)
            slope_df["predictor"] = predictor
            slope_df["outcome"] = outcome
            all_summaries.append(slope_df)

            print("\nPer-level simple slopes:")
            for _, row in slope_df.iterrows():
                credible = (
                    "✓"
                    if row["prob_positive"] > 0.95 or row["prob_positive"] < 0.05
                    else " "
                )
                print(
                    f"  {row['level_label']}: β={row['mean']:+.5f} "
                    f"[{row['ci_2.5']:+.5f}, {row['ci_97.5']:+.5f}] "
                    f"P(>0)={row['prob_positive']:.3f} {credible}"
                )

            # Save samples
            save_samples(slopes, predictor, outcome)

    # Combine summaries
    all_df = pd.concat(all_summaries, ignore_index=True)
    out_csv = OUT_DIR / "sqrt_glmm_egress_results.csv"
    all_df.to_csv(out_csv, index=False)
    print(f"\n\nResults saved: {out_csv}")

    # Summary comparison
    print("\n" + "=" * 70)
    print("COMPARISON TABLE: sqrt-transformed predictors on egress")
    print("=" * 70)
    print(
        f"{'Predictor':<12} {'Outcome':<12} {'Level':<8} {'β':>10} {'P(>0)':>10}"
    )
    print("-" * 60)
    for _, row in all_df.iterrows():
        credible = "*" if row["prob_positive"] > 0.95 or row["prob_positive"] < 0.05 else " "
        print(
            f"{row['predictor']:<12} {row['outcome']:<12} "
            f"{row['level_label']:<8} {row['mean']:+10.5f} "
            f"{row['prob_positive']:10.3f} {credible}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
