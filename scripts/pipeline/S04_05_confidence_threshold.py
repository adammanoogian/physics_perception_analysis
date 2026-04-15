"""Confidence threshold analysis: how confidence varies with manipulation magnitude.

Identifies 50% confidence crossing points by scale group (PDI, SPQ, CAPS)
across each subcondition using polynomial fits.
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

from log import get_logger

log = get_logger(__name__)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial


def load_v5_data():
    """Load task v5 batch data."""
    batch_data_path = PROJECT_ROOT / "data" / "task_v5" / "batch_data.npy"

    if not batch_data_path.exists():
        raise FileNotFoundError(f"Batch data not found at {batch_data_path}")

    batch_data = np.load(batch_data_path, allow_pickle=True)
    log.info(f"Loaded {len(batch_data)} trials from batch_data.npy")

    # Convert to DataFrame
    records = []
    for trial in batch_data:
        record = {
            "trial_number": trial.get("trial_number", np.nan),
            "participant": trial.get("participant", ""),
            "overlap": trial.get("overlap", np.nan),
            "egress": trial.get("egress", np.nan),
            "temporal": trial.get("temporal", np.nan),
            "mass": trial.get("mass", np.nan),
            "size": trial.get("size", np.nan),
            "confidence": trial.get("slider.response", np.nan),
        }
        records.append(record)

    df = pd.DataFrame(records)
    log.info(f"Converted to DataFrame: {len(df)} trials")
    return df


def load_scale_data():
    """Load PDI, SPQ, and CAPS scale data."""
    V4_DATA_DIR = PROJECT_ROOT / "data" / "human_v4"

    scales = {}

    # Load PDI
    pdi_path = V4_DATA_DIR / "pdi_scale.csv"
    if pdi_path.exists():
        df_pdi = pd.read_csv(pdi_path)
        pdi_cols = [
            col
            for col in df_pdi.columns
            if "pdi.block_1/q" in col and not col.endswith(("_a", "_b", "_c"))
        ]
        if pdi_cols:
            # Binary scoring
            df_pdi["total_pdi_score"] = 0
            for col in pdi_cols:
                df_pdi["total_pdi_score"] += df_pdi[col].apply(
                    lambda x: 1 if str(x).upper() == "TRUE" else 0
                )
            scales["PDI"] = df_pdi[["participant", "total_pdi_score"]]
            log.info(f"PDI: {len(df_pdi)} participants")

    # Load SPQ
    spq_path = V4_DATA_DIR / "spq_scale.csv"
    if spq_path.exists():
        df_spq = pd.read_csv(spq_path)
        spq_cols = [col for col in df_spq.columns if "spu_bru.block_1/q" in col]
        if spq_cols:
            df_spq["total_spq_score"] = df_spq[spq_cols].sum(axis=1)
            scales["SPQ"] = df_spq[["participant", "total_spq_score"]]
            log.info(f"SPQ: {len(df_spq)} participants")

    # Load CAPS
    caps_path = V4_DATA_DIR / "caps_scale.csv"
    if caps_path.exists():
        df_caps = pd.read_csv(caps_path)
        caps_cols = [
            col
            for col in df_caps.columns
            if "caps.block_1/q" in col and not col.endswith(("_a", "_b", "_c"))
        ]
        if caps_cols:
            # Binary scoring
            df_caps["total_caps_score"] = 0
            for col in caps_cols:
                df_caps["total_caps_score"] += df_caps[col].apply(
                    lambda x: 1 if str(x).upper() == "TRUE" else 0
                )
            scales["CAPS"] = df_caps[["participant", "total_caps_score"]]
            log.info(f"CAPS: {len(df_caps)} participants")

    return scales


def create_scale_groups(df, scales):
    """
    Create Low/Medium/High groups for each scale using tertile splits.
    """
    for scale_name, df_scale in scales.items():
        score_col = f"total_{scale_name.lower()}_score"

        # Merge scale scores
        df = df.merge(df_scale, on="participant", how="left")

        # Create tertile groups
        t1 = df[score_col].quantile(0.33)
        t2 = df[score_col].quantile(0.67)

        df[f"{scale_name}_group"] = df[score_col].apply(
            lambda x: (
                f"Low {scale_name}"
                if x < t1
                else (f"Medium {scale_name}" if x < t2 else f"High {scale_name}")
                if not pd.isna(x)
                else np.nan
            )
        )

        log.info(
            f"{scale_name} groups created (n_low={sum(df[f'{scale_name}_group'] == f'Low {scale_name}')}, n_med={sum(df[f'{scale_name}_group'] == f'Medium {scale_name}')}, n_high={sum(df[f'{scale_name}_group'] == f'High {scale_name}')})"
        )

    return df


def prepare_subcondition_levels(df):
    """
    Prepare manipulation levels with symmetry grouping.

    - Egress: Use absolute value (group ±values)
    - Overlap: Use absolute deviation from 1.0 (group symmetric deviations)
    - Others: Use as-is
    """
    # Egress: absolute value
    df["egress_level"] = df["egress"].abs()

    # Overlap: deviation from baseline (1.0)
    df["overlap_level"] = (df["overlap"] - 1.0).abs()

    # Others: use as-is
    df["temporal_level"] = df["temporal"]
    df["mass_level"] = df["mass"]
    df["size_level"] = df["size"]

    return df


def fit_polynomial_crossing(x, y, target=50, degree=2):
    """
    Fit polynomial and find where it crosses target value.

    Returns
    -------
        crossing: x-value where y=target
        r_squared: goodness of fit
        extrapolated: whether crossing is outside data range
    """
    try:
        # Remove NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        x_clean = x[mask]
        y_clean = y[mask]

        if len(x_clean) < degree + 1:
            return np.nan, np.nan, None

        # Fit polynomial
        p = Polynomial.fit(x_clean, y_clean, deg=degree)

        # Calculate R²
        y_pred = p(x_clean)
        ss_res = np.sum((y_clean - y_pred) ** 2)
        ss_tot = np.sum((y_clean - np.mean(y_clean)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Solve for y = target
        roots = (p - target).roots()

        # Filter to real roots
        real_roots = roots[np.abs(roots.imag) < 1e-10].real

        if len(real_roots) == 0:
            return np.nan, r_squared, None

        # Find root closest to data range
        x_min, x_max = x_clean.min(), x_clean.max()
        valid_roots = real_roots[
            (real_roots >= x_min * 0.9) & (real_roots <= x_max * 1.1)
        ]

        if len(valid_roots) > 0:
            crossing = valid_roots[0]
            extrapolated = crossing < x_min or crossing > x_max
        else:
            # Fallback: find closest root
            crossing = real_roots[np.argmin(np.abs(real_roots - np.mean(x_clean)))]
            extrapolated = True

        return crossing, r_squared, extrapolated

    except Exception as e:
        log.info("Warning: Polynomial fit failed: %s", e)
        return np.nan, np.nan, None


def bootstrap_crossing_ci(x, y, target=50, degree=2, n_bootstrap=100, ci=95):
    """
    Calculate confidence interval for crossing point using bootstrap.
    """
    crossings = []

    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(len(x), size=len(x), replace=True)
        x_boot = x[indices]
        y_boot = y[indices]

        crossing, _, _ = fit_polynomial_crossing(x_boot, y_boot, target, degree)
        if not np.isnan(crossing):
            crossings.append(crossing)

    if len(crossings) == 0:
        return np.nan, np.nan

    lower = np.percentile(crossings, (100 - ci) / 2)
    upper = np.percentile(crossings, 100 - (100 - ci) / 2)

    return lower, upper


def plot_confidence_by_level(df, subcondition, scale_name, output_dir):
    """
    Create plot for one subcondition × scale combination.
    """
    # Determine level column and x-axis label
    level_col = f"{subcondition}_level"
    group_col = f"{scale_name}_group"

    # Filter to trials with this subcondition manipulated
    if subcondition in ["egress", "overlap"]:
        # Include baseline (0) and manipulations
        df_sub = df[df[level_col].notna()].copy()
    else:
        # Only non-baseline values
        baseline_values = {"temporal": 0, "mass": 1.0, "size": 1.0}
        df_sub = df[df[level_col].notna()].copy()

    if len(df_sub) == 0:
        log.info("No data for %s × %s", subcondition, scale_name)
        return None

    # Get unique levels
    levels = sorted(df_sub[level_col].unique())

    # Define colors and labels
    groups = [f"Low {scale_name}", f"Medium {scale_name}", f"High {scale_name}"]
    colors = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))

    # Storage for crossing points
    crossing_results = []

    # Plot each group
    for group in groups:
        group_label = group.split()[0]  # Low, Medium, or High
        df_group = df_sub[df_sub[group_col] == group]

        if len(df_group) == 0:
            continue

        # Calculate mean confidence and SEM for each level
        means = []
        sems = []
        x_vals = []

        for level in levels:
            df_level = df_group[df_group[level_col] == level]
            if len(df_level) > 0:
                conf_vals = df_level["confidence"].dropna()
                if len(conf_vals) > 0:
                    means.append(conf_vals.mean())
                    sems.append(conf_vals.sem())
                    x_vals.append(level)

        if len(means) == 0:
            continue

        means = np.array(means)
        sems = np.array(sems)
        x_vals = np.array(x_vals)

        # Plot line with error bars
        ax.errorbar(
            x_vals,
            means,
            yerr=sems,
            marker="o",
            capsize=5,
            linewidth=2,
            markersize=8,
            color=colors[group_label],
            label=group,
            alpha=0.8,
        )

        # Fit polynomial and find crossing
        crossing, r_sq, extrapolated = fit_polynomial_crossing(x_vals, means, target=50)

        if not np.isnan(crossing):
            # Bootstrap CI
            ci_lower, ci_upper = bootstrap_crossing_ci(
                x_vals, means, target=50, n_bootstrap=100
            )

            # Mark crossing point
            ax.plot(
                crossing,
                50,
                "x",
                markersize=12,
                markeredgewidth=3,
                color=colors[group_label],
                zorder=10,
            )

            # Store results
            crossing_results.append(
                {
                    "subcondition": subcondition,
                    "scale": scale_name,
                    "group": group,
                    "crossing_point": crossing,
                    "ci_lower": ci_lower if not np.isnan(ci_lower) else np.nan,
                    "ci_upper": ci_upper if not np.isnan(ci_upper) else np.nan,
                    "r_squared": r_sq,
                    "extrapolated": extrapolated,
                    "n_trials": len(df_group),
                }
            )

            log.info(f"{group}: crossing at {crossing:.2f} (R²={r_sq:.3f})")

    # Add 50% threshold line
    ax.axhline(
        y=50,
        color="gray",
        linestyle="--",
        linewidth=2,
        alpha=0.5,
        label="50% threshold",
    )

    # Labels and formatting
    ax.set_xlabel(get_x_label(subcondition), fontsize=12, fontweight="bold")
    ax.set_ylabel("Confidence", fontsize=12, fontweight="bold")
    ax.set_title(
        f"{subcondition.capitalize()} Manipulation: Confidence by {scale_name}",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()

    # Save
    output_path = output_dir / f"{subcondition}_confidence_by_{scale_name}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    log.info(f"Saved: {output_path.name}")
    plt.close()

    return crossing_results


def get_x_label(subcondition):
    """Get appropriate x-axis label for subcondition."""
    labels = {
        "egress": "Egress Angle (degrees, absolute)",
        "overlap": "Overlap Deviation (absolute)",
        "temporal": "Temporal Delay (frames)",
        "mass": "Mass Ratio",
        "size": "Size Ratio",
    }
    return labels.get(subcondition, subcondition.capitalize())


def main():
    """Main analysis pipeline."""
    log.info("CONFIDENCE THRESHOLD ANALYSIS BY MANIPULATION LEVEL")

    log.info("1. Loading v5 data...")
    df = load_v5_data()

    log.info("2. Loading scale data...")
    scales = load_scale_data()

    if len(scales) == 0:
        log.error("No scale data found!")
        return

    # Create scale groups
    log.info("3. Creating scale groups...")
    df = create_scale_groups(df, scales)

    # Prepare subcondition levels
    log.info("4. Preparing subcondition levels...")
    df = prepare_subcondition_levels(df)

    output_dir = PROJECT_ROOT / "figures" / "v5" / "confidence_threshold_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("5. Output directory: %s", output_dir)

    # Create plots
    log.info("6. Creating plots...")
    all_crossing_results = []

    subconditions = ["egress", "overlap", "temporal", "mass", "size"]
    scale_names = list(scales.keys())

    for subcondition in subconditions:
        log.info(f"{subcondition.upper()}:")
        for scale_name in scale_names:
            results = plot_confidence_by_level(df, subcondition, scale_name, output_dir)
            if results:
                all_crossing_results.extend(results)

    # Save summary CSV
    log.info("7. Saving summary CSV...")
    if all_crossing_results:
        df_summary = pd.DataFrame(all_crossing_results)
        output_csv = output_dir / "threshold_crossings_summary.csv"
        df_summary.to_csv(output_csv, index=False)
        log.info("Saved: %s", output_csv)

        # Print summary statistics
        log.info("SUMMARY STATISTICS")
        log.info(f"Total crossing points identified: {len(df_summary)}")
        log.info("By subcondition:")
        for subcon in subconditions:
            n = len(df_summary[df_summary["subcondition"] == subcon])
            log.info("%s: %s", subcon, n)

    log.info("ANALYSIS COMPLETE")
    log.info("Outputs saved to: %s", output_dir)
    log.info("- 15 plots (5 subconditions × 3 scales)")
    log.info("- threshold_crossings_summary.csv")


if __name__ == "__main__":
    main()
