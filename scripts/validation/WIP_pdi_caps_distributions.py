"""Diagnostic plot: PDI and CAPS distributions (raw, sqrt, log) to assess non-normality.

Shows:
- Raw distribution with skew/kurtosis and Shapiro-Wilk p-value
- sqrt-transformed distribution (handles zeros)
- log(x+1)-transformed distribution (handles zeros)

Used to decide whether transformation is warranted before re-fitting the
heteroscedastic GLMM with transformed predictors.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
HQ_PATH = ROOT / "data" / "hallucinatory_quotient_scores.csv"
DATA_PATH = ROOT / "data" / "human_v5" / "human_data_filtered.csv"
FIG_DIR = ROOT / "figures" / "validation"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def diagnostics(x: np.ndarray) -> dict:
    """Compute distribution diagnostics."""
    x = x[~np.isnan(x)]
    return {
        "n": len(x),
        "mean": np.mean(x),
        "median": np.median(x),
        "sd": np.std(x, ddof=1),
        "min": np.min(x),
        "max": np.max(x),
        "skew": sp_stats.skew(x),
        "kurtosis": sp_stats.kurtosis(x),
        "shapiro_p": sp_stats.shapiro(x).pvalue if len(x) < 5000 else np.nan,
    }


def plot_distribution(ax: plt.Axes, x: np.ndarray, title: str, color: str) -> None:
    """Plot histogram + KDE + normal overlay."""
    x = x[~np.isnan(x)]
    ax.hist(x, bins=25, density=True, alpha=0.55, color=color, edgecolor="white")

    # KDE
    kde = sp_stats.gaussian_kde(x)
    x_range = np.linspace(x.min(), x.max(), 200)
    ax.plot(x_range, kde(x_range), color=color, linewidth=2, label="KDE")

    # Normal overlay
    normal_pdf = sp_stats.norm.pdf(x_range, x.mean(), x.std())
    ax.plot(
        x_range, normal_pdf, color="black", linestyle="--", linewidth=1.5, label="Normal"
    )

    # Diagnostics text
    d = diagnostics(x)
    text = (
        f"skew = {d['skew']:+.2f}\n"
        f"kurt = {d['kurtosis']:+.2f}\n"
        f"Shapiro p = {d['shapiro_p']:.3f}"
    )
    ax.text(
        0.97,
        0.97,
        text,
        transform=ax.transAxes,
        fontsize=9,
        ha="right",
        va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray", pad=4),
    )

    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, loc="upper left")


def main() -> None:
    """Generate distribution comparison figure."""
    hq = pd.read_csv(HQ_PATH)
    df = pd.read_csv(DATA_PATH)

    # Subset to participants in filtered analysis
    valid_pids = df.participant.unique()
    hq_sub = hq[hq.participant.isin(valid_pids)].copy()

    # Compute totals from z-scored subscales (matches pipeline)
    # PDI totals are sum of 4 z-scored PDI subscales
    pdi_cols = [
        "PDI_Endorsement",
        "PDI_Distress",
        "PDI_Preoccupation",
        "PDI_Conviction",
    ]
    caps_cols = [
        "CAPS_Endorsement",
        "CAPS_Distress",
        "CAPS_Intensity",
        "CAPS_Frequency",
    ]

    # Check what columns exist
    print("Available PDI/CAPS columns:")
    for c in hq_sub.columns:
        if "PDI" in c or "CAPS" in c:
            print(f"  {c}")

    # Use the pre-computed totals if they exist; otherwise compute from subscales
    if "pdi_total" not in hq_sub.columns:
        print("\npdi_total not found; computing from z-scored subscales")
        for col in pdi_cols:
            hq_sub[col + "_z"] = sp_stats.zscore(hq_sub[col].dropna())
        hq_sub["pdi_total"] = hq_sub[[c + "_z" for c in pdi_cols]].sum(axis=1)
    if "caps_total" not in hq_sub.columns:
        print("caps_total not found; computing from z-scored subscales")
        for col in caps_cols:
            hq_sub[col + "_z"] = sp_stats.zscore(hq_sub[col].dropna())
        hq_sub["caps_total"] = hq_sub[[c + "_z" for c in caps_cols]].sum(axis=1)

    # Also compute raw sums (not z-scored) for transformation
    # Raw sums will have zero floor (no negative) so log/sqrt is meaningful
    hq_sub["pdi_raw_sum"] = hq_sub[pdi_cols].sum(axis=1)
    hq_sub["caps_raw_sum"] = hq_sub[caps_cols].sum(axis=1)

    print(f"\nN participants: {len(hq_sub)}")
    print(f"pdi_total (z-scored sum): min={hq_sub.pdi_total.min():.2f}, max={hq_sub.pdi_total.max():.2f}")
    print(f"pdi_raw_sum: min={hq_sub.pdi_raw_sum.min():.2f}, max={hq_sub.pdi_raw_sum.max():.2f}")
    print(f"caps_total (z-scored sum): min={hq_sub.caps_total.min():.2f}, max={hq_sub.caps_total.max():.2f}")
    print(f"caps_raw_sum: min={hq_sub.caps_raw_sum.min():.2f}, max={hq_sub.caps_raw_sum.max():.2f}")

    # Figure: 2 scales x 4 transforms (z-score sum, raw sum, sqrt, log)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle(
        "PDI and CAPS distributions: raw, z-scored sum, sqrt, log(x+1)",
        fontsize=14,
        fontweight="bold",
    )

    variants = [
        ("pdi_total", "caps_total"),
    ]

    for row, (pdi_col_name, caps_col_name) in enumerate(variants):
        for col_idx, (data_col, title_suffix, transform) in enumerate(
            [
                ("pdi_raw_sum", "PDI raw sum", lambda x: x),
                ("pdi_total", "PDI z-score sum (current)", lambda x: x),
                ("pdi_raw_sum", "PDI sqrt", lambda x: np.sqrt(x)),
                ("pdi_raw_sum", "PDI log(x+1)", lambda x: np.log1p(x)),
            ]
        ):
            x = transform(hq_sub[data_col].dropna().values)
            plot_distribution(axes[0, col_idx], x, title_suffix, color="#d62728")

        for col_idx, (data_col, title_suffix, transform) in enumerate(
            [
                ("caps_raw_sum", "CAPS raw sum", lambda x: x),
                ("caps_total", "CAPS z-score sum (current)", lambda x: x),
                ("caps_raw_sum", "CAPS sqrt", lambda x: np.sqrt(x)),
                ("caps_raw_sum", "CAPS log(x+1)", lambda x: np.log1p(x)),
            ]
        ):
            x = transform(hq_sub[data_col].dropna().values)
            plot_distribution(axes[1, col_idx], x, title_suffix, color="#1f77b4")

    plt.tight_layout()
    out_path = FIG_DIR / "DRAFT_pdi_caps_distributions.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved: {out_path}")

    # Print diagnostic table
    print("\n" + "=" * 70)
    print("DISTRIBUTION DIAGNOSTICS")
    print("=" * 70)
    print(f"{'Scale':<30} {'skew':>8} {'kurt':>8} {'Shapiro p':>12}")
    print("-" * 70)

    for label, col, transform in [
        ("PDI raw sum", "pdi_raw_sum", lambda x: x),
        ("PDI z-score sum", "pdi_total", lambda x: x),
        ("PDI sqrt", "pdi_raw_sum", lambda x: np.sqrt(x)),
        ("PDI log(x+1)", "pdi_raw_sum", lambda x: np.log1p(x)),
        ("CAPS raw sum", "caps_raw_sum", lambda x: x),
        ("CAPS z-score sum", "caps_total", lambda x: x),
        ("CAPS sqrt", "caps_raw_sum", lambda x: np.sqrt(x)),
        ("CAPS log(x+1)", "caps_raw_sum", lambda x: np.log1p(x)),
    ]:
        x = transform(hq_sub[col].dropna().values)
        d = diagnostics(x)
        print(
            f"{label:<30} {d['skew']:>8.3f} {d['kurtosis']:>8.3f} {d['shapiro_p']:>12.4f}"
        )


if __name__ == "__main__":
    main()
