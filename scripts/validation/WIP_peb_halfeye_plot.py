"""Halfeye comparison plot: per-level (not pooled) vs PEB-pooled for PDI/CAPS egress.

Creates a 2x2 halfeye plot showing:
- Rows: PDI_total, CAPS_total
- Cols: Error, Confidence
- Within each panel: 3 egress levels, per-level distribution (gray) vs PEB-shrunk (colored)

Loads:
- Per-level posterior samples from S06_01: bayesian_posterior_samples_egress_magnitude.npz
- PEB posterior samples from validation run: peb_samples_{variant}_{outcome}.npz
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
BAYESIAN_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
VALIDATION_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "validation"
FIG_DIR = ROOT / "figures" / "validation"
FIG_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = ["pdi_total", "caps_total"]
OUTCOMES = ["error", "confidence"]
LEVEL_LABELS = ["|4.5°|", "|7.5°|", "|15°|"]

PDI_COLOR = "#d62728"
CAPS_COLOR = "#1f77b4"
PERLEVEL_COLOR = "#888888"


def load_per_level_samples(variant: str, outcome: str) -> np.ndarray:
    """Load S06_01 per-level posterior samples. Returns (3, n_samples)."""
    prefix = (
        "bayesian_confidence_posterior_samples"
        if outcome == "confidence"
        else "bayesian_posterior_samples"
    )
    path = BAYESIAN_DIR / variant / f"{prefix}_egress_magnitude.npz"
    data = np.load(path, allow_pickle=True)
    return np.stack([data[f"level_{k}"] for k in range(3)])


def load_peb_samples(variant: str, outcome: str) -> np.ndarray:
    """Load PEB posterior theta samples. Returns (3, n_samples)."""
    path = VALIDATION_DIR / f"peb_samples_{variant}_{outcome}.npz"
    data = np.load(path)
    return np.stack(
        [data["theta_level_0"], data["theta_level_1"], data["theta_level_2"]]
    )


def plot_halfeye(
    ax: plt.Axes,
    samples: np.ndarray,
    y_pos: float,
    color: str,
    alpha_fill: float = 0.5,
    width: float = 0.35,
) -> None:
    """Plot a halfeye density on a horizontal axis at y_pos.

    Parameters
    ----------
    ax : matplotlib axis
    samples : 1d array of posterior samples
    y_pos : vertical position for the halfeye
    color : fill/line color
    alpha_fill : alpha for KDE fill
    width : half-width of the eye (vertical extent)
    """
    # KDE
    kde = sp_stats.gaussian_kde(samples, bw_method=0.25)
    x_range = np.linspace(samples.min(), samples.max(), 200)
    density = kde(x_range)
    density = density / density.max() * width

    # Fill (half-eye: only above the baseline)
    ax.fill_between(
        x_range, y_pos, y_pos + density, color=color, alpha=alpha_fill, linewidth=0
    )
    ax.plot(x_range, y_pos + density, color=color, linewidth=1.0, alpha=0.9)

    # Baseline
    ax.hlines(y_pos, samples.min(), samples.max(), color=color, alpha=0.25, linewidth=0.5)

    # Interval: 66% thick, 95% thin, median dot
    q = np.percentile(samples, [2.5, 17, 50, 83, 97.5])
    median = q[2]
    ci_66 = (q[1], q[3])
    ci_95 = (q[0], q[4])

    ax.hlines(y_pos, ci_95[0], ci_95[1], color=color, linewidth=1.5)
    ax.hlines(y_pos, ci_66[0], ci_66[1], color=color, linewidth=4.0)
    ax.plot(median, y_pos, "o", color="white", markersize=6, markeredgecolor=color,
            markeredgewidth=1.5, zorder=10)


def main() -> None:
    """Create halfeye comparison figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "PEB Pooling vs Per-Level: PDI and CAPS on Egress Magnitude",
        fontsize=14,
        fontweight="bold",
    )

    for row, variant in enumerate(VARIANTS):
        color = PDI_COLOR if variant == "pdi_total" else CAPS_COLOR
        for col, outcome in enumerate(OUTCOMES):
            ax = axes[row, col]

            per_level = load_per_level_samples(variant, outcome)  # (3, n)
            peb_theta = load_peb_samples(variant, outcome)  # (3, n)

            # Plot: for each egress level, two halfeyes stacked
            # Not-pooled (gray) below, pooled (colored) above
            for k in range(3):
                y_base = k * 2  # space levels
                plot_halfeye(
                    ax,
                    per_level[k],
                    y_pos=y_base,
                    color=PERLEVEL_COLOR,
                    alpha_fill=0.35,
                )
                plot_halfeye(
                    ax,
                    peb_theta[k],
                    y_pos=y_base + 0.75,
                    color=color,
                    alpha_fill=0.5,
                )

            # Zero reference
            ax.axvline(0, color="black", linestyle=":", alpha=0.4, linewidth=0.8)

            # Y labels
            yticks = [k * 2 + 0.4 for k in range(3)]
            ax.set_yticks(yticks)
            ax.set_yticklabels(LEVEL_LABELS)
            ax.set_ylim(-0.5, 6.0)

            # X label
            outcome_label = "Error" if outcome == "error" else "Confidence"
            ax.set_xlabel(f"HQ → {outcome_label}", fontsize=10)

            # Title
            variant_label = "PDI Total" if variant == "pdi_total" else "CAPS Total"
            ax.set_title(f"{variant_label} — {outcome_label}", fontsize=11)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    # Legend (shared, in figure coordinates)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color=PERLEVEL_COLOR, alpha=0.4, label="Per-level (not pooled, S06_01)"),
        Patch(color=PDI_COLOR, alpha=0.5, label="PEB-shrunk (PDI row)"),
        Patch(color=CAPS_COLOR, alpha=0.5, label="PEB-shrunk (CAPS row)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)

    out_path = FIG_DIR / "DRAFT_peb_halfeye_pdi_caps_egress.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Halfeye figure saved: {out_path}")


if __name__ == "__main__":
    main()
