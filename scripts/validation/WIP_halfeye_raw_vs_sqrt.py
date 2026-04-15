"""Halfeye comparison: raw PDI/CAPS vs sqrt-transformed PDI/CAPS on egress.

Compares per-level HQ simple slope distributions between:
- Raw: z-scored sum of PDI/CAPS subscales (current S06_01 production result)
- Sqrt: z-scored sqrt(raw sum) — fixes input-side non-normality

Loads:
- Raw per-level samples from S06_01 production:
    data/human_v5/analysis_outputs/bayesian_glmm/{pdi_total,caps_total}/
    bayesian_posterior_samples_egress_magnitude.npz (error)
    bayesian_confidence_posterior_samples_egress_magnitude.npz (confidence)
- Sqrt per-level samples from WIP_pdi_caps_sqrt_egress_glmm.py:
    data/human_v5/analysis_outputs/validation/
    sqrt_glmm_samples_{pdi_sqrt,caps_sqrt}_{error,confidence}.npz
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
BAYESIAN_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
VALIDATION_DIR = ROOT / "data" / "human_v5" / "analysis_outputs" / "validation"
FIG_DIR = ROOT / "figures" / "validation"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LEVEL_LABELS = ["|4.5°|", "|7.5°|", "|15°|"]
PDI_COLOR = "#d62728"
CAPS_COLOR = "#1f77b4"
RAW_COLOR = "#888888"


def load_raw_samples(scale: str, outcome: str) -> np.ndarray:
    """Load S06_01 production samples (raw z-scored sum predictor)."""
    variant = "pdi_total" if scale == "pdi" else "caps_total"
    prefix = (
        "bayesian_confidence_posterior_samples"
        if outcome == "confidence"
        else "bayesian_posterior_samples"
    )
    path = BAYESIAN_DIR / variant / f"{prefix}_egress_magnitude.npz"
    data = np.load(path, allow_pickle=True)
    return np.stack([data[f"level_{k}"] for k in range(3)])


def load_sqrt_samples(scale: str, outcome: str) -> np.ndarray:
    """Load validation samples (sqrt-transformed predictor)."""
    predictor = f"{scale}_sqrt"
    path = VALIDATION_DIR / f"sqrt_glmm_samples_{predictor}_{outcome}.npz"
    data = np.load(path)
    return np.stack([data[f"level_{k}"] for k in range(3)])


def plot_halfeye(
    ax: plt.Axes,
    samples: np.ndarray,
    y_pos: float,
    color: str,
    alpha_fill: float = 0.5,
    width: float = 0.35,
) -> None:
    """Plot a halfeye density at y_pos."""
    kde = sp_stats.gaussian_kde(samples, bw_method=0.25)
    x_range = np.linspace(samples.min(), samples.max(), 200)
    density = kde(x_range)
    density = density / density.max() * width

    ax.fill_between(
        x_range, y_pos, y_pos + density, color=color, alpha=alpha_fill, linewidth=0
    )
    ax.plot(x_range, y_pos + density, color=color, linewidth=1.0, alpha=0.9)
    ax.hlines(
        y_pos, samples.min(), samples.max(), color=color, alpha=0.25, linewidth=0.5
    )

    q = np.percentile(samples, [2.5, 17, 50, 83, 97.5])
    ax.hlines(y_pos, q[0], q[4], color=color, linewidth=1.5)
    ax.hlines(y_pos, q[1], q[3], color=color, linewidth=4.0)
    ax.plot(
        q[2],
        y_pos,
        "o",
        color="white",
        markersize=6,
        markeredgecolor=color,
        markeredgewidth=1.5,
        zorder=10,
    )


def main() -> None:
    """Create raw vs sqrt halfeye comparison figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "Effect of sqrt-transformation on PDI and CAPS predictors (egress magnitude)",
        fontsize=14,
        fontweight="bold",
    )

    for row, scale in enumerate(["pdi", "caps"]):
        color = PDI_COLOR if scale == "pdi" else CAPS_COLOR
        for col, outcome in enumerate(["error", "confidence"]):
            ax = axes[row, col]

            raw = load_raw_samples(scale, outcome)
            sqrt = load_sqrt_samples(scale, outcome)

            for k in range(3):
                y_base = k * 2
                plot_halfeye(
                    ax, raw[k], y_pos=y_base, color=RAW_COLOR, alpha_fill=0.35
                )
                plot_halfeye(
                    ax, sqrt[k], y_pos=y_base + 0.75, color=color, alpha_fill=0.55
                )

            ax.axvline(0, color="black", linestyle=":", alpha=0.4, linewidth=0.8)

            yticks = [k * 2 + 0.4 for k in range(3)]
            ax.set_yticks(yticks)
            ax.set_yticklabels(LEVEL_LABELS)
            ax.set_ylim(-0.5, 6.0)

            outcome_label = "Error" if outcome == "error" else "Confidence"
            ax.set_xlabel(f"HQ → {outcome_label}", fontsize=10)

            scale_label = "PDI Total" if scale == "pdi" else "CAPS Total"
            ax.set_title(f"{scale_label} — {outcome_label}", fontsize=11)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color=RAW_COLOR, alpha=0.4, label="Raw (z-scored sum, skewed)"),
        Patch(color=PDI_COLOR, alpha=0.55, label="Sqrt-transformed (PDI row)"),
        Patch(color=CAPS_COLOR, alpha=0.55, label="Sqrt-transformed (CAPS row)"),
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

    out_path = FIG_DIR / "DRAFT_halfeye_raw_vs_sqrt_egress.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {out_path}")


if __name__ == "__main__":
    main()
