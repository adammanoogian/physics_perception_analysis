#!/usr/bin/env python3
r"""S06_08 - Multi-Variant Scale-Total Halfeye Comparison Plots.

Produces multi-variant halfeye comparison figures overlaying posterior
distributions from multiple scale-total decomposition variants on the same figure,
and a variance comparison CSV across all variants and conditions.

Usage::

    python scripts/pipeline/S06_08_multi_variant_halfeye.py --fork both --all
    python scripts/pipeline/S06_08_multi_variant_halfeye.py \
        --fork both --all --combined
    python scripts/pipeline/S06_08_multi_variant_halfeye.py \
        --variants HQ_composite pdi_total
    python scripts/pipeline/S06_08_multi_variant_halfeye.py \
        --condition egress_magnitude --combined
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _paths import PROJECT_ROOT
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BAYESIAN_DIR = (
    PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
)
FIG_BASE = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"

# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------
FORK1_VARIANTS = ["HQ_composite", "pdi_total", "caps_total", "spq_total"]
FORK2_VARIANTS = FORK1_VARIANTS  # single fork — both flags produce the same plot
ALL_VARIANTS = ["HQ_composite", "pdi_total", "caps_total", "spq_total"]

VARIANT_DISPLAY: dict[str, str] = {
    "HQ_composite": "Composite (all 12 subscales)",
    "pdi_total": "PDI Total (4 subscales)",
    "caps_total": "CAPS Total (4 subscales)",
    "spq_total": "SPQ Total (4 subscales)",
}

# Color palette — one distinct colour per variant
VARIANT_COLORS: dict[str, str] = {
    "HQ_composite": "#333333",
    "pdi_total": "#2ca02c",
    "caps_total": "#e377c2",
    "spq_total": "#ff7f0e",
}

# ---------------------------------------------------------------------------
# Condition registry (mirrors S06_07)
# ---------------------------------------------------------------------------
CONDITION_REGISTRY: dict[str, dict] = {
    "egress_magnitude": {
        "y_label": "Egress Magnitude (deg)",
        "x_label": (
            r"Simple slope at each egress level  "
            r"($\beta_{S} + \beta_{S \times level[j]}$)"
        ),
        "fig_dir": FIG_BASE / "egress" / "bayesian_glmm" / "magnitude",
        "title_prefix": "Egress: ",
        "error_label": "Directional Error",
    },
    "temporal": {
        "y_label": "Temporal Delay (frames)",
        "x_label": (
            r"Simple slope at each temporal level  "
            r"($\beta_{S} + \beta_{S \times level[j]}$)"
        ),
        "fig_dir": FIG_BASE / "temporal" / "bayesian_glmm",
        "title_prefix": "Temporal: ",
        "error_label": "Absolute Error",
    },
    "overlap": {
        "y_label": "Overlap Ratio",
        "x_label": (
            r"Simple slope at each overlap level  "
            r"($\beta_{S} + \beta_{S \times level[j]}$)"
        ),
        "fig_dir": FIG_BASE / "overlap" / "bayesian_glmm",
        "title_prefix": "Overlap: ",
        "error_label": "Absolute Error",
    },
    "mass_size": {
        "y_label": "Mass Ratio",
        "x_label": (
            r"Simple slope at each mass level  "
            r"($\beta_{S} + \beta_{S \times level[j]}$)"
        ),
        "fig_dir": FIG_BASE / "mass+size" / "bayesian_glmm",
        "title_prefix": "Mass+Size: ",
        "error_label": "Absolute Error",
    },
}

# Half-eye geometry
_HEIGHT_MULTI = 0.15  # smaller than single-variant (0.35) due to stacking
_INTERVAL_OFFSET = -0.04  # point-interval below y_center


# ---------------------------------------------------------------------------
# Core drawing
# ---------------------------------------------------------------------------


def _draw_half_eye(ax, samples, y_center, color, height=0.35):
    """Draw a half-eye (KDE polygon + point-interval) for a posterior sample.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    samples : np.ndarray
        1-D array of posterior samples.
    y_center : float
        Vertical center for the distribution.
    color : str
        Fill and line color.
    height : float
        Maximum KDE height in data units.
    """
    kde = gaussian_kde(samples)
    lo, hi = np.percentile(samples, [0.5, 99.5])
    x_grid = np.linspace(lo, hi, 300)
    density = kde(x_grid)
    density_scaled = density / density.max() * height

    ax.fill_between(
        x_grid,
        y_center,
        y_center + density_scaled,
        color=color,
        alpha=0.38,
        linewidth=0,
    )
    ax.plot(x_grid, y_center + density_scaled, color=color, linewidth=0.8, alpha=0.7)

    ci95_lo, ci95_hi = np.percentile(samples, [2.5, 97.5])
    ci80_lo, ci80_hi = np.percentile(samples, [10, 90])
    mean_val = float(np.mean(samples))
    offset = _INTERVAL_OFFSET

    ax.plot(
        [ci95_lo, ci95_hi],
        [y_center + offset] * 2,
        color=color,
        linewidth=1.0,
        solid_capstyle="round",
    )
    ax.plot(
        [ci80_lo, ci80_hi],
        [y_center + offset] * 2,
        color=color,
        linewidth=2.5,
        solid_capstyle="round",
    )
    ax.plot(
        mean_val,
        y_center + offset,
        "o",
        color="white",
        markeredgecolor=color,
        markeredgewidth=1.2,
        markersize=4.5,
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def _variant_data_dir(variant: str) -> Path:
    """Return the directory containing NPZ/CSV files for a variant.

    Parameters
    ----------
    variant : str
        Variant name (e.g. 'HQ_composite', 'pdi_caps_composite').

    Returns
    -------
    Path
        Directory path (may not exist).
    """
    if variant == "HQ_composite":
        return Path(BAYESIAN_DIR)
    return Path(BAYESIAN_DIR) / variant


def _load_npz(
    variant: str, condition: str, outcome: str
) -> dict[int, np.ndarray] | None:
    """Load posterior simple-slope arrays from a NPZ file.

    Parameters
    ----------
    variant : str
        HQ variant name.
    condition : str
        Condition name (e.g. 'egress_magnitude').
    outcome : str
        'error' or 'confidence'.

    Returns
    -------
    dict[int, np.ndarray] or None
        Mapping level_idx -> samples array, or None if file not found.
    """
    data_dir = _variant_data_dir(variant)
    if outcome == "error":
        fname = f"bayesian_posterior_samples_{condition}.npz"
    else:
        fname = f"bayesian_confidence_posterior_samples_{condition}.npz"

    fpath = data_dir / fname
    if not fpath.exists():
        return None
    npz = np.load(fpath)
    return {int(k.replace("level_", "")): npz[k] for k in npz.files}


def _load_summary(variant: str, condition: str, outcome: str) -> pd.DataFrame | None:
    """Load simple-slope summary CSV for a variant/condition/outcome.

    Parameters
    ----------
    variant : str
        HQ variant name.
    condition : str
        Condition name.
    outcome : str
        'error' or 'confidence'.

    Returns
    -------
    pd.DataFrame or None
    """
    data_dir = _variant_data_dir(variant)
    if outcome == "error":
        fname = f"bayesian_simple_slopes_{condition}.csv"
    else:
        fname = f"bayesian_confidence_simple_slopes_{condition}.csv"
    fpath = data_dir / fname
    if not fpath.exists():
        return None
    return pd.read_csv(fpath)


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def _build_single_outcome_figure(
    condition: str,
    outcome: str,
    variants: list[str],
    reg: dict,
) -> plt.Figure | None:
    """Build a multi-variant halfeye figure for one outcome.

    Parameters
    ----------
    condition : str
        Condition name.
    outcome : str
        'error' or 'confidence'.
    variants : list[str]
        Ordered list of variant names to overlay.
    reg : dict
        Condition registry entry.

    Returns
    -------
    matplotlib.figure.Figure or None
        Figure, or None if no data found.
    """
    # Gather per-variant data
    loaded: list[tuple[str, dict[int, np.ndarray], pd.DataFrame]] = []
    for variant in variants:
        slopes = _load_npz(variant, condition, outcome)
        summary = _load_summary(variant, condition, outcome)
        if slopes is None or summary is None:
            print(
                f"  SKIP {variant} [{outcome}] — NPZ or summary CSV not found"
            )
            continue
        loaded.append((variant, slopes, summary))

    if not loaded:
        return None

    # Determine level count from first loaded variant
    n_levels = len(loaded[0][1])
    n_variants = len(loaded)

    # Vertical band per level; variants stacked within band
    band_height = n_variants * (_HEIGHT_MULTI + 0.08) + 0.3
    fig_height = max(4.0, n_levels * band_height)
    fig, ax = plt.subplots(figsize=(8, fig_height))

    # Compute y positions: level i, variant k (0-indexed bottom-up)
    # base y for level i = i * band_height; variant 0 at base, variant N-1 at top
    def _y(level_idx: int, variant_idx: int) -> float:
        base = level_idx * band_height
        return base + variant_idx * (_HEIGHT_MULTI + 0.08) + 0.15

    # Extract level labels from first loaded variant's summary
    level_labels: dict[int, str] = {}
    _, _, first_summary = loaded[0]
    for _, row in first_summary.iterrows():
        level_labels[int(row["level_idx"])] = str(row["level_label"])

    for variant_idx, (variant, slopes, _summary) in enumerate(loaded):
        color = VARIANT_COLORS.get(variant, "#555555")
        for level_idx in sorted(slopes.keys()):
            samples = slopes[level_idx]
            y_center = _y(level_idx, variant_idx)
            _draw_half_eye(ax, samples, y_center, color, height=_HEIGHT_MULTI)

    # Y-tick at midpoint of each level band
    ytick_positions = []
    ytick_labels_list = []
    for level_idx in range(n_levels):
        mid = (
            _y(level_idx, 0) + _y(level_idx, n_variants - 1) + _HEIGHT_MULTI
        ) / 2.0
        ytick_positions.append(mid)
        ytick_labels_list.append(level_labels.get(level_idx, str(level_idx)))

    ax.set_yticks(ytick_positions)
    ax.set_yticklabels(ytick_labels_list, fontsize=10)
    ax.set_ylabel(reg["y_label"], fontsize=11)

    ax.set_xlabel(reg["x_label"], fontsize=10, color="#333333")
    ax.tick_params(axis="x", colors="#333333")
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.6, linewidth=1.5)
    ax.grid(axis="x", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    handles = [
        mpatches.Patch(
            facecolor=VARIANT_COLORS.get(v, "#555555"),
            alpha=0.7,
            label=VARIANT_DISPLAY.get(v, v),
        )
        for v, _, _ in loaded
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        fontsize=8,
        framealpha=0.85,
        title="Scale total",
        title_fontsize=8,
    )

    # Title
    outcome_label = (
        reg.get("error_label", "Directional Error")
        if outcome == "error"
        else "Confidence"
    )
    outcome_color = "#d62728" if outcome == "error" else "#1f77b4"
    prefix = f"{reg.get('title_prefix', '')}Scale-total decomposition: "
    fig.text(0.50, 0.98, prefix, fontsize=12, ha="right", va="top", color="black",
             transform=fig.transFigure)
    fig.text(0.50, 0.98, outcome_label, fontsize=12, ha="left", va="top",
             color=outcome_color, fontweight="bold", transform=fig.transFigure)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def _build_combined_figure(
    condition: str,
    variants: list[str],
    reg: dict,
) -> plt.Figure | None:
    """Build a 2-panel combined multi-variant figure (error | confidence).

    Parameters
    ----------
    condition : str
        Condition name.
    variants : list[str]
        Ordered list of variant names.
    reg : dict
        Condition registry entry.

    Returns
    -------
    matplotlib.figure.Figure or None
    """
    loaded_err: list[tuple[str, dict[int, np.ndarray], pd.DataFrame]] = []
    loaded_conf: list[tuple[str, dict[int, np.ndarray], pd.DataFrame]] = []

    for variant in variants:
        for outcome, target in [("error", loaded_err), ("confidence", loaded_conf)]:
            slopes = _load_npz(variant, condition, outcome)
            summary = _load_summary(variant, condition, outcome)
            if slopes is None or summary is None:
                print(
                    f"  SKIP {variant} [{outcome}] combined"
                    " — NPZ or summary CSV not found"
                )
                continue
            target.append((variant, slopes, summary))

    if not loaded_err and not loaded_conf:
        return None

    # Use whichever side has data for layout
    ref_loaded = loaded_err if loaded_err else loaded_conf
    n_levels = len(ref_loaded[0][1])
    n_variants = len(ref_loaded)
    band_height = n_variants * (_HEIGHT_MULTI + 0.08) + 0.3
    fig_height = max(4.0, n_levels * band_height)

    fig, (ax_err, ax_conf) = plt.subplots(1, 2, sharey=True, figsize=(14, fig_height))

    def _y(level_idx: int, variant_idx: int) -> float:
        base = level_idx * band_height
        return base + variant_idx * (_HEIGHT_MULTI + 0.08) + 0.15

    # Level labels from error summary (or confidence if error missing)
    level_labels: dict[int, str] = {}
    src_loaded = loaded_err if loaded_err else loaded_conf
    _, _, first_summary = src_loaded[0]
    for _, row in first_summary.iterrows():
        level_labels[int(row["level_idx"])] = str(row["level_label"])

    def _render_panel(ax, loaded):
        for variant_idx, (variant, slopes, _summary) in enumerate(loaded):
            color = VARIANT_COLORS.get(variant, "#555555")
            for level_idx in sorted(slopes.keys()):
                samples = slopes[level_idx]
                y_center = _y(level_idx, variant_idx)
                _draw_half_eye(ax, samples, y_center, color, height=_HEIGHT_MULTI)

    _render_panel(ax_err, loaded_err)
    _render_panel(ax_conf, loaded_conf)

    # Y ticks (shared)
    ytick_positions = []
    for level_idx in range(n_levels):
        mid = (
            _y(level_idx, 0) + _y(level_idx, n_variants - 1) + _HEIGHT_MULTI
        ) / 2.0
        ytick_positions.append(mid)

    ax_err.set_yticks(ytick_positions)
    ax_err.set_yticklabels(
        [level_labels.get(i, str(i)) for i in range(n_levels)], fontsize=10
    )
    ax_err.set_ylabel(reg["y_label"], fontsize=11)

    for ax in (ax_err, ax_conf):
        ax.set_xlabel(reg["x_label"], fontsize=10, color="#333333")
        ax.tick_params(axis="x", colors="#333333")
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.6, linewidth=1.5)
        ax.grid(axis="x", alpha=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_conf.tick_params(labelleft=False)

    ax_err.set_title(
        reg.get("error_label", "Directional Error"),
        fontsize=12, fontweight="bold", color="#d62728"
    )
    ax_conf.set_title("Confidence", fontsize=12, fontweight="bold", color="#1f77b4")

    # Shared legend on right panel
    used_variants = [v for v, _, _ in (loaded_err or loaded_conf)]
    handles = [
        mpatches.Patch(
            facecolor=VARIANT_COLORS.get(v, "#555555"),
            alpha=0.7,
            label=VARIANT_DISPLAY.get(v, v),
        )
        for v in used_variants
    ]
    ax_conf.legend(
        handles=handles,
        loc="upper right",
        fontsize=8,
        framealpha=0.85,
        title="Scale total",
        title_fontsize=8,
    )

    fig.suptitle(
        f"{reg.get('title_prefix', '')}Scale-total decomposition: simple slopes by level",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save figure as PNG (dpi=200) and SVG (fonttype=none).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    output_path : Path
        Output PNG path; SVG path is derived automatically.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    svg_path = output_path.with_suffix(".svg")
    old_ft = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.rcParams["svg.fonttype"] = old_ft

    plt.close(fig)
    print(f"  saved -> {output_path.relative_to(PROJECT_ROOT)}")
    print(f"  saved -> {svg_path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Variance comparison table
# ---------------------------------------------------------------------------


def make_variance_comparison_csv(variants: list[str], conditions: list[str]) -> None:
    """Read beta_sigma_hq from each variant/condition and save comparison CSV.

    Reads ``bayesian_hq_variance_{condition}.csv`` from each variant directory
    and assembles a side-by-side comparison table, printed to stdout and saved
    to the root bayesian_glmm directory.

    Parameters
    ----------
    variants : list[str]
        Variant names to include.
    conditions : list[str]
        Condition names to include.
    """
    rows = []
    for variant in variants:
        data_dir = _variant_data_dir(variant)
        for condition in conditions:
            fpath = data_dir / f"bayesian_hq_variance_{condition}.csv"
            if not fpath.exists():
                print(f"  SKIP variance {variant}/{condition} — file not found")
                continue
            df = pd.read_csv(fpath)
            row_df = df[df["parameter"] == "beta_sigma_hq"]
            if row_df.empty:
                print(
                    f"  SKIP variance {variant}/{condition}"
                    " — beta_sigma_hq not found"
                )
                continue
            row = row_df.iloc[0]
            rows.append(
                {
                    "variant": variant,
                    "variant_display": VARIANT_DISPLAY.get(variant, variant),
                    "condition": condition,
                    "mean": row["mean"],
                    "ci_2.5": row["ci_2.5"],
                    "ci_97.5": row["ci_97.5"],
                    "prob_positive": row["prob_positive"],
                    "credible": bool(row["credible"]),
                }
            )

    if not rows:
        print("  No variance data found; skipping comparison CSV.")
        return

    result_df = pd.DataFrame(rows)
    out_path = BAYESIAN_DIR / "multi_variant_hq_variance_comparison.csv"
    result_df.to_csv(out_path, index=False)
    print(f"\n  Variance comparison saved -> {out_path.relative_to(PROJECT_ROOT)}")

    # Print table to stdout
    print("\n  === beta_sigma_hq comparison ===")
    print(f"  {'Variant':<28} {'Condition':<20} {'Mean':>8} {'CI 2.5':>8} "
          f"{'CI 97.5':>8} {'P(>0)':>7} {'Credible':>9}")
    print("  " + "-" * 90)
    for _, r in result_df.iterrows():
        cred_str = "*" if r["credible"] else " "
        print(
            f"  {r['variant_display']:<28} {r['condition']:<20} "
            f"{r['mean']:>+8.4f} {r['ci_2.5']:>+8.4f} {r['ci_97.5']:>+8.4f} "
            f"{r['prob_positive']:>7.3f} {cred_str:>9}"
        )


# ---------------------------------------------------------------------------
# Per-condition generation
# ---------------------------------------------------------------------------


def generate_condition(
    condition: str,
    variants: list[str],
    combined: bool = False,
) -> None:
    """Generate multi-variant halfeye figures for one condition.

    Parameters
    ----------
    condition : str
        Condition name (must be in CONDITION_REGISTRY).
    variants : list[str]
        HQ variant names to overlay.
    combined : bool
        If True, produce a single 2-panel figure; otherwise produce separate
        per-outcome figures.
    """
    reg = CONDITION_REGISTRY.get(condition)
    if reg is None:
        print(
            f"  Unknown condition: {condition}. "
            f"Available: {list(CONDITION_REGISTRY.keys())}"
        )
        return

    fig_dir = reg["fig_dir"]

    if combined:
        fig = _build_combined_figure(condition, variants, reg)
        if fig is not None:
            out = fig_dir / f"multi_variant_halfeye_combined_{condition}.png"
            _save_figure(fig, out)
        return

    # Separate outcome figures
    for outcome in ("error", "confidence"):
        fig = _build_single_outcome_figure(condition, outcome, variants, reg)
        if fig is not None:
            out = fig_dir / f"multi_variant_halfeye_{outcome}_{condition}.png"
            _save_figure(fig, out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for S06_08 multi-variant halfeye plots."""
    parser = argparse.ArgumentParser(
        description="Multi-variant Bayesian halfeye comparison plots"
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help=(
            "Explicit list of HQ variant names to overlay. "
            "If omitted, use --fork to select a predefined set."
        ),
    )
    parser.add_argument(
        "--fork",
        choices=["1", "2", "both"],
        default=None,
        help=(
            "Shortcut to select fork variants. "
            "'1' = HQ_composite + pdi_caps_composite + spq_total; "
            "'2' = HQ_composite + pdi_total + perceptual_composite + spq_disorganized; "
            "'both' = all 6 variants."
        ),
    )
    parser.add_argument(
        "--condition",
        nargs="*",
        default=["egress_magnitude"],
        help=(
            "Condition(s) to plot (default: egress_magnitude). "
            f"Available: {list(CONDITION_REGISTRY.keys())}"
        ),
    )
    parser.add_argument(
        "--all", action="store_true", help="Generate for all registered conditions."
    )
    parser.add_argument(
        "--outcome",
        choices=["error", "confidence", "both"],
        default="both",
        help="Outcome(s) to plot when not using --combined (default: both).",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help=(
            "Generate combined 2-panel (error | confidence) figure "
            "instead of separate plots."
        ),
    )
    args = parser.parse_args()

    # Resolve variant list
    if args.variants is not None:
        variants = args.variants
    elif args.fork == "1":
        variants = FORK1_VARIANTS
    elif args.fork == "2":
        variants = FORK2_VARIANTS
    elif args.fork == "both":
        variants = ALL_VARIANTS
    else:
        variants = ALL_VARIANTS

    conditions = list(CONDITION_REGISTRY.keys()) if args.all else args.condition

    print("=== S06_08: Multi-Variant Scale-Total Halfeye Comparison ===\n")
    print(f"  Variants ({len(variants)}): {', '.join(variants)}")
    print(f"  Conditions: {', '.join(conditions)}")
    print(f"  Combined: {args.combined}\n")

    for cond in conditions:
        print(f"--- {cond} ---")
        generate_condition(cond, variants=variants, combined=args.combined)

    # Variance comparison table
    print("\n--- Variance comparison (beta_sigma_hq) ---")
    make_variance_comparison_csv(variants=variants, conditions=conditions)

    print("\nDone.")


if __name__ == "__main__":
    main()
