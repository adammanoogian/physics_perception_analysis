#!/usr/bin/env python3
"""
S06_07 - Bayesian Half-Eye Plots & Color-Coded Formula SVG
===========================================================

Creates half-eye posterior distribution plots for any Bayesian condition
that has saved .npz samples and summary CSVs from S06_01.

Also creates a formula SVG for the egress_magnitude model.

Usage:
    python scripts/pipeline/S06_07_bayesian_halfeye_plots.py --combined --all
    python scripts/pipeline/S06_07_bayesian_halfeye_plots.py --condition temporal
    python scripts/pipeline/S06_07_bayesian_halfeye_plots.py --condition egress_magnitude --formula
"""

from __future__ import annotations

from _paths import PROJECT_ROOT

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

BAYESIAN_DIR = PROJECT_ROOT / "data" / "human_v5" / "analysis_outputs" / "bayesian_glmm"
FIG_BASE = PROJECT_ROOT / "figures" / "v5" / "by_subcondition"
FORMULA_DIR = PROJECT_ROOT / "figures" / "project-images"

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

# Theme (mirrors POSTERIOR_THEME in analysis_config.py)
CLR_ERROR = "#d62728"  # error outcome (red)
CLR_CONF = "#1f77b4"  # confidence outcome (blue)
CLR_CREDIBLE = "#6a51a3"  # purple for credible (P>95%) effects
CLR_NEUTRAL = "#999999"  # grey for non-credible effects
CRED_THRESHOLD = 0.95

# Condition registry  — add new conditions here
CONDITION_REGISTRY = {
    "egress_magnitude": {
        "y_label": "Egress Magnitude (deg)",
        "x_label": r"Simple slope at each egress level  ($\beta_{S} + \beta_{S \times level[j]}$)",
        "fig_dir": FIG_BASE / "egress" / "bayesian_glmm" / "magnitude",
        "title_prefix": "Egress Subcondition: ",
        "error_label": "Directional Error",
    },
    "temporal": {
        "y_label": "Temporal Delay (frames)",
        "x_label": r"Simple slope at each temporal level  ($\beta_{S} + \beta_{S \times level[j]}$)",
        "fig_dir": FIG_BASE / "temporal" / "bayesian_glmm",
        "title_prefix": "Temporal Subcondition: ",
        "error_label": "Absolute Error",
    },
    "overlap": {
        "y_label": "Overlap Ratio",
        "x_label": r"Simple slope at each overlap level  ($\beta_{S} + \beta_{S \times level[j]}$)",
        "fig_dir": FIG_BASE / "overlap" / "bayesian_glmm",
        "title_prefix": "Overlap Subcondition: ",
        "error_label": "Absolute Error",
    },
    "mass_size": {
        "y_label": "Mass Ratio",
        "x_label": r"Simple slope at each mass level  ($\beta_{S} + \beta_{S \times level[j]}$)",
        "fig_dir": FIG_BASE / "mass+size" / "bayesian_glmm",
        "title_prefix": "Mass+Size Subcondition: ",
        "error_label": "Absolute Error",
    },
    "egress_temporal": {
        "y_label": "Temporal Level (frames)",
        "x_label": r"Simple slope ($\beta_{S} + \beta_{S \times level[j]}$)",
        "fig_dir": FIG_BASE / "egress_crossover" / "bayesian_glmm" / "temporal",
        "title_prefix": "Egress+Temporal: ",
        "error_label": "Directional Error",
    },
    "egress_overlap": {
        "y_label": "Overlap Ratio",
        "x_label": r"Simple slope ($\beta_{S} + \beta_{S \times level[j]}$)",
        "fig_dir": FIG_BASE / "egress_crossover" / "bayesian_glmm" / "overlap",
        "title_prefix": "Egress+Overlap: ",
        "error_label": "Directional Error",
    },
}


# Half-eye drawing


def _draw_half_eye(ax, samples, y_center, color, height=0.35):
    """KDE density polygon above, point-interval below."""
    kde = gaussian_kde(samples)
    lo, hi = np.percentile(samples, [0.5, 99.5])
    x_grid = np.linspace(lo, hi, 300)
    density = kde(x_grid)
    density_scaled = density / density.max() * height

    # Upper: filled KDE
    ax.fill_between(
        x_grid,
        y_center,
        y_center + density_scaled,
        color=color,
        alpha=0.40,
        linewidth=0,
    )
    ax.plot(x_grid, y_center + density_scaled, color=color, linewidth=0.8, alpha=0.7)

    # Lower: point-interval
    ci95_lo, ci95_hi = np.percentile(samples, [2.5, 97.5])
    ci80_lo, ci80_hi = np.percentile(samples, [10, 90])
    mean_val = np.mean(samples)

    offset = -0.06
    ax.plot(
        [ci95_lo, ci95_hi],
        [y_center + offset] * 2,
        color=color,
        linewidth=1.2,
        solid_capstyle="round",
    )
    ax.plot(
        [ci80_lo, ci80_hi],
        [y_center + offset] * 2,
        color=color,
        linewidth=3.0,
        solid_capstyle="round",
    )
    ax.plot(
        mean_val,
        y_center + offset,
        "o",
        color="white",
        markeredgecolor=color,
        markeredgewidth=1.5,
        markersize=6,
        zorder=5,
    )


# Standalone half-eye figure (condition-agnostic)


def make_halfeye_figure(
    samples_path,
    summary_path,
    output_path,
    outcome,
    y_label="Level",
    x_label="Simple slope",
    title_prefix="",
    error_label="Directional Error",
):
    """
    Parameters
    ----------
    outcome : 'error' | 'confidence'
    y_label, x_label : axis labels (x_label can contain LaTeX)
    title_prefix : str, prepended to title (e.g. 'Egress Subcondition: ')
    error_label : str, label for error outcome (e.g. 'Directional Error' or 'Absolute Error')
    """
    npz = np.load(samples_path)
    simple_slopes = {int(k.replace("level_", "")): npz[k] for k in npz.files}
    summary = pd.read_csv(summary_path)

    n_levels = len(simple_slopes)

    # Read level labels from summary CSV
    level_labels = {}
    for _, row in summary.iterrows():
        level_labels[int(row["level_idx"])] = str(row["level_label"])

    fig, ax = plt.subplots(figsize=(7, max(3.8, n_levels * 1.1)))

    for level_idx in sorted(simple_slopes.keys()):
        samples = simple_slopes[level_idx]

        # Purple if credible (P>95%), grey otherwise
        row = summary[summary["level_idx"] == level_idx].iloc[0]
        prob = row["prob_positive"]
        credible = prob > CRED_THRESHOLD or row["prob_negative"] > CRED_THRESHOLD
        color = CLR_CREDIBLE if credible else CLR_NEUTRAL

        _draw_half_eye(ax, samples, y_center=level_idx, color=color)

        # P(>0) annotation
        prob_txt = f"P(>0) = {prob * 100:.1f}%"
        if credible:
            prob_txt += "  *"

        ci_hi = np.percentile(samples, 99.5)
        ax.text(
            ci_hi + (ci_hi - np.percentile(samples, 0.5)) * 0.08,
            level_idx,
            prob_txt,
            va="center",
            fontsize=9,
            color=color,
            fontweight="bold" if credible else "normal",
        )

    # Reference line at zero
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.6, linewidth=1.5)

    # Axes
    ax.set_yticks(range(n_levels))
    ax.set_yticklabels(
        [level_labels.get(i, str(i)) for i in range(n_levels)], fontsize=11
    )
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_xlabel(x_label, fontsize=10, color="#333333")
    ax.tick_params(axis="x", colors="#333333")

    # Title (two-colour): e.g. "Egress Subcondition: Scale-total decomposition on Directional Error"
    if outcome == "error":
        title_color, bold_word = CLR_ERROR, error_label
    else:
        title_color, bold_word = CLR_CONF, "Confidence"

    prefix_text = f"{title_prefix}Scale-total decomposition on "
    fig.text(
        0.50,
        0.98,
        prefix_text,
        fontsize=13,
        ha="right",
        va="top",
        color="black",
        transform=fig.transFigure,
    )
    fig.text(
        0.50,
        0.98,
        bold_word,
        fontsize=13,
        ha="left",
        va="top",
        color=title_color,
        fontweight="bold",
        transform=fig.transFigure,
    )

    ax.grid(axis="x", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    svg_path = output_path.with_suffix(".svg")
    old_fonttype = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.rcParams["svg.fonttype"] = old_fonttype

    plt.close(fig)
    print(f"  saved -> {output_path.relative_to(PROJECT_ROOT)}")
    print(f"  saved -> {svg_path.relative_to(PROJECT_ROOT)}")


# Combined half-eye figure (error + confidence side-by-side)


def make_combined_halfeye_figure(
    err_samples_path,
    err_summary_path,
    conf_samples_path,
    conf_summary_path,
    output_path,
    y_label="Level",
    x_label=r"Simple slope ($\beta_{S} + \beta_{S \times level[j]}$)",
    title_prefix="",
    error_label="Directional Error",
):
    """Create a 2-panel figure with error (left) and confidence (right) half-eyes."""
    err_npz = np.load(err_samples_path)
    err_slopes = {int(k.replace("level_", "")): err_npz[k] for k in err_npz.files}
    err_summary = pd.read_csv(err_summary_path)

    conf_npz = np.load(conf_samples_path)
    conf_slopes = {int(k.replace("level_", "")): conf_npz[k] for k in conf_npz.files}
    conf_summary = pd.read_csv(conf_summary_path)

    n_levels = len(err_slopes)

    # Read level labels from error summary CSV
    level_labels = {}
    for _, row in err_summary.iterrows():
        level_labels[int(row["level_idx"])] = str(row["level_label"])

    fig, (ax_err, ax_conf) = plt.subplots(
        1, 2, sharey=True, figsize=(12, max(3.8, n_levels * 1.1))
    )

    for level_idx in sorted(err_slopes.keys()):
        # --- Error panel ---
        e_samples = err_slopes[level_idx]
        e_row = err_summary[err_summary["level_idx"] == level_idx].iloc[0]
        e_prob = e_row["prob_positive"]
        e_credible = e_prob > CRED_THRESHOLD or e_row["prob_negative"] > CRED_THRESHOLD
        e_color = CLR_CREDIBLE if e_credible else CLR_NEUTRAL

        _draw_half_eye(ax_err, e_samples, y_center=level_idx, color=e_color)

        e_txt = f"P(>0) = {e_prob * 100:.1f}%"
        if e_credible:
            e_txt += "  *"
        ci_hi = np.percentile(e_samples, 99.5)
        ax_err.text(
            ci_hi + (ci_hi - np.percentile(e_samples, 0.5)) * 0.08,
            level_idx,
            e_txt,
            va="center",
            fontsize=9,
            color=e_color,
            fontweight="bold" if e_credible else "normal",
        )

        # --- Confidence panel ---
        c_samples = conf_slopes[level_idx]
        c_row = conf_summary[conf_summary["level_idx"] == level_idx].iloc[0]
        c_prob = c_row["prob_positive"]
        c_credible = c_prob > CRED_THRESHOLD or c_row["prob_negative"] > CRED_THRESHOLD
        c_color = CLR_CREDIBLE if c_credible else CLR_NEUTRAL

        _draw_half_eye(ax_conf, c_samples, y_center=level_idx, color=c_color)

        c_txt = f"P(>0) = {c_prob * 100:.1f}%"
        if c_credible:
            c_txt += "  *"
        ci_hi_c = np.percentile(c_samples, 99.5)
        ax_conf.text(
            ci_hi_c + (ci_hi_c - np.percentile(c_samples, 0.5)) * 0.08,
            level_idx,
            c_txt,
            va="center",
            fontsize=9,
            color=c_color,
            fontweight="bold" if c_credible else "normal",
        )

    # Reference lines at zero
    for ax in (ax_err, ax_conf):
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.6, linewidth=1.5)
        ax.grid(axis="x", alpha=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Y-axis (shared — labels on left panel only)
    ax_err.set_yticks(range(n_levels))
    ax_err.set_yticklabels(
        [level_labels.get(i, str(i)) for i in range(n_levels)], fontsize=11
    )
    ax_err.set_ylabel(y_label, fontsize=11)
    ax_conf.tick_params(labelleft=False)

    # X-axis labels
    ax_err.set_xlabel(x_label, fontsize=10, color="#333333")
    ax_conf.set_xlabel(x_label, fontsize=10, color="#333333")
    ax_err.tick_params(axis="x", colors="#333333")
    ax_conf.tick_params(axis="x", colors="#333333")

    # Panel titles (coloured)
    ax_err.set_title(error_label, fontsize=13, fontweight="bold", color=CLR_ERROR)
    ax_conf.set_title("Confidence", fontsize=13, fontweight="bold", color=CLR_CONF)

    # Suptitle
    fig.suptitle(
        f"{title_prefix}Scale-total decomposition: simple slopes by level",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    svg_path = output_path.with_suffix(".svg")
    old_fonttype = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.rcParams["svg.fonttype"] = old_fonttype

    plt.close(fig)
    print(f"  saved -> {output_path.relative_to(PROJECT_ROOT)}")
    print(f"  saved -> {svg_path.relative_to(PROJECT_ROOT)}")


# Formula SVG (egress_magnitude specific)


def make_formula_svg(output_path, error_summary, conf_summary):
    """Render the Bayesian GLMM formula with editable SVG text."""
    old_fonttype = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "none"

    fig, ax = plt.subplots(figsize=(12, 9.2))
    ax.set_axis_off()

    base_fs = 16

    def _txt(x, y, text, color="black", **kw):
        defaults = dict(
            fontsize=base_fs,
            family="serif",
            ha="left",
            va="center",
            transform=ax.transAxes,
        )
        defaults.update(kw)
        ax.text(x, y, text, color=color, **defaults)

    def _heading(x, y, text):
        _txt(
            x,
            y,
            text,
            color="#333333",
            fontsize=11,
            fontweight="bold",
            family="sans-serif",
        )

    SUB_DY = -0.008
    SUB_FS = 10

    def _sub(x, y, text, color="black", **kw):
        _txt(x, y + SUB_DY, text, color, fontsize=SUB_FS, va="top", **kw)

    # ---- MODEL ----
    _heading(0.02, 0.95, "MODEL")

    y1 = 0.88
    x = 0.02
    _txt(x, y1, "y")
    _sub(x + 0.013, y1, "ij")
    x += 0.040
    _txt(x, y1, "~  Normal(")
    x += 0.140
    _txt(x, y1, "\u03bc")
    _sub(x + 0.017, y1, "ij")
    x += 0.042
    _txt(x, y1, ",")
    x += 0.012
    _txt(x, y1, "\u03c3")
    _sub(x + 0.015, y1, "j")
    x += 0.032
    _txt(x, y1, ")")

    y2 = 0.79
    x = 0.02
    _txt(x, y2, "\u03bc")
    _sub(x + 0.017, y2, "ij")
    x += 0.042
    _txt(x, y2, "=")
    x += 0.022
    _txt(x, y2, "\u03b2")
    _sub(x + 0.015, y2, "0")
    x += 0.035
    _txt(x, y2, "+")
    x += 0.022

    _txt(x, y2, "(")
    x += 0.012
    _txt(x, y2, "\u03b2")
    _sub(x + 0.015, y2, "S")
    x += 0.040
    _txt(x, y2, "\u00b7")
    x += 0.015
    _txt(x, y2, "S")
    _sub(x + 0.030, y2, "z")
    x += 0.040
    _txt(x, y2, ")")
    x += 0.018
    _txt(x, y2, "+")
    x += 0.022

    _txt(x, y2, "\u03b2")
    _sub(x + 0.015, y2, "level[j]")
    x += 0.080
    _txt(x, y2, "+")
    x += 0.022

    _txt(x, y2, "(")
    x += 0.012
    _txt(x, y2, "\u03b2")
    _sub(x + 0.015, y2, "S\u00d7level[j]")
    x += 0.120
    _txt(x, y2, "\u00b7")
    x += 0.015
    _txt(x, y2, "S")
    _sub(x + 0.030, y2, "z")
    x += 0.040
    _txt(x, y2, ")")
    x += 0.018
    _txt(x, y2, "+")
    x += 0.022
    _txt(x, y2, "u")
    _sub(x + 0.013, y2, "i")

    # ---- PLOTTED ----
    _heading(0.02, 0.69, "PLOTTED (half-eye distributions)")

    yp = 0.62
    _txt(0.02, yp, "Simple slope at level j  =  ", fontsize=13, color="#444444")
    x = 0.32
    _txt(x, yp, "\u03b2", fontsize=15)
    _sub(x + 0.018, yp, "S")
    x += 0.050
    _txt(x, yp, "+", fontsize=15)
    x += 0.025
    _txt(x, yp, "\u03b2", fontsize=15)
    _sub(x + 0.018, yp, "S\u00d7level[j]")

    _txt(
        0.02,
        yp - 0.06,
        "Each distribution = total scale-total effect on outcome at one level",
        fontsize=10,
        color="#777777",
    )

    # ---- OUTCOMES ----
    _heading(0.02, 0.49, "OUTCOMES")

    yo = 0.43
    _txt(0.02, yo, "y", CLR_ERROR, fontsize=14, style="italic")
    _txt(
        0.045,
        yo,
        "= directional error  (response \u2212 physics endpoint; norm. screen units)",
        fontsize=10,
        color="#555555",
    )

    _txt(0.02, yo - 0.05, "y", CLR_CONF, fontsize=14, style="italic")
    _txt(
        0.045,
        yo - 0.05,
        "= confidence  (within-participant normalised; 0\u20131 scale)",
        fontsize=10,
        color="#555555",
    )

    # ---- POSTERIOR SUMMARY ----
    _heading(
        0.02, 0.30, "POSTERIOR SUMMARY  (simple slope = change in y per 1 SD of scale total)"
    )

    yt = 0.24
    header_fs = 10
    _txt(0.02, yt, "Level", fontsize=header_fs, fontweight="bold", color="#444444")
    _txt(
        0.12,
        yt,
        "Directional Error",
        fontsize=header_fs,
        fontweight="bold",
        color=CLR_ERROR,
    )
    _txt(0.58, yt, "Confidence", fontsize=header_fs, fontweight="bold", color=CLR_CONF)

    yt -= 0.04
    sub_fs = 9
    for x_off in (0.12, 0.58):
        _txt(x_off, yt, "Mean [95% CI]", fontsize=sub_fs, color="#888888")
        _txt(x_off + 0.28, yt, "P(>0)", fontsize=sub_fs, color="#888888")

    row_fs = 10
    n_rows = len(error_summary)
    for i in range(n_rows):
        yr = yt - 0.05 - i * 0.055

        er = error_summary[error_summary["level_idx"] == i].iloc[0]
        label = str(er.get("level_label", str(i)))
        _txt(0.02, yr, label, fontsize=row_fs + 1, fontweight="bold", color="#333333")

        e_cred = "*" if er["prob_positive"] > 0.95 or er["prob_negative"] > 0.95 else ""
        _txt(
            0.12,
            yr,
            f"{er['mean']:+.4f}  [{er['ci_2.5']:+.4f}, {er['ci_97.5']:+.4f}]",
            fontsize=row_fs,
            color="#333333",
            family="monospace",
        )
        _txt(
            0.12 + 0.28,
            yr,
            f"{er['prob_positive'] * 100:.1f}% {e_cred}",
            fontsize=row_fs,
            fontweight="bold" if e_cred else "normal",
            color=CLR_ERROR if e_cred else "#666666",
        )

        cr = conf_summary[conf_summary["level_idx"] == i].iloc[0]
        c_cred = "*" if cr["prob_positive"] > 0.95 or cr["prob_negative"] > 0.95 else ""
        _txt(
            0.58,
            yr,
            f"{cr['mean']:+.4f}  [{cr['ci_2.5']:+.4f}, {cr['ci_97.5']:+.4f}]",
            fontsize=row_fs,
            color="#333333",
            family="monospace",
        )
        _txt(
            0.58 + 0.28,
            yr,
            f"{cr['prob_positive'] * 100:.1f}% {c_cred}",
            fontsize=row_fs,
            fontweight="bold" if c_cred else "normal",
            color=CLR_CONF if c_cred else "#666666",
        )

    _txt(
        0.02,
        0.02,
        "* = credible (P > 95%);  values = posterior mean and 95% credible interval",
        fontsize=8.5,
        color="#aaaaaa",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="svg", bbox_inches="tight", pad_inches=0.3)

    png_path = output_path.with_suffix(".png")
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)

    plt.rcParams["svg.fonttype"] = old_fonttype

    print(f"  saved -> {output_path.relative_to(PROJECT_ROOT)}")
    print(f"  saved -> {png_path.relative_to(PROJECT_ROOT)}")


# Generate half-eyes for a condition


def generate_condition(cond_name, suffix="", combined=False, hq_variant="HQ_composite"):
    """Generate error + confidence half-eye plots for a condition.

    Parameters
    ----------
    cond_name : str
        Condition name (e.g. 'egress_magnitude', 'temporal')
    suffix : str
        File suffix (e.g. '_with_control') appended to data filenames and output figures
    combined : bool
        If True, produce a single 2-panel figure (error | confidence) instead of
        separate plots.
    hq_variant : str
        HQ predictor column. When non-default, reads inputs from BAYESIAN_DIR/hq_variant/
        and writes outputs to fig_dir/hq_variant/.
    """
    reg = CONDITION_REGISTRY.get(cond_name)
    if reg is None:
        print(
            f"  Unknown condition: {cond_name}. Available: {list(CONDITION_REGISTRY.keys())}"
        )
        return

    # Variant-aware directories
    bayesian_dir = (
        BAYESIAN_DIR / hq_variant if hq_variant != "HQ_composite" else BAYESIAN_DIR
    )
    fig_dir = (
        reg["fig_dir"] / hq_variant if hq_variant != "HQ_composite" else reg["fig_dir"]
    )
    title_prefix = reg.get("title_prefix", "")
    error_label = reg.get("error_label", "Directional Error")

    err_samples = bayesian_dir / f"bayesian_posterior_samples_{cond_name}{suffix}.npz"
    err_summary = bayesian_dir / f"bayesian_simple_slopes_{cond_name}{suffix}.csv"
    conf_samples = (
        bayesian_dir / f"bayesian_confidence_posterior_samples_{cond_name}{suffix}.npz"
    )
    conf_summary = (
        bayesian_dir / f"bayesian_confidence_simple_slopes_{cond_name}{suffix}.csv"
    )

    if combined:
        if err_samples.exists() and conf_samples.exists():
            make_combined_halfeye_figure(
                err_samples_path=err_samples,
                err_summary_path=err_summary,
                conf_samples_path=conf_samples,
                conf_summary_path=conf_summary,
                output_path=fig_dir / f"halfeye_combined_{cond_name}{suffix}.png",
                y_label=reg["y_label"],
                x_label=reg["x_label"],
                title_prefix=title_prefix,
                error_label=error_label,
            )
        else:
            missing = []
            if not err_samples.exists():
                missing.append(f"error ({err_samples.name})")
            if not conf_samples.exists():
                missing.append(f"confidence ({conf_samples.name})")
            print(
                f"  SKIP combined: {', '.join(missing)} not found "
                f"(run S06_01 --{cond_name.replace('_', '-')} first)"
            )
        return

    # --- Separate plots (original behaviour) ---
    if err_samples.exists():
        make_halfeye_figure(
            samples_path=err_samples,
            summary_path=err_summary,
            output_path=fig_dir / f"halfeye_error_{cond_name}{suffix}.png",
            outcome="error",
            y_label=reg["y_label"],
            x_label=reg["x_label"],
            title_prefix=title_prefix,
            error_label=error_label,
        )
    else:
        print(
            f"  SKIP error: {err_samples.name} not found (run S06_01 --{cond_name.replace('_', '-')} first)"
        )

    if conf_samples.exists():
        make_halfeye_figure(
            samples_path=conf_samples,
            summary_path=conf_summary,
            output_path=fig_dir / f"halfeye_confidence_{cond_name}{suffix}.png",
            title_prefix=title_prefix,
            error_label=error_label,
            outcome="confidence",
            y_label=reg["y_label"],
            x_label=reg["x_label"],
        )
    else:
        print(
            f"  SKIP confidence: {conf_samples.name} not found (run S06_01 --{cond_name.replace('_', '-')} first)"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Bayesian half-eye plots & formula SVG"
    )
    parser.add_argument(
        "--condition",
        nargs="*",
        default=["egress_magnitude"],
        help="Condition(s) to plot (default: egress_magnitude). "
        f"Available: {list(CONDITION_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--all", action="store_true", help="Generate for all registered conditions"
    )
    parser.add_argument(
        "--formula",
        action="store_true",
        help="Also generate the formula SVG (egress_magnitude only)",
    )
    parser.add_argument(
        "--include-control",
        action="store_true",
        help="Read _with_control data files and save figures with _with_control suffix",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Generate combined 2-panel (error | confidence) figures instead of separate plots",
    )
    parser.add_argument(
        "--hq-variant",
        type=str,
        default="HQ_composite",
        choices=HQ_VARIANTS,
        help=(
            "HQ predictor column (default: HQ_composite). "
            "Reads input from {variant}/ subdirectory of BAYESIAN_DIR."
        ),
    )
    args = parser.parse_args()

    hq_variant = args.hq_variant
    conditions = list(CONDITION_REGISTRY.keys()) if args.all else args.condition
    suffix = "_with_control" if args.include_control else ""

    print("=== Bayesian half-eye & formula ===\n")
    if hq_variant != "HQ_composite":
        print(f"  HQ variant: {hq_variant}\n")
    if suffix:
        print(f"  Using suffix: {suffix}\n")
    if args.combined:
        print("  Mode: combined (error | confidence side-by-side)\n")

    for cond in conditions:
        print(f"--- {cond} ---")
        generate_condition(cond, suffix=suffix, combined=args.combined, hq_variant=hq_variant)

    # Variant-aware bayesian_dir for formula SVG
    bayesian_dir = (
        BAYESIAN_DIR / hq_variant if hq_variant != "HQ_composite" else BAYESIAN_DIR
    )

    if args.formula or ("egress_magnitude" in conditions and not suffix):
        err_csv = bayesian_dir / "bayesian_simple_slopes_egress_magnitude.csv"
        conf_csv = (
            bayesian_dir / "bayesian_confidence_simple_slopes_egress_magnitude.csv"
        )
        if err_csv.exists() and conf_csv.exists():
            make_formula_svg(
                output_path=FORMULA_DIR / "bayesian_glmm_formula.svg",
                error_summary=pd.read_csv(err_csv),
                conf_summary=pd.read_csv(conf_csv),
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
