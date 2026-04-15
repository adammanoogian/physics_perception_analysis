#!/usr/bin/env python3
r"""S10_02 - Scale-Total Decomposition Diagram.

Static matplotlib figure showing how the 12 psychometric subscales decompose
into the scale-total decomposition variants used across the analysis pipeline.

Output:
    figures/v5/hq_decomposition_diagram.png
    figures/v5/hq_decomposition_diagram.svg

Usage::

    python scripts/pipeline/S10_02_hq_decomposition_diagram.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from _paths import PROJECT_ROOT

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
FIG_DIR = PROJECT_ROOT / "figures" / "v5"

# ---------------------------------------------------------------------------
# Color palette — matches VARIANT_COLORS in S06_08
# ---------------------------------------------------------------------------
CLR_COMPOSITE = "#333333"       # HQ_composite
CLR_PDI_CAPS = "#1f77b4"        # pdi_caps_composite
CLR_SPQ = "#ff7f0e"             # spq_total
CLR_PDI = "#2ca02c"             # pdi_total
CLR_PERCEPT = "#d62728"         # perceptual_composite
CLR_SPQ_DIS = "#9467bd"         # spq_disorganized
CLR_CAPS = "#e377c2"            # caps_total

# Subscale instrument tints (lighter than the full variant colors)
CLR_PDI_TINT = "#d0e4f7"        # PDI group boxes
CLR_CAPS_TINT = "#d5f0d5"       # CAPS group boxes
CLR_SPQ_TINT = "#fde8cc"        # SPQ group boxes

CLR_BG = "white"


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    fontsize: float,
    bold: bool = False,
    text_color: str = "black",
    alpha: float = 1.0,
) -> None:
    """Draw a rounded rectangle with centered text.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    cx, cy : float
        Center coordinates.
    w, h : float
        Width and height.
    text : str
        Label text.
    facecolor : str
        Box fill color.
    edgecolor : str
        Box border color.
    fontsize : float
        Label font size.
    bold : bool
        Whether to use bold font weight.
    text_color : str
        Text color.
    alpha : float
        Box alpha.
    """
    fancy = mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.2,
        alpha=alpha,
        zorder=2,
    )
    ax.add_patch(fancy)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        zorder=3,
        wrap=False,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#888888",
    lw: float = 1.5,
) -> None:
    """Draw an arrow from (x0,y0) to (x1,y1).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x0, y0 : float
        Start point.
    x1, y1 : float
        End point.
    color : str
        Arrow color.
    lw : float
        Line width.
    """
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=10,
        ),
        zorder=1,
    )


# ---------------------------------------------------------------------------
# Main diagram
# ---------------------------------------------------------------------------


def make_diagram(output_dir) -> None:
    """Render the scale-total decomposition diagram and save PNG + SVG.

    Parameters
    ----------
    output_dir : pathlib.Path
        Directory to write output files.
    """
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0.8, 6.8)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(CLR_BG)

    # -------------------------------------------------------------------
    # Layout constants
    # -------------------------------------------------------------------
    Y_SUBSCALE = 5.5       # row 0: 12 individual subscales
    Y_COMPOSITE = 3.8      # row 1: HQ_composite
    Y_FORK = 2.0           # row 2: PDI Total, CAPS Total, SPQ Total

    BOX_H = 0.45           # box height for subscales
    VAR_H = 0.52           # box height for variant boxes
    SMALL_W = 0.85         # subscale box width
    MED_W = 2.0            # medium variant width

    # -------------------------------------------------------------------
    # Subscale positions — three groups of 4
    # -------------------------------------------------------------------
    pdi_xs = [1.2, 2.2, 3.2, 4.2]
    caps_xs = [5.4, 6.4, 7.4, 8.4]
    spq_xs = [9.6, 10.6, 11.6, 12.6]

    pdi_labels = ["PDI\nEndors.", "PDI\nDistress", "PDI\nPreocc.", "PDI\nConvict."]
    caps_labels = ["CAPS\nEndors.", "CAPS\nDistress", "CAPS\nIntensity", "CAPS\nFreq."]
    spq_labels = ["SPQ\nParanoid", "SPQ\nNegative", "SPQ\nDisorg.", "SPQ\nCogPerc."]

    # Draw subscale boxes
    for x, lbl in zip(pdi_xs, pdi_labels):
        _box(ax, x, Y_SUBSCALE, SMALL_W, BOX_H, lbl,
             CLR_PDI_TINT, CLR_PDI, 7.5)

    for x, lbl in zip(caps_xs, caps_labels):
        _box(ax, x, Y_SUBSCALE, SMALL_W, BOX_H, lbl,
             CLR_CAPS_TINT, CLR_CAPS, 7.5)

    for x, lbl in zip(spq_xs, spq_labels):
        _box(ax, x, Y_SUBSCALE, SMALL_W, BOX_H, lbl,
             CLR_SPQ_TINT, CLR_SPQ, 7.5)

    # Group bracket labels
    ax.text(
        (pdi_xs[0] + pdi_xs[-1]) / 2, Y_SUBSCALE + 0.4, "PDI (4 subscales)",
        ha="center", va="bottom", fontsize=9, fontweight="bold", color=CLR_PDI,
    )
    ax.text(
        (caps_xs[0] + caps_xs[-1]) / 2, Y_SUBSCALE + 0.4, "CAPS (4 subscales)",
        ha="center", va="bottom", fontsize=9, fontweight="bold", color=CLR_CAPS,
    )
    ax.text(
        (spq_xs[0] + spq_xs[-1]) / 2, Y_SUBSCALE + 0.4, "SPQ (4 subscales)",
        ha="center", va="bottom", fontsize=9, fontweight="bold", color=CLR_SPQ,
    )

    # -------------------------------------------------------------------
    # Row 1: Composite (all 12)
    # -------------------------------------------------------------------
    all_xs = pdi_xs + caps_xs + spq_xs
    hq_cx = sum(all_xs) / len(all_xs)
    hq_w = 4.0
    _box(ax, hq_cx, Y_COMPOSITE, hq_w, VAR_H,
         "Composite\n(all 12 subscales)",
         facecolor="#e8e8e8", edgecolor=CLR_COMPOSITE,
         fontsize=10, bold=True, text_color=CLR_COMPOSITE)

    # Arrows from each subscale group midpoint down to composite
    for group_xs in (pdi_xs, caps_xs, spq_xs):
        gx = sum(group_xs) / len(group_xs)
        _arrow(ax, gx, Y_SUBSCALE - BOX_H / 2 - 0.02,
               hq_cx, Y_COMPOSITE + VAR_H / 2 + 0.02,
               color="#aaaaaa", lw=1.2)

    # -------------------------------------------------------------------
    # Row 2: Standalone scale totals — PDI, CAPS, SPQ
    # -------------------------------------------------------------------
    pdi_cx = sum(pdi_xs) / len(pdi_xs)
    caps_cx = sum(caps_xs) / len(caps_xs)
    spq_cx = sum(spq_xs) / len(spq_xs)

    _box(ax, pdi_cx, Y_FORK, MED_W, VAR_H,
         "PDI Total\n(4 subscales)",
         facecolor="#c9eac9", edgecolor=CLR_PDI,
         fontsize=9.5, bold=True, text_color=CLR_PDI)

    _box(ax, caps_cx, Y_FORK, MED_W, VAR_H,
         "CAPS Total\n(4 subscales)",
         facecolor="#f5d5e8", edgecolor=CLR_CAPS,
         fontsize=9.5, bold=True, text_color=CLR_CAPS)

    _box(ax, spq_cx, Y_FORK, MED_W, VAR_H,
         "SPQ Total\n(4 subscales)",
         facecolor="#ffe5cc", edgecolor=CLR_SPQ,
         fontsize=9.5, bold=True, text_color=CLR_SPQ)

    # Arrows from composite to each standalone total
    _arrow(ax, hq_cx - hq_w * 0.3, Y_COMPOSITE - VAR_H / 2 - 0.02,
           pdi_cx, Y_FORK + VAR_H / 2 + 0.02, color="#aaaaaa", lw=1.2)
    _arrow(ax, hq_cx, Y_COMPOSITE - VAR_H / 2 - 0.02,
           caps_cx, Y_FORK + VAR_H / 2 + 0.02, color="#aaaaaa", lw=1.2)
    _arrow(ax, hq_cx + hq_w * 0.3, Y_COMPOSITE - VAR_H / 2 - 0.02,
           spq_cx, Y_FORK + VAR_H / 2 + 0.02, color="#aaaaaa", lw=1.2)

    # Decomposition label
    ax.text(
        hq_cx, (Y_COMPOSITE + Y_FORK) / 2 + 0.1,
        "Scale-level decomposition",
        ha="center", va="center", fontsize=9, style="italic", color="#555555",
    )

    # -------------------------------------------------------------------
    # Legend — variant colors
    # -------------------------------------------------------------------
    legend_patches = [
        mpatches.Patch(facecolor="#e8e8e8", edgecolor=CLR_COMPOSITE,
                       label="Composite (all 12)"),
        mpatches.Patch(facecolor="#c9eac9", edgecolor=CLR_PDI,
                       label="PDI Total (4 subscales)"),
        mpatches.Patch(facecolor="#f5d5e8", edgecolor=CLR_CAPS,
                       label="CAPS Total (4 subscales)"),
        mpatches.Patch(facecolor="#ffe5cc", edgecolor=CLR_SPQ,
                       label="SPQ Total (4 subscales)"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower left",
        fontsize=8,
        title="Scale total",
        title_fontsize=8.5,
        framealpha=0.9,
        ncol=2,
    )

    # -------------------------------------------------------------------
    # Title
    # -------------------------------------------------------------------
    fig.text(
        0.5, 0.97,
        "Scale-total decomposition: subscale to scale-total mapping",
        ha="center", va="top",
        fontsize=14, fontweight="bold", color="#222222",
        transform=fig.transFigure,
    )

    # -------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "hq_decomposition_diagram.png"
    svg_path = output_dir / "hq_decomposition_diagram.svg"

    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=CLR_BG)
    print(f"  saved -> {png_path.relative_to(PROJECT_ROOT)}")

    old_ft = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=CLR_BG)
    plt.rcParams["svg.fonttype"] = old_ft
    print(f"  saved -> {svg_path.relative_to(PROJECT_ROOT)}")

    plt.close(fig)


def main() -> None:
    """Entry point for S10_02 scale-total decomposition diagram."""
    print("=== S10_02: Scale-Total Decomposition Diagram ===\n")
    make_diagram(FIG_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
