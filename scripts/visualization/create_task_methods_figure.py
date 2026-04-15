"""
Create Task Methods Figure (7-Panel)

Assembles 7 screenshots of the experimental task into a publication-ready figure.

Panels:
    A: Trial start - Red ball at bottom, blue ball in middle, green catch zone
    B: Pre-collision - Red ball approaching blue ball
    C: Collision - Balls touching at collision point
    D: Post-collision - Balls separated, blue moving toward catch zone
    E: Occlusion - Balls hidden, only catch zone visible
    F: Prediction - Cursor in catch zone (prediction phase)
    G: Confidence - 5-point confidence rating scale

Output:
    figures/v5/methods/task_methods_figure.png (300 dpi)
    figures/v5/methods/task_methods_figure.svg
    figures/v5/methods/task_methods_figure.pdf
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Panel definitions: (filename, label, caption)
PANELS = [
    ("01_trial_start.png", "A", "Trial start"),
    ("02_midpoint_to_collision.png", "B", "Pre-collision"),
    ("03_collision.png", "C", "Collision"),
    ("04_post_collision.png", "D", "Post-collision"),
    ("05_occlusion.png", "E", "Occlusion"),
    ("06_frame_prediction.png", "F", "Prediction"),
    ("07_confidence_interval.png", "G", "Confidence"),
]

# Paths
INPUT_DIR = "figures/project-images"
OUTPUT_DIR = "figures/v5/methods"


def load_and_crop_images(input_dir, panels):
    """Load images and optionally crop to consistent aspect ratio."""
    images = []
    for filename, label, caption in panels:
        filepath = os.path.join(input_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Screenshot not found: {filepath}")

        img = Image.open(filepath)
        images.append((img, label, caption))
        print(f"Loaded {filename}: {img.size[0]}x{img.size[1]}")

    return images


def create_figure(images, output_dir, figsize=(21, 4.5)):
    """
    Create the 7-panel figure.

    Args:
        images: List of (PIL.Image, label, caption) tuples
        output_dir: Directory to save outputs
        figsize: Figure size in inches (width, height)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Create figure with subplots
    fig, axes = plt.subplots(1, 7, figsize=figsize)

    # Style settings
    label_fontsize = 14
    caption_fontsize = 10

    for ax, (img, label, caption) in zip(axes, images):
        # Display image
        ax.imshow(img)

        # Add panel label (top-left, outside image)
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            verticalalignment="bottom",
            horizontalalignment="right",
        )

        # Add caption below
        ax.set_xlabel(caption, fontsize=caption_fontsize, labelpad=5)

        # Remove axis ticks and spines
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Add timeline arrow below panels A-F
    # Arrow goes from left edge of panel A to right edge of panel F
    arrow_y = -0.18  # Below the captions

    # Get the positions of first and second-to-last axes
    ax_first = axes[0]
    ax_last_task = axes[5]  # Panel F (prediction)

    # Create arrow annotation
    fig.text(
        0.07, 0.02, "Time →", fontsize=10, fontstyle="italic", transform=fig.transFigure
    )

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12, wspace=0.08)

    # Save outputs
    png_path = os.path.join(output_dir, "task_methods_figure.png")
    svg_path = os.path.join(output_dir, "task_methods_figure.svg")
    pdf_path = os.path.join(output_dir, "task_methods_figure.pdf")

    # Save PNG at 300 dpi
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png_path}")

    # Save SVG
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {svg_path}")

    # Save PDF
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {pdf_path}")

    plt.close(fig)

    return png_path, svg_path, pdf_path


def create_two_row_figure(images, output_dir, figsize=(14, 7)):
    """
    Alternative: Create figure with 2 rows (4 top, 3 bottom).

    This layout may work better for journal column widths.
    """
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=figsize)

    # Create grid: 2 rows, 4 columns
    # Top row: panels A-D
    # Bottom row: panels E-G (centered)

    label_fontsize = 14
    caption_fontsize = 10

    # Top row (4 panels)
    for i, (img, label, caption) in enumerate(images[:4]):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(img)
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            verticalalignment="bottom",
            horizontalalignment="right",
        )
        ax.set_xlabel(caption, fontsize=caption_fontsize, labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Bottom row (3 panels, centered)
    # Use positions 6, 7, 8 to center panels E, F, G
    bottom_positions = [5, 6, 7]  # 0-indexed: positions 5, 6, 7 in a 2x4 grid
    for i, (img, label, caption) in enumerate(images[4:]):
        ax = fig.add_subplot(2, 4, bottom_positions[i] + 1)
        ax.imshow(img)
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            verticalalignment="bottom",
            horizontalalignment="right",
        )
        ax.set_xlabel(caption, fontsize=caption_fontsize, labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Remove the empty subplot (position 8 in 2x4)
    ax_empty = fig.add_subplot(2, 4, 8)
    ax_empty.axis("off")

    plt.tight_layout()

    # Save with _2row suffix
    png_path = os.path.join(output_dir, "task_methods_figure_2row.png")
    svg_path = os.path.join(output_dir, "task_methods_figure_2row.svg")
    pdf_path = os.path.join(output_dir, "task_methods_figure_2row.pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png_path}")

    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {svg_path}")

    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {pdf_path}")

    plt.close(fig)


def create_two_row_with_arrows(images, output_dir, figsize=(16, 8)):
    """
    Two-row layout with arrows between panels showing task flow.

    Layout:
        A → B → C → D
                    ↓
        E → F → G

    Arrows indicate temporal progression through the trial.
    """
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=figsize)

    label_fontsize = 14
    caption_fontsize = 10
    arrow_color = "#333333"
    arrow_width = 2.5

    # Store axes for arrow positioning
    axes_top = []
    axes_bottom = []

    # Top row (4 panels: A-D)
    for i, (img, label, caption) in enumerate(images[:4]):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(img)
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            verticalalignment="bottom",
            horizontalalignment="right",
        )
        ax.set_xlabel(caption, fontsize=caption_fontsize, labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        axes_top.append(ax)

    # Bottom row (3 panels: E-G, positions 2-4 of row 2)
    bottom_positions = [1, 2, 3]  # Columns 2, 3, 4 (0-indexed: 1, 2, 3)
    for i, (img, label, caption) in enumerate(images[4:]):
        ax = fig.add_subplot(2, 4, 4 + bottom_positions[i] + 1)
        ax.imshow(img)
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            verticalalignment="bottom",
            horizontalalignment="right",
        )
        ax.set_xlabel(caption, fontsize=caption_fontsize, labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        axes_bottom.append(ax)

    # Hide unused subplot (bottom-left)
    ax_empty = fig.add_subplot(2, 4, 5)
    ax_empty.axis("off")

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.15, hspace=0.25)

    # Draw arrows after tight_layout to get correct positions
    fig.canvas.draw()

    # Helper to get axis center in figure coordinates
    def get_ax_bbox(ax):
        return ax.get_position()

    # Add horizontal arrows between top row panels (A→B→C→D)
    for i in range(3):
        bbox1 = get_ax_bbox(axes_top[i])
        bbox2 = get_ax_bbox(axes_top[i + 1])
        x_start = bbox1.x1 + 0.005
        x_end = bbox2.x0 - 0.005
        y_mid = (bbox1.y0 + bbox1.y1) / 2

        arrow = FancyArrowPatch(
            (x_start, y_mid),
            (x_end, y_mid),
            transform=fig.transFigure,
            arrowstyle="->,head_width=0.4,head_length=0.3",
            color=arrow_color,
            linewidth=arrow_width,
            mutation_scale=15,
        )
        fig.patches.append(arrow)

    # Add wrap-around arrow from D to E
    bbox_d = get_ax_bbox(axes_top[3])
    bbox_e = get_ax_bbox(axes_bottom[0])

    # Arrow goes from right side of D, curves down and left to top of E
    x_d_right = bbox_d.x1 + 0.01
    y_d_mid = (bbox_d.y0 + bbox_d.y1) / 2
    x_e_mid = (bbox_e.x0 + bbox_e.x1) / 2
    y_e_top = bbox_e.y1 + 0.02

    # Curved arrow that goes around the right side, not through panels
    arrow_down = FancyArrowPatch(
        (x_d_right, y_d_mid - 0.05),
        (x_e_mid, y_e_top),
        transform=fig.transFigure,
        arrowstyle="->,head_width=0.4,head_length=0.3",
        color=arrow_color,
        linewidth=arrow_width,
        connectionstyle="arc3,rad=-0.5",
        mutation_scale=15,
    )
    fig.patches.append(arrow_down)

    # Add horizontal arrows between bottom row panels (E→F→G)
    for i in range(2):
        bbox1 = get_ax_bbox(axes_bottom[i])
        bbox2 = get_ax_bbox(axes_bottom[i + 1])
        x_start = bbox1.x1 + 0.005
        x_end = bbox2.x0 - 0.005
        y_mid = (bbox1.y0 + bbox1.y1) / 2

        arrow = FancyArrowPatch(
            (x_start, y_mid),
            (x_end, y_mid),
            transform=fig.transFigure,
            arrowstyle="->,head_width=0.4,head_length=0.3",
            color=arrow_color,
            linewidth=arrow_width,
            mutation_scale=15,
        )
        fig.patches.append(arrow)

    # Save outputs
    png_path = os.path.join(output_dir, "task_methods_figure_2row_arrows.png")
    svg_path = os.path.join(output_dir, "task_methods_figure_2row_arrows.svg")
    pdf_path = os.path.join(output_dir, "task_methods_figure_2row_arrows.pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png_path}")

    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {svg_path}")

    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {pdf_path}")

    plt.close(fig)


def create_diagonal_arrow_figure(images, output_dir, figsize=(16, 10)):
    """
    Diagonal flow layout with arrows showing task progression.

    Layout (staggered):
        A → B
            ↘
              C → D
                  ↘
                    E → F → G

    Creates a diagonal flow from top-left to bottom-right.
    """
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=figsize)

    label_fontsize = 14
    caption_fontsize = 10
    arrow_color = "#333333"
    arrow_width = 2.5

    # Use GridSpec for more control
    from matplotlib.gridspec import GridSpec

    gs = GridSpec(3, 4, figure=fig, wspace=0.12, hspace=0.20)

    # Row 1: A, B (columns 0, 1)
    # Row 2: C, D (columns 1, 2)
    # Row 3: E, F, G (columns 1, 2, 3)

    positions = [
        (0, 0),  # A
        (0, 1),  # B
        (1, 1),  # C
        (1, 2),  # D
        (2, 1),  # E
        (2, 2),  # F
        (2, 3),  # G
    ]

    axes = []
    for (img, label, caption), (row, col) in zip(images, positions):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img)
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=label_fontsize,
            fontweight="bold",
            verticalalignment="bottom",
            horizontalalignment="right",
        )
        ax.set_xlabel(caption, fontsize=caption_fontsize, labelpad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        axes.append(ax)

    # Draw figure to get positions
    fig.canvas.draw()

    def get_ax_bbox(ax):
        return ax.get_position()

    # Arrow connections: A→B, B→C (diagonal), C→D, D→E (diagonal), E→F, F→G
    arrow_pairs = [
        (0, 1, "horizontal"),  # A → B
        (1, 2, "diagonal"),  # B → C (diagonal down-right)
        (2, 3, "horizontal"),  # C → D
        (3, 4, "diagonal"),  # D → E (diagonal down-left)
        (4, 5, "horizontal"),  # E → F
        (5, 6, "horizontal"),  # F → G
    ]

    for idx1, idx2, arrow_type in arrow_pairs:
        bbox1 = get_ax_bbox(axes[idx1])
        bbox2 = get_ax_bbox(axes[idx2])

        if arrow_type == "horizontal":
            x_start = bbox1.x1 + 0.008
            x_end = bbox2.x0 - 0.008
            y_mid = (bbox1.y0 + bbox1.y1) / 2

            arrow = FancyArrowPatch(
                (x_start, y_mid),
                (x_end, y_mid),
                transform=fig.transFigure,
                arrowstyle="->,head_width=0.4,head_length=0.3",
                color=arrow_color,
                linewidth=arrow_width,
                mutation_scale=15,
            )
        else:  # diagonal
            # From bottom-right of bbox1 to top-left of bbox2
            x_start = bbox1.x1 + 0.005
            y_start = bbox1.y0 - 0.02  # Below the caption
            x_end = bbox2.x0 + 0.02
            y_end = bbox2.y1 + 0.02  # Above the panel

            arrow = FancyArrowPatch(
                (x_start, y_start),
                (x_end, y_end),
                transform=fig.transFigure,
                arrowstyle="->,head_width=0.4,head_length=0.3",
                color=arrow_color,
                linewidth=arrow_width,
                connectionstyle="arc3,rad=0.3",
                mutation_scale=15,
            )

        fig.patches.append(arrow)

    # Save outputs
    png_path = os.path.join(output_dir, "task_methods_figure_diagonal.png")
    svg_path = os.path.join(output_dir, "task_methods_figure_diagonal.svg")
    pdf_path = os.path.join(output_dir, "task_methods_figure_diagonal.pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png_path}")

    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {svg_path}")

    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {pdf_path}")

    plt.close(fig)


def main():
    """Main entry point."""
    print("Creating Task Methods Figure")
    print("=" * 50)

    # Load images
    images = load_and_crop_images(INPUT_DIR, PANELS)

    # Create single-row figure (primary)
    print("\nCreating single-row layout...")
    create_figure(images, OUTPUT_DIR)

    # Create two-row figure (no arrows)
    print("\nCreating two-row layout...")
    create_two_row_figure(images, OUTPUT_DIR)

    # Create two-row figure with arrows
    print("\nCreating two-row layout with arrows...")
    create_two_row_with_arrows(images, OUTPUT_DIR)

    # Create diagonal arrow figure
    print("\nCreating diagonal arrow layout...")
    create_diagonal_arrow_figure(images, OUTPUT_DIR)

    print("\n" + "=" * 50)
    print("Figure creation complete!")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
