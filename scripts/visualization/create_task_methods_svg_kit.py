"""
Create SVG Kit for Task Methods Figure

Generates an SVG file with all elements (images, labels, captions, arrows)
laid out for manual arrangement in Inkscape.

Output:
    figures/v5/methods/task_methods_kit.svg
"""

from __future__ import annotations

import base64
import os

# Panel definitions
PANELS = [
    ("01_trial_start.png", "A", "Trial start"),
    ("02_midpoint_to_collision.png", "B", "Pre-collision"),
    ("03_collision.png", "C", "Collision"),
    ("04_post_collision.png", "D", "Post-collision"),
    ("05_occlusion.png", "E", "Occlusion"),
    ("06_frame_prediction.png", "F", "Prediction"),
    ("07_confidence_interval.png", "G", "Confidence"),
]

INPUT_DIR = "figures/project-images"
OUTPUT_DIR = "figures/v5/methods"


def image_to_base64(filepath):
    """Convert image file to base64 data URI."""
    with open(filepath, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{data}"


def create_svg_kit():
    """Create SVG with all elements for manual arrangement."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # SVG dimensions (large canvas for arrangement)
    canvas_width = 2400
    canvas_height = 1800

    # Image dimensions (scaled down for the SVG)
    img_width = 268
    img_height = 216

    # Starting positions for images (arranged in a grid initially)
    start_x = 50
    start_y = 100
    spacing_x = 300
    spacing_y = 280

    svg_elements = []

    # SVG header
    svg_header = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{canvas_width}" height="{canvas_height}"
     viewBox="0 0 {canvas_width} {canvas_height}">

  <!-- Background -->
  <rect width="100%" height="100%" fill="white"/>

  <!-- ================================================== -->
  <!-- PANEL IMAGES - Drag these to arrange your layout   -->
  <!-- ================================================== -->
'''
    svg_elements.append(svg_header)

    # Add images
    for i, (filename, label, caption) in enumerate(PANELS):
        filepath = os.path.join(INPUT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found, skipping")
            continue

        # Position in initial grid (2 rows)
        col = i % 4
        row = i // 4
        x = start_x + col * spacing_x
        y = start_y + row * spacing_y

        # Embed image as base64
        data_uri = image_to_base64(filepath)

        # Create group for image + label + caption
        img_group = f'''
  <!-- Panel {label}: {caption} -->
  <g id="panel_{label}" transform="translate({x}, {y})">
    <image width="{img_width}" height="{img_height}"
           xlink:href="{data_uri}"
           preserveAspectRatio="xMidYMid meet"/>
  </g>
'''
        svg_elements.append(img_group)
        print(f"Added panel {label}: {filename}")

    # Add labels section
    labels_section = """
  <!-- ================================================== -->
  <!-- PANEL LABELS - Position these at top-left of each  -->
  <!-- panel. Font: Bold, 16pt                            -->
  <!-- ================================================== -->
"""
    svg_elements.append(labels_section)

    # Add labels (positioned below the images initially)
    label_y = start_y + 2 * spacing_y + 50
    for i, (_, label, _) in enumerate(PANELS):
        x = start_x + i * 80
        label_elem = f'''
  <text id="label_{label}" x="{x}" y="{label_y}"
        font-family="Arial, sans-serif" font-size="18" font-weight="bold"
        fill="black">{label}</text>
'''
        svg_elements.append(label_elem)

    # Add captions section
    captions_section = """
  <!-- ================================================== -->
  <!-- CAPTIONS - Position these below each panel         -->
  <!-- Font: Regular, 12pt                                -->
  <!-- ================================================== -->
"""
    svg_elements.append(captions_section)

    # Add captions
    caption_y = label_y + 40
    for i, (_, label, caption) in enumerate(PANELS):
        x = start_x + i * 100
        caption_elem = f'''
  <text id="caption_{label}" x="{x}" y="{caption_y}"
        font-family="Arial, sans-serif" font-size="12"
        fill="black">{caption}</text>
'''
        svg_elements.append(caption_elem)

    # Add arrows section
    arrows_section = """
  <!-- ================================================== -->
  <!-- ARROWS - Various styles to choose from             -->
  <!-- Copy/paste and position between panels             -->
  <!-- ================================================== -->

  <!-- Arrow marker definitions -->
  <defs>
    <marker id="arrowhead" markerWidth="10" markerHeight="7"
            refX="9" refY="3.5" orient="auto">
      <polygon points="0 0, 10 3.5, 0 7" fill="#333333"/>
    </marker>
    <marker id="arrowhead-thin" markerWidth="8" markerHeight="5"
            refX="7" refY="2.5" orient="auto">
      <polygon points="0 0, 8 2.5, 0 5" fill="#333333"/>
    </marker>
  </defs>
"""
    svg_elements.append(arrows_section)

    # Arrow collection - various styles
    arrow_y_base = caption_y + 80

    arrows = f"""
  <!-- Horizontal arrows (different lengths) -->
  <g id="arrows_horizontal" transform="translate(50, {arrow_y_base})">
    <text x="0" y="-10" font-family="Arial" font-size="11" fill="#666">Horizontal arrows:</text>

    <!-- Short horizontal -->
    <line id="arrow_h_short" x1="0" y1="20" x2="60" y2="20"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- Medium horizontal -->
    <line id="arrow_h_medium" x1="100" y1="20" x2="200" y2="20"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- Long horizontal -->
    <line id="arrow_h_long" x1="250" y1="20" x2="400" y2="20"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>
  </g>

  <!-- Vertical arrows -->
  <g id="arrows_vertical" transform="translate(500, {arrow_y_base})">
    <text x="0" y="-10" font-family="Arial" font-size="11" fill="#666">Vertical arrows:</text>

    <!-- Down arrow -->
    <line id="arrow_v_down" x1="30" y1="10" x2="30" y2="80"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- Up arrow -->
    <line id="arrow_v_up" x1="80" y1="80" x2="80" y2="10"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>
  </g>

  <!-- Diagonal arrows -->
  <g id="arrows_diagonal" transform="translate(650, {arrow_y_base})">
    <text x="0" y="-10" font-family="Arial" font-size="11" fill="#666">Diagonal arrows:</text>

    <!-- Diagonal down-right -->
    <line id="arrow_diag_dr" x1="0" y1="10" x2="70" y2="70"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- Diagonal down-left -->
    <line id="arrow_diag_dl" x1="170" y1="10" x2="100" y2="70"
          stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>
  </g>

  <!-- Curved arrows -->
  <g id="arrows_curved" transform="translate(900, {arrow_y_base})">
    <text x="0" y="-10" font-family="Arial" font-size="11" fill="#666">Curved arrows:</text>

    <!-- Curve right then down -->
    <path id="arrow_curve_rd" d="M 0,20 Q 50,20 50,70"
          fill="none" stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- Curve down then right -->
    <path id="arrow_curve_dr" d="M 100,20 Q 100,70 150,70"
          fill="none" stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- S-curve down -->
    <path id="arrow_curve_s" d="M 200,10 C 250,10 200,70 250,70"
          fill="none" stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>

    <!-- Wrap-around (for D to E style) -->
    <path id="arrow_wrap" d="M 300,20 Q 350,20 350,45 Q 350,70 300,70"
          fill="none" stroke="#333333" stroke-width="2.5" marker-end="url(#arrowhead)"/>
  </g>

  <!-- Thin arrows (alternative style) -->
  <g id="arrows_thin" transform="translate(50, {arrow_y_base + 120})">
    <text x="0" y="-10" font-family="Arial" font-size="11" fill="#666">Thin arrows:</text>

    <line id="arrow_thin_h" x1="0" y1="20" x2="80" y2="20"
          stroke="#333333" stroke-width="1.5" marker-end="url(#arrowhead-thin)"/>

    <line id="arrow_thin_diag" x1="120" y1="10" x2="180" y2="60"
          stroke="#333333" stroke-width="1.5" marker-end="url(#arrowhead-thin)"/>

    <path id="arrow_thin_curve" d="M 220,20 Q 270,20 270,60"
          fill="none" stroke="#333333" stroke-width="1.5" marker-end="url(#arrowhead-thin)"/>
  </g>

  <!-- "Time" label -->
  <g id="time_labels" transform="translate(400, {arrow_y_base + 120})">
    <text x="0" y="-10" font-family="Arial" font-size="11" fill="#666">Time labels:</text>

    <text id="time_arrow_text" x="0" y="25"
          font-family="Arial" font-size="12" font-style="italic" fill="#333">Time →</text>

    <text id="time_plain" x="80" y="25"
          font-family="Arial" font-size="11" fill="#666">time</text>
  </g>
"""
    svg_elements.append(arrows)

    # Add usage instructions as SVG text
    instructions = f"""
  <!-- ================================================== -->
  <!-- INSTRUCTIONS                                       -->
  <!-- ================================================== -->
  <g id="instructions" transform="translate(50, {arrow_y_base + 200})">
    <text font-family="Arial" font-size="14" fill="#666">
      <tspan x="0" dy="0" font-weight="bold">Instructions for Inkscape:</tspan>
      <tspan x="0" dy="22">1. Select and drag panel images to desired positions</tspan>
      <tspan x="0" dy="18">2. Position labels (A-G) at top-left of each panel</tspan>
      <tspan x="0" dy="18">3. Position captions below each panel</tspan>
      <tspan x="0" dy="18">4. Copy arrows and place between panels</tspan>
      <tspan x="0" dy="18">5. Delete unused elements and this instruction box</tspan>
      <tspan x="0" dy="18">6. Resize canvas: File → Document Properties</tspan>
    </text>
  </g>
"""
    svg_elements.append(instructions)

    # SVG footer
    svg_footer = """
</svg>
"""
    svg_elements.append(svg_footer)

    # Write SVG file
    svg_content = "".join(svg_elements)
    output_path = os.path.join(OUTPUT_DIR, "task_methods_kit.svg")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(svg_content)

    print(f"\nSaved: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")
    print("\nOpen in Inkscape to arrange elements manually.")


if __name__ == "__main__":
    print("Creating SVG Kit for Task Methods Figure")
    print("=" * 50)
    create_svg_kit()
    print("\nDone!")
