from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg


def convert(svg_path: Path, pdf_path: Path) -> None:
    drawing = svg2rlg(str(svg_path))
    if drawing is None:
        raise RuntimeError(f"Failed to parse SVG: {svg_path}")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    renderPDF.drawToFile(drawing, str(pdf_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SVG to PDF.")
    parser.add_argument("--svg", required=True, type=Path)
    parser.add_argument("--pdf", required=True, type=Path)
    args = parser.parse_args()

    convert(args.svg, args.pdf)


if __name__ == "__main__":
    main()

