#!/usr/bin/env python3
"""Render a readable Markdown report to a simple multipage PDF."""
from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    source = args.input.read_text()
    source = re.sub(r"`([^`]*)`", r"\1", source)
    source = source.replace("**", "")
    source = source.replace("\\[", "").replace("\\]", "")
    lines: list[tuple[str, str]] = []
    in_equation = False
    for raw in source.splitlines():
        stripped = raw.strip()
        if stripped == "$$":
            in_equation = not in_equation
            continue
        if stripped.startswith("# "):
            lines.append(("title", stripped[2:]))
        elif stripped.startswith("## "):
            lines.append(("heading", stripped[3:]))
        elif stripped.startswith("### "):
            lines.append(("subheading", stripped[4:]))
        elif stripped.startswith("> "):
            lines.append(("quote", stripped[2:]))
        elif stripped.startswith("|"):
            lines.append(("table", stripped))
        elif in_equation or stripped.startswith("\\"):
            lines.append(("equation", stripped))
        elif stripped:
            lines.append(("body", stripped))
        else:
            lines.append(("blank", ""))

    pages: list[list[tuple[str, str]]] = [[]]
    used = 0
    limits = {"title": 4, "heading": 3, "subheading": 2, "quote": 3,
              "table": 1, "equation": 2, "body": 1, "blank": 1}
    widths = {"title": 62, "heading": 72, "subheading": 80, "quote": 88,
              "table": 110, "equation": 90, "body": 100, "blank": 100}
    for kind, text in lines:
        wrapped = textwrap.wrap(text, widths[kind], break_long_words=False) or [""]
        cost = len(wrapped) * limits[kind]
        if used + cost > 49 and pages[-1]:
            pages.append([])
            used = 0
        for item in wrapped:
            pages[-1].append((kind, item))
        used += cost

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output) as pdf:
        for page_number, page in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.5, 11))
            axis = fig.add_axes((0, 0, 1, 1))
            axis.axis("off")
            y = 0.965
            for kind, text in page:
                style = {
                    "title": (16, "bold", "#17365D", 0.050),
                    "heading": (13, "bold", "#17365D", 0.038),
                    "subheading": (11, "bold", "#365F91", 0.030),
                    "quote": (9.3, "normal", "#444444", 0.027),
                    "table": (7.8, "normal", "#222222", 0.020),
                    "equation": (9.3, "normal", "#222222", 0.026),
                    "body": (9.3, "normal", "#222222", 0.023),
                    "blank": (9.3, "normal", "#222222", 0.014),
                }[kind]
                size, weight, color, step = style
                family = "monospace" if kind == "table" else "sans-serif"
                x = 0.095 if kind == "quote" else 0.075
                axis.text(x, y, text, fontsize=size, fontweight=weight, color=color,
                          fontfamily=family, va="top", transform=axis.transAxes)
                y -= step
            axis.text(0.5, 0.025, f"RRP inspection report — page {page_number} of {len(pages)}",
                      ha="center", fontsize=8, color="#666666", transform=axis.transAxes)
            pdf.savefig(fig)
            plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
