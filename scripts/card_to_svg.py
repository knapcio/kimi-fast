#!/usr/bin/env python3
"""Render a fixed-width text card (box drawing + braille plots) as an SVG.

GitHub's code font has no braille or box-drawing glyphs. The browser takes them
from fallback fonts with a different advance width, so a card pasted into a
Markdown code block loses its alignment. This script draws every character cell
on a fixed grid instead: text one glyph per cell, box-drawing characters as
lines and braille patterns as dots.

    python3 scripts/card_to_svg.py results/run.card.txt docs/img/run_light.svg
    python3 scripts/card_to_svg.py results/run.card.txt docs/img/run_dark.svg --theme dark
"""

import argparse
import sys
from xml.sax.saxutils import escape

CELL_W = 8.0
CELL_H = 18.0
PAD = 16.0
FONT_SIZE = 13.0
BASELINE = 0.72
DOT_R = 1.05
FONT = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

THEMES = {
    "light": {"bg": "#f6f8fa", "fg": "#1f2328", "frame": "#59636e", "plot": "#0969da"},
    "dark": {"bg": "#161b22", "fg": "#e6edf3", "frame": "#9198a1", "plot": "#58a6ff"},
}

# Braille dot number -> (column, row) inside the 2 x 4 cell; bit n-1 of the code point offset.
BRAILLE_DOTS = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3))
BOX_CHARS = "─│└╭╮╰╯"


def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def cell_box(col, row):
    left = PAD + col * CELL_W
    top = PAD + row * CELL_H
    return left, top, left + CELL_W, top + CELL_H, left + CELL_W / 2.0, top + CELL_H / 2.0


def render(lines, theme):
    colors = THEMES[theme]
    cols = max(len(line) for line in lines)
    width = 2 * PAD + cols * CELL_W
    height = 2 * PAD + len(lines) * CELL_H
    straight, curved, dots, texts = [], [], [], []
    r = CELL_W / 2.0

    for row, line in enumerate(lines):
        col = 0
        while col < len(line):
            ch = line[col]
            left, top, right, bottom, cx, cy = cell_box(col, row)
            if ch == " ":
                col += 1
            elif ch == "─":
                end = col
                while end + 1 < len(line) and line[end + 1] == "─":
                    end += 1
                straight.append(f"M{fmt(left)},{fmt(cy)}H{fmt(cell_box(end, row)[2])}")
                col = end + 1
            elif ch == "│":
                straight.append(f"M{fmt(cx)},{fmt(top)}V{fmt(bottom)}")
                col += 1
            elif ch == "└":
                straight.append(f"M{fmt(cx)},{fmt(top)}V{fmt(cy)}H{fmt(right)}")
                col += 1
            elif ch == "╭":
                curved.append(f"M{fmt(cx)},{fmt(bottom)}V{fmt(cy + r)}Q{fmt(cx)},{fmt(cy)} {fmt(right)},{fmt(cy)}")
                col += 1
            elif ch == "╮":
                curved.append(f"M{fmt(left)},{fmt(cy)}Q{fmt(cx)},{fmt(cy)} {fmt(cx)},{fmt(cy + r)}V{fmt(bottom)}")
                col += 1
            elif ch == "╰":
                curved.append(f"M{fmt(cx)},{fmt(top)}V{fmt(cy - r)}Q{fmt(cx)},{fmt(cy)} {fmt(right)},{fmt(cy)}")
                col += 1
            elif ch == "╯":
                curved.append(f"M{fmt(left)},{fmt(cy)}Q{fmt(cx)},{fmt(cy)} {fmt(cx)},{fmt(cy - r)}V{fmt(top)}")
                col += 1
            elif 0x2800 <= ord(ch) <= 0x28FF:
                bits = ord(ch) - 0x2800
                for n, (dc, dr) in enumerate(BRAILLE_DOTS):
                    if bits & (1 << n):
                        x = left + CELL_W * (0.25 + 0.5 * dc)
                        y = top + CELL_H * (0.125 + 0.25 * dr)
                        dots.append(
                            f"M{fmt(x - DOT_R)},{fmt(y)}a{DOT_R},{DOT_R} 0 1,0 {fmt(2 * DOT_R)},0"
                            f"a{DOT_R},{DOT_R} 0 1,0 {fmt(-2 * DOT_R)},0"
                        )
                col += 1
            else:
                end = col
                while (
                    end + 1 < len(line)
                    and line[end + 1] != " "
                    and line[end + 1] not in BOX_CHARS
                    and not 0x2800 <= ord(line[end + 1]) <= 0x28FF
                ):
                    end += 1
                xs = " ".join(fmt(cell_box(c, row)[4]) for c in range(col, end + 1))
                y = top + CELL_H * BASELINE
                texts.append(f'<text x="{xs}" y="{fmt(y)}">{escape(line[col:end + 1])}</text>')
                col = end + 1

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{fmt(width)}" height="{fmt(height)}" '
        f'viewBox="0 0 {fmt(width)} {fmt(height)}" role="img">',
        f'<rect width="{fmt(width)}" height="{fmt(height)}" rx="6" fill="{colors["bg"]}"/>',
        f'<path d="{"".join(straight)}" fill="none" stroke="{colors["frame"]}" stroke-width="1" '
        'shape-rendering="crispEdges"/>',
        f'<path d="{"".join(curved)}" fill="none" stroke="{colors["frame"]}" stroke-width="1"/>',
        f'<path d="{"".join(dots)}" fill="{colors["plot"]}"/>',
        f'<g fill="{colors["fg"]}" font-family="{FONT}" font-size="{fmt(FONT_SIZE)}" text-anchor="middle">',
        *texts,
        "</g>",
        "</svg>",
    ]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("card", help="text card to render (UTF-8)")
    ap.add_argument("svg", help="output SVG path")
    ap.add_argument("--theme", choices=sorted(THEMES), default="light")
    args = ap.parse_args()

    with open(args.card, encoding="utf-8") as fh:
        lines = fh.read().rstrip("\n").split("\n")
    if not lines or not any(lines):
        sys.exit(f"{args.card}: empty card")
    with open(args.svg, "w", encoding="utf-8") as fh:
        fh.write(render(lines, args.theme))


if __name__ == "__main__":
    main()
