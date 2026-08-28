#!/usr/bin/env python3
"""Trace only the Figure 1 panel layout from the reference image."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import xml.sax.saxutils as saxutils


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "ckpts" / "rl_35_maha_property_quantity_seed702" / "outputs" / "paper_figs_all"

W, H = 1800, 1100
FONT = "Arial, Helvetica, DejaVu Sans, sans-serif"

COLORS = {
    "dark": "#111827",
    "green": "#287D29",
    "green_fill": "#F6FFF4",
    "blue": "#0B55B1",
    "blue_fill": "#F6FAFF",
    "purple": "#55228C",
    "purple_fill": "#FBF7FF",
    "orange": "#F06A00",
    "orange_fill": "#FFF8F1",
    "orange_header": "#FFF0E2",
}


class Svg:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, raw: str) -> None:
        self.parts.append(raw)

    def elem(self, tag: str, attrs: dict[str, object], content: str | None = None) -> None:
        attr = " ".join(
            f'{k.replace("_", "-")}="{saxutils.escape(str(v))}"'
            for k, v in attrs.items()
            if v is not None
        )
        if content is None:
            self.parts.append(f"<{tag} {attr}/>")
        else:
            self.parts.append(f"<{tag} {attr}>{content}</{tag}>")

    def text(
        self,
        x: float,
        y: float,
        text: str | list[str],
        *,
        size: float = 18,
        fill: str = COLORS["dark"],
        weight: str = "400",
        anchor: str = "middle",
        lh: float | None = None,
    ) -> None:
        lines = text.split("\n") if isinstance(text, str) else text
        line_h = lh or size * 1.22
        start_y = y - line_h * (len(lines) - 1) / 2
        tspans = []
        for i, line in enumerate(lines):
            tspans.append(
                f'<tspan x="{x:.2f}" y="{start_y + i * line_h:.2f}">{saxutils.escape(line)}</tspan>'
            )
        self.elem(
            "text",
            {
                "font-family": FONT,
                "font-size": f"{size:.1f}",
                "font-weight": weight,
                "fill": fill,
                "text-anchor": anchor,
                "dominant-baseline": "middle",
            },
            "".join(tspans),
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        rx: float = 0,
        fill: str = "white",
        stroke: str = "none",
        sw: float = 1.5,
        dash: str | None = None,
    ) -> None:
        self.elem(
            "rect",
            {
                "x": f"{x:.2f}",
                "y": f"{y:.2f}",
                "width": f"{w:.2f}",
                "height": f"{h:.2f}",
                "rx": f"{rx:.2f}",
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-dasharray": dash,
            },
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = COLORS["dark"],
        sw: float = 2,
        dash: str | None = None,
        marker: str | None = None,
    ) -> None:
        self.elem(
            "line",
            {
                "x1": f"{x1:.2f}",
                "y1": f"{y1:.2f}",
                "x2": f"{x2:.2f}",
                "y2": f"{y2:.2f}",
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linecap": "round",
                "stroke-dasharray": dash,
                "marker-end": f"url(#{marker})" if marker else None,
            },
        )

    def path(
        self,
        d: str,
        *,
        stroke: str = COLORS["dark"],
        sw: float = 2,
        dash: str | None = None,
        marker: str | None = None,
        fill: str = "none",
    ) -> None:
        self.elem(
            "path",
            {
                "d": d,
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-dasharray": dash,
                "marker-end": f"url(#{marker})" if marker else None,
            },
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str = "white",
        stroke: str = COLORS["dark"],
        sw: float = 1.3,
        opacity: float | None = None,
    ) -> None:
        self.elem(
            "circle",
            {
                "cx": f"{cx:.2f}",
                "cy": f"{cy:.2f}",
                "r": f"{r:.2f}",
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "opacity": opacity,
            },
        )

    def ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        *,
        fill: str = "none",
        stroke: str = COLORS["blue"],
        sw: float = 1.5,
        dash: str | None = None,
        rotate: float = 0,
        opacity: float | None = None,
    ) -> None:
        self.elem(
            "ellipse",
            {
                "cx": f"{cx:.2f}",
                "cy": f"{cy:.2f}",
                "rx": f"{rx:.2f}",
                "ry": f"{ry:.2f}",
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-dasharray": dash,
                "transform": f"rotate({rotate:.1f} {cx:.2f} {cy:.2f})" if rotate else None,
                "opacity": opacity,
            },
        )

    def polygon(
        self,
        pts: list[tuple[float, float]],
        *,
        fill: str = "none",
        stroke: str = COLORS["dark"],
        sw: float = 1.5,
    ) -> None:
        self.elem(
            "polygon",
            {
                "points": " ".join(f"{x:.2f},{y:.2f}" for x, y in pts),
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linejoin": "round",
            },
        )

    def polyline(
        self,
        pts: list[tuple[float, float]],
        *,
        fill: str = "none",
        stroke: str = COLORS["dark"],
        sw: float = 1.5,
        dash: str | None = None,
    ) -> None:
        self.elem(
            "polyline",
            {
                "points": " ".join(f"{x:.2f},{y:.2f}" for x, y in pts),
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-dasharray": dash,
            },
        )

    def render(self) -> str:
        return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <marker id="arrowDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{COLORS["dark"]}"/>
  </marker>
  <marker id="arrowGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{COLORS["green"]}"/>
  </marker>
  <marker id="arrowPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{COLORS["purple"]}"/>
  </marker>
</defs>
{chr(10).join(self.parts)}
</svg>
'''


def arrow(svg: Svg, x1: float, y1: float, x2: float, y2: float, *, color: str = COLORS["dark"], marker: str = "arrowDark", dash: str | None = None, sw: float = 2.0) -> None:
    svg.line(x1, y1, x2, y2, stroke=color, sw=sw, dash=dash, marker=marker)


def molecule_icon(svg: Svg, cx: float, cy: float, s: float = 1.0, *, variant: int = 0) -> None:
    ring = [(-32, -6), (-14, -29), (15, -26), (34, -3), (16, 25), (-15, 24)]
    pts = [(cx + x * s, cy + y * s) for x, y in ring]
    for i in range(6):
        svg.line(*pts[i], *pts[(i + 1) % 6], stroke=COLORS["dark"], sw=1.6 * s)
    svg.line(cx - 32 * s, cy - 6 * s, cx - 55 * s, cy - 21 * s, stroke=COLORS["dark"], sw=1.4 * s)
    svg.line(cx + 34 * s, cy - 3 * s, cx + 57 * s, cy - 18 * s, stroke=COLORS["dark"], sw=1.4 * s)
    svg.line(cx + 16 * s, cy + 25 * s, cx + 29 * s, cy + 47 * s, stroke=COLORS["dark"], sw=1.4 * s)
    if variant:
        svg.line(cx + 10 * s, cy - 27 * s, cx + 38 * s, cy - 33 * s, stroke=COLORS["dark"], sw=1.2 * s)
        svg.line(cx + 34 * s, cy - 3 * s, cx + 48 * s, cy + 22 * s, stroke=COLORS["dark"], sw=1.2 * s)
    svg.text(cx - 60 * s, cy - 23 * s, "O", size=max(7, 11 * s), fill="#D83B2D", weight="700")
    svg.text(cx + 62 * s, cy - 20 * s, "N", size=max(7, 11 * s), fill="#1E5BCD", weight="700")
    svg.text(cx + 31 * s, cy + 52 * s, "S", size=max(7, 11 * s), fill="#B88600", weight="700")
    svg.text(cx - 11 * s, cy - 31 * s, "N", size=max(7, 10 * s), fill="#1E5BCD", weight="700")


def graph_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    pts = [
        (-54, 0),
        (-30, -42),
        (6, -22),
        (47, -38),
        (54, 8),
        (20, 38),
        (-25, 30),
        (-42, 58),
    ]
    pts = [(cx + x * s, cy + y * s) for x, y in pts]
    edges = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (6, 0), (6, 7), (2, 6)]
    for i, j in edges:
        svg.line(*pts[i], *pts[j], stroke="#5F6673", sw=1.4 * s)
    fills = ["#E5E7EB", "#5B8FD9", "#F28E2B", "#E5E7EB", "#5B8FD9", "#6DBB55", "#E5E7EB", "#E5E7EB"]
    for (x, y), fill in zip(pts, fills):
        svg.circle(x, y, 9.5 * s, fill=fill, stroke=COLORS["dark"], sw=1.0 * s)


def latent_scatter(svg: Svg, x: float, y: float, w: float, h: float, *, seed: int = 1) -> None:
    rng = random.Random(seed)
    svg.line(x + 18, y + h - 20, x + w - 12, y + h - 20, stroke=COLORS["dark"], sw=1.2)
    svg.line(x + 18, y + h - 20, x + 18, y + 12, stroke=COLORS["dark"], sw=1.2)
    for _ in range(95):
        u = rng.gauss(0, 1)
        v = 0.45 * u + rng.gauss(0, 0.52)
        px = x + w * 0.55 + u * w * 0.14
        py = y + h * 0.54 - v * h * 0.18
        if x + 21 < px < x + w - 15 and y + 15 < py < y + h - 23:
            svg.circle(px, py, 1.3, fill=COLORS["blue"], stroke="none", opacity=0.9)
    svg.ellipse(x + w * 0.55, y + h * 0.52, w * 0.31, h * 0.18, stroke=COLORS["blue"], sw=1.5, dash="4 3", rotate=-25)
    svg.ellipse(x + w * 0.55, y + h * 0.52, w * 0.42, h * 0.25, stroke=COLORS["blue"], sw=1.1, dash="4 3", rotate=-25, opacity=0.7)


def neural_net(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    layers = [
        [(-52, -42), (-52, -14), (-52, 14), (-52, 42)],
        [(-10, -36), (-10, -12), (-10, 12), (-10, 36)],
        [(32, -26), (32, 0), (32, 26)],
        [(70, -17), (70, 17)],
    ]
    pts_layers = [[(cx + x * s, cy + y * s) for x, y in layer] for layer in layers]
    for left, right in zip(pts_layers[:-1], pts_layers[1:]):
        for p in left:
            for q in right:
                svg.line(*p, *q, stroke="#B9C1CE", sw=0.8 * s)
    for li, layer in enumerate(pts_layers):
        for p in layer:
            fill = "#CFE0FF" if li == 0 else "white"
            svg.circle(*p, 7.8 * s, fill=fill, stroke=COLORS["dark"], sw=0.9 * s)


def token_boxes(svg: Svg, x: float, y: float, tokens: list[str], *, bw: float = 38, bh: float = 24, gap: float = 6, stroke: str = COLORS["purple"], size: float = 12) -> None:
    for i, token in enumerate(tokens):
        bx = x + i * (bw + gap)
        svg.rect(bx, y, bw, bh, rx=4, fill="white", stroke=stroke, sw=1.3)
        svg.text(bx + bw / 2, y + bh / 2 + 1, token, size=size)


def molecule_cards(svg: Svg, x: float, y: float, w: float, h: float) -> None:
    svg.rect(x + 22, y + 18, w, h, rx=12, fill="#FAFAFA", stroke="#9CA3AF", sw=1.2)
    svg.rect(x + 11, y + 9, w, h, rx=12, fill="#FFFFFF", stroke="#9CA3AF", sw=1.2)
    svg.rect(x, y, w, h, rx=12, fill="#FFFFFF", stroke="#9CA3AF", sw=1.3)
    molecule_icon(svg, x + 58, y + 62, 0.34)
    molecule_icon(svg, x + 148, y + 62, 0.34, variant=1)
    molecule_icon(svg, x + 58, y + 132, 0.28, variant=1)
    molecule_icon(svg, x + 148, y + 132, 0.28)
    svg.text(x + w / 2, y + h - 16, "...", size=18, weight="700")


def shield_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    d = (
        f"M {cx:.2f} {cy - 26*s:.2f} L {cx + 23*s:.2f} {cy - 16*s:.2f} "
        f"L {cx + 17*s:.2f} {cy + 16*s:.2f} Q {cx:.2f} {cy + 34*s:.2f} {cx - 17*s:.2f} {cy + 16*s:.2f} "
        f"L {cx - 23*s:.2f} {cy - 16*s:.2f} Z"
    )
    svg.path(d, fill="#65A844", stroke=COLORS["green"], sw=1.4)
    svg.path(f"M {cx - 11*s:.2f} {cy:.2f} L {cx - 2*s:.2f} {cy + 10*s:.2f} L {cx + 14*s:.2f} {cy - 11*s:.2f}", stroke="white", sw=3.2 * s)


def ruler_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    x, y, w, h = cx - 28 * s, cy - 7 * s, 56 * s, 14 * s
    svg.path(
        f"M {x:.2f} {y:.2f} L {x + w:.2f} {y:.2f} L {x + w:.2f} {y + h:.2f} L {x:.2f} {y + h:.2f} Z",
        fill="white",
        stroke=COLORS["dark"],
        sw=1.1 * s,
    )
    for i in range(1, 6):
        tx = x + i * w / 7
        svg.line(tx, y, tx, y + (7 if i % 2 else 10) * s, stroke=COLORS["dark"], sw=0.8 * s)


def bars_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    for i, (h, fill) in enumerate([(15, "#E84A5F"), (26, "#4D96FF"), (40, "#6DBB55")]):
        svg.rect(cx - 24 * s + i * 20 * s, cy + 26 * s - h * s, 10 * s, h * s, rx=1, fill=fill, stroke=COLORS["dark"], sw=0.9 * s)
    svg.line(cx - 32 * s, cy + 28 * s, cx + 34 * s, cy + 28 * s, stroke=COLORS["dark"], sw=1.0 * s)
    svg.line(cx - 32 * s, cy + 28 * s, cx + 26 * s, cy - 30 * s, stroke=COLORS["dark"], sw=1.0 * s)


def flask_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    d = (
        f"M {cx - 9*s:.2f} {cy - 30*s:.2f} L {cx + 9*s:.2f} {cy - 30*s:.2f} L {cx + 3*s:.2f} {cy - 5*s:.2f} "
        f"L {cx + 26*s:.2f} {cy + 31*s:.2f} L {cx - 26*s:.2f} {cy + 31*s:.2f} L {cx - 3*s:.2f} {cy - 5*s:.2f} Z"
    )
    svg.path(d, fill="white", stroke=COLORS["dark"], sw=1.3 * s)
    svg.path(
        f"M {cx - 17*s:.2f} {cy + 20*s:.2f} Q {cx:.2f} {cy + 8*s:.2f} {cx + 17*s:.2f} {cy + 20*s:.2f} "
        f"L {cx + 22*s:.2f} {cy + 28*s:.2f} L {cx - 22*s:.2f} {cy + 28*s:.2f} Z",
        fill="#A3C75B",
        stroke="none",
    )


def line_plot(svg: Svg, x: float, y: float, w: float, h: float) -> None:
    svg.line(x, y + h, x + w, y + h, stroke=COLORS["dark"], sw=1.1, dash="5 5")
    pts = [(x + 8, y + h - 16), (x + 35, y + h - 39), (x + 62, y + h - 28), (x + 92, y + h - 8), (x + 126, y + h - 24), (x + 160, y + h - 52)]
    svg.polyline(pts, stroke=COLORS["purple"], sw=2.4)
    for px, py in pts:
        svg.circle(px, py, 4, fill=COLORS["purple"], stroke="white", sw=0.8)


def draw(outdir: Path, *, labeled: bool = False, icons: bool = False) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    labeled = labeled or icons
    svg = Svg()
    svg.rect(0, 0, W, H, fill="white")

    # Title, traced as two centered lines like the reference.
    svg.text(
        W / 2,
        44,
        "Figure 1. Overall framework of the Mahalanobis-gated GAT–Transformer–PPO model",
        size=28,
        weight="700",
    )
    svg.text(W / 2, 80, "for OE62 molecular generation", size=28, weight="700")

    y_header, h_header = 118, 54
    y_panel, h_panel = 188, 862
    x1, w1 = 38, 275
    x2, w2 = 350, 545
    x3, w3 = 940, 450
    x4, w4 = 1440, 310

    # Main column headers.
    columns = [
        (x1, w1, COLORS["green"], COLORS["green_fill"], "1. Input data"),
        (x2, w2, COLORS["blue"], COLORS["blue_fill"], "2. Offline training"),
        (x3, w3, COLORS["purple"], COLORS["purple_fill"], "3. RL generation"),
        (x4, w4, COLORS["orange"], COLORS["orange_fill"], "4. Output and evaluation"),
    ]
    for x, w, color, fill, label in columns:
        svg.rect(x, y_header, w, h_header, rx=8, fill=color, stroke=color, sw=1)
        svg.text(x + w / 2, y_header + h_header / 2 + 1, label, size=23, fill="white", weight="700")
        svg.rect(x, y_panel, w, h_panel, rx=10, fill=fill, stroke=color, sw=2)

    # Column 1 section labels and vertical flow arrows only.
    svg.text(x1 + w1 / 2, 225, "OE62 molecular dataset", size=19, weight="700")
    if icons:
        molecule_icon(svg, x1 + w1 / 2 - 36, 285, 0.40)
        molecule_icon(svg, x1 + w1 / 2 + 48, 285, 0.38, variant=1)
    if labeled:
        svg.text(x1 + w1 / 2, 318, "Input data", size=18, fill=COLORS["green"], weight="700")
    arrow(svg, x1 + w1 / 2, 392, x1 + w1 / 2, 438, sw=1.9)
    svg.text(x1 + w1 / 2, 465, "Data cleaning\n& filtering", size=20, weight="700", lh=24)
    arrow(svg, x1 + w1 / 2, 587, x1 + w1 / 2, 636, sw=1.9)
    svg.text(x1 + w1 / 2, 675, "Convert to\nmolecular graphs\nand SELFIES", size=20, weight="700", lh=24)
    if icons:
        graph_icon(svg, x1 + w1 / 2, 762, 0.42)
    if labeled:
        svg.text(x1 + w1 / 2, 825, "Molecular graphs\n+ SELFIES", size=18, fill=COLORS["green"], weight="700", lh=22)
    if icons:
        token_boxes(svg, x1 + 63, 895, ["[C]", "[=C]", "[N]"], bw=42, bh=26, gap=6, stroke=COLORS["green"], size=12)
        token_boxes(svg, x1 + 63, 930, ["[C]", "[Ring]"], bw=56, bh=26, gap=6, stroke=COLORS["green"], size=12)

    # Inter-column arrows.
    arrow(svg, x1 + w1, 545, x2 - 5, 545, sw=2.0)
    arrow(svg, x2 + w2, 545, x3 - 5, 545, sw=2.0)
    arrow(svg, x3 + w3, 545, x4 - 5, 545, sw=2.0)

    # Column 2 major layout.
    svg.text(x2 + w2 / 2, 225, "2.1  GAT encoder with VGAE latent modeling", size=20, fill=COLORS["blue"], weight="700")
    if icons:
        graph_icon(svg, x2 + 96, 365, 0.52)
        latent_scatter(svg, x2 + 260, 308, 155, 105, seed=4)
    if labeled:
        svg.text(x2 + 96, 318, "Molecular\ngraphs", size=17, lh=20)
        svg.text(x2 + 214, 296, "GAT", size=18, weight="700")
        svg.text(x2 + 430, 318, "VGAE latent\nspace", size=18, weight="700", lh=22)
    arrow(svg, x2 + 180, 318, x2 + 250, 318, sw=2.0)
    svg.line(x2 + 14, 445, x2 + w2 - 14, 445, stroke=COLORS["blue"], sw=1.6, dash="4 4")

    svg.text(x2 + w2 / 2, 488, "2.2  Mahalanobis-distance confidence gate", size=20, fill=COLORS["blue"], weight="700")
    if icons:
        latent_scatter(svg, x2 + 18, 552, 98, 90, seed=7)
    if labeled:
        svg.text(x2 + 145, 610, "Latent\nspace", size=17, lh=20)
        svg.text(x2 + 382, 555, "Mahalanobis\nconfidence region", size=18, lh=22)
    arrow(svg, x2 + 292, 610, x2 + 355, 610, sw=2.0)
    svg.rect(x2 + 365, 585, 140, 78, rx=10, fill="white", stroke=COLORS["blue"], sw=1.8)
    if labeled:
        svg.text(x2 + 435, 615, "Gate score\ng ∈ [0,1]", size=18, lh=24)
    svg.line(x2 + 14, 720, x2 + w2 - 14, 720, stroke=COLORS["blue"], sw=1.6, dash="4 4")

    bx1, by, bw, bh = x2 + 12, 750, 270, 280
    bx2, bw2 = x2 + 292, 241
    svg.rect(bx1, by, bw, bh, rx=8, fill="white", stroke=COLORS["blue"], sw=1.8)
    svg.rect(bx2, by, bw2, bh, rx=8, fill="white", stroke=COLORS["blue"], sw=1.8)
    svg.text(bx1 + bw / 2, by + 25, "2.3  Chemprop property predictors", size=16, fill=COLORS["blue"], weight="700")
    if icons:
        neural_net(svg, bx1 + 60, by + 88, 0.42)
    if labeled:
        svg.text(bx1 + bw / 2, by + 138, "Chemprop property\npredictors", size=18, weight="700", lh=22)
        svg.text(bx1 + bw / 2, by + 215, "HOMO   Gap   MolMR   LogP", size=15)
        svg.text(bx1 + bw / 2, by + 248, "(Pretrained)", size=16)
    svg.text(bx2 + bw2 / 2, by + 32, "2.4  Transformer generator\n(pretraining)", size=15.5, fill=COLORS["blue"], weight="700", lh=18)
    if icons:
        token_boxes(svg, bx2 + 24, by + 50, ["[C]", "[=C]", "[C]", "..."], bw=39, bh=23, gap=5, stroke=COLORS["blue"], size=11)
    svg.rect(bx2 + 24, by + 126, bw2 - 48, 62, rx=8, fill=COLORS["blue_fill"], stroke=COLORS["blue"], sw=1.6)
    svg.rect(bx2 + 26, by + 204, bw2 - 52, 32, rx=6, fill="#FFF8F1", stroke="#E38A22", sw=1.4)
    if labeled:
        svg.text(bx2 + bw2 / 2, by + 88, "SELFIES tokens", size=15)
        svg.text(bx2 + bw2 / 2, by + 157, "Transformer", size=18, weight="700")
        svg.text(bx2 + bw2 / 2, by + 220, "Positional encoding", size=14)
        svg.text(bx2 + bw2 / 2, by + 260, "Initial policy", size=15)

    # Column 3 major subpanels and flow.
    spx, spw = x3 + 14, w3 - 28
    subpanels = [
        (spx, 198, spw, 155, "3.1  Transformer policy\ngenerates SELFIES", 226, 19),
        (spx, 372, spw, 150, "3.2  Decode to molecules", 398, 20),
        (spx, 542, spw, 180, "3.3  Evaluate molecules", 568, 20),
        (spx, 746, spw, 160, "3.4  Compute reward", 773, 20),
        (spx, 922, spw, 112, "3.5  PPO-clip update", 950, 18),
    ]
    for x, y, w, h, label, ty, fs in subpanels:
        svg.rect(x, y, w, h, rx=8, fill="white", stroke=COLORS["purple"], sw=1.8)
        svg.text(x3 + w3 / 2 if "3.5" not in label else x3 + 125, ty, label, size=fs, fill=COLORS["purple"], weight="700", lh=22)

    svg.rect(x3 + 80, 264, w3 - 160, 58, rx=8, fill=COLORS["purple_fill"], stroke=COLORS["purple"], sw=1.8)
    if labeled:
        svg.text(x3 + w3 / 2, 293, "Transformer policy\n(step-by-step)", size=17, lh=20)
        if icons:
            token_boxes(svg, x3 + 101, 325, ["[C]", "[=C]", "[C]", "...", "[EOS]"], bw=46, bh=24, gap=8, stroke=COLORS["purple"], size=12)
        else:
            svg.text(x3 + w3 / 2, 340, "SELFIES tokens", size=15)
    arrow(svg, x3 + w3 / 2, 353, x3 + w3 / 2, 372, sw=2.0)
    if labeled:
        if icons:
            molecule_icon(svg, x3 + 88, 462, 0.34)
            molecule_icon(svg, x3 + 225, 462, 0.34, variant=1)
            molecule_icon(svg, x3 + 345, 462, 0.34)
        else:
            svg.text(x3 + w3 / 2, 468, "Decoded molecules", size=18, weight="700")
    arrow(svg, x3 + w3 / 2, 522, x3 + w3 / 2, 542, sw=2.0)
    if icons:
        neural_net(svg, x3 + 104, 690, 0.36)
        latent_scatter(svg, x3 + 285, 672, 105, 46, seed=10)
    if labeled:
        svg.text(x3 + 110, 650, "Chemprop property\nscores", size=16, weight="700", lh=19)
        svg.text(x3 + 300, 650, "Mahalanobis\ngate score", size=16, weight="700", lh=19)
    arrow(svg, x3 + w3 / 2, 722, x3 + w3 / 2, 746, sw=2.0)
    arrow(svg, x3 + w3 / 2, 906, x3 + w3 / 2, 922, sw=2.0)
    svg.rect(x3 + 82, 800, w3 - 164, 86, rx=8, fill=COLORS["purple_fill"], stroke=COLORS["purple"], sw=1.8)
    if labeled:
        svg.text(x3 + w3 / 2, 843, "Reward: multi-objective property score\n+ Mahalanobis gate score + penalties", size=14.5, lh=18)
        if icons:
            line_plot(svg, x3 + 45, 975, 160, 48)
        svg.text(x3 + 302, 990, "PPO-clip updates\nthe policy", size=16, lh=20)
    svg.path(
        f"M {x3 + 370:.2f} 990 L {x3 + 430:.2f} 990 L {x3 + 430:.2f} 285 L {x3 + 378:.2f} 285",
        stroke=COLORS["purple"],
        sw=2.3,
        dash="7 5",
        marker="arrowPurple",
    )

    # Column 4 top output box, evaluation box, and vertical arrow.
    svg.rect(x4 + 20, 205, w4 - 40, 300, rx=10, fill="white", stroke=COLORS["orange"], sw=1.8)
    svg.text(x4 + w4 / 2, 236, "Generated candidate\nmolecules", size=19, weight="700", lh=24)
    if icons:
        molecule_cards(svg, x4 + 54, 285, 190, 158)
    elif labeled:
        svg.text(x4 + w4 / 2, 365, "Output and evaluation", size=17, fill=COLORS["orange"], weight="700")
    arrow(svg, x4 + w4 / 2, 505, x4 + w4 / 2, 552, sw=2.0)
    eval_x, eval_y, eval_w, eval_h = x4 + 20, 570, w4 - 40, 480
    svg.rect(eval_x, eval_y, eval_w, eval_h, rx=10, fill="white", stroke=COLORS["orange"], sw=1.8)
    svg.rect(eval_x, eval_y, eval_w, 58, rx=10, fill=COLORS["orange_header"], stroke="none")
    svg.rect(eval_x, eval_y + 40, eval_w, 18, fill=COLORS["orange_header"], stroke="none")
    svg.text(eval_x + eval_w / 2, eval_y + 31, "Evaluation", size=22, fill="#B72512", weight="700")
    if icons:
        shield_icon(svg, eval_x + 44, eval_y + 105, 0.70)
        ruler_icon(svg, eval_x + 44, eval_y + 210, 0.72)
        bars_icon(svg, eval_x + 44, eval_y + 318, 0.70)
        flask_icon(svg, eval_x + 44, eval_y + 425, 0.70)
    svg.text(eval_x + 86, eval_y + 105, "Generation quality", size=16.5, weight="700", anchor="start")
    svg.text(eval_x + 86, eval_y + 210, "Molecular size control", size=16.5, weight="700", anchor="start")
    svg.text(eval_x + 86, eval_y + 318, "Property optimization", size=16.5, weight="700", anchor="start")
    svg.text(eval_x + 86, eval_y + 425, "Gaussian DFT validation /\nReliability validation", size=16.5, weight="700", anchor="start", lh=20)

    if icons:
        out = outdir / "figure1_layout_icons.svg"
    elif labeled:
        out = outdir / "figure1_layout_labeled.svg"
    else:
        out = outdir / "figure1_layout.svg"
    out.write_text(svg.render(), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--labeled", action="store_true")
    parser.add_argument("--icons", action="store_true")
    args = parser.parse_args()
    print(draw(args.outdir, labeled=args.labeled, icons=args.icons))


if __name__ == "__main__":
    main()
