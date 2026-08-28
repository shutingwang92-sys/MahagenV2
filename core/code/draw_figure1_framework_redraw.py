#!/usr/bin/env python3
"""Redraw the reference Figure 1 as an editable vector SVG."""

from __future__ import annotations

import argparse
import csv
import math
import random
import xml.sax.saxutils as saxutils
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "ckpts" / "rl_35_maha_property_quantity_seed702" / "outputs" / "paper_figs_all"
RL25_DIR = ROOT / "ckpts" / "rl_25_maha_property_quantity"
RL25_RELIABLE_CSV = RL25_DIR / "outputs" / "rl25_clean_reliable_top100_candidates.csv"
RL25_NEUTRAL_CSV = RL25_DIR / "outputs" / "rl25_clean_neutral_singlet_top100_candidates.csv"
OE62_CSV = ROOT / "data" / "opv_selfies_valid_seed42.csv"

W, H = 1800, 1100
FONT = "Arial, Helvetica, DejaVu Sans, sans-serif"

COLORS = {
    "dark": "#111827",
    "muted": "#374151",
    "light_line": "#8A94A6",
    "green": "#287D29",
    "green_fill": "#F6FFF4",
    "green_stroke": "#2D7F2A",
    "blue": "#0B55B1",
    "blue_fill": "#F6FAFF",
    "blue_stroke": "#145EC5",
    "purple": "#55228C",
    "purple_fill": "#FBF7FF",
    "purple_stroke": "#7433A5",
    "orange": "#F06A00",
    "orange_fill": "#FFF8F1",
    "orange_stroke": "#F06A00",
    "node_orange": "#F28E2B",
    "node_blue": "#5B8FD9",
    "node_green": "#6DBB55",
    "node_purple": "#7F4BAE",
    "node_gray": "#E5E7EB",
}

FALLBACK_INPUT_SMILES = [
    "c1csc(-c2nnc(-c3ccncc3)o2)c1",
    "CC/C=C(\\F)S(=O)(=O)c1ccc(C)cc1",
    "O=C(c1ccccc1)c1ccc(SC2=NC=CS2)cc1",
]

FALLBACK_RL25_SMILES = [
    "CC(=O)C=CC=C(C[C@H](C)SSOC=C[C@H](CN)CF)c1cnccc1O",
    "CC(=O)C=Cc1ccccc1C=COC(C)=NC=C[C@H]1C=CSCOCOC1",
    "CCSOCCN=C1OC#CSC1=CC=CCCc1ncccc1C(C)=O",
    "COc1cc2c([nH]cccc1C=CC(C)=O)=CCC=COC=CSC=CC=CN=2",
]


def marker_color(marker: str | None, fallback: str) -> str:
    return {
        "arrowDark": COLORS["dark"],
        "arrowGreen": COLORS["green_stroke"],
        "arrowBlue": COLORS["blue_stroke"],
        "arrowPurple": COLORS["purple_stroke"],
    }.get(marker or "", fallback)


class Svg:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, raw: str) -> None:
        self.parts.append(raw)

    def elem(self, tag: str, attrs: dict[str, object], content: str | None = None) -> None:
        attr = " ".join(f'{k.replace("_", "-")}="{saxutils.escape(str(v))}"' for k, v in attrs.items() if v is not None)
        if content is None:
            self.add(f"<{tag} {attr}/>")
        else:
            self.add(f"<{tag} {attr}>{content}</{tag}>")

    def text(
        self,
        x: float,
        y: float,
        content: str | list[str],
        *,
        size: float = 18,
        fill: str = COLORS["dark"],
        weight: str = "400",
        anchor: str = "middle",
        lh: float | None = None,
        style: str = "",
    ) -> None:
        lines = content.split("\n") if isinstance(content, str) else content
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
                "style": style or None,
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
        opacity: float | None = None,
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
                "opacity": opacity,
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
        draw_x2, draw_y2 = x2, y2
        if marker:
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length > 0:
                ux, uy = dx / length, dy / length
                head_len = max(5.5, sw * 4.2)
                draw_x2 = x2 - ux * head_len * 0.72
                draw_y2 = y2 - uy * head_len * 0.72
        self.elem(
            "line",
            {
                "x1": f"{x1:.2f}",
                "y1": f"{y1:.2f}",
                "x2": f"{draw_x2:.2f}",
                "y2": f"{draw_y2:.2f}",
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linecap": "round",
                "stroke-dasharray": dash,
                "fill": "none",
            },
        )
        if marker:
            self.arrowhead(x1, y1, x2, y2, fill=marker_color(marker, stroke), sw=sw)

    def arrowhead(self, x1: float, y1: float, x2: float, y2: float, *, fill: str, sw: float = 2) -> None:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length == 0:
            return
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        head_len = max(5.5, sw * 4.2)
        head_w = max(5.0, sw * 3.4)
        base_x = x2 - ux * head_len
        base_y = y2 - uy * head_len
        pts = [
            (x2, y2),
            (base_x + px * head_w / 2, base_y + py * head_w / 2),
            (base_x - px * head_w / 2, base_y - py * head_w / 2),
        ]
        self.polygon(pts, fill=fill, stroke=fill, sw=0.2)

    def path(
        self,
        d: str,
        *,
        fill: str = "none",
        stroke: str = COLORS["dark"],
        sw: float = 2,
        dash: str | None = None,
        marker: str | None = None,
        opacity: float | None = None,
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
                "opacity": opacity,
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
        sw: float = 1.4,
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
        stroke: str = COLORS["blue_stroke"],
        sw: float = 1.8,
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
        points: list[tuple[float, float]],
        *,
        fill: str = "none",
        stroke: str = COLORS["dark"],
        sw: float = 1.7,
    ) -> None:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.elem(
            "polygon",
            {
                "points": pts,
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linejoin": "round",
            },
        )

    def polyline(
        self,
        points: list[tuple[float, float]],
        *,
        fill: str = "none",
        stroke: str = COLORS["dark"],
        sw: float = 1.7,
        dash: str | None = None,
        marker: str | None = None,
    ) -> None:
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.elem(
            "polyline",
            {
                "points": pts,
                "fill": fill,
                "stroke": stroke,
                "stroke-width": f"{sw:.2f}",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
                "stroke-dasharray": dash,
            },
        )

    def group(self, content: str, transform: str | None = None) -> None:
        self.elem("g", {"transform": transform}, content)

    def render(self) -> str:
        body = "\n".join(self.parts)
        return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{body}
</svg>
'''


def rounded_box(svg: Svg, x: float, y: float, w: float, h: float, stroke: str, fill: str = "white", rx: float = 10) -> None:
    svg.rect(x, y, w, h, rx=rx, fill=fill, stroke=stroke, sw=1.8)


def arrow(svg: Svg, x1: float, y1: float, x2: float, y2: float, color: str, marker: str, *, sw: float = 2.1, dash: str | None = None) -> None:
    svg.line(x1, y1, x2, y2, stroke=color, sw=sw, dash=dash, marker=marker)


def unique_smiles(items: list[str], fallback: list[str], count: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items + fallback:
        if item and item not in seen:
            out.append(item)
            seen.add(item)
        if len(out) >= count:
            break
    return out


def pick_smiles(path: Path, count: int, *, generated: bool = False) -> list[str]:
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
    except ImportError:
        return []

    if not path.exists():
        return []

    rows: list[tuple[float, str]] = []
    seen: set[str] = set()
    allowed_atomic_nums = {6, 7, 8, 9, 16, 17, 35}
    with path.open(newline="", encoding="utf-8", errors="ignore") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            raw = (row.get("canonical_smiles") or row.get("smiles") or row.get("SMILES") or "").strip()
            if not raw:
                continue
            mol = Chem.MolFromSmiles(raw)
            if mol is None:
                continue
            if any(atom.GetAtomicNum() not in allowed_atomic_nums for atom in mol.GetAtoms()):
                continue
            if sum(atom.GetFormalCharge() for atom in mol.GetAtoms()) != 0:
                continue
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            if smiles in seen:
                continue
            heavy = mol.GetNumHeavyAtoms()
            rings = rdMolDescriptors.CalcNumRings(mol)
            aromatic = rdMolDescriptors.CalcNumAromaticRings(mol)
            rotatable = Descriptors.NumRotatableBonds(mol)
            radicals = Descriptors.NumRadicalElectrons(mol)
            max_ring = max((len(ring) for ring in mol.GetRingInfo().AtomRings()), default=0)
            hetero = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))
            if radicals:
                continue
            if max_ring > 8 or rings > 4 or len(smiles) > 115:
                continue
            if generated:
                if not (18 <= heavy <= 30 and 1 <= rings <= 3 and rotatable <= 10 and 1 <= aromatic <= 3):
                    continue
                try:
                    reward = float(row.get("reward") or 0.0)
                except ValueError:
                    reward = 0.0
                score = (
                    abs(heavy - 26) * 0.55
                    + max(0, rings - 2) * 0.8
                    + rotatable * 0.09
                    + len(smiles) * 0.006
                    - min(aromatic, 2) * 0.35
                    - hetero * 0.04
                    - reward * 0.05
                    + idx * 0.0001
                )
            else:
                if not (10 <= heavy <= 34 and 1 <= rings <= 4 and rotatable <= 9):
                    continue
                score = (
                    abs(heavy - 22) * 0.55
                    + max(0, rings - 2) * 0.45
                    + rotatable * 0.10
                    + len(smiles) * 0.004
                    - min(aromatic, 3) * 0.25
                    - hetero * 0.035
                    + idx * 0.0001
                )
            rows.append((score, smiles))
            seen.add(smiles)
    rows.sort(key=lambda item: item[0])
    return [smiles for _, smiles in rows[:count]]


def figure_smiles() -> tuple[list[str], list[str]]:
    input_smiles = unique_smiles(FALLBACK_INPUT_SMILES, pick_smiles(OE62_CSV, 2), 2)
    generated = pick_smiles(RL25_RELIABLE_CSV, 4, generated=True)
    generated += pick_smiles(RL25_NEUTRAL_CSV, 4, generated=True)
    generated_smiles = unique_smiles(generated, FALLBACK_RL25_SMILES, 4)
    return input_smiles, generated_smiles


def rdkit_molecule(svg: Svg, smiles: str, x: float, y: float, w: float, h: float, *, bond_width: float = 2.0) -> bool:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.Draw import rdMolDraw2D
    except ImportError:
        return False

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mol = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(mol)
    render_w = max(240, int(w * 4))
    render_h = max(160, int(h * 4))
    drawer = rdMolDraw2D.MolDraw2DSVG(render_w, render_h)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.05
    opts.bondLineWidth = bond_width
    opts.minFontSize = 10
    opts.maxFontSize = 22
    opts.addStereoAnnotation = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    raw = drawer.GetDrawingText()
    if "<!-- END OF HEADER -->" in raw:
        body = raw.split("<!-- END OF HEADER -->", 1)[1]
    else:
        body = raw.split(">", 1)[1]
    body = body.rsplit("</svg>", 1)[0].strip()
    scale = min(w / render_w, h / render_h)
    tx = x + (w - render_w * scale) / 2
    ty = y + (h - render_h * scale) / 2
    svg.add(f'<g transform="translate({tx:.2f} {ty:.2f}) scale({scale:.5f})">\n{body}\n</g>')
    return True


def molecule(svg: Svg, cx: float, cy: float, s: float = 1.0, variant: int = 0) -> None:
    ring = [(-36, -8), (-16, -34), (18, -30), (38, -4), (19, 29), (-17, 28)]
    pts = [(cx + x * s, cy + y * s) for x, y in ring]
    for i in range(6):
        svg.line(*pts[i], *pts[(i + 1) % 6], stroke=COLORS["dark"], sw=2.0 * s)
    if variant % 2 == 1:
        pts2 = [(cx + (x + 42) * s, cy + (y - 3) * s) for x, y in ring]
        for i in range(6):
            if i in (0, 5):
                continue
            svg.line(*pts2[i], *pts2[(i + 1) % 6], stroke=COLORS["dark"], sw=1.8 * s)
        svg.line(cx + 38 * s, cy - 4 * s, cx + 56 * s, cy - 31 * s, stroke=COLORS["dark"], sw=1.6 * s)
        svg.line(cx + 19 * s, cy + 29 * s, cx + 61 * s, cy + 26 * s, stroke=COLORS["dark"], sw=1.6 * s)
    svg.line(cx - 36 * s, cy - 8 * s, cx - 63 * s, cy - 26 * s, stroke=COLORS["dark"], sw=1.8 * s)
    svg.line(cx + 38 * s, cy - 4 * s, cx + 66 * s, cy - 22 * s, stroke=COLORS["dark"], sw=1.8 * s)
    svg.line(cx + 19 * s, cy + 29 * s, cx + 33 * s, cy + 55 * s, stroke=COLORS["dark"], sw=1.8 * s)
    svg.text(cx - 68 * s, cy - 29 * s, "O", size=max(8, 13 * s), fill="#D83B2D", weight="700")
    svg.text(cx + 72 * s, cy - 24 * s, "N", size=max(8, 13 * s), fill="#1E5BCD", weight="700")
    svg.text(cx + 36 * s, cy + 61 * s, "S", size=max(8, 13 * s), fill="#B88600", weight="700")
    svg.text(cx - 12 * s, cy - 37 * s, "N", size=max(8, 12 * s), fill="#1E5BCD", weight="700")
    if variant % 3 == 2:
        svg.text(cx + 13 * s, cy + 35 * s, "O", size=max(8, 11 * s), fill="#D83B2D", weight="700")


def molecule_pair(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    molecule(svg, cx - 42 * s, cy, s * 0.72, 0)
    molecule(svg, cx + 52 * s, cy - 3 * s, s * 0.70, 1)
    svg.text(cx, cy + 75 * s, "...", size=21 * s, weight="700")


def graph_icon(svg: Svg, cx: float, cy: float, s: float = 1.0, directed: bool = False) -> None:
    pts = [
        (-62, 4),
        (-36, -55),
        (10, -33),
        (55, -52),
        (64, 10),
        (25, 48),
        (-25, 40),
        (-50, 70),
    ]
    pts = [(cx + x * s, cy + y * s) for x, y in pts]
    edges = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (6, 0), (6, 7), (2, 6)]
    for i, j in edges:
        marker = "arrowDark" if directed and (i + j) % 2 == 0 else None
        svg.line(*pts[i], *pts[j], stroke="#5F6673", sw=1.7 * s, marker=marker)
    fills = [
        COLORS["node_gray"],
        COLORS["node_blue"],
        COLORS["node_orange"],
        COLORS["node_gray"],
        COLORS["node_blue"],
        COLORS["node_green"],
        COLORS["node_gray"],
        COLORS["node_gray"],
    ]
    for (x, y), fill in zip(pts, fills):
        svg.circle(x, y, 11 * s, fill=fill, stroke=COLORS["dark"], sw=1.2 * s)


def latent_plot(
    svg: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    seed: int = 1,
    *,
    label_axes: bool = True,
    outliers: bool = False,
) -> None:
    rng = random.Random(seed)
    svg.line(x + 20, y + h - 25, x + w - 16, y + h - 25, stroke=COLORS["dark"], sw=1.6)
    svg.line(x + 20, y + h - 25, x + 20, y + 12, stroke=COLORS["dark"], sw=1.6)
    if label_axes:
        svg.text(x + w - 5, y + h - 12, "z1", size=15, anchor="start")
        svg.text(x + 3, y + 12, "z2", size=15, anchor="end")
    n_inner = 175 if outliers else 150
    for _ in range(n_inner):
        u = rng.gauss(0, 1.0)
        v = 0.48 * u + rng.gauss(0, 0.56)
        px = x + w * 0.53 + u * w * 0.145
        py = y + h * 0.52 - v * h * 0.18
        if x + 24 < px < x + w - 18 and y + 16 < py < y + h - 28:
            svg.circle(px, py, 1.5, fill=COLORS["blue_stroke"], stroke="none", opacity=0.9)
    if outliers:
        for ox, oy in [
            (0.22, 0.19), (0.28, 0.15), (0.34, 0.14), (0.41, 0.16),
            (0.49, 0.15), (0.57, 0.16), (0.66, 0.15), (0.75, 0.17),
            (0.83, 0.22), (0.89, 0.30), (0.92, 0.39), (0.91, 0.49),
            (0.88, 0.58), (0.84, 0.67), (0.77, 0.75), (0.68, 0.80),
            (0.58, 0.84), (0.48, 0.83), (0.39, 0.79), (0.31, 0.73),
            (0.25, 0.64), (0.21, 0.54), (0.22, 0.43), (0.24, 0.32),
            (0.31, 0.25), (0.39, 0.27), (0.71, 0.27), (0.80, 0.35),
            (0.80, 0.57), (0.71, 0.69), (0.45, 0.70), (0.35, 0.60),
        ]:
            svg.circle(x + w * ox, y + h * oy, 2.0, fill=COLORS["blue_stroke"], stroke="none", opacity=0.95)
    svg.ellipse(x + w * 0.55, y + h * 0.52, w * 0.30, h * 0.18, stroke=COLORS["blue_stroke"], sw=1.8, dash="5 4", rotate=-26)
    svg.ellipse(x + w * 0.55, y + h * 0.52, w * 0.42, h * 0.25, stroke=COLORS["blue_stroke"], sw=1.4, dash="5 4", rotate=-26, opacity=0.7)


def neural_net(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    layers = [
        [(-58, -52), (-58, -18), (-58, 18), (-58, 52)],
        [(-12, -45), (-12, -15), (-12, 15), (-12, 45)],
        [(34, -35), (34, 0), (34, 35)],
        [(76, -22), (76, 22)],
    ]
    pts_layers = [[(cx + x * s, cy + y * s) for x, y in layer] for layer in layers]
    for left, right in zip(pts_layers[:-1], pts_layers[1:]):
        for p in left:
            for q in right:
                svg.line(*p, *q, stroke="#B8C0CC", sw=0.9 * s)
    for li, layer in enumerate(pts_layers):
        for p in layer:
            fill = "#C9DCFF" if li == 0 else "white"
            svg.circle(*p, 9.5 * s, fill=fill, stroke=COLORS["dark"], sw=1.1 * s)


def token_row(svg: Svg, x: float, y: float, tokens: list[str], *, bw: float = 42, bh: float = 29, gap: float = 8, stroke: str = COLORS["purple_stroke"], size: float = 16) -> None:
    for i, tok in enumerate(tokens):
        bx = x + i * (bw + gap)
        svg.rect(bx, y, bw, bh, rx=5, fill="white", stroke=stroke, sw=1.4)
        svg.text(bx + bw / 2, y + bh / 2 + 1, tok, size=size, fill=COLORS["dark"])


def funnel(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    pts = [
        (cx - 28 * s, cy - 24 * s),
        (cx + 28 * s, cy - 24 * s),
        (cx + 11 * s, cy + 2 * s),
        (cx + 9 * s, cy + 36 * s),
        (cx - 9 * s, cy + 27 * s),
        (cx - 11 * s, cy + 2 * s),
    ]
    svg.polygon(pts, fill="#F7FFF2", stroke=COLORS["green_stroke"], sw=4 * s)


def line_plot(svg: Svg, x: float, y: float, w: float, h: float) -> None:
    svg.line(x, y + h, x + w, y + h, stroke=COLORS["dark"], sw=1.4, dash="5 5")
    pts = [
        (x + 8, y + h - 20),
        (x + 30, y + h - 42),
        (x + 58, y + h - 30),
        (x + 86, y + h - 8),
        (x + 118, y + h - 25),
        (x + 152, y + h - 58),
    ]
    svg.polyline(pts, stroke=COLORS["purple"], sw=2.4)
    for p in pts:
        svg.circle(*p, 4, fill=COLORS["purple"], stroke="white", sw=0.8)


def shield_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    d = (
        f"M {cx:.2f} {cy - 32*s:.2f} "
        f"L {cx + 28*s:.2f} {cy - 20*s:.2f} "
        f"L {cx + 22*s:.2f} {cy + 17*s:.2f} "
        f"Q {cx:.2f} {cy + 42*s:.2f} {cx - 22*s:.2f} {cy + 17*s:.2f} "
        f"L {cx - 28*s:.2f} {cy - 20*s:.2f} Z"
    )
    svg.path(d, fill="#65A844", stroke=COLORS["green_stroke"], sw=1.6)
    svg.path(f"M {cx - 13*s:.2f} {cy:.2f} L {cx - 3*s:.2f} {cy + 12*s:.2f} L {cx + 16*s:.2f} {cy - 13*s:.2f}", stroke="white", sw=4 * s)


def ruler_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    x, y, w, h = cx - 34 * s, cy - 8 * s, 68 * s, 16 * s
    content = []
    tmp = Svg()
    tmp.rect(x, y, w, h, rx=2 * s, fill="white", stroke=COLORS["dark"], sw=1.3 * s)
    for i in range(1, 7):
        tx = x + i * w / 8
        tmp.line(tx, y, tx, y + (8 if i % 2 else 12) * s, stroke=COLORS["dark"], sw=0.9 * s)
    content.extend(tmp.parts)
    svg.group("\n".join(content), transform=f"rotate(-45 {cx:.2f} {cy:.2f})")


def bars_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    heights = [16, 26, 42]
    colors = ["#E84A5F", "#4D96FF", "#6DBB55"]
    for i, h in enumerate(heights):
        x = cx - 28 * s + i * 22 * s
        svg.rect(x, cy + 28 * s - h * s, 10 * s, h * s, rx=1, fill=colors[i], stroke=COLORS["dark"], sw=1.0 * s)
    svg.line(cx - 36 * s, cy + 30 * s, cx + 38 * s, cy + 30 * s, stroke=COLORS["dark"], sw=1.1 * s, marker="arrowDark")
    svg.line(cx - 36 * s, cy + 30 * s, cx + 30 * s, cy - 34 * s, stroke=COLORS["dark"], sw=1.1 * s, marker="arrowDark")


def flask_icon(svg: Svg, cx: float, cy: float, s: float = 1.0) -> None:
    d = (
        f"M {cx - 11*s:.2f} {cy - 36*s:.2f} L {cx + 11*s:.2f} {cy - 36*s:.2f} "
        f"L {cx + 4*s:.2f} {cy - 6*s:.2f} "
        f"L {cx + 31*s:.2f} {cy + 37*s:.2f} "
        f"L {cx - 31*s:.2f} {cy + 37*s:.2f} "
        f"L {cx - 4*s:.2f} {cy - 6*s:.2f} Z"
    )
    svg.path(d, fill="#F9FAFB", stroke=COLORS["dark"], sw=1.6 * s)
    svg.path(
        f"M {cx - 18*s:.2f} {cy + 22*s:.2f} Q {cx:.2f} {cy + 8*s:.2f} {cx + 18*s:.2f} {cy + 22*s:.2f} "
        f"L {cx + 25*s:.2f} {cy + 33*s:.2f} L {cx - 25*s:.2f} {cy + 33*s:.2f} Z",
        fill="#A3C75B",
        stroke="none",
    )


def draw(outdir: Path) -> tuple[Path, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    svg = Svg()
    input_smiles, generated_smiles = figure_smiles()
    svg.rect(0, 0, W, H, fill="white", stroke="none")

    # Title, split like the reference while preserving the requested wording.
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

    headers = [
        (x1, w1, COLORS["green"], "1. Input data"),
        (x2, w2, COLORS["blue"], "2. Offline training"),
        (x3, w3, COLORS["purple"], "3. RL generation"),
        (x4, w4, COLORS["orange"], "4. Output and evaluation"),
    ]
    for x, w, c, t in headers:
        svg.rect(x, y_header, w, h_header, rx=8, fill=c, stroke=c, sw=1)
        header_size = 21.0 if t.startswith("4.") else 23
        svg.text(x + w / 2, y_header + h_header / 2 + 1, t, size=header_size, fill="white", weight="700")

    svg.rect(x1, y_panel, w1, h_panel, rx=10, fill=COLORS["green_fill"], stroke=COLORS["green_stroke"], sw=2)
    svg.rect(x2, y_panel, w2, h_panel, rx=10, fill=COLORS["blue_fill"], stroke=COLORS["blue_stroke"], sw=2)
    svg.rect(x3, y_panel, w3, h_panel, rx=10, fill=COLORS["purple_fill"], stroke=COLORS["purple_stroke"], sw=2)
    svg.rect(x4, y_panel, w4, h_panel, rx=10, fill=COLORS["orange_fill"], stroke=COLORS["orange_stroke"], sw=2)

    # Column 1: Input data.
    svg.text(x1 + w1 / 2, 225, "OE62 molecular dataset", size=19, weight="700")
    rdkit_molecule(svg, input_smiles[0], x1 + 16, 238, 130, 132, bond_width=2.1)
    rdkit_molecule(svg, input_smiles[1], x1 + 148, 238, 122, 132, bond_width=2.1)
    svg.text(x1 + w1 / 2, 381, "...", size=17.2, weight="700")
    arrow(svg, x1 + w1 / 2, 397, x1 + w1 / 2, 435, COLORS["dark"], "arrowDark", sw=1.9)
    svg.text(x1 + w1 / 2, 465, "Data cleaning\n& filtering", size=20, weight="700", lh=24)
    funnel(svg, x1 + w1 / 2, 535, 0.78)
    arrow(svg, x1 + w1 / 2, 585, x1 + w1 / 2, 635, COLORS["dark"], "arrowDark", sw=1.9)
    svg.text(x1 + w1 / 2, 675, "Convert to\nmolecular graphs\nand SELFIES", size=20, weight="700", lh=24)
    graph_icon(svg, x1 + w1 / 2, 785, 0.72, directed=True)
    svg.text(x1 + 24, 905, "[C][=C][C][N][C][Ring1]", size=18, fill=COLORS["green"], weight="700", anchor="start")
    svg.text(x1 + 24, 936, "[Branch1][C][=O]...", size=18, fill=COLORS["green"], weight="700", anchor="start")
    svg.text(x1 + w1 / 2, 990, "...", size=23, weight="700")

    # Inter-column arrows.
    arrow(svg, x1 + w1, 545, x2 - 5, 545, COLORS["dark"], "arrowDark", sw=2.0)
    arrow(svg, x2 + w2, 545, x3 - 5, 545, COLORS["dark"], "arrowDark", sw=2.0)
    arrow(svg, x3 + w3, 545, x4 - 5, 545, COLORS["dark"], "arrowDark", sw=2.0)

    # Column 2: Offline training.
    svg.text(x2 + w2 / 2, 225, "2.1  GAT encoder with VGAE latent modeling", size=20, fill=COLORS["blue"], weight="700")
    graph_icon(svg, x2 + 95, 318, 0.72, directed=True)
    arrow(svg, x2 + 180, 318, x2 + 250, 318, COLORS["dark"], "arrowDark", sw=2)
    svg.text(x2 + 214, 296, "GAT", size=18, weight="700")
    latent_plot(svg, x2 + 270, 250, 190, 160, seed=4, outliers=True)
    svg.text(x2 + 492, 323, "VGAE\nlatent\nspace", size=15.5, weight="700", lh=17)
    svg.line(x2 + 14, 445, x2 + w2 - 14, 445, stroke=COLORS["blue_stroke"], sw=1.6, dash="4 4")

    svg.text(x2 + w2 / 2, 488, "2.2  Mahalanobis-distance confidence gate", size=20, fill=COLORS["blue"], weight="700")
    latent_plot(svg, x2 + 48, 530, 230, 150, seed=7, outliers=True)
    svg.text(x2 + 385, 555, "Mahalanobis\nconfidence region", size=18, weight="500", lh=22)
    arrow(svg, x2 + 292, 610, x2 + 355, 610, COLORS["dark"], "arrowDark", sw=2)
    rounded_box(svg, x2 + 365, 585, 140, 78, COLORS["blue_stroke"], "#FFFFFF", rx=10)
    svg.text(x2 + 435, 615, "Gate score\ng ∈ [0,1]", size=18, weight="500", lh=24)
    svg.line(x2 + 14, 720, x2 + w2 - 14, 720, stroke=COLORS["blue_stroke"], sw=1.6, dash="4 4")

    bx1, by, bw, bh = x2 + 12, 750, 270, 280
    bx2, bw2 = x2 + 292, 241
    rounded_box(svg, bx1, by, bw, bh, COLORS["blue_stroke"], "#FFFFFF", rx=8)
    rounded_box(svg, bx2, by, bw2, bh, COLORS["blue_stroke"], "#FFFFFF", rx=8)
    svg.text(bx1 + bw / 2, by + 27, "2.3  Chemprop property\npredictors", size=15, fill=COLORS["blue"], weight="700", lh=17)
    neural_net(svg, bx1 + 78, by + 128, 0.78)
    outputs = [("HOMO", COLORS["node_blue"]), ("Gap", COLORS["node_orange"]), ("MolMR", COLORS["node_green"]), ("LogP", COLORS["node_purple"])]
    for i, (name, col) in enumerate(outputs):
        yy = by + 82 + i * 38
        svg.line(bx1 + 150, yy, bx1 + 178, yy, stroke=COLORS["dark"], sw=1.4)
        svg.circle(bx1 + 183, yy, 7, fill=col, stroke=COLORS["dark"], sw=1)
        svg.text(bx1 + 202, yy + 1, name, size=17, anchor="start")
    svg.text(bx1 + bw / 2, by + 240, "(Pretrained)", size=17)

    svg.text(bx2 + bw2 / 2, by + 32, "2.4  Transformer generator\n(pretraining)", size=15.5, fill=COLORS["blue"], weight="700", lh=18)
    token_row(svg, bx2 + 18, by + 78, ["[C]", "[=C]", "[C]", "...", "[EOS]"], bw=35, bh=24, gap=8, stroke=COLORS["blue_stroke"], size=13)
    for i in range(5):
        tx = bx2 + 35 + i * 43
        svg.line(tx, by + 126, tx, by + 105, stroke=COLORS["dark"], sw=1.2, marker="arrowDark")
    rounded_box(svg, bx2 + 20, by + 128, bw2 - 40, 60, COLORS["blue_stroke"], "#EFF6FF", rx=8)
    svg.text(bx2 + bw2 / 2, by + 158, "Transformer", size=19, weight="700")
    rounded_box(svg, bx2 + 22, by + 196, bw2 - 44, 28, "#E38A22", "#FFF5EA", rx=6)
    svg.text(bx2 + bw2 / 2, by + 210, "Positional encoding", size=14)
    for i, lab in enumerate(["z1", "z2"]):
        xz = bx2 + 35 + i * 72
        for j in range(3):
            svg.rect(xz + j * 14, by + 232, 12, 16, rx=1, fill="#CFE0FF", stroke=COLORS["blue_stroke"], sw=0.85)
        svg.text(xz + 20, by + 255, lab, size=12)
    svg.text(bx2 + bw2 - 34, by + 240, "...", size=18)
    svg.text(bx2 + bw2 / 2, by + 273, "Initial policy", size=14.5)

    # Column 3: RL generation.
    spx, spw = x3 + 14, w3 - 28
    subpanels = [
        (spx, 198, spw, 155),
        (spx, 372, spw, 150),
        (spx, 542, spw, 180),
        (spx, 746, spw, 160),
        (spx, 922, spw, 112),
    ]
    for x, y, w, h in subpanels:
        rounded_box(svg, x, y, w, h, COLORS["purple_stroke"], "#FFFFFF", rx=8)
    svg.text(x3 + w3 / 2, 226, "3.1  Transformer policy\ngenerates SELFIES", size=19, fill=COLORS["purple"], weight="700", lh=22)
    rounded_box(svg, x3 + 80, 264, w3 - 160, 58, COLORS["purple_stroke"], "#FAF7FF", rx=8)
    svg.text(x3 + w3 / 2, 293, "Transformer policy\n(step-by-step)", size=17, lh=20)
    toks = ["[C]", "[=C]", "[C]", "...", "[EOS]"]
    xs = [x3 + 82, x3 + 132, x3 + 184, x3 + 238, x3 + 308]
    for x, tok in zip(xs, toks):
        svg.text(x, 342, tok, size=16)
        svg.line(x, 326, x, 308, stroke=COLORS["dark"], sw=1.3, marker="arrowDark")
    arrow(svg, x3 + w3 / 2, 353, x3 + w3 / 2, 372, COLORS["dark"], "arrowDark", sw=2)

    svg.text(x3 + w3 / 2, 398, "3.2  Decode to molecules", size=20, fill=COLORS["purple"], weight="700")
    rdkit_molecule(svg, generated_smiles[0], x3 + 38, 424, 118, 72, bond_width=1.8)
    rdkit_molecule(svg, generated_smiles[1], x3 + 166, 424, 118, 72, bond_width=1.8)
    rdkit_molecule(svg, generated_smiles[2], x3 + 294, 424, 118, 72, bond_width=1.8)
    arrow(svg, x3 + w3 / 2, 522, x3 + w3 / 2, 542, COLORS["dark"], "arrowDark", sw=2)

    svg.text(x3 + w3 / 2, 568, "3.3  Evaluate molecules", size=20, fill=COLORS["purple"], weight="700")
    rounded_box(svg, x3 + 38, 594, 168, 116, "#B8B8B8", "#FFFFFF", rx=8)
    svg.text(x3 + 122, 617, "Chemprop\nproperty scores", size=15, weight="700", lh=18)
    for i, (name, col) in enumerate(outputs):
        yy = 646 + i * 19
        svg.circle(x3 + 66, yy, 6, fill=col, stroke=COLORS["dark"], sw=0.8)
        svg.text(x3 + 84, yy + 1, name, size=14, anchor="start")
    svg.text(x3 + 225, 656, "+", size=34)
    svg.text(x3 + 320, 619, "Mahalanobis\ngate score", size=16, weight="700", lh=19)
    rounded_box(svg, x3 + 286, 650, 112, 52, COLORS["blue_stroke"], "#FFFFFF", rx=8)
    svg.text(x3 + 342, 676, "g ∈ [0,1]", size=17)
    arrow(svg, x3 + w3 / 2, 722, x3 + w3 / 2, 746, COLORS["dark"], "arrowDark", sw=2)

    svg.text(x3 + w3 / 2, 773, "3.4  Compute reward", size=20, fill=COLORS["purple"], weight="700")
    rounded_box(svg, x3 + 82, 800, w3 - 164, 86, COLORS["purple_stroke"], "#FAF7FF", rx=8)
    svg.text(
        x3 + w3 / 2,
        843,
        [
            "Reward: multi-objective",
            "property score + Mahalanobis",
            "gate score + uniqueness bonus",
            "− duplicate / length / heavy-atom penalties",
        ],
        size=14.5,
        lh=18,
    )
    arrow(svg, x3 + w3 / 2, 906, x3 + w3 / 2, 922, COLORS["dark"], "arrowDark", sw=2)

    svg.text(x3 + 125, 950, "3.5  PPO-clip update", size=18, fill=COLORS["purple"], weight="700")
    line_plot(svg, x3 + 38, 982, 170, 44)
    svg.text(x3 + 300, 997, "PPO-clip updates\nthe policy", size=16, lh=20)
    # Curved/elbow feedback arrow back to the policy.
    fb = f"M {x3 + 350:.2f} 990 L {x3 + 442:.2f} 990 L {x3 + 442:.2f} 285 L {x3 + 370:.2f} 285"
    svg.path(fb, stroke=COLORS["purple"], sw=2.0, dash="6 5", marker="arrowPurple")
    svg.arrowhead(x3 + 442, 285, x3 + 370, 285, fill=COLORS["purple_stroke"], sw=2.0)

    # Column 4: Output and evaluation.
    rounded_box(svg, x4 + 20, 205, w4 - 40, 300, COLORS["orange_stroke"], "#FFFFFF", rx=10)
    svg.text(x4 + w4 / 2, 236, "Generated candidate\nmolecules", size=19, weight="700", lh=24)
    svg.rect(x4 + 46, 304, 214, 172, rx=12, fill="#FFFFFF", stroke="#9CA3AF", sw=1.2, opacity=0.9)
    svg.rect(x4 + 34, 286, 214, 172, rx=12, fill="#FFFFFF", stroke="#9CA3AF", sw=1.2)
    rdkit_molecule(svg, generated_smiles[3], x4 + 50, 324, 182, 118, bond_width=1.9)
    arrow(svg, x4 + w4 / 2, 505, x4 + w4 / 2, 552, COLORS["dark"], "arrowDark", sw=2.2)

    eval_x, eval_y, eval_w, eval_h = x4 + 20, 570, w4 - 40, 480
    rounded_box(svg, eval_x, eval_y, eval_w, eval_h, COLORS["orange_stroke"], "#FFFFFF", rx=10)
    svg.rect(eval_x, eval_y, eval_w, 58, rx=10, fill="#FFF0E2", stroke="none")
    svg.rect(eval_x, eval_y + 40, eval_w, 18, rx=0, fill="#FFF0E2", stroke="none")
    svg.text(eval_x + eval_w / 2, eval_y + 31, "Evaluation", size=22, fill="#B72512", weight="700")

    item_y = [eval_y + 105, eval_y + 210, eval_y + 318, eval_y + 425]
    shield_icon(svg, eval_x + 43, item_y[0], 0.72)
    ruler_icon(svg, eval_x + 43, item_y[1], 0.62)
    bars_icon(svg, eval_x + 43, item_y[2], 0.60)
    flask_icon(svg, eval_x + 43, item_y[3], 0.60)
    eval_text = [
        ("Generation quality", "(Validity, Uniqueness,\nNovelty, Scaffold novelty)"),
        ("Molecular size control", "(SELFIES length,\nHeavy-atom count)"),
        ("Property optimization", "(HOMO, Gap,\nMolMR, LogP)"),
        ("Gaussian DFT\nvalidation /\nReliability validation", "(RDKit, MolMR)"),
    ]
    for i, (y, (title, body)) in enumerate(zip(item_y, eval_text)):
        text_x = eval_x + 78
        title_size = 14.7 if i < 3 else 14.0
        body_size = 14.2 if i < 3 else 14.2
        title_lh = 18 if i < 3 else 16
        svg.text(text_x, y - 18, title, size=title_size, weight="700", anchor="start", lh=title_lh)
        svg.text(text_x, y + 25, body, size=body_size, anchor="start", lh=18)

    out_svg = outdir / "figure1_framework_redraw.svg"
    out_png = outdir / "figure1_framework_redraw.png"
    out_svg.write_text(svg.render(), encoding="utf-8")
    return out_svg, out_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    out_svg, out_png = draw(args.outdir)
    print(out_svg)
    print(out_png)


if __name__ == "__main__":
    main()
