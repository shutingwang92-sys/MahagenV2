#!/usr/bin/env python3
"""Draw a clean editable-vector Figure 1 framework schematic."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "ckpts" / "rl_35_maha_property_quantity_seed702" / "outputs" / "paper_figs_all"


def setup_style() -> None:
    font_path = Path(__file__).resolve().parent / "arial.ttf"
    if font_path.exists():
        fm.fontManager.addfont(str(font_path))
        prop = fm.FontProperties(fname=str(font_path))
        plt.rcParams["font.sans-serif"] = [prop.get_name(), "Arial", "Helvetica", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def draw_figure(outdir: Path) -> list[Path]:
    setup_style()
    outdir.mkdir(parents=True, exist_ok=True)

    width, height = 1800, 1000
    fig = plt.figure(figsize=(18, 10), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    ax.set_facecolor("white")

    colors = {
        "green": "#6FAE73",
        "green_fill": "#EEF7EF",
        "green_edge": "#5B9B60",
        "blue": "#5A8FC9",
        "blue_fill": "#EEF5FC",
        "blue_edge": "#4A7DB4",
        "purple": "#8B6DB5",
        "purple_fill": "#F4F0FA",
        "purple_edge": "#7A5EA5",
        "orange": "#D99A5B",
        "orange_fill": "#FFF3E8",
        "orange_edge": "#C88445",
        "dark": "#1F2430",
        "muted": "#596171",
        "line": "#6B7280",
        "box": "#FFFFFF",
        "gray": "#D6DAE0",
    }

    def round_box(x, y, w, h, *, fc="white", ec="#D6DAE0", lw=1.6, radius=16, z=2):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={radius}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=z,
        )
        ax.add_patch(patch)
        return patch

    def label(x, y, text, *, size=16, color=None, weight="normal", ha="center", va="center", z=20, linespacing=1.08):
        ax.text(
            x,
            y,
            text,
            fontsize=size,
            color=color or colors["dark"],
            fontweight=weight,
            ha=ha,
            va=va,
            linespacing=linespacing,
            zorder=z,
        )

    def arrow(start, end, *, color=None, lw=2.0, ms=18, rad=0.0, z=10):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=ms,
                linewidth=lw,
                color=color or colors["line"],
                shrinkA=4,
                shrinkB=4,
                connectionstyle=f"arc3,rad={rad}",
                zorder=z,
            )
        )

    def small_box(x, y, w, h, title, body=None, *, edge="#D6DAE0", fill="white", title_size=15, body_size=11):
        round_box(x, y, w, h, fc=fill, ec=edge, lw=1.4, radius=12)
        label(x + w / 2, y + (h * 0.42 if body else h / 2), title, size=title_size, weight="bold")
        if body:
            label(x + w / 2, y + h * 0.70, body, size=body_size, color=colors["muted"], linespacing=1.05)

    def panel(x, y, w, h, header, fill, edge, title_color, *, header_size=17, linespacing=0.96):
        round_box(x, y, w, h, fc=fill, ec=edge, lw=2.0, radius=18, z=1)
        round_box(x, y, w, 54, fc=title_color, ec=title_color, lw=0, radius=18, z=3)
        ax.add_patch(Rectangle((x, y + 36), w, 18, facecolor=title_color, edgecolor="none", zorder=3))
        label(x + w / 2, y + 28, header, size=header_size, color="white", weight="bold", z=4, linespacing=linespacing)

    def icon_box(x, y, w, h, title, *, edge, title_y=31, title_size=14):
        round_box(x, y, w, h, fc="white", ec=edge, lw=1.4, radius=12)
        label(x + w / 2, y + title_y, title, size=title_size, weight="bold", linespacing=1.0)

    def molecule_icon(cx, cy, s=1.0):
        # Small hetero-atom-rich schematic, intentionally simple and readable.
        ring = np.array(
            [[-34, -4], [-18, -30], [14, -28], [32, -2], [16, 27], [-18, 28]], dtype=float
        ) * s
        ring[:, 0] += cx
        ring[:, 1] += cy
        for i in range(6):
            p, q = ring[i], ring[(i + 1) % 6]
            ax.plot([p[0], q[0]], [p[1], q[1]], color=colors["dark"], lw=2.0 * s, zorder=8)
        # substituents
        ax.plot([cx + 32 * s, cx + 64 * s], [cy - 2 * s, cy - 20 * s], color=colors["dark"], lw=1.8 * s, zorder=8)
        ax.plot([cx - 34 * s, cx - 67 * s], [cy - 4 * s, cy - 24 * s], color=colors["dark"], lw=1.8 * s, zorder=8)
        ax.plot([cx + 16 * s, cx + 34 * s], [cy + 27 * s, cy + 54 * s], color=colors["dark"], lw=1.8 * s, zorder=8)
        label(cx - 73 * s, cy - 27 * s, "O", size=max(8, int(11 * s)), color="#D84A3A", weight="bold")
        label(cx + 70 * s, cy - 23 * s, "N", size=max(8, int(11 * s)), color="#2E65C8", weight="bold")
        label(cx + 38 * s, cy + 59 * s, "S", size=max(8, int(11 * s)), color="#B98A00", weight="bold")
        label(cx - 16 * s, cy - 34 * s, "N", size=max(8, int(10 * s)), color="#2E65C8", weight="bold")

    def graph_icon(cx, cy, s=1.0):
        pts = np.array([[-42, 5], [-20, -38], [18, -30], [44, 5], [18, 38], [-22, 30]], dtype=float) * s
        pts[:, 0] += cx
        pts[:, 1] += cy
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4), (2, 5)]
        for i, j in edges:
            ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=colors["line"], lw=1.7 * s, zorder=8)
        node_cols = ["#DDE1E6", "#6EA0D7", "#E89A4A", "#DDE1E6", "#79B85C", "#DDE1E6"]
        for (px, py), col in zip(pts, node_cols):
            ax.add_patch(Circle((px, py), 11 * s, facecolor=col, edgecolor=colors["dark"], lw=1.1 * s, zorder=9))

    def token_boxes(x, y, tokens, *, box_w=42, box_h=28, gap=8, size=11, edge="#C7CCD3"):
        for i, tok in enumerate(tokens):
            bx = x + i * (box_w + gap)
            round_box(bx, y, box_w, box_h, fc="white", ec=edge, lw=1.1, radius=6, z=7)
            label(bx + box_w / 2, y + box_h / 2, tok, size=size, color=colors["dark"])

    def nn_icon(cx, cy, s=1.0):
        layers = [
            [(cx - 50 * s, cy - 36 * s), (cx - 50 * s, cy), (cx - 50 * s, cy + 36 * s)],
            [(cx, cy - 50 * s), (cx, cy - 17 * s), (cx, cy + 17 * s), (cx, cy + 50 * s)],
            [(cx + 52 * s, cy - 30 * s), (cx + 52 * s, cy + 30 * s)],
        ]
        for left, right in zip(layers[:-1], layers[1:]):
            for p in left:
                for q in right:
                    ax.plot([p[0], q[0]], [p[1], q[1]], color="#C6CBD3", lw=0.9 * s, zorder=6)
        for li, layer in enumerate(layers):
            for p in layer:
                fill = "#E8F1FB" if li == 1 else "white"
                ax.add_patch(Circle(p, 9.5 * s, facecolor=fill, edgecolor=colors["dark"], lw=1.1 * s, zorder=8))

    def latent_space(x, y, w, h):
        rng = np.random.default_rng(12)
        pts = rng.normal(size=(150, 2))
        pts[:, 1] = 0.45 * pts[:, 0] + 0.35 * pts[:, 1]
        px = x + w * (0.50 + 0.19 * pts[:, 0])
        py = y + h * (0.53 - 0.21 * pts[:, 1])
        ax.scatter(px, py, s=10, color=colors["blue"], alpha=0.75, zorder=7)
        ax.add_patch(Ellipse((x + w * 0.52, y + h * 0.52), w * 0.72, h * 0.42, angle=-23, fill=False, ec=colors["blue_edge"], lw=1.8, ls="--", zorder=8))
        ax.plot([x + 18, x + 18], [y + h - 20, y + 18], color=colors["dark"], lw=1.6, zorder=8)
        ax.plot([x + 18, x + w - 18], [y + h - 20, y + h - 20], color=colors["dark"], lw=1.6, zorder=8)
        label(x + w - 12, y + h - 2, "z1", size=12, ha="left")
        label(x + 8, y + 10, "z2", size=12, ha="right")

    # Title
    label(
        width / 2,
        54,
        "Figure 1. Mahalanobis-gated GAT–Transformer–PPO framework for OE62 molecular generation",
        size=22,
        weight="bold",
    )

    # Panel geometry
    top = 125
    panel_h = 815
    xa, wa = 65, 350
    xb, wb = 455, 410
    xc, wc = 905, 500
    xd, wd = 1445, 300

    panel(xa, top, wa, panel_h, "1. Input and representation", colors["green_fill"], colors["green_edge"], colors["green"], header_size=16)
    panel(xb, top, wb, panel_h, "2. Latent-space confidence\nmodeling", colors["blue_fill"], colors["blue_edge"], colors["blue"], header_size=14)
    panel(xc, top, wc, panel_h, "3. Reinforcement-learning generation", colors["purple_fill"], colors["purple_edge"], colors["purple"], header_size=16)
    panel(xd, top, wd, panel_h, "4. Output and validation", colors["orange_fill"], colors["orange_edge"], colors["orange"], header_size=16)

    # Panel A
    icon_box(xa + 38, 210, 274, 118, "OE62 molecular dataset", edge=colors["green_edge"], title_size=14)
    molecule_icon(xa + 175, 286, 0.52)
    arrow((xa + 175, 330), (xa + 175, 390), color=colors["green_edge"])
    small_box(xa + 55, 392, 240, 72, "Data preprocessing", edge=colors["green_edge"], title_size=14)
    arrow((xa + 175, 467), (xa + 175, 575), color=colors["green_edge"])
    ax.plot([xa + 175, xa + 102], [575, 575], color=colors["green_edge"], lw=1.8, zorder=8)
    ax.plot([xa + 175, xa + 248], [575, 575], color=colors["green_edge"], lw=1.8, zorder=8)
    arrow((xa + 102, 575), (xa + 102, 610), color=colors["green_edge"], ms=14)
    arrow((xa + 248, 575), (xa + 248, 610), color=colors["green_edge"], ms=14)
    icon_box(xa + 35, 615, 135, 190, "Molecular\ngraphs", edge=colors["green_edge"], title_y=41, title_size=13)
    graph_icon(xa + 102, 745, 0.58)
    icon_box(xa + 190, 615, 135, 190, "SELFIES\nsequences", edge=colors["green_edge"], title_y=41, title_size=13)
    token_boxes(xa + 206, 712, ["[C]", "[=C]"], box_w=43, box_h=26, gap=7, size=10, edge=colors["green_edge"])
    token_boxes(xa + 206, 748, ["[O]", "[Ring]"], box_w=43, box_h=26, gap=7, size=9, edge=colors["green_edge"])

    # Panel B
    icon_box(xb + 32, 220, 155, 130, "GAT–VGAE\nencoder", edge=colors["blue_edge"], title_y=38, title_size=13)
    graph_icon(xb + 110, 310, 0.55)
    arrow((xb + 188, 283), (xb + 220, 283), color=colors["blue_edge"])
    latent_space(xb + 220, 215, 165, 150)
    label(xb + 303, 386, "Latent chemical space", size=13, color=colors["muted"])
    arrow((xb + 303, 406), (xb + 303, 505), color=colors["blue_edge"])
    round_box(xb + 47, 510, 316, 190, fc="white", ec=colors["blue_edge"], lw=1.4, radius=12)
    label(xb + 205, 548, "Mahalanobis confidence gate", size=15, weight="bold")
    label(xb + 205, 603, "d_M(z) = sqrt((z - μ)^T Σ^(-1) (z - μ))", size=10.5)
    round_box(xb + 132, 635, 146, 42, fc="#F8FBFF", ec=colors["blue_edge"], lw=1.4, radius=10)
    label(xb + 205, 656, "Gate score g(z)", size=13, weight="bold", color=colors["blue_edge"])

    # Panel C
    box_x = xc + 60
    box_w = wc - 120
    y0 = 205
    h0 = 62
    small_box(box_x, y0, box_w, h0, "Transformer policy", edge=colors["purple_edge"], title_size=15)
    arrow((box_x + box_w / 2, y0 + h0), (box_x + box_w / 2, 305), color=colors["purple_edge"])
    icon_box(box_x, 310, box_w, 82, "Generated SELFIES", edge=colors["purple_edge"], title_y=28, title_size=15)
    token_boxes(box_x + 55, 354, ["[C]", "[=C]", "[O]", "[Ring]", "..."], box_w=50, box_h=25, gap=8, size=10, edge=colors["purple_edge"])
    arrow((box_x + box_w / 2, 392), (box_x + box_w / 2, 425), color=colors["purple_edge"])
    icon_box(box_x, 430, box_w, 92, "Decoded molecules", edge=colors["purple_edge"], title_y=30, title_size=15)
    molecule_icon(box_x + box_w / 2, 490, 0.42)
    arrow((box_x + box_w / 2, 522), (box_x + box_w / 2, 555), color=colors["purple_edge"])
    round_box(box_x, 560, box_w, 126, fc="white", ec=colors["purple_edge"], lw=1.4, radius=12)
    label(box_x + box_w / 2, 592, "Chemprop property predictors", size=15, weight="bold")
    nn_icon(box_x + 98, 637, 0.58)
    for i, out in enumerate(["HOMO", "Gap", "MolMR", "LogP"]):
        label(box_x + 235, 614 + i * 22, out, size=12, ha="left")
    arrow((box_x + box_w / 2, 686), (box_x + box_w / 2, 725), color=colors["purple_edge"])
    small_box(
        box_x,
        730,
        box_w,
        92,
        "Multi-objective reward",
        "property score + gate score + diversity terms\n− penalties",
        edge=colors["purple_edge"],
        title_size=15,
        body_size=10.5,
    )
    arrow((box_x + box_w / 2, 822), (box_x + box_w / 2, 855), color=colors["purple_edge"])
    small_box(box_x, 860, box_w, 58, "PPO-clip update", edge=colors["purple_edge"], title_size=15)
    loop_x = box_x + box_w + 30
    ax.plot([box_x + box_w, loop_x], [889, 889], color=colors["purple_edge"], lw=2.0, zorder=8)
    ax.plot([loop_x, loop_x], [889, y0 + h0 / 2], color=colors["purple_edge"], lw=2.0, zorder=8)
    arrow((loop_x, y0 + h0 / 2), (box_x + box_w, y0 + h0 / 2), color=colors["purple_edge"], ms=16)

    # Panel D
    icon_box(xd + 34, 215, wd - 68, 155, "Generated candidate\nmolecules", edge=colors["orange_edge"], title_y=42, title_size=14)
    molecule_icon(xd + 110, 315, 0.38)
    molecule_icon(xd + 205, 315, 0.38)
    evals = [
        ("Generation quality", "validity, novelty,\nuniqueness, scaffold novelty"),
        ("Molecular size control", "SELFIES length,\nheavy-atom count"),
        ("Property optimization", "HOMO, Gap,\nMolMR, LogP"),
        ("Reliability validation", "RDKit parity,\nGaussian DFT"),
    ]
    y_eval = 410
    for i, (title, body) in enumerate(evals):
        y = y_eval + i * 108
        small_box(xd + 34, y, wd - 68, 82, title, body, edge=colors["orange_edge"], title_size=13, body_size=9.5)

    # Inter-panel arrows
    arrow((xa + wa, 540), (xb, 540), lw=2.2, ms=20)
    arrow((xb + wb, 540), (xc, 540), lw=2.2, ms=20)
    arrow((xc + wc, 540), (xd, 540), lw=2.2, ms=20)

    out_svg = outdir / "figure1_framework.svg"
    out_png = outdir / "figure1_framework.png"
    fig.savefig(out_svg, bbox_inches=None, pad_inches=0, transparent=False)
    fig.savefig(out_png, dpi=300, bbox_inches=None, pad_inches=0, transparent=False)
    plt.close(fig)
    return [out_svg, out_png]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    for path in draw_figure(args.outdir):
        print(path)


if __name__ == "__main__":
    main()
