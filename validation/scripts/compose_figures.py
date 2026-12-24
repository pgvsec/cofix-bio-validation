"""Compose the two biological-validation figures (one per network) from the results/ folder.

    python validation/scripts/compose_figures.py --results results --out paper/figures

Per network: (A) the network drawn from its rules (functional, signed edges; multi-gene SCCs boxed),
(B) recall per SCC module and for the whole network, (C, D) phase portraits. The portrait PDFs are
merged as vector graphics, cropped to their panels; one portrait's legend is kept at the bottom.
Needs matplotlib, pandas, pypdf, and pdftocairo for the PNG preview.
"""
import argparse, json, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import DecodedStreamObject

PT = 1 / 72                       # inch per point
WIDTH = 504.0                     # 17.8 cm, PNAS full width, in points
ACT, REP = "#3a3a3a", "#d0453c"
C_PURE, C_GNN, C_RAND = "#9ec9f5", "#2a7de1", "#c8c8c8"
MODULE_FILL = ["#e8f1fc", "#fdf0e4", "#eaf5ea"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

# Signed functional edges (regulator, target, sign): the ODE networks of validation/scripts/racipe.py,
# i.e. the published rules with non-functional edges and read-out genes removed.
NETWORKS = {
    "krumsiek2011": {
        "title": "Myeloid differentiation (Krumsiek et al.)",
        "label": {"Cebpa": "C/EBPα", "EKLF": "EKLF", "EgrNab": "EgrNab", "Fli1": "Fli-1", "Fog1": "FOG-1",
                  "Gata1": "GATA-1", "Gata2": "GATA-2", "Gfi1": "Gfi-1", "Pu1": "PU.1", "SCL": "SCL",
                  "cJun": "c-Jun"},
        "edges": [("Cebpa", "Cebpa", 1), ("Fog1", "Cebpa", -1), ("Gata1", "Cebpa", -1), ("SCL", "Cebpa", -1),
                  ("Fli1", "EKLF", -1), ("Gata1", "EKLF", 1),
                  ("Gfi1", "EgrNab", -1), ("Pu1", "EgrNab", 1), ("cJun", "EgrNab", 1),
                  ("EKLF", "Fli1", -1), ("Gata1", "Fli1", 1), ("Gata1", "Fog1", 1),
                  ("Fli1", "Gata1", 1), ("Gata1", "Gata1", 1), ("Gata2", "Gata1", 1), ("Pu1", "Gata1", -1),
                  ("Fog1", "Gata2", -1), ("Gata1", "Gata2", -1), ("Gata2", "Gata2", 1), ("Pu1", "Gata2", -1),
                  ("Cebpa", "Gfi1", 1), ("EgrNab", "Gfi1", -1),
                  ("Cebpa", "Pu1", 1), ("Gata1", "Pu1", -1), ("Gata2", "Pu1", -1), ("Pu1", "Pu1", 1),
                  ("Gata1", "SCL", 1), ("Pu1", "SCL", -1), ("Gfi1", "cJun", -1), ("Pu1", "cJun", 1)],
        "pos": {"Fog1": (0.30, 0.98), "Gata2": (0.64, 0.98), "Gata1": (0.16, 0.66), "Pu1": (0.64, 0.66),
                "Fli1": (0.0, 0.36), "SCL": (0.27, 0.36), "EKLF": (0.14, 0.05), "Cebpa": (0.64, 0.05),
                "EgrNab": (1.00, 0.66), "cJun": (1.22, 0.36), "Gfi1": (1.00, 0.05)},
        "modules": [["Cebpa", "EKLF", "Fli1", "Fog1", "Gata1", "Gata2", "Pu1", "SCL"], ["EgrNab", "Gfi1", "cJun"]],
        "module_names": ["8-gene SCC", "3-gene SCC"],
        "module_sizes": [8, 3],
        "portraits": [("scc8/success", "8-gene SCC, success"), ("scc8/typical", "8-gene SCC, typical")],
        "legend_from": 0,
    },
    "shin2025": {
        "title": "Colorectal tumorigenesis (Shin et al.)",
        "label": {},
        "edges": [("BHLHE40", "BHLHE40", 1), ("KLF6", "BHLHE40", 1), ("CDX2", "CDX2", 1), ("MYC", "CDX2", 1),
                  ("DDIT3", "DDIT3", 1), ("JUN", "DDIT3", 1), ("KLF5", "DDIT3", 1),
                  ("BHLHE40", "FOSL2", 1), ("KLF5", "FOSL2", 1), ("MYC", "FOSL2", -1),
                  ("FOXO3", "FOXO3", 1), ("JUN", "FOXO3", 1),
                  ("DDIT3", "JUN", 1), ("FOXO3", "JUN", 1), ("KLF5", "JUN", 1), ("NFIL3", "JUN", 1), ("YY1", "JUN", -1),
                  ("FOSL2", "KLF5", 1), ("FOXO3", "KLF5", 1), ("JUN", "KLF5", 1), ("RELB", "KLF5", 1), ("YY1", "KLF5", -1),
                  ("KLF6", "KLF6", 1), ("CDX2", "MYC", 1), ("SMARCA4", "MYC", 1), ("MYC", "NFIA", 1),
                  ("DDIT3", "NFIL3", 1), ("JUN", "NFIL3", 1), ("KLF5", "RELB", 1), ("RELB", "RELB", 1),
                  ("MYC", "SMARCA4", 1), ("NFIA", "SREBF1", 1), ("YY1", "SREBF1", 1),
                  ("MYC", "YY1", 1), ("SREBF1", "YY1", 1), ("YY1", "YY1", 1)],
        "pos": {"CDX2": (0.06, 0.86), "SMARCA4": (0.06, 0.50), "MYC": (0.32, 0.68), "NFIA": (0.56, 0.92),
                "SREBF1": (0.82, 0.92), "YY1": (0.82, 0.55),
                "KLF6": (0.06, 0.10), "BHLHE40": (0.36, 0.10),
                "FOSL2": (1.20, 0.14), "KLF5": (1.44, 0.40), "RELB": (1.70, 0.22), "JUN": (1.44, 0.80),
                "FOXO3": (1.70, 0.62), "DDIT3": (1.22, 0.98), "NFIL3": (1.50, 1.14)},
        "modules": [["CDX2", "MYC", "SMARCA4"], ["SREBF1", "YY1"],
                    ["DDIT3", "FOSL2", "FOXO3", "JUN", "KLF5", "NFIL3", "RELB"]],
        "module_names": ["3-gene SCC", "2-gene SCC", "7-gene SCC"],
        "module_sizes": [3, 2, 7],
        "portraits": [("pair/success", "SREBF1–YY1 SCC, success"), ("scc7/typical", "7-gene SCC, typical")],
        "legend_from": 0,
    },
}
NODE_H = 0.085


def draw_network(ax, spec):
    from matplotlib.path import Path as MPath
    pos, lab = spec["pos"], spec["label"]
    ax.set_aspect("equal"); ax.axis("off"); ax.set_anchor("W")
    xs, ys = zip(*pos.values())
    xmin, xmax = min(xs) - 0.22, max(xs) + 0.20
    ymin, ymax = min(ys) - 0.12, max(ys) + 0.16
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin - 0.16, ymax)
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    nodes, width = {}, {}
    for g, (x, y) in pos.items():
        txt = ax.text(x, y, lab.get(g, g), ha="center", va="center", fontsize=5.6, zorder=4)
        bb = txt.get_window_extent(renderer).transformed(ax.transData.inverted())
        width[g] = w = bb.width + 0.04
        nodes[g] = FancyBboxPatch((x - w / 2, y - NODE_H / 2), w, NODE_H,
                                  boxstyle="round,pad=0,rounding_size=0.035", fc="white", ec="#333333",
                                  lw=0.7, zorder=3)
        ax.add_patch(nodes[g])
    for k, (members, name) in enumerate(zip(spec["modules"], spec["module_names"])):
        x0 = min(pos[g][0] - width[g] / 2 for g in members) - 0.035
        x1 = max(pos[g][0] + width[g] / 2 for g in members) + 0.035
        y0 = min(pos[g][1] for g in members) - NODE_H / 2 - 0.035
        y1 = max(pos[g][1] for g in members) + NODE_H / 2 + 0.075
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=MODULE_FILL[k % 3], ec="#a0a0a0", lw=0.6, zorder=0))
        ax.text(x0 + 0.015, y1 + 0.008, name, fontsize=6, color="#555555", ha="left", va="bottom")
    pairs = {(s, t) for s, t, _ in spec["edges"]}
    for s, t, sign in spec["edges"]:
        color = ACT if sign > 0 else REP
        style = "-|>,head_length=3.0,head_width=1.7" if sign > 0 else "|-|,widthA=0,widthB=2.6"
        if s == t:      # loop above the node's right shoulder, ending on the node
            x, y = pos[s]; w = width[s]
            cx, cy, r = x + w / 2 - 0.02, y + NODE_H / 2 + 0.028, 0.03
            ang = np.radians(np.linspace(215, -75, 40))
            pts = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
            ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle=style, color=color, lw=0.6,
                                         mutation_scale=1, zorder=2))
            continue
        rad = 0.2 if (t, s) in pairs else 0.0
        ax.add_patch(FancyArrowPatch(pos[s], pos[t], connectionstyle=f"arc3,rad={rad}", arrowstyle=style,
                                     color=color, lw=0.6, mutation_scale=1, patchA=nodes[s], patchB=nodes[t],
                                     shrinkA=0.5, shrinkB=1.0, zorder=1))
    ax.annotate("", (xmax - 0.30, ymin - 0.05), (xmax - 0.38, ymin - 0.05),
                arrowprops=dict(arrowstyle="-|>,head_length=3.0,head_width=1.7", color=ACT, lw=0.6,
                                mutation_scale=1))
    ax.text(xmax - 0.29, ymin - 0.05, "activation", fontsize=5.6, va="center", color=ACT)
    ax.annotate("", (xmax - 0.30, ymin - 0.12), (xmax - 0.38, ymin - 0.12),
                arrowprops=dict(arrowstyle="|-|,widthA=0,widthB=2.6", color=REP, lw=0.6, mutation_scale=1))
    ax.text(xmax - 0.29, ymin - 0.12, "repression", fontsize=5.6, va="center", color=REP)


# --------------------------------------------------------------------------- panel B
def recall_panel(ax, name, spec, results):
    calls = pd.read_csv(results / "size_sweep" / f"{name}_calls.csv")
    whole = json.load(open(results / "failure_v2" / "all" / "tol_0.1" / "summary.json"))[name]["recall_all"]
    groups, vals = [], []
    for n, mod in zip(spec["module_sizes"], spec["module_names"]):
        g = calls[calls.n == n]
        groups.append(mod.replace(" SCC", "\nSCC"))
        vals.append([g[c].sum() / g.m.sum() for c in ("found_raw", "found_gnn", "found_random")])
    groups.append("whole\nnetwork")
    vals.append([whole[m][0] for m in ("raw", "gnn", "gnn_random")])
    x = np.arange(len(groups)); w = 0.26
    for k, (lab, c, h) in enumerate([("pure GNN", C_PURE, None), ("GNN + Newton", C_GNN, None),
                                     ("random starts, same Newton budget", C_RAND, "////")]):
        v = [row[k] for row in vals]
        ax.bar(x + (k - 1) * w, v, w * 0.92, color=c, hatch=h, edgecolor="white", lw=0, label=lab)
        for xi, vi in zip(x + (k - 1) * w, v):
            if vi < 0.02:
                ax.text(xi, 0.015, "≈0", ha="center", va="bottom", fontsize=5, color="#555555")
    ax.set_xticks(x, groups, fontsize=6)
    ax.set_ylim(0, 1.05); ax.set_ylabel("share of true fixed points found", fontsize=6.5)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.6, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1,
              handlelength=1.4)


# --------------------------------------------------------------------------- portrait geometry
def find_boxes(pdf):
    """(body box, legend box) in PDF points, from the whitespace bands of a 72-dpi rendering."""
    png = Path(str(pdf) + ".72")
    subprocess.run(["pdftocairo", "-png", "-r", "72", "-singlefile", str(pdf), str(png)], check=True)
    img = plt.imread(str(png) + ".png")[..., :3]
    Path(str(png) + ".png").unlink()
    dark = img.mean(2) < 0.9
    H, W = dark.shape
    rows = np.where(dark.any(1))[0]
    gaps = [(rows[i], rows[i + 1]) for i in range(len(rows) - 1) if rows[i + 1] - rows[i] > 6]
    top = rows[0]
    if gaps and gaps[0][0] < 0.15 * H:      # a note line above the panels: drop it
        top = gaps[0][1]
    body_bottom, legend_top = gaps[-1]
    cols = np.where(dark[top:body_bottom + 1].any(0))[0]
    leg_cols = np.where(dark[legend_top:].any(0))[0]
    body = (cols[0] - 2, H - body_bottom - 2, cols[-1] + 2, H - top + 2)
    legend = (leg_cols[0] - 2, H - rows[-1] - 2, leg_cols[-1] + 2, H - legend_top + 2)
    return body, legend


def clipped(pdf, box):
    page = PdfWriter(clone_from=str(pdf)).pages[0]
    x0, y0, x1, y1 = box
    data = (f"q {x0} {y0} {x1 - x0} {y1 - y0} re W n\n".encode() + page.get_contents().get_data() + b"\nQ")
    s = DecodedStreamObject(); s.set_data(data)
    page.replace_contents(s)
    return page


# --------------------------------------------------------------------------- compose
def compose(name, spec, results, out):
    port = []
    for sub, label in spec["portraits"]:
        pdf = next((results / "phase_portraits_v2" / name / sub).glob("*/fig_phase_portrait.pdf"))
        port.append((pdf, label) + find_boxes(pdf))
    # every portrait at the same height; width follows
    row_h, gap, top_h, letter = 170.0, 16.0, 150.0, 10.0
    scales = [row_h / (b[3] - b[1]) for _, _, b, _ in port]
    scales = [min(s, WIDTH / (b[2] - b[0])) for s, (_, _, b, _) in zip(scales, port)]
    lpdf, _, _, lbox = port[spec["legend_from"]]
    lscale = scales[spec["legend_from"]]
    leg_h = (lbox[3] - lbox[1]) * lscale
    H = letter + top_h + sum(gap + (b[3] - b[1]) * s for (_, _, b, _), s in zip(port, scales)) + 6 + leg_h + 4

    fig = plt.figure(figsize=(WIDTH * PT, H * PT))
    fy = lambda y: 1 - y / H                       # y from the top, in points, to figure fraction
    axA = fig.add_axes([0.02, fy(letter + top_h), 0.60, top_h / H])
    draw_network(axA, spec)
    axB = fig.add_axes([0.68, fy(letter + top_h - 24), 0.31, (top_h - 66) / H])
    recall_panel(axB, name, spec, results)
    fig.text(0.0, fy(2), "A", fontsize=10, weight="bold", va="top")
    fig.text(0.63, fy(2), "B", fontsize=10, weight="bold", va="top")
    places, y = [], letter + top_h
    for k, ((pdf, label, b, _), s) in enumerate(zip(port, scales)):
        y += gap
        h = (b[3] - b[1]) * s
        x = (WIDTH - (b[2] - b[0]) * s) / 2
        fig.text(0.0, fy(y - gap + 3), "CD"[k], fontsize=10, weight="bold", va="top")
        fig.text(0.035, fy(y - gap + 4.5), label, fontsize=7, va="top", color="#333333")
        places.append((pdf, b, s, x, H - y - h))
        y += h
    lx = (WIDTH - (lbox[2] - lbox[0]) * lscale) / 2
    places.append((lpdf, lbox, lscale, lx, H - y - 6 - leg_h))
    base = out / f"_{name}_base.pdf"
    fig.savefig(base); plt.close(fig)

    writer = PdfWriter()
    page = writer.add_page(PdfReader(str(base)).pages[0])
    for pdf, box, s, x, ybot in places:
        src = clipped(pdf, box)
        t = Transformation().translate(-box[0], -box[1]).scale(s, s).translate(x, ybot)
        page.merge_transformed_page(src, t)
    target = out / f"fig_bio_{name}.pdf"
    with open(target, "wb") as f:
        writer.write(f)
    base.unlink()
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile", str(target), str(target.with_suffix(""))],
                   check=True)
    print(f"wrote {target} and .png ({WIDTH / 72 * 2.54:.1f} x {H / 72 * 2.54:.1f} cm)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("paper/figures"))
    p.add_argument("--only", choices=list(NETWORKS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, spec in NETWORKS.items():
        if a.only in (None, name):
            compose(name, spec, a.results, a.out)


if __name__ == "__main__":
    sys.exit(main())
