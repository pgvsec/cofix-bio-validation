"""Compose the single biological-validation figure with TikZ: 3 columns x 4 rows, two rows per network.

    python validation/scripts/compose_figures.py --results results --out paper/figures

Per network, row 1: the network (TikZ, functional signed edges) | share of fixed points found against the
number of true fixed points per SCC call (pgfplots lines) | share found per SCC and for the whole network
(pgfplots bars); row 2: the whole-network phase portrait of the success case (ground truth | pure GNN |
GNN + 15 Newton steps), from validation/scripts/whole_portraits.py (fig_panels.pdf, fig_legend.pdf).
Writes <out>/fig_bio.{tex,pdf,png}. Needs pandas, pypdf, pdflatex (TikZ, pgfplots, standalone, helvet,
sansmath) and pdftocairo.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader

ACT, REP = "3a3a3a", "d0453c"
C_PURE, C_GNN, C_RAND = "#9ec9f5", "#2a7de1", "#c8c8c8"
WIDTH = 17.8                      # cm, PNAS full width
plt.rcParams.update({"font.family": ["Nimbus Sans", "DejaVu Sans"], "font.size": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

# Signed functional edges (regulator, target, sign): the ODE networks of validation/scripts/racipe.py,
# i.e. the published rules with non-functional edges and read-out genes removed.
NETWORKS = {
    "krumsiek2011": {
        "title": "Myeloid differentiation (Krumsiek et al.)",
        "label": {"Cebpa": r"C/EBP$\alpha$", "EKLF": "EKLF", "EgrNab": "EgrNab", "Fli1": "Fli-1", "Fog1": "FOG-1",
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
        "short": "Myeloid differentiation network",
        "portrait": "whole_portraits/krumsiek2011/matched/success",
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
        "short": "Colorectal tumorigenesis network",
        "portrait": "whole_portraits/shin2025/matched/success",
        "legend_from": 0,
    },
}


# --------------------------------------------------------------------------- panel A (TikZ)
def tikz_network(spec, x0, y0, w, h, legend=False):
    """TikZ code drawing the network inside the box (x0, y0)-(x0 + w, y0 + h), in cm."""
    pos, lab = spec["pos"], spec["label"]
    xs, ys = zip(*pos.values())
    sx = w / (max(xs) - min(xs)); sy = h / (max(ys) - min(ys))
    P = {g: (x0 + (x - min(xs)) * sx, y0 + (y - min(ys)) * sy) for g, (x, y) in pos.items()}
    out = []
    for g, (x, y) in P.items():
        out.append(f"\\node[gene] ({g}) at ({x:.3f},{y:.3f}) {{{lab.get(g, g)}}};")
    pairs = {(s, t) for s, t, _ in spec["edges"]}
    for s, t, sign in spec["edges"]:
        style = "act" if sign > 0 else "rep"
        if s == t:
            out.append(f"\\draw[{style}] ({s}) to[loop above, out=60, in=120, looseness=6, min distance=2.0mm] ({s});")
        else:
            bend = "bend left=16" if (t, s) in pairs else ""
            out.append(f"\\draw[{style}] ({s}) to[{bend}] ({t});")
    if not legend:
        return "\n".join(out)
    lx, ly = x0 + w - 2.1, y0 - 0.55
    out.append(f"\\draw[act] ({lx:.2f},{ly:.2f}) -- ++(0.45,0) node[right, legend] {{activation}};")
    out.append(f"\\draw[rep] ({lx + 0:.2f},{ly - 0.32:.2f}) -- ++(0.45,0) node[right, legend, text=rep] {{repression}};")
    return "\n".join(out)


# --------------------------------------------------------------------------- panel B (pgfplots)
def recall_values(name, spec, results):
    calls = pd.read_csv(results / "size_sweep" / f"{name}_calls.csv")
    whole = json.load(open(results / "failure_v2" / "all" / "tol_0.1" / "summary.json"))[name]["recall_all"]
    groups, vals = [], []
    for n, mod in zip(spec["module_sizes"], spec["module_names"]):
        g = calls[calls.n == n]
        groups.append(mod.replace(" SCC", r"\\SCC"))
        vals.append([g[c].sum() / g.m.sum() for c in ("found_raw", "found_gnn", "found_random")])
    groups.append(r"whole\\network")
    vals.append([whole[m][0] for m in ("raw", "gnn", "gnn_random")])
    return groups, np.array(vals)


def pgf_bars(groups, vals, x_right, y_top, w, h):
    n = len(groups)
    coords = lambda k: " ".join(f"({i},{vals[i, k]:.4f})" for i in range(n))
    zeros = "\n".join(f"\\node[font=\\sansmath\\fontsize{{5.5}}{{6}}\\selectfont, text=black!65, anchor=south] "
                      f"at (axis cs:{i + (k - 1) * 0.27:.2f},0.01) {{$\\approx$0}};"
                      for i in range(n) for k in range(3) if vals[i, k] < 0.02)
    return rf"""\begin{{axis}}[at={{({x_right:.3f}cm,{y_top:.3f}cm)}}, anchor=north east, width={w}cm, height={h}cm,
  scale only axis, ybar=0pt, bar width=0.25, ymin=0, ymax=1, xmin=-0.55, xmax={n - 0.45},
  xtick={{0,...,{n - 1}}}, xticklabels={{{",".join("{" + g + "}" for g in groups)}}},
  xticklabel style={{align=center, font=\fontsize{{6}}{{6.8}}\selectfont}},
  yticklabel style={{font=\sansmath\fontsize{{6}}{{7}}\selectfont, /pgf/number format/.cd, fixed, fixed zerofill, precision=1}}, ytick={{0,0.2,...,1}},
  ylabel={{share found}}, ylabel style={{font=\fontsize{{6.4}}{{7}}\selectfont, yshift=-3pt}},
  axis x line*=bottom, axis y line*=left, major tick length=2pt, tick style={{black!70}},
  ymajorgrids, grid style={{black!10, line width=0.3pt}}, axis line style={{black!70, line width=0.4pt}},
]
\addplot[fill=pure, draw=none] coordinates {{{coords(0)}}};
\addplot[fill=gnn, draw=none] coordinates {{{coords(1)}}};
\addplot[fill=rand, draw=none, postaction={{pattern=north east lines, pattern color=white}}] coordinates {{{coords(2)}}};
{zeros}
\end{{axis}}"""


BINS = ((1, 1, "1"), (2, 3, "2--3"), (4, 5, "4--5"), (6, 7, "6--7"), (8, 16, "8--16"), (17, 10 ** 9, "$>$16"))


def line_values(name, results, min_calls=20):
    calls = pd.read_csv(results / "size_sweep" / f"{name}_calls.csv")
    labels, vals, counts = [], [], []
    for lo, hi, lab in BINS:
        g = calls[(calls.m >= lo) & (calls.m <= hi)]
        if len(g) < min_calls:
            continue
        labels.append(lab); counts.append(len(g))
        vals.append([g[c].sum() / g.m.sum() for c in ("found_raw", "found_gnn", "found_random")])
    return labels, np.array(vals), counts


def pgf_lines(labels, vals, x_left, y_top, w, h):
    n = len(labels)
    coords = lambda k: " ".join(f"({i},{vals[i, k]:.4f})" for i in range(n))
    return rf"""\begin{{axis}}[at={{({x_left:.3f}cm,{y_top:.3f}cm)}}, anchor=north west, width={w}cm, height={h}cm,
  scale only axis, ymin=0, ymax=1.02, xmin=-0.3, xmax={n - 0.7}, xtick={{0,...,{n - 1}}},
  xticklabels={{{",".join("{" + s + "}" for s in labels)}}},
  xticklabel style={{font=\sansmath\fontsize{{6}}{{7}}\selectfont}},
  yticklabel style={{font=\sansmath\fontsize{{6}}{{7}}\selectfont, /pgf/number format/.cd, fixed, fixed zerofill, precision=1}},
  ytick={{0,0.2,...,1}}, xlabel={{true fixed points per SCC call}}, ylabel={{share found}},
  label style={{font=\fontsize{{6.4}}{{7}}\selectfont}}, xlabel style={{yshift=2pt}}, ylabel style={{yshift=-3pt}},
  axis x line*=bottom, axis y line*=left, major tick length=2pt, tick style={{black!70}},
  ymajorgrids, grid style={{black!10, line width=0.3pt}}, axis line style={{black!70, line width=0.4pt}}]
\addplot[pure, line width=1pt, mark=*, mark size=1.1pt] coordinates {{{coords(0)}}};
\addplot[gnn, line width=1pt, mark=*, mark size=1.1pt] coordinates {{{coords(1)}}};
\addplot[rand!80!black, line width=1pt, dashed, mark=*, mark size=1.1pt, mark options={{solid}}] coordinates {{{coords(2)}}};
\end{{axis}}"""


# --------------------------------------------------------------------------- portrait geometry
def find_boxes(pdf):
    """(page size, body box, legend box) in PDF points, from the whitespace bands of a 72-dpi rendering."""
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
    low = [g for g in gaps if g[0] > 0.6 * H] or gaps[-1:]      # the legend follows the widest gap near the bottom
    body_bottom, legend_top = max(low, key=lambda g: g[1] - g[0])
    cols = np.where(dark[top:body_bottom + 1].any(0))[0]
    leg_cols = np.where(dark[legend_top:].any(0))[0]
    body = (cols[0] - 2, H - body_bottom - 2, cols[-1] + 2, H - top + 2)
    legend = (leg_cols[0] - 2, H - rows[-1] - 2, leg_cols[-1] + 2, H - legend_top + 2)
    return (W, H), body, legend


def graphic(path, page, box, width_cm):
    W, H = page; x0, y0, x1, y1 = box
    return (f"\\includegraphics[width={width_cm:.3f}cm, trim={x0}bp {y0}bp {W - x1}bp {H - y1}bp, clip]"
            f"{{{path}}}")


# --------------------------------------------------------------------------- compose
PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage[scaled=0.92]{helvet}
\usepackage{sansmath}
\usepackage{tikz}
\usetikzlibrary{arrows.meta, patterns}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{pure}{HTML}{9ec9f5}
\definecolor{gnn}{HTML}{2a7de1}
\definecolor{rand}{HTML}{c8c8c8}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{act}{HTML}{%s}
\definecolor{rep}{HTML}{%s}
\tikzset{
  gene/.style={draw=black!80, fill=white, rounded corners=1.5pt, line width=0.4pt, inner xsep=1.6pt,
               inner ysep=1.2pt, font=\sansmath\fontsize{5.4}{6}\selectfont},
  act/.style={draw=act, line width=0.45pt, -{Stealth[length=1.55mm, width=1.15mm]}, shorten >=0.6pt, shorten <=0.4pt},
  rep/.style={draw=rep, line width=0.45pt, -{Bar[width=1.9mm, line width=0.6pt]}, shorten >=0.9pt, shorten <=0.4pt},
  legend/.style={font=\fontsize{6.3}{7}\selectfont, inner sep=1.5pt},
  letter/.style={font=\bfseries\fontsize{10}{11}\selectfont, anchor=north west, inner sep=0},
  rowtitle/.style={font=\fontsize{7.5}{8}\selectfont, anchor=west, inner sep=0, text=black!80},
}
""" % (ACT, REP)


def portrait_of(results, sub):
    found = sorted((results / sub).glob("*/fig_panels.pdf"))
    if not found:
        sys.exit(f"no portrait in {results / sub} (run jobs/whole_portraits.sh)")
    return found[0]


def method_legend(x, y):
    items = [("pure", "pure GNN", "fill"), ("gnn", "GNN + Newton", "fill"),
             ("rand", "random starts, same Newton budget", "hatch")]
    out, dx = [], 0.0
    for color, text, kind in items:
        extra = ", postaction={pattern=north east lines, pattern color=white}" if kind == "hatch" else ""
        out.append(f"\\fill[{color}{extra}] ({x + dx:.2f},{y - 0.09:.2f}) rectangle ++(0.34,0.18);")
        out.append(f"\\node[legend, anchor=west] at ({x + dx + 0.38:.2f},{y:.2f}) {{{text}}};")
        dx += 0.55 + 0.135 * len(text)
    return "\n".join(out)


def compose(results, out, names):
    rel = lambda p: os.path.relpath(p, out)
    row1, row2_h, head, gap = 4.25, 4.9, 0.55, 0.35          # cm
    col = WIDTH / 3
    tex = [PREAMBLE, r"\begin{document}", r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    y = 0.0
    tex.append(method_legend(0.0, y - 0.12))
    tex.append(f"\\draw[act] ({WIDTH - 4.25:.2f},{y - 0.12:.2f}) -- ++(0.42,0) node[right, legend] {{activation}};")
    tex.append(f"\\draw[rep] ({WIDTH - 2.1:.2f},{y - 0.12:.2f}) -- ++(0.42,0) node[right, legend, text=rep] {{repression}};")
    y -= 0.45
    letters = iter("ABCDEFGH")
    legend_src = None
    for name in names:
        spec = NETWORKS[name]
        tex.append(f"\\node[rowtitle, font=\\bfseries\\fontsize{{8}}{{9}}\\selectfont] at (0,{y - 0.2:.3f}) {{{spec['short']}}};")
        y -= head
        top = y
        # row 1: network | lines | bars
        tex.append(f"\\node[letter] at (0,{top:.3f}) {{{next(letters)}}};")
        tex.append(tikz_network(spec, 0.45, top - row1 + 0.25, col - 0.85, row1 - 0.75))
        labels, lv, _ = line_values(name, results)
        tex.append(f"\\node[letter] at ({col:.3f},{top:.3f}) {{{next(letters)}}};")
        tex.append(pgf_lines(labels, lv, col + 0.95, top - 0.15, col - 1.2, row1 - 1.3))
        groups, bv = recall_values(name, spec, results)
        tex.append(f"\\node[letter] at ({2 * col:.3f},{top:.3f}) {{{next(letters)}}};")
        tex.append(pgf_bars(groups, bv, WIDTH - 0.05, top - 0.15, col - 1.15, row1 - 1.3))
        y = top - row1 - gap
        # row 2: whole-network portrait (ground truth | pure GNN | GNN + Newton), success case
        pdf = portrait_of(results, spec["portrait"])
        panels, legend = pdf.with_name("fig_panels.pdf"), pdf.with_name("fig_legend.pdf")
        box = PdfReader(str(panels)).pages[0].mediabox
        bw, bh = float(box.width), float(box.height)
        wcm = min(WIDTH - 0.1, row2_h * bw / bh); hcm = wcm * bh / bw
        tex.append(f"\\node[letter] at (0,{y:.3f}) {{{next(letters)}}};")
        tex.append(f"\\node[anchor=north, inner sep=0] at ({WIDTH / 2 + 0.1:.3f},{y - 0.05:.3f}) "
                   f"{{\\includegraphics[width={wcm:.3f}cm]{{{rel(panels)}}}}};")
        y -= hcm + gap + 0.15
        legend_src = (legend, wcm / bw)
    legend, scale = legend_src
    lw = float(PdfReader(str(legend)).pages[0].mediabox.width) * scale
    tex.append(f"\\node[anchor=north, inner sep=0] at ({WIDTH / 2:.3f},{y + 0.05:.3f}) "
               f"{{\\includegraphics[width={lw:.3f}cm]{{{rel(legend)}}}}};")
    tex.append(f"\\path (0,0.1) -- ({WIDTH},{y - 0.6:.3f});")
    tex += [r"\end{tikzpicture}", r"\end{document}", ""]
    src = out / "fig_bio.tex"
    src.write_text("\n".join(tex))
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", src.name], cwd=out,
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:])
    for ext in (".aux", ".log"):
        (out / f"fig_bio{ext}").unlink(missing_ok=True)
    target = out / "fig_bio.pdf"
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile", str(target), str(target.with_suffix(""))],
                   check=True)
    print(f"wrote {target}, .png and .tex")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("paper/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    compose(a.results.resolve(), a.out.resolve(), ["krumsiek2011", "shin2025"])


if __name__ == "__main__":
    sys.exit(main())
