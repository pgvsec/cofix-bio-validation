"""Compose the two biological-validation figures (one per network) with TikZ.

    python validation/scripts/compose_figures.py --results results --out paper/figures

Per network: (A) the network, drawn in TikZ from its functional signed edges, (B) recall per SCC
module and for the whole network, (C, D) phase portraits. Bars and portraits are vector PDFs placed
with \\includegraphics (portraits cropped to their panels; one legend kept). Writes
<out>/fig_bio_<network>.{tex,pdf,png} and <out>/parts/. Needs matplotlib, pandas, pdflatex (TikZ,
standalone, helvet, sansmath) and pdftocairo.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
        "portraits": [("whole_portraits/krumsiek2011/matched/typical", "Whole network (11 genes), typical model"),
                      ("phase_portraits_v2/krumsiek2011/scc8/typical", "8-gene SCC, typical call")],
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
        "portraits": [("whole_portraits/shin2025/matched/typical", "Whole network (15 genes), typical model"),
                      ("phase_portraits_v2/shin2025/scc7/typical", "7-gene SCC, typical call")],
        "legend_from": 0,
    },
}


# --------------------------------------------------------------------------- panel A (TikZ)
def tikz_network(spec, x0, y0, w, h):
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
            out.append(f"\\draw[{style}] ({s}) to[loop above, out=60, in=120, looseness=6, min distance=2.6mm] ({s});")
        else:
            bend = "bend left=16" if (t, s) in pairs else ""
            out.append(f"\\draw[{style}] ({s}) to[{bend}] ({t});")
    # edge legend, bottom right of the box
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
  xticklabel style={{align=center, font=\fontsize{{6.4}}{{7.2}}\selectfont}},
  yticklabel style={{font=\sansmath\fontsize{{6.4}}{{7}}\selectfont, /pgf/number format/.cd, fixed, fixed zerofill, precision=1}}, ytick={{0,0.2,...,1}},
  ylabel={{share of true fixed points found}}, ylabel style={{font=\fontsize{{6.6}}{{7}}\selectfont}},
  axis x line*=bottom, axis y line*=left, major tick length=2pt, tick style={{black!70}},
  ymajorgrids, grid style={{black!10, line width=0.3pt}}, axis line style={{black!70, line width=0.4pt}},
  legend style={{at={{(0,1.03)}}, anchor=south west, draw=none, fill=none, font=\fontsize{{6.3}}{{7}}\selectfont,
                legend cell align=left, row sep=-1pt}},
  legend image code/.code={{\fill[#1] (0cm,-0.08cm) rectangle (0.32cm,0.12cm);}}]
\addplot[fill=pure, draw=none] coordinates {{{coords(0)}}};
\addplot[fill=gnn, draw=none] coordinates {{{coords(1)}}};
\addplot[fill=rand, draw=none, postaction={{pattern=north east lines, pattern color=white}}] coordinates {{{coords(2)}}};
\legend{{pure GNN, GNN + Newton, random starts{{,}} same Newton budget}}
{zeros}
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
    body_bottom, legend_top = gaps[-1]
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
  gene/.style={draw=black!80, fill=white, rounded corners=1.8pt, line width=0.45pt, inner xsep=2.2pt,
               inner ysep=1.6pt, font=\sansmath\fontsize{6.4}{7}\selectfont},
  act/.style={draw=act, line width=0.45pt, -{Stealth[length=1.55mm, width=1.15mm]}, shorten >=0.6pt, shorten <=0.4pt},
  rep/.style={draw=rep, line width=0.45pt, -{Bar[width=1.9mm, line width=0.6pt]}, shorten >=0.9pt, shorten <=0.4pt},
  legend/.style={font=\fontsize{6.3}{7}\selectfont, inner sep=1.5pt},
  letter/.style={font=\bfseries\fontsize{10}{11}\selectfont, anchor=north west, inner sep=0},
  rowtitle/.style={font=\fontsize{7.5}{8}\selectfont, anchor=west, inner sep=0, text=black!80},
}
""" % (ACT, REP)


def compose(name, spec, results, out):
    parts = out / "parts"; parts.mkdir(parents=True, exist_ok=True)
    rel = lambda p: os.path.relpath(p, out)
    top_h, row_h, gap = 6.0, 5.6, 0.75          # cm
    net_w, bar_w = 10.4, 6.6
    groups, vals = recall_values(name, spec, results)
    port = []
    for sub, label in spec["portraits"]:
        found = sorted((results / sub).glob("*/fig_phase_portrait.pdf"))
        if not found:
            sys.exit(f"{name}: no portrait in {results / sub} (run jobs/whole_portraits.sh / jobs/failure.sh)")
        pdf = found[0]
        port.append((pdf, label) + find_boxes(pdf))
    tex = [PREAMBLE, r"\begin{document}", r"\begin{tikzpicture}[x=1cm, y=1cm]",
           ]
    # top row: A (network) and B (bars)
    tex.append(r"\node[letter] at (0,0) {A};")
    tex.append(tikz_network(spec, 0.75, -top_h + 0.75, net_w - 1.6, top_h - 1.35))
    tex.append(f"\\node[letter] at ({WIDTH - bar_w - 0.2},0) {{B}};")
    tex.append(pgf_bars(groups, vals, WIDTH - 0.05, -1.25, bar_w - 1.3, top_h - 2.35))
    y = -top_h - 0.35
    for k, (pdf, label, page, body, _) in enumerate(port):
        bw, bh = body[2] - body[0], body[3] - body[1]
        wcm = min(WIDTH, row_h * bw / bh); hcm = wcm * bh / bw
        tex.append(f"\\node[letter] at (0,{y:.3f}) {{{'CD'[k]}}};")
        tex.append(f"\\node[rowtitle] at (0.6,{y - 0.17:.3f}) {{{label}}};")
        tex.append(f"\\node[anchor=north, inner sep=0] at ({WIDTH / 2:.3f},{y - 0.45:.3f}) "
                   f"{{{graphic(rel(pdf), page, body, wcm)}}};")
        y -= 0.45 + hcm + gap - 0.3
    pdf, _, page, body, legend = port[spec["legend_from"]]
    scale = min(WIDTH, row_h * (body[2] - body[0]) / (body[3] - body[1])) / (body[2] - body[0])
    tex.append(f"\\node[anchor=north, inner sep=0] at ({WIDTH / 2:.3f},{y + 0.15:.3f}) "
               f"{{{graphic(rel(pdf), page, legend, (legend[2] - legend[0]) * scale)}}};")
    tex.append(f"\\path (0,0.05) -- ({WIDTH},{y - 0.3:.3f});")
    tex += [r"\end{tikzpicture}", r"\end{document}", ""]
    src = out / f"fig_bio_{name}.tex"
    src.write_text("\n".join(tex))
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", src.name], cwd=out,
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:])
    for ext in (".aux", ".log"):
        (out / f"fig_bio_{name}{ext}").unlink(missing_ok=True)
    target = out / f"fig_bio_{name}.pdf"
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile", str(target), str(target.with_suffix(""))],
                   check=True)
    print(f"wrote {target}, .png and .tex")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("paper/figures"))
    p.add_argument("--only", choices=list(NETWORKS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, spec in NETWORKS.items():
        if a.only in (None, name):
            compose(name, spec, a.results.resolve(), a.out.resolve())


if __name__ == "__main__":
    sys.exit(main())
