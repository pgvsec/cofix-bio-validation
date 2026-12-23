"""Ground truth and GNN side by side for one parameter set of a validation network: bifurcation diagram,
basin slice and fixed-point table. Same layout in every figure: left the certified ground truth, right the
GNN at inference time.

    PYTHONPATH=$REPO python validation/scripts/portraits.py \
        --data_dir work/validation/racipe/matched --network krumsiek2011 \
        --root release/root_seed{0,1,2}.pt --forced release/forced_seed{0,1,2}.pt \
        --out_dir logs/validation/portraits

Ground truth is the certified interval solver (validate.box_roots) run on the WHOLE network, with no SCC
decomposition. Stability comes from the eigenvalues of the exact Jacobian (solver.root_properties). The
index-sum check is reported for every solve.
GNN is the released pipeline (--mode gnn: decomposition, ensemble proposals and --refine_steps Newton steps,
as in the reported scores) or verify.py's verified inference (--mode verified).

Case choice (--case auto): the GNN is run on every case. Among the cases whose predicted set equals the
ground truth (same count, every point matched within --tol decades, same stability), the case with the most
stable states is taken (ties: most fixed points, then lowest index). --case typical takes the exact case
with the median number of fixed points instead. The share of exact cases is written next to the figures,
so the choice is reproducible and its rate is reported.

fig_bifurcation  the production rate P of --sweep_gene times s, s = 10^[-D, D], against the --readout
                 gene (auto: see pick_sweep; the choice is written to summary.json). Filled: stable, open: unstable. GNN panel: GT points in light grey underneath,
                 predicted points matched to a GT point in blue, unmatched predictions as red crosses.
                 Lower strip: number of fixed points at each s.
fig_basins       initial conditions on a 2-D slice of state space, integrated to rest and coloured by the
                 stable state reached. --basin_plane attractors (default): the plane through three stable
                 states (log space), so the slice cuts their basins; axes are labelled with the genes that
                 weigh most in each direction. --basin_plane genes: two --basin_genes, the others at the
                 geometric middle of their range. Both panels use the same simulation. GNN panel: a basin is coloured only if the
                 GNN predicted its stable state, otherwise hatched grey. Fixed points are projected onto
                 the plane.
fig_states       every fixed point (rows) by gene (columns), in decades above the gene's on/off level.
                 GNN rows sit beside the GT point they match; missed GT points are hatched; unmatched
                 predictions are appended.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solver  # noqa: E402
import validate  # noqa: E402
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases  # noqa: E402
from evaluate import match_fixed_points  # noqa: E402
from network import torch_device  # noqa: E402

solver.MAX_CLUSTERS = 10 ** 6       # whole-network solves can exceed the per-draw cap of the SCC solver

INK, MUTED, GHOST, GRID = "#191919", "#666666", "#c8c8c8", "#e6e6e6"
BLUE, RED, MID = "#257de0", "#ec4647", "#efefef"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = LinearSegmentedColormap.from_list("blue_red", [BLUE, MID, RED])
STABLE = validate.STABLE

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


# ---------------------------------------------------------------------------
# Ground truth and prediction
# ---------------------------------------------------------------------------
def certified(cases, device):
    """[(fps [m, N], stab [m], index_sum_ok)] of whole networks, by the certified interval solver."""
    par = {k: np.stack([np.asarray(c[i], dtype=np.float64) for c in cases]) for i, k in enumerate(CASE_KEYS)}
    y, owner, resolved = validate.box_roots(par, device)
    roots = [solver.cluster_roots(np.exp(y[owner == b])) for b in range(len(cases))]
    pr = solver.root_properties(roots, solver.prepare_params(par, 0.05, device))
    ends = np.cumsum(pr["counts"])
    out = []
    for b in range(len(cases)):
        sl = slice(ends[b] - pr["counts"][b], ends[b])
        out.append((np.asarray(pr["state"][sl], dtype=np.float64).reshape(-1, par["P"].shape[1]),
                    np.asarray(pr["stab"][sl]), bool(pr["cons"][b] and resolved[b])))
    return out


def make_pipeline(args, device):
    if args.mode == "gnn":
        return validate.real_grn.RealPipeline(args.root, args.forced, device, args.refine_steps, args.max_calls)
    import verify
    v = argparse.Namespace(proposals="network", random_starts=48, midpoints=1, flips=1, newton=40, gauges=4,
                           search="index", refine_steps=args.refine_steps, max_calls=args.max_calls, seed=args.seed)
    return verify.VerifiedPipeline(args.root, args.forced, device, v)


def predict(pipe, case, n):
    try:
        fps, stab = pipe.predict(*case)
    except validate.real_grn.TooManyCalls:
        return np.zeros((0, n)), np.zeros(0, dtype=np.int64)
    return np.asarray(fps, dtype=np.float64).reshape(-1, n), np.asarray(stab)


def exact(pred, pstab, gt, gstab, tol):
    pairs = match_fixed_points(gt, pred, tol)
    same_stab = all((int(gstab[i]) in STABLE) == (int(pstab[j]) in STABLE) for i, j in pairs)
    return len(pred) == len(gt) == len(pairs) and same_stab, pairs


def choose_case(args, ds, pipe, n):
    rows = []
    for i in range(n_cases(ds)):
        gt, gstab = (np.asarray(a) for a in case_fixed_points(ds, i))
        pred, pstab = predict(pipe, [ds[k][i] for k in CASE_KEYS], n)
        ok, _ = exact(pred, pstab, gt.reshape(-1, n), gstab, args.tol)
        rows.append({"case": i, "exact": bool(ok), "fixed_points": len(gstab),
                     "stable": int(sum(int(s) in STABLE for s in gstab))})
    good = [r for r in rows if r["exact"]]
    if not good:
        raise SystemExit("the GNN is exact on no case; pass --case")
    if args.case == "auto":
        pick = sorted(good, key=lambda r: (-r["stable"], -r["fixed_points"], r["case"]))[0]
        rule = "most stable states among exact cases (ties: most fixed points, lowest index)"
    else:
        good = sorted(good, key=lambda r: (r["fixed_points"], r["case"]))
        pick = good[len(good) // 2]
        rule = "median number of fixed points among exact cases"
    return pick["case"], {"rule": rule, "exact_cases": len(good), "cases": len(rows), "picked": pick}


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------
def box(case):
    """Invariant box [lo, hi] of every gene: P/K times the extreme products of the Hill factors."""
    adj, P, K, T, nh, F = (np.asarray(a, dtype=np.float64) for a in case)
    edge = adj != 0
    lo = P / K * np.where(edge, np.minimum(F, 1.0), 1.0).prod(axis=0)
    hi = P / K * np.where(edge, np.maximum(F, 1.0), 1.0).prod(axis=0)
    return lo, hi


def integrate(case, x0, steps, dt, device):
    """Semi-implicit Euler, x <- (x + dt production) / (1 + dt K): positive for any dt. x0 [M, N]."""
    adj, P, K, T, nh, F = (torch.as_tensor(np.asarray(a, dtype=np.float64), device=device) for a in case)
    edge = adj != 0
    lnT = torch.log(torch.where(edge, T, torch.ones_like(T)))
    x = torch.as_tensor(x0, dtype=torch.float64, device=device)
    for _ in range(steps):
        lnr = nh * (torch.log(x)[:, :, None] - lnT)                    # [M, source, target]
        H = torch.where(edge, F + (1.0 - F) * torch.sigmoid(-lnr), torch.ones_like(lnr))
        x = (x + dt * P * H.prod(dim=1)) / (1.0 + dt * K)
    return x.cpu().numpy()


def nearest(points, targets, tol):
    """Index of the target within tol decades (L-infinity in log10) of every point, -1 when none."""
    if not len(targets):
        return np.full(len(points), -1)
    d = np.abs(np.log10(points)[:, None, :] - np.log10(targets)[None, :, :]).max(axis=-1)
    j = d.argmin(axis=1)
    return np.where(d[np.arange(len(points)), j] <= tol, j, -1)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def points(ax, x, y, stab, color, z=3, size=14, label=None):
    on = np.array([int(s) in STABLE for s in stab], dtype=bool)
    ax.scatter(x[~on], y[~on], s=size, facecolors="white", edgecolors=color, linewidths=0.9, zorder=z,
               clip_on=False)
    ax.scatter(x[on], y[on], s=size * 1.4, c=color, edgecolors="white", linewidths=0.4, zorder=z + 0.5,
               label=label, clip_on=False)


def swept(case, g, s):
    out = []
    for v in s:
        c = [np.array(a, dtype=np.float64, copy=True) for a in case]
        c[1][g] *= v
        out.append(c)
    return out


def levels(v, gap=0.3):
    """Number of distinct values (log10, gap decades apart)."""
    v = np.sort(np.log10(v))
    return int(1 + np.sum(np.diff(v) > gap)) if len(v) else 0


def pick_sweep(args, case, genes, pipe, device):
    """--sweep_gene auto: among genes whose production changes the number of stable states at least once over
    a coarse 25-value sweep, the one at whose values the GNN is exact most often (ties: more stable-count
    changes, then gene order). --readout auto: the gene that separates the stable states best (most distinct
    levels at the sample, then largest range over the sweep). Every gene's numbers go to summary.json."""
    coarse = np.logspace(-args.sweep_decades, args.sweep_decades, 25)
    table = {}
    for g, name in enumerate(genes):
        if args.sweep_gene not in ("auto", name):
            continue
        sweep = swept(case, g, coarse)
        gt = certified(sweep, device)
        stab = [sum(int(x) in STABLE for x in st) for _, st, _ in gt]
        changes = int(np.sum(np.diff(stab) != 0))
        hits = None
        if args.sweep_gene == name or changes:
            hits = sum(exact(*predict(pipe, c, len(genes)), f, st, args.tol)[0]
                       for c, (f, st, _) in zip(sweep, gt))
        table[name] = {"stable_count_changes": changes, "gnn_exact_values": hits, "values": len(coarse)}
    pool = [n for n, t in table.items() if t["gnn_exact_values"] is not None]
    if not pool:
        raise SystemExit("no gene changes the number of stable states over the sweep; widen --sweep_decades")
    name = max(pool, key=lambda n: (table[n]["gnn_exact_values"], table[n]["stable_count_changes"],
                                    -genes.index(n)))
    g = genes.index(name)
    if args.readout == "auto":
        gt = certified(swept(case, g, coarse), device)
        base, bst, _ = certified([case], device)[0]
        on = [int(x) in STABLE for x in bst]
        stable_all = np.concatenate([f[[int(x) in STABLE for x in st]] for f, st, _ in gt])
        spread = np.log10(stable_all).max(axis=0) - np.log10(stable_all).min(axis=0)
        score = [(levels(base[on, j]), spread[j]) if j != g else (-1, 0.0) for j in range(len(genes))]
        r = max(range(len(genes)), key=lambda j: score[j])
    else:
        r = genes.index(args.readout)
    return g, r, table


def fig_bifurcation(args, case, genes, pipe, device, out):
    g, r, table = pick_sweep(args, case, genes, pipe, device)
    args.sweep_gene, args.readout = genes[g], genes[r]
    s = np.logspace(-args.sweep_decades, args.sweep_decades, args.sweep_points)
    sweep = swept(case, g, s)
    gt = certified(sweep, device)
    pred = [predict(pipe, c, len(genes)) for c in sweep]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.2), sharex=True, height_ratios=(3, 1),
                             gridspec_kw={"hspace": 0.08, "wspace": 0.12})
    counts = {"gt": [], "gnn": [], "exact": 0, "index_ok": 0}
    for k, ((gfp, gst, ok), (pfp, pst)) in enumerate(zip(gt, pred)):
        xs = np.full(len(gfp), s[k])
        points(axes[0, 0], xs, np.log10(gfp[:, r]), gst, INK, size=10)
        points(axes[0, 1], xs, np.log10(gfp[:, r]), gst, GHOST, z=2, size=10)
        same, pairs = exact(pfp, pst, gfp, gst, args.tol)
        hit = np.zeros(len(pfp), dtype=bool)
        hit[[j for _, j in pairs]] = True
        points(axes[0, 1], np.full(hit.sum(), s[k]), np.log10(pfp[hit, r]), pst[hit], BLUE, size=10)
        axes[0, 1].scatter(np.full((~hit).sum(), s[k]), np.log10(pfp[~hit, r]), marker="x", s=12, c=RED, linewidths=0.9,
                           zorder=4)
        counts["gt"].append(len(gfp))
        counts["gnn"].append(len(pfp))
        counts["exact"] += int(same)
        counts["index_ok"] += int(ok)
    for ax in axes[1]:
        ax.step(s, counts["gt"], where="mid", color=INK, lw=1.6, label="ground truth")
    axes[1, 1].scatter(s, counts["gnn"], s=8, color=BLUE, zorder=3, label="GNN")
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.axvline(1.0, color=GRID, lw=0.8, zorder=0)
    axes[0, 1].sharey(axes[0, 0])
    axes[1, 1].sharey(axes[1, 0])
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)
    axes[0, 0].set_ylabel(f"{args.readout} at the fixed point (log10)")
    axes[1, 0].set_ylabel("fixed points")
    for ax in axes[1]:
        ax.set_xlabel(f"production of {args.sweep_gene}, relative to the sample (s)")
    axes[0, 0].set_title("Ground truth (certified solver, whole network)", loc="left")
    axes[0, 1].set_title(f"GNN ({'verified inference' if args.mode == 'verified' else 'inference'})", loc="left")
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec="white", label="stable"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=INK, label="unstable"),
               Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", label="GNN, matches ground truth"),
               Line2D([], [], ls="", marker="x", color=RED, label="GNN, no ground-truth point"),
               Line2D([], [], ls="", marker="o", mfc=GHOST, mec="white", label="ground truth (reference)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    axes[1, 1].legend(loc="upper left", fontsize=7)
    save(fig, out / "fig_bifurcation")
    return {"sweep_gene": args.sweep_gene, "readout": args.readout, "candidates": table, "values": len(s),
            "gnn_exact_values": counts["exact"], "gt_index_sum_ok": counts["index_ok"],
            "gt_counts": counts["gt"], "gnn_counts": counts["gnn"]}


def order_points(gt, gst, ln_tau):
    """Display order shared by all figures: stable points first (A1, A2, ...), then by on/off pattern."""
    level = ln_tau / np.log(10.0)
    return sorted(range(len(gt)), key=lambda i: (int(gst[i]) not in STABLE,
                                                 tuple(-(np.log10(gt[i]) > level).astype(int))))


def slice_plane(args, case, genes, gt, gst, order):
    """(origin, U [2, N], ranges, axis labels, spanning attractors) of the initial-condition plane, in log10.
    attractors: the plane through the three stable states spanning the largest triangle (two stable states:
    through both and the unstable point nearest their midpoint), so their basins are all cut by the slice.
    genes: the two --basin_genes, the other genes at the geometric middle of their range."""
    lo, hi = (np.log10(v) for v in box(case))
    L = np.log10(gt)
    stable = [i for i in order if int(gst[i]) in STABLE]
    if args.basin_plane == "genes":
        a, b = (genes.index(x) for x in args.basin_genes)
        U = np.zeros((2, len(genes)))
        U[0, a] = U[1, b] = 1.0
        origin = 0.5 * (lo + hi)
        origin[[a, b]] = 0.0
        return origin, U, [(lo[a], hi[a]), (lo[b], hi[b])], [f"initial {genes[a]} (log10)",
                                                              f"initial {genes[b]} (log10)"], []
    if len(stable) >= 3:
        import itertools
        def area(t):
            a, b = L[t[1]] - L[t[0]], L[t[2]] - L[t[0]]
            return np.sqrt(max(a @ a * (b @ b) - (a @ b) ** 2, 0.0))
        tri = max(itertools.combinations(stable, 3), key=area)
    elif len(stable) == 2:
        mid = 0.5 * (L[stable[0]] + L[stable[1]])
        others = [i for i in order if i not in stable]
        if not others:
            raise ValueError("two stable states and no unstable point")
        tri = (stable[0], stable[1], min(others, key=lambda i: np.abs(L[i] - mid).max()))
    else:
        raise ValueError("fewer than two stable states: no basin boundary to show")
    p0, p1, p2 = (L[i] for i in tri)
    u1 = (p1 - p0) / np.linalg.norm(p1 - p0)
    w = (p2 - p0) - np.dot(p2 - p0, u1) * u1
    u2 = w / np.linalg.norm(w)
    U = np.stack([u1, u2])
    origin = (p0 + p1 + p2) / 3.0
    c = (np.stack([p0, p1, p2]) - origin) @ U.T
    span = c.max(axis=0) - c.min(axis=0)
    ranges = [(c[:, d].min() - args.margin * span[d], c[:, d].max() + args.margin * span[d]) for d in range(2)]

    def name(u):
        top = np.argsort(-np.abs(u))[:3]
        return ", ".join(f"{genes[j]}{'+' if u[j] > 0 else '-'}" for j in top)
    names = [f"A{order.index(tri[0]) + 1}" if tri[0] in stable else "", f"A{order.index(tri[1]) + 1}"]
    labels = [f"{names[0]} to {names[1]} direction (decades; {name(u1)})",
              f"orthogonal direction (decades; {name(u2)})"]
    return origin, U, ranges, labels, list(tri)


def fig_basins(args, case, genes, gt, gst, pred, pst, pairs, order, device, out):
    origin, U, ranges, labels, spanning = slice_plane(args, case, genes, gt, gst, order)
    lo, hi = (np.log10(v) for v in box(case))
    c1 = np.linspace(*ranges[0], args.grid)
    c2 = np.linspace(*ranges[1], args.grid)
    C1, C2 = np.meshgrid(c1, c2)
    logs = origin + C1.ravel()[:, None] * U[0] + C2.ravel()[:, None] * U[1]
    outside = float(np.mean(np.any((logs < lo) | (logs > hi), axis=1)))
    x0 = 10.0 ** logs                      # any positive start is valid; the flow enters the invariant box
    end = integrate(case, x0, args.ode_steps, args.dt, device)
    stable = [i for i in order if int(gst[i]) in STABLE]
    basin = nearest(end, gt[stable], args.tol).reshape(C1.shape)         # index into stable, -1 unresolved
    found = {stable.index(i) for i, j in pairs if i in stable and int(pst[j]) in STABLE}

    k = len(stable)
    colors = [SERIES[i % len(SERIES)] for i in range(k)]
    extent = [c1[0], c1[-1], c2[0], c2[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for p, ax in enumerate(axes):
        img = np.ones(C1.shape + (4,))
        for i in range(k):
            img[basin == i] = matplotlib.colors.to_rgba(colors[i] if (p == 0 or i in found) else GHOST, 0.55)
        ax.imshow(img, origin="lower", extent=extent, aspect="auto", interpolation="nearest", zorder=0)
        if p == 1:
            missed = np.isin(basin, [i for i in range(k) if i not in found])
            if missed.any():
                ax.contourf(c1, c2, missed.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xlabel(labels[0])
    proj_gt = (np.log10(gt) - origin) @ U.T
    proj_pred = (np.log10(pred) - origin) @ U.T if len(pred) else np.zeros((0, 2))
    points(axes[0], proj_gt[:, 0], proj_gt[:, 1], gst, INK, z=5, size=22)
    points(axes[1], proj_pred[:, 0], proj_pred[:, 1], pst, BLUE, z=5, size=22)
    for ax in axes:
        for n, i in enumerate(stable):
            ax.annotate(f"A{n + 1}", proj_gt[i], xytext=(5, 5), textcoords="offset points", fontsize=8,
                        fontweight="bold", color=INK, zorder=7, annotation_clip=False)
    axes[0].set_ylabel(labels[1])
    axes[0].set_title("Ground truth: basins and fixed points", loc="left")
    axes[1].set_title("GNN: predicted fixed points", loc="left")
    handles = [Patch(facecolor=matplotlib.colors.to_rgba(colors[i], 0.55), label=f"basin of A{i + 1}")
               for i in range(k) if (basin == i).any()]
    if any(i not in found for i in range(k)):
        handles.append(Patch(facecolor=GHOST, hatch="////", label="attractor not predicted"))
    handles += [Line2D([], [], ls="", marker="o", mfc=INK, mec="white", label="stable (projected)"),
                Line2D([], [], ls="", marker="o", mfc="white", mec=INK, label="unstable (projected)")]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 4), bbox_to_anchor=(0.5, -0.02))
    save(fig, out / "fig_basins")
    return {"plane": args.basin_plane, "spanning_points": [int(i) for i in spanning], "grid": args.grid,
            "share_of_slice_outside_invariant_box": outside, "resolved_share": float((basin >= 0).mean()),
            "share_of_plane_in_predicted_basins": float(np.isin(basin, sorted(found)).mean()),
            "attractors": k, "attractors_in_plane": int(sum((basin == i).any() for i in range(k))),
            "attractors_predicted": len(found), "axis_labels": labels}


def fig_states(args, genes, gt, gst, pred, pst, pairs, ln_tau, order, out):
    level = ln_tau / np.log(10.0)
    match = {i: j for i, j in pairs}
    extra = [j for j in range(len(pred)) if j not in match.values()]
    rows = len(order) + len(extra)
    left = np.full((rows, len(genes)), np.nan)
    right = np.full((rows, len(genes)), np.nan)
    labels = []
    n_stable = sum(int(s) in STABLE for s in gst)
    for r, i in enumerate(order):
        left[r] = np.log10(gt[i]) - level
        if i in match:
            right[r] = np.log10(pred[match[i]]) - level
        labels.append(f"A{r + 1}" if int(gst[i]) in STABLE else f"U{r + 1 - n_stable}")
    for r, j in enumerate(extra, start=len(order)):
        right[r] = np.log10(pred[j]) - level
        labels.append("extra")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.9 + 0.17 * rows), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, data, title in ((axes[0], left, "Ground truth"), (axes[1], right, "GNN")):
        ax.add_patch(plt.Rectangle((-0.5, -0.5), len(genes), rows, facecolor="white", hatch="////",
                                   edgecolor=GHOST, lw=0, zorder=0))
        im = ax.imshow(np.clip(data, -2, 2), cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto", zorder=1,
                       interpolation="nearest")
        ax.set_xticks(range(len(genes)), genes, rotation=60, ha="right")
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(genes)), minor=True)
        ax.set_yticks(np.arange(-0.5, rows), minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
    axes[0].set_yticks(range(rows), labels)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("decades above the on/off level")
    cb.outline.set_visible(False)
    fig.supxlabel("A stable (as in the basin figure), U unstable. Hatched: no prediction for this point.", color=MUTED, fontsize=7, x=0.1,
                  ha="left", y=-0.3 - 0.3 / max(rows, 1))
    save(fig, out / "fig_states")


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {stem}.png/.pdf", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Ground truth and GNN side by side for one sample")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--forced", nargs="+", required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("gnn", "verified"), default="gnn")
    ap.add_argument("--case", default="auto", help="auto, typical, or a case index")
    ap.add_argument("--refine_steps", type=int, default=15)
    ap.add_argument("--max_calls", type=int, default=20000)
    ap.add_argument("--tol", type=float, default=0.5, help="decades; as validate.py score")
    ap.add_argument("--sweep_gene", default="auto", help="gene name or auto (see pick_sweep)")
    ap.add_argument("--readout", default="auto", help="gene name or auto (see pick_sweep)")
    ap.add_argument("--sweep_decades", type=float, default=1.5)
    ap.add_argument("--sweep_points", type=int, default=121)
    ap.add_argument("--basin_plane", choices=("attractors", "genes"), default="attractors")
    ap.add_argument("--margin", type=float, default=0.3, help="attractor plane: margin around the spanning points, share of their span")
    ap.add_argument("--basin_genes", nargs=2, default=None, help="with --basin_plane genes")
    ap.add_argument("--grid", type=int, default=150)
    ap.add_argument("--ode_steps", type=int, default=4000)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()

    device = torch_device(args.no_cuda)
    d = args.data_dir / args.network
    meta = json.loads((d / "meta.json").read_text())
    genes, n = meta["genes"], meta["n_genes"]
    ds = load_composition(d)
    pipe = make_pipeline(args, device)
    if args.case in ("auto", "typical"):
        i, selection = choose_case(args, ds, pipe, n)
    else:
        i, selection = int(args.case), {"rule": "given"}
    case = [np.asarray(ds[k][i], dtype=np.float64) for k in CASE_KEYS]
    out = args.out_dir / f"{args.network}_case{i}_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)

    gt, gst, index_ok = certified([case], device)[0]
    stored, sstab = (np.asarray(a) for a in case_fixed_points(ds, i))
    same_as_stored, _ = exact(gt, gst, stored.reshape(-1, n), sstab, 1e-3)
    pred, pst = predict(pipe, case, n)
    is_exact, pairs = exact(pred, pst, gt, gst, args.tol)
    print(f"{args.network} case {i}: ground truth {len(gt)} fixed points ({sum(int(s) in STABLE for s in gst)} "
          f"stable), index sum ok {index_ok}, equals stored {same_as_stored} | GNN {len(pred)}, exact {is_exact}",
          flush=True)

    summary = {"network": args.network, "case": i, "mode": args.mode, "selection": selection,
               "ground_truth": {"fixed_points": len(gt), "index_sum_ok": index_ok,
                                "equals_stored_decomposed": same_as_stored},
               "gnn": {"fixed_points": len(pred), "exact": is_exact, "matched": len(pairs)}}
    summary["bifurcation"] = fig_bifurcation(args, case, genes, pipe, device, out)
    ln_tau = np.load(d / "ln_tau.npy")[i]
    order = order_points(gt, gst, ln_tau)
    try:
        summary["basins"] = fig_basins(args, case, genes, gt, gst, pred, pst, pairs, order, device, out)
    except ValueError as e:
        summary["basins"] = {"skipped": str(e)}
        print(f"basin figure skipped: {e}")
    fig_states(args, genes, gt, gst, pred, pst, pairs, ln_tau, order, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
