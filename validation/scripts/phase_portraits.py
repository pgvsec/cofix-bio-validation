"""Phase portraits of one SCC call: ground truth, the pure GNN and the GNN after Newton refinement.

    PYTHONPATH=$REPO python validation/scripts/phase_portraits.py \
        --data_dir work/validation/racipe/all --network shin2025 --case success \
        --root release/root_seed{0,1,2}.pt --forced release/forced_seed{0,1,2}.pt \
        --out_dir logs/validation/phase_portraits

An SCC call is one SCC of one parameter set under one fixed state of its parent SCCs. With the parents at a
fixed point, the SCC is an autonomous ODE on an invariant plane or subspace of the whole network, so:
  2-gene SCC   EXACT portrait: the flow of the two genes in log10 coordinates, every fixed point, and
               through every saddle its stable manifold (separatrix, bold) and unstable manifold (thin).
  larger SCC   PROJECTION: real trajectories of the whole SCC, started on a grid in the plane through
               three of its fixed points (stable states, or two and the saddle nearest their midpoint).

Three panels, all on the same axes:
  Ground truth        certified interval solver; stability from the exact Jacobian; flow and manifolds
                      integrated from the exact equations.
  GNN, no Newton      the network's own output: the count head's k slots, their positions and the
                      stability head's labels. Nothing from the equations.
  GNN + Newton        the same k slots after --refine_steps Newton steps on the exact equations (the
                      released pipeline). The count and the stability labels are still the network's.
In the two GNN panels the light flow is the exact flow, drawn only as a reference, and no curve is drawn:
the GNN predicts points and labels, nothing else. Markers: blue = a predicted point matched to a true one
(within --tol decades in every gene), orange ring = matched but with the wrong stability, red x = a predicted
point with no true point, grey = a true point the GNN missed.

--case success   among calls whose slice holds >= 2 stable states of the WHOLE network: the GNN + Newton
                 set equals the ground truth (count, positions, stability); the one with most fixed points
--case typical   among the same calls, regardless of the outcome: the one with the median number of fixed
                 points (ties: lowest case)
--case failure   among the same calls where GNN + Newton is NOT exact: the median number of fixed points
--case <i>       model i, its richest call
summary.json gives the rule, the rates among those calls (exact, recall) for both GNN panels, and the
position error of the pure GNN.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate  # noqa: E402
from assemble import decompose_grn, infer_scc  # noqa: E402
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases  # noqa: E402
from evaluate import match_fixed_points, seeded_generator  # noqa: E402
from network import torch_device  # noqa: E402
import portraits as pt  # noqa: E402   certified(), integrate(), exact(), style

INK, MUTED, GHOST, BLUE, RED = pt.INK, pt.MUTED, pt.GHOST, pt.BLUE, pt.RED
STABLE = validate.STABLE
LN10 = np.log(10.0)


# ---------------------------------------------------------------------------
# The SCC as an autonomous system
# ---------------------------------------------------------------------------
def sub_case(scc, u):
    """[adj, P, K, T, nh, F] of the SCC with its parents fixed (their effect is the factor u on P)."""
    return [scc.adj_intra.astype(np.float64), (scc.P * u).astype(np.float64), scc.K.astype(np.float64),
            scc.T.astype(np.float64), scc.nh.astype(np.float64), scc.F.astype(np.float64)]


def field(case, y):
    """d(log10 x)/dt at y = log10 x [M, n]."""
    adj, P, K, T, nh, F = case
    edge = adj != 0
    x = 10.0 ** y
    lnr = nh * (np.log(x)[:, :, None] - np.log(np.where(edge, T, 1.0)))
    H = np.where(edge, F + (1.0 - F) / (1.0 + np.exp(np.clip(lnr, -700, 700))), 1.0)
    return (P * H.prod(axis=1) - K * x) / (x * LN10)


def jacobian(case, y, h=1e-5):
    n = len(y)
    J = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        J[:, j] = (field(case, (y + e)[None])[0] - field(case, (y - e)[None])[0]) / (2 * h)
    return J


def trace(case, y0, sign, lo, hi, stops, step=0.004, max_steps=6000):
    """Curve from y0 along sign * field, by arc length (RK2), until it leaves [lo, hi], stalls, or comes
    within 0.02 decades of a point in stops."""
    span = np.max(hi - lo)
    y, path = np.array(y0, dtype=np.float64), [np.array(y0, dtype=np.float64)]
    for _ in range(max_steps):
        v = sign * field(case, y[None])[0]
        nv = np.linalg.norm(v)
        if not np.isfinite(nv) or nv < 1e-12:
            break
        mid = y + 0.5 * step * span * v / nv
        v2 = sign * field(case, mid[None])[0]
        n2 = np.linalg.norm(v2)
        if not np.isfinite(n2) or n2 < 1e-12:
            break
        y = y + step * span * v2 / n2
        path.append(y.copy())
        if np.any(y < lo) or np.any(y > hi):
            break
        if len(stops) and np.min(np.abs(stops - y).max(axis=1)) < 0.02:
            break
    return np.array(path)


def manifolds(case, saddles, stables, lo, hi):
    """(stable manifold curves, unstable manifold curves) of every 2-D saddle (y coordinates)."""
    sep, unst = [], []
    for ys in saddles:
        w, V = np.linalg.eig(jacobian(case, ys))
        if np.iscomplexobj(w) and np.abs(w.imag).max() > 1e-9:
            continue
        w, V = w.real, V.real
        for k, sign, out in ((int(np.argmin(w)), -1.0, sep), (int(np.argmax(w)), 1.0, unst)):
            for d in (1.0, -1.0):
                out.append(trace(case, ys + d * 1e-3 * V[:, k], sign, lo, hi, stables if sign > 0 else []))
    return sep, unst


# ---------------------------------------------------------------------------
# Calls and the choice of one
# ---------------------------------------------------------------------------


def target_scc(args, meta, dag):
    if args.scc == ["largest"]:
        return max(dag.sccs, key=lambda s: s.n).scc_id
    if args.scc != "auto":
        want = sorted(meta["genes"].index(g) for g in args.scc)
        for s in dag.sccs:
            if sorted(s.genes) == want:
                return s.scc_id
        raise SystemExit(f"no SCC with genes {args.scc}")
    multi = [s for s in dag.sccs if s.n > 1]
    two = [s for s in multi if s.n == 2]
    return (two[0] if two else max(multi, key=lambda s: s.n)).scc_id


def as_arrays(points, n):
    x = np.asarray([p[0] for p in points], dtype=np.float64).reshape(-1, n)
    s = np.asarray([int(p[1]) for p in points], dtype=np.int64)
    return x, s


def stable_states_in_slice(ds, case, i, scc, u):
    """Stable states of the whole network whose upstream genes put this SCC under the forcing u."""
    adj, T, nh, F = (np.asarray(case[k], dtype=np.float64) for k in (0, 3, 4, 5))
    full, fst = (np.asarray(a) for a in case_fixed_points(ds, i))
    full = full.reshape(-1, adj.shape[0])
    inside, count = set(scc.genes), 0
    for x, s in zip(full, fst):
        v = np.ones(scc.n)
        for li, gi in enumerate(scc.genes):
            for gj in np.flatnonzero(adj[:, gi]):
                if gj not in inside:
                    r = (max(x[gj], 1e-300) / T[gj, gi]) ** nh[gj, gi]
                    v[li] *= (F[gj, gi] * r + 1.0) / (r + 1.0)
        count += bool(np.allclose(v, u, rtol=1e-5) and int(s) in STABLE)
    return count


def outcome(pred, pst, gt, gst, tol):
    """(found, exact, wrong stability among found) of a predicted set against the true one."""
    pairs = match_fixed_points(gt, pred, tol)
    wrong = sum((int(gst[i]) in STABLE) != (int(pst[j]) in STABLE) for i, j in pairs)
    exact = len(pred) == len(gt) == len(pairs) and wrong == 0
    return len(pairs), exact, wrong


def collect(args, ds, meta, pipe, device):
    """Every call of the target SCC, with the ground truth and both GNN outputs."""
    cases = [[ds[k][i] for k in CASE_KEYS] for i in range(n_cases(ds))]
    idx = list(range(len(cases))) if args.case in ("success", "typical", "failure") else [int(args.case)]
    tables = validate.solve_walk([cases[i] for i in idx], seeded_generator(device, args.seed), device,
                                 args.max_calls)
    calls = []
    for i, table in zip(idx, tables):
        if table is None:
            continue
        dag = decompose_grn(*cases[i])
        sid = target_scc(args, meta, dag)
        scc = dag.sccs[sid]
        for (key_id, ub), (points, _) in table.items():
            if key_id != sid:
                continue
            u = np.frombuffer(ub, dtype=np.float64).copy() if len(ub) == 8 * scc.n else \
                np.frombuffer(ub, dtype=np.float32).astype(np.float64)
            gt, gst = as_arrays(points, scc.n)
            c = {"case": i, "u": u, "scc": scc, "gt": gt, "gst": gst}
            for tag, steps in (("raw", 0), ("gnn", args.refine_steps)):
                c[tag], c[tag + "_st"] = as_arrays(infer_scc(scc, u, pipe.root, pipe.forced, device, steps), scc.n)
                c[tag + "_found"], c[tag + "_exact"], c[tag + "_wrong"] = outcome(c[tag], c[tag + "_st"], gt, gst,
                                                                                   args.tol)
            c["raw_error"] = [float(np.abs(np.log10(c["raw"]) - np.log10(g)).max(axis=1).min()) if len(c["raw"])
                              else float("nan") for g in gt]
            c["slice_stable"] = stable_states_in_slice(ds, cases[i], i, scc, u)
            calls.append(c)
    return calls


def choose(args, calls):
    multi = [c for c in calls if sum(int(s) in STABLE for s in c["gst"]) >= 2 and c["slice_stable"] >= 2]
    pts = sum(len(c["gt"]) for c in multi)
    info = {"calls_of_this_scc": len(calls),
            "calls_with_2plus_whole_network_stable_states": len(multi),
            "rates_among_those": {
                tag: {"exact": float(np.mean([c[tag + "_exact"] for c in multi])) if multi else None,
                      "recall": sum(c[tag + "_found"] for c in multi) / pts if pts else None}
                for tag in ("raw", "gnn")},
            "matching_tolerance_decades": args.tol}
    if args.case not in ("success", "typical", "failure"):
        if not calls:
            raise SystemExit("no call of that SCC in that case")
        pick = max(calls, key=lambda c: (len(c["gt"]), sum(int(s) in STABLE for s in c["gst"])))
        return pick, dict(info, rule="given case, its call with the most fixed points")
    pool = {"success": [c for c in multi if c["gnn_exact"]], "typical": multi,
            "failure": [c for c in multi if not c["gnn_exact"]]}[args.case]
    if not pool:
        raise SystemExit(f"no call for --case {args.case}")
    if args.case == "success":
        pick = sorted(pool, key=lambda c: (-len(c["gt"]), -sum(int(s) in STABLE for s in c["gst"]), c["case"]))[0]
        rule = "GNN + Newton exact; most fixed points (ties: most stable, lowest case)"
    else:
        pool = sorted(pool, key=lambda c: (len(c["gt"]), c["case"]))
        pick = pool[len(pool) // 2]
        rule = ("median number of fixed points among all those calls" if args.case == "typical"
                else "median number of fixed points among those where GNN + Newton is not exact")
    return pick, dict(info, rule=rule, pool=len(pool))


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
ORANGE = "#f47230"


def draw_points(ax, Y, stab, color, z=6, size=34):
    on = np.array([int(s) in STABLE for s in stab], dtype=bool)
    ax.scatter(Y[~on, 0], Y[~on, 1], s=size, facecolors="white", edgecolors=color, linewidths=1.2, zorder=z,
               clip_on=False)
    ax.scatter(Y[on, 0], Y[on, 1], s=size * 1.3, c=color, edgecolors="white", linewidths=0.6, zorder=z + 0.5,
               clip_on=False)


def draw_prediction(ax, call, tag, project, tol):
    """Matched (blue, orange ring if the stability is wrong), unmatched (red x), missed (grey)."""
    pred, pst = call[tag], call[tag + "_st"]
    gt_y = project(call["gt"])
    pr_y = project(pred) if len(pred) else np.zeros((0, 2))
    pairs = match_fixed_points(call["gt"], pred, tol)
    found = {i for i, _ in pairs}
    miss = [i for i in range(len(gt_y)) if i not in found]
    if miss:
        draw_points(ax, gt_y[miss], call["gst"][miss], GHOST, z=5)
    hit = [j for _, j in pairs]
    draw_points(ax, pr_y[hit], pst[hit], BLUE)
    bad = [j for i, j in pairs if (int(call["gst"][i]) in STABLE) != (int(pst[j]) in STABLE)]
    if bad:
        ax.scatter(pr_y[bad, 0], pr_y[bad, 1], s=150, facecolors="none", edgecolors=ORANGE, linewidths=1.6,
                   zorder=8, clip_on=False)
    extra = [j for j in range(len(pr_y)) if j not in hit]
    if extra:
        ax.scatter(pr_y[extra, 0], pr_y[extra, 1], marker="x", s=40, c=RED, linewidths=1.4, zorder=7,
                   clip_on=False)
    return {"predicted": len(pred), "matched": len(pairs), "wrong_stability": len(bad), "spurious": len(extra),
            "missed": len(miss)}


def panel_titles(axes, args, call):
    m = len(call["gt"])
    axes[0].set_title(f"Ground truth: {m} fixed points", loc="left")
    axes[1].set_title(f"GNN, no Newton: {call['raw_found']}/{m} found", loc="left")
    axes[2].set_title(f"GNN + {args.refine_steps} Newton steps: {call['gnn_found']}/{m} found", loc="left")


def legend(fig, curves):
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec="white", ms=7, label="stable (true)"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=6, label="unstable (true)")]
    if curves:
        handles += [Line2D([], [], color=INK, lw=2.6, label="separatrix"),
                    Line2D([], [], color=INK, lw=1.0, label="unstable manifold")]
    handles += [Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", ms=7, label="GNN point, matched"),
                Line2D([], [], ls="", marker="o", mfc="none", mec=ORANGE, mew=1.6, ms=10,
                       label="matched, wrong stability"),
                Line2D([], [], ls="", marker="x", color=RED, ms=6, label="GNN point, no true point"),
                Line2D([], [], ls="", marker="o", mfc=GHOST, mec="white", ms=7, label="true point, missed"),
                Line2D([], [], color=GHOST, lw=1.0, label="exact flow (reference only)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.01))


def exact_portrait(args, call, genes, out):
    scc, case = call["scc"], sub_case(call["scc"], call["u"])
    lo, hi = (np.log10(v) for v in pt.box(case))
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    g1, g2 = np.linspace(lo[0], hi[0], args.grid), np.linspace(lo[1], hi[1], args.grid)
    Y1, Y2 = np.meshgrid(g1, g2)
    V = field(case, np.stack([Y1.ravel(), Y2.ravel()], axis=1))
    U1, U2 = V[:, 0].reshape(Y1.shape), V[:, 1].reshape(Y1.shape)
    names = [genes[g] for g in scc.genes]
    gt_y = np.log10(call["gt"])
    sad = [y for y, s in zip(gt_y, call["gst"]) if int(s) == 4]
    sta = np.array([y for y, s in zip(gt_y, call["gst"]) if int(s) in STABLE]).reshape(-1, 2)
    sep, unst = manifolds(case, sad, sta, lo, hi)

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for p, ax in enumerate(axes):
        ax.streamplot(g1, g2, U1, U2, density=args.density, color=INK if p == 0 else GHOST,
                      linewidth=0.55, arrowsize=0.7, zorder=1)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel(f"{names[0]} (log10)")
    for c in unst:
        axes[0].plot(c[:, 0], c[:, 1], color=INK, lw=1.0, zorder=3)
    for c in sep:
        axes[0].plot(c[:, 0], c[:, 1], color=INK, lw=2.6, zorder=4)
    draw_points(axes[0], gt_y, call["gst"], INK)
    project = lambda x: np.log10(x)  # noqa: E731
    marks = {tag: draw_prediction(ax, call, tag, project, args.tol) for tag, ax in zip(("raw", "gnn"), axes[1:])}
    axes[0].set_ylabel(f"{names[1]} (log10)")
    panel_titles(axes, args, call)
    legend(fig, curves=True)
    pt.save(fig, out / "fig_phase_portrait")
    return {"kind": "exact 2-D", "genes": names, "separatrices": len(sep) // 2, "markers": marks}


def projected_portrait(args, call, genes, device, out):
    scc, case = call["scc"], sub_case(call["scc"], call["u"])
    names = [genes[g] for g in scc.genes]
    L = np.log10(call["gt"])
    stable = [i for i, s in enumerate(call["gst"]) if int(s) in STABLE]
    if len(stable) >= 3:
        def area(t):
            a, b = L[t[1]] - L[t[0]], L[t[2]] - L[t[0]]
            return np.sqrt(max(a @ a * (b @ b) - (a @ b) ** 2, 0.0))
        tri = max(itertools.combinations(stable, 3), key=area)
    else:
        mid = 0.5 * (L[stable[0]] + L[stable[1]])
        others = [i for i in range(len(L)) if i not in stable]
        tri = (stable[0], stable[1], min(others, key=lambda i: np.abs(L[i] - mid).max()))
    p0, p1, p2 = (L[i] for i in tri)
    u1 = (p1 - p0) / np.linalg.norm(p1 - p0)
    w = (p2 - p0) - np.dot(p2 - p0, u1) * u1
    U = np.stack([u1, w / np.linalg.norm(w)])
    origin = (p0 + p1 + p2) / 3.0
    c = (np.stack([p0, p1, p2]) - origin) @ U.T
    span = c.max(axis=0) - c.min(axis=0)
    r = [(c[:, d].min() - 0.35 * span[d], c[:, d].max() + 0.35 * span[d]) for d in range(2)]
    s1, s2 = np.meshgrid(np.linspace(*r[0], args.starts), np.linspace(*r[1], args.starts))
    starts = origin + s1.ravel()[:, None] * U[0] + s2.ravel()[:, None] * U[1]
    paths, x = [10.0 ** starts], 10.0 ** starts
    times = np.concatenate([[0.0], np.geomspace(1e-3, args.time, args.frames)])     # fine early, coarse late
    for t0, t1 in zip(times[:-1], times[1:]):
        sub = max(1, int(np.ceil((t1 - t0) / args.dt)))
        x = pt.integrate(case, x, sub, (t1 - t0) / sub, device)
        paths.append(x)
    proj = np.stack([(np.log10(p) - origin) @ U.T for p in paths], axis=1)      # [starts, frames + 1, 2]

    def name(v):
        top = np.argsort(-np.abs(v))[:3]
        return ", ".join(f"{names[j]}{'+' if v[j] > 0 else '-'}" for j in top)

    project = lambda x: (np.log10(x) - origin) @ U.T  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for p, ax in enumerate(axes):
        color = INK if p == 0 else GHOST
        for path in proj:
            ax.plot(path[:, 0], path[:, 1], color=color, lw=0.6, zorder=1)
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            k = min(int(np.searchsorted(arc, 0.4 * arc[-1])), len(path) - 2)
            ax.annotate("", path[k + 1], path[k], arrowprops=dict(arrowstyle="-|>", color=color, lw=0.6,
                                                                  mutation_scale=7), zorder=2)
        ax.set_xlim(*r[0])
        ax.set_ylim(*r[1])
        ax.set_xlabel(f"direction 1 (decades; {name(U[0])})")
    draw_points(axes[0], project(call["gt"]), call["gst"], INK)
    marks = {tag: draw_prediction(ax, call, tag, project, args.tol) for tag, ax in zip(("raw", "gnn"), axes[1:])}
    axes[0].set_ylabel(f"direction 2 (decades; {name(U[1])})")
    panel_titles(axes, args, call)
    fig.text(0.01, 1.0, f"{scc.n}-gene SCC: trajectories and points projected on the plane through 3 fixed "
             "points; points off the plane can look close", fontsize=7, color=MUTED, va="bottom")
    legend(fig, curves=False)
    pt.save(fig, out / "fig_phase_portrait")
    return {"kind": f"projection of a {scc.n}-gene SCC", "genes": names, "plane_through": [int(i) for i in tri],
            "axes": [name(U[0]), name(U[1])], "markers": marks}


def main():
    ap = argparse.ArgumentParser(description="Phase portraits: ground truth, pure GNN, GNN + Newton")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--forced", nargs="+", required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--scc", nargs="*", default="auto", help="gene names of the SCC, auto (the 2-gene SCC, else the largest) or largest")
    ap.add_argument("--case", default="success", help="success, typical, failure, or a case index")
    ap.add_argument("--refine_steps", type=int, default=15)
    ap.add_argument("--max_calls", type=int, default=20000)
    ap.add_argument("--tol", type=float, default=0.1, help="matching tolerance, decades in every gene")
    ap.add_argument("--grid", type=int, default=200, help="2-D field resolution")
    ap.add_argument("--density", type=float, default=1.4, help="streamline density")
    ap.add_argument("--starts", type=int, default=10, help="projected portrait: starts per side")
    ap.add_argument("--frames", type=int, default=300, help="projected portrait: points per trajectory")
    ap.add_argument("--time", type=float, default=300.0, help="projected portrait: integration time")
    ap.add_argument("--dt", type=float, default=0.02, help="projected portrait: largest time step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()
    if args.scc == []:
        args.scc = "auto"

    device = torch_device(args.no_cuda)
    d = args.data_dir / args.network
    meta = json.loads((d / "meta.json").read_text())
    genes = meta["genes"]
    ds = load_composition(d)
    pipe = validate.real_grn.RealPipeline(args.root, args.forced, device, args.refine_steps, args.max_calls)
    calls = collect(args, ds, meta, pipe, device)
    call, selection = choose(args, calls)
    label = "-".join(genes[g] for g in call["scc"].genes) if call["scc"].n <= 3 else f"{call['scc'].n}gene"
    out = args.out_dir / f"{args.network}_{label}_{args.case}_case{call['case']}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.network} case {call['case']}: SCC {[genes[g] for g in call['scc'].genes]}, ground truth "
          f"{len(call['gt'])} fixed points ({sum(int(s) in STABLE for s in call['gst'])} stable); found: no Newton "
          f"{call['raw_found']}, + Newton {call['gnn_found']} | {selection}", flush=True)
    info = exact_portrait(args, call, genes, out) if call["scc"].n == 2 else \
        projected_portrait(args, call, genes, device, out)
    summary = {"network": args.network, "case": call["case"], "selection": selection,
               "parent_input_u": call["u"].tolist(), "whole_network_stable_states_in_slice": call["slice_stable"],
               "ground_truth_points": len(call["gt"]),
               "no_newton": {"points": len(call["raw"]), "found": call["raw_found"], "exact": call["raw_exact"],
                             "wrong_stability": call["raw_wrong"],
                             "distance_of_nearest_slot_to_each_true_point_decades": call["raw_error"]},
               "with_newton": {"points": len(call["gnn"]), "found": call["gnn_found"], "exact": call["gnn_exact"],
                               "wrong_stability": call["gnn_wrong"]},
               "portrait": info}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
