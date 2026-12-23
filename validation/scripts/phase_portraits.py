"""2-D phase portraits, ground truth and GNN side by side, for one SCC call of a validation network.

    PYTHONPATH=$REPO python validation/scripts/phase_portraits.py \
        --data_dir work/validation/racipe/all --network shin2025 \
        --root release/root_seed{0,1,2}.pt --forced release/forced_seed{0,1,2}.pt \
        --out_dir logs/validation/phase_portraits

An SCC call is one SCC of one parameter set under one fixed state of its parent SCCs (for a root SCC the
only call). Under a fixed parent state the SCC is an autonomous ODE, so:
  2-gene SCC   the portrait is EXACT: the flow of the two genes (in log10 coordinates), every fixed point,
               and through every saddle its stable manifold (the separatrix between basins, bold) and its
               unstable manifold (thin, running to the stable states it joins).
  larger SCC   the portrait is a PROJECTION: real trajectories of the full SCC, started on a grid in the
               plane through three of its stable states (two plus the saddle between them), drawn in that
               plane. Projected curves may cross; separatrices are not drawn (they are hypersurfaces).
Left: ground truth (certified interval solver on the SCC; stability from the exact Jacobian).
Right: the GNN call that the pipeline makes for this SCC (--mode gnn: ensemble slots and --refine_steps
Newton steps, as in the reported scores; --mode verified: verify.py). What on the right comes from the GNN:
the number of points, their positions (the network's output, then --refine_steps Newton steps on the exact
equations; the raw output is drawn as open triangles) and their stability class (the network's stability
head, not the Jacobian). What does not: the flow, drawn light, is the exact flow for reference, and the bold
curves are traced with the exact equations from the GNN's OWN predicted saddles. So once the points agree
the curves agree by construction; a saddle the GNN misses leaves its separatrix out.

--scc auto: the 2-gene SCC if the network has one (shin2025: SREBF1, YY1), else the largest SCC
(krumsiek2011: the 8-gene root). --case auto: among calls of that SCC with at least two stable states,
those where the GNN's set equals the ground truth (count, every point within --tol decades, stability);
the one with the most fixed points (ties: most stable, lowest case). --case typical: the exact call with
the median number of fixed points. The share of exact calls is written to summary.json.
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
    if args.scc != "auto":
        want = sorted(meta["genes"].index(g) for g in args.scc)
        for s in dag.sccs:
            if sorted(s.genes) == want:
                return s.scc_id
        raise SystemExit(f"no SCC with genes {args.scc}")
    multi = [s for s in dag.sccs if s.n > 1]
    two = [s for s in multi if s.n == 2]
    return (two[0] if two else max(multi, key=lambda s: s.n)).scc_id


def gnn_call(pipe, args, scc, u):
    if args.mode == "verified":
        return pipe.verified(scc, u)
    return infer_scc(scc, u, pipe.root, pipe.forced, pipe.device, args.refine_steps)


def as_arrays(points, n):
    x = np.asarray([p[0] for p in points], dtype=np.float64).reshape(-1, n)
    s = np.asarray([int(p[1]) for p in points], dtype=np.int64)
    return x, s


def collect(args, ds, meta, pipe, device):
    """Every call of the target SCC: (case, u, scc, gt points, gt stab, pred points, pred stab, exact)."""
    cases = [[ds[k][i] for k in CASE_KEYS] for i in range(n_cases(ds))]
    if args.case not in ("auto", "typical"):
        cases_idx = [int(args.case)]
    else:
        cases_idx = list(range(len(cases)))
    tables = validate.solve_walk([cases[i] for i in cases_idx], seeded_generator(device, args.seed), device,
                                 args.max_calls)
    calls = []
    for i, table in zip(cases_idx, tables):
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
            pred, pst = as_arrays(gnn_call(pipe, args, scc, u), scc.n)
            ok, _ = pt.exact(pred, pst, gt, gst, args.tol)
            calls.append({"case": i, "u": u, "scc": scc, "gt": gt, "gst": gst, "pred": pred, "pst": pst,
                          "exact": bool(ok)})
    for c in calls:     # does the slice hold a stable state of the WHOLE network (upstream genes at a stable state)?
        adj, T, nh, F = (np.asarray(cases[c["case"]][k], dtype=np.float64) for k in (0, 3, 4, 5))
        full, fst = (np.asarray(a) for a in case_fixed_points(ds, c["case"]))
        full = full.reshape(-1, adj.shape[0])
        inside = set(c["scc"].genes)
        n_stable = 0
        for x, s in zip(full, fst):
            u = np.ones(c["scc"].n)
            for li, gi in enumerate(c["scc"].genes):
                for gj in np.flatnonzero(adj[:, gi]):
                    if gj not in inside:
                        r = (max(x[gj], 1e-300) / T[gj, gi]) ** nh[gj, gi]
                        u[li] *= (F[gj, gi] * r + 1.0) / (r + 1.0)
            if np.allclose(u, c["u"], rtol=1e-5) and int(s) in STABLE:
                n_stable += 1
        c["whole_network_stable_states_in_slice"] = n_stable
    for c in calls:     # the network's own positions, before any Newton step (shown next to the refined ones)
        raw = infer_scc(c["scc"], c["u"], pipe.root, pipe.forced, pipe.device, 0) if args.mode == "gnn" else []
        c["raw"] = as_arrays(raw, c["scc"].n)[0] if len(raw) else np.zeros((0, c["scc"].n))
    return calls


def choose(args, calls):
    multi = [c for c in calls if sum(int(s) in STABLE for s in c["gst"]) >= 2
             and c["whole_network_stable_states_in_slice"] >= 2]
    good = [c for c in multi if c["exact"]]
    info = {"calls": len(calls), "calls_with_2plus_stable_whole_network_states": len(multi), "exact_among_those": len(good),
            "rate_note": "calls whose slice holds >= 2 stable states of the whole network",
            "exact_all_calls": sum(c["exact"] for c in calls)}
    pool = good if args.case in ("auto", "typical") else calls
    if not pool:
        raise SystemExit("no exact call with two or more stable states; pass --case or --mode verified")
    if args.case == "typical":
        pool = sorted(pool, key=lambda c: (len(c["gt"]), c["case"]))
        return pool[len(pool) // 2], dict(info, rule="median number of fixed points among exact calls")
    pick = sorted(pool, key=lambda c: (-len(c["gt"]), -sum(int(s) in STABLE for s in c["gst"]), c["case"]))[0]
    rule = "most fixed points among exact calls with >= 2 stable states (ties: most stable, lowest case)"
    return pick, dict(info, rule=rule if args.case == "auto" else "given case, richest call")


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_points(ax, Y, stab, color, z=6, size=34):
    on = np.array([int(s) in STABLE for s in stab], dtype=bool)
    ax.scatter(Y[~on, 0], Y[~on, 1], s=size, facecolors="white", edgecolors=color, linewidths=1.2, zorder=z,
               clip_on=False)
    ax.scatter(Y[on, 0], Y[on, 1], s=size * 1.3, c=color, edgecolors="white", linewidths=0.6, zorder=z + 0.5,
               clip_on=False)


def exact_portrait(args, call, genes, out):
    scc, case = call["scc"], sub_case(call["scc"], call["u"])
    lo, hi = (np.log10(v) for v in pt.box(case))
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    g1, g2 = np.linspace(lo[0], hi[0], args.grid), np.linspace(lo[1], hi[1], args.grid)
    Y1, Y2 = np.meshgrid(g1, g2)
    V = field(case, np.stack([Y1.ravel(), Y2.ravel()], axis=1))
    U1, U2 = V[:, 0].reshape(Y1.shape), V[:, 1].reshape(Y1.shape)
    speed = np.hypot(U1, U2)
    names = [genes[g] for g in scc.genes]

    gt_y, pr_y = np.log10(call["gt"]), np.log10(call["pred"]) if len(call["pred"]) else np.zeros((0, 2))
    pairs = match_fixed_points(call["gt"], call["pred"], args.tol)
    skeletons = []
    for Y, st in ((gt_y, call["gst"]), (pr_y, call["pst"])):
        sad = [y for y, s in zip(Y, st) if int(s) == 4]
        sta = np.array([y for y, s in zip(Y, st) if int(s) in STABLE]).reshape(-1, 2)
        skeletons.append(manifolds(case, sad, sta, lo, hi))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for p, ax in enumerate(axes):
        ax.streamplot(g1, g2, U1, U2, density=args.density, color=INK if p == 0 else GHOST,
                      linewidth=0.55, arrowsize=0.7, zorder=1)
        sep, unst = skeletons[p]
        color = INK if p == 0 else BLUE
        for c in unst:
            ax.plot(c[:, 0], c[:, 1], color=color, lw=1.0, zorder=3)
        for c in sep:
            ax.plot(c[:, 0], c[:, 1], color=color, lw=2.6, zorder=4)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel(f"{names[0]} (log10)")
    draw_points(axes[0], gt_y, call["gst"], INK)
    hit = np.zeros(len(pr_y), dtype=bool)
    hit[[j for _, j in pairs]] = True
    found = {i for i, _ in pairs}
    miss = [i for i in range(len(gt_y)) if i not in found]
    if miss:
        draw_points(axes[1], gt_y[miss], call["gst"][miss], GHOST, z=5)
    draw_points(axes[1], pr_y[hit], call["pst"][hit], BLUE)
    if (~hit).any():
        axes[1].scatter(pr_y[~hit, 0], pr_y[~hit, 1], marker="x", s=40, c=RED, linewidths=1.4, zorder=7)
    raw_y = np.log10(call["raw"]) if len(call["raw"]) else np.zeros((0, 2))
    if len(raw_y):
        axes[1].scatter(raw_y[:, 0], raw_y[:, 1], marker="^", s=22, facecolors="none", edgecolors=BLUE,
                        linewidths=0.9, zorder=8, clip_on=False)
    axes[0].set_ylabel(f"{names[1]} (log10)")
    axes[0].set_title("Ground truth", loc="left")
    axes[1].set_title(f"GNN ({'verified inference' if args.mode == 'verified' else 'inference'})", loc="left")
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec="white", ms=7, label="stable"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=6, label="saddle / unstable"),
               Line2D([], [], color=INK, lw=2.6, label="separatrix (stable manifold of a saddle)"),
               Line2D([], [], color=INK, lw=1.0, label="unstable manifold of a saddle"),
               Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", ms=7,
                      label=f"GNN prediction (after {args.refine_steps} Newton steps)" if args.mode == "gnn"
                      else "GNN prediction (verified)"),
               Line2D([], [], ls="", marker="x", color=RED, ms=6, label="GNN, no ground-truth point")]
    if len(raw_y):
        handles.append(Line2D([], [], ls="", marker="^", mfc="none", mec=BLUE, ms=6,
                              label="GNN output before Newton"))
    if miss:
        handles.append(Line2D([], [], ls="", marker="o", mfc=GHOST, mec="white", ms=7, label="missed by GNN"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    pt.save(fig, out / "fig_phase_portrait")
    raw_err = [float(np.abs(np.log10(call["raw"]) - np.log10(g)).max(axis=1).min()) for g in call["gt"]] \
        if len(call["raw"]) else []
    return {"raw_distance_to_each_gt_point_decades": raw_err, "kind": "exact 2-D", "genes": names, "separatrices_gt": len(skeletons[0][0]) // 2,
            "separatrices_gnn": len(skeletons[1][0]) // 2}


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
    paths = [10.0 ** starts]
    x = 10.0 ** starts
    times = np.concatenate([[0.0], np.geomspace(1e-3, args.time, args.frames)])     # fine early, coarse late
    for t0, t1 in zip(times[:-1], times[1:]):
        sub = max(1, int(np.ceil((t1 - t0) / args.dt)))
        x = pt.integrate(case, x, sub, (t1 - t0) / sub, device)
        paths.append(x)
    proj = np.stack([(np.log10(p) - origin) @ U.T for p in paths], axis=1)      # [starts, frames + 1, 2]

    def name(v):
        top = np.argsort(-np.abs(v))[:3]
        return ", ".join(f"{names[j]}{'+' if v[j] > 0 else '-'}" for j in top)

    pairs = match_fixed_points(call["gt"], call["pred"], args.tol)
    gt_y = (L - origin) @ U.T
    pr_y = (np.log10(call["pred"]) - origin) @ U.T if len(call["pred"]) else np.zeros((0, 2))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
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
    draw_points(axes[0], gt_y, call["gst"], INK)
    hit = np.zeros(len(pr_y), dtype=bool)
    hit[[j for _, j in pairs]] = True
    found = {i for i, _ in pairs}
    miss = [i for i in range(len(gt_y)) if i not in found]
    if miss:
        draw_points(axes[1], gt_y[miss], call["gst"][miss], GHOST, z=5)
    draw_points(axes[1], pr_y[hit], call["pst"][hit], BLUE)
    if (~hit).any():
        axes[1].scatter(pr_y[~hit, 0], pr_y[~hit, 1], marker="x", s=40, c=RED, linewidths=1.4, zorder=7)
    axes[0].set_ylabel(f"direction 2 (decades; {name(U[1])})")
    axes[0].set_title("Ground truth (trajectories projected)", loc="left")
    axes[1].set_title(f"GNN ({'verified inference' if args.mode == 'verified' else 'inference'})", loc="left")
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec="white", ms=7, label="stable"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=6, label="saddle / unstable"),
               Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", ms=7, label="GNN prediction"),
               Line2D([], [], ls="", marker="x", color=RED, ms=6, label="GNN, no ground-truth point")]
    if miss:
        handles.append(Line2D([], [], ls="", marker="o", mfc=GHOST, mec="white", ms=7, label="missed by GNN"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    pt.save(fig, out / "fig_phase_portrait")
    return {"kind": "projection of an n-D SCC", "genes": names, "plane_through": [int(i) for i in tri],
            "axes": [name(U[0]), name(U[1])]}


def main():
    ap = argparse.ArgumentParser(description="2-D phase portraits, ground truth and GNN side by side")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--forced", nargs="+", required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--scc", nargs="*", default="auto", help="gene names of the SCC, or auto")
    ap.add_argument("--case", default="auto", help="auto, typical, or a case index")
    ap.add_argument("--mode", choices=("gnn", "verified"), default="gnn")
    ap.add_argument("--refine_steps", type=int, default=15)
    ap.add_argument("--max_calls", type=int, default=20000)
    ap.add_argument("--tol", type=float, default=0.5)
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
    pipe = pt.make_pipeline(args, device)
    calls = collect(args, ds, meta, pipe, device)
    call, selection = choose(args, calls)
    out = args.out_dir / f"{args.network}_case{call['case']}_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.network} case {call['case']}: SCC {[genes[g] for g in call['scc'].genes]}, ground truth "
          f"{len(call['gt'])} fixed points ({sum(int(s) in STABLE for s in call['gst'])} stable), GNN "
          f"{len(call['pred'])}, exact {call['exact']} | {selection}", flush=True)
    if call["scc"].n == 2:
        info = exact_portrait(args, call, genes, out)
    else:
        info = projected_portrait(args, call, genes, device, out)
    summary = {"network": args.network, "case": call["case"], "mode": args.mode, "selection": selection,
               "parent_input_u": call["u"].tolist(),
               "whole_network_stable_states_in_slice": call["whole_network_stable_states_in_slice"], "ground_truth_points": len(call["gt"]),
               "gnn_points": len(call["pred"]), "exact": call["exact"], "portrait": info}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
