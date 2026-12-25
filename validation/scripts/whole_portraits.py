"""Whole-network phase portraits: ground truth, the pure GNN and the GNN after Newton refinement.

    PYTHONPATH=$REPO python validation/scripts/whole_portraits.py \
        --data_dir work/validation/racipe/matched --network krumsiek2011 \
        --root release/root_seed{0,1,2}.pt --forced release/forced_seed{0,1,2}.pt \
        --out_dir logs/validation/whole_portraits

One RACIPE model of the WHOLE network (11 or 15 genes), drawn in the plane of two marker genes (--genes;
defaults: PU.1 vs GATA-1 for the myeloid network, YY1 vs KLF5 for the colorectal one). It is a coordinate
projection: trajectories of the full ODE, started at --starts random points of the invariant box, are drawn
in log10 of the two genes, and fixed points that differ only in the other genes fall on the same spot.

  Ground truth     every fixed point of the whole network (certified solver, composed over the SCCs; exact
                   on these networks), stable states labelled by phenotype from the on/off pattern at each
                   gene's RACIPE level.
  GNN, no Newton   the composed prediction of the released pipeline with no Newton step: the count and
                   stability heads' output and the network's positions.
  GNN + Newton     the same with --refine_steps Newton steps per SCC call (the released pipeline).
Markers as in phase_portraits.py. A predicted point matches a true one within --tol decades in EVERY gene of
the network, not only the two drawn.

--case success   among models with >= 2 stable states: GNN + Newton finds every fixed point with the right
                 count; the one with most stable states (ties: most fixed points, lowest model)
--case typical   among the same models: the median share of fixed points found by GNN + Newton (ties: number
                 of fixed points, lowest model)
--case failure   the same median among models where GNN + Newton does not find every fixed point
--case <i>       model i
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate  # noqa: E402
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases  # noqa: E402
from evaluate import match_fixed_points  # noqa: E402
from network import torch_device  # noqa: E402
import portraits as pt  # noqa: E402
import phase_portraits as pp  # noqa: E402

STABLE = validate.STABLE
RULES = ("success", "typical", "failure")
INK, MUTED, GHOST = pt.INK, pt.MUTED, pt.GHOST
DEFAULT_GENES = {"krumsiek2011": ("Pu1", "Gata1"), "shin2025": ("YY1", "KLF5")}
PRETTY = {"Pu1": "PU.1", "Gata1": "GATA-1", "Gata2": "GATA-2", "Cebpa": "C/EBPα", "Fli1": "Fli-1",
          "Fog1": "FOG-1", "Gfi1": "Gfi-1", "cJun": "c-Jun"}


def phenotype(network, on):
    """Phenotype of a stable state from its on/off pattern {gene: bool}; None if it fits none."""
    if network == "krumsiek2011":           # lineage markers of Krumsiek et al. 2011
        if on["Gata1"] and on["EKLF"] and not on["Pu1"]:
            return "erythrocyte"
        if on["Gata1"] and on["Fli1"] and not on["Pu1"]:
            return "megakaryocyte"
        if on["Pu1"] and on["Cebpa"] and on["Gfi1"] and not on["Gata1"]:
            return "granulocyte"
        if on["Pu1"] and on["Cebpa"] and on["EgrNab"] and not on["Gata1"]:
            return "monocyte"
        return None
    if network == "shin2025":               # markers of the cancer attractor of Shin et al. 2025
        if on["MYC"] and on["YY1"]:
            return "MYC⁺ YY1⁺"
        if not on["MYC"] and not on["YY1"]:
            return "MYC⁻ YY1⁻"
        return None
    return None


def predicted(pipe, case, n):
    try:
        fps, stab = pipe.predict(*case)
    except validate.real_grn.TooManyCalls:
        return np.zeros((0, n)), np.zeros(0, int)
    return np.asarray(fps, dtype=np.float64).reshape(-1, n), np.asarray(stab, dtype=np.int64)


def evaluate_models(args, ds, n, pipes):
    idx = range(min(n_cases(ds), args.max_models or 10 ** 9)) if args.case in RULES else [int(args.case)]
    rows = []
    for i in idx:
        case = [ds[k][i] for k in CASE_KEYS]
        gt, gst = (np.asarray(a) for a in case_fixed_points(ds, i))
        gt = gt.reshape(-1, n)
        gst = gst.astype(np.int64)
        c = {"case": i, "gt": gt, "gst": gst, "stable": int(sum(int(s) in STABLE for s in gst))}
        for tag in ("raw", "gnn"):
            c[tag], c[tag + "_st"] = predicted(pipes[tag], case, n)
            c[tag + "_found"], c[tag + "_exact"], c[tag + "_wrong"] = pp.outcome(c[tag], c[tag + "_st"], gt, gst,
                                                                                   args.tol)
            pairs = match_fixed_points(gt, c[tag], args.tol)
            c[tag + "_stable_found"] = sum(int(gst[a]) in STABLE for a, _ in pairs)
        c["complete"] = len(c["gnn"]) == len(gt) == c["gnn_found"]
        rows.append(c)
    return rows


def choose(args, rows):
    multi = [c for c in rows if c["stable"] >= 2]
    pts = sum(len(c["gt"]) for c in multi)
    st = sum(c["stable"] for c in multi)
    info = {"models": len(rows), "models_with_2plus_stable_states": len(multi), "matching_tolerance_decades": args.tol,
            "rates_among_those": {tag: {"recall": sum(c[tag + "_found"] for c in multi) / pts if pts else None,
                                        "stable_recall": sum(c[tag + "_stable_found"] for c in multi) / st if st else None,
                                        "all_points_found": float(np.mean([len(c[tag]) == len(c["gt"]) == c[tag + "_found"]
                                                                           for c in multi])) if multi else None}
                                  for tag in ("raw", "gnn")}}
    if args.case not in RULES:
        return rows[0], dict(info, rule="given model")
    share = lambda c: c["gnn_found"] / len(c["gt"])  # noqa: E731
    if args.case == "success":
        pool = [c for c in multi if c["complete"]]
        if not pool:
            raise SystemExit("no model for --case success")
        pick = sorted(pool, key=lambda c: (-c["stable"], -len(c["gt"]), c["case"]))[0]
        rule = "GNN + Newton finds every fixed point with the right count; most stable states (ties: most fixed points, lowest model)"
    else:
        pool = multi if args.case == "typical" else [c for c in multi if not c["complete"]]
        if not pool:
            raise SystemExit(f"no model for --case {args.case}")
        pool = sorted(pool, key=lambda c: (share(c), len(c["gt"]), c["case"]))
        pick = pool[len(pool) // 2]
        rule = ("median share of fixed points found by GNN + Newton" if args.case == "typical"
                else "median share found among models where GNN + Newton misses a fixed point")
    return pick, dict(info, rule=rule, pool=len(pool))


def draw(args, call, case, genes, ln_tau, device, out):
    gx, gy = (genes.index(g) for g in args.genes)
    lo, hi = (np.log10(v) for v in pt.box(case))
    rng = np.random.default_rng(args.seed)
    starts = 10.0 ** rng.uniform(lo, hi, size=(args.starts, len(genes)))
    paths, x = [starts], starts
    times = np.concatenate([[0.0], np.geomspace(1e-3, args.time, args.frames)])
    for t0, t1 in zip(times[:-1], times[1:]):
        sub = max(1, int(np.ceil((t1 - t0) / args.dt)))
        x = pt.integrate(case, x, sub, (t1 - t0) / sub, device)
        paths.append(x)
    proj = np.log10(np.stack(paths, axis=1)[:, :, [gx, gy]])          # [starts, frames + 1, 2]
    project = lambda p: np.log10(np.asarray(p).reshape(-1, len(genes))[:, [gx, gy]])  # noqa: E731
    gt_y = project(call["gt"])
    pad = 0.06 * (hi[[gx, gy]] - lo[[gx, gy]])
    xl, yl = (lo[gx] - pad[0], hi[gx] + pad[0]), (lo[gy] - pad[1], hi[gy] + pad[1])

    fig, axes = plt.subplots(1, 3, figsize=tuple(args.figsize), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for p, ax in enumerate(axes):
        color = INK if p == 0 else GHOST
        for path in proj:
            ax.plot(path[:, 0], path[:, 1], color=color, lw=0.5, zorder=1, alpha=0.9)
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            if arc[-1] > 1e-6:
                k = min(int(np.searchsorted(arc, 0.4 * arc[-1])), len(path) - 2)
                ax.annotate("", path[k + 1], path[k], arrowprops=dict(arrowstyle="-|>", color=color, lw=0.5,
                                                                      mutation_scale=6), zorder=2)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel(f"{PRETTY.get(args.genes[0], args.genes[0])} (log10)")
    axes[0].set_ylabel(f"{PRETTY.get(args.genes[1], args.genes[1])} (log10)")
    pp.draw_points(axes[0], gt_y, call["gst"], INK)
    labels, spots = [], {}
    for y, xfp, s in zip(gt_y, call["gt"], call["gst"]):
        if int(s) not in STABLE:
            continue
        on = {g: bool(v) for g, v in zip(genes, np.log(np.maximum(xfp, 1e-300)) > ln_tau)}
        name = phenotype(args.network, on)
        labels.append(name)
        if name:
            key = tuple(np.round(y, 1))
            spots.setdefault(key, (y, []))[1].append(name)
    for y, names in spots.values():
        right = y[0] > 0.5 * (xl[0] + xl[1])
        axes[0].annotate(" / ".join(sorted(set(names))), y, xytext=(-6 if right else 6, 5),
                         textcoords="offset points", ha="right" if right else "left", fontsize=7, color=INK,
                         zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    marks = {tag: pp.draw_prediction(ax, call, tag, project, args.tol) for tag, ax in zip(("raw", "gnn"), axes[1:])}
    pp.panel_titles(axes, args, call)
    # for the paper figure: the three panels alone, and the legend alone (tight bounding boxes)
    fig.savefig(out / "fig_panels.pdf", bbox_inches="tight", pad_inches=0.02)
    lfig = plt.figure(figsize=(10.8, 0.5))
    pp.legend(lfig, curves=False)
    lfig.savefig(out / "fig_legend.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(lfig)
    note = fig.text(0.01, 1.0, f"Whole network ({len(genes)} genes): trajectories and points projected on two genes; "
                    "points that differ only in other genes overlap", fontsize=7, color=MUTED, va="bottom")
    pp.legend(fig, curves=False)
    pt.save(fig, out / "fig_phase_portrait")
    return {"kind": f"whole network, coordinate projection on {args.genes}", "phenotypes_of_stable_states": labels,
            "markers": marks}


def main():
    ap = argparse.ArgumentParser(description="Whole-network phase portraits: ground truth, pure GNN, GNN + Newton")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--network", required=True)
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--forced", nargs="+", required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--genes", nargs=2, default=None, help="the two genes of the plane (model gene names)")
    ap.add_argument("--case", nargs="+", default=["success", "typical", "failure"],
                    help="success, typical, failure (any of them; the models are scored once), or one model index")
    ap.add_argument("--refine_steps", type=int, default=15)
    ap.add_argument("--max_calls", type=int, default=20000)
    ap.add_argument("--tol", type=float, default=0.1, help="matching tolerance, decades in every gene")
    ap.add_argument("--starts", type=int, default=90, help="trajectories")
    ap.add_argument("--figsize", type=float, nargs=2, default=[10.8, 3.0], help="inches; wide and short for the paper figure")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--time", type=float, default=300.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--max_models", type=int, default=0, help="evaluate only the first models (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()
    args.genes = args.genes or list(DEFAULT_GENES[args.network])

    device = torch_device(args.no_cuda)
    d = args.data_dir / args.network
    meta = json.loads((d / "meta.json").read_text())
    genes, n = meta["genes"], meta["n_genes"]
    ds = load_composition(d)
    ln_tau = np.load(d / "ln_tau.npy")
    pipes = {"raw": validate.real_grn.RealPipeline(args.root, args.forced, device, 0, args.max_calls),
             "gnn": validate.real_grn.RealPipeline(args.root, args.forced, device, args.refine_steps, args.max_calls)}
    cases = list(args.case)
    if any(c not in RULES for c in cases) and len(cases) > 1:
        raise SystemExit("--case: a model index goes alone")
    args.case = cases[0] if cases[0] not in RULES else "typical"
    rows = evaluate_models(args, ds, n, pipes)
    for kind in cases:
        args.case = kind
        try:
            call, selection = choose(args, rows)
        except SystemExit as err:
            print(f"{args.network}: {err}", flush=True)
            continue
        i = call["case"]
        case = [ds[k][i] for k in CASE_KEYS]
        out = args.out_dir / kind / f"{args.network}_whole_{kind}_case{i}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"{args.network} {kind}, model {i}: {len(call['gt'])} fixed points ({call['stable']} stable); found: "
              f"no Newton {call['raw_found']}, + Newton {call['gnn_found']} | {selection}", flush=True)
        info = draw(args, call, case, genes, ln_tau[i], device, out)
        summary = {"network": args.network, "model": i, "plane": args.genes, "selection": selection,
                   "ground_truth_points": len(call["gt"]), "ground_truth_stable": call["stable"],
                   "no_newton": {"points": len(call["raw"]), "found": call["raw_found"],
                                 "stable_found": call["raw_stable_found"], "wrong_stability": call["raw_wrong"]},
                   "with_newton": {"points": len(call["gnn"]), "found": call["gnn_found"],
                                   "stable_found": call["gnn_stable_found"], "wrong_stability": call["gnn_wrong"]},
                   "portrait": info}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps(summary, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
