"""Failure analysis of the biological validation: which ground-truth fixed points the GNN finds and which
it misses, against random starts with the same budget.

    PYTHONPATH=$REPO python validation/scripts/failure.py run \
        --data_dir work/validation/racipe/all --networks krumsiek2011 shin2025 \
        --root release/root_seed{0,1,2}.pt --forced release/forced_seed{0,1,2}.pt \
        --out_dir logs/validation/failure
    PYTHONPATH=$REPO python validation/scripts/failure.py plot --out_dir logs/validation/failure

run   per network, every certified ground-truth fixed point of every model, with
        stable          stability class (stable node or spiral)
        unstable_dirs   eigenvalues of the exact Jacobian with positive real part (0 = stable, 1 = saddle
                        with one unstable direction, ...)
        margin          min |Re lambda| / max |lambda| (kept in the CSV only: it mixes closeness to a
                        bifurcation with time-scale separation, so no figure uses it)
      and, at each matching tolerance of --tols (log10 decades in every gene, one-to-one), whether each
      of four methods found it:
        gnn               the released pipeline (--refine_steps Newton steps), as in the reported scores
        gnn_random        the same number of starts as the GNN predicted, drawn by the solver's random
                          seeding, with the same Newton steps (validate.py's recall_random, per point)
        verified          verify.py's verified inference (network proposals)
        verified_random   the same search from random starts (verify.py --proposals random)
      -> <net>_points.csv, <net>_models.csv (the models file also has each method's seconds and number
         of Newton starts per model)
plot  --tol picks one of the run's tolerances; figures go to <out_dir>/tol_<tol>/
      fig_failure_by_class      recall of stable points and of saddles by number of unstable directions
      fig_failure_by_size       recall by the model's number of fixed points
      fig_failure_partial       share of each model's fixed points found (the count metric scores every
                                model below 100 % as a failure)
      summary.json              the numbers behind every panel
Intervals: 95 % percentile bootstrap over models.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate  # noqa: E402
import validate  # noqa: E402
from data import CASE_KEYS, case_fixed_points, load_composition, n_cases  # noqa: E402
from evaluate import match_fixed_points, seeded_generator  # noqa: E402
from model import hill_jacobian  # noqa: E402
from network import torch_device  # noqa: E402
from solver import prepare_params  # noqa: E402

METHODS = ("gnn", "gnn_random", "verified", "verified_random")
LABELS = {"gnn": "GNN", "gnn_random": "random starts, same budget", "verified": "GNN + verified search",
          "verified_random": "verified search, random starts"}
STABLE = validate.STABLE
SIZE_BINS = ((1, 8, "1-8"), (9, 16, "9-16"), (17, 45, "17-45"), (46, 100, "46-100"), (101, 10 ** 9, ">100"))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def spectrum(case, gt, device):
    """(unstable_dirs [m], margin [m]) of the ground-truth points from the exact Jacobian."""
    if not len(gt):
        return np.zeros(0, int), np.zeros(0)
    par = {k: np.asarray(v, dtype=np.float64)[None] for k, v in zip(CASE_KEYS, case)}
    p = prepare_params(par, 0.05, device)
    X = torch.as_tensor(gt, dtype=torch.float64, device=device)[None]
    J = hill_jacobian(X, p["P"], p["K"], p["adj"], p["T"], p["nh"], p["F"])[0].cpu().numpy()
    ev = np.linalg.eigvals(J)
    return (ev.real > 0).sum(axis=1), np.abs(ev.real).min(axis=1) / np.abs(ev).max(axis=1)


def random_points(case, n_seeds, steps, gen, device):
    """Points reached by n_seeds solver seeds after `steps` Newton steps (validate.py's random_seed_hits,
    returning the points instead of the number of ground-truth points they hit)."""
    n = np.asarray(case[0]).shape[0]
    if n_seeds <= 0:
        return np.zeros((0, n))
    par = {k: np.asarray(v)[None] for k, v in zip(CASE_KEYS, case)}
    p = prepare_params(par, 0.05, device)
    x = evaluate.make_seeds(p, int(n_seeds), gen, 0)
    mask = torch.ones(1, x.shape[-1], dtype=torch.bool, device=x.device)
    x = evaluate.newton_refine(x, p["P"], p["K"], p["xmax"], p["adj"], p["T"], p["nh"], p["F"], mask, steps)
    return x[0].cpu().numpy()


def tag(tol):
    return f"{tol:g}"


def counting(pipe):
    """Count the Newton starts of a VerifiedPipeline (each polishes `starts` with --newton steps)."""
    pipe.starts = 0
    polish = pipe.polish

    def counted(starts, p):
        pipe.starts += len(starts)
        return polish(starts, p)
    pipe.polish = counted
    return pipe


def predicted(pipe, case, n):
    try:
        fps, stab = pipe.predict(*case)
    except validate.real_grn.TooManyCalls:
        return np.zeros((0, n)), np.zeros(0, int)
    return np.asarray(fps, dtype=np.float64).reshape(-1, n), np.asarray(stab)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def run(args):
    import verify
    device = torch_device(args.no_cuda)
    gen = seeded_generator(device, args.seed)
    base = validate.real_grn.RealPipeline(args.root, args.forced, device, args.refine_steps, args.max_calls)

    def verified(proposals):
        v = argparse.Namespace(proposals=proposals, random_starts=48, midpoints=1, flips=1, newton=40, gauges=4,
                               search="index", refine_steps=args.refine_steps, max_calls=args.max_calls,
                               seed=args.seed)
        return verify.VerifiedPipeline(args.root, args.forced, device, v)

    ver, ver_rand = counting(verified("network")), counting(verified("random"))
    tols = sorted(set(args.tols), reverse=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for net in args.networks:
        if (args.out_dir / f"{net}_models.csv").exists():
            print(f"{net}: present")
            continue
        d = args.data_dir / net
        ds = load_composition(d)
        n = json.loads((d / "meta.json").read_text())["n_genes"]
        cases = range(min(n_cases(ds), args.max_cases or 10 ** 9))
        points, models = [], []
        t0 = time.time()
        for i in cases:
            case = [ds[k][i] for k in CASE_KEYS]
            gt, gst = (np.asarray(a) for a in case_fixed_points(ds, i))
            gt = gt.reshape(-1, n)
            dirs, margin = spectrum(case, gt, device)
            out, cost = {}, {}
            t = time.time()
            out["gnn"] = predicted(base, case, n)[0]
            cost["gnn"] = (time.time() - t, len(out["gnn"]))
            t = time.time()
            out["gnn_random"] = random_points(case, len(out["gnn"]), args.refine_steps, gen, device)
            cost["gnn_random"] = (time.time() - t, len(out["gnn"]))
            for name, pipe in (("verified", ver), ("verified_random", ver_rand)):
                pipe.starts, t = 0, time.time()
                out[name] = predicted(pipe, case, n)[0]
                cost[name] = (time.time() - t, pipe.starts)
            row = {"case": i, "n_gt": len(gt), "stable_gt": int(sum(int(s) in STABLE for s in gst))}
            for m in METHODS:
                row[f"n_pred_{m}"] = len(out[m])
                row[f"seconds_{m}"] = round(cost[m][0], 4)
                row[f"newton_starts_{m}"] = cost[m][1]
            found = {(m, tol): {a for a, _ in match_fixed_points(gt, out[m], tol)} for m in METHODS for tol in tols}
            for tol in tols:
                for m in METHODS:
                    row[f"found_{m}_{tag(tol)}"] = len(found[m, tol])
                row[f"count_exact_gnn_{tag(tol)}"] = int(len(out["gnn"]) == len(gt) == len(found["gnn", tol]))
            models.append(row)
            for a in range(len(gt)):
                points.append({"case": i, "point": a, "stable": int(int(gst[a]) in STABLE),
                               "unstable_dirs": int(dirs[a]), "margin": float(margin[a]), "n_gt": len(gt),
                               **{f"found_{m}_{tag(tol)}": int(a in found[m, tol]) for m in METHODS
                                  for tol in tols}})
            if (i + 1) % 100 == 0:
                print(f"{net}: {i + 1} models ({time.time() - t0:.0f} s)", flush=True)
        write_csv(args.out_dir / f"{net}_points.csv", points)
        write_csv(args.out_dir / f"{net}_models.csv", models)
        print(f"{net}: wrote {len(models)} models, {len(points)} points", flush=True)


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
def read(path, tol):
    """Rows with found_<method> and count_exact_gnn taken at matching tolerance tol."""
    with open(path) as fh:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    key = f"found_gnn_{tag(tol)}"
    if rows and key not in rows[0]:
        if tol == 0.5 and "found_gnn" in rows[0]:
            return rows          # results written before tolerances were recorded (0.5 only)
        have = sorted({k.rsplit("_", 1)[1] for k in rows[0] if k.startswith("found_gnn_")})
        raise SystemExit(f"{path} has no results at tol {tol:g} (has: {', '.join(have) or '0.5'})")
    for r in rows:
        for m in METHODS:
            r[f"found_{m}"] = r[f"found_{m}_{tag(tol)}"]
        if f"count_exact_gnn_{tag(tol)}" in r:
            r["count_exact_gnn"] = r[f"count_exact_gnn_{tag(tol)}"]
    return rows


def recall(points, method, mask=None, draws=1000, seed=0):
    """(recall, low, high): found / total over the selected points, bootstrapped over models."""
    sel = [p for p in points if mask is None or mask(p)]
    if not sel:
        return float("nan"), float("nan"), float("nan")
    cases = sorted({p["case"] for p in sel})
    idx = {c: j for j, c in enumerate(cases)}
    hit, tot = np.zeros(len(cases)), np.zeros(len(cases))
    for p in sel:
        hit[idx[p["case"]]] += p[f"found_{method}"]
        tot[idx[p["case"]]] += 1
    pick = np.random.default_rng(seed).integers(0, len(cases), (draws, len(cases)))
    boot = hit[pick].sum(axis=1) / np.maximum(tot[pick].sum(axis=1), 1)
    return float(hit.sum() / tot.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import portraits as pt

    nets = sorted(p.name[:-len("_points.csv")] for p in args.out_dir.glob("*_points.csv"))
    if not nets:
        raise SystemExit(f"no *_points.csv in {args.out_dir}; run first")
    data = {n: (read(args.out_dir / f"{n}_points.csv", args.tol), read(args.out_dir / f"{n}_models.csv", args.tol))
            for n in nets}
    src, args.out_dir = args.out_dir, args.out_dir / f"tol_{tag(args.tol)}"
    args.out_dir.mkdir(exist_ok=True)
    names = {"krumsiek2011": "Krumsiek (hematopoiesis)", "shin2025": "Colorectal"}
    colors = {"gnn": pt.BLUE, "gnn_random": pt.BLUE, "verified": "#f47230", "verified_random": "#f47230"}
    control = {"gnn_random", "verified_random"}
    summary = {}

    def bars(ax, groups, values, title):
        w = 0.8 / len(METHODS)
        for k, m in enumerate(METHODS):
            x = np.arange(len(groups)) + (k - 1.5) * w
            v = np.array([values[g][m] for g in groups])
            ax.bar(x, v[:, 0], w * 0.92, color=colors[m], alpha=0.35 if m in control else 1.0,
                   hatch="///" if m in control else None, edgecolor="white", linewidth=0, label=LABELS[m])
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=pt.MUTED,
                        elinewidth=0.8, capsize=0)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, loc="left")
        ax.yaxis.grid(True, color=pt.GRID, lw=0.6)
        ax.set_axisbelow(True)

    # by class
    fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3.0), sharey=True, squeeze=False)
    for ax, net in zip(axes[0], nets):
        points = data[net][0]
        classes = {"stable": lambda p: p["unstable_dirs"] == 0,
                          "saddle\n(1 unstable)": lambda p: p["unstable_dirs"] == 1,
                   "2+ unstable": lambda p: p["unstable_dirs"] >= 2}
        vals = {g: {m: recall(points, m, f) for m in METHODS} for g, f in classes.items()}
        vals_all = {m: recall(points, m) for m in METHODS}
        summary[net] = {"recall_all": vals_all, "recall_by_class": {g.replace("\n", " "): v for g, v in vals.items()},
                        "points": len(points), "points_by_class": {g.replace("\n", " "): sum(f(p) for p in points)
                                                                   for g, f in classes.items()}}
        bars(ax, list(classes), vals, names.get(net, net))
        n_by = summary[net]["points_by_class"]
        ax.set_xticks(range(len(classes)), [f"{g}\nn = {n_by[g.replace(chr(10), ' ')]}" for g in classes])
        ax.set_xlabel("eigenvalues with Re λ > 0")
    axes[0, 0].set_ylabel("share of true fixed points found")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    pt.save(fig, args.out_dir / "fig_failure_by_class")

    # by size
    fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3.0), sharey=True, squeeze=False)
    for ax, net in zip(axes[0], nets):
        points = data[net][0]
        groups = [b for b in SIZE_BINS if any(b[0] <= p["n_gt"] <= b[1] for p in points)]
        vals = {b[2]: {m: recall(points, m, lambda p, b=b: b[0] <= p["n_gt"] <= b[1]) for m in METHODS}
                for b in groups}
        summary[net]["recall_by_model_size"] = vals
        summary[net]["models_by_size"] = {b[2]: sum(b[0] <= r["n_gt"] <= b[1] for r in data[net][1]) for b in groups}
        bars(ax, [b[2] for b in groups], vals, names.get(net, net))
        ax.set_xlabel("fixed points of the model")
    axes[0, 0].set_ylabel("share of true fixed points found")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    pt.save(fig, args.out_dir / "fig_failure_by_size")

    # partial credit
    fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3.0), sharey=True, squeeze=False)
    grid = np.linspace(0, 1, 101)
    for ax, net in zip(axes[0], nets):
        models = data[net][1]
        for m in METHODS:
            share = np.array([r[f"found_{m}"] / r["n_gt"] for r in models])
            ax.plot(grid, [(share >= g).mean() for g in grid], color=colors[m], lw=1.8,
                    ls="--" if m in control else "-", label=LABELS[m])
        share = np.array([r["found_gnn"] / r["n_gt"] for r in models])
        exact = np.array([r["count_exact_gnn"] for r in models], dtype=bool)
        summary[net]["models"] = len(models)
        summary[net]["gnn_count_exact"] = float(exact.mean())
        summary[net]["gnn_models_80pct_found_but_count_wrong"] = float(((share >= 0.8) & ~exact).mean())
        summary[net]["median_share_found"] = {m: float(np.median([r[f"found_{m}"] / r["n_gt"] for r in models]))
                                              for m in METHODS}
        ax.set_title(names.get(net, net), loc="left")
        ax.set_xlabel("share of the model's fixed points found, at least")
        ax.yaxis.grid(True, color=pt.GRID, lw=0.6)
    axes[0, 0].set_ylabel("share of models")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    pt.save(fig, args.out_dir / "fig_failure_partial")

    for net in nets:     # cost per model, where recorded
        models = data[net][1]
        if "seconds_gnn" in models[0]:
            summary[net]["cost_median_per_model"] = {
                m: {"seconds": float(np.median([r[f"seconds_{m}"] for r in models])),
                    "newton_starts": float(np.median([r[f"newton_starts_{m}"] for r in models]))} for m in METHODS}
    summary["matching_tolerance_decades"] = args.tol
    summary["source"] = str(src)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"matching tolerance {args.tol:g} decades -> {args.out_dir}")
    for net in nets:
        s = summary[net]
        line = " | ".join(f"{m} {s['recall_all'][m][0]:.3f}" for m in METHODS)
        st = " | ".join(f"{m} {s['recall_by_class']['stable'][m][0]:.3f}" for m in METHODS)
        print(f"{net}: recall {line}\n{' ' * len(net)}  stable {st}\n{' ' * len(net)}  GNN count exact "
              f"{s['gnn_count_exact']:.3f}, models with >=80% found but count wrong "
              f"{s['gnn_models_80pct_found_but_count_wrong']:.3f}")
        if "cost_median_per_model" in s:
            c = s["cost_median_per_model"]
            print(f"{' ' * len(net)}  median per model: " + " | ".join(
                f"{m} {c[m]['seconds']:.2f} s, {c[m]['newton_starts']:.0f} starts" for m in METHODS))


def main():
    ap = argparse.ArgumentParser(description="Failure analysis of the biological validation")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data_dir", type=Path, required=True)
    r.add_argument("--networks", nargs="+", required=True)
    r.add_argument("--root", nargs="+", required=True)
    r.add_argument("--forced", nargs="+", required=True)
    r.add_argument("--out_dir", type=Path, required=True)
    r.add_argument("--refine_steps", type=int, default=15)
    r.add_argument("--max_calls", type=int, default=20000)
    r.add_argument("--max_cases", type=int, default=0, help="0: all")
    r.add_argument("--tols", type=float, nargs="+", default=[0.5, 0.1, 0.01],
                   help="matching tolerances (log10 decades, every gene) recorded side by side")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no_cuda", action="store_true")
    p = sub.add_parser("plot")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--tol", type=float, default=0.5, help="one of the run's --tols; figures go to tol_<tol>/")
    args = ap.parse_args()
    run(args) if args.command == "run" else plot(args)


if __name__ == "__main__":
    main()
