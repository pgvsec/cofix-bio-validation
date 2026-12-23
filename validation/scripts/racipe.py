"""RACIPE ensembles of the two validation networks and their certified fixed points.

    python validation/scripts/racipe.py structure
    python validation/scripts/racipe.py build --models 2000
    python validation/scripts/validate.py score --data_dir work/validation/racipe/all ...
    python validation/scripts/validate.py score --data_dir work/validation/racipe/matched ...

Networks (wiring only; the published rules give the sign of every edge):
  krumsiek2011  Krumsiek et al. 2011, PLoS ONE 6:e22649, Table 1 (network.KRUMSIEK), 11 genes.
  shin2025      Shin et al. 2025, Adv. Sci., doi 10.1002/advs.202412503, Supplementary Table S2 (colorectal
                cancer reversion switch), via the Biodivine bnet copy; the genes in or upstream of a cycle
                (network.condition_network), 15 of 17: the read-outs MAFF and KLF4 regulate no gene.

Parameters: RACIPE (Huang et al. 2017, PLoS Comput. Biol. 13:e1005456; RACIPE-1.0, RACIPELIB.c), uniform
distributions (dist 1), SF = 1, thresholds by the half-functional rule (estimate_threshold, num_findT draws),
with two of its documented options changed to stay inside the training prior: -maxN 5 (default 6) and
-minF 2 (default 1). RACIPE's rate law is
    dx_i/dt = G_i prod_{j act} Hs(x_j; T, n, lam)/lam  prod_{j inh} Hs(x_j; T, n, lam)  -  k_i x_i,
    Hs(x; T, n, lam) = lam + (1 - lam) / (1 + (x/T)^n) = (1 + lam r) / (1 + r),  r = (x/T)^n,
which is the product-Hill form of the networks with F = lam and P = G / prod_{act} lam.

Units: a change of the concentration unit of gene i (P_i and the thresholds of its out-edges times c_i)
moves every fixed point by c_i in that gene and changes nothing else. Where P_i falls outside the training
range [0.01, 100], c_i puts it on the nearest end; the fixed points are reported in those units, and
`unit.npy` holds c, so x_RACIPE = x / c.

Ground truth: the certified solver of validate.py (interval branch and prune per SCC, index-sum check),
every fixed point, stable and unstable. Cross-check (RACIPE's own procedure): integration from random
starts, whose end points must be stable fixed points of the solve.

Output, in the format of validate.py build, so that validate.py score reads it:
  <out>/all/<net>/      every certified model (primary result)
  <out>/matched/<net>/  the models whose stable states, binarised at each gene's RACIPE level, are all
                        Boolean fixed points of the published rules (secondary result). The RACIPE level
                        of gene j is the median expression of j estimated by the half-functional rule, the
                        centre of the range its out-edge thresholds are drawn from.
  <out>/<net>_report.json  counts, coverage of the training prior, cross-check
  <out>/<net>_models.csv   one row per certified model
  <out>/<net>_racipe_parameters.npz  every drawn model in RACIPE's own parameters (G, k, T, n, lambda per
                        edge source -> target) and the unit factors
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

import network
from network import ROOT, components, condition_network, fixed_points, torch_device
import validate
from validate import CASE_KEYS, STABLE, assemble_case, attractor_patterns, real_grn, solve_walk
from data import save_composition
from evaluate import seeded_generator

OUT_DIR = ROOT / "work" / "validation" / "racipe"

# RACIPE-1.0 defaults (RACIPELIB.c, set_default_opts) and the two changed options
RACIPE = {"minP": 1.0, "maxP": 100.0, "minK": 0.1, "maxK": 1.0, "minN": 1, "maxN": 5, "minF": 2.0,
          "maxF": 100.0, "SF": 1.0, "num_findT": 10000, "num_ode": 100}
RACIPE_CHANGED = {"maxN": (6, 5), "minF": (1.0, 2.0)}
P_TRAIN = (0.01, 100.0)            # generate.sample_params
K_TRAIN = (0.01, 10.0)
T_TRAIN = (1e-3, 1e9)
MAX_FP = 16                        # train.py: fixed-point slots per SCC call

# Shin et al. 2025, Table S2, as in Biodivine (bbm id 237); min = AND, max = OR, 1-x = NOT.
SHIN2025 = {
    "BHLHE40": "max(KLF6, BHLHE40)",
    "CDX2": "max(MYC, CDX2)",
    "DDIT3": "max(DDIT3, KLF5, JUN, min(NFIL3, DDIT3))",
    "FOSL2": "min(max(BHLHE40, KLF5), 1-MYC)",
    "FOXO3": "min(FOXO3, JUN)",
    "JUN": "min(max(KLF5, NFIL3, FOXO3, DDIT3), 1-YY1)",
    "KLF4": "min(max(BHLHE40, FOXO3), 1-MYC)",
    "KLF5": "min(max(JUN, RELB, FOXO3, FOSL2), 1-YY1)",
    "KLF6": "max(min(KLF6, MAFF), KLF6)",
    "MAFF": "max(FOXO3, BHLHE40)",
    "MYC": "max(CDX2, SMARCA4)",
    "NFIA": "max(MYC, min(SREBF1, MYC))",
    "NFIL3": "max(DDIT3, JUN)",
    "RELB": "max(KLF5, RELB)",
    "SMARCA4": "MYC",
    "SREBF1": "max(YY1, NFIA)",
    "YY1": "max(YY1, SREBF1, MYC)",
}
SOURCES = {"krumsiek2011": "Krumsiek et al. 2011, PLoS ONE 6:e22649, Table 1",
           "shin2025": "Shin et al. 2025, Adv. Sci., doi 10.1002/advs.202412503, Table S2 (Biodivine bbm 237)"}

network.CONDITIONS.setdefault("shin2025", {"published": {}})
_load_rules = network.load_rules
network.load_rules = lambda model: dict(SHIN2025) if model == "shin2025" else _load_rules(model)
NETWORKS = {"krumsiek2011": ("krumsiek2011", "published (no inputs)"), "shin2025": ("shin2025", "published")}


def load_network(name):
    """(network on the genes in or upstream of a cycle, dropped genes)."""
    net, dropped = condition_network(*NETWORKS[name])
    if any(s == 0 for signs in net.signs for s in signs):
        raise ValueError(f"{name}: a non-monotone edge has no RACIPE sign")
    kept = set(net.genes)
    readouts = sorted(g for g in network.load_rules(NETWORKS[name][0]) if g not in kept)
    return net, sorted(set(dropped) | set(readouts))


def edges(net):
    """(source [E], target [E], sign [E]) in RACIPE's order: by target, then regulator."""
    s, t, k = [], [], []
    for i, (regs, signs) in enumerate(zip(net.regulators, net.signs)):
        for j, sign in zip(regs, signs):
            s.append(j), t.append(i), k.append(sign)
    return np.array(s), np.array(t), np.array(k)


# ---------------------------------------------------------------------------
# 1. RACIPE parameters
# ---------------------------------------------------------------------------
def hillshift(x, T, n, lam):
    return lam + (1.0 - lam) / (1.0 + (x / T) ** n)


def hill_integer(lo, hi, size, rng):
    """RACIPE randd, dist 1: uniform on the integers lo..hi."""
    return rng.integers(int(lo), int(hi) + 1, size)


def threshold_ranges(net, opts, rng):
    """RACIPE estimate_threshold and the amplification of the ranges: per gene the range [minT, maxT] of
    the thresholds on its out-edges and the factor applied to its production rate and thresholds."""
    num, SF = opts["num_findT"], opts["SF"]
    f1, f2 = (2.0 - SF * 1.96) / 2.0, (2.0 + SF * 1.96) / 2.0
    src, tgt, sign = edges(net)

    def u(lo, hi, size):
        return rng.uniform(lo, hi, size)

    lo_t, hi_t, amp = [], [], []
    for g in range(len(net.genes)):
        MA = np.median(u(opts["minP"], opts["maxP"], num) / u(opts["minK"], opts["maxK"], num))
        B = u(opts["minP"], opts["maxP"], num) / u(opts["minK"], opts["maxK"], num)
        for s in sign[tgt == g]:
            x = u(opts["minP"], opts["maxP"], num) / u(opts["minK"], opts["maxK"], num)
            n = hill_integer(opts["minN"], opts["maxN"], num, rng)
            T = u(MA * f1, MA * f2, num)
            if s > 0:
                lam = u(opts["minF"], opts["maxF"], num)
                B *= hillshift(x, T, n, lam) / lam
            else:
                lam = 1.0 / u(opts["minF"], opts["maxF"], num)
                B *= hillshift(x, T, n, lam)
        MB = np.median(B)
        fold = 1.0
        while MB * f1 * fold < 0.01:
            fold *= 10.0
        lo_t.append(MB * f1), hi_t.append(MB * f2), amp.append(fold)
    return np.array(lo_t), np.array(hi_t), np.array(amp)


def sample_models(net, ranges, count, opts, rng):
    """count RACIPE models (set_parameters, dist 1) as product-Hill parameters, and the raw RACIPE values."""
    N = len(net.genes)
    lo_t, hi_t, amp = ranges
    src, tgt, sign = edges(net)
    E = len(src)
    G = rng.uniform(opts["minP"], opts["maxP"], (count, N)) * amp
    k = rng.uniform(opts["minK"], opts["maxK"], (count, N))
    T = rng.uniform(lo_t[src] * amp[src], hi_t[src] * amp[src], (count, E))
    n = hill_integer(opts["minN"], opts["maxN"], (count, E), rng).astype(np.float64)
    lam = rng.uniform(opts["minF"], opts["maxF"], (count, E))
    lam = np.where(sign > 0, lam, 1.0 / lam)
    adj = net.adjacency()
    par = {"adj": np.repeat(adj[None], count, axis=0), "K": k,
           "T": np.ones((count, N, N)), "nh": np.ones((count, N, N)), "F": np.ones((count, N, N))}
    par["T"][:, src, tgt], par["nh"][:, src, tgt], par["F"][:, src, tgt] = T, n, lam
    act_fold = np.ones((count, N))
    for e in np.nonzero(sign > 0)[0]:
        act_fold[:, tgt[e]] *= lam[:, e]
    par["P"] = G / act_fold
    raw = {"G": G, "k": k, "T": T, "n": n, "lambda": lam}
    return par, raw


def change_units(par):
    """Per gene c with c P inside the training range; P and the thresholds of the out-edges times c."""
    c = np.clip(par["P"], *P_TRAIN) / par["P"]
    par = dict(par, P=par["P"] * c, T=np.where(par["adj"] != 0, par["T"] * c[:, :, None], 1.0))
    return {k: validate.single(v) if k in ("P", "K", "T", "F") else v for k, v in par.items()}, c


# ---------------------------------------------------------------------------
# 2. Cross-check: RACIPE's procedure, integration from random starts
# ---------------------------------------------------------------------------
def integrate(par, starts, t_end, dt, device):
    """End points [M, S, N] of dx/dt = P prod H - K x from starts [M, S, N]; degradation implicit, so every
    step keeps x > 0. Also the largest relative residual of the end points [M, S]."""
    def tensor(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)

    edge = torch.as_tensor(np.asarray(par["adj"]) != 0, device=device)[:, None]
    P, K = tensor(par["P"])[:, None], tensor(par["K"])[:, None]
    T, n, F = tensor(par["T"])[:, None], tensor(par["nh"])[:, None], tensor(par["F"])[:, None]
    x = tensor(starts)

    def production(x):
        r = (x[..., :, None] / T) ** n
        H = torch.where(edge, F + (1.0 - F) / (1.0 + r), torch.ones_like(r))
        return P * H.prod(dim=-2)

    for _ in range(int(round(t_end / dt))):
        x = (x + dt * production(x)) / (1.0 + dt * K)
    residual = ((production(x) - K * x).abs() / (K * x)).amax(dim=-1)
    return x.cpu().numpy(), residual.cpu().numpy()


def cross_check(par, sets, opts, args, rng, device):
    """Per model: end points of num_ode runs that settled, and whether each lies within tol decades of a
    stable fixed point of the certified solve."""
    M, N = par["P"].shape
    lo = par["P"] / par["K"] * np.where(par["adj"] != 0, np.minimum(par["F"], 1.0), 1.0).prod(axis=1)
    hi = par["P"] / par["K"] * np.where(par["adj"] != 0, np.maximum(par["F"], 1.0), 1.0).prod(axis=1)
    S = opts["num_ode"]
    starts = np.exp(rng.uniform(np.log(lo)[:, None], np.log(hi)[:, None], (M, S, N)))
    ends, residual = [], []
    for first in range(0, M, args.ode_batch):
        part = {k: v[first:first + args.ode_batch] for k, v in par.items()}
        e, r = integrate(part, starts[first:first + args.ode_batch], args.ode_time, args.ode_dt, device)
        ends.append(e), residual.append(r)
    ends, residual = np.concatenate(ends), np.concatenate(residual)
    out = []
    for m, (fps, stab) in enumerate(sets):
        settled = residual[m] < 1e-4
        stable = np.log10(fps[np.isin(stab, STABLE)]) if len(fps) else np.zeros((0, N))
        d = np.abs(np.log10(ends[m][settled])[:, None, :] - stable[None]).max(axis=2) if len(stable) else None
        hits = (d.min(axis=1) < args.tol) if d is not None else np.zeros(settled.sum(), dtype=bool)
        reached = np.unique(d.argmin(axis=1)[hits]) if d is not None and hits.any() else np.zeros(0, int)
        out.append({"settled": int(settled.sum()), "on_stable_fp": int(hits.sum()),
                    "stable_reached": int(len(reached)), "stable": int(len(stable))})
    return out


# ---------------------------------------------------------------------------
# 3. Build
# ---------------------------------------------------------------------------
def scc_counts(table):
    """Largest number of fixed points of one SCC call."""
    return max((len(points) for points, _ in table.values()), default=0)


def write_set(out, net, name, chosen, meta_extra):
    """validate.py build format for the models chosen: [(par row, fps, stab, ln_tau, unit)]."""
    adj = net.adjacency()
    ds = {k: np.stack([c[0][k] for c in chosen]) for k in CASE_KEYS}
    ds.update(n_fp=np.array([len(c[1]) for c in chosen]), fp_state=np.concatenate([c[1] for c in chosen]),
              fp_stab=np.concatenate([c[2] for c in chosen]), n_cert=np.ones(len(chosen), dtype=np.uint8))
    offsets = np.concatenate([np.log10(c[0]["T"] / real_grn.expression_midpoint(adj, c[0]["P"], c[0]["K"],
                                                                                   c[0]["F"])[:, None])[adj != 0]
                              for c in chosen])
    sizes = real_grn.scc_sizes(adj)
    targets = fixed_points(net)
    meta = {"name": name, "source": "racipe", "reference": SOURCES[name], "same_network_as": [],
            "genes": net.genes, "n_genes": len(net.genes), "n_edges": int((adj != 0).sum()),
            "scc_sizes": sizes, "n_sccs": len(sizes), "n_multi_sccs": int(sum(s >= 2 for s in sizes)),
            "max_scc": int(sizes[0]),
            "scc_chain": [{"genes": [net.genes[g] for g in genes], "level": level} for genes, level in components(net)],
            "monotone": True, "constants": {}, "inputs": [],
            "boolean_steady_states": ["".join("1" if v else "0" for v in row) for row in targets],
            "surrogate_rules": [],
            "mean_stable_points": float(np.mean([sum(int(s) in STABLE for s in c[2]) for c in chosen])),
            "thresholds_outside_switch_band": float(np.mean(np.abs(offsets) > validate.SWITCH_BAND))}
    meta.update(meta_extra)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ln_tau.npy", np.stack([c[3] for c in chosen]))
    np.save(out / "unit.npy", np.stack([c[4] for c in chosen]))
    np.save(out / "input_on.npy", np.zeros((len(chosen), 0), dtype=bool))
    save_composition(out, ds, meta)                      # last: meta.json marks the set as complete


def build(name, args, device):
    net, dropped = load_network(name)
    if (args.out_dir / "all" / name / "meta.json").exists():
        print(f"{name}: present")
        return
    opts = dict(RACIPE, num_findT=args.num_findT, num_ode=args.num_ode)
    rng = np.random.default_rng([args.seed, zlib.crc32(name.encode())])
    gen = seeded_generator(device, int(rng.integers(0, 2 ** 62)))
    targets = {tuple(bool(v) for v in row) for row in fixed_points(net)}
    t0 = time.time()
    ranges = threshold_ranges(net, opts, rng)
    raw_par, raw = sample_models(net, ranges, args.models, opts, rng)
    par, unit = change_units(raw_par)
    ln_tau = np.log(0.5 * (ranges[0] + ranges[1]) * ranges[2] * unit)    # RACIPE's level of each gene
    print(f"{name}: {len(net.genes)} genes, {int((net.adjacency() != 0).sum())} edges, SCCs "
          f"{real_grn.scc_sizes(net.adjacency())}, {len(targets)} Boolean fixed points; "
          f"{args.models} models drawn ({time.time() - t0:.0f} s)", flush=True)

    rows, solved = [], []
    count = {"drawn": args.models, "overflow": 0, "uncertified": 0, "certified": 0}
    for first in range(0, args.models, validate.SOLVE_SETS):
        idx = range(first, min(first + validate.SOLVE_SETS, args.models))
        sets = [[par[k][m] for k in CASE_KEYS] for m in idx]
        for m, case, table in zip(idx, sets, solve_walk(sets, gen, device, args.max_calls)):
            if table is None:
                count["overflow"] += 1
                continue
            fps, stab, certified = assemble_case(case, table)
            if not certified:
                count["uncertified"] += 1
                continue
            count["certified"] += 1
            patterns = attractor_patterns(fps, stab, ln_tau[m])
            solved.append((m, fps, stab))
            rows.append({"model": m, "fixed_points": len(fps), "stable": int(np.isin(stab, STABLE).sum()),
                         "max_scc_fixed_points": scc_counts(table), "patterns": len(patterns),
                         "patterns_boolean": len(patterns & targets), "matched": patterns <= targets})
        print(f"  {first + len(idx):6d} / {args.models}: certified {count['certified']} overflow "
              f"{count['overflow']} uncertified {count['uncertified']} ({time.time() - t0:.0f} s)", flush=True)

    check = []
    if args.num_ode and solved:
        pick = np.array([m for m, *_ in solved])
        sub = {k: v[pick] for k, v in par.items()}
        check = cross_check(sub, [(f, s) for _, f, s in solved], opts, args, rng, device)
        for row, c in zip(rows, check):
            row.update(ode_settled=c["settled"], ode_on_stable_fp=c["on_stable_fp"],
                       ode_stable_reached=c["stable_reached"])

    def case(m, fps, stab):
        return ({k: par[k][m] for k in CASE_KEYS}, fps, stab, ln_tau[m], unit[m])

    everything = [case(*s) for s in solved]
    matched = [case(*s) for s, r in zip(solved, rows) if r["matched"]]
    sampling = {"method": "RACIPE-1.0 (Huang et al. 2017), uniform distributions, half-functional thresholds",
                "options": {k: v for k, v in opts.items()}, "changed_from_default": RACIPE_CHANGED,
                "seed": args.seed, "threshold_ranges": {g: [float(a), float(b), float(c)] for g, a, b, c in
                                                        zip(net.genes, *ranges)}}
    acceptance = dict(count, rate=count["certified"] / max(count["drawn"], 1))
    extra = {"dropped_genes": dropped, "sampling": sampling, "acceptance": acceptance}
    if everything:
        write_set(args.out_dir / "all" / name, net, name, everything, dict(extra, subset="all"))
    if matched:
        write_set(args.out_dir / "matched" / name, net, name, matched,
                  dict(extra, subset="stable states all Boolean fixed points of the published rules",
                       acceptance=dict(acceptance, rate=len(matched) / max(count["drawn"], 1))))

    edge = raw_par["adj"] != 0
    report = {"name": name, "reference": SOURCES[name], "genes": net.genes, "dropped_genes": dropped,
              "boolean_fixed_points": len(targets), "counts": count, "matched": len(matched),
              "coverage": {
                  "P_unit_changed": float(np.mean(unit != 1.0)),
                  "P_raw_outside_training": float(np.mean((raw_par["P"] < P_TRAIN[0]) | (raw_par["P"] > P_TRAIN[1]))),
                  "K_outside_training": float(np.mean((par["K"] < K_TRAIN[0]) | (par["K"] > K_TRAIN[1]))),
                  "T_outside_training": float(np.mean(((par["T"] < T_TRAIN[0]) | (par["T"] > T_TRAIN[1]))[edge]))},
              "sampling": sampling}
    if rows:
        def mean(key, of=rows):
            return float(np.mean([r[key] for r in of]))
        report["models"] = {
            "mean_fixed_points": mean("fixed_points"), "mean_stable": mean("stable"),
            "multistable": float(np.mean([r["stable"] >= 2 for r in rows])),
            "fixed_point_histogram": np.bincount([r["fixed_points"] for r in rows]).tolist(),
            "stable_histogram": np.bincount([r["stable"] for r in rows]).tolist(),
            "scc_call_above_max_fp": float(np.mean([r["max_scc_fixed_points"] > MAX_FP for r in rows])),
            "matched": float(np.mean([r["matched"] for r in rows]))}
        if check:
            report["ode_cross_check"] = {
                "runs": len(rows) * opts["num_ode"], "settled_runs": sum(r["ode_settled"] for r in rows),
                "settled_on_a_stable_fixed_point": ratio_of(rows, "ode_on_stable_fp", "ode_settled"),
                "models_all_runs_on_stable_fps": float(np.mean([r["ode_on_stable_fp"] == r["ode_settled"]
                                                                for r in rows])),
                "stable_fps_reached": ratio_of(rows, "ode_stable_reached", "stable")}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=2))
    validate.write_csv(args.out_dir / f"{name}_models.csv", rows)
    src, tgt, sign = edges(net)
    np.savez(args.out_dir / f"{name}_racipe_parameters.npz", genes=np.array(net.genes), source=src, target=tgt,
             sign=sign, unit=unit, **raw)
    print(f"{name}: certified {count['certified']}, matched {len(matched)}; wrote {args.out_dir}", flush=True)


def ratio_of(rows, a, b):
    den = sum(r[b] for r in rows)
    return float(sum(r[a] for r in rows) / den) if den else float("nan")


def run_structure(args):
    for name in args.networks:
        net, dropped = load_network(name)
        src, tgt, sign = edges(net)
        print(f"{name}: {SOURCES[name]}")
        print(f"  genes {len(net.genes)}, edges {len(src)} ({int((sign > 0).sum())} activating, "
              f"{int((sign < 0).sum())} repressing); left out: {', '.join(dropped) or 'none'}")
        for genes, level in components(net):
            print(f"  SCC level {level}: {', '.join(net.genes[g] for g in genes)}")
        print(f"  SCC sizes {real_grn.scc_sizes(net.adjacency())}; Boolean fixed points {len(fixed_points(net))}")
        for s, t, k in zip(src, tgt, sign):
            print(f"    {net.genes[s]} {'->' if k > 0 else '-|'} {net.genes[t]}")


def main():
    ap = argparse.ArgumentParser(description="RACIPE ensembles of the validation networks")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("structure", help="genes, edges and SCCs of the networks")
    p.add_argument("--networks", nargs="+", default=list(NETWORKS))
    p = sub.add_parser("build", help="draw the RACIPE models and solve them")
    p.add_argument("--networks", nargs="+", default=list(NETWORKS))
    p.add_argument("--out_dir", type=Path, default=OUT_DIR)
    p.add_argument("--models", type=int, default=2000, help="RACIPE models per network")
    p.add_argument("--num_findT", type=int, default=RACIPE["num_findT"])
    p.add_argument("--num_ode", type=int, default=RACIPE["num_ode"], help="random starts per model, 0: none")
    p.add_argument("--ode_time", type=float, default=200.0, help="integration time (k >= 0.1: 20 lifetimes)")
    p.add_argument("--ode_dt", type=float, default=0.05)
    p.add_argument("--ode_batch", type=int, default=50)
    p.add_argument("--tol", type=float, default=0.5, help="decades, as in validate.py score")
    p.add_argument("--max_calls", type=int, default=5000, help="SCC solves per model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_cuda", action="store_true")
    args = ap.parse_args()
    if args.command == "structure":
        run_structure(args)
        return
    device = torch_device(args.no_cuda)
    for name in args.networks:
        build(name, args, device)


if __name__ == "__main__":
    main()
