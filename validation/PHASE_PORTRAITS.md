# Phase portraits and failure analysis: how they are made

Notes for `validation/scripts/phase_portraits.py`, `validation/scripts/failure.py` and `jobs/failure.sh`.

## 1. How the curves are drawn

Every curve is numerical integration of the exact ODEs,
dx_i/dt = P_i u_i ∏_j H_ji(x_j) − K_i x_i, with H = (1 + F r)/(1 + r) and r = (x/T)^n.
The GNN never produces a vector field.

| Element | How it is computed |
|---|---|
| Streamlines (black on the left, grey on the right) | The exact vector field d(log10 x)/dt on a 200 × 200 grid, drawn with matplotlib `streamplot`. |
| Separatrices (bold) and unstable manifolds (thin) | Start 0.001 decades from a saddle along an eigenvector of the Jacobian. The Jacobian comes from central differences (h = 1e-5) of the exact field. Integrate with a midpoint (RK2) scheme by arc length: backward in time along the stable eigenvector (the separatrix), forward along the unstable one. Stop at the plot edge, at a stall, or within 0.02 decades of a stable point. |
| Krumsiek projected trajectories | Semi-implicit Euler, x ← (x + dt·production)/(1 + dt·K), with dt ≤ 0.02 over t = 0–300, then projected onto the plane through three stable states. |

### What in the GNN panel comes from the GNN

The grey streamlines in the GNN panel are the same exact flow as in the ground-truth panel, drawn light for
reference. The bold curves are also traced with the exact ODEs, starting from the GNN's predicted saddle
positions and using its stability labels. The GNN supplies only:

- how many fixed points there are;
- their positions: the network's output, then 15 Newton steps on the exact equations, as in every reported
  score. The raw output before Newton is drawn as open triangles;
- their stable or saddle labels, from the network's stability head, not from the Jacobian.

So once the points and labels agree, the curves agree by construction. A missed saddle removes its
separatrix from the GNN panel; a wrong stability label draws a separatrix from the wrong point. A strictly
GNN-only panel would show only the points and their labels.

### Selection

The portrait shown is chosen by a written rule, not by hand.
- **Pool:** calls whose slice holds at least 2 stable states of the whole network and where the GNN's set
  equals the ground truth (same count, every point within 0.5 decades, same stability).
- **Pick:** the call with the most fixed points.

`summary.json` records the rule and the exact rate. On the local test set (200 colorectal models), 76 of 78
such calls are exact. The {SREBF1, YY1} SCC has 2 genes, inside the 2–6 training range, so this figure shows
in-distribution behaviour. Failures render with the same code: for example, case 73 (a missed saddle and
attractor) and the second upstream state of case 87 (swapped stability labels).

## 2. Full-network slice vs a 2-gene solve

The colorectal portrait integrates only SREBF1 and YY1, with every upstream gene held at one of its fixed
points. This is an exact 2-D slice of the full 15-gene portrait, and a stronger one than a generic slice:

- SREBF1 and YY1 depend only on upstream genes; nothing downstream feeds back to them.
- If the upstream genes start at a fixed point they stay there forever. So the plane "upstream = that state,
  SREBF1 and YY1 free" is invariant: trajectories never leave it.
- The velocity of SREBF1 and YY1 does not depend on downstream genes, so the field in this plane is exactly
  the full system's dynamics, whatever the downstream genes do.
- A generic slice of an N-D flow is not invariant: trajectories leave the plane, and the drawn field is not
  the real dynamics.

**Upstream stability.** The upstream state could itself be a saddle, which a cell never sits in. The script
therefore counts the stable states of the whole network that lie in each slice. Selection and rates use only
slices holding at least 2 of them; the selected local example holds 3.

**Krumsiek.** The lineage switch is an 8-gene SCC, so there is no exact 2-D portrait. Its figure is a
projection of real 8-D trajectories onto the plane through three stable states, and the title says so.
Projected curves may cross, and no separatrices are drawn, because they are 7-dimensional surfaces.

## 3. Files and how to run them

| File | Location |
|---|---|
| `phase_portraits.py` | `validation/scripts/` |
| `portraits.py` (helper imported by `phase_portraits.py`) | `validation/scripts/` |
| `failure.py` | `validation/scripts/` |
| `failure.sh` | `jobs/` |

The job also needs these, already present on Gilbreth: `validation/scripts/verify.py`, `validate.py`,
`network.py`, the six checkpoints in `release/`, and the RACIPE models in `work/validation/racipe/all` and
`work/validation/racipe/matched`.

On Gilbreth:

```bash
cd /scratch/gilbreth/gupt1042/cofix
```
```bash
sbatch jobs/failure.sh
```
```bash
squeue -u gupt1042
```

The job runs up to 12 hours. Its log is `logs/validation/failure_<jobid>.out` and errors go to
`failure_<jobid>.err`. It stops early with a message if matplotlib or an input is missing. If it times out,
submit it again: finished steps are skipped.

Outputs:
- `logs/validation/phase_portraits/shin2025/{gnn,verified}/<case>/fig_phase_portrait.png`, `.pdf`, `summary.json`
- `logs/validation/phase_portraits/krumsiek2011/{gnn,verified}/<case>/…`
- `logs/validation/failure/{matched,all}/fig_failure_{by_class,by_size,partial,spectrum}.png`, `.pdf`, `summary.json`

`failure.py` compares four methods on every certified fixed point: the GNN, the same number of random starts
with the same Newton steps, GNN plus verified search, and verified search from random starts. Report the
stable-state numbers for the pipeline they belong to: the raw GNN and verified inference differ a lot.
