# Parameters for the biological validation: options and decision (2026-12-18)

Networks: Krumsiek et al. 2011 (11 genes, 8 -> 3) and Shin et al. 2025 colorectal switch (15 genes kept,
3 -> 2 -> 7). Neither has published kinetic parameters; both are Boolean models.

Criterion: the option a reviewer can least object to in the "biological validation" section.

## Option A: measured turnover plus sampled regulation

Anchor production P and degradation K to measured mRNA/protein turnover (e.g. Schwanhäusser et al. 2011,
mouse NIH3T3), place thresholds relative to measured expression, sample F and n.

Why it adds little: with y_i = x_i K_i / P_i the fixed-point equations become

    y_i = prod_j H(y_j * P_j / K_j ; T_ji, n_ji, F_ji),

so P and K enter only through the scaled thresholds T_ji K_j / P_j. Once thresholds are placed relative
to each regulator's expression level, the measured P and K drop out of the fixed-point locations and
counts. The Jacobian is diag(K) (A - I) with A dimensionless, so det J, and with it the saddle / index
classification, is also K-independent. Measured turnover would set time scales, not the ground truth.

The parameters that do decide the fixed points (thresholds relative to expression, cooperativity n, fold
changes F, per edge) are measured only sporadically for these genes (single-gene studies, such as PU.1
dosage). A mixture of a few measured values and many sampled ones invites the objection of selective
choice. Turnover data are also cell-type mismatched (fibroblasts, HeLa) for haematopoietic and colon TFs.

## Option B: standard Boolean-to-continuous conversion

- Odefy / normalized HillCubes (Wittmann et al. 2009, BMC Syst Biol 3:98): citable, but the HillCube is a
  multilinear interpolation of the truth table, not a product of Hill factors, so the GNN cannot take it.
  Its n and k are generic defaults, not measurements either.
- RACIPE (Huang et al. 2017, PLoS Comput Biol 13:e1005456; code github.com/simonhb1990/RACIPE-1.0): the
  community-standard way to turn a signed topology into an ensemble of Hill ODE models. Checked in its
  source (`RACIPELIB.c`):
  - rate law: production = G * prod over regulators of Hillshift, degradation k x;
    `Hillshift(x, T, n, lambda) = lambda + (1 - lambda) / (1 + (x/T)^n)`, divided by lambda for an
    activator. This is exactly our H = (1 + F r)/(1 + r) with F = lambda and P = G / prod(lambda_act).
    Same model class, no translation.
  - defaults: G in [1, 100], k in [0.1, 1], n integer in [1, 6], lambda in [1, 100] (activation),
    1/lambda in [1, 100] (inhibition), all uniform; thresholds uniform in [0.02, 1.98] x the median level
    of the source gene, estimated by sampling (the half-functional rule).
  - documented options `-maxN 5` and `-minF 2` bring it inside our training support (n <= 5,
    F_act >= 2, F_rep <= 0.5).

## Decision: RACIPE

1. Published, widely used method; same equations as ours; parameter ranges are the tool's own
   documented defaults, not chosen by us. Two documented flags (maxN 5, minF 2) are the only change, and
   both are stated with their reason (training support).
2. Ground truth: every sampled model solved with the project's certified solver (all fixed points, stable
   and unstable, SCC by SCC). RACIPE itself only integrates from random starts and reports stable states;
   we report those too, as a cross-check.
3. Primary result on the unfiltered RACIPE ensemble (no selection by us). Secondary result on the subset
   whose stable states, binarised, reproduce the published Boolean attractors, with the subset size
   reported.
4. Wiring cited to the source files: Krumsiek 2011 Table 1 / Text S1; Shin et al. 2025 Table S2.

Known limits to state in the paper:
- RACIPE uses the signed topology, not the AND/OR logic of the rules; logic enters only through the
  secondary (attractor-matched) subset.
- Parameters are an ensemble over plausible ranges, not measured values. Approximate Bayesian computation
  on time-resolved expression data is the route to measured parameters (future work).

## Implementation (validation/scripts/racipe.py, jobs/racipe.sh)

- Networks from the rules (`racipe.py structure`): Krumsiek 30 functional edges (15 activating, 15
  repressing; the paper's text says 28 interactions), SCCs {Cebpa, EKLF, Fli1, Fog1, Gata1, Gata2, Pu1, SCL}
  -> {EgrNab, Gfi1, cJun}, 6 Boolean fixed points. Shin 2025: 15 genes, 36 edges (33 / 3), SCCs
  {CDX2, MYC, SMARCA4} -> {SREBF1, YY1} -> {DDIT3, FOSL2, FOXO3, JUN, KLF5, NFIL3, RELB}, with KLF6 ->
  BHLHE40 (self-loops) feeding the last; MAFF and KLF4 are read-outs and left out; 31 Boolean fixed points.
- RACIPE sampling reimplemented from RACIPELIB.c (estimate_threshold, range amplification, set_parameters,
  dist 1, SF 1, num_findT 10000), options maxN 5 and minF 2. The drawn values are saved in RACIPE's own
  parameters (`<net>_racipe_parameters.npz`).
- P = G / prod(lambda_act) falls below 0.01 for 13 % (Krumsiek) and 40 % (Shin) of genes; a change of that
  gene's concentration unit (exact: fixed points move by the same factor) brings it to 0.01. K, F, n and
  T are inside the training ranges without change.
- Binarisation for the matched subset: gene j is on above its RACIPE level (the median expression the
  half-functional rule estimates, the centre of its threshold range).
- Test run (60-100 models, CPU): every model certified; every ODE run that settled (about 3,800 runs)
  ended on a certified stable fixed point. Krumsiek: 6.8 fixed points and 2.7 stable on average, 80 %
  multistable, 15-28 % matched. Shin: 45 fixed points and 7.9 stable on average, 6 % of models have an SCC
  call with more than 16 fixed points (above the networks' slots), about 7-10 % matched.
