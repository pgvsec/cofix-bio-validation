# Audit of the published-network validation (2026-12-18)

Scope: `validation/` (scripts, models, tables), `work/validation/cases/` (built ground truth) and
`logs/validation/` (scores), checked against `GRN_candidate_networks_report.pdf` §8. No code was changed and
nothing was re-run; the numbers below are read from the existing logs and `meta.json` files.

## 1. Report §8 checklist

| §8 step | Status | Where |
| --- | --- | --- |
| 1. Fix condition, propagate constants, functional signed graph | Done | `network.py` `reduce_network`, `condition_network` |
| 2. LP threshold form; documented ThPOK surrogate | Done. Surrogate = max-margin threshold rule with the same Boolean fixed points, fewest changed rows (MILP); rows stored in `meta.json` | `network.py` `threshold_form`, `surrogate_table` |
| 3. Ensemble around the threshold point, accept iff stable FPs binarised = Boolean FPs, report acceptance | Done; 200 accepted sets per network, rates 0.1 %-13 % | `validate.py` `sample_parameters`, `screen`, `build_network` |
| 4. Complete certified fixed-point set, SCC by SCC with forcing | Done, and stronger than asked: interval branch-and-prune (Krawczyk) + index-sum check instead of multistart Newton | `validate.py` `box_roots`, `solve_walk` |
| 5. Score count, recall, precision, stability, per-SCC vs composed | Done | `validate.py` `score`; `logs/validation/ensemble_r{0,15}` |
| §7 toggle switch with Gardner 2000 fitted parameters | **Not done.** `real_grn.py` has the toggle only as logic (`u, !v`), not with the published parameters | - |

12 distinct networks from 28 conditions: Krumsiek 2011 (1), T cells 2013 (4), lymphopoiesis 2015 (6),
2025 (1). Case folders in `work/validation/cases/` match the scored logs (acceptance rates agree).
`cases_old/`, `cases_partial/`, `cases_label_solver/` are earlier runs and are not used by `score`.

## 2. Current scores (R = 0, pooled over 12 networks, 2400 cases; `logs/validation/retry.log`)

Exact count 0.021, recall 0.085, precision 0.319, stability agreement 0.112, Boolean states 0.284.
With 15 Newton steps (R = 15): recall 0.191, precision 0.734.

## 3. Why the scores are low: the ground truth is outside the training distribution

The failure is in the root SCCs. Forced SCCs score 0.61-1.00 exact count; root SCCs 0.00 in 11 of 12.

| Network | Root SCC genes | Root FPs mean (max) | Predicted | Forced calls with 1 FP |
| --- | --- | --- | --- | --- |
| krumsiek2011 | 8 | 12.5 (19) | 5.4 | 91 % |
| lymph2015 N0 | 10 | 49.3 (117) | 3.0 | 91 % |
| lymph2015 N-BCR | 10 | 48.0 (155) | 3.0 | 100 % |
| lymph2015 N-BM | 10 | 50.1 (165) | 3.0 | 91 % |
| lymph2015 N-Th1 | 10 | 10.9 (21) | 2.8 | 100 % |
| lymph2015 N-Treg | 10 | 11.6 (25) | 2.9 | 100 % |
| lymph2015 N-thy | 3 | 7.2 (11) | 4.7 | 38 % |
| lymph2025 N-TCR | 6 | 3.0 (3) | 2.8 | 0 % |
| tlym2013 N0 | 4 | 10.3 (17) | 4.7 | 46 % |
| tlym2013 N-Th1 | 4 | 7.2 (9) | 1.9 | 75 % |
| tlym2013 N-Th2 | 7 | 7.2 (11) | 2.8 | 65 % |
| tlym2013 N-Treg | 4 | 7.2 (11) | 1.9 | 69 % |

1. **Fixed-point count ceiling.** Training drops samples with more than 16 fixed points
   (`train.py` `max_fp = 16`, 16 decoder slots). Three lymph2015 networks average about 49 root fixed points
   (max 165). They cannot be scored exactly by construction.
2. **Count tail.** Even the 4-gene roots carry 7-10 fixed points (e.g. tlym2013 N0: 5 stable states, one per
   mutually repressing TF plus all-off, plus saddles). The README gives root count accuracy 0.47 at k = 5
   and 0.20 at k = 7 on Corpus A, so these are tail cases even when the size is in support.
3. **SCC size.** 6 of 12 roots have 7-10 genes; Corpus A has 2-6.
4. **Parameter prior.** 43-94 % of thresholds lie outside the training switch band (0.8 decades of the
   regulator's midpoint). Four networks were built with Hill 4-5 and margin 0.8 only. The sampler draws
   near-Boolean, strongly saturated parameters, which maximises multistability.
5. **Selection.** Acceptance is 0.1-13 % after the screen. Krumsiek's build had about 80 % of solved sets
   uncertified (`build.log`). The accepted sets are the multistable, certifiable corner of the space.
6. **Forced scores are inflated.** In 8 networks most forced calls have exactly one fixed point. The
   non-trivial forced cases (lymph2025, tlym2013 N0) score 0.61 and 0.72.
7. **What the model gets right.** Pattern precision is 0.47-1.00: predicted attractors are mostly real
   Boolean states, but too few are predicted (pattern recall 0.10-0.65).

## 4. Smaller items

- The ThPOK surrogate changes 2 truth-table rows in tlym2013 N0 (CD4=1, Runx3=1 → 0; CD8=1, Tbet=1 → 0),
  both rows no Boolean fixed point reaches.
- 2015 pro-B column: Bcl2 = 0 in Table A.3 although the rule gives Bcl2 = 1 (report §5.3).
- `validation/README.md` runs from `~/Desktop/GNN-main` with `conda activate pseudo`; cluster paths need
  their own setup.

## 5. Options for the one-to-one validation

A. **Score in support.** Re-run `build` with the acceptance additionally requiring every threshold inside
   the training switch band, Hill coefficients drawn with the training weights, and at most 16 fixed points
   per SCC; report the in-support subset next to the current full set. Keeps the comparison one-to-one on
   identical parameter sets.
B. **Stratify the existing scores** by root SCC size (2-6 vs 7-10) and by root fixed-point count
   (≤ 7, 8-16, > 16). No new solves; shows how much of the gap is distribution shift.
C. **Toggle-switch positive control** with the published Gardner 2000 parameters (§7), transcribed from the
   paper.
D. Treat lymph2015 N0 / N-BCR / N-BM as out of scope (above the 16-slot ceiling), or report them separately.
