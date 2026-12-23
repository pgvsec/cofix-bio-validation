# Zero-shot validation on published logic networks

> **RACIPE validation (current).** Two networks, Krumsiek 2011 (11 genes, SCCs 8 -> 3) and the Shin
> et al. 2025 colorectal reversion switch (15 genes, SCCs 3 -> 2 -> 7 plus KLF6 -> BHLHE40), with parameter
> ensembles from RACIPE (Huang et al. 2017) and certified fixed points: `scripts/racipe.py`,
> `jobs/racipe.sh`, choice of method in `PARAMETERS.md`. `sbatch -A <account> jobs/racipe.sh` builds
> `work/validation/racipe/{all,matched}/` and scores the released ensemble into `logs/validation/racipe/`.
> Verified inference: `scripts/verify.py`, `jobs/verify.sh`. Figures and failure analysis:
> `scripts/portraits.py`, `scripts/phase_portraits.py`, `scripts/failure.py`, `jobs/portraits.sh`,
> `jobs/failure.sh`, explained in `PHASE_PORTRAITS.md`.
> The rest of this file describes the earlier 12-network validation.

Krumsiek 2011 (myeloid), the 2013 T-cell model and the 2015 and 2025 lymphopoiesis models, turned into Hill networks. `GRN_candidate_networks_report.pdf` is the report that selected them; the script names in it refer to an earlier set.

## Contents

| Path | What it is |
| --- | --- |
| `models/` | `lymph2015_rules.R` (authors' R file, 81 nodes), `lymph2025_model.jl` (authors' Julia supplementary file, 95 nodes), `tlym2013_rules.R` (2013 T-cell model converted from the Cell Collective version, not the authors' Suppl. Table 1; report section 2). The Krumsiek 2011 rules are in `scripts/network.py`. |
| `published_tables/` | Published attractor tables, transcribed: 2013 Table 1, 2015 Table A.3. |
| `scripts/network.py` | Rules, conditions, reduced networks, surrogate rules; `structure`, `check`, `protocols`. |
| `scripts/validate.py` | Hill parameter sets, ground truth and scores; `build`, `score`. |
| `requirements.txt` | numpy, scipy >= 1.9, networkx, torch, mpbn. |

## Method

- Conditions: `published ...` is the authors' setting; `N...` holds the secreted cytokines at 0 (our construction, not simulated in the papers).
- Reduction: constants are propagated; genes downstream of every cycle and parts without a Boolean fixed point (the PU.1 loop) are dropped. Networks with SCC depth >= 2 and no SCC above 10 genes go to the GNN: 12 distinct networks of 7-15 genes.
- A product of Hill factors represents linear-threshold rules only. A rule without a threshold form (ThPOK) is replaced by the largest-margin threshold rule with the same Boolean fixed points, with the fewest changed rows among those.
- Parameters: P and K from the training prior, fold changes and thresholds from each rule's linear form, H = sqrt(F) at the regulator's on/off level, Hill coefficients 2-5.
- A parameter set is accepted when its solve is certified and its stable fixed points, binarised at the on/off levels, equal the Boolean fixed points.

## Running

From the repository root; `validate.py` uses `real_grn.py`, `assemble.py`, `data.py` and `evaluate.py`.

```bash
conda activate pseudo
cd ~/Desktop/GNN-main
export PYTHONPATH=$PWD
python validation/scripts/network.py structure
python validation/scripts/network.py check
python validation/scripts/network.py protocols
python validation/scripts/validate.py build --cases 200 --networks krumsiek2011_published_no_inputs \
  tlym2013_N_Th1_IFNg_1 tlym2013_N_Th2_IL4_1 tlym2013_N_Treg_TGFb_1 lymph2015_N_thy_Dll1_1 \
  lymph2015_N_Th1_IFNg_1 lymph2015_N_Treg_TGFb_1 lymph2025_N_TCR_TCR_1
python validation/scripts/validate.py build --cases 200 --margin 0.8 --hill_min 4 --networks \
  tlym2013_N0_neutralized lymph2015_N0_neutralized lymph2015_N_BM_Flt3L_1 lymph2015_N_BCR_BCR_1
for R in 0 15; do
  python validation/scripts/validate.py score --root release/root_seed{0,1,2}.pt \
    --forced release/forced_seed{0,1,2}.pt --refine_steps $R --out_dir logs/validation/ensemble_r$R
done
python validation/scripts/figures.py
```

`build` skips finished networks. A network without an accepted set gets `rejected.json`; `--margin` and `--hill_min` change the sampling and are stored in `meta.json` with the surrogate rows.

| Output | Contents |
| --- | --- |
| `logs/validation/structure.csv` | SCC structure and surrogates of every condition |
| `logs/validation/check.json`, `protocols.json` | agreement with the publications |
| `work/validation/cases/<network>/` | accepted parameter sets and labels |
| `logs/validation/ensemble_r<R>/` | scores |

## Checks against the publications

- Boolean states: 2013, 9 of 9 columns exact; 2015, 11 of 12. The pro-B column has Bcl2 = 0 although the rule is Bcl2 = FR4 OR STAT5 (report section 5.3).
- SQUAD basin sizes within 0.17 percentage points of the published values; 0.000% (2013) and 0.125% (2015) of start states end outside the table.
- The 2015 stimulus protocols end in the published states (plasma cell, CTL).

## Limits

- SQUAD's h = 50 and gamma = 1 are not measured; only steady-state patterns are meaningful.
- The Hill networks share the Boolean fixed points of the published logic, not its equations or dynamics.