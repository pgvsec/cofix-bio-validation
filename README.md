# cofix-bio-validation

Temporary staging repository for the biological validation of CoFix-GRN (Krumsiek 2011 and the Shin et al.
2025 colorectal network, with RACIPE parameter ensembles). Paths mirror the CoFix-GRN repository, so merging
means copying these files over it. Nothing here changes any existing CoFix-GRN code; only
`validation/README.md` is an existing file, with a note added at the top.

## Files

| Path | What it is |
|---|---|
| `validation/scripts/racipe.py`, `jobs/racipe.sh` | RACIPE parameter ensembles and certified fixed points; scores the released checkpoints. |
| `validation/scripts/verify.py`, `jobs/verify.sh` | Verified inference: GNN slots plus Newton verification until the index sum closes. |
| `validation/scripts/portraits.py`, `jobs/portraits.sh` | Bifurcation, basin and state figures; also a helper library for the scripts below. |
| `validation/scripts/phase_portraits.py` | Side-by-side ground truth vs GNN phase portraits. |
| `validation/scripts/failure.py` | Which fixed points the GNN misses, by stability class, size and spectrum. |
| `validation/scripts/size_sweep.py` | Recall against SCC size on random and biological SCCs. |
| `jobs/failure.sh` | Runs the SCC phase portraits, the failure analysis and the size sweep. |
| `validation/scripts/whole_portraits.py`, `jobs/whole_portraits.sh` | Whole-network phase portraits in a marker-gene plane, stable states labelled by phenotype. |
| `validation/scripts/compose_figures.py` | Builds the per-network paper figures (TikZ) from `results/`. |
| `results/` | Outputs of the Gilbreth runs. |
| `paper/` | Draft text of the biological validation and the composed figures. |
| `validation/PARAMETERS.md` | Why RACIPE for ground-truth parameters. |
| `validation/CANDIDATES.md` | Networks considered and why Krumsiek and colorectal were kept. |
| `validation/AUDIT.md` | Audit of the earlier 12-network validation. |
| `validation/PHASE_PORTRAITS.md` | How the portraits are drawn and what comes from the GNN. |

## Running on Gilbreth

Copy the files into `/scratch/gilbreth/gupt1042/cofix` at the same paths, then for example:

```bash
cd /scratch/gilbreth/gupt1042/cofix && sbatch jobs/failure.sh
```

## Merging into CoFix-GRN

Copy the tree over a CoFix-GRN checkout and commit; there are no deletions or renames.
