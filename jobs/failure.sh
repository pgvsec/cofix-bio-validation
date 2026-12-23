#!/bin/bash
#SBATCH --job-name=failure
#SBATCH --output=/scratch/gilbreth/gupt1042/cofix/logs/validation/failure_%j.out
#SBATCH --error=/scratch/gilbreth/gupt1042/cofix/logs/validation/failure_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --partition=a10
#SBATCH --account=ayg
# Phase portraits and failure analysis of the biological validation. Two modes only: the pure GNN (no
# Newton) and the GNN + 15 Newton steps (the released pipeline). No verified search. No retraining.
#   1. phase portraits (validation/scripts/phase_portraits.py), 3 panels: ground truth | pure GNN | + Newton
#        colorectal SREBF1-YY1 (2 genes, exact portrait)   success, typical, failure   (all models)
#        colorectal 7-gene SCC (projected)                 typical, failure            (all models)
#        Krumsiek 8-gene lineage switch (projected)        success, typical, failure   (matched models)
#   2. failure analysis per fixed point (validation/scripts/failure.py) on matched/ and all/,
#      figures at 0.1 and 0.5 decades
#   3. size sweep (validation/scripts/size_sweep.py): random SCCs of 2-8 genes with training and with
#      RACIPE parameters, and every SCC call of the two networks; figures
#
#   sbatch jobs/failure.sh
#
# Outputs under logs/validation/: phase_portraits_v2/, failure_v2/, size_sweep/. Finished steps are skipped,
# so a resubmission after a timeout continues.

set -euo pipefail
REPO=${REPO:-/scratch/gilbreth/gupt1042/cofix}
PYTHON=${PYTHON:-/home/gupt1042/.conda/envs/2025.06-py313/gnn/bin/python}
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
OUT=${OUT:-$REPO/work/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
FIGS=${FIGS:-$REPO/logs/validation}
CKPT=(--root "$RELEASE"/root_seed{0,1,2}.pt --forced "$RELEASE"/forced_seed{0,1,2}.pt)
stage() { echo "[$(date '+%F %T')] $*"; }

for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt \
         validation/scripts/{phase_portraits,portraits,failure,size_sweep,racipe}.py; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
[ -d "$OUT/all" ] || { echo "missing $OUT/all: run jobs/racipe.sh first"; exit 1; }
"$PYTHON" -c "import matplotlib" || { echo "matplotlib missing in $PYTHON"; exit 1; }

# 1. phase portraits --------------------------------------------------------------------------------
portrait() {   # network subset scc-label kind [--scc ...]
  local net=$1 subset=$2 label=$3 kind=$4; shift 4
  local dest=$FIGS/phase_portraits_v2/$net/$label/$kind
  if [ -n "$(ls "$dest"/*/summary.json 2>/dev/null)" ]; then return; fi
  stage "phase portrait: $net $label ($subset), $kind"
  "$PYTHON" validation/scripts/phase_portraits.py --data_dir "$OUT/$subset" --network "$net" "${CKPT[@]}" \
      --case "$kind" --out_dir "$dest" "$@" || stage "  no $kind call for $net $label"
}
for kind in success typical failure; do portrait shin2025 all pair "$kind"; done
for kind in typical failure; do portrait shin2025 all scc7 "$kind" --scc largest; done
for kind in success typical failure; do portrait krumsiek2011 matched scc8 "$kind"; done

# 2. failure analysis -------------------------------------------------------------------------------
for subset in matched all; do
  dest=$FIGS/failure_v2/$subset
  [ -d "$OUT/$subset" ] || continue
  stage "failure analysis, $subset -> $dest"
  "$PYTHON" validation/scripts/failure.py run --data_dir "$OUT/$subset" --networks krumsiek2011 shin2025 \
      "${CKPT[@]}" --out_dir "$dest" --tols 0.5 0.1
  for tol in 0.1 0.5; do "$PYTHON" validation/scripts/failure.py plot --out_dir "$dest" --tol "$tol"; done
done

# 3. size sweep ---------------------------------------------------------------------------------------
dest=$FIGS/size_sweep
stage "size sweep, synthetic SCCs -> $dest"
"$PYTHON" validation/scripts/size_sweep.py synthetic "${CKPT[@]}" --out_dir "$dest" --graphs 60 --draws 5
stage "size sweep, biological SCCs -> $dest"
"$PYTHON" validation/scripts/size_sweep.py real "${CKPT[@]}" --out_dir "$dest" --data_dir "$OUT/all" \
    --networks krumsiek2011 shin2025
"$PYTHON" validation/scripts/size_sweep.py plot --out_dir "$dest"
stage "finished: $FIGS/phase_portraits_v2, $FIGS/failure_v2, $FIGS/size_sweep"
