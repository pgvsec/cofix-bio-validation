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
# Failure analysis and 2-D phase portraits of the biological validation, on the RACIPE ensembles built by
# jobs/racipe.sh. No network is retrained.
#   1. phase portraits (validation/scripts/phase_portraits.py), GNN and verified inference on the same call:
#        colorectal  exact 2-D portrait of the SREBF1-YY1 SCC (all models)
#        Krumsiek    projected portrait of the 8-gene root SCC (phenotype-matched models)
#   2. failure analysis (validation/scripts/failure.py) on all/ and on matched/, then its figures at
#      matching tolerances 0.5, 0.1 and 0.01 decades (logs/validation/failure_tol/<subset>/tol_<tol>/)
#
#   sbatch jobs/failure.sh
#
# Environment: REPO, PYTHON, OUT, RELEASE as in jobs/racipe.sh; FIGS (output). Finished steps are skipped.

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

for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt validation/scripts/{phase_portraits,portraits,failure,verify}.py; do
  [ -f "$f" ] || { echo "missing $REPO/$f"; exit 1; }
done
[ -d "$OUT/all" ] || { echo "missing $OUT/all: run jobs/racipe.sh first"; exit 1; }
"$PYTHON" -c "import matplotlib" || { echo "matplotlib missing in $PYTHON"; exit 1; }

portrait() {   # network subset
  local net=$1 subset=$2 dest=$FIGS/phase_portraits/$1
  if [ -z "$(ls "$dest"/gnn/*/summary.json 2>/dev/null)" ]; then
    stage "phase portrait, $net ($subset), GNN"
    "$PYTHON" validation/scripts/phase_portraits.py --data_dir "$OUT/$subset" --network "$net" "${CKPT[@]}" \
        --mode gnn --out_dir "$dest/gnn"
  fi
  if [ -z "$(ls "$dest"/verified/*/summary.json 2>/dev/null)" ]; then
    local case
    case=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['case'])" "$(ls "$dest"/gnn/*/summary.json | head -1)")
    stage "phase portrait, $net ($subset), verified, case $case"
    "$PYTHON" validation/scripts/phase_portraits.py --data_dir "$OUT/$subset" --network "$net" "${CKPT[@]}" \
        --mode verified --case "$case" --out_dir "$dest/verified"
  fi
}

analysis() {   # subset; results at matching tolerances 0.5, 0.1 and 0.01 decades, and each method's cost
  local subset=$1 dest=$FIGS/failure_tol/$1
  [ -d "$OUT/$subset" ] || { stage "no $subset models"; return; }
  stage "failure analysis, $subset -> $dest"
  "$PYTHON" validation/scripts/failure.py run --data_dir "$OUT/$subset" --networks krumsiek2011 shin2025 \
      "${CKPT[@]}" --out_dir "$dest" --tols 0.5 0.1 0.01
  for tol in 0.5 0.1 0.01; do
    "$PYTHON" validation/scripts/failure.py plot --out_dir "$dest" --tol "$tol"
  done
}

portrait shin2025 all
portrait krumsiek2011 matched
analysis matched
analysis all
stage "finished: $FIGS/phase_portraits, $FIGS/failure_tol"
