#!/bin/bash
#SBATCH --job-name=portraits
#SBATCH --output=/scratch/gilbreth/gupt1042/cofix/logs/validation/portraits_%j.out
#SBATCH --error=/scratch/gilbreth/gupt1042/cofix/logs/validation/portraits_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=3:00:00
#SBATCH --partition=a10
#SBATCH --account=ayg
# Ground truth vs GNN figures (validation/scripts/portraits.py) on the Krumsiek RACIPE ensemble built by
# jobs/racipe.sh: bifurcation diagram, basin slice and fixed-point table of one parameter set, chosen by
# the rule in the script (not by hand). Three runs on the phenotype-matched models:
#   auto    / GNN inference        the exact case with the most stable states
#   auto    / verified inference   the same case and sweep through verify.py
#   typical / GNN inference        the exact case with the median number of fixed points
#
#   sbatch jobs/portraits.sh
#
# Environment: REPO, PYTHON, OUT, RELEASE as in jobs/racipe.sh; FIGS (output). Finished runs are skipped.

set -euo pipefail
REPO=${REPO:-/scratch/gilbreth/gupt1042/cofix}
PYTHON=${PYTHON:-/home/gupt1042/.conda/envs/2025.06-py313/gnn/bin/python}
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
OUT=${OUT:-$REPO/work/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
FIGS=${FIGS:-$REPO/logs/validation/portraits}
stage() { echo "[$(date '+%F %T')] $*"; }

for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt validation/scripts/portraits.py \
         validation/scripts/verify.py; do
  [ -f "$f" ] || { echo "missing $REPO/$f"; exit 1; }
done
[ -f "$OUT/matched/krumsiek2011/meta.json" ] || { echo "missing $OUT/matched/krumsiek2011: run jobs/racipe.sh first"; exit 1; }

run() {   # name case mode [extra arguments]
  local name=$1 case=$2 mode=$3 dest=$FIGS/$1
  shift 3
  [ -n "$(ls "$dest"/*/summary.json 2>/dev/null)" ] && return
  stage "portraits, case $case, $mode -> $dest"
  "$PYTHON" validation/scripts/portraits.py --data_dir "$OUT/matched" --network krumsiek2011 \
      --root "$RELEASE"/root_seed{0,1,2}.pt --forced "$RELEASE"/forced_seed{0,1,2}.pt \
      --case "$case" --mode "$mode" --out_dir "$dest" "$@"
}
field() { "$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))$2)" "$1"; }

run auto_gnn auto gnn
first=$(ls "$FIGS"/auto_gnn/*/summary.json | head -1)
run auto_verified "$(field "$first" "['case']")" verified \
    --sweep_gene "$(field "$first" "['bifurcation']['sweep_gene']")" \
    --readout "$(field "$first" "['bifurcation']['readout']")"
run typical_gnn typical gnn
stage "finished: $FIGS"
