#!/bin/bash
#SBATCH --job-name=verify
#SBATCH --output=/scratch/gilbreth/gupt1042/cofix/logs/validation/verify_%j.out
#SBATCH --error=/scratch/gilbreth/gupt1042/cofix/logs/validation/verify_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --partition=a10
#SBATCH --account=ayg
# Verified inference (validation/scripts/verify.py) on the RACIPE ensembles built by jobs/racipe.sh: the
# released networks propose, Newton on the exact equations verifies, the index sum asks for more. Runs on
# all/ and matched/ with the network's proposals, and on all/ with random starts (the same search without
# the network). No network is retrained.
#
#   sbatch jobs/verify.sh
#
# Environment: REPO, PYTHON, OUT, SCORES, RELEASE as in jobs/racipe.sh. Finished runs are skipped.

set -euo pipefail
REPO=${REPO:-/scratch/gilbreth/gupt1042/cofix}
PYTHON=${PYTHON:-/home/gupt1042/.conda/envs/2025.06-py313/gnn/bin/python}
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
OUT=${OUT:-$REPO/work/validation/racipe}
SCORES=${SCORES:-$REPO/logs/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
stage() { echo "[$(date '+%F %T')] $*"; }

for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt validation/scripts/verify.py; do
  [ -f "$f" ] || { echo "missing $REPO/$f"; exit 1; }
done
[ -d "$OUT/all" ] || { echo "missing $OUT/all: run jobs/racipe.sh first"; exit 1; }

run() {
  local subset=$1 proposals=$2 dest=$SCORES/verified_${1}_${2}
  [ -d "$OUT/$subset" ] || { stage "no $subset models"; return; }
  [ -f "$dest/summary.json" ] && return
  stage "verified, $subset, $proposals proposals -> $dest"
  "$PYTHON" validation/scripts/verify.py score --data_dir "$OUT/$subset" --proposals "$proposals" \
      --root "$RELEASE"/root_seed{0,1,2}.pt --forced "$RELEASE"/forced_seed{0,1,2}.pt --out_dir "$dest"
}

run matched network
run all network
run all random
stage "finished: $SCORES/verified_*"
