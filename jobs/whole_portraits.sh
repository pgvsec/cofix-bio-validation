#!/bin/bash
#SBATCH --job-name=whole_portraits
#SBATCH --output=/scratch/gilbreth/gupt1042/cofix/logs/validation/whole_portraits_%j.out
#SBATCH --error=/scratch/gilbreth/gupt1042/cofix/logs/validation/whole_portraits_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --partition=a10
#SBATCH --account=ayg
# Whole-network phase portraits (validation/scripts/whole_portraits.py), 3 panels: ground truth | pure GNN
# | GNN + 15 Newton steps, in the plane of two marker genes, stable states labelled by phenotype.
#   myeloid      PU.1 vs GATA-1   matched models and all models   success, typical, failure
#   colorectal   YY1 vs KLF5      matched models and all models   success, typical, failure
#
#   sbatch jobs/whole_portraits.sh
#
# Outputs: logs/validation/whole_portraits/<network>/<subset>/<case>/: fig_phase_portrait (full), fig_panels.pdf
# and fig_legend.pdf (used by validation/scripts/compose_figures.py). Finished parts are skipped.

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
         validation/scripts/{whole_portraits,phase_portraits,portraits,validate}.py; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done

for subset in matched all; do
  for net in krumsiek2011 shin2025; do
    dest=$FIGS/whole_portraits/$net/$subset
    if [ -n "$(ls "$dest"/typical/*/summary.json 2>/dev/null)" ]; then continue; fi
    [ -f "$OUT/$subset/$net/meta.json" ] || { stage "no $subset set for $net"; continue; }
    stage "whole-network portraits: $net ($subset)"
    "$PYTHON" validation/scripts/whole_portraits.py --data_dir "$OUT/$subset" --network "$net" "${CKPT[@]}" \
        --out_dir "$dest" || stage "  failed: $net $subset"
  done
done
stage "finished: $FIGS/whole_portraits"
