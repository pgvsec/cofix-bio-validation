#!/bin/bash
#SBATCH --job-name=racipe
#SBATCH --output=/scratch/gilbreth/gupt1042/cofix/logs/validation/racipe_%j.out
#SBATCH --error=/scratch/gilbreth/gupt1042/cofix/logs/validation/racipe_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --partition=a10
#SBATCH --account=ayg
# RACIPE validation: draw and solve the RACIPE ensembles of Krumsiek 2011 and Shin 2025
# (validation/scripts/racipe.py build), then score the released networks on every model (all/) and on
# the models consistent with the published logic (matched/), at R = 0 and 15 Newton steps per SCC.
#
#   mkdir -p /scratch/gilbreth/gupt1042/cofix/logs/validation      # SLURM writes the logs there
#   sbatch jobs/racipe.sh                                           # from any directory
#   sbatch --export=ALL,MODELS=10000 jobs/racipe.sh                 # RACIPE's default ensemble size
#
# Environment: REPO (default /scratch/gilbreth/gupt1042/cofix), PYTHON (default the gnn conda env),
# MODELS (default 2000), SEED (default 0), OUT (default REPO/work/validation/racipe), SCORES (default
# REPO/logs/validation/racipe), RELEASE (default REPO/release). Finished builds and scores are skipped, so a
# resubmission continues.

set -euo pipefail
REPO=${REPO:-/scratch/gilbreth/gupt1042/cofix}
PYTHON=${PYTHON:-/home/gupt1042/.conda/envs/2025.06-py313/gnn/bin/python}
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
MODELS=${MODELS:-2000}
SEED=${SEED:-0}
OUT=${OUT:-$REPO/work/validation/racipe}
SCORES=${SCORES:-$REPO/logs/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
stage() { echo "[$(date '+%F %T')] $*"; }

for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt validation/scripts/racipe.py; do
  [ -f "$f" ] || { echo "missing $REPO/$f"; exit 1; }
done
"$PYTHON" -c "import numpy, scipy, networkx, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
mkdir -p "$OUT" "$SCORES"

stage "structure -> $SCORES/structure.txt"
"$PYTHON" validation/scripts/racipe.py structure > "$SCORES/structure.txt"

stage "build: $MODELS RACIPE models per network, seed $SEED -> $OUT"
"$PYTHON" validation/scripts/racipe.py build --models "$MODELS" --seed "$SEED" --out_dir "$OUT"

for subset in all matched; do
  [ -d "$OUT/$subset" ] || { stage "no $subset models"; continue; }
  for R in 0 15; do
    dest=$SCORES/ensemble_${subset}_r$R
    [ -f "$dest/summary.json" ] && continue
    stage "score $subset, R = $R -> $dest"
    "$PYTHON" validation/scripts/validate.py score --data_dir "$OUT/$subset" \
        --root "$RELEASE"/root_seed{0,1,2}.pt --forced "$RELEASE"/forced_seed{0,1,2}.pt \
        --refine_steps $R --out_dir "$dest"
  done
done
stage "finished: reports in $OUT/*_report.json, scores in $SCORES/"
