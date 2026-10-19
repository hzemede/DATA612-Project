#!/bin/bash
# Smoke test: prove the environment works before anything depends on it.
# One short job. If this passes, the sweep script will too.
#
#   sbatch scripts/zaratan_smoke.sh
#   squeue -u $USER
#   cat logs/smoke-<jobid>.out
#
# VERIFY THESE THREE LINES FIRST, they are site specific:
#   --account   your allocation      -> sacctmgr show assoc user=$USER format=account
#   --partition the GPU partition    -> sinfo -s
#   --gres      how GPUs are named   -> sinfo -o "%P %G"

#SBATCH --job-name=d612-smoke
#SBATCH --account=CHANGEME
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/smoke-%j.out
#SBATCH --error=logs/smoke-%j.out

set -euo pipefail
mkdir -p logs

echo "host $(hostname)   started $(date)"
nvidia-smi || { echo "no GPU visible: check --partition and --gres"; exit 1; }

module purge
module load python          # verify the exact name with: module avail python
source "$HOME/d612env/bin/activate"

cd "$SLURM_SUBMIT_DIR"
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
else:
    raise SystemExit("torch cannot see the GPU: the wheel is probably CPU-only")
PY

# One real training run, smallest possible, just to prove the path end to end.
python src/ksweep.py --sensors 717608 --k 0 1 --seeds 1 --out smoke.csv
echo "finished $(date)"
