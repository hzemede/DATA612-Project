#!/bin/bash
# Smoke test: prove the environment works before anything depends on it.
#
#   sbatch scripts/zaratan_smoke.sh
#   squeue -u $USER
#   cat logs/smoke-<jobid>.out
#
# ONE value below is site specific: --account. Find yours with `sbalance`.
# Everything else follows the documented Zaratan syntax.

#SBATCH --job-name=d612-smoke
#SBATCH --account=CHANGEME
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4096
#SBATCH --time=00:20:00
#SBATCH --output=logs/smoke-%j.out
#SBATCH --error=logs/smoke-%j.out

set -euo pipefail
mkdir -p logs

echo "host $(hostname)   started $(date)"
nvidia-smi || { echo "no GPU visible: check --partition=gpu and --gpus"; exit 1; }

source /etc/profile          # Zaratan's own examples do this before module load
module load python
source "$HOME/d612env/bin/activate"

cd "$SLURM_SUBMIT_DIR"
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("torch cannot see the GPU: almost certainly a CPU-only wheel")
print("device:", torch.cuda.get_device_name(0))
PY

# One real training run, smallest possible, to prove the path end to end.
python src/ksweep.py --sensors 717608 --k 0 1 --seeds 1 --out smoke.csv
echo "finished $(date)"
