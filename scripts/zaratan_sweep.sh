#!/bin/bash
# The sweep as a job array: one sensor per array task, running in parallel.
# This is the whole reason for using the cluster. The same work took 8.9 hours
# serially on a laptop.
#
#   sbatch scripts/zaratan_sweep.sh
#
# --array=0-5 means six tasks, one per sensor below. Raise it if you add more.

#SBATCH --job-name=d612-sweep
#SBATCH --account=CHANGEME
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/sweep-%A_%a.out
#SBATCH --error=logs/sweep-%A_%a.out

set -euo pipefail
mkdir -p logs results

SENSORS=(716955 773012 717498 772140 717465 717608)
SENSOR=${SENSORS[$SLURM_ARRAY_TASK_ID]}

module purge
module load python
source "$HOME/d612env/bin/activate"
cd "$SLURM_SUBMIT_DIR"

echo "task $SLURM_ARRAY_TASK_ID -> sensor $SENSOR on $(hostname)"
python src/ksweep.py --sensors "$SENSOR" --k 0 1 2 3 5 --seeds 1 2 3 \
    --out "sweep_${SENSOR}.csv"
