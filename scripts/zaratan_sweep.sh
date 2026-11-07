#!/bin/bash
# The sweep as a job array: one sensor per task, all running at once.
# This is the entire reason for using the cluster. The same work took 8.9
# hours serially on a laptop.
#
#   sbatch scripts/zaratan_sweep.sh
#
# Submit this from scratch, not from home. Home is not on the fast filesystem
# and Zaratan's docs say not to start jobs there.

#SBATCH --job-name=d612-sweep
#SBATCH --account=msml612-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4096
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/sweep-%A_%a.out
#SBATCH --error=logs/sweep-%A_%a.out

set -eo pipefail
mkdir -p logs results

SENSORS=(716955 773012 717498 772140 717465 717608)
SENSOR=${SENSORS[$SLURM_ARRAY_TASK_ID]}

echo "task $SLURM_ARRAY_TASK_ID starting on $(hostname)"
# /etc/profile and module scripts can return non-zero on Zaratan, which
# set -e turns into a silent exit with an empty log. Relax it here only.
set +e
source /etc/profile
module load pytorch
set -e
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
cd "$SLURM_SUBMIT_DIR"

echo "task $SLURM_ARRAY_TASK_ID -> sensor $SENSOR on $(hostname)"
python -u src/ksweep.py --sensors "$SENSOR" --k 0 1 2 3 5 --seeds 1 2 3 \
    --out "sweep_${SENSOR}.csv"
