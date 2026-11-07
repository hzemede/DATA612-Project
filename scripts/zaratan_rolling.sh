#!/bin/bash
# Rolling-origin selection as a job array, one sensor per task.
# This is the run that actually needs a cluster: folds x k x seeds per sensor.

#SBATCH --job-name=d612-roll
#SBATCH --account=msml612-class
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4096
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/roll-%A_%a.out
#SBATCH --error=logs/roll-%A_%a.out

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
python -u src/rolling.py --sensors "$SENSOR" --k 0 1 2 3 5 --folds 4 --seeds 1 2 \
    --out "rolling_${SENSOR}.csv"
