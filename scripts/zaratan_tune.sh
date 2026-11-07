#!/bin/bash
# Hyperparameter tuning as a job array, one sensor per task.
# 54 configurations x 2 arms x 2 seeds = 216 runs per sensor.

#SBATCH --job-name=d612-tune
#SBATCH --account=msml612-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4096
#SBATCH --time=03:00:00
#SBATCH --array=1-5%2
#SBATCH --output=logs/tune-%A_%a.out
#SBATCH --error=logs/tune-%A_%a.out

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
python -u src/tune.py --sensors "$SENSOR" --seeds 1 2 --out "tuning_${SENSOR}.csv"
