#!/bin/bash
# Sections 3 to 5 of the README rest on only two free-flowing sensors. This runs
# the same three experiments (k sweep, rolling origin, tuning) at every other
# free-flowing sensor in the 20-sensor sweep: all nine below 12% congested that
# were not already in the six, including the ones where neighbours lost, so the
# sample is chosen by congestion rate and not by outcome.
#
# One sensor per task. Each step writes its own CSV as soon as it finishes, so
# a timeout in tuning does not lose the k sweep or rolling results.
#
# Fractional A100 slice: schedules in minutes, the full-A100 queue took weeks.
# The model needs well under the 5 GB the slice provides.

#SBATCH --job-name=d612-free
#SBATCH --account=msml612-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_1g.5gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4096
#SBATCH --time=05:00:00
#SBATCH --array=0-8%2
#SBATCH --output=logs/free-%A_%a.out
#SBATCH --error=logs/free-%A_%a.out

set -eo pipefail
mkdir -p logs results

SENSORS=(716949 772513 718204 717819 716956 765164 767573 773013 773974)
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

echo "task $SLURM_ARRAY_TASK_ID -> sensor $SENSOR"

echo "== k sweep"
python -u src/ksweep.py --sensors "$SENSOR" --k 0 1 2 3 5 --seeds 1 2 3 \
    --out "ksweep_${SENSOR}.csv"

echo "== rolling origin"
python -u src/rolling.py --sensors "$SENSOR" --k 0 1 2 3 5 --folds 4 --seeds 1 2 \
    --out "rolling_${SENSOR}.csv"

echo "== tuning"
python -u src/tune.py --sensors "$SENSOR" --seeds 1 2 --out "tuning_${SENSOR}.csv"
