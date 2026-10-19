# Running this on Zaratan

Written from general SLURM practice, not from a Zaratan session. **Verify the
three site-specific values before submitting anything**; the smoke script has
the commands to look each one up.

## Why bother

Not for speed. The model is small enough that one A100 run takes about as long
as one run on a laptop GPU. The win is **parallelism**: a job array runs every
sensor at once. The last local sweep took 8.9 hours serially, and rolling-origin
validation multiplies that by the number of time windows.

## One-time setup

```sh
ssh <username>@login.zaratan.umd.edu

# 1. What is my allocation called, which partition has GPUs, how are they named?
sacctmgr show assoc user=$USER format=account
sinfo -s
sinfo -o "%P %G"
module avail python

# 2. Put those three values into the #SBATCH lines of both scripts.

# 3. Build the environment ON A COMPUTE NODE, never on the login node.
module load python
python -m venv ~/d612env
source ~/d612env/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match the CUDA module
pip install numpy pandas scipy scikit-learn h5py matplotlib

# 4. Copy the repo up. The processed .npz files are small, about 1.7 MB.
#    From your laptop:
#    rsync -av --exclude .git --exclude 'data/raw/METR-LA.h5' \
#        ~/SCHOOL/DATA612/term-project/ <user>@login.zaratan.umd.edu:~/term-project/
```

## Then

```sh
sbatch scripts/zaratan_smoke.sh     # ~20 min, proves the path works
squeue -u $USER
cat logs/smoke-*.out

sbatch scripts/zaratan_sweep.sh     # the real thing, six tasks in parallel
```

## Things that go wrong, in the order they usually do

| Symptom | Cause |
| --- | --- |
| `Invalid account` | the `--account` placeholder is still `CHANGEME` |
| `Invalid partition` | partition is not called `gpu` here, check `sinfo -s` |
| job runs but `nvidia-smi` fails | asked for the wrong `--gres` name |
| `cuda available: False` | pip installed a CPU-only torch wheel |
| works once, fails in the array | per-task memory or time limit too low |

**Never run training on a login node.** Use `sbatch`, or `salloc` for an
interactive session.
