# Running this on Zaratan

Syntax below follows the HPC@UMD documentation. The only value you must look up
is your allocation account.

## Why bother

Not for speed. This model is small enough that one A100 run takes about as long
as one run on a laptop GPU. The win is **parallelism**: a job array runs every
sensor at once. The last local sweep took 8.9 hours serially, and rolling-origin
validation multiplies that by the number of time windows.

## Connecting

```sh
ssh <directory-id>@login.zaratan.umd.edu
```

Your UMD Directory ID and passphrase, the same as for university email.
**MFA is mandatory**: either connect to the university VPN first (easier), or
answer a DUO prompt on every session.

**Never run anything heavy on a login node.** Zaratan's docs say this can get
your account suspended. Use `sbatch`, or `salloc` for an interactive session.

## One-time setup

```sh
# 1. Which allocation am I charging to?
sbalance

# 2. Put that name into --account in both scripts, replacing CHANGEME.

# 3. Work from scratch, not home. Home is not on the fast filesystem and the
#    docs say not to start jobs there. Your project scratch looks like:
#       /scratch/zt1/project/<project-name>/user/<directory-id>
cd /scratch/zt1/project/<project-name>/user/$USER

# 4. Build the environment.
source /etc/profile
module load python
module avail pytorch          # if a torch module exists, prefer it to pip
python -m venv ~/d612env
source ~/d612env/bin/activate
pip install --upgrade pip
pip install torch             # the default index ships CUDA wheels for linux
pip install numpy pandas scipy scikit-learn h5py matplotlib

# 5. Copy the repo up, from your laptop. The processed .npz files are ~1.7 MB,
#    and METR-LA.h5 is not needed unless you are rebuilding windows.
rsync -av --exclude .git --exclude 'data/raw/METR-LA.h5' \
  ~/SCHOOL/DATA612/term-project/ \
  <directory-id>@login.zaratan.umd.edu:/scratch/zt1/project/<project>/user/<id>/term-project/
```

## Then

```sh
sbatch scripts/zaratan_smoke.sh     # ~20 min, proves the path works
squeue -u $USER
cat logs/smoke-*.out                # want: "cuda available: True"

sbatch scripts/zaratan_sweep.sh     # the real thing, six tasks in parallel
```

## Partitions available

| Partition | Max walltime | Use |
| --- | --- | --- |
| `debug` | 15 min | quick syntax checks |
| `standard` | 7 days | CPU work |
| `gpu` | 7 days | anything needing a GPU, which is all of ours |
| `bigmem` | 7 days | large memory |
| `scavenger` | 14 days | preemptible, cheap, can be killed |

Hardware: 20 nodes with four A100 (40GB) each, 8 nodes with four H100 (80GB).
We ask for one GPU per task, which is plenty for a 167k-parameter model.

## Things that go wrong, in the order they usually do

| Symptom | Cause |
| --- | --- |
| `Invalid account` | `--account` is still `CHANGEME`, run `sbalance` |
| job pends forever | asked for more than the allocation allows, or the gpu partition is busy |
| `nvidia-smi` not found | missing `--partition=gpu` |
| `cuda available: False` | a CPU-only torch wheel got installed |
| slow I/O, or a warning about home | running from `~` instead of scratch |
| `module: command not found` | missing `source /etc/profile` |
