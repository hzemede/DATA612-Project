"""Hyperparameter tuning, the last metric the proposal commits to.

The proposal promises to tune "the number of hidden layers, batch size,
learning rate and dimensions, number of neighboring sensors". Neighbour count
was swept in ksweep.py; this covers the other four.

Two rules, both learned the hard way earlier in this project.

Selection never touches test. Validation is split in two, the first half
stopping training and the second choosing the configuration, because a score
that is also the early-stopping criterion is a minimum over epochs and
flatters wider models. Test is read once, at the chosen configuration.

Both arms get the same budget. Tuning only the spatial model and comparing it
against an untuned baseline would manufacture a win. Every configuration in
the grid is tried for the target-only model and the spatial model alike, each
picks its own best on validation, and the comparison is between two tuned
models.

    python src/tune.py --sensors 717608 --seeds 1 2
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from copy import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from data import Scaler
from train import pick_device
from train_multi import MULTI_DIR, RESULTS, load_sensor, run_one

# n_heads stays at 4 throughout: it must divide d_model, and 32, 64 and 128 all
# do. Varying it as well would confound width with head count.
GRID = {
    "d_model": [32, 64, 128],
    "n_layers": [1, 2, 4],
    "lr": [3e-4, 1e-3, 3e-3],
    "batch_size": [128, 256],
}


def configurations():
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        yield dict(zip(keys, values))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=["717608"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--k", type=int, default=5,
                   help="neighbours for the spatial arm; the baseline is always 0")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--out", default="tuning.csv")
    base_args = p.parse_args()

    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str})
    index = index[index.sensor.isin(base_args.sensors)].reset_index(drop=True)

    device = pick_device()
    grid = list(configurations())
    total = len(grid) * 2 * len(base_args.seeds) * len(index)
    print(f"device {device} | {len(index)} sensors | {len(grid)} configurations "
          f"| {len(base_args.seeds)} seeds | {total} runs total\n")

    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        path = MULTI_DIR / f"{sensor}.npz"
        t0 = time.time()
        print(f"=== sensor {sensor} ({meta['congestion_rate']*100:.1f}% congested) ===")

        for arm, chans in [("target only", slice(0, 1)),
                           (f"plus {base_args.k} neighbours", slice(0, base_args.k + 1))]:
            data = load_sensor(path, chans)
            for cfg in grid:
                a = copy(base_args)
                for key, value in cfg.items():
                    setattr(a, key, value)
                a.n_heads = base_args.n_heads

                runs = [run_one(data, scaler, s, device, a) for s in base_args.seeds]
                rows.append({
                    "sensor": sensor,
                    "congestion_rate": float(meta["congestion_rate"]),
                    "arm": arm, **cfg,
                    "val_mae": float(np.mean([r["_val_mae"] for r in runs])),
                    "test_mae": float(np.mean([r["overall"]["MAE"] for r in runs])),
                    "test_mae_congested": float(np.mean([r["congested"]["MAE"] for r in runs])),
                    "params": int(runs[0]["_n_params"]),
                    "train_s": float(np.mean([r["_train_seconds"] for r in runs])),
                })

            # Report the pick for this arm, chosen on validation alone.
            sub = pd.DataFrame([r for r in rows if r["sensor"] == sensor and r["arm"] == arm])
            best = sub.loc[sub.val_mae.idxmin()]
            print(f"  {arm:<20} best on val: d_model={int(best.d_model)} "
                  f"layers={int(best.n_layers)} lr={best.lr:g} batch={int(best.batch_size)}"
                  f"  -> test {best.test_mae:.3f}")

        s = pd.DataFrame([r for r in rows if r["sensor"] == sensor])
        picks = {arm: g.loc[g.val_mae.idxmin()] for arm, g in s.groupby("arm")}
        base = picks["target only"]
        spat = picks[f"plus {base_args.k} neighbours"]
        gain = (base.test_mae - spat.test_mae) / base.test_mae * 100
        print(f"  -> tuned vs tuned: {base.test_mae:.3f} to {spat.test_mae:.3f} "
              f"({gain:+.1f}%)   [{time.time()-t0:.0f}s]\n")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / base_args.out, index=False)
    print(f"saved results/{base_args.out}")


if __name__ == "__main__":
    main()
