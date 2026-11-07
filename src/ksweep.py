"""How many neighbours actually help, and does the answer depend on congestion?

The multi-sensor sweep found that five neighbours hurt at congested sensors
while helping at free-flowing ones. Two explanations fit that:

  A. neighbour information genuinely does not help during congestion
  B. twelve input channels is too wide for the training budget on a harder
     target, so the spatial model is under-trained rather than under-informed

They make opposite predictions. Under A, every k loses at congested sensors.
Under B, a smaller k recovers the loss, because the input narrows while the
information most worth having (the nearest neighbour) is kept.

k = 0 is the target sensor alone, which is the baseline. Neighbours are stored
in descending order of adjacency weight, so taking the first k channels after
the target takes the k most strongly connected neighbours.

    python src/ksweep.py --sensors 773012 717498 --k 0 1 2 3 5 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from data import Scaler
from train import pick_device
from train_multi import MULTI_DIR, RESULTS, load_sensor, run_one


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=None)
    p.add_argument("--k", type=int, nargs="+", default=[0, 1, 2, 3, 5])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="ksweep.csv")
    args = p.parse_args()

    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str})
    if args.sensors:
        index = index[index.sensor.isin(args.sensors)].reset_index(drop=True)

    device = pick_device()
    print(f"device {device} | {len(index)} sensors | k {args.k} | seeds {args.seeds}\n")
    header = (f"{'sensor':<9}{'cong%':>7}" + "".join(f"{'k=' + str(k):>10}" for k in args.k)
              + f"{'k*':>9}{'test@k*':>11}")
    print("  (test MAE per k; k* chosen on VALIDATION, not on these columns)")
    print(header)
    print("-" * len(header))

    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        path = MULTI_DIR / f"{sensor}.npz"
        t0 = time.time()

        # Some sensors have fewer than max(k) neighbours. Slicing past the end
        # would silently reuse the same channels and mislabel the run, so skip
        # any k the sensor cannot actually supply.
        n_avail = len(str(meta["neighbors"]).split(","))
        ks = [k for k in args.k if k <= n_avail]
        if len(ks) < len(args.k):
            print(f"   ({sensor} has {n_avail} neighbours, skipping k > {n_avail})")
        per_k, val_k = {}, {}
        for k in ks:
            data = load_sensor(path, slice(0, k + 1))
            scores = [run_one(data, scaler, s, device, args) for s in args.seeds]
            maes = [r["overall"]["MAE"] for r in scores]
            vals = [r["_val_mae"] for r in scores]
            per_k[k] = float(np.mean(maes))
            val_k[k] = float(np.mean(vals))
            rows.append({
                "sensor": sensor,
                "congestion_rate": float(meta["congestion_rate"]),
                "k": k,
                "val_mae": float(np.mean(vals)),
                "mae": float(np.mean(maes)),
                "mae_std": float(np.std(maes)),
                "mae_congested": float(np.mean([r["congested"]["MAE"] for r in scores])),
                "per_seed": ";".join(f"{v:.4f}" for v in maes),
            })

        # k is chosen on validation. The test column is then simply read off at
        # that k, never searched over.
        best_k = min(val_k, key=val_k.get)
        cells = "".join(f"{per_k[k]:>10.3f}" if k in per_k else f"{'-':>10}"
                        for k in args.k)
        print(f"{sensor:<9}{meta['congestion_rate']*100:>6.1f}%{cells}{best_k:>9}"
              f"{per_k[best_k]:>11.3f}   ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / args.out, index=False)
    print(f"\nsaved results/{args.out}")


if __name__ == "__main__":
    main()
