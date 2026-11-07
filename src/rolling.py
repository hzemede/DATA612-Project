"""Rolling-origin validation: choose k using several time periods, not one.

The diagnosis in results/ was that a single chronological validation window is
not representative of the test window at congested sensors. It ranked k
backwards there (spearman -0.80, -0.60) while ranking perfectly at
free-flowing sensors (+1.00), and the test-minus-validation gap was 1.4 to 2.5
mph against 0.09 to 0.26. Splitting that one window in two halved the selection
regret but could not fix it, because the problem is which period it is, not how
it is used.

Rolling origin attacks that directly. Train and validation are pooled, since
they are contiguous in time, and cut into several folds. Fold i trains on
everything before it and validates on it, so each k is scored against several
different periods and the selection no longer rests on one slice of May.

  |<------- fold 1 train ------>|<- val ->|
  |<----------- fold 2 train ------------>|<- val ->|
  |<--------------- fold 3 train ------------------>|<- val ->|
  ...                                                          |<-- test -->|

Test is never touched during selection. Once k is chosen, the model is
retrained on all of train plus validation and scored on test once.

Cost is the point: this multiplies training by the number of folds, which is
why it belongs on Zaratan rather than a laptop.

    python src/rolling.py --sensors 717608 --k 0 1 2 3 5 --folds 4 --seeds 1 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from data import Scaler, Split
from metrics import evaluate
from train import pick_device
from train_multi import MULTI_DIR, RESULTS, load_sensor, run_one


def _slice(s: Split, sl: slice) -> Split:
    return Split(X=s.X[sl], y=s.y[sl], X_mask=s.X_mask[sl], y_mask=s.y_mask[sl],
                 x_ts=s.x_ts[sl], y_ts=s.y_ts[sl])


def _concat(a: Split, b: Split) -> Split:
    return Split(X=np.concatenate([a.X, b.X]), y=np.concatenate([a.y, b.y]),
                 X_mask=np.concatenate([a.X_mask, b.X_mask]),
                 y_mask=np.concatenate([a.y_mask, b.y_mask]),
                 x_ts=np.concatenate([a.x_ts, b.x_ts]),
                 y_ts=np.concatenate([a.y_ts, b.y_ts]))


def rolling_folds(pool: Split, n_folds: int, val_frac: float = 0.15):
    """Expanding-window folds over the pooled train+val period.

    Each fold validates on a later stretch than the one before it, and trains
    on everything preceding. Returns (train, val) pairs in time order.
    """
    n = len(pool)
    val_len = int(n * val_frac)
    # Leave room for the first fold to have a reasonable amount of training data.
    first_end = n - n_folds * val_len
    if first_end < val_len:
        raise ValueError(f"{n_folds} folds of {val_len} windows do not fit in {n}")
    out = []
    for i in range(n_folds):
        tr_end = first_end + i * val_len
        out.append((_slice(pool, slice(0, tr_end)),
                    _slice(pool, slice(tr_end, tr_end + val_len))))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=None)
    p.add_argument("--k", type=int, nargs="+", default=[0, 1, 2, 3, 5])
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="rolling.csv")
    args = p.parse_args()

    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str})
    if args.sensors:
        index = index[index.sensor.isin(args.sensors)].reset_index(drop=True)

    device = pick_device()
    print(f"device {device} | {len(index)} sensors | k {args.k} | "
          f"{args.folds} folds | seeds {args.seeds}\n")

    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        path = MULTI_DIR / f"{sensor}.npz"
        t0 = time.time()
        print(f"--- sensor {sensor}  ({meta['congestion_rate']*100:.1f}% congested) ---")

        # Some sensors have fewer than max(k) neighbours. Slicing past the end
        # would silently reuse the same channels and mislabel the run, so skip
        # any k the sensor cannot actually supply.
        n_avail = len(str(meta["neighbors"]).split(","))
        ks = [k for k in args.k if k <= n_avail]
        if len(ks) < len(args.k):
            print(f"   ({sensor} has {n_avail} neighbours, skipping k > {n_avail})")
        fold_scores, final_scores = {}, {}
        for k in ks:
            data = load_sensor(path, slice(0, k + 1))
            pool = _concat(data["train"], data["val"])

            # Selection: average validation MAE over the rolling folds.
            per_fold = []
            for fi, (tr, va) in enumerate(rolling_folds(pool, args.folds)):
                sub = {"train": tr, "val": va, "test": va}   # test unused here
                vals = [run_one(sub, scaler, s, device, args)["_val_mae"]
                        for s in args.seeds]
                per_fold.append(float(np.mean(vals)))
            fold_scores[k] = float(np.mean(per_fold))

            # Final: retrain on the whole pool, score on the untouched test set.
            full = {"train": pool, "val": data["val"], "test": data["test"]}
            finals = [run_one(full, scaler, s, device, args) for s in args.seeds]
            final_scores[k] = float(np.mean([f["overall"]["MAE"] for f in finals]))

            rows.append({"sensor": sensor,
                         "congestion_rate": float(meta["congestion_rate"]),
                         "k": k,
                         "rolling_val_mae": fold_scores[k],
                         "per_fold": ";".join(f"{v:.4f}" for v in per_fold),
                         "test_mae": final_scores[k]})
            print(f"   k={k}: rolling val {fold_scores[k]:.4f}  "
                  f"test {final_scores[k]:.3f}   folds "
                  f"{np.round(per_fold, 3)}")

        kstar = min((k for k in ks if k != 0), key=lambda k: fold_scores[k])
        base, chosen = final_scores[0], final_scores[kstar]
        print(f"   -> k* = {kstar} (chosen on rolling validation), "
              f"test {chosen:.3f} vs baseline {base:.3f}  "
              f"({(base-chosen)/base*100:+.1f}%)   [{time.time()-t0:.0f}s]\n")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / args.out, index=False)
    print(f"saved results/{args.out}")


if __name__ == "__main__":
    main()
