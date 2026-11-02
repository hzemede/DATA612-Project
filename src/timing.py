"""Running time, reported alongside accuracy.

The proposal lists running time as an evaluation metric next to MAE and RMSE,
so it is measured here rather than estimated. Two numbers matter and they are
not interchangeable:

  training time   a one-off cost, paid once per model
  inference time  paid on every forecast a deployed system makes

A model that is slightly more accurate but far slower to answer may still be
the wrong choice for a system that has to produce a forecast every five
minutes for hundreds of sensors, so both are reported.

Inference is timed after a warm-up pass, so first-call compilation and memory
allocation are not charged to the model.

    python src/timing.py --sensors 717608 717465 772140 --seeds 1 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from data import Scaler
from train import pick_device
from train_multi import MULTI_DIR, RESULTS, load_sensor, run_one


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=["717608"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="timing.csv")
    args = p.parse_args()

    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str})
    index = index[index.sensor.isin(args.sensors)].reset_index(drop=True)

    device = pick_device()
    print(f"device {device} | {len(index)} sensors | seeds {args.seeds}\n")

    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        path = MULTI_DIR / f"{sensor}.npz"

        for arm, chans in [("target only", slice(0, 1)), ("plus 5 neighbours", slice(None))]:
            data = load_sensor(path, chans)
            runs = [run_one(data, scaler, s, device, args) for s in args.seeds]
            rows.append({
                "sensor": sensor,
                "model": arm,
                "params": runs[0]["_n_params"],
                "mae": float(np.mean([r["overall"]["MAE"] for r in runs])),
                "train_s": float(np.mean([r["_train_seconds"] for r in runs])),
                "epochs": float(np.mean([r["_epochs_run"] for r in runs])),
                "s_per_epoch": float(np.mean([r["_train_seconds"] / r["_epochs_run"]
                                              for r in runs])),
                "predict_s": float(np.mean([r["_predict_seconds"] for r in runs])),
                "ms_per_window": float(np.mean([r["_predict_ms_per_window"] for r in runs])),
            })

    df = pd.DataFrame(rows)
    print(f"{'sensor':<9}{'model':<20}{'params':>9}{'MAE':>7}{'train s':>9}"
          f"{'epochs':>8}{'s/epoch':>9}{'predict s':>11}{'ms/window':>11}")
    print("-" * 93)
    for _, r in df.iterrows():
        print(f"{r.sensor:<9}{r.model:<20}{r.params:>9,}{r.mae:>7.3f}{r.train_s:>9.1f}"
              f"{r.epochs:>8.1f}{r.s_per_epoch:>9.2f}{r.predict_s:>11.3f}{r.ms_per_window:>11.4f}")

    print("\nAVERAGED OVER SENSORS")
    g = df.groupby("model")[["train_s", "s_per_epoch", "predict_s", "ms_per_window"]].mean()
    print(g.round(4).to_string())
    base, spa = g.loc["target only"], g.loc["plus 5 neighbours"]
    print(f"\n  training is {spa.train_s / base.train_s:.2f}x  and inference "
          f"{spa.predict_s / base.predict_s:.2f}x the baseline's cost")
    print(f"  a forecast costs {spa.ms_per_window:.4f} ms per window with neighbours, "
          f"{base.ms_per_window:.4f} ms without")

    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / args.out, index=False)
    print(f"\nsaved results/{args.out}")


if __name__ == "__main__":
    main()
