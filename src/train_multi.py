"""Run the baseline-vs-spatial comparison across many target sensors.

The single-sensor result shows neighbours helping at one location. That could
be a property of that road rather than a general finding, so this repeats the
identical experiment at every sensor in data/processed/multi/ and reports how
often the spatial model wins.

It also asks a question the single-sensor run cannot: does the benefit of
neighbours grow with how congested a sensor actually is? If the mechanism is
congestion propagating from nearby roads, it should.

    python src/prepare.py --all-sensors --stratified 20 \
        --min-congestion 0.02 --max-congestion 0.80 --k 5
    python src/train_multi.py --seeds 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import Scaler, Split, drop_empty_targets
from metrics import evaluate
from model import TrafficTransformer, masked_mae_loss
from train import pick_device, predict

ROOT = Path(__file__).resolve().parent.parent
MULTI_DIR = ROOT / "data" / "processed" / "multi"
RESULTS = ROOT / "results"


def load_sensor(path: Path, channels: slice) -> dict[str, Split]:
    """Load one sensor's windows, keeping only the channels this arm may see.

    Both arms come from the same file, so the two are guaranteed to be the same
    windows with the same targets. channels=slice(0,1) is the target sensor
    alone; slice(None) adds its five neighbours.
    """
    f = np.load(path, allow_pickle=False)
    out = {}
    for name in ("train", "val", "test"):
        out[name] = drop_empty_targets(Split(
            X=f[f"X_{name}"][:, :, channels],
            y=f[f"y_{name}"],
            X_mask=f[f"X_mask_{name}"][:, :, channels],
            y_mask=f[f"y_mask_{name}"],
            x_ts=f[f"{name}_x_ts"],
            y_ts=f[f"{name}_y_ts"],
        ))
    return out


def tensors(split: Split):
    X = torch.from_numpy(np.concatenate(
        [split.X, split.X_mask.astype(np.float32)], axis=2)).float()
    return X, torch.from_numpy(split.y).float(), torch.from_numpy(split.y_mask).bool()


def split_val(val: Split) -> tuple[Split, Split]:
    """Cut the validation set in two, chronologically.

    The first half stops training, the second half chooses between models. Used
    for both at once, a validation score is the minimum taken over every epoch,
    so it is biased low, and more so for a wider model that has more chances to
    find a lucky epoch. That is what made validation prefer k=5 at sensors
    where k=5 is the worst choice on test.
    """
    cut = len(val) // 2
    halves = []
    for sl in (slice(None, cut), slice(cut, None)):
        halves.append(Split(X=val.X[sl], y=val.y[sl], X_mask=val.X_mask[sl],
                            y_mask=val.y_mask[sl], x_ts=val.x_ts[sl], y_ts=val.y_ts[sl]))
    return halves[0], halves[1]


def run_one(data: dict[str, Split], scaler: Scaler, seed: int, device, args) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    stop_on, select_on = split_val(data["val"])
    Xtr, ytr, mtr = tensors(data["train"])
    Xva, yva, mva = tensors(stop_on)
    Xsel, ysel, msel = tensors(select_on)
    Xte, _, _ = tensors(data["test"])

    loader = DataLoader(TensorDataset(Xtr, ytr, mtr), batch_size=args.batch_size,
                        shuffle=True)
    # getattr so callers that do not sweep architecture keep the old defaults.
    model = TrafficTransformer(
        n_channels=Xtr.shape[2],
        d_model=getattr(args, "d_model", 64),
        n_heads=getattr(args, "n_heads", 4),
        n_layers=getattr(args, "n_layers", 2),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t_train = time.time()
    epochs_run = 0
    best, best_state, bad = float("inf"), None, 0
    for _ in range(args.epochs):
        epochs_run += 1
        model.train()
        for xb, yb, mb in loader:
            opt.zero_grad()
            masked_mae_loss(model(xb.to(device)), yb.to(device), mb.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        val_mae = float(np.abs(predict(model, Xva, device) - yva.numpy())[mva.numpy()].mean())
        if val_mae < best - 1e-5:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    train_seconds = time.time() - t_train

    model.load_state_dict(best_state)

    # Inference timing, measured after a warm-up pass so the first-call
    # compilation and memory allocation are not counted as model cost.
    predict(model, Xte[:256], device)
    t_pred = time.time()
    test_pred = predict(model, Xte, device)
    predict_seconds = time.time() - t_pred

    scores = evaluate(data["test"], test_pred, scaler)
    scores["_train_seconds"] = float(train_seconds)
    scores["_epochs_run"] = int(epochs_run)
    scores["_predict_seconds"] = float(predict_seconds)
    scores["_predict_ms_per_window"] = float(predict_seconds / len(Xte) * 1000)
    scores["_n_params"] = int(model.n_parameters())
    # Selection score, measured on the half of validation that early stopping
    # never saw, at the single chosen checkpoint. Not a minimum over epochs, so
    # it does not flatter wider models.
    sel_pred = predict(model, Xsel, device)
    scores["_val_mae"] = float(np.abs(sel_pred - ysel.numpy())[msel.numpy()].mean())
    scores["_stop_mae"] = best          # kept for comparison with the old protocol
    return scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sensors", nargs="*", default=None,
                   help="restrict to these sensors, for a focused re-check")
    p.add_argument("--out", default="multi_sensor.csv")
    p.add_argument("--data-dir", default="multi",
                   help="folder under data/processed/ written by prepare.py --out, "
                        "e.g. multi_col for column-direction neighbours")
    args = p.parse_args()

    data_dir = ROOT / "data" / "processed" / args.data_dir
    index = pd.read_csv(data_dir / "index.csv", dtype={"sensor": str})
    if args.sensors:
        index = index[index.sensor.isin(args.sensors)].reset_index(drop=True)
    device = pick_device()
    print(f"device {device} | {len(index)} sensors | seeds {args.seeds} | "
          f"data {args.data_dir}\n")
    print(f"{'sensor':<10}{'cong%':>7}{'target only':>13}{'+neighbours':>13}"
          f"{'gain':>8}{'gain%':>8}{'cong gain%':>12}")
    print("-" * 71)

    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        path = data_dir / f"{sensor}.npz"
        t0 = time.time()

        arm_scores = {}
        for arm, chans in [("temporal", slice(0, 1)), ("spatial", slice(None))]:
            data = load_sensor(path, chans)
            per_seed = [run_one(data, scaler, s, device, args) for s in args.seeds]
            arm_scores[arm] = {
                "mae": float(np.mean([r["overall"]["MAE"] for r in per_seed])),
                "mae_congested": float(np.mean([r["congested"]["MAE"] for r in per_seed])),
                "mae_free": float(np.mean([r["free_flow"]["MAE"] for r in per_seed])),
                "mae_60": float(np.mean([r["by_horizon"][60]["MAE"] for r in per_seed])),
                "per_seed": [r["overall"]["MAE"] for r in per_seed],
            }

        t_, s_ = arm_scores["temporal"], arm_scores["spatial"]
        gain = t_["mae"] - s_["mae"]
        cong_gain = ((t_["mae_congested"] - s_["mae_congested"]) / t_["mae_congested"] * 100
                     if np.isfinite(t_["mae_congested"]) and t_["mae_congested"] > 0 else np.nan)
        rows.append({"sensor": sensor, "congestion_rate": float(meta["congestion_rate"]),
                     "temporal_per_seed": ";".join(f"{v:.4f}" for v in t_["per_seed"]),
                     "spatial_per_seed": ";".join(f"{v:.4f}" for v in s_["per_seed"]),
                     "temporal_mae": t_["mae"], "spatial_mae": s_["mae"],
                     "gain": gain, "gain_pct": gain / t_["mae"] * 100,
                     "temporal_mae_congested": t_["mae_congested"],
                     "spatial_mae_congested": s_["mae_congested"],
                     "cong_gain_pct": cong_gain,
                     "temporal_mae_60": t_["mae_60"], "spatial_mae_60": s_["mae_60"]})
        print(f"{sensor:<10}{meta['congestion_rate']*100:>6.1f}%{t_['mae']:>13.3f}"
              f"{s_['mae']:>13.3f}{gain:>8.3f}{gain/t_['mae']*100:>7.1f}%"
              f"{cong_gain:>11.1f}%   ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / args.out, index=False)
    print(f"\nsaved results/{args.out}")


if __name__ == "__main__":
    main()
