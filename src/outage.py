"""Neighbour outages: why neighbours lose at congested sensors, and a fix.

METR-LA records a dead sensor as 0 mph. The inputs carry a flag that says
which readings are real, so the model can in principle ignore a dead
neighbour. But in the training period outages are almost always network-wide
(the target goes down with its neighbours), while in the test period several
congested sensors have neighbours that are offline on their own for 10 to 40%
of the time. The spatial model never learned what to do in that case.

This script measures that directly and tests a fix:

  1. For each sensor, the share of windows in which at least one neighbour is
     offline while the target is working, in train and in test.
  2. Test error of both arms split by whether every neighbour was working
     during the input hour.
  3. A third arm, "neighbour dropout": the spatial model trained with each
     neighbour switched off (speed set to its 0 mph value, flag set to
     missing) for a whole window with probability --dropout. Nothing else
     changes; validation and test are not touched. The rate is fixed in
     advance, not tuned on test.

    python src/outage.py                          # 6 sensors x 3 arms x 5 seeds
    python src/outage.py --sensors 717608 --seeds 1 --epochs 2 --out /tmp/o.csv
    python src/outage.py --summarize              # table from results/outage.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from torch.utils.data import DataLoader, TensorDataset

from data import Scaler, Split
from metrics import CONGESTION_MPH
from model import TrafficTransformer, masked_mae_loss
from train import pick_device, predict
from train_multi import MULTI_DIR, RESULTS, load_sensor, split_val, tensors

SENSORS = ["716955", "773012", "717498", "772140", "717465", "717608"]
ARMS = {"target_only": slice(0, 1), "plus_neighbours": slice(None),
        "neighbour_dropout": slice(None)}


def outage_windows(split: Split) -> np.ndarray:
    """Windows where some neighbour is offline at some input step."""
    return ~split.X_mask[:, :, 1:].all(axis=(1, 2))


def lone_outage_share(split: Split) -> float:
    """Share of windows with a neighbour offline while the target is working."""
    target_ok = split.X_mask[:, :, 0].all(axis=1)
    return float((outage_windows(split) & target_ok).mean())


def dead_values(train: Split) -> torch.Tensor:
    """Each column's standardized value of 0 mph, i.e. what a dead sensor looks like."""
    vals = []
    for c in range(train.X.shape[2]):
        v = train.X[:, :, c][~train.X_mask[:, :, c]]
        vals.append(float(np.median(v)) if v.size else float(train.X[:, :, c].min()))
    return torch.tensor(vals, dtype=torch.float32)


def switch_off(xb: torch.Tensor, dead: torch.Tensor, p: float) -> torch.Tensor:
    """Turn each neighbour off for the whole window with probability p.

    xb is (batch, 12, 2C): C speed channels then C real-or-missing flags.
    The target (channel 0) is never switched off.
    """
    C = dead.numel()
    off = torch.rand(xb.shape[0], C, device=xb.device) < p
    off[:, 0] = False
    off = off[:, None, :]                                 # (batch, 1, C)
    xb = xb.clone()
    xb[:, :, :C] = torch.where(off, dead.to(xb.device), xb[:, :, :C])
    xb[:, :, C:] = torch.where(off, torch.zeros_like(xb[:, :, C:]), xb[:, :, C:])
    return xb


def train(data: dict[str, Split], seed: int, device, epochs: int, patience: int,
          dropout: float = 0.0) -> TrafficTransformer:
    """train_multi.run_one with optional neighbour dropout on training batches."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    stop_on, _ = split_val(data["val"])
    Xtr, ytr, mtr = tensors(data["train"])
    Xva, yva, mva = tensors(stop_on)
    dead = dead_values(data["train"])
    loader = DataLoader(TensorDataset(Xtr, ytr, mtr), batch_size=256, shuffle=True)
    model = TrafficTransformer(n_channels=Xtr.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb, mb in loader:
            xb = xb.to(device)
            if dropout > 0:
                xb = switch_off(xb, dead, dropout)
            opt.zero_grad()
            masked_mae_loss(model(xb), yb.to(device), mb.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        val = float(np.abs(predict(model, Xva, device) - yva.numpy())[mva.numpy()].mean())
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def mae(err: np.ndarray, sel: np.ndarray) -> float:
    e = err[sel]
    return float(np.nanmean(e)) if np.isfinite(e).any() else np.nan


def run(args) -> None:
    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str}).set_index("sensor")
    device = pick_device()
    print(f"device {device} | sensors {args.sensors} | seeds {args.seeds} | "
          f"dropout {args.dropout}\n")
    rows = []
    for sensor in args.sensors:
        meta = index.loc[sensor]
        scaler = Scaler(float(meta["scaler_mean"]), float(meta["scaler_std"]))
        full = load_sensor(MULTI_DIR / f"{sensor}.npz", slice(None))
        test = full["test"]
        truth = scaler.to_mph(test.y)
        out = outage_windows(test)
        congested = test.y_mask & (truth < CONGESTION_MPH)
        info = {"sensor": sensor, "congestion_rate": float(meta["congestion_rate"]),
                "lone_outage_train": lone_outage_share(full["train"]),
                "lone_outage_test": lone_outage_share(test),
                "outage_windows_test": float(out.mean())}
        print(f"--- {sensor}  neighbour offline, target working: "
              f"train {info['lone_outage_train']*100:.1f}%  "
              f"test {info['lone_outage_test']*100:.1f}%")
        for arm, chans in ARMS.items():
            data = load_sensor(MULTI_DIR / f"{sensor}.npz", chans)
            X, _, _ = tensors(data["test"])
            p = args.dropout if arm == "neighbour_dropout" else 0.0
            for seed in args.seeds:
                t0 = time.time()
                model = train(data, seed, device, args.epochs, args.patience, p)
                err = np.abs(scaler.to_mph(predict(model, X, device)) - truth)
                err[~test.y_mask] = np.nan
                row = {**info, "arm": arm, "seed": seed,
                       "mae": mae(err, slice(None)),
                       "mae_all_working": mae(err, ~out),
                       "mae_neighbour_off": mae(err, out),
                       "mae_congested": float(np.abs(err)[congested].mean()),
                       "seconds": time.time() - t0}
                rows.append(row)
                print(f"   {arm:<18} seed {seed}  MAE {row['mae']:.3f}  "
                      f"all working {row['mae_all_working']:.3f}  "
                      f"neighbour off {row['mae_neighbour_off']:.3f}  "
                      f"[{row['seconds']:.0f}s]", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)      # save as we go
    print(f"\nsaved {args.out}")
    summarize(Path(args.out))


def summarize(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"sensor": str})
    cols = ["mae", "mae_all_working", "mae_neighbour_off", "mae_congested"]
    out = []
    for sensor, g in df.groupby("sensor", sort=False):
        piv = {arm: g[g.arm == arm].sort_values("seed") for arm in ARMS}
        base = piv["target_only"]
        r = {"sensor": sensor, "congested": g.congestion_rate.iloc[0],
             "lone_off_train": g.lone_outage_train.iloc[0],
             "lone_off_test": g.lone_outage_test.iloc[0],
             "off_windows_test": g.outage_windows_test.iloc[0]}
        for arm in ("plus_neighbours", "neighbour_dropout"):
            short = "nb" if arm == "plus_neighbours" else "drop"
            for c in cols:
                a, b = base[c].mean(), piv[arm][c].mean()
                r[f"{short}_{c}_gain%"] = (a - b) / a * 100
            if len(base) > 1:
                r[f"{short}_p"] = ttest_rel(base["mae"].values, piv[arm]["mae"].values).pvalue
        a, b = piv["plus_neighbours"]["mae"].values, piv["neighbour_dropout"]["mae"].values
        r["drop_vs_nb_p"] = ttest_rel(a, b).pvalue if len(a) > 1 else np.nan
        out.append(r)
    s = pd.DataFrame(out).set_index("sensor")
    pd.set_option("display.width", 200)
    print("\nGain over target-only (%), positive = neighbours help\n")
    show = s[["congested", "lone_off_train", "lone_off_test",
              "nb_mae_gain%", "nb_mae_all_working_gain%", "nb_mae_neighbour_off_gain%",
              "drop_mae_gain%", "drop_mae_all_working_gain%", "drop_mae_neighbour_off_gain%",
              "drop_mae_congested_gain%", "nb_mae_congested_gain%"]
             + [c for c in ("nb_p", "drop_p", "drop_vs_nb_p") if c in s]]
    print(show.round(3).to_string())
    s.to_csv(path.with_name(path.stem + "_summary.csv"))
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=SENSORS)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1,
                   help="chance each neighbour is switched off for a training window")
    p.add_argument("--out", default=str(RESULTS / "outage.csv"))
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize(Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
