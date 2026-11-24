"""Add the three TrafFormer ideas one at a time and measure each.

Four versions, each including everything before it:

  v0  the original model (model.py), re-run here so every number in the
      table comes from the same code path and the same seeds
  v1  + shortcut: predict the change from the last real target reading
  v2  + time-of-day and day-of-week embeddings
  v3  + spatio-temporal attention: one token per (sensor, step)

Every version is trained for both arms, target only and plus neighbours, at
the same sensors and seeds, with the same early-stopping and selection rules as
train_multi.run_one. The question the table answers is twofold: does each
addition lower error, and does attention that can pick between neighbours
remove the losses at congested sensors.

Rows are written per run and the CSV is saved after every sensor, so a crash
loses at most one sensor.

    python src/ablation.py                               # 6 core sensors, 5 seeds
    python src/ablation.py --sensors 717608 --seeds 1 --epochs 1   # smoke test
    python src/ablation.py --summarize results/ablation.csv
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

from data import Scaler
from metrics import evaluate
from model import masked_mae_loss
from model_v2 import TrafficTransformerV2, time_features
from train import pick_device
from train_multi import ROOT, RESULTS, load_sensor, split_val, tensors

CORE_SENSORS = ["716955", "773012", "717498", "772140", "717465", "717608"]

VERSIONS = {
    "v0": dict(shortcut=False, time_embedding=False, spatial_tokens=False),
    "v1": dict(shortcut=True, time_embedding=False, spatial_tokens=False),
    "v2": dict(shortcut=True, time_embedding=True, spatial_tokens=False),
    "v3": dict(shortcut=True, time_embedding=True, spatial_tokens=True),
}
LABELS = {"v0": "original", "v1": "+ shortcut", "v2": "+ time embedding",
          "v3": "+ spatio-temporal attention"}
ARMS = [("target only", slice(0, 1)), ("plus neighbours", slice(None))]


def predict(model, X, tod, dow, device, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(X[i:i + batch].to(device), tod[i:i + batch].to(device),
                             dow[i:i + batch].to(device)).cpu())
    return torch.cat(out).numpy()


def run_one(data, scaler, seed, device, args, flags) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    stop_on, select_on = split_val(data["val"])
    Xtr, ytr, mtr = tensors(data["train"]);   ttr, dtr = time_features(data["train"])
    Xva, yva, mva = tensors(stop_on);         tva, dva = time_features(stop_on)
    Xsel, ysel, msel = tensors(select_on);    tsel, dsel = time_features(select_on)
    Xte, _, _ = tensors(data["test"]);        tte, dte = time_features(data["test"])

    loader = DataLoader(TensorDataset(Xtr, ytr, mtr, ttr, dtr),
                        batch_size=args.batch_size, shuffle=True)
    model = TrafficTransformerV2(
        n_sensors=Xtr.shape[2] // 2, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, **flags,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.time()
    best, best_state, bad, epochs_run = float("inf"), None, 0, 0
    for _ in range(args.epochs):
        epochs_run += 1
        model.train()
        for xb, yb, mb, tb, db in loader:
            opt.zero_grad()
            pred = model(xb.to(device), tb.to(device), db.to(device))
            masked_mae_loss(pred, yb.to(device), mb.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        val_pred = predict(model, Xva, tva, dva, device)
        val_mae = float(np.abs(val_pred - yva.numpy())[mva.numpy()].mean())
        if val_mae < best - 1e-5:
            best, bad = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    train_s = time.time() - t0

    model.load_state_dict(best_state)
    scores = evaluate(data["test"], predict(model, Xte, tte, dte, device), scaler)
    sel_pred = predict(model, Xsel, tsel, dsel, device)
    scores["_val_mae"] = float(np.abs(sel_pred - ysel.numpy())[msel.numpy()].mean())
    scores["_train_s"] = train_s
    scores["_epochs"] = epochs_run
    scores["_params"] = model.n_parameters()
    return scores


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sensor and version: both arms' MAE, the gain, and its p-value."""
    rows = []
    for (sensor, version), g in df.groupby(["sensor", "version"], sort=False):
        a = g[g.arm == "target only"].sort_values("seed")
        b = g[g.arm == "plus neighbours"].sort_values("seed")
        p = ttest_rel(a.mae, b.mae).pvalue if len(a) > 1 else np.nan
        rows.append({
            "sensor": sensor, "congestion_rate": g.congestion_rate.iloc[0],
            "version": version, "label": LABELS[version],
            "target_only": a.mae.mean(), "plus_neighbours": b.mae.mean(),
            "gain_pct": (a.mae.mean() - b.mae.mean()) / a.mae.mean() * 100, "p": p,
            "target_only_congested": a.mae_congested.mean(),
            "plus_neighbours_congested": b.mae_congested.mean(),
            "params_target": int(a.params.iloc[0]), "params_spatial": int(b.params.iloc[0]),
        })
    return pd.DataFrame(rows)


def print_summary(s: pd.DataFrame) -> None:
    print(f"\n{'sensor':<8}{'cong%':>6}  {'version':<30}{'target only':>12}"
          f"{'+neighbours':>12}{'gain%':>8}{'p':>8}")
    print("-" * 86)
    for sensor, g in s.groupby("sensor", sort=False):
        for _, r in g.iterrows():
            print(f"{sensor:<8}{r.congestion_rate*100:>5.1f}%  {r.label:<30}"
                  f"{r.target_only:>12.3f}{r.plus_neighbours:>12.3f}"
                  f"{r.gain_pct:>+8.1f}{r.p:>8.3f}")
        print()
    piv = s.pivot_table(index="version", values=["target_only", "plus_neighbours"],
                        aggfunc="mean").reindex(list(LABELS))
    print("mean over sensors:")
    for v, r in piv.iterrows():
        print(f"  {LABELS[v]:<30} target only {r.target_only:.3f}   "
              f"plus neighbours {r.plus_neighbours:.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=CORE_SENSORS)
    p.add_argument("--versions", nargs="*", default=list(VERSIONS))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--data-dir", default="multi")
    p.add_argument("--out", default="ablation.csv")
    p.add_argument("--summarize", metavar="CSV",
                   help="print the summary table for an existing results file and exit")
    args = p.parse_args()

    if args.summarize:
        df = pd.read_csv(args.summarize, dtype={"sensor": str})
        s = summarize(df)
        print_summary(s)
        out = Path(args.summarize).with_name(Path(args.summarize).stem + "_summary.csv")
        s.to_csv(out, index=False)
        print(f"\nsaved {out}")
        return

    data_dir = ROOT / "data" / "processed" / args.data_dir
    index = pd.read_csv(data_dir / "index.csv", dtype={"sensor": str})
    index = index[index.sensor.isin(args.sensors)].reset_index(drop=True)
    device = pick_device()
    print(f"device {device} | {len(index)} sensors | versions {args.versions} | "
          f"seeds {args.seeds}\n")

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / args.out
    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        path = data_dir / f"{sensor}.npz"
        print(f"--- sensor {sensor}  ({meta['congestion_rate']*100:.1f}% congested) ---")
        for version in args.versions:
            t0 = time.time()
            means = {}
            for arm, chans in ARMS:
                data = load_sensor(path, chans)
                maes = []
                for seed in args.seeds:
                    r = run_one(data, scaler, seed, device, args, VERSIONS[version])
                    maes.append(r["overall"]["MAE"])
                    rows.append({
                        "sensor": sensor, "congestion_rate": float(meta["congestion_rate"]),
                        "version": version, "arm": arm, "seed": seed,
                        "mae": r["overall"]["MAE"], "rmse": r["overall"]["RMSE"],
                        "mae_congested": r["congested"]["MAE"],
                        "mae_free": r["free_flow"]["MAE"],
                        "mae_15": r["by_horizon"][15]["MAE"],
                        "mae_60": r["by_horizon"][60]["MAE"],
                        "val_mae": r["_val_mae"], "params": r["_params"],
                        "epochs": r["_epochs"], "train_s": r["_train_s"],
                    })
                means[arm] = float(np.mean(maes))
            a, b = means["target only"], means["plus neighbours"]
            print(f"   {LABELS[version]:<30} target only {a:.3f}   "
                  f"plus neighbours {b:.3f}   gain {(a-b)/a*100:+.1f}%   "
                  f"[{time.time()-t0:.0f}s]")
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"   saved results/{args.out}\n")

    df = pd.DataFrame(rows)
    s = summarize(df)
    print_summary(s)
    s.to_csv(out_path.with_name(out_path.stem + "_summary.csv"), index=False)


if __name__ == "__main__":
    main()
