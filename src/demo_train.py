"""Train and save the models used in the live demo (notebooks/Demo.ipynb).

Nothing else in the project keeps trained weights: every experiment trains,
scores and discards. The demo needs models it can load in a second, so this
trains the original transformer (model.py) for both arms at two sensors, one
free-flowing and one congested, with exactly the settings of train_multi.run_one,
and saves each to models/demo/.

    python src/demo_train.py                      # about 2 minutes on a laptop GPU
    python src/demo_train.py --sensors 717608 --epochs 2 --out-dir /tmp/demo   # smoke test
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
from torch.utils.data import DataLoader, TensorDataset

from data import Scaler
from metrics import evaluate
from model import TrafficTransformer, masked_mae_loss
from train import pick_device, predict
from train_multi import MULTI_DIR, ROOT, load_sensor, split_val, tensors

DEMO_SENSORS = ["717608", "717498"]          # free-flowing (7%), congested (26%)
ARMS = {"target_only": slice(0, 1), "plus_neighbours": slice(None)}


def train(data, seed: int, device, epochs: int, patience: int, log=print) -> TrafficTransformer:
    """train_multi.run_one, but returning the model instead of its scores."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    stop_on, _ = split_val(data["val"])
    Xtr, ytr, mtr = tensors(data["train"])
    Xva, yva, mva = tensors(stop_on)
    loader = DataLoader(TensorDataset(Xtr, ytr, mtr), batch_size=256, shuffle=True)
    model = TrafficTransformer(n_channels=Xtr.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best, best_state, bad = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb, mb in loader:
            opt.zero_grad()
            loss = masked_mae_loss(model(xb.to(device)), yb.to(device), mb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        val = float(np.abs(predict(model, Xva, device) - yva.numpy())[mva.numpy()].mean())
        log(f"      epoch {epoch:>2}  train loss {np.mean(losses):.4f}  validation {val:.4f}")
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=DEMO_SENSORS)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--out-dir", default=str(ROOT / "models" / "demo"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str}).set_index("sensor")
    device = pick_device()
    print(f"device {device}\n")

    for sensor in args.sensors:
        meta = index.loc[sensor]
        scaler = Scaler(mean=float(meta["scaler_mean"]), std=float(meta["scaler_std"]))
        for arm, chans in ARMS.items():
            print(f"--- {sensor} {arm} ---")
            data = load_sensor(MULTI_DIR / f"{sensor}.npz", chans)
            t0 = time.time()
            model = train(data, args.seed, device, args.epochs, args.patience,
                          log=lambda s: None)
            Xte, _, _ = tensors(data["test"])
            mae = evaluate(data["test"], predict(model, Xte, device), scaler)["overall"]["MAE"]
            path = out_dir / f"{sensor}_{arm}.pt"
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "n_channels": int(Xte.shape[2]), "sensor": sensor, "arm": arm,
                        "seed": args.seed, "test_mae": mae}, path)
            print(f"   test MAE {mae:.3f} mph   [{time.time()-t0:.0f}s]   saved {path}")


if __name__ == "__main__":
    main()
