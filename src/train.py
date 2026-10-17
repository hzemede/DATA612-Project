"""Train the transformer on one dataset and score it with the masked metrics.

    python src/train.py --dataset temporal --seeds 1 2 3
    python src/train.py --dataset spatial  --seeds 1 2 3

Both arms use identical settings. The only difference is how many channels come
in, which is the whole point of the experiment.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import drop_empty_targets, load_dataset, load_scaler
from metrics import comparison_table, evaluate, format_report
from model import TrafficTransformer, masked_mae_loss

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def pick_device() -> torch.device:
    if torch.cuda.is_available():          # Zaratan
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple silicon
        return torch.device("mps")
    return torch.device("cpu")


def to_tensors(split, use_mask_channel: bool):
    """Build the model input.

    When use_mask_channel is on we append, for every input channel, a 0/1 flag
    saying whether that reading was real. Without it the model silently reads a
    dead sensor as genuine stopped traffic, because the outage is stored as
    0 mph and standardizes to a plausible-looking number.
    """
    X = torch.from_numpy(split.X).float()
    if use_mask_channel:
        X = torch.cat([X, torch.from_numpy(split.X_mask).float()], dim=2)
    return (X,
            torch.from_numpy(split.y).float(),
            torch.from_numpy(split.y_mask).bool())


@torch.no_grad()
def predict(model, X, device, batch_size=512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(X[i:i + batch_size].to(device)).cpu().numpy())
    return np.concatenate(out)


def train_once(dataset: str, seed: int, device, args) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = load_dataset(dataset)
    train = drop_empty_targets(data["train"])
    val = drop_empty_targets(data["val"])
    test = drop_empty_targets(data["test"])

    Xtr, ytr, mtr = to_tensors(train, args.mask_channel)
    Xva, yva, mva = to_tensors(val, args.mask_channel)
    Xte, _, _ = to_tensors(test, args.mask_channel)

    loader = DataLoader(TensorDataset(Xtr, ytr, mtr), batch_size=args.batch_size,
                        shuffle=True, drop_last=False)

    model = TrafficTransformer(n_channels=Xtr.shape[2], d_model=args.d_model,
                               n_heads=args.n_heads, n_layers=args.n_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            opt.zero_grad()
            loss = masked_mae_loss(model(xb), yb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        # Validation, scored the same masked way as the final test metric.
        val_pred = predict(model, Xva, device)
        val_mae = float(np.abs(val_pred - yva.numpy())[mva.numpy()].mean())
        sched.step(val_mae)

        if val_mae < best_val - 1e-5:
            best_val, bad_epochs = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    model.load_state_dict(best_state)
    scaler = load_scaler()
    scores = evaluate(test, predict(model, Xte, device), scaler)
    scores["_val_mae_standardized"] = best_val
    scores["_epochs_run"] = epoch
    scores["_n_params"] = model.n_parameters()
    return predict(model, Xte, device), scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["temporal", "spatial"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--mask-channel", action="store_true", default=True)
    p.add_argument("--no-mask-channel", dest="mask_channel", action="store_false")
    args = p.parse_args()

    device = pick_device()
    print(f"device: {device}  |  dataset: {args.dataset}  |  "
          f"mask channel: {args.mask_channel}  |  seeds: {args.seeds}\n")

    all_scores, maes = [], []
    for seed in args.seeds:
        t0 = time.time()
        _, scores = train_once(args.dataset, seed, device, args)
        all_scores.append(scores)
        maes.append(scores["overall"]["MAE"])
        print(f"  seed {seed}: test MAE {scores['overall']['MAE']:.3f} mph  "
              f"RMSE {scores['overall']['RMSE']:.3f}  "
              f"({scores['_epochs_run']} epochs, {time.time()-t0:.0f}s, "
              f"{scores['_n_params']:,} params)")

    maes = np.array(maes)
    print(f"\n{args.dataset}: mean test MAE {maes.mean():.3f} mph "
          f"(std {maes.std():.3f}, n={len(maes)} seeds)\n")
    print(format_report(f"{args.dataset} transformer (seed {args.seeds[0]})", all_scores[0]))

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.dataset}_scores.json"
    out.write_text(json.dumps(
        {"dataset": args.dataset, "seeds": args.seeds, "args": vars(args),
         "mae_per_seed": maes.tolist(), "scores": all_scores}, indent=1, default=str))
    print(f"\nsaved {out.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
