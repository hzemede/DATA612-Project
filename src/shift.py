"""Does the value of neighbour information change between periods?

Rolling-origin validation (src/rolling.py) found that at congested sensors every
earlier validation period prefers more neighbours while the test period prefers
fewer. The explanation offered was that the relationship between a congested
sensor and its neighbours shifts over time. This tests that directly, without
the transformer, so the answer does not depend on how any model was trained.

For each sensor and each period (train, val, test, the same 70/15/15 cut as
prepare.py) it reports:

  congested    share of the target's real readings below 45 mph
  corr         mean correlation between the target and its neighbours
  lin gain     how much a ridge regression improves when given the neighbours,
               fit on the first half of that period and scored on the second
               half, so each period is judged on its own data only

If the explanation is right, lin gain at congested sensors should be clearly
lower in test than in train and val, and stay flat at free-flowing sensors.

    python src/shift.py
    python src/shift.py --all --horizon 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from data import INPUT_STEPS
from prepare import TRAIN_FRAC, VAL_FRAC, load_raw
from train_multi import MULTI_DIR, RESULTS

RECHECK = ["716955", "773012", "717498", "772140", "717465", "717608"]


def lagged(values: np.ndarray, valid: np.ndarray, horizon: int):
    """Rows of 12 lags per column, the target `horizon` steps ahead, and a flag
    marking rows where every input and the target are real readings."""
    n = len(values) - INPUT_STEPS - horizon + 1
    X = np.stack([values[i:i + INPUT_STEPS].ravel() for i in range(n)])
    ok = np.stack([valid[i:i + INPUT_STEPS].all() for i in range(n)])
    t = INPUT_STEPS - 1 + horizon
    y = values[t:t + n, 0]
    ok &= valid[t:t + n, 0]
    return X, y, ok


def ridge_mae(Xtr, ytr, Xte, yte, alpha: float = 1.0) -> float:
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    A = np.hstack([A, np.ones((len(A), 1))])
    B = np.hstack([B, np.ones((len(B), 1))])
    reg = alpha * np.eye(A.shape[1])
    reg[-1, -1] = 0
    w = np.linalg.solve(A.T @ A + reg, A.T @ ytr)
    return float(np.abs(B @ w - yte).mean())


def period_stats(part: pd.DataFrame, target: str, nbrs: list[str], horizon: int) -> dict:
    cols = [target] + nbrs
    vals = part[cols].to_numpy(dtype=float)
    valid = np.isfinite(vals) & (vals > 0)

    real = vals[valid[:, 0], 0]
    congested = float((real < 45).mean())

    corrs = []
    for j in range(1, len(cols)):
        both = valid[:, 0] & valid[:, j]
        if both.sum() > 100:
            corrs.append(np.corrcoef(vals[both, 0], vals[both, j])[0, 1])
    corr = float(np.mean(corrs)) if corrs else float("nan")

    X, y, ok = lagged(vals, valid, horizon)
    X, y = X[ok], y[ok]
    half = len(y) // 2
    own_cols = np.arange(X.shape[1]) % len(cols) == 0    # ravel order is (time, col)
    mae_own = ridge_mae(X[:half][:, own_cols], y[:half], X[half:][:, own_cols], y[half:])
    mae_all = ridge_mae(X[:half], y[:half], X[half:], y[half:])
    return {"congested": congested, "corr": corr,
            "mae_own": mae_own, "mae_nbrs": mae_all,
            "lin_gain_pct": (mae_own - mae_all) / mae_own * 100,
            "n_rows": int(len(y))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sensors", nargs="*", default=None)
    p.add_argument("--all", action="store_true", help="all 20 sweep sensors")
    p.add_argument("--horizon", type=int, default=12, help="steps ahead, 12 = 60 min")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", default="shift.csv")
    args = p.parse_args()

    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str})
    if not args.all:
        wanted = args.sensors or RECHECK
        index = index[index.sensor.isin(wanted)]

    df, _, _ = load_raw()
    n = len(df)
    tr_end, va_end = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
    periods = {"train": df.iloc[:tr_end], "val": df.iloc[tr_end:va_end],
               "test": df.iloc[va_end:]}
    for name, part in periods.items():
        print(f"{name:5}  {part.index[0]:%Y-%m-%d} to {part.index[-1]:%Y-%m-%d}")
    print(f"\nhorizon {args.horizon} steps ({args.horizon * 5} min), k={args.k}\n")

    print(f"{'sensor':8}{'cong':>6} | {'congested %':^20} | {'corr':^20} | "
          f"{'lin gain %':^23}")
    print(f"{'':14} | {'train':>6}{'val':>7}{'test':>7} | {'train':>6}{'val':>7}{'test':>7}"
          f" | {'train':>7}{'val':>8}{'test':>8}")
    print("-" * 96)

    rows = []
    for _, meta in index.iterrows():
        sensor = meta["sensor"]
        nbrs = str(meta["neighbors"]).split(",")[: args.k]
        stats = {name: period_stats(part, sensor, nbrs, args.horizon)
                 for name, part in periods.items()}
        for name, st in stats.items():
            rows.append({"sensor": sensor, "congestion_rate": float(meta["congestion_rate"]),
                         "period": name, "horizon": args.horizon, **st})
        c = [stats[k]["congested"] * 100 for k in periods]
        r = [stats[k]["corr"] for k in periods]
        g = [stats[k]["lin_gain_pct"] for k in periods]
        print(f"{sensor:8}{meta['congestion_rate']*100:5.1f}% | "
              f"{c[0]:6.1f}{c[1]:7.1f}{c[2]:7.1f} | {r[0]:6.2f}{r[1]:7.2f}{r[2]:7.2f} | "
              f"{g[0]:+7.1f}{g[1]:+8.1f}{g[2]:+8.1f}")

    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / args.out, index=False)
    print(f"\nsaved results/{args.out}")


if __name__ == "__main__":
    main()
