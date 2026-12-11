"""Build model-ready windows for any target sensor, straight from the raw file.

The EDA notebook builds windows for one hard-coded target sensor. Every
multi-sensor experiment needs the same thing for an arbitrary sensor, so this
module generalises that pipeline into something callable.

It reproduces the notebook exactly. Run with --verify to prove it: the arrays it
produces for sensor 773869 with k=5 are compared against the committed .npz
files, and every one must match.

    python src/prepare.py --verify
    python src/prepare.py --sensors 773869 767541 717447 --k 5
    python src/prepare.py --all-sensors --k 5 --min-congestion 0.05

Needs data/raw/METR-LA.h5, which is committed with the repository (originally
from https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import INPUT_STEPS, OUTPUT_STEPS

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

TRAIN_FRAC, VAL_FRAC = 0.70, 0.85     # val ends at 85%, test is the remainder
WINDOW = INPUT_STEPS + OUTPUT_STEPS   # 24 steps consumed per window


def load_raw() -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Load the speed table and the adjacency matrix, with columns aligned."""
    h5 = RAW_DIR / "METR-LA.h5"
    if not h5.exists():
        sys.exit(f"Missing {h5}.\nIt is committed with the repository; restore it "
                 f"with `git checkout -- data/raw/METR-LA.h5`, or download it from "
                 f"https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset "
                 f"and place it in {RAW_DIR}/.")

    # Read with h5py rather than PyTables. The file is a pandas HDF5 table, so
    # the arrays sit at known paths and h5py gets them directly. PyTables needs
    # the HDF5 C libraries compiled locally, which is an easy thing to get stuck
    # on; h5py ships wheels and is already present as a TensorFlow dependency.
    import h5py
    with h5py.File(h5, "r") as f:
        speeds = f["df"]["block0_values"][:]
        sensors = f["df"]["axis0"][:]
        timestamps = f["df"]["axis1"][:]

    sensor_ids = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in sensors]
    df = pd.DataFrame(speeds, index=pd.to_datetime(timestamps, unit="ns"),
                      columns=sensor_ids)
    df.index.name = "timestamp"

    with open(RAW_DIR / "adj_METR-LA.pkl", "rb") as f:
        adj_ids, _, adj_mx = pickle.load(f, encoding="latin1")
    adj_ids = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in adj_ids]
    adj_mx = np.asarray(adj_mx, dtype=float)

    assert set(df.columns) == set(adj_ids), "sensor sets differ between the two files"
    df = df[adj_ids]                                 # same order as the notebook
    return df, adj_ids, adj_mx


def get_neighbors(sensor_id: str, sensor_ids: list[str], adj_mx: np.ndarray,
                  k: int = 5, direction: str = "row") -> list[str]:
    """The k most strongly connected sensors, by adjacency weight.

    The METR-LA adjacency is DIRECTED, so row and column give different answers.
    "row" reproduces the notebook. "column" is the opposite direction, which is
    worth testing because congestion propagates upstream, meaning the sensors
    that predict our future sit downstream of us.
    """
    idx = sensor_ids.index(str(sensor_id))
    weights = (adj_mx[idx] if direction == "row" else adj_mx[:, idx]).astype(float).copy()
    weights[idx] = 0
    valid = np.where(np.isfinite(weights) & (weights > 0))[0]
    ranked = valid[np.argsort(weights[valid])[::-1]]
    return [sensor_ids[i] for i in ranked[:k]]


def _windows(values: np.ndarray, target_col: int) -> tuple[np.ndarray, np.ndarray]:
    """Slide the 12-in / 12-out window, exactly as the notebook does."""
    n = len(values) - WINDOW + 1
    X = np.stack([values[i:i + INPUT_STEPS] for i in range(n)])
    y = np.stack([values[i + INPUT_STEPS:i + WINDOW, target_col] for i in range(n)])
    return X.astype(np.float32), y.astype(np.float32)


def build(df: pd.DataFrame, target: str, neighbors: list[str]) -> dict:
    """Split, standardize on train only, window, and mask. Returns saveable arrays."""
    n = len(df)
    train_end, val_end = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
    parts = {"train": df.iloc[:train_end],
             "val": df.iloc[train_end:val_end],
             "test": df.iloc[val_end:]}

    # Fit the scaler on training rows only, so no test information leaks in.
    scaler = StandardScaler().fit(parts["train"])
    scaled = {k: pd.DataFrame(scaler.transform(v), index=v.index, columns=v.columns)
              for k, v in parts.items()}

    # A reading is real when it is present and above zero. METR-LA records a
    # dead sensor as 0 mph rather than as missing.
    valid = {k: (v.notna() & (v > 0)) for k, v in parts.items()}

    columns = [target] + list(neighbors)
    out: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        Xs, ys = _windows(scaled[split][columns].to_numpy(), target_col=0)
        Xm, ym = _windows(valid[split][columns].to_numpy().astype(np.float32), target_col=0)
        out[f"X_{split}"], out[f"y_{split}"] = Xs, ys
        out[f"X_mask_{split}"] = Xm.astype(bool)
        out[f"y_mask_{split}"] = ym.astype(bool)
        idx = scaled[split].index
        out[f"{split}_x_ts"] = idx[: len(idx) - WINDOW + 1].to_numpy()
        out[f"{split}_y_ts"] = idx[INPUT_STEPS: len(idx) - OUTPUT_STEPS + 1].to_numpy()

    col = df.columns.get_loc(target)
    out["_scaler_mean"] = np.float64(scaler.mean_[col])
    out["_scaler_std"] = np.float64(scaler.scale_[col])
    return out


def congestion_rate(df: pd.DataFrame, sensor: str, threshold: float = 45.0) -> float:
    """Share of real readings below the congestion line. Used to pick sensors."""
    s = df[sensor]
    real = s[(s.notna()) & (s > 0)]
    return float((real < threshold).mean()) if len(real) else 0.0


def save(arrays: dict, path: Path) -> None:
    payload = {k: v for k, v in arrays.items() if not k.startswith("_")}
    np.savez_compressed(path, **payload)


def verify(df, sensor_ids, adj_mx) -> int:
    """Reproduce the committed files and check every array matches."""
    print("Rebuilding sensor 773869 with k=5 and comparing to the committed files.\n")
    neighbors = get_neighbors("773869", sensor_ids, adj_mx, k=5)
    print(f"  neighbours: {neighbors}")
    built = build(df, "773869", neighbors)

    failures = 0
    for kind, cols in [("temporal", 1), ("spatial", 6)]:
        ref = np.load(OUT_DIR / f"{kind}_data.npz")
        for key in ref.files:
            mine = built[key]
            if key.startswith("X_") and cols == 1:
                mine = mine[:, :, :1]
                if key.startswith("X_mask"):
                    mine = mine[:, :, 0]          # temporal mask is stored 2-D
            same = np.array_equal(mine, ref[key]) if ref[key].dtype.kind in "bM" \
                else np.allclose(mine, ref[key], atol=1e-5)
            if not same:
                print(f"  MISMATCH {kind}/{key}")
                failures += 1
    sc = np.load(OUT_DIR / "target_scaler.npz")
    for name, mine in [("mean", built["_scaler_mean"]), ("std", built["_scaler_std"])]:
        if not np.isclose(mine, sc[name]):
            print(f"  MISMATCH scaler/{name}: {mine} vs {sc[name]}")
            failures += 1

    print(f"\n{'ALL ARRAYS MATCH' if failures == 0 else f'{failures} MISMATCHES'}")
    return failures


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true",
                   help="rebuild sensor 773869 and compare against the committed files")
    p.add_argument("--sensors", nargs="*", default=None)
    p.add_argument("--all-sensors", action="store_true")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--direction", choices=["row", "column"], default="row")
    p.add_argument("--min-congestion", type=float, default=0.0,
                   help="only keep sensors congested at least this often, e.g. 0.05")
    p.add_argument("--max-congestion", type=float, default=1.0,
                   help="drop degenerate sensors, e.g. 0.80. Two METR-LA sensors sit "
                        "near 99%% congested, which is a stuck reading rather than a road")
    p.add_argument("--stratified", type=int, default=None,
                   help="sample this many sensors spread evenly across the congestion "
                        "range, rather than taking the most congested ones")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default="multi")
    args = p.parse_args()

    df, sensor_ids, adj_mx = load_raw()
    print(f"raw speeds {df.shape}, {len(sensor_ids)} sensors, "
          f"{df.index[0]} to {df.index[-1]}\n")

    if args.verify:
        sys.exit(verify(df, sensor_ids, adj_mx))

    if args.all_sensors:
        rates = {s: congestion_rate(df, s) for s in sensor_ids}
        eligible = [(s, r) for s, r in rates.items()
                    if args.min_congestion <= r <= args.max_congestion]
        eligible.sort(key=lambda kv: -kv[1])
        print(f"{len(eligible)} of {len(sensor_ids)} sensors fall between "
              f"{args.min_congestion*100:.0f}% and {args.max_congestion*100:.0f}% congested")

        if args.stratified:
            # Spread the sample evenly over the congestion range so the result
            # is not driven by whichever extreme we happened to pick. This also
            # lets us ask whether the benefit of neighbours grows with how
            # congested a sensor actually is.
            n = min(args.stratified, len(eligible))
            picks = np.linspace(0, len(eligible) - 1, n).round().astype(int)
            chosen = [eligible[i][0] for i in dict.fromkeys(picks)]
            print(f"sampling {len(chosen)} spread across that range "
                  f"({eligible[picks[0]][1]*100:.1f}% down to "
                  f"{eligible[picks[-1]][1]*100:.1f}% congested)")
        else:
            chosen = [s for s, _ in eligible]
        if args.limit:
            chosen = chosen[: args.limit]
    else:
        chosen = args.sensors or ["773869"]

    out_dir = OUT_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for i, sensor in enumerate(chosen, 1):
        neighbors = get_neighbors(sensor, sensor_ids, adj_mx, k=args.k,
                                  direction=args.direction)
        arrays = build(df, sensor, neighbors)
        save(arrays, out_dir / f"{sensor}.npz")
        rate = congestion_rate(df, sensor)
        index.append({"sensor": sensor, "neighbors": ",".join(neighbors),
                      "k": args.k, "direction": args.direction,
                      "congestion_rate": round(rate, 4),
                      "scaler_mean": float(arrays["_scaler_mean"]),
                      "scaler_std": float(arrays["_scaler_std"])})
        print(f"  [{i:>3}/{len(chosen)}] {sensor}  congested {rate*100:5.1f}%  "
              f"neighbours {neighbors[:2]}...")

    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    print(f"\nwrote {len(chosen)} files to {out_dir.relative_to(ROOT)}/ plus index.csv")


if __name__ == "__main__":
    main()
