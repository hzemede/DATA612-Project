"""Loading the processed METR-LA windows, and converting back to mph.

The arrays were produced by notebooks/Data_EDA.ipynb. Everything stored there is
standardized, so the one job of this module is to hand back the arrays together
with the mask that says which readings are real, and to provide the single
helper that turns standardized values back into miles per hour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

# The sensor every model predicts. Recorded here because the saved scaler file
# does not carry it (the notebook writes it, but the committed .npz predates
# that change). 773869 is df.columns[0] after the adjacency re-ordering.
TARGET_SENSOR = "773869"

SAMPLING_MINUTES = 5          # one step = 5 minutes
INPUT_STEPS = 12              # 60 minutes of history
OUTPUT_STEPS = 12             # 60 minutes predicted


@dataclass
class Split:
    """One split (train, val or test) of one dataset."""
    X: np.ndarray          # (n, 12, channels) standardized inputs
    y: np.ndarray          # (n, 12) standardized targets
    X_mask: np.ndarray     # True where the input reading is real
    y_mask: np.ndarray     # True where the target reading is real
    x_ts: np.ndarray       # timestamp of the first step of each input window
    y_ts: np.ndarray       # timestamp of the first step of each target window

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_channels(self) -> int:
        return self.X.shape[2]


@dataclass
class Scaler:
    """The mean and standard deviation used to standardize the target sensor."""
    mean: float
    std: float

    def to_mph(self, standardized: np.ndarray) -> np.ndarray:
        """Undo the standardization so numbers are in miles per hour again."""
        return standardized * self.std + self.mean

    def from_mph(self, mph: np.ndarray) -> np.ndarray:
        return (mph - self.mean) / self.std


def load_scaler(data_dir: Path = DATA_DIR) -> Scaler:
    f = np.load(data_dir / "target_scaler.npz")
    return Scaler(mean=float(f["mean"]), std=float(f["std"]))


def load_dataset(kind: str, data_dir: Path = DATA_DIR) -> dict[str, Split]:
    """Load one dataset.

    kind is "temporal" (target sensor only, 1 channel) or "spatial" (target
    sensor plus its 5 neighbours, 6 channels). Both carry identical targets and
    identical timestamps, which is what makes the comparison between them a
    controlled one.
    """
    if kind not in {"temporal", "spatial"}:
        raise ValueError(f"kind must be 'temporal' or 'spatial', got {kind!r}")

    f = np.load(data_dir / f"{kind}_data.npz", allow_pickle=False)
    splits = {}
    for name in ("train", "val", "test"):
        X_mask = f[f"X_mask_{name}"]
        if X_mask.ndim == 2:                       # temporal stores (n, 12)
            X_mask = X_mask[:, :, None]            # make it (n, 12, 1) like X
        splits[name] = Split(
            X=f[f"X_{name}"],
            y=f[f"y_{name}"],
            X_mask=X_mask,
            y_mask=f[f"y_mask_{name}"],
            x_ts=f[f"{name}_x_ts"],
            y_ts=f[f"{name}_y_ts"],
        )
    return splits


def drop_empty_targets(split: Split) -> Split:
    """Remove windows where no target step is real.

    A window whose entire hour of ground truth is missing contributes nothing to
    any metric, and it would divide by zero in any per-window average. Roughly
    8% of the test windows are like this.
    """
    keep = split.y_mask.any(axis=1)
    return Split(
        X=split.X[keep], y=split.y[keep],
        X_mask=split.X_mask[keep], y_mask=split.y_mask[keep],
        x_ts=split.x_ts[keep], y_ts=split.y_ts[keep],
    )


def target_timestamps(split: Split) -> np.ndarray:
    """A timestamp for every single predicted step, shaped like y.

    y_ts gives the first step of each window; the remaining 11 follow at
    5-minute intervals. Needed for splitting results by time of day.
    """
    offsets = np.arange(OUTPUT_STEPS) * np.timedelta64(SAMPLING_MINUTES, "m")
    return split.y_ts[:, None] + offsets[None, :]


def describe(split: Split, name: str, scaler: Scaler) -> None:
    mph = scaler.to_mph(split.y)
    valid = mph[split.y_mask]
    print(f"{name:<6} windows {len(split):>6,}  channels {split.n_channels}  "
          f"| usable targets {split.y_mask.mean()*100:5.2f}%  "
          f"| speed p5 {np.percentile(valid,5):4.1f}  median {np.median(valid):4.1f}  "
          f"p95 {np.percentile(valid,95):4.1f} mph")
