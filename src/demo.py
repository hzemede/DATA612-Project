"""Helpers for the live demo notebook (notebooks/Demo.ipynb).

Keeps the notebook to a few short cells: load the saved models for a sensor,
forecast the next hour from any moment in the test period, and plot it.

The models read the same standardized windows as every experiment. The
neighbours' speeds on the plot come from the raw file in mph, purely for
display, because the processed windows store each neighbour in its own
standardized units.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import Scaler
from metrics import CONGESTION_MPH
from model import TrafficTransformer
from prepare import load_raw
from train import pick_device, predict
from train_multi import MULTI_DIR, ROOT, load_sensor, tensors

MODEL_DIR = Path(os.environ.get("DEMO_MODEL_DIR", ROOT / "models" / "demo"))
ARMS = {"target_only": slice(0, 1), "plus_neighbours": slice(None)}
LABEL = {"target_only": "Target sensor only", "plus_neighbours": "Plus 5 neighbours"}

# Reference palette, categorical slots 1 and 2; ink and grays for context.
COLOR = {"target_only": "#2a78d6", "plus_neighbours": "#eb6834",
         "truth": "#0b0b0b", "neighbour": "#b5b4ae", "grid": "#e4e3df",
         "muted": "#52514e"}

_RAW = None


def _raw() -> pd.DataFrame:
    global _RAW
    if _RAW is None:
        _RAW, _, _ = load_raw()
    return _RAW


@dataclass
class Sensor:
    sensor: str
    neighbours: list[str]
    congestion_rate: float
    scaler: Scaler
    data: dict           # arm -> split dict
    models: dict         # arm -> TrafficTransformer
    device: torch.device


def load(sensor: str, model_dir: Path | None = None) -> Sensor:
    """Load one sensor's test windows and its two saved models."""
    index = pd.read_csv(MULTI_DIR / "index.csv", dtype={"sensor": str}).set_index("sensor")
    meta = index.loc[sensor]
    device = pick_device()
    data, models = {}, {}
    for arm, chans in ARMS.items():
        data[arm] = load_sensor(MULTI_DIR / f"{sensor}.npz", chans)
        ckpt = torch.load(Path(model_dir or MODEL_DIR) / f"{sensor}_{arm}.pt", map_location="cpu")
        m = TrafficTransformer(n_channels=ckpt["n_channels"])
        m.load_state_dict(ckpt["state_dict"])
        models[arm] = m.to(device).eval()
    return Sensor(sensor, str(meta["neighbors"]).split(","), float(meta["congestion_rate"]),
                  Scaler(float(meta["scaler_mean"]), float(meta["scaler_std"])),
                  data, models, device)


def _window_index(s: Sensor, now: pd.Timestamp) -> int:
    """The test window whose last input reading is at `now`."""
    starts = pd.to_datetime(s.data["target_only"]["test"].x_ts)
    hits = np.where(starts == now - pd.Timedelta(minutes=55))[0]
    if len(hits) == 0:
        first, last = starts[0] + pd.Timedelta(minutes=55), starts[-1] + pd.Timedelta(minutes=55)
        raise ValueError(f"No usable test window ending at {now}. Pick a time between "
                         f"{first:%b %d %H:%M} and {last:%b %d %H:%M}, on a 5-minute mark.")
    return int(hits[0])


def forecast(s: Sensor, now: str) -> dict:
    """Forecast the hour after `now` with both models. Returns everything to plot."""
    now = pd.Timestamp(now)
    i = _window_index(s, now)
    out = {"sensor": s.sensor, "now": now, "congestion_rate": s.congestion_rate}
    test = s.data["target_only"]["test"]
    truth = s.scaler.to_mph(test.y[i])
    truth[~test.y_mask[i]] = np.nan
    out["truth"] = truth
    out["future_times"] = now + pd.to_timedelta(5 * np.arange(1, 13), unit="m")
    out["past_times"] = now - pd.to_timedelta(5 * np.arange(11, -1, -1), unit="m")

    raw = _raw()
    past = raw.loc[out["past_times"], [s.sensor] + s.neighbours].replace(0, np.nan)
    out["past_target"] = past[s.sensor].to_numpy()
    out["past_neighbours"] = past[s.neighbours].to_numpy()

    for arm in ARMS:
        X, _, _ = tensors(s.data[arm]["test"])
        pred = s.scaler.to_mph(predict(s.models[arm], X[i:i + 1], s.device)[0])
        out[arm] = pred
        real = ~np.isnan(truth)
        out[f"{arm}_mae"] = float(np.abs(pred - truth)[real].mean()) if real.any() else np.nan
    return out


def random_moment(s: Sensor, peak: bool = True, seed: int | None = None) -> str:
    """A random moment in the test period, by default a weekday rush hour."""
    rng = np.random.default_rng(seed)
    ends = pd.to_datetime(s.data["target_only"]["test"].x_ts) + pd.Timedelta(minutes=55)
    if peak:
        h = ends.hour
        ends = ends[(ends.dayofweek < 5) & (((h >= 7) & (h < 10)) | ((h >= 16) & (h < 19)))]
    return f"{ends[rng.integers(len(ends))]:%Y-%m-%d %H:%M}"


def plot(r: dict, ax=None):
    """The forecast picture: last hour in, next hour out, both models against reality."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5.2))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="y", color=COLOR["grid"], linewidth=0.8)
    ax.set_axisbelow(True)

    for j in range(r["past_neighbours"].shape[1]):
        ax.plot(r["past_times"], r["past_neighbours"][:, j], color=COLOR["neighbour"],
                linewidth=1.2, label="Neighbours (input)" if j == 0 else None)
    ax.plot(r["past_times"], r["past_target"], color=COLOR["truth"], linewidth=2.2,
            label="Target sensor (input)")
    ax.plot(r["future_times"], r["truth"], color=COLOR["truth"], linewidth=2.2,
            linestyle=(0, (4, 3)), marker="o", markersize=4, label="What actually happened")
    for arm in ARMS:
        ax.plot(r["future_times"], r[arm], color=COLOR[arm], linewidth=2.4, marker="o",
                markersize=5, label=f"{LABEL[arm]}  (error {r[f'{arm}_mae']:.2f} mph)")

    ax.axvline(r["now"], color=COLOR["muted"], linewidth=1, linestyle=":")
    values = [r["past_target"], r["truth"], r["target_only"], r["plus_neighbours"],
              r["past_neighbours"].ravel()]
    lo = np.nanmin(np.concatenate([np.asarray(v, dtype=float) for v in values]))
    bottom = max(0, lo - 5)
    ax.set_ylim(bottom, 75)
    if CONGESTION_MPH > bottom:
        ax.axhline(CONGESTION_MPH, color=COLOR["muted"], linewidth=0.8, linestyle="--", alpha=0.6)
        ax.text(r["past_times"][0], CONGESTION_MPH + 0.6, "congestion line (45 mph)",
                color=COLOR["muted"], fontsize=10)
    dead = int(np.all(np.isnan(r["past_neighbours"]), axis=0).sum())
    if dead:
        ax.text(r["past_times"][0], 71, f"{dead} of {r['past_neighbours'].shape[1]} neighbours "
                f"offline (sensor reads 0)", color="#b3261e", fontsize=11, fontweight="bold")
    ax.text(r["now"], 74, "  now", color=COLOR["muted"], fontsize=11, va="top")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("Speed (mph)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.set_title(f"Sensor {r['sensor']} ({r['congestion_rate']*100:.0f}% of readings congested)"
                 f"   {r['now']:%A %b %d, %H:%M}", fontsize=14, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=10.5,
              frameon=False, ncol=3)
    return ax


def test_set_scores(sensors: list[str], model_dir: Path | None = None) -> pd.DataFrame:
    """MAE over the whole test period for the saved demo models."""
    from metrics import evaluate
    rows = []
    for sensor in sensors:
        s = load(sensor, model_dir)
        row = {"sensor": sensor, "congested": f"{s.congestion_rate*100:.0f}%"}
        for arm in ARMS:
            X, _, _ = tensors(s.data[arm]["test"])
            row[LABEL[arm]] = round(evaluate(s.data[arm]["test"],
                                             predict(s.models[arm], X, s.device),
                                             s.scaler)["overall"]["MAE"], 3)
        a, b = row[LABEL["target_only"]], row[LABEL["plus_neighbours"]]
        row["gain from neighbours"] = f"{(a - b) / a * 100:+.1f}%"
        rows.append(row)
    return pd.DataFrame(rows).set_index("sensor")
