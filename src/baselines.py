"""Baselines that use no learning at all.

These exist to put a floor under the results. A transformer that cannot beat
"assume the next hour looks like right now" has a bug in it, and we want to find
that out in two seconds rather than after a training run. Published work on
METR-LA reports these same two baselines for the same reason.
"""

from __future__ import annotations

import numpy as np

from data import OUTPUT_STEPS, Split, target_timestamps


def persistence(split: Split) -> np.ndarray:
    """Predict that the next hour stays at the most recent real reading.

    Known in the forecasting literature as the naive or random-walk forecast. It
    is surprisingly hard to beat at short horizons, because traffic 5 minutes
    from now really is a lot like traffic now.
    """
    target_channel = split.X[:, :, 0]          # channel 0 is always the target sensor
    valid = split.X_mask[:, :, 0]

    # Walk backwards through the input window for the last reading that is real.
    last = np.full(len(split), np.nan, dtype=np.float32)
    for step in range(target_channel.shape[1] - 1, -1, -1):
        fill = np.isnan(last) & valid[:, step]
        last[fill] = target_channel[fill, step]

    # A window with no real input at all falls back to the training mean, which
    # is 0 in standardized units.
    last = np.nan_to_num(last, nan=0.0)
    return np.repeat(last[:, None], OUTPUT_STEPS, axis=1)


def historical_average(train: Split, target: Split) -> np.ndarray:
    """Predict the average speed seen at this weekday and time of day.

    Built only from the training split, so it never sees validation or test
    data. This is the baseline that captures the daily and weekly rhythm of
    traffic without any model at all.
    """
    train_ts = target_timestamps(train)
    minute_of_week = _minute_of_week(train_ts)

    values = train.y[train.y_mask]
    keys = minute_of_week[train.y_mask]

    n_slots = 7 * 24 * 12                      # 5-minute slots in a week
    totals = np.zeros(n_slots, dtype=np.float64)
    counts = np.zeros(n_slots, dtype=np.int64)
    np.add.at(totals, keys, values)
    np.add.at(counts, keys, 1)

    lookup = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)

    target_keys = _minute_of_week(target_timestamps(target))
    return lookup[target_keys].astype(np.float32)


def _minute_of_week(ts: np.ndarray) -> np.ndarray:
    """Index every timestamp into one of the 2016 five-minute slots of a week."""
    days = ts.astype("datetime64[D]")
    # 1970-01-01 was a Thursday, so shift by 3 to make Monday = 0.
    weekday = (days.astype(np.int64) - 3) % 7
    minutes = (ts - days).astype("timedelta64[m]").astype(np.int64)
    return (weekday * 24 * 60 + minutes).astype(np.int64) // 5
