"""Masked error metrics, reported in miles per hour.

Three rules are enforced here, and all three matter for this project.

1. Every metric ignores missing readings. About 10% of the test targets are
   sensor outages recorded as 0 mph. Scoring a model on those would measure how
   well it predicts broken equipment.
2. Every metric is computed in mph, not in standardized units, so the numbers
   mean something and can be compared against published METR-LA results.
3. Errors are reported per forecast horizon (15, 30 and 60 minutes), because a
   single average hides the fact that predicting 5 minutes ahead is far easier
   than predicting an hour ahead.
"""

from __future__ import annotations

import numpy as np

from data import OUTPUT_STEPS, SAMPLING_MINUTES, Scaler, Split, target_timestamps

# Horizons we report, in steps. Step 3 = 15 minutes, 6 = 30, 12 = 60.
HORIZONS = (3, 6, 12)

# A target step counts as congested when the true speed is below this.
# 45 mph on a sensor whose free-flow speed is 70 mph is a clear slowdown.
CONGESTION_MPH = 45.0

# Weekday commuting peaks, used for the time-of-day split.
AM_PEAK = (7, 10)      # 07:00 up to 10:00
PM_PEAK = (16, 19)     # 16:00 up to 19:00


def masked_scores(y_true_mph, y_pred_mph, mask) -> dict[str, float]:
    """MAE, RMSE and MAPE over the entries the mask marks as real."""
    if mask.sum() == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"),
                "MAPE": float("nan"), "n": 0}
    err = (y_pred_mph - y_true_mph)[mask]
    true = y_true_mph[mask]
    # Guard MAPE against near-zero speeds, which would blow the percentage up.
    safe = np.abs(true) > 1.0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err[safe] / true[safe])) * 100) if safe.any() else float("nan"),
        "n": int(mask.sum()),
    }


def evaluate(split: Split, y_pred_std: np.ndarray, scaler: Scaler) -> dict:
    """Score one set of predictions every way the project needs.

    y_pred_std is the model's output in standardized units, shaped like y.
    """
    y_true = scaler.to_mph(split.y)
    y_pred = scaler.to_mph(y_pred_std)
    mask = split.y_mask

    out = {"overall": masked_scores(y_true, y_pred, mask), "by_horizon": {}}

    for h in HORIZONS:
        step = h - 1                               # horizon 3 -> column index 2
        out["by_horizon"][h * SAMPLING_MINUTES] = masked_scores(
            y_true[:, step], y_pred[:, step], mask[:, step])

    # Split by what actually happened on the road.
    congested = mask & (y_true < CONGESTION_MPH)
    free_flow = mask & (y_true >= CONGESTION_MPH)
    out["congested"] = masked_scores(y_true, y_pred, congested)
    out["free_flow"] = masked_scores(y_true, y_pred, free_flow)

    # Split by clock time, which is the other reading of "peak period".
    ts = target_timestamps(split)
    hours = ts.astype("datetime64[h]").astype(int) % 24
    weekday = (ts.astype("datetime64[D]").astype(int) - 3) % 7 < 5   # 1970-01-01 was a Thursday
    peak = weekday & (((hours >= AM_PEAK[0]) & (hours < AM_PEAK[1])) |
                      ((hours >= PM_PEAK[0]) & (hours < PM_PEAK[1])))
    out["peak_hours"] = masked_scores(y_true, y_pred, mask & peak)
    out["off_peak"] = masked_scores(y_true, y_pred, mask & ~peak)
    return out


def format_report(name: str, scores: dict) -> str:
    lines = [f"{name}", "-" * len(name)]
    o = scores["overall"]
    lines.append(f"  overall      MAE {o['MAE']:6.3f}   RMSE {o['RMSE']:6.3f}   "
                 f"MAPE {o['MAPE']:5.2f}%   n={o['n']:,}")
    lines.append("  by horizon:")
    for minutes, s in scores["by_horizon"].items():
        lines.append(f"     {minutes:>2} min    MAE {s['MAE']:6.3f}   RMSE {s['RMSE']:6.3f}   "
                     f"MAPE {s['MAPE']:5.2f}%")
    lines.append("  by condition:")
    for key, label in [("congested", f"below {CONGESTION_MPH:.0f} mph"),
                       ("free_flow", f"at/above {CONGESTION_MPH:.0f} mph"),
                       ("peak_hours", "weekday peak hours"),
                       ("off_peak", "off peak")]:
        s = scores[key]
        lines.append(f"     {label:<20} MAE {s['MAE']:6.3f}   RMSE {s['RMSE']:6.3f}   n={s['n']:,}")
    return "\n".join(lines)


def comparison_table(results: dict[str, dict]) -> str:
    """One row per model, so the headline numbers sit side by side."""
    head = (f"{'model':<26}{'MAE':>8}{'RMSE':>8}{'MAE@15':>9}{'MAE@30':>9}"
            f"{'MAE@60':>9}{'MAE cong':>10}{'MAE free':>10}")
    lines = [head, "-" * len(head)]
    for name, r in results.items():
        bh = r["by_horizon"]
        lines.append(
            f"{name:<26}{r['overall']['MAE']:>8.3f}{r['overall']['RMSE']:>8.3f}"
            f"{bh[15]['MAE']:>9.3f}{bh[30]['MAE']:>9.3f}{bh[60]['MAE']:>9.3f}"
            f"{r['congested']['MAE']:>10.3f}{r['free_flow']['MAE']:>10.3f}")
    return "\n".join(lines)
