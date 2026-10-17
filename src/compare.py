"""Put every model side by side and test whether the differences are real.

    python src/compare.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import stats

from baselines import historical_average, persistence
from data import drop_empty_targets, load_dataset, load_scaler
from metrics import CONGESTION_MPH, comparison_table, evaluate

RESULTS = Path(__file__).resolve().parent.parent / "results"
scaler = load_scaler()
data = load_dataset("temporal")
train, test = drop_empty_targets(data["train"]), drop_empty_targets(data["test"])

rows = {
    "Persistence (no learning)": evaluate(test, persistence(test), scaler),
    "Historical average":        evaluate(test, historical_average(train, test), scaler),
}
seed_maes = {}
for kind, label in [("temporal", "Transformer, target only"),
                    ("spatial",  "Transformer, + 5 neighbours")]:
    f = json.loads((RESULTS / f"{kind}_scores.json").read_text())
    sc = f["scores"][0]                          # seed 1 for the detailed columns
    # JSON turns the integer horizon keys into strings; put them back.
    sc["by_horizon"] = {int(k): v for k, v in sc["by_horizon"].items()}
    rows[label] = sc
    seed_maes[label] = np.array(f["mae_per_seed"])

print("=" * 90)
print("TEST SET RESULTS  (errors in mph, missing readings excluded)")
print("=" * 90)
print(comparison_table(rows))

print("\n" + "=" * 90)
print("ACROSS SEEDS")
print("=" * 90)
for label, m in seed_maes.items():
    print(f"  {label:<30} MAE {m.mean():.3f}  (runs {np.round(m,3)})")

a = seed_maes["Transformer, target only"]
b = seed_maes["Transformer, + 5 neighbours"]
t, p = stats.ttest_ind(a, b)
print(f"\n  difference: {a.mean()-b.mean():+.3f} mph "
      f"({(a.mean()-b.mean())/a.mean()*100:.1f}% lower error)")
print(f"  t = {t:+.2f}, p = {p:.4f}  ->  "
      f"{'SIGNIFICANT' if p < 0.05 else 'not significant'}")

print("\n" + "=" * 90)
print("WHERE DOES THE NEIGHBOUR INFORMATION ACTUALLY HELP?")
print("=" * 90)
tmp, spa = rows["Transformer, target only"], rows["Transformer, + 5 neighbours"]
print(f"{'slice':<28}{'target only':>13}{'+ neighbours':>14}{'gain':>9}{'gain %':>9}")
print("-" * 73)
for key, label in [("overall", "overall"),
                   ("congested", f"congested (<{CONGESTION_MPH:.0f} mph)"),
                   ("free_flow", "free flow"),
                   ("peak_hours", "weekday peak hours"),
                   ("off_peak", "off peak")]:
    x, y = tmp[key]["MAE"], spa[key]["MAE"]
    print(f"{label:<28}{x:>13.3f}{y:>14.3f}{x-y:>9.3f}{(x-y)/x*100:>8.1f}%")
print("-" * 73)
for h in (15, 30, 60):
    x, y = tmp["by_horizon"][h]["MAE"], spa["by_horizon"][h]["MAE"]
    print(f"{'horizon ' + str(h) + ' min':<28}{x:>13.3f}{y:>14.3f}{x-y:>9.3f}{(x-y)/x*100:>8.1f}%")
