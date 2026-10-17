"""Score the no-learning baselines. Run this before training anything.

    python src/run_baselines.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from baselines import historical_average, persistence
from data import TARGET_SENSOR, describe, drop_empty_targets, load_dataset, load_scaler
from metrics import CONGESTION_MPH, comparison_table, evaluate, format_report

scaler = load_scaler()
data = load_dataset("temporal")

print("=" * 74)
print(f"BASELINES  |  target sensor {TARGET_SENSOR}")
print("=" * 74)
print(f"scaler: mean {scaler.mean:.2f} mph, std {scaler.std:.2f} mph\n")

for name in ("train", "val", "test"):
    describe(data[name], name, scaler)

train = drop_empty_targets(data["train"])
test = drop_empty_targets(data["test"])
print(f"\ntest windows: {len(data['test']):,} -> {len(test):,} after dropping "
      f"those with no usable target at all")

y_true_mph = scaler.to_mph(test.y)[test.y_mask]
print(f"\nSpeed distribution of the usable test targets:")
for p in (5, 25, 50, 75, 95):
    print(f"   p{p:<3} {np.percentile(y_true_mph, p):5.1f} mph")
print(f"   share below the {CONGESTION_MPH:.0f} mph congestion line: "
      f"{(y_true_mph < CONGESTION_MPH).mean()*100:.1f}%")

print()
results = {}
for label, pred in [
    ("Persistence (last value)", persistence(test)),
    ("Historical average", historical_average(train, test)),
]:
    results[label] = evaluate(test, pred, scaler)
    print(format_report(label, results[label]))
    print()

print("=" * 74)
print(comparison_table(results))
print("=" * 74)
print("\nAny model we build has to beat both of these rows to be worth reporting.")
