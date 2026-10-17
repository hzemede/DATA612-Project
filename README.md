# DATA612-Project

Does information from spatially neighboring road sensors improve short-horizon
traffic forecasting, and does the improvement concentrate during peak congestion?

DATA/MSML 612, Group 10. Dataset: METR-LA, target sensor `773869` plus its five
nearest neighbours by road-network distance.

## Result so far

Test set, errors in miles per hour, missing sensor readings excluded, three
random seeds per model.

| Model | MAE | RMSE | MAE @15 min | MAE @30 min | MAE @60 min |
| --- | --- | --- | --- | --- | --- |
| Persistence (no learning) | 3.970 | 9.557 | 2.847 | 3.844 | 5.660 |
| Historical average | 3.602 | 7.113 | 3.603 | 3.602 | 3.600 |
| Transformer, target sensor only | 3.408 | 8.634 | 2.502 | 3.406 | 4.652 |
| **Transformer, plus 5 neighbours** | **3.057** | **7.445** | **2.346** | **3.028** | **3.942** |

The spatial model lowers error by **0.35 mph, or 10.3%** (paired across seeds,
p < 0.0001). The two models differ by 320 parameters out of roughly 167,000, so
the gain comes from the neighbour information and not from model size.

The improvement is concentrated where the hypothesis predicted:

| Slice | Target only | Plus neighbours | Gain |
| --- | --- | --- | --- |
| Congested, below 45 mph | 14.804 | 12.774 | 13.7% |
| Free flow | 2.212 | 2.026 | 8.4% |
| Weekday peak hours | 5.357 | 4.557 | 14.9% |
| Off peak | 2.928 | 2.675 | 8.7% |
| 60-minute horizon | 4.652 | 3.942 | 15.3% |
| 15-minute horizon | 2.502 | 2.346 | 6.3% |

Worth noting: during congestion the target-only transformer (14.80) is *worse*
than plain persistence (13.24). Only the spatial model beats it.

## Layout

| Path | What it is |
| --- | --- |
| `notebooks/Data_EDA.ipynb` | EDA, cleaning, windowing, masks, scaler, timestamps |
| `data/processed/*.npz` | Model-ready windows, masks and timestamps |
| `src/data.py` | Loading the windows, converting back to mph |
| `src/metrics.py` | Masked MAE/RMSE/MAPE, per horizon, congestion and peak splits |
| `src/baselines.py` | Persistence and historical average |
| `src/model.py` | The transformer, used unchanged by both arms |
| `src/train.py` | Training with early stopping, multiple seeds |
| `src/compare.py` | The tables above |

## Running it

```sh
pip install -r requirements.txt

python src/run_baselines.py                           # no-learning floor
python src/train.py --dataset temporal --seeds 1 2 3  # target sensor only
python src/train.py --dataset spatial  --seeds 1 2 3  # plus neighbours
python src/compare.py                                 # side-by-side tables
```

Runs on CUDA, Apple MPS or CPU, whichever is available. Each arm takes about 90
seconds on a laptop GPU.

## Two things every result here depends on

**Missing readings are excluded everywhere.** METR-LA records a dead sensor as
0 mph rather than as missing. Roughly 10% of the test targets and 28% of the
validation targets are outages. Every metric is computed only over readings the
mask marks as real, which is also what published work on this dataset does, so
our numbers are comparable to theirs.

**Errors are reported in mph, not standardized units**, using the saved scaler
(mean 57.06 mph, std 20.06 mph).

## Open items

- Results come from one target sensor, chosen as the first column of the file.
  Repeating across 10 to 20 sensors would show whether the finding generalises.
- Only 9.5% of this sensor's test targets fall below the 45 mph congestion line,
  so the congestion comparison rests on a fairly thin slice.
- Neighbours are taken from the adjacency matrix by row. The matrix is directed,
  and the column direction gives a different set, which is worth testing given
  that congestion propagates upstream.
