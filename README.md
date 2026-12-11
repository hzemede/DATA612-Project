# DATA612-Project

Does information from spatially neighboring road sensors improve short-horizon
traffic forecasting, and does the improvement concentrate during peak congestion?

DATA/MSML 612, Group 10. Dataset: METR-LA (207 Los Angeles highway sensors, 5
minute readings). The same transformer is used for both arms: one sees only the
target sensor, the other also sees its nearest neighbours by road-network
adjacency.

## Short answer

Neighbours help, but not where we expected, and which neighbours matters.

- **At free-flowing sensors** neighbours lower error at 10 of 11 sensors, by
  **4.7% on average** after tuning both models (p = 0.005). The gain is largest
  at moderately busy roads (6.6% at sensors congested 5% to 12% of the time,
  up to 11 to 13% at the best ones) and close to zero on the emptiest roads.
- **At congested sensors** the default neighbours make forecasts **worse**, by
  5% to 30%. Tuning does not fix it, and validation built from the training
  months ranks the choices backwards there.
- **Direction matters.** The adjacency matrix is directed. Taking neighbours
  from the other direction turns an 18 to 20% loss into a small significant gain
  at the two congested sensors where the comparison is fair, while it does worse
  at free-flowing sensors. The default direction was not wrong in general; it was
  wrong for congested roads.
- **Part of the congested loss is a shift over time.** At the 60 minute horizon,
  the value of neighbours falls to its lowest in the test month at all four
  congested sensors, which is why validation cannot see the problem coming.
- **Most of the congested loss is neighbour outages, and it can be fixed.** In
  the test month, neighbours of three congested sensors are offline (reading
  0 mph) while the target keeps working 25 to 40% of the time, against at most
  11% in training. On hours when every neighbour works, neighbours help there.
  Training with neighbours randomly switched off (neighbour dropout) turns
  losses of 19 to 27% into significant gains of 3 to 8%, and lowers error on
  congested readings at all six core sensors (section 9).

The hypothesis was that the gain would concentrate during congestion. With the
default neighbours and plain training it runs the other way. Once the model is
trained to expect neighbours going offline, neighbours help at five of six core
sensors and on congested readings at all six; the exception is the sensor
congested 73% of the time.

## Results

All errors are mean absolute error in miles per hour on the held-out test set,
with missing readings excluded (see the last section).

### 1. One sensor: the original experiment

Target sensor `773869` plus 5 neighbours, three seeds per model.

| Model | MAE | RMSE | MAE @15 min | MAE @30 min | MAE @60 min |
| --- | --- | --- | --- | --- | --- |
| Persistence (no learning) | 3.970 | 9.557 | 2.847 | 3.844 | 5.660 |
| Historical average | 3.602 | 7.113 | 3.603 | 3.602 | 3.600 |
| Transformer, target sensor only | 3.408 | 8.634 | 2.502 | 3.406 | 4.652 |
| **Transformer, plus 5 neighbours** | **3.057** | **7.445** | **2.346** | **3.028** | **3.942** |

Neighbours lower error by **0.35 mph, or 10.3%** (paired across seeds,
p < 0.0001). The two models differ by 640 parameters out of about 167,000, so
the gain comes from the neighbour data and not from model size. At this sensor
the gain is largest in congestion (13.7%), at weekday peak hours (14.9%) and at
the 60 minute horizon (15.3%).

This sensor was the first column of the file, not a deliberate choice. It turns
out to be a free-flowing sensor (congested 7.7% of the time), which is why the
next experiment matters.

### 2. Twenty sensors: the result does not generalise as stated

The same experiment at 20 target sensors sampled across the congestion range
(`results/multi_sensor.csv`).

| Group | Sensors | Neighbours win at | Mean gain |
| --- | --- | --- | --- |
| Below 12% congested | 11 | 9 | +4.0% |
| 12% congested or more | 9 | 4 | -5.6% |
| All | 20 | 13 | -0.037 mph (p = 0.64) |

Averaged over all 20 sensors there is no effect. The more congested a sensor
is, the less neighbours help (Pearson r = -0.51, p = 0.023).

Six sensors re-run at five seeds each confirm this is not noise; every one is
individually significant (`results/recheck.csv`):

| Sensor | Congested | Gain from neighbours | p |
| --- | --- | --- | --- |
| 716955 | 73.2% | -5.8% | < 0.0001 |
| 773012 | 43.6% | -23.5% | < 0.0001 |
| 717498 | 26.2% | -24.1% | 0.003 |
| 772140 | 18.4% | -16.6% | 0.0006 |
| 717465 | 10.1% | +11.6% | < 0.0001 |
| 717608 | 6.8% | +10.9% | < 0.0001 |

These six sensors (four congested, two free-flowing) are the core of the
sections below. Sections 3 to 5 then repeat the free-flow side at all nine other
free-flowing sensors from the sweep, chosen by congestion rate alone, including
the ones where neighbours lost, so that side rests on eleven sensors and not two.

### 3. Fewer neighbours: helps, but does not close the gap

Sweeping the number of neighbours, k = 0, 1, 2, 3, 5 (`results/ksweep.csv`).
At congested sensors one neighbour is usually best and five is often the worst
choice; at free-flowing sensors more neighbours keep helping. Even at the best k
per sensor (picked on test, so an upper bound), the congested sensors gain
+0.8% (716955, not significant), +3.9% (773012, not significant), +2.4%
(772140, p = 0.04) and -19.9% (717498, worse at every k), while the two original
free-flowing sensors gain +11.5% and +11.7% (both p = 0.0001).

Across all eleven free-flowing sensors, with k chosen honestly on validation,
neighbours help at 10 of 11 by a mean of +4.2% (p = 0.02;
`results/ksweep_<sensor>.csv`, summary in `results/freeflow_summary.csv`).

### 4. Validation cannot choose k at congested sensors

Picking k on validation instead of test is the honest procedure, and it
exposed a problem: validation ranks the choices **backwards** exactly where
congestion is common. Rank agreement below is the Spearman correlation between
how validation and test order the five values of k (+1 means identical order,
-1 means reversed). Regret is how much worse, in mph, the validation pick is
than the best k on test.

| Sensor | Congested | Single window: agreement | Rolling origin: agreement | Single window: regret | Rolling origin: regret |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73% | -0.50 | -0.90 | 0.33 | 0.09 |
| 773012 | 44% | -0.90 | -0.60 | 0.99 | 0.98 |
| 717498 | 26% | -0.50 | -0.70 | 0.89 | 0.47 |
| 772140 | 18% | +0.50 | -0.30 | 0.00 | 0.26 |
| 717465 | 10% | +0.90 | +1.00 | 0.00 | 0.00 |
| 717608 | 7% | +1.00 | +1.00 | 0.00 | 0.00 |

"Single window" uses one chronological validation block, split so that one half
drives early stopping and the other half picks k (`results/ksweep_splitval.csv`).
"Rolling origin" scores each k on four successive validation periods, each
trained on everything before it (`results/rolling.csv`).

At the congested sensors rolling origin still ranks k backwards; total regret
there falls only from 2.20 to 1.79 mph. All four rolling folds at every
congested sensor prefer more neighbours, and the test month prefers fewer. So
the problem is not one unlucky validation slice (see section 8).

At free-flowing sensors rolling origin does not help either. Across all eleven,
the single window agrees with test far better (mean rank agreement +0.74
against +0.07) and has half the regret (0.38 against 0.76 mph in total). Regret
is small there either way, under 0.07 mph per sensor, so the practical cost is
minor. Rolling origin's extra cost bought nothing in this project.

### 5. Tuning both models does not rescue the neighbours

54 configurations per model (d_model 32/64/128, 1/2/4 layers, learning rate
3e-4/1e-3/3e-3, batch 128/256), two seeds each, for both arms. Each arm picks
its own best configuration on validation, and test is read once at that pick
(`results/tuning_*.csv`, summary in `results/tuning_summary.csv`).

| Sensor | Congested | Untuned gain | Tuned: target only | Tuned: plus 5 neighbours | Tuned gain | Best-case gain |
| --- | --- | --- | --- | --- | --- | --- |
| 716955 | 73% | -5.6% | 5.474 | 5.744 | -4.9% | -4.9% |
| 773012 | 44% | -22.2% | 3.658 | 4.281 | -17.0% | -15.8% |
| 717498 | 26% | -16.3% | 4.448 | 5.788 | -30.1% | -13.1% |
| 772140 | 18% | -14.1% | 3.876 | 4.663 | -20.3% | -3.9% |
| 717465 | 10% | +11.0% | 3.731 | 3.298 | **+11.6%** | +11.7% |
| 717608 | 7% | +11.2% | 2.915 | 2.593 | **+11.1%** | +11.5% |

"Best-case gain" compares each arm's best configuration on *test*. It is a
diagnostic only, never used for selection, and answers whether any setting in
the grid lets neighbours win. At the congested sensors none does. Tuning on
validation makes those losses larger, not smaller, because validation is
unreliable there (section 4).

The two free-flowing sensors above turn out to be the top of the range. Across
all eleven free-flowing sensors, tuned against tuned:

| Measure | Mean gain | Median | Neighbours help at | p (t-test) |
| --- | --- | --- | --- | --- |
| Tuned vs tuned | +4.7% | +3.5% | 10 of 11 | 0.005 |
| Best case (diagnostic) | +4.8% | +4.2% | 10 of 11 | 0.005 |

The gain is not uniform. At sensors congested 5% to 12% of the time it averages
+6.6%; below 5% it averages +1.4%. Three of the four lowest-gain sensors also
have only two or three neighbours in the adjacency matrix, so lighter traffic
and fewer neighbours cannot be separated with this sample.

### 6. Running time does not separate the models

Cost per training epoch is indeed identical (0.798 s with neighbours
against 0.796 s without, on an Apple laptop GPU), as the parameter counts
predict (167,756 against 167,116). Differences in total training time come only
from how many epochs early stopping allows, and they go both ways by sensor.
Inference is about 0.007 ms per window for both, so forecasting all 207 sensors
takes milliseconds. Accuracy is the only thing that distinguishes the two
(`results/timing.csv`).

### 7. Neighbours from the other direction

The METR-LA adjacency matrix is directed, and everything above takes
neighbours by row. Taking them by column gives a different set: no overlap at
five of the six sensors, three of five shared at 717608. Same six sensors, same
model, five seeds (`results/recheck_col.csv`).

| Sensor | Congested | Column neighbours | Column gain | p | Row gain, same number |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73% | 2 | -2.2% | 0.03 | -2.4% |
| 773012 | 44% | 1 | +1.5% | 0.57 | +3.9% |
| 717498 | 26% | 5 | **+2.5%** | 0.002 | **-19.9%** |
| 772140 | 18% | 5 | **+3.7%** | 0.004 | **-17.7%** |
| 717465 | 10% | 5 | -11.2% | 0.04 | +11.5% |
| 717608 | 7% | 5 | +8.2% | 0.0005 | +11.2% |

716955 and 773012 have only two and one neighbour in the column direction, so
they are compared against the row direction at the same count, taken from the
k sweep. At those two, direction makes no difference.

At the two congested sensors where the comparison is fair, switching direction
turns a loss of 18 to 20% into a small, significant gain. At the free-flowing
sensors the row direction is better, by a wide margin at 717465. So the
congested losses in sections 2 to 5 are partly a matter of looking at the wrong
sensors, and no single direction is best everywhere. This rests on two sensors
per side and is not yet a general result.

### 8. Does the value of neighbours shift over time?

Section 4 suggested the neighbour relationship at congested sensors changes
between the training months and the test month. This checks that without the
transformer. For each period, a ridge regression is fit on the first half of
that period and scored on the second half, with and without the neighbours, so
each period is judged on its own data (`src/shift.py`, `results/shift_h12.csv`).

Gain from neighbours for the linear model, 60 minute horizon:

| Sensor | Congested | Train (Mar 1 to May 23) | Validation (May 23 to Jun 10) | Test (Jun 10 to 27) |
| --- | --- | --- | --- | --- |
| 716955 | 73% | +1.3% | +0.6% | **-0.9%** |
| 773012 | 44% | -8.9% | -10.2% | **-36.1%** |
| 717498 | 26% | +9.6% | +1.7% | **-3.6%** |
| 772140 | 18% | +4.4% | +1.3% | **-4.2%** |
| 717465 | 10% | -0.9% | -4.8% | +1.1% |
| 717608 | 7% | -0.8% | -7.9% | +0.7% |

At all four congested sensors, neighbours are worth the least in the test
month, and at three the sign flips. At the free-flowing sensors they are not.
That supports the time-shift explanation, with three limits:

- At the 15 and 30 minute horizons (`results/shift_h3.csv`) the free-flowing
  sensors also lose value in the test month, so part of the drop is a general
  shift and not specific to congestion.
- The linear model finds no neighbour gain at the free-flowing sensors, where
  the transformer finds a clear one, so it does not see everything the
  transformer uses.
- The plain correlation between a sensor and its neighbours barely changes
  between periods. What shifts is the predictive relationship, not how closely
  speeds move together.

### 9. Neighbour outages, and neighbour dropout

METR-LA records a dead sensor as 0 mph, and every model gets a flag marking
which inputs are real. In training, outages are mostly network-wide, so the
target is down too and those windows teach nothing. In the test month, single
neighbours go down for days while the target works (at 717498, three of five
neighbours read 0 from June 22 to 25). `src/outage.py` splits the test error by
whether every neighbour was working, and adds a third arm trained with
**neighbour dropout**: each neighbour switched off for a whole training window
with probability 0.1 (speed set to its 0 mph value, flag to missing). The rate
was fixed in advance and not tuned. Original model, five seeds
(`results/outage_summary.csv`).

| Sensor | Congested | Lone neighbour outage, train / test | Gain, all neighbours working | Gain, a neighbour offline | Gain, plain training | Gain, neighbour dropout | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 716955 | 73% | 10.9% / 12.6% | -6.6% | -0.3% | -5.4% | -2.0% | 0.10 |
| 773012 | 44% | 11.2% / 25.4% | +5.4% | -47.3% | -22.2% | **+8.0%** | 0.01 |
| 717498 | 26% | 1.2% / 31.3% | +4.9% | -89.4% | -26.7% | **+5.8%** | <0.001 |
| 772140 | 18% | 0.7% / 40.4% | +2.6% | -47.5% | -18.8% | **+3.1%** | 0.008 |
| 717465 | 10% | 1.6% / 0.8% | +10.2% | +19.9% | +10.9% | +11.3% | <0.001 |
| 717608 | 7% | 3.8% / 14.3% | +13.0% | -2.0% | +11.7% | +13.1% | <0.001 |

- Mean MAE over the six sensors: target only 4.065, plus neighbours 4.453,
  plus neighbours with dropout **3.833**.
- Error on congested readings falls at all six sensors with dropout (4% to 26%).
- This also explains section 7: the column-direction neighbours at 717498 and
  772140 are rarely offline alone in the test month (6.3% and 1.7% of windows,
  against 31% and 40% for the row neighbours), and at 717465 it is the column
  neighbours that go offline (14.3%).
- 716955 is the exception: its outage rate is the same in training and test,
  and dropout narrows its loss without reversing it.
- The section 8 ridge analysis drops every window containing an outage, so the
  June shift it finds is separate from this effect and smaller.
- This was diagnosed after examining test errors. The fix has one setting that
  was not tuned, but a clean confirmation would choose the rate on validation
  and test at new sensors.

## Data

Everything needed is in the repository, so no download is required:

- `data/raw/METR-LA.h5`: the raw speed table (34,272 time steps by 207 sensors,
  about 57 MB), originally from the Kaggle mirror
  https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset
- `data/raw/adj_METR-LA.pkl`: the directed adjacency matrix
- `data/processed/`: the model-ready windows for the original sensor, the 20
  sweep sensors and the column-direction set

Most experiments read the processed windows directly. The raw file is used to
rebuild windows (`src/prepare.py`), for the period analysis (`src/shift.py`),
the live demo (`src/demo.py`) and the EDA notebook. To check that the raw file
and the processed windows agree, run `python src/prepare.py --verify`, which
rebuilds the windows for sensor `773869`, compares them with the committed
files and should print `ALL ARRAYS MATCH`.

## Layout

| Path | What it is |
| --- | --- |
| `notebooks/Data_EDA.ipynb` | EDA, cleaning, windowing, masks, scaler, timestamps |
| `data/processed/*.npz` | Windows for the original target sensor `773869` |
| `data/processed/multi/` | Windows for the 20 sweep sensors, plus `index.csv` |
| `src/prepare.py` | Builds windows for any sensor from the raw file |
| `src/data.py` | Loading the windows, converting back to mph |
| `src/metrics.py` | Masked MAE/RMSE/MAPE, per horizon, congestion and peak splits |
| `src/baselines.py`, `src/run_baselines.py` | Persistence and historical average |
| `src/model.py` | The transformer, used unchanged by both arms |
| `src/train.py`, `src/compare.py` | Single-sensor training and tables (section 1) |
| `src/train_multi.py` | The 20-sensor sweep and five-seed re-check (section 2) |
| `src/ksweep.py` | Number-of-neighbours sweep (sections 3 and 4) |
| `src/rolling.py` | Rolling-origin selection of k (section 4) |
| `src/tune.py` | Hyperparameter tuning for both arms (section 5) |
| `src/timing.py` | Training and inference time (section 6) |
| `data/processed/multi_col/` | The six core sensors with column-direction neighbours (section 7) |
| `src/shift.py` | Value of neighbours by period, without the transformer (section 8) |
| `src/model_v2.py`, `src/ablation.py` | TrafFormer additions (shortcut, time embeddings, spatio-temporal attention) and their ablation |
| `src/outage.py` | Neighbour-outage split and neighbour-dropout fix (section 9) |
| `src/demo.py`, `src/demo_train.py`, `notebooks/Demo.ipynb` | Live demo: saved models, forecast any test moment, plot |
| `src/diagram.py` | Architecture figures in `figures/` |
| `src/fig_gain_congestion.py` | Report Figure 2: gain from neighbours against congestion rate, 20 sensors |
| `scripts/` | Slurm job scripts and setup notes for UMD's Zaratan cluster; `zaratan_freeflow.sh` runs sections 3 to 5 at the nine extra free-flowing sensors |

## Running it

```sh
pip install -r requirements.txt

# Section 1: one sensor
python src/run_baselines.py
python src/train.py --dataset temporal --seeds 1 2 3
python src/train.py --dataset spatial  --seeds 1 2 3
python src/compare.py

# Sections 2 to 6: the six re-check sensors
S="716955 773012 717498 772140 717465 717608"
python src/train_multi.py                                    # all 20 sensors
python src/ksweep.py   --sensors $S --k 0 1 2 3 5 --seeds 1 2 3
python src/rolling.py  --sensors $S --k 0 1 2 3 5 --folds 4 --seeds 1 2
python src/tune.py     --sensors 717608 --seeds 1 2 --out tuning_717608.csv
python src/timing.py   --sensors 772140 717465 717608

# Section 7: column-direction neighbours
python src/prepare.py --direction column --k 5 --out multi_col --sensors $S
python src/train_multi.py --data-dir multi_col --seeds 1 2 3 4 5 --out recheck_col.csv

# Section 8: value of neighbours by period (seconds, no GPU)
python src/shift.py --horizon 12 --out shift_h12.csv
python src/shift.py --horizon 3  --out shift_h3.csv

# TrafFormer ablation (about 2 hours on a laptop GPU)
python src/ablation.py

# Section 9: outages and neighbour dropout (about 45 minutes)
python src/outage.py

# Live demo: train and save the demo models, then open notebooks/Demo.ipynb
python src/demo_train.py
python src/diagram.py

# Report Figure 2 (seconds)
python src/fig_gain_congestion.py
```

The extra free-flowing sensors in sections 3 to 5 come from
`sbatch scripts/zaratan_freeflow.sh` on Zaratan.

Everything runs on CUDA, Apple MPS or CPU, whichever is available. A single
training run takes about 20 seconds on a laptop GPU. Rolling origin takes about
17 minutes per sensor, and tuning about 75 minutes per sensor, so those two are
set up to run as job arrays on Zaratan (`scripts/ZARATAN.md`). On Zaratan, the
fractional A100 (`--gres=gpu:a100_1g.5gb:1` on `--partition=gpu`) schedules in
minutes, while the full-A100 queue can take weeks; this model needs well under
the 5 GB it provides.

## Two things every result here depends on

**Missing readings are excluded everywhere.** METR-LA records a dead sensor as
0 mph rather than as missing. Roughly 10% of the test targets and 28% of the
validation targets at sensor `773869` are outages. Every metric is computed
only over readings the mask marks as real, which is also what published work on
this dataset does, so our numbers are comparable to theirs.

**Errors are reported in mph, not standardized units**, using each sensor's
saved scaler (for `773869`, mean 57.06 mph and std 20.06 mph).

## Open items

- The direction result (section 7) rests on two fair comparisons per side. Running
  the column direction at more congested and free-flowing sensors would show
  whether it generalises.
- A model given both directions at once, or one that chooses direction by
  traffic state, might beat either. That is new work rather than a check.
- The congested side of sections 3 to 5 still rests on four sensors. The 20
  sensor sweep only had nine at or above 12% congested.
