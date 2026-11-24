# Do Neighbouring Sensors Help? Spatial Context for Transformer Traffic Forecasting on METR-LA

DATA/MSML 612, Group 10. Ryan Kemajou and Helina Zemede. University of Maryland, December 2026.

Source code and data: https://github.com/hzemede/DATA612-Project

> Draft status. Sections marked **[H]** are Helina's and are given here as
> structured notes to write from, not finished prose. Sections marked **[R]** are
> drafted.
> Every number below is in the README or a results CSV; check the citation list
> against the papers before submitting.

---

## Abstract [R+H, revise last]

Traffic congestion propagates along connected roads, so a sensor's forecast should improve when its model can also see nearby sensors, and the improvement should be largest during congestion. We tested this on METR-LA, a public dataset of 207 Los Angeles highway sensors, with a controlled comparison: one encoder-only transformer trained two ways, seeing only the target sensor or also its five nearest neighbours, differing by 320 parameters. At the first sensor tried, neighbours lowered mean absolute error by 10.3%, most of all during congestion. Across 20 sensors sampled over the congestion range, the effect reversed: neighbours help at free-flowing sensors (mean gain 4.7% across eleven sensors after tuning both arms, p = 0.005) and worsen forecasts at congested ones by 5% to 30%. Varying the number of neighbours, splitting validation, rolling-origin validation and hyperparameter tuning of both arms did not remove the congested losses; validation ranked the candidate models backwards exactly where congestion is common. Two causes account for the losses. Neighbours taken from the other direction of the directed adjacency matrix turn an 18 to 20% loss into a small significant gain at the two congested sensors where the comparison is fair, and a model-free analysis shows the predictive value of neighbours at congested sensors falling to its lowest in the test month. The hypothesis as stated was wrong, and the study shows where neighbour information helps, where it hurts, and why a standard validation protocol cannot tell the difference in advance. An ablation of three components adapted from TrafFormer lowers error for both arms, mostly through time-of-day embeddings, and shows that once the model knows the time of day, the free-flow gain from neighbours disappears while spatio-temporal attention shrinks but does not remove the congested losses.

## 1. Problem Statement [H]

Write from these points, in this order:

- Why forecasting matters: route planning, traffic management, capacity decisions (reuse the proposal's Significance paragraph, tightened).
- The physical intuition: a slowdown at one location reaches nearby locations later, so nearby sensors carry early warning. Rush-hour and event patterns compound this.
- The research question, exactly as proposed: *Does using neighbouring sensors to forecast traffic improve forecasting accuracy, specifically during peak congestion periods?*
- Why a transformer: attention can weight the time steps (and, with the extension in Section 4.5, the sensors) that matter most for the forecast.
- Contributions, as bullets:
  1. A controlled two-arm comparison that isolates the value of neighbour information from model capacity.
  2. Evidence across 20 sensors that the value of neighbours falls with congestion, the opposite of the hypothesis.
  3. A diagnosis of the congested losses: adjacency direction and a shift in the neighbour relationship over time, with the finding that single-window and rolling-origin validation both rank candidates backwards at congested sensors.
  4. An ablation of three architectural additions adapted from TrafFormer, showing that time-of-day information supplies most of what neighbours added in free flow.

## 2. Related Work [H]

Write about one paragraph per group. Verify every citation against the paper.

- **The dataset and the standard benchmark.** METR-LA was introduced as a forecasting benchmark by Li et al. [1] with DCRNN, which pairs a diffusion convolution over the road graph with a recurrent encoder-decoder. Nearly all later work uses their 70/10/20 chronological split and masked metrics.
- **Graph-based spatial models.** STGCN [2] uses graph convolutions with gated temporal convolutions; Graph WaveNet [3] learns an adaptive adjacency matrix alongside the given one; GMAN [4] applies spatial and temporal attention with a gated fusion. These models forecast all sensors jointly and treat the spatial structure as a given input.
- **Transformers for sequences and for traffic.** Vaswani et al. [5] introduced the attention-only encoder we build on. TrafFormer [6] applies an encoder-only transformer to METR-LA for 6- to 24-hour forecasts, adding learned time-of-day and day-of-week embeddings and a spatio-temporal attention that attends over sensors and time steps together; its ablation finds the time embeddings the most valuable component. Section 4.5 adapts these three ideas.
- **How this project differs.** Prior work asks how well a spatial model forecasts the whole network. We ask a narrower question with a controlled design: holding the model fixed, what does neighbour information add at a single target, and does the answer depend on how congested that target is. That design is what exposes the congestion-dependent reversal and the validation failure, which network-wide averages hide.

## 3. Data [H]

Rubric item 1 is graded on the amount of data collected, processed and curated, so state quantities.

- **Source.** METR-LA [1]: 207 loop detectors on Los Angeles County highways, average speed at 5-minute resolution, March 1 to June 27, 2012; 34,272 time steps per sensor, about 7.1 million readings in all. A directed adjacency matrix of 207 by 207 road-network distances accompanies it.
- **Missing data.** Outages are stored as 0 mph; 12.6% of all readings are missing [6]. A boolean mask marks each reading as real or missing, and every loss and metric is computed over real readings only. At the first target sensor, about 10% of test targets and 28% of validation targets are outages. Windows whose entire target hour is missing (about 8% of test windows) are dropped.
- **Split.** Chronological, never shuffled: training March 1 to May 23 (70%), validation May 23 to June 10 (15%), test June 10 to 27 (15%). Standardization (mean 57.06 mph, std 20.06 mph at sensor 773869) is fitted on training rows only.
- **Windows.** Sliding windows of 12 input steps (60 minutes) and 12 output steps (60 minutes), advanced 5 minutes at a time: 23,967 training, 5,118 validation and 5,118 test windows per sensor.
- **Neighbours.** The k most strongly connected sensors by adjacency weight, by row of the matrix (and by column in Section 5.7).
- **Sensor sampling.** For the multi-sensor study, 20 target sensors spread evenly across the congestion range (2% to 73% of readings below 45 mph), chosen by congestion rate and never by outcome. Windows for all 20 (and for the column-direction neighbours of six) are built by `src/prepare.py` from the raw file and committed under `data/processed/`.
- **Figure 1.** One week of speed at a congested sensor (716955) and a free-flowing one (717608), with outages shaded. [Make from the EDA notebook.]

## 4. Architecture and its Significance [R]

### 4.1 The two-arm design

The experiment is a controlled comparison. One model, `TrafficTransformer`, is trained in two arms that differ only in their input channels:

- **Target only.** The target sensor's last 60 minutes: 12 steps, each a standardized speed and its mask bit.
- **Plus neighbours.** The same, plus the five nearest neighbours: 12 steps of six speeds and six mask bits.

Everything else is identical: architecture, width, depth, loss, optimizer, early-stopping rule, seeds and evaluation windows. The arms differ by 320 parameters out of about 167,000 (the extra columns of the input projection), so a difference in accuracy is attributable to the neighbour information and not to capacity.

### 4.2 The transformer

An encoder-only transformer built on PyTorch's `nn.TransformerEncoder`: a linear projection of each time step's channels to d_model = 64, fixed sinusoidal positional encoding over the 12 steps, two pre-norm encoder layers with 4 heads and a feed-forward width of 128, dropout 0.1, and a head that flattens the 12 encoded steps and maps them through a 128-unit ReLU layer to the 12 output steps. All 12 horizons are predicted at once, with no autoregressive decoding, so errors do not compound across the hour.

### 4.3 Training and selection

Loss is masked mean absolute error over real target readings. MAE rather than MSE because speeds have heavy tails during congestion and squared error lets a few transitions dominate the gradient (TrafFormer's ablation reaches the same trade-off [6]). Adam, learning rate 1e-3, batch 256, gradient clipping at 5, up to 60 epochs with early stopping (patience 8). Every reported number is a mean over seeds (three at the first sensor, two in sweeps, five in re-checks), and gains are tested with a paired t-test across seeds.

The validation period is split chronologically into two halves: the first drives early stopping, the second is the only score used to choose between models. Using one score for both biases selection toward wider models, because a stopping score is a minimum over epochs and a wider model has more chances at a low one (Section 5.4).

### 4.4 Baselines and metrics

Persistence (the current speed holds for the next hour) and historical average (the mean speed for this weekday and 5-minute slot over the training period). Metrics are MAE and RMSE in mph on real test readings, overall and at 15, 30 and 60 minutes; MAE on congested (below 45 mph) against free-flow readings and on weekday peak against off-peak hours; and running time, measured as seconds per training epoch and milliseconds per inference window after a warm-up pass.

### 4.5 Three additions adapted from TrafFormer

The base model has three limitations that the results in Section 5 make relevant. It blends the target and its neighbours into one vector per time step before attention, so attention runs over time only and the model cannot attend to one neighbour and ignore another. It has no information about time of day or day of week. And it predicts absolute speed rather than the change from the current speed. TrafFormer [6], an encoder-only transformer applied to the same dataset, addresses all three, and its ablation finds the time embeddings to be its most valuable component.

We adapt the three ideas in `src/model_v2.py` and add them one at a time, each version including the ones before it, for both arms, at the six core sensors with five seeds:

- **v0, original.** The model above, re-run inside the ablation so every row shares one code path.
- **v1, + shortcut.** The output is added to the last real reading of the target sensor, so the network predicts the change from now (TrafFormer's residual connection).
- **v2, + time embeddings.** Learned embeddings for the 288 five-minute slots of the day and the 7 days of the week, added to every input step.
- **v3, + spatio-temporal attention.** One token per (sensor, time step), each carrying a speed, a mask bit, a positional encoding, the time embeddings and a learned sensor embedding; attention runs over all 72 tokens; the head reads the 12 target-sensor tokens. With this, the two arms differ only in the sensor embedding table (320 parameters), and the model can select or discount individual neighbours.

The ablation asks two questions. Does each addition lower error, and does attention that can choose between neighbours remove the losses at congested sensors that Section 5 documents. The time embeddings add 18,880 parameters to both arms equally; the results are in Section 5.9.

### 4.6 Significance

The novelty is not a larger model. It is a design that turns a modelling question into a measurable one, and then follows the measurements: a two-arm comparison with a 320-parameter difference, a selection protocol that never touches test, a sensor sample chosen by congestion rate rather than outcome, and a sequence of controlled checks (neighbour count, validation protocol, tuning budget, adjacency direction, period analysis) that together locate why the hypothesis fails. The adapted TrafFormer components then test whether an architecture that can attend across sensors changes the answer.

## 5. Evaluation Results [R]

All errors are MAE in mph on real test readings unless stated. Gain is the relative reduction in MAE from adding neighbours; negative gain means neighbours hurt.

### 5.1 One sensor

**Table 1.** Sensor 773869 with five neighbours, three seeds.

| Model | MAE | RMSE | MAE 15 min | MAE 30 min | MAE 60 min |
| --- | --- | --- | --- | --- | --- |
| Persistence | 3.970 | 9.557 | 2.847 | 3.844 | 5.660 |
| Historical average | 3.602 | 7.113 | 3.603 | 3.602 | 3.600 |
| Transformer, target only | 3.408 | 8.634 | 2.502 | 3.406 | 4.652 |
| Transformer, plus 5 neighbours | **3.057** | **7.445** | **2.346** | **3.028** | **3.942** |

Both transformers beat both baselines overall. Neighbours lower MAE by 0.35 mph, or 10.3% (paired across seeds, p < 0.0001). The gain is largest where the hypothesis predicted: 13.7% on congested readings against 8.4% in free flow, 14.9% at weekday peak against 8.7% off peak, and 15.3% at 60 minutes against 6.3% at 15. On congested readings the target-only transformer (14.80) is worse than persistence (13.24); only the neighbour model beats it. This sensor is the first column of the data file, not a deliberate choice, and it is congested 7.7% of the time.

### 5.2 Twenty sensors

**Table 2.** The same comparison at 20 sensors sampled across the congestion range, two seeds each (`results/multi_sensor.csv`).

| Group | Sensors | Neighbours win at | Mean gain |
| --- | --- | --- | --- |
| Below 12% congested | 11 | 9 | +4.0% |
| 12% congested or more | 9 | 4 | -5.6% |
| All | 20 | 13 | -0.037 mph (p = 0.64) |

Averaged over sensors there is no effect, and the gain falls with congestion (Pearson r = -0.51, p = 0.023). **Figure 2** plots gain against congestion rate, one point per sensor. Six sensors re-run at five seeds confirm the pattern; every result is individually significant (Table 3). These six are used for the rest of the study.

**Table 3.** Five-seed re-check (`results/recheck.csv`).

| Sensor | Congested | Target only | Plus neighbours | Gain | p |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73.2% | 5.475 | 5.792 | -5.8% | < 0.0001 |
| 773012 | 43.6% | 3.813 | 4.707 | -23.5% | < 0.0001 |
| 717498 | 26.2% | 4.463 | 5.538 | -24.1% | 0.003 |
| 772140 | 18.4% | 3.896 | 4.542 | -16.6% | 0.0006 |
| 717465 | 10.1% | 3.733 | 3.301 | +11.6% | < 0.0001 |
| 717608 | 6.8% | 2.913 | 2.596 | +10.9% | < 0.0001 |

### 5.3 Number of neighbours

Sweeping k over 0, 1, 2, 3 and 5 at the six sensors, three seeds (`results/ksweep.csv`), one neighbour is usually best at congested sensors and five is often the worst choice (773012: 3.81 at k=0, 3.66 at k=1, 4.68 at k=5), while free-flowing sensors keep improving with more neighbours. At the best k per sensor, chosen on test and therefore an upper bound, congested sensors gain +0.8% (716955, p = 0.32), +3.9% (773012, p = 0.15), +2.4% (772140, p = 0.04) and -19.9% (717498, worse at every k); the free-flowing sensors gain +11.5% and +11.7% (p = 0.0001). Across all eleven free-flowing sensors with k chosen on validation, neighbours help at 10 of 11, mean +4.2% (p = 0.02).

### 5.4 Model selection

Choosing k on validation selected k=5 at five of six sensors, including every congested one, where k=5 is the worst choice on test. Two causes were identified. First, a validation score used for early stopping is a minimum over epochs and flatters wider models; the mean test-minus-validation gap grew from 0.62 mph at k=0 to 1.23 mph at k=5. Splitting validation into a stopping half and a selection half (Section 4.3) halved the selection regret. Second, and not fixable by re-slicing, the validation period does not resemble the test period at congested sensors.

**Table 4.** Rank agreement (Spearman correlation between the validation and test orderings of the five values of k) and regret (mph lost by taking the validation pick instead of the test-best k), under the split single window (`results/ksweep_splitval.csv`) and under rolling-origin validation with four expanding folds (`results/rolling.csv`).

| Sensor | Congested | Agreement, single | Agreement, rolling | Regret, single | Regret, rolling |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73% | -0.50 | -0.90 | 0.33 | 0.09 |
| 773012 | 44% | -0.90 | -0.60 | 0.99 | 0.98 |
| 717498 | 26% | -0.50 | -0.70 | 0.89 | 0.47 |
| 772140 | 18% | +0.50 | -0.30 | 0.00 | 0.26 |
| 717465 | 10% | +0.90 | +1.00 | 0.00 | 0.00 |
| 717608 | 7% | +1.00 | +1.00 | 0.00 | 0.00 |

Rolling origin leaves the congested sensors ranked backwards; total congested regret falls only from 2.20 to 1.79 mph. All four folds at every congested sensor prefer more neighbours and the test month prefers fewer, so the failure is not one unlucky validation slice. Across eleven free-flowing sensors rolling origin is worse than the single window (mean agreement +0.07 against +0.74; total regret 0.76 against 0.38 mph) at four times the training cost.

### 5.5 Hyperparameter tuning

**Table 5.** 54 configurations per arm (d_model 32/64/128, layers 1/2/4, learning rate 3e-4/1e-3/3e-3, batch 128/256), two seeds, each arm picking its own best on the selection half of validation, test read once (`results/tuning_*.csv`). Best case compares each arm's best configuration on test; it is a diagnostic, never used for selection.

| Sensor | Congested | Untuned gain | Tuned target only | Tuned plus neighbours | Tuned gain | Best case |
| --- | --- | --- | --- | --- | --- | --- |
| 716955 | 73% | -5.6% | 5.474 | 5.744 | -4.9% | -4.9% |
| 773012 | 44% | -22.2% | 3.658 | 4.281 | -17.0% | -15.8% |
| 717498 | 26% | -16.3% | 4.448 | 5.788 | -30.1% | -13.1% |
| 772140 | 18% | -14.1% | 3.876 | 4.663 | -20.3% | -3.9% |
| 717465 | 10% | +11.0% | 3.731 | 3.298 | **+11.6%** | +11.7% |
| 717608 | 7% | +11.2% | 2.915 | 2.593 | **+11.1%** | +11.5% |

No configuration in the grid lets neighbours win at a congested sensor, so the losses are not a matter of settings. Tuning on validation enlarges two of them, because validation is unreliable there (Section 5.4).

**Table 6.** All eleven free-flowing sensors, tuned against tuned (`results/freeflow_summary.csv`).

| Measure | Mean gain | Median | Neighbours help at | p |
| --- | --- | --- | --- | --- |
| Tuned vs tuned | +4.7% | +3.5% | 10 of 11 | 0.005 |
| Best case | +4.8% | +4.2% | 10 of 11 | 0.005 |

The two original free-flowing sensors are the top of the range. The gain is +6.6% at sensors congested 5% to 12% of the time and +1.4% below 5%; three of the four lowest-gain sensors also have only two or three neighbours in the adjacency matrix.

### 5.6 Running time

**Table 7.** Apple M-series laptop GPU, mean over three sensors (`results/timing.csv`).

| | Target only | Plus neighbours |
| --- | --- | --- |
| Parameters | 167,116 | 167,756 |
| Seconds per epoch | 0.796 | 0.798 |
| Inference, ms per window | 0.0074 | 0.0064 |

Cost per epoch is identical within noise, as the 0.4% parameter difference predicts. Total training time differs only through how many epochs early stopping allows, which varies by sensor in both directions. Inference for all 207 sensors would take a few milliseconds, so running time places no constraint on either model and accuracy is the only distinguishing metric.

### 5.7 Adjacency direction

The adjacency matrix is directed, and all results above take neighbours by row. Taking them by column gives a different set: no overlap at five of six sensors. **Table 8** repeats the five-seed comparison with column neighbours (`results/recheck_col.csv`). Sensors 716955 and 773012 have only two and one column neighbours, so they are compared against the row direction at the same count from the k sweep.

| Sensor | Congested | Column neighbours | Column gain | p | Row gain, same count |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73% | 2 | -2.2% | 0.03 | -2.4% |
| 773012 | 44% | 1 | +1.5% | 0.57 | +3.9% |
| 717498 | 26% | 5 | **+2.5%** | 0.002 | **-19.9%** |
| 772140 | 18% | 5 | **+3.7%** | 0.004 | **-17.7%** |
| 717465 | 10% | 5 | -11.2% | 0.04 | +11.5% |
| 717608 | 7% | 5 | +8.2% | 0.0005 | +11.2% |

At the two congested sensors with a fair comparison, switching direction turns an 18 to 20% loss into a small, significant gain. At free-flowing sensors the row direction is better, by a wide margin at 717465. The congested losses in Sections 5.2 to 5.5 are therefore partly a matter of which neighbours were used, and no single direction is best everywhere. This rests on two sensors per side.

### 5.8 Shift over time

To test whether the neighbour relationship changes between periods without depending on how any network was trained, a ridge regression on 12 lags was fit on the first half of each period and scored on the second half, with and without neighbours (`src/shift.py`). **Table 9** gives the linear model's gain from neighbours at the 60-minute horizon (`results/shift_h12.csv`).

| Sensor | Congested | Train (Mar 1 to May 23) | Validation (May 23 to Jun 10) | Test (Jun 10 to 27) |
| --- | --- | --- | --- | --- |
| 716955 | 73% | +1.3% | +0.6% | **-0.9%** |
| 773012 | 44% | -8.9% | -10.2% | **-36.1%** |
| 717498 | 26% | +9.6% | +1.7% | **-3.6%** |
| 772140 | 18% | +4.4% | +1.3% | **-4.2%** |
| 717465 | 10% | -0.9% | -4.8% | +1.1% |
| 717608 | 7% | -0.8% | -7.9% | +0.7% |

At all four congested sensors neighbours are worth the least in the test month, and at three the sign flips; the free-flowing sensors show no such drop. This supports the explanation of Section 5.4, with limits. At 15 and 30 minutes the free-flowing sensors also lose value in June (`results/shift_h3.csv`), so part of the shift is general. The linear model finds no neighbour gain in free flow where the transformer finds a clear one. Plain correlation between a sensor and its neighbours barely changes between periods; what shifts is the predictive relationship. And the test period is 17 days.

### 5.9 Ablation of the adapted architecture

**Table 10** gives test MAE (mph) for each version and arm, mean of five seeds, with the gain from neighbours and its paired t-test p-value (`results/ablation_summary.csv`). Each version includes the additions above it. Bold marks the lowest error at each sensor.

| Sensor | Congested | Version | Target only | Plus neighbours | Gain | p |
| --- | --- | --- | --- | --- | --- | --- |
| 716955 | 73% | v0 original | 5.483 | 5.781 | -5.4% | 0.001 |
| | | v1 + shortcut | 5.744 | 5.929 | -3.2% | <0.001 |
| | | v2 + time embedding | **5.331** | 5.648 | -5.9% | 0.002 |
| | | v3 + spatio-temporal attention | 5.354 | 5.499 | -2.7% | 0.006 |
| 773012 | 44% | v0 | 3.826 | 4.676 | -22.2% | <0.001 |
| | | v1 | 3.559 | **2.969** | +16.6% | 0.006 |
| | | v2 | 3.914 | 3.523 | +10.0% | 0.03 |
| | | v3 | 3.957 | 4.151 | -4.9% | 0.16 |
| 717498 | 26% | v0 | 4.473 | 5.667 | -26.7% | 0.03 |
| | | v1 | 4.454 | 6.206 | -39.4% | 0.05 |
| | | v2 | 4.212 | 5.318 | -26.3% | 0.13 |
| | | v3 | **4.206** | 4.616 | -9.7% | 0.02 |
| 772140 | 18% | v0 | 3.911 | 4.648 | -18.8% | 0.03 |
| | | v1 | 3.900 | 4.155 | -6.5% | 0.004 |
| | | v2 | **3.496** | 4.118 | -17.8% | 0.01 |
| | | v3 | 3.506 | 3.732 | -6.4% | 0.05 |
| 717465 | 10% | v0 | 3.739 | 3.332 | +10.9% | <0.001 |
| | | v1 | 3.766 | 3.377 | +10.3% | <0.001 |
| | | v2 | 3.181 | **3.153** | +0.9% | 0.51 |
| | | v3 | 3.153 | 3.162 | -0.3% | 0.74 |
| 717608 | 7% | v0 | 2.956 | 2.611 | +11.7% | <0.001 |
| | | v1 | 2.943 | 2.657 | +9.7% | <0.001 |
| | | v2 | **2.609** | 2.857 | -9.5% | 0.08 |
| | | v3 | 2.675 | 2.648 | +1.0% | 0.50 |
| **Mean, 6 sensors** | | v0 | 4.065 | 4.453 | | |
| | | v3 | 3.809 | 3.968 | | |

**Which additions help.** Averaged over the six sensors, the full model lowers error by 6.3% for the target-only arm (4.065 to 3.809) and by 10.9% for the neighbour arm (4.453 to 3.968). Almost all of the target-only improvement comes from the time embeddings (4.061 to 3.790), and most of it at the long horizon: 60-minute MAE falls from 5.32 to 4.58. This matches TrafFormer's ablation, where the time embeddings were also the most valuable component [6]. The shortcut changes little on its own: the neighbour arm's mean falls (4.453 to 4.216), but almost entirely because of one sensor, 773012, and its error rises at four of the six. Spatio-temporal attention helps only the neighbour arm (4.103 to 3.968), as expected, since with one sensor there is nothing to attend across; it costs about 3.4 times the training time (87 against 26 seconds per run).

**What changes about neighbours.** In free flow, the 10 to 12% gain from neighbours at 717465 and 717608 survives the shortcut but disappears once the model is given time of day (v2 and v3: -9.5% to +1.0%, none significant). The target-only model with a clock does as well as the neighbour model without one. Much of what neighbours added in free flow was therefore information about the daily pattern, which a time embedding supplies more cheaply. At the four congested sensors, spatio-temporal attention shrinks the losses from a mean of -17.4% at v0 to -5.7% at v3 (716955 -5.4% to -2.7%, 717498 -26.7% to -9.7%, 772140 -18.8% to -6.4%), but at no congested sensor does the best neighbour model beat the best target-only model except 773012, where the v1 neighbour model is best (2.969) and the sign of the gain flips three times across four versions. That instability is the pattern of Sections 5.2 to 5.5 again. The best model at four of six sensors is a target-only model with time embeddings (v2 or v3); at 717465 the v2 neighbour model and the v3 target-only model tie (3.153). Attention able to select neighbours narrows the gap at congested sensors; it does not reverse it.

## 6. Discussion [R]

The hypothesis predicted that neighbour information would be most valuable during congestion. At the first sensor it appeared so, and that sensor turned out to be free-flowing. Across sensors the value of neighbours falls as congestion rises, and with the default neighbours it turns negative at every sensor congested more than about 15% of the time. Two findings account for this. The adjacency matrix is directed, and at the congested sensors where it can be tested fairly, the other direction is the useful one; congestion propagates upstream, so the sensors that predict a congested road's future lie on one side of it. And the predictive relationship between a congested sensor and its neighbours in June differs from the three months before it, which is why every validation protocol built from those months, including rolling origin, ranked the candidates backwards. Neither tuning nor a different validation scheme can fix a shift that has not yet happened when the model is selected.

The free-flow result is modest and reliable: a 4 to 5% gain, largest at moderately busy roads and near zero on nearly empty ones, where there is little to warn about. The ablation qualifies it: once the model is given time of day, the gain from neighbours at the two free-flowing core sensors falls to zero, so in free flow neighbours mainly stood in for knowledge of the daily pattern. Spatio-temporal attention, which lets the model weight individual neighbours, shrinks the congested losses to about a third but does not remove them, consistent with the explanation that the useful neighbours lie in the other direction and that the relationship shifts in June.

For practitioners the lessons are procedural as much as architectural. A single-sensor result, however significant, is one draw; the reversal appeared only when sensors were sampled across the congestion range by a criterion unrelated to the outcome. Model selection must never read the test set, and even an honest validation score can be systematically wrong when the validation period does not resemble deployment conditions. Both are visible in this study only because each step was measured rather than assumed.

## 7. Limitations and Future Scope [R+H]

- **Four months of data.** Training never sees a summer or a holiday, and the test month is the first stretch of June. The shift in Section 5.8 is consistent with seasonal change. A longer dataset (PEMS-BAY covers five months; multi-year loop data exists) or calendar features would address it directly.
- **Sample sizes.** The direction result rests on two fair comparisons per side; the congested side of the k sweep and tuning rests on four sensors; the 20-sensor sweep contained nine sensors at or above 12% congestion.
- **Single-target design.** Forecasting each sensor separately isolates the question but forgoes the shared representation that network-wide models exploit, so our absolute errors are not comparable with published whole-network results on this dataset.
- **Future work.** A model given both adjacency directions, or one that selects direction by traffic state; a blocked time-series split with gaps between weeks as a diagnostic for the shift; the time-embedding and spatio-temporal attention variants of Section 4.5 at the full 20 sensors; and the k sweep for the column direction.

## 8. Changes from the Proposal [R]

The proposal planned to adapt a published transformer implementation. The base model was built directly on PyTorch's transformer modules, which kept the two arms provably identical; the published implementation adapted is TrafFormer [6], whose three main ideas form the ablation of Section 4.5. The proposal listed neighbour distance as a tuning parameter; the number of neighbours and the direction of adjacency were varied instead, which proved more informative. The 20-sensor study, rolling-origin validation, the direction comparison and the period analysis were added beyond the proposal because the first results required them.

## 9. Use of AI Tools [R+H]

An AI coding assistant (Claude, Anthropic) was used throughout for writing and debugging the experiment code, analysis scripts and cluster job scripts, for drafting the README and this report, and for explaining methods. The authors designed the study, chose every experiment, ran every job, and checked every number in this report against the result files. The instructor confirmed by email on November 24, 2026 that this use is acceptable under the course's current practice. [Confirm the wording with Helina.]

## 10. Team Members and Contributions [R+H]

| Component | Owner |
| --- | --- |
| Data acquisition, EDA, cleaning, masks, scaler, sliding windows (notebook) | Helina Zemede |
| Generalised preprocessing for arbitrary sensors (`prepare.py`) | Ryan Kemajou |
| Transformer model, both arms; baselines; metrics | Ryan Kemajou |
| Multi-sensor, k sweep, validation, rolling origin, tuning, timing | Ryan Kemajou |
| Direction and period analyses; TrafFormer adaptation and ablation | Ryan Kemajou |
| Zaratan job setup and runs | Ryan Kemajou |
| Report: Sections 1 to 3 | Helina Zemede |
| Report: Sections 4 to 9; README | Ryan Kemajou |
| Presentation | Both |

[Confirm with Helina before submitting.]

**Implementation tools.** Python 3.9/3.10, PyTorch 2.0, NumPy, pandas, SciPy, scikit-learn, h5py, Matplotlib; Slurm on the UMD Zaratan cluster (A100 MIG slices); Apple MPS for laptop runs.

## References

[1] Y. Li, R. Yu, C. Shahabi and Y. Liu. Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting. *ICLR*, 2018.

[2] B. Yu, H. Yin and Z. Zhu. Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting. *IJCAI*, 2018.

[3] Z. Wu, S. Pan, G. Long, J. Jiang and C. Zhang. Graph WaveNet for Deep Spatial-Temporal Graph Modeling. *IJCAI*, 2019.

[4] C. Zheng, X. Fan, C. Wang and J. Qi. GMAN: A Graph Multi-Attention Network for Traffic Prediction. *AAAI*, 2020.

[5] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser and I. Polosukhin. Attention Is All You Need. *NeurIPS*, 2017.

[6] D. A. Tedjopurnomo, F. M. Choudhury and A. K. Qin. TrafFormer: A Transformer Model for Predicting Long-term Traffic. *arXiv:2302.12388*, 2023.

[7] A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*, 2019.

[8] METR-LA dataset, Kaggle mirror: https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset
