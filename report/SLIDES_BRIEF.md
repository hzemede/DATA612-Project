# Brief for building the presentation slides

Paste this whole file into a new chat. It contains everything needed to build
the slide deck for the DATA612 Group 10 term project. Numbers below are final
unless marked PENDING.

## What to build

A slide deck for a graduate deep learning class (DATA/MSML 612, University of
Maryland). Audience: the instructor, a TA and classmates who know machine
learning but have not seen this project. Presenters: Ryan Kemajou and Helina
Zemede. Length: assume 10 to 12 minutes, about 12 to 14 slides, unless told
otherwise. The deck accompanies a written report, so it should tell the story
and show the key numbers, not reproduce every table.

Grading for the presentation is on clarity, correctness and whether the tables
and figures illustrate the novelty and the evaluation results. Typos cost
points.

Style rules:
- No em dashes anywhere. Use commas, colons, parentheses or separate sentences.
- One idea per slide. Numbers in tables, not in paragraphs.
- Be honest: the original hypothesis turned out to be wrong, and the deck should
  say so plainly. The value of the project is in finding out why.
- Lower error is better everywhere. Errors are mean absolute error (MAE) in
  miles per hour unless stated. "Gain" means how much lower the error is with
  neighbours than without, as a percentage of the without-neighbours error.
  Positive gain means neighbours helped, negative means they hurt.

## The project in one paragraph

We asked whether a road sensor forecasts traffic speed better when its model
also sees nearby sensors, and whether that help is largest during congestion.
We trained one transformer in two ways, one seeing only the target sensor and
one also seeing its five nearest neighbours, and compared them on METR-LA, a
public dataset of 207 Los Angeles highway sensors. At the first sensor we tried,
neighbours cut error by 10%, most of all during congestion, which matched the
hypothesis. Across 20 sensors the picture reversed: neighbours help at
free-flowing sensors (about 5% on average) and make forecasts worse at congested
ones (5% to 30%). We then tested every explanation we could: too many
neighbours, dishonest model selection, bad hyperparameters, the wrong neighbours,
and a change in the data over time. The losses at congested sensors come from
two sources: the default neighbours are taken from the wrong direction of the
road network, and the relationship between a congested sensor and its
neighbours shifted between the training months and the test month, so no
validation scheme could see it coming.

## The data

- METR-LA: 207 loop detectors on Los Angeles highways, average speed every 5
  minutes, March 1 to June 27, 2012. About 34,000 time steps per sensor.
- A directed adjacency matrix says how strongly each sensor connects to each
  other sensor along the road network. Neighbours are the k most strongly
  connected sensors.
- Missing readings are stored as 0 mph. We mask them out of every loss and every
  metric. About 10% of test targets at the first sensor are missing.
- Chronological split, never shuffled: train March 1 to May 23 (70%),
  validation May 23 to June 10 (15%), test June 10 to 27 (15%).
- Each example: the last 60 minutes (12 readings) in, the next 60 minutes
  (12 readings) out.
- Congestion is defined as speed below 45 mph.
- Standardization is fitted on training data only.

## The model and the fair comparison

- Encoder-only transformer built on PyTorch's TransformerEncoder: d_model 64,
  4 heads, 2 layers, sinusoidal positional encoding, about 167,000 parameters.
- Two arms, identical except the input channels: "target only" sees the target
  sensor's last hour; "plus neighbours" also sees its five neighbours. The arms
  differ by 320 parameters, so any difference in accuracy comes from the
  neighbour information and not from model size.
- Loss: masked MAE. Optimizer: Adam. Early stopping on validation. Several
  random seeds per model, and paired tests across seeds for significance.
- Baselines: persistence (speed stays what it is now) and historical average
  (the usual speed for this weekday and time).
- Metrics: MAE, RMSE, running time, as promised in the proposal, plus slices by
  congestion, peak hours and horizon.

## Results, in the order the story unfolds

### 1. One sensor (773869): the hypothesis looked right

Three seeds per model, test set.

| Model | MAE | RMSE | MAE 15 min | MAE 30 min | MAE 60 min |
| --- | --- | --- | --- | --- | --- |
| Persistence | 3.970 | 9.557 | 2.847 | 3.844 | 5.660 |
| Historical average | 3.602 | 7.113 | 3.603 | 3.602 | 3.600 |
| Transformer, target only | 3.408 | 8.634 | 2.502 | 3.406 | 4.652 |
| Transformer, plus 5 neighbours | 3.057 | 7.445 | 2.346 | 3.028 | 3.942 |

Gain 10.3% (p < 0.0001). Gain by slice: congested 13.7%, free flow 8.4%,
weekday peak 14.9%, off peak 8.7%, 60 minutes ahead 15.3%, 15 minutes ahead
6.3%. During congestion the target-only transformer (14.80) was worse than
persistence (13.24); only the neighbour model beat it.

Important caveat: this sensor was the first column of the data file, not a
deliberate choice, and it is congested only 7.7% of the time.

### 2. Twenty sensors: the result reverses with congestion

Sensors sampled evenly across the congestion range, chosen by congestion rate
only, never by outcome.

| Group | Sensors | Neighbours win at | Mean gain |
| --- | --- | --- | --- |
| Below 12% congested | 11 | 9 | +4.0% |
| 12% congested or more | 9 | 4 | -5.6% |
| All 20 | 20 | 13 | -0.037 mph (p = 0.64, no effect) |

Correlation between congestion rate and gain: Pearson r = -0.51, p = 0.023.

Six sensors re-run at five seeds; every result is significant:

| Sensor | Congested | Gain | p |
| --- | --- | --- | --- |
| 716955 | 73.2% | -5.8% | < 0.0001 |
| 773012 | 43.6% | -23.5% | < 0.0001 |
| 717498 | 26.2% | -24.1% | 0.003 |
| 772140 | 18.4% | -16.6% | 0.0006 |
| 717465 | 10.1% | +11.6% | < 0.0001 |
| 717608 | 6.8% | +10.9% | < 0.0001 |

These six are the core sensors for the rest of the study. This is the key
figure of the deck: a scatter of gain (y) against congestion rate (x), one dot
per sensor, with the zero line drawn; the dots slope downward through zero.

### 3. Number of neighbours (k = 0, 1, 2, 3, 5)

At congested sensors one neighbour is usually best and five is often the worst
choice. Example, sensor 773012: k=0 3.81, k=1 3.66, k=5 4.68. At free-flowing
sensors more neighbours keep helping. Even at the best k per sensor (an upper
bound, since it peeks at test), congested sensors gain at most a few percent
(716955 +0.8%, 773012 +3.9%, 772140 +2.4%, 717498 -19.9%) while free-flowing
ones gain +11.5% and +11.7%.

Across all eleven free-flowing sensors, with k chosen honestly on validation:
neighbours help at 10 of 11, mean +4.2% (p = 0.02).

### 4. Validation ranks the choices backwards at congested sensors

Choosing k on validation (the honest procedure) picked k=5 at the congested
sensors, where k=5 is the worst choice on test. Agreement is the Spearman
correlation between how validation and test rank the five values of k (+1 same
order, -1 reversed). Regret is how much worse (mph) the validation pick is than
the best k on test.

| Sensor | Congested | Agreement, single window | Agreement, rolling origin | Regret, single | Regret, rolling |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73% | -0.50 | -0.90 | 0.33 | 0.09 |
| 773012 | 44% | -0.90 | -0.60 | 0.99 | 0.98 |
| 717498 | 26% | -0.50 | -0.70 | 0.89 | 0.47 |
| 772140 | 18% | +0.50 | -0.30 | 0.00 | 0.26 |
| 717465 | 10% | +0.90 | +1.00 | 0.00 | 0.00 |
| 717608 | 7% | +1.00 | +1.00 | 0.00 | 0.00 |

Two fixes were tried. Splitting the validation window so that one half drives
early stopping and the other half picks k removed a bias toward wider models and
halved the regret, but left the congested sensors backwards. Rolling-origin
validation (four successive validation periods, each trained on everything
before it) did not fix it either: total congested regret fell only from 2.20 to
1.79 mph. All four rolling folds at every congested sensor preferred more
neighbours; the test month preferred fewer. Across eleven free-flowing sensors,
rolling origin was worse than a single window (mean agreement +0.07 against
+0.74; total regret 0.76 against 0.38 mph) at four times the cost.

### 5. Hyperparameter tuning does not rescue the neighbours

54 configurations per arm (d_model 32/64/128, layers 1/2/4, learning rate
3e-4/1e-3/3e-3, batch 128/256), two seeds each, both arms tuned with the same
budget, each picking its own best on validation, test read once.

| Sensor | Congested | Untuned gain | Tuned target only | Tuned plus neighbours | Tuned gain | Best case |
| --- | --- | --- | --- | --- | --- | --- |
| 716955 | 73% | -5.6% | 5.474 | 5.744 | -4.9% | -4.9% |
| 773012 | 44% | -22.2% | 3.658 | 4.281 | -17.0% | -15.8% |
| 717498 | 26% | -16.3% | 4.448 | 5.788 | -30.1% | -13.1% |
| 772140 | 18% | -14.1% | 3.876 | 4.663 | -20.3% | -3.9% |
| 717465 | 10% | +11.0% | 3.731 | 3.298 | +11.6% | +11.7% |
| 717608 | 7% | +11.2% | 2.915 | 2.593 | +11.1% | +11.5% |

"Best case" compares each arm's best configuration on test (a diagnostic, never
used for selection). No setting in the grid lets neighbours win at a congested
sensor.

Across all eleven free-flowing sensors, tuned against tuned: mean gain +4.7%,
median +3.5%, neighbours help at 10 of 11, p = 0.005. The gain is +6.6% at
sensors congested 5% to 12% of the time and +1.4% below 5%.

### 6. Running time does not separate the models

0.798 s per epoch with neighbours against 0.796 s without; 167,756 against
167,116 parameters; inference about 0.007 ms per window for both, so all 207
sensors can be forecast in a few milliseconds. Accuracy is the only difference.

### 7. Direction: the other side of the adjacency matrix

The adjacency matrix is directed. Taking neighbours by column instead of by row
gives a different set (no overlap at five of six sensors). Same model, five
seeds. Two sensors have only 2 and 1 column neighbours, so they are compared
with the row direction at the same count.

| Sensor | Congested | Column neighbours | Column gain | p | Row gain, same count |
| --- | --- | --- | --- | --- | --- |
| 716955 | 73% | 2 | -2.2% | 0.03 | -2.4% |
| 773012 | 44% | 1 | +1.5% | 0.57 | +3.9% |
| 717498 | 26% | 5 | +2.5% | 0.002 | -19.9% |
| 772140 | 18% | 5 | +3.7% | 0.004 | -17.7% |
| 717465 | 10% | 5 | -11.2% | 0.04 | +11.5% |
| 717608 | 7% | 5 | +8.2% | 0.0005 | +11.2% |

At the two congested sensors with a fair comparison, switching direction turns
an 18 to 20% loss into a small significant gain. At free-flowing sensors the row
direction is better. No single direction is best everywhere. Intuition:
congestion propagates upstream, so the sensors that predict a congested road's
future sit on one side of it.

### 8. The relationship shifted over time

A ridge regression (no neural network, no randomness) fit on the first half of
each period and scored on the second half, with and without neighbours, at the
60-minute horizon. The number is how much neighbours helped the linear model in
that period.

| Sensor | Congested | Train (Mar 1 to May 23) | Validation (May 23 to Jun 10) | Test (Jun 10 to 27) |
| --- | --- | --- | --- | --- |
| 716955 | 73% | +1.3% | +0.6% | -0.9% |
| 773012 | 44% | -8.9% | -10.2% | -36.1% |
| 717498 | 26% | +9.6% | +1.7% | -3.6% |
| 772140 | 18% | +4.4% | +1.3% | -4.2% |
| 717465 | 10% | -0.9% | -4.8% | +1.1% |
| 717608 | 7% | -0.8% | -7.9% | +0.7% |

At all four congested sensors neighbours are worth the least in the test month,
and at three the sign flips; not so at the free-flowing sensors. Limits: at 15
and 30 minutes ahead the free-flowing sensors also lose value in June, so part
of the shift is general; the linear model sees no neighbour gain in free flow
where the transformer does; plain correlation between sensors barely changes,
so what shifts is the predictive relationship; the test period is only 17 days.

### 9. An improved architecture, adapted from TrafFormer

We added three ideas from TrafFormer (Tedjopurnomo, Choudhury and Qin,
arXiv:2302.12388, 2023), a transformer for the same dataset, one at a time,
each version keeping the ones before: v1 a shortcut (predict the change from
the current speed), v2 learned time-of-day and day-of-week embeddings, v3
spatio-temporal attention (one token per sensor and time step, so attention can
pick or ignore individual neighbours). Both arms get every addition; the arms
still differ by 320 parameters. Six core sensors, five seeds.

Mean test MAE over the six sensors (mph):

| Version | Target only | Plus neighbours |
| --- | --- | --- |
| v0 original | 4.065 | 4.453 |
| v1 + shortcut | 4.061 | 4.216 |
| v2 + time embedding | 3.790 | 4.103 |
| v3 + spatio-temporal attention | 3.809 | 3.968 |

Gain from neighbours, original (v0) against full model (v3):

| Sensor | Congested | v0 gain | v3 gain |
| --- | --- | --- | --- |
| 716955 | 73% | -5.4% | -2.7% |
| 773012 | 44% | -22.2% | -4.9% (n.s.) |
| 717498 | 26% | -26.7% | -9.7% |
| 772140 | 18% | -18.8% | -6.4% |
| 717465 | 10% | +10.9% | -0.3% (n.s.) |
| 717608 | 7% | +11.7% | +1.0% (n.s.) |

Findings:
- Error falls for both arms: -6.3% target only, -10.9% with neighbours.
- The time embedding is the biggest single improvement (as in TrafFormer's own
  ablation), mostly at 60 minutes ahead (5.32 to 4.58 mph target only).
- Once the model knows the time of day, the free-flow gain from neighbours
  disappears. In free flow, neighbours were mostly telling the model where it
  was in the daily pattern; a clock does that more cheaply.
- Spatio-temporal attention shrinks the congested losses to about a third
  (mean -17.4% to -5.7%) but does not reverse them. Smarter attention narrows
  the gap; it does not fix the direction or the June shift.
- It costs about 3.4 times the training time.
- Best model at four of six sensors: target only with time embeddings.

Plain-language line: "Once the model has a clock, the neighbours have much
less to tell it."

## Compute

UMD's Zaratan HPC cluster (Slurm job arrays, one sensor per task) for the long
runs: rolling origin, tuning, nine extra free-flow sensors. A fractional A100
slice (gpu:a100_1g.5gb) scheduled in minutes while the full-A100 queue was two
weeks. Shorter runs on an Apple laptop GPU. Code: Python, PyTorch, NumPy,
pandas, scikit-learn, h5py. Repository: github.com/hzemede/DATA612-Project.

## Suggested slide sequence

1. Title, names, course.
2. The question, with the intuition (a neighbour warns you about a jam before it
   reaches you) and the hypothesis (help should be largest during congestion).
3. Data: METR-LA, the split, masking of 0 mph outages, windows.
4. Method: one transformer, two inputs, 320 parameters apart; baselines.
5. Result 1: one sensor, 10.3%, biggest during congestion. "Hypothesis
   confirmed?"
6. Result 2: twenty sensors, the scatter plot of gain against congestion. "No."
7. Why? Candidate explanations as a checklist: too many neighbours, unfair
   selection, bad settings, wrong neighbours, change over time.
8. Fewer neighbours and honest selection: helps a little, validation backwards
   at congested sensors (the agreement table, compact).
9. Tuning: no setting wins at congested sensors; free flow +4.7% over 11
   sensors.
10. Direction: the other side of the matrix turns -19% into +3% at congested
    sensors.
11. Time shift: June is different at congested sensors (the period table).
12. Improved architecture: the four-version table, then the v0 vs v3 gain
    table. Message: a clock replaces neighbours in free flow; attention narrows
    but does not reverse congested losses.
13. Conclusions: what we found, stated plainly; the hypothesis was wrong and why.
14. Limitations and future work; contributions; AI use acknowledgement.

## Plain-language phrasings that worked

- Training, validation, test = homework, practice quiz, final exam. The exam is
  opened once.
- Five neighbours shouting at once can be worse than one friend telling you the
  road ahead is blocked.
- Validation ranked the options backwards: what the practice quiz called best
  was worst on the exam.
- All four rolling folds agreed with each other and disagreed with June. The
  problem was not which practice quiz we used; June was different.
- The default neighbours were not wrong in general; they were wrong for
  congested roads.

## What the deck must not do

- Do not compare our MAE numbers with published METR-LA papers. Those forecast
  all 207 sensors jointly and report different horizons; ours are single-sensor.
- Do not claim the time shift is proven. Say the evidence supports it, with the
  limits above.
- Do not round the hypothesis into a success. The honest arc is the point.
