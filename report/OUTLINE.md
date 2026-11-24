# Final report outline

DATA612 Group 10. Due **December 3, 2026**.

Sections follow the course's final report guidelines. Page limit and template
are not specified there; this assumes about 8 pages plus references.

Grading: data prep 10, NN design 25, clean reproducible code 20, high
performance 25, paper and presentation 10, references 10.

Working title: *Do Neighbouring Sensors Help? Spatial Context for Transformer
Traffic Forecasting on METR-LA*

Owners: **R** = Ryan, **H** = Helina, **R+H** = both. Numbers in brackets point
to the README section that holds the results.

---

## 1. Abstract (R+H, write last, about 150 words)

- Question: do neighbouring sensors improve short-horizon forecasting, and is the
  gain largest during congestion?
- Method: one transformer, two input sets, fair comparison across 20 sensors.
- Findings: about +4.7% at free-flowing sensors (10 of 11); losses of 5 to 30%
  at congested sensors with default neighbours; the other adjacency direction
  removes the loss at the two congested sensors where it could be tested fairly;
  evidence of a time shift at congested sensors.
- One-line takeaway: the hypothesis was wrong, and why it was wrong is the result.

## 2. Problem Statement (H, about 0.75 page) [required section]

- Why traffic forecasting matters: routing, traffic management, road capacity
  (reuse the proposal's Significance section).
- Intuition: congestion spreads between connected roads, so neighbours should
  warn a sensor about change before it arrives.
- Research question, both halves, stated exactly as in the proposal.
- Summary of contributions, as 3 or 4 bullets.

## 3. Related Work (H, about 0.75 page) [required section; rubric item 6, 10 points]

- METR-LA and the standard benchmark setup: Li et al., *Diffusion Convolutional
  Recurrent Neural Network* (DCRNN), ICLR 2018, which introduced the dataset.
- Graph-based spatial models: STGCN (Yu et al., IJCAI 2018), Graph WaveNet
  (Wu et al., IJCAI 2019), GMAN (Zheng et al., AAAI 2020).
- Transformers: Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- How we differ: those models use the whole network at once. We isolate the
  question of neighbour information with a controlled two-arm comparison, which
  is what lets us see where it helps and where it hurts.
- Do not quote accuracy numbers from these papers unless checked against the
  paper itself; our single-sensor setup is not directly comparable to their
  whole-network results anyway.

## 4. Data (H, about 1 page) [rubric item 1, 10 points: show how much data was processed and curated]

- METR-LA: 207 sensors, 5-minute speeds, March 1 to June 27, 2012; directed
  adjacency matrix.
- Missing readings recorded as 0 mph; masks; about 10% of test targets at the
  original sensor are outages. All metrics exclude them.
- Chronological 70/15/15 split with dates (train to May 23, validation to
  June 10, test June 10 to 27), and why time order and not random.
- Standardization fitted on training data only.
- Sliding windows: 12 steps (60 min) in, 12 steps out.
- Congestion definition: below 45 mph.
- Sensor sampling for the multi-sensor study: 20 sensors spread evenly over the
  congestion range, chosen by congestion rate and never by outcome.
- **Figure 1:** speed over one week at a congested and a free-flowing sensor
  (from the EDA notebook).

## 5. Architecture and its Significance (R, about 1 page) [required section; rubric item 2, 25 points]

- Model: encoder-only transformer built on PyTorch's `nn.TransformerEncoder`,
  sinusoidal positional encoding, about 167k parameters. Both arms identical
  except the input channels (320 parameter difference).
- Baselines: persistence and historical average.
- Training: masked MAE loss, Adam, early stopping, multiple seeds, paired tests.
- Evaluation: MAE, RMSE, running time (the three metrics the proposal named);
  slices by congestion, peak hours and horizon.
- Selection without touching test: validation split into a stopping half and a
  selection half; rolling-origin validation as an alternative.
- Hyperparameter grid: 54 configurations, both arms tuned with the same budget.
- Compute: Zaratan job arrays on fractional A100 slices; laptop GPU for the rest.
- **Figure 2:** diagram of the two arms (same model, different inputs).

## 6. Evaluation Results (R, about 3 pages) [required section; rubric item 4, 25 points]

Each subsection: one table or figure, two or three sentences of what it shows.

1. **One sensor** [README 1]: Table of baselines and both arms at 773869;
   +10.3%, largest in congestion, at peak and at 60 minutes.
2. **Twenty sensors** [README 2]: the result does not generalise as stated.
   **Figure 3:** gain against congestion rate, one dot per sensor
   (`results/multi_sensor.csv`). This is the key figure of the report.
3. **Number of neighbours** [README 3]: fewer is better at congested sensors.
4. **Selection** [README 4]: validation ranks k backwards at congested
   sensors; rolling origin does not fix it and does worse in free flow.
5. **Tuning** [README 5]: tuned vs tuned table; free flow +4.7% across 11
   sensors; best-case diagnostic shows no setting wins at congested sensors.
6. **Running time** [README 6]: one short paragraph, no table needed.
7. **Direction** [README 7]: the row-vs-column table.
8. **Time shift** [README 8]: the linear-gain-by-period table, with its limits.

## 7. Discussion (R, about 1 page)

- Why the hypothesis failed: wrong neighbours at congested sensors (direction)
  and a time shift between training months and June.
- Why validation could not see it: every validation period predates the shift.
- What the free-flow result means: a modest, reliable gain, largest at
  moderately busy roads.
- Practical lesson for anyone forecasting time series: test on the future,
  never mix periods, check results across many units before trusting one.

## 8. Limitations / Future Scope (R+H, about 0.5 page) [required section]

- Four months of data: no seasons or holidays in training. A longer dataset or
  calendar features would address the shift directly.
- Direction finding rests on two fair comparisons per side.
- Congested side of the tuning and k sweep rests on four sensors.
- Future: a model given both directions, or one that chooses by traffic state;
  a blocked split with gaps between weeks as a diagnostic for the time shift.

## 9. Changes from the proposal (R, a short paragraph)

Graders compare against the proposal, so state these plainly:

- The proposal planned to adapt a published transformer implementation. We built
  the model directly on PyTorch's transformer modules instead, which kept both
  arms provably identical.
- The proposal listed neighbour distance as a tuning parameter. We varied the
  number of neighbours and their direction in the adjacency matrix instead.
- Added beyond the proposal: the 20-sensor study, rolling-origin validation,
  the direction comparison and the time-shift analysis.

## 10. AI use statement (R+H)

The syllabus permits generative AI only for brainstorming, refining research
questions, finding information, drafting outlines and checking grammar and
style. It does **not** permit AI for completing group projects, and any use must
be documented. How AI use in this project should be described, and whether it
is acceptable, needs to be settled with the instructor before submission.

## 11. Group members, contributions, tools, source code [required]

- Names of the group members. The guidelines say 3 to 5 students; the group
  has 2, so confirm this was approved when the proposal was accepted.
- Each member's achieved contribution (the proposal's table still says TBD).
- Implementation tools: Python, PyTorch, NumPy, pandas, scikit-learn, h5py,
  Matplotlib, UMD Zaratan (Slurm).
- Source code and data: link to github.com/hzemede/DATA612-Project.
  Rubric item 3 (20 points) rewards reproducing results with no extra work, so
  check that a fresh clone runs from the README alone.

## References

Li et al. 2018 (DCRNN, METR-LA), Vaswani et al. 2017, Yu et al. 2018 (STGCN),
Wu et al. 2019 (Graph WaveNet), Zheng et al. 2020 (GMAN), PyTorch, the Kaggle
copy of METR-LA linked in the proposal. Verify every entry against the paper
before submitting.

---

## Schedule

| Dates | Goal |
| --- | --- |
| Nov 24 to 26 | Outline agreed with Helina; figures 1 to 3 made |
| Nov 26 to 29 | First drafts of each person's sections (Thanksgiving Nov 26) |
| Nov 30 to Dec 1 | Merge, edit into one voice, abstract, AI statement |
| Dec 2 | Final read, references checked, export |
| **Dec 3** | Submit |
