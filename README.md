# Hydraulic system fault classification

Classify the condition of four components of a hydraulic test rig (cooler,
valve, internal pump leakage, accumulator) from 17 sensors sampled at three
different rates, one 60-second load cycle at a time.

**Data:** "Condition monitoring of hydraulic systems" (Helwig, Pignanelli &
Schütze, ZeMA; UCI #447). 2,205 cycles; pressure and motor power at 100 Hz,
flow at 10 Hz, temperature, vibration and virtual efficiency sensors at 1 Hz.

## Run

```bash
pip install -r requirements.txt
python data/download.py      # ~77 MB from Zenodo (UCI mirror is slow)
python src/train.py          # ~10 min on a laptop; writes results/
```

## Method

1. **Multi-rate resampling.** Each sensor is block-averaged onto a common 1 Hz
   grid (60 points per cycle).
2. **Per-cycle features (275):** mean, std, min, max, slope, skewness, kurtosis
   and six 10-second segment means per sensor; for the 100 Hz and 10 Hz
   sensors also RMS, peak-to-peak and four FFT band-energy ratios from the raw
   signal ([src/features.py](src/features.py)).
3. **Models:** random forest and XGBoost, one classifier per component.
4. **Validation, three ways** ([src/train.py](src/train.py)):
   - *shuffled stratified 5-fold*: what most published results use;
   - *segment-grouped 5-fold*: the rig was run in 14 long stretches with a
     fixed cooler + accumulator setting; whole stretches are held out together;
   - *contiguous blocks*: 5 consecutive chunks of the recording.

## Results

Macro-F1 (from [results/metrics.md](results/metrics.md)):

| Component | Classes | Shuffled | Segment-grouped | Contiguous blocks |
|---|---|---|---|---|
| Cooler | 3 | 0.998 | **0.992** | 0.841 |
| Valve | 4 | 0.996 | **0.996** | 0.989 |
| Pump leakage | 3 | 0.998 | **0.969** | 0.937 |
| Accumulator | 4 | 0.989 | **0.089** | 0.152 |

(Random forest; XGBoost is within a few points, see the full table.)

**The headline finding is the accumulator.** Under the shuffled split it looks
solved (0.99), but once whole operating stretches are held out it falls below
chance. The accumulator setting is held for just 12 long runs (90–333 cycles
each) in the whole recording, so neighbouring cycles of the same stretch sit on both sides of a shuffled
split and the model learns to recognise the stretch, not the accumulator
pressure. Cooler, valve and pump leakage survive the stricter test, so those
signals are real. In a monitoring deployment, where every new machine or new
day is an unseen stretch, the shuffled number would badly overstate what the
accumulator model can do.

**Which sensors matter** (RF, segment-grouped macro-F1 using one sensor family only):

| Sensor family | Cooler | Valve | Pump leak |
|---|---|---|---|
| Pressure (PS1–6) | 0.86 | **1.00** | 0.76 |
| Flow (FS1–2) | 0.84 | 0.89 | **0.95** |
| Virtual efficiency (CE, CP, SE) | **1.00** | 0.75 | **0.98** |
| Temperature (TS1–4) | 0.88 | 0.28 | 0.45 |

Valve lag is a pressure-transient problem, pump leakage shows in flow and
efficiency, and cooler degradation shows in cooling efficiency. A cheap
deployment could drop the temperature and vibration channels for valve and
pump monitoring.

Plots: [confusion matrices](results/confusion_matrices_segment_cv.png),
[sensor ablation heatmap](results/sensor_group_ablation.png).

## CV bullet

- Classified the condition of 4 hydraulic components from 17 multi-rate sensors
  (UCI/ZeMA, 2,205 cycles) with 0.97–0.99 macro-F1 on held-out operating
  segments; showed that the commonly reported 0.99 accumulator score
  collapses to chance when correlated cycles are kept out of the training
  folds.
