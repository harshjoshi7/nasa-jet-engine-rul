# Jet Engine Remaining Useful Life (NASA C-MAPSS FD001)

![Predicted vs true RUL for the 100 FD001 test engines](outputs/pred_vs_true.png)

An LSTM in PyTorch that reads the last 30 cycles of turbofan sensor data and predicts
how many cycles the engine has left before failure (remaining useful life, RUL).

**Result:** test RMSE **14.77 cycles** on all 100 FD001 test engines
(13.13 cycles if the true RUL is also capped at 125). Single run, seed 42, CPU.

> Learning project. Not a flight-safety or maintenance tool.

## How it works

- NASA's C-MAPSS simulator ran turbofan engines from healthy to failure. Every cycle logs
  3 operating settings and 21 sensors.
- Training engines run until failure, so the label for each row is
  `RUL = last cycle - current cycle`, capped at 125. The cap is standard for this dataset:
  a healthy engine shows no degradation signal, so early-life RUL cannot be predicted from
  the sensors and is treated as a plateau.
- Test engines stop some time before failure; `RUL_FD001.txt` gives the true RUL at that point.
- The model is regression on a sliding window: 30 cycles x 15 sensors in, one number out.

```
window = sensors[engine][-30:]   # last 30 cycles
rul    = lstm(window)            # one number out
loss   = mse(rul, true_rul)
```

## Data handling (the leakage checks)

| Step | What is done | Why |
|---|---|---|
| Columns | `unit, cycle, setting_1..3, sensor_1..21`; empty trailing columns dropped | files are space separated with trailing spaces |
| Constant sensors | detected from training data (std = 0): sensors 1, 5, 10, 16, 18, 19 dropped | they carry no information |
| Validation split | 20 of 100 training **engines** held out (by engine, not by row); overlap printed and asserted to be none | splitting rows would leak an engine's future into training |
| Scaling | min-max scaler fitted on the 80 training engines only, then applied to validation and test | no test statistics leak into training |
| Test input | only the **last** 30-cycle window of each test engine; exactly 100 predictions (asserted) | that is the point at which the true RUL is given |

The operating settings are not used: FD001 has a single operating condition.

## Model

- 2-layer LSTM, hidden size 64, dropout 0.2, linear head on the last time step.
- MSE loss, Adam (lr 1e-3), batch 256, gradient clipping 1.0.
- Early stopping on validation RMSE (patience 10, max 80 epochs). In this run validation
  RMSE was still improving near epoch 80, so all 80 epochs ran and the best epoch
  (79, validation RMSE 14.08) was kept.
- Device: CUDA or Apple MPS if available, otherwise CPU.

## Results

| Metric | Value |
|---|---|
| Test RMSE vs `RUL_FD001.txt` | 14.77 cycles |
| Test RMSE vs true RUL capped at 125 | 13.13 cycles |
| Best validation RMSE (20 held-out engines) | 14.08 cycles |
| Test engines predicted | 100 |

Published deep-learning results on FD001 commonly fall between about 12 and 18 RMSE
(for example, Zheng et al. 2017 report 16.14 for an LSTM), so this is a reasonable, not
exceptional, result. One seed only: the number will move by roughly a
cycle or two with a different seed.

The predicted-vs-true chart rises with true RUL and flattens near ~115 for long-life engines;
that flattening is expected from the 125 cap. A few mid-life engines are over-predicted by
30+ cycles.

![Test engine 49 trajectory](outputs/engine_49_trajectory.png)

Test engine 49 (the longest test history): the prediction stays flat near the cap while the
engine is healthy, then tracks the true countdown once degradation appears around cycle 170.

## Run it

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe train.py
```

macOS / Linux: same steps with `.venv/bin/python`.

Get the data first (dataset 6 of the NASA Prognostics Center of Excellence Data Set Repository):

```powershell
curl.exe -L -o data\cmapss.zip "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
```

Unzip it into `data/`, then unzip the inner `CMAPSSData.zip` too. `train.py` searches `data/`
for `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt`.

Outputs in `outputs/`: `metrics.json` (RMSE, engine split, features, training history),
`pred_vs_true.png`, `engine_49_trajectory.png`, `train_log.txt`. Model weights (`lstm_rul.pt`)
are written locally but not committed.

Package versions are pinned in `requirements.txt` (torch 2.7.1, numpy 2.2.6 and others)
because newer builds were blocked by Windows Smart App Control on the development machine;
newer versions should work elsewhere.

## Files

- `train.py` - training, evaluation and charts
- `utils.py` - loading, RUL labels, constant-sensor detection, engine split, scaler, windows

## Limitations

- FD001 only (one operating condition, one fault mode). FD002-FD004 are harder.
- Simulated data, not real engine telemetry.
- RMSE only; the asymmetric PHM08 score (late predictions penalised more) is not reported.

## Data citation

A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set",
NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
