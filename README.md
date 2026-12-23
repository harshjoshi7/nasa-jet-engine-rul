# Jet Engine Remaining Useful Life (NASA C-MAPSS FD001)

![Predicted vs true RUL for the 100 FD001 test engines](outputs/pred_vs_true.png)

An LSTM in PyTorch that reads the last 30 cycles of turbofan sensor data and predicts
how many cycles the engine has left before failure (remaining useful life, RUL).

**Result:** test RMSE **15.0 ± 0.4 cycles** on the 100 FD001 test engines (mean and standard
deviation over 10 seeds). **A random forest on simple window features does slightly better: 13.8 ± 0.6.**
The LSTM clearly beats linear regression (17.3) and a constant guess (41.8).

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
| Row order | rows sorted by unit and numeric cycle; duplicate (unit, cycle) rows and gaps in a unit's cycles are rejected (no filling) | windows must be in time order, one row per cycle |
| Constant sensors | detected from the 80 training engines only (std = 0): sensors 1, 5, 10, 16, 18, 19 dropped | they carry no information; validation engines are not looked at |
| Validation split | 20 of 100 training **engines** held out (by engine, not by row); overlap printed and asserted to be none | splitting rows would leak an engine's future into training |
| Scaling | min-max scaler fitted on the 80 training engines only, then applied to validation and test | no test statistics leak into training |
| Test input | only the **last** 30-cycle window of each test engine; exactly 100 predictions, test units checked to be 1..100 in the order of `RUL_FD001.txt` | that is the point at which the true RUL is given |

The operating settings are not used: FD001 has a single operating condition.

## Model

- 2-layer LSTM, hidden size 64, dropout 0.2, linear head on the last time step.
- Trained on RUL / 125, so targets are 0 to 1; predictions are multiplied back to cycles.
- MSE loss, Adam (lr 1e-3), batch 256, gradient clipping 1.0.
- Early stopping on validation RMSE (patience 10, max 80 epochs). The saved run (seed 42)
  used all 80 epochs and kept the best one (74, validation RMSE 13.43); the other nine seeds stopped
  after 23 to 50 epochs.
- Device: CUDA or Apple MPS if available, otherwise CPU.

## Results

Mean ± standard deviation over 10 seeds (42 and 1 to 9), 100 test engines, lower is better. Each seed
changes the engine split, the initial weights and the batch order. All models use the same training
engines and the same 30-cycle windows.

| Model | Test RMSE (cycles) | Range | RMSE, true RUL capped at 125 | PHM08 score |
|---|---|---|---|---|
| Random forest | **13.8 ± 0.6** | 13.1 to 15.0 | 12.5 ± 0.6 | **285 ± 31** |
| LSTM | 15.0 ± 0.4 | 14.6 to 15.7 | 13.6 ± 0.4 | 362 ± 31 |
| Linear regression | 17.3 ± 0.1 | 17.1 to 17.5 | 16.0 ± 0.1 | 463 ± 12 |
| Constant (mean training RUL) | 41.8 ± 0.04 | 41.8 to 41.9 | 40.5 ± 0.05 | 18,414 ± 580 |

- The random forest has the lower RMSE on 9 of 10 seeds. On this small, single-condition dataset the LSTM
  does not earn its extra complexity.
- The random forest (scikit-learn defaults, 100 trees) and the linear model see only the mean and slope of
  each sensor over the window. Neither was tuned, and nor was the LSTM.
- The PHM08 score (Saxena et al. 2008) adds `exp(-d/13) - 1` for early and `exp(d/10) - 1` for late
  predictions, with `d = predicted - true`, so late predictions cost more. A few large errors dominate it.
- The spread covers seeds only. All runs share the same 100 test engines, so it is not a confidence interval
  for other engines.

The charts, `metrics.json` and `test_predictions.csv` are from the single seed 42 run: test RMSE 14.78
(13.49 capped), PHM08 score 363.5.

**Correction, 22 December 2026.** This page used to report one run (seed 42, RMSE 14.77). Repeating it with 10
seeds showed that 4 of them (1, 3, 4 and 7) had learned nothing: they predicted the same life for every engine
(RMSE about 41.8). The network was trained on raw cycles, so its output had to climb from 0 to about 80 first,
and early stopping then ended the stuck runs. Training on RUL / 125 fixed this. The fault was noticed in the
test results; the fix was chosen using validation engines only. The random forest was ahead before and after it.

Published deep-learning results on FD001 commonly fall between about 12 and 18 RMSE
(for example, Zheng et al. 2017 report 16.14 for an LSTM), so this is a reasonable, not
exceptional, result. Those papers use their own splits and settings, so the comparison is approximate.

The predicted-vs-true chart rises with true RUL and flattens near ~115 for long-life engines;
that flattening is expected from the 125 cap. Two mid-life engines (45 and 67) are off by about
40 cycles, one early and one late.

![Test engine 49 trajectory](outputs/engine_49_trajectory.png)

Test engine 49 (the longest test history): the prediction stays flat near the cap while the
engine is healthy and starts to fall around cycle 170. It then swings up to about 40 cycles below
the true countdown (near cycle 215), then stays within 14 cycles of it over the last 40 cycles.

## Run it

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe train.py
```

To repeat the 10-seed comparison (about 8 minutes on a 24-thread CPU):

```powershell
.\.venv\Scripts\python.exe compare_seeds.py
```

macOS / Linux: same steps with `.venv/bin/python`.

Get the data first (dataset 6 of the NASA Prognostics Center of Excellence Data Set Repository). The NASA open-data copy is

```powershell
curl.exe -L --fail -o data\cmapss.zip "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
```

The earlier S3 link (`https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`) returned an AccessDenied XML page on 13 Dec 2026. The data.nasa.gov link above did not return a file in an automated check that day either. A failed download can still write an HTML or XML page under the `.zip` name, so check the file before unzipping:

```powershell
.\.venv\Scripts\python.exe -c "import utils; utils.check_cmapss_zip('data/cmapss.zip'); print('zip OK')"
```

Unzip it into `data/`, then unzip the inner `CMAPSSData.zip` too. `train.py` searches `data/`
for `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt`.

**Archive checksums (local copy, checked 13 Dec 2026).** These identify the files used for the results here; they say nothing about whether the download links currently work.

| File | SHA-256 |
|---|---|
| inner `CMAPSSData.zip` | `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` |
| outer download (`data/cmapss.zip`) | `c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2` |

### Input checks

Before any scaling or training, `train.py` stops with a message naming the file, engine, cycle and column if it finds:

- an engine id that is not a positive integer;
- a cycle that is not an integer, is repeated or leaves a gap;
- a setting or sensor value that is missing, not a number, or infinite;
- a column count that is not 26;
- an RUL file value that is not a finite, non-negative whole number.

Values are never imputed. The scaler and the window builder refuse non-finite values too.

Training stops on a non-finite loss, validation error or prediction, and when no epoch gives a valid checkpoint. Outputs are written to a staging folder and replace those in `--out` only after a complete run, so a failed run leaves an earlier model and its metrics untouched.

Outputs in `outputs/` (or `--out DIR`): `metrics.json` (RMSE, engine split, features, row and engine counts, training history), `test_predictions.csv` (per test engine: true RUL, prediction, signed error = predicted − true, so positive means late), `test_error_summary.json` (MAE, bias, error percentiles, counts beyond ±20 cycles, errors by true-RUL band),
`pred_vs_true.png`, `engine_49_trajectory.png`, `train_log.txt`. Model weights (`lstm_rul.pt`)
are written locally but not committed. `compare_seeds.py` writes `seed_comparison.csv` (every seed and
model) and `seed_comparison.json` (summary).

Package versions are pinned in `requirements.txt` (torch 2.7.1, numpy 2.2.6 and others)
because newer builds were blocked by Windows Smart App Control on the development machine;
newer versions should work elsewhere.

## Files

- `train.py` - training, evaluation and charts
- `compare_seeds.py` - trains 10 seeds and compares the LSTM with the three baselines
- `utils.py` - loading, RUL labels, constant-sensor detection, engine split, scaler, windows

## Limitations

- FD001 only (one operating condition, one fault mode). FD002-FD004 are harder.
- Simulated data, not real engine telemetry.
- Runs repeat exactly only with the same package versions and thread count; the results here used 4 CPU threads.

## Data citation

A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set",
NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

## Licence

MIT, see [LICENSE](LICENSE). It covers the code. NASA's C-MAPSS data, which are not included here, keep their own terms.
