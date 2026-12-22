"""How much does the LSTM result depend on the seed, and does it beat simple models?

For every seed (engine split, initial weights and batch order all change) this trains the LSTM of
train.py and three baselines on the same engines and the same 30-cycle windows, and scores all of
them on the 100 FD001 test engines.

  constant       mean training RUL for every engine
  linear         linear regression on each sensor's mean and slope over the window
  random forest  scikit-learn defaults (100 trees) on the same mean and slope features

Usage:  python compare_seeds.py [--seeds 42 1 2 ...] [--jobs 4] [--epochs 80]
Writes outputs/seed_comparison.json and outputs/seed_comparison.csv; outputs/ is not changed otherwise.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import train as T
import utils as U

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]          # 42 is the run reported in outputs/metrics.json
METRICS = ["test_rmse", "test_rmse_capped_true", "phm08_score"]


def window_features(x: np.ndarray) -> np.ndarray:
    """Mean and least-squares slope per cycle of every sensor over the window: (n, 2 * sensors)."""
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2
    return np.hstack([x.mean(axis=1), np.einsum("t,ntf->nf", t, x) / (t @ t)])


def baselines(d: dict, seed: int) -> dict:
    """Test-set predictions of the baselines, fitted on the training engines only."""
    f_tr, f_te = window_features(d["x_tr"]), window_features(d["x_te"])
    return {"constant": np.full(len(f_te), d["y_tr"].mean()),
            "linear": LinearRegression().fit(f_tr, d["y_tr"]).predict(f_te),
            "random forest": RandomForestRegressor(random_state=seed, n_jobs=4).fit(f_tr, d["y_tr"]).predict(f_te)}


def scores(pred, true) -> dict:
    return {"test_rmse": U.rmse(pred, true), "test_rmse_capped_true": U.rmse(pred, np.minimum(true, U.RUL_CAP)),
            "phm08_score": U.phm08_score(pred, true)}


def train_lstm(seed: int, args, folder: Path) -> dict:
    """One full train.py run in its own process and folder."""
    out = folder / f"seed_{seed}"
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    r = subprocess.run([sys.executable, "train.py", "--data", args.data, "--epochs", str(args.epochs), "--seed", str(seed),
                        "--out", str(out)], cwd=Path(__file__).parent, env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"seed {seed} failed:\n{r.stderr[-2000:]}")
    m = json.loads((out / "metrics.json").read_text())
    print(f"seed {seed}: LSTM test RMSE {m['test_rmse']:.2f}, PHM08 {m['phm08_score']:.0f}, {m['epochs_run']} epochs", flush=True)
    p = pd.read_csv(out / "test_predictions.csv")
    return dict(scores(p["pred_rul"], p["true_rul"]), best_val_rmse=m["best_val_rmse"], epochs_run=m["epochs_run"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--jobs", type=int, default=4, help="LSTM runs at the same time (4 threads each)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        lstm = list(pool.map(lambda s: train_lstm(s, args, Path(tmp)), args.seeds))
    rows = []
    for seed, m in zip(args.seeds, lstm):
        rows.append({"seed": seed, "model": "LSTM", **m})
        d = T.prepare(args.data, seed)
        rows += [{"seed": seed, "model": k, **scores(p, d["true_rul"])} for k, p in baselines(d, seed).items()]
    df = pd.DataFrame(rows)
    summary = {k: {c: {"mean": float(g[c].mean()), "sd": float(g[c].std()), "min": float(g[c].min()), "max": float(g[c].max())}
                   for c in METRICS} for k, g in df.groupby("model", sort=False)}
    wide = {c: df.pivot(index="seed", columns="model", values=c) for c in METRICS}
    wins = {k: {c: int((w["LSTM"] < w[k]).sum()) for c, w in wide.items()} for k in summary if k != "LSTM"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "seed_comparison.csv", index=False, float_format="%.4f")
    (out / "seed_comparison.json").write_text(json.dumps(
        {"seeds": args.seeds, "max_epochs": args.epochs, "summary": summary, "seeds_where_lstm_is_better": wins}, indent=2))
    print(df.groupby("model", sort=False)[METRICS].agg(["mean", "std", "min", "max"]).round(2).to_string())
    print("Seeds where the LSTM is better:", wins)


if __name__ == "__main__":
    main()
