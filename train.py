"""Train an LSTM to predict remaining useful life (RUL) on NASA C-MAPSS FD001.

Usage:  python train.py [--data data] [--epochs 80] [--seed 42] [--out outputs]
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import utils as U

OUT = Path("outputs")


class RULNet(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x, device, batch=1024):
    """Predicted RUL in cycles (the network itself outputs RUL / RUL_CAP)."""
    model.eval()
    preds = [model(torch.from_numpy(x[i:i + batch]).to(device)).cpu().numpy()
             for i in range(0, len(x), batch)]
    out = np.concatenate(preds) * U.RUL_CAP
    if not np.isfinite(out).all():
        raise FloatingPointError(f"model produced {int((~np.isfinite(out)).sum())} non-finite predictions")
    return out


def fit(model, loader, x_va, y_va, device, epochs, patience, n_train):
    """Adam training with early stopping on validation RMSE. Stops with an error on a non-finite
    loss or validation RMSE, and if no epoch produced a valid checkpoint.

    The network is trained on RUL / RUL_CAP, so targets are 0 to 1. Trained on raw cycles, its output
    starts near 0 and some seeds never got past predicting the mean RUL for every engine."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb / U.RUL_CAP)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss in epoch {epoch}; no model saved")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        train_rmse = (total / n_train) ** 0.5 * U.RUL_CAP
        val_rmse = U.rmse(predict(model, x_va, device), y_va)
        if not (np.isfinite(train_rmse) and np.isfinite(val_rmse)):
            raise FloatingPointError(f"non-finite RMSE in epoch {epoch} (train {train_rmse}, val {val_rmse}); no model saved")
        history.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val_rmse})
        print(f"epoch {epoch:3d}  train RMSE {train_rmse:6.2f}  val RMSE {val_rmse:6.2f}")
        if val_rmse < best - 1e-3:
            best, wait = val_rmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}; best val RMSE {best:.2f}")
                break
    if best_state is None:
        raise RuntimeError("training produced no valid checkpoint; no model saved")
    return best, best_state, history


def prepare(root, seed):
    """Load the files, split the engines, scale on the training engines and build the windows."""
    root = Path(root)
    train_df = U.add_train_rul(U.load_cmapss(U.find_file(root, "train_FD001.txt")))
    test_df = U.load_cmapss(U.find_file(root, "test_FD001.txt"))
    true_rul = U.load_rul(U.find_file(root, "RUL_FD001.txt"))

    counts = {"train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
              "train_engines": int(train_df["unit"].nunique()), "test_engines": int(test_df["unit"].nunique()),
              "rul_lines": int(len(true_rul))}
    print(f"Rows: train {counts['train_rows']:,}, test {counts['test_rows']:,}; engines: train "
          f"{counts['train_engines']}, test {counts['test_engines']}; RUL file lines {counts['rul_lines']}")

    train_units, val_units = U.split_engines(train_df["unit"].unique(), 0.2, seed)
    overlap = set(train_units) & set(val_units)
    print(f"Train engines ({len(train_units)}): {train_units}")
    print(f"Validation engines ({len(val_units)}): {val_units}")
    print(f"Engines in both sets: {sorted(overlap) or 'none'}")
    assert not overlap

    tr = train_df[train_df["unit"].isin(train_units)].copy()
    va = train_df[train_df["unit"].isin(val_units)].copy()
    # Constant sensors and the scaler come from the training engines only (no validation data).
    sensors = [c for c in U.COLUMNS if c.startswith("sensor_")]
    dropped = U.constant_columns(tr, sensors)
    features = [c for c in sensors if c not in dropped]
    print(f"Constant sensors dropped (detected from the training engines): {dropped}")
    print(f"Features used ({len(features)}): {features}")
    scaler = U.MinMax().fit(tr[features].to_numpy("float32"))  # training rows only
    for df in (tr, va, test_df):
        df[features] = scaler.transform(df[features].to_numpy("float32"))

    x_tr, y_tr = U.make_windows(tr, features)
    x_va, y_va = U.make_windows(va, features)
    test_units, x_te = U.last_windows(test_df, features)
    U.check_test_alignment(test_units, true_rul)          # prediction i belongs to RUL line i
    assert len(x_te) == len(true_rul) == 100, (len(x_te), len(true_rul))
    print(f"Windows: train {x_tr.shape}, val {x_va.shape}, test {x_te.shape}")
    return {"x_tr": x_tr, "y_tr": y_tr, "x_va": x_va, "y_va": y_va, "x_te": x_te, "true_rul": true_rul,
            "test_df": test_df, "test_units": test_units, "features": features, "dropped": dropped,
            "train_units": train_units, "val_units": val_units, "counts": counts}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(OUT), help="output folder (default outputs)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    # ---- data -------------------------------------------------------------
    d = prepare(args.data, args.seed)
    x_tr, y_tr, x_va, y_va, x_te, true_rul = (d[k] for k in ("x_tr", "y_tr", "x_va", "y_va", "x_te", "true_rul"))
    test_df, test_units, features, dropped = (d[k] for k in ("test_df", "test_units", "features", "dropped"))
    train_units, val_units, counts = d["train_units"], d["val_units"], d["counts"]

    # ---- model ------------------------------------------------------------
    model = RULNet(len(features)).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
                        batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    best, best_state, history = fit(model, loader, x_va, y_va, device, args.epochs, args.patience, len(x_tr))
    model.load_state_dict(best_state)

    # ---- test -------------------------------------------------------------
    pred = predict(model, x_te, device)                 # raises on non-finite output
    # Outputs go to a staging folder and replace those in out_dir only after everything is
    # written, so a failed run leaves an earlier model and its metrics untouched.
    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir, out_dir = out_dir, Path(tempfile.mkdtemp(prefix=".staging-", dir=out_dir))
    try:
        torch.save(best_state, out_dir / "lstm_rul.pt")
        test_rmse = U.rmse(pred, true_rul)
        test_rmse_capped = U.rmse(pred, np.minimum(true_rul, U.RUL_CAP))
        print(f"\nTest predictions: {len(pred)}")
        print(f"Test RMSE (true RUL from RUL_FD001.txt): {test_rmse:.2f} cycles")
        print(f"Test RMSE (true RUL capped at {U.RUL_CAP}): {test_rmse_capped:.2f} cycles")
        phm08 = U.phm08_score(pred, true_rul)
        print(f"PHM08 score (true RUL): {phm08:.1f}")

        metrics = {
            "test_rmse": round(test_rmse, 3), "test_rmse_capped_true": round(test_rmse_capped, 3),
            "phm08_score": round(phm08, 3),
            "best_val_rmse": round(best, 3), "epochs_run": len(history),
            "n_test_engines": int(len(pred)), "features": features, "dropped_constant": dropped,
            "train_engines": train_units, "val_engines": val_units, "seed": args.seed,
            "device": str(device), "data_counts": counts, "history": history,
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        # Per-engine errors and their distribution, written separately from metrics.json.
        table, summary = U.error_report(test_units, pred, true_rul)
        table.to_csv(out_dir / "test_predictions.csv", index=False, float_format="%.4f")
        (out_dir / "test_error_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"MAE {summary['mae']:.2f}, mean error {summary['mean_error']:+.2f} (positive = late); "
              f"over-estimates > 20 cycles: {summary['overestimates_beyond_20']}, "
              f"under-estimates > 20 cycles: {summary['underestimates_beyond_20']}")

        # ---- charts -----------------------------------------------------------
        order = np.argsort(true_rul, kind="stable")
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(range(100), true_rul[order], color=U.INK, lw=2, label="True RUL")
        ax.scatter(range(100), pred[order], color=U.PINK, s=22, label="Predicted RUL", zorder=3)
        ax.set(xlabel="Test engine (sorted by true RUL)", ylabel="Remaining useful life (cycles)",
               title=f"FD001 test set: predicted vs true RUL  (RMSE {test_rmse:.1f} cycles)")
        ax.legend(frameon=False, labelcolor=U.INK)
        U.style_axes(ax)
        fig.tight_layout()
        fig.savefig(out_dir / "pred_vs_true.png", dpi=150)
        plt.close(fig)

        # One test engine across its whole recorded life (longest history).
        lengths = test_df.groupby("unit")["cycle"].max()
        unit = int(lengths.idxmax())
        g = test_df[test_df["unit"] == unit]
        x = U.pad_front(g[features].to_numpy("float32"))
        pad = len(x) - len(g)
        xs = np.stack([x[e - U.WINDOW:e] for e in range(U.WINDOW, len(x) + 1)])
        cycles = g["cycle"].to_numpy()[max(U.WINDOW - 1 - pad, 0):]
        final_true = float(true_rul[list(test_units).index(unit)])
        countdown = final_true + (g["cycle"].max() - cycles)
        traj = predict(model, xs, device)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(cycles, countdown, color=U.INK, lw=2, label="True countdown")
        ax.plot(cycles, np.minimum(countdown, U.RUL_CAP), color=U.INK, lw=1, ls="--",
                label=f"True countdown capped at {U.RUL_CAP}")
        ax.plot(cycles, traj, color=U.PINK, lw=2, label="Predicted RUL")
        ax.set(xlabel="Cycle", ylabel="Remaining useful life (cycles)",
               title=f"Test engine {unit}: predicted RUL over time")
        ax.legend(frameon=False, labelcolor=U.INK)
        U.style_axes(ax)
        fig.tight_layout()
        fig.savefig(out_dir / f"engine_{unit}_trajectory.png", dpi=150)
        plt.close(fig)
        for p in sorted(out_dir.iterdir()):
            os.replace(p, final_dir / p.name)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)   # staging folder only
    print(f"Saved charts, metrics and per-engine errors to {final_dir}/")


if __name__ == "__main__":
    main()
