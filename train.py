"""Train an LSTM to predict remaining useful life (RUL) on NASA C-MAPSS FD001.

Usage:  python train.py [--data data] [--epochs 80] [--seed 42]
"""
import argparse
import json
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
    model.eval()
    preds = [model(torch.from_numpy(x[i:i + batch]).to(device)).cpu().numpy()
             for i in range(0, len(x), batch)]
    return np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OUT.mkdir(exist_ok=True)
    device = pick_device()
    print(f"Device: {device}")

    # ---- data -------------------------------------------------------------
    root = Path(args.data)
    train_df = U.add_train_rul(U.load_cmapss(U.find_file(root, "train_FD001.txt")))
    test_df = U.load_cmapss(U.find_file(root, "test_FD001.txt"))
    true_rul = np.loadtxt(U.find_file(root, "RUL_FD001.txt"), dtype="float32").reshape(-1)

    sensors = [c for c in U.COLUMNS if c.startswith("sensor_")]
    dropped = U.constant_columns(train_df, sensors)
    features = [c for c in sensors if c not in dropped]
    print(f"Constant sensors dropped (detected from data): {dropped}")
    print(f"Features used ({len(features)}): {features}")

    train_units, val_units = U.split_engines(train_df["unit"].unique(), 0.2, args.seed)
    overlap = set(train_units) & set(val_units)
    print(f"Train engines ({len(train_units)}): {train_units}")
    print(f"Validation engines ({len(val_units)}): {val_units}")
    print(f"Engines in both sets: {sorted(overlap) or 'none'}")
    assert not overlap

    tr = train_df[train_df["unit"].isin(train_units)].copy()
    va = train_df[train_df["unit"].isin(val_units)].copy()
    scaler = U.MinMax().fit(tr[features].to_numpy("float32"))  # training rows only
    for df in (tr, va, test_df):
        df[features] = scaler.transform(df[features].to_numpy("float32"))

    x_tr, y_tr = U.make_windows(tr, features)
    x_va, y_va = U.make_windows(va, features)
    test_units, x_te = U.last_windows(test_df, features)
    assert len(x_te) == len(true_rul) == 100, (len(x_te), len(true_rul))
    print(f"Windows: train {x_tr.shape}, val {x_va.shape}, test {x_te.shape}")

    # ---- model ------------------------------------------------------------
    model = RULNet(len(features)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
                        batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        train_rmse = (total / len(x_tr)) ** 0.5
        val_rmse = U.rmse(predict(model, x_va, device), y_va)
        history.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val_rmse})
        print(f"epoch {epoch:3d}  train RMSE {train_rmse:6.2f}  val RMSE {val_rmse:6.2f}")
        if val_rmse < best - 1e-3:
            best, wait = val_rmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}; best val RMSE {best:.2f}")
                break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT / "lstm_rul.pt")

    # ---- test -------------------------------------------------------------
    pred = predict(model, x_te, device)
    test_rmse = U.rmse(pred, true_rul)
    test_rmse_capped = U.rmse(pred, np.minimum(true_rul, U.RUL_CAP))
    print(f"\nTest predictions: {len(pred)}")
    print(f"Test RMSE (true RUL from RUL_FD001.txt): {test_rmse:.2f} cycles")
    print(f"Test RMSE (true RUL capped at {U.RUL_CAP}): {test_rmse_capped:.2f} cycles")

    metrics = {
        "test_rmse": round(test_rmse, 3), "test_rmse_capped_true": round(test_rmse_capped, 3),
        "best_val_rmse": round(best, 3), "epochs_run": len(history),
        "n_test_engines": int(len(pred)), "features": features, "dropped_constant": dropped,
        "train_engines": train_units, "val_engines": val_units, "seed": args.seed,
        "device": str(device), "history": history,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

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
    fig.savefig(OUT / "pred_vs_true.png", dpi=150)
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
    fig.savefig(OUT / f"engine_{unit}_trajectory.png", dpi=150)
    plt.close(fig)
    print(f"Saved charts and metrics to {OUT}/")


if __name__ == "__main__":
    main()
