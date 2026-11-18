"""Data loading, labelling, scaling and windowing for NASA C-MAPSS FD001."""
from pathlib import Path

import numpy as np
import pandas as pd

PINK = "#E8447A"
INK = "#3A1C2B"
RUL_CAP = 125
WINDOW = 30
COLUMNS = (["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)]
           + [f"sensor_{i}" for i in range(1, 22)])


def find_file(root: Path, name: str) -> Path:
    """Locate a dataset file anywhere under root (the zip nests folders)."""
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}. Unzip the inner CMAPSSData.zip.")
    return hits[0]


def load_cmapss(path: Path) -> pd.DataFrame:
    """Read a space-separated C-MAPSS file and drop empty trailing columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    return df


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """RUL = engine's last cycle - current cycle, capped (piecewise-linear target)."""
    last = df.groupby("unit")["cycle"].transform("max")
    out = df.copy()
    out["rul"] = (last - df["cycle"]).clip(upper=cap).astype("float32")
    return out


def constant_columns(df: pd.DataFrame, candidates, tol: float = 1e-6):
    """Columns whose standard deviation is (numerically) zero in the given data."""
    return [c for c in candidates if df[c].std() <= tol]


def split_engines(units, val_frac: float = 0.2, seed: int = 42):
    """Hold out whole engines (not rows) so no engine's future leaks into training."""
    units = np.array(sorted(set(units)))
    rng = np.random.default_rng(seed)
    n_val = int(round(len(units) * val_frac))
    val = np.sort(rng.choice(units, size=n_val, replace=False))
    train = np.setdiff1d(units, val)
    return train.tolist(), val.tolist()


class MinMax:
    """Min-max scaler fitted on training rows only."""

    def fit(self, x: np.ndarray):
        self.lo = x.min(axis=0)
        span = x.max(axis=0) - self.lo
        self.span = np.where(span == 0, 1.0, span)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.lo) / self.span).astype("float32")


def pad_front(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Repeat the first row if an engine has fewer cycles than the window."""
    if len(x) >= window:
        return x
    return np.vstack([np.repeat(x[:1], window - len(x), axis=0), x])


def make_windows(df: pd.DataFrame, features, window: int = WINDOW):
    """All sliding windows per engine; target is the RUL at the window's last cycle."""
    xs, ys = [], []
    for _, g in df.groupby("unit", sort=True):
        x = pad_front(g[features].to_numpy("float32"), window)
        y = g["rul"].to_numpy("float32")
        y = np.concatenate([np.full(len(x) - len(y), y[0], "float32"), y])
        for end in range(window, len(x) + 1):
            xs.append(x[end - window:end])
            ys.append(y[end - 1])
    return np.stack(xs), np.array(ys, "float32")


def last_windows(df: pd.DataFrame, features, window: int = WINDOW):
    """Only the final window of each test engine, ordered by unit id."""
    units, xs = [], []
    for unit, g in df.groupby("unit", sort=True):
        xs.append(pad_front(g[features].to_numpy("float32"), window)[-window:])
        units.append(unit)
    return np.array(units), np.stack(xs)


def rmse(pred, true) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    ax.grid(alpha=0.25, color=INK, linewidth=0.5)
