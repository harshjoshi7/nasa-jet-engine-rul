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


DATA_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"   # NASA open-data copy of CMAPSSData.zip


def check_cmapss_zip(path: Path) -> list:
    """Check that a downloaded file is the C-MAPSS zip and not an HTML/XML error page saved
    under a .zip name (a failed download still writes a file). Returns the member names,
    including those of a nested CMAPSSData.zip."""
    import io
    import zipfile
    path = Path(path)
    head = path.read_bytes()[:512]
    text = head.lstrip().lower()
    if text.startswith((b"<!doctype", b"<html", b"<?xml", b"<error", b"{")):
        raise ValueError(f"{path.name} is an HTML/XML/JSON page, not a zip (failed download?): "
                         f"{head[:120].decode('utf-8', 'replace')!r}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path.name} is not a zip file")
    names = []
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"{path.name}: corrupt member {bad}")
        for n in z.namelist():
            names.append(n)
            if n.lower().endswith("cmapssdata.zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                    names += [f"{n}/{m}" for m in inner.namelist()]
    need = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
    missing = [f for f in need if not any(n.endswith(f) for n in names)]
    if missing:
        raise ValueError(f"{path.name} does not contain {missing}")
    return names


def order_cycles(df: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    """Sort by unit and numeric cycle and check the time index. Windows assume one row per
    cycle, so duplicate (unit, cycle) rows and gaps in a unit's cycles are rejected (gap
    policy: no interpolation or filling; fix the data instead)."""
    cyc = pd.to_numeric(df["cycle"], errors="coerce")
    if cyc.isna().any() or (cyc != np.round(cyc)).any():
        raise ValueError(f"{name}: cycle must be an integer number")
    out = df.assign(cycle=cyc.astype("int64")).sort_values(["unit", "cycle"], kind="stable")
    dup = out.duplicated(["unit", "cycle"], keep=False)
    if dup.any():
        bad = out.loc[dup, ["unit", "cycle"]].drop_duplicates().head(5).values.tolist()
        raise ValueError(f"{name}: duplicate (unit, cycle) rows, e.g. {bad}")
    step = out.groupby("unit")["cycle"].diff().dropna()
    if (step != 1).any():
        units = sorted(out.loc[step.index[step != 1], "unit"].unique().tolist())[:5]
        raise ValueError(f"{name}: gaps in the cycle sequence for unit(s) {units}")
    return out.reset_index(drop=True)


def check_finite(df: pd.DataFrame, columns, name: str = "data"):
    """Reject missing, non-numeric, NaN or infinite values in the given columns, naming the
    file, unit, cycle and column of the first offenders. No value is filled or imputed."""
    bad = []
    for c in columns:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        for i in np.flatnonzero(~np.isfinite(v))[:5]:
            bad.append(f"unit {df['unit'].iloc[i]}, cycle {df['cycle'].iloc[i]}, {c} = {df[c].iloc[i]!r}")
    if bad:
        n = sum(int((~np.isfinite(pd.to_numeric(df[c], errors='coerce').to_numpy(float))).sum()) for c in columns)
        raise ValueError(f"{name}: {n} missing, non-numeric or infinite value(s); first: " + "; ".join(bad[:5])
                         + ". Rows are not repaired or imputed; fix or remove them in the input.")


def check_ids(df: pd.DataFrame, name: str = "data"):
    """unit must be a positive integer (engine id); cycle is checked by order_cycles."""
    u = pd.to_numeric(df["unit"], errors="coerce")
    bad = u.isna() | ~np.isfinite(u.astype(float)) | (u < 1) | (u != np.round(u))
    if bad.any():
        rows = df.loc[bad, ["unit", "cycle"]].head(5).values.tolist()
        raise ValueError(f"{name}: unit (engine id) must be a positive integer; bad rows (unit, cycle): {rows}")
    c = pd.to_numeric(df["cycle"], errors="coerce")
    if (c < 1).any():
        raise ValueError(f"{name}: cycle numbers must start at 1 or above")


def load_cmapss(path: Path) -> pd.DataFrame:
    """Read a space-separated C-MAPSS file and return it sorted by unit and cycle.

    The files end each line with spaces, which read as empty extra columns; only those trailing
    all-empty columns are dropped, so an empty sensor column inside the table is reported
    rather than shifting the column names. Every id, setting and sensor value must be a finite
    number (check_ids, check_finite); there is no imputation."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    while df.shape[1] > len(COLUMNS) and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    check_ids(df, path.name)
    df = order_cycles(df, path.name)
    check_finite(df, COLUMNS[2:], path.name)
    df[COLUMNS[2:]] = df[COLUMNS[2:]].astype(float)
    return df


def load_rul(path: Path) -> np.ndarray:
    """True RUL per test engine (one line per unit): finite, non-negative whole cycles."""
    try:
        rul = np.loadtxt(path, dtype="float64", ndmin=1).reshape(-1)
    except ValueError as e:
        raise ValueError(f"{Path(path).name}: not a column of numbers ({e})") from e
    bad = ~np.isfinite(rul) | (rul < 0) | (rul != np.round(rul))
    if bad.any() or len(rul) == 0:
        lines = (np.flatnonzero(bad)[:5] + 1).tolist()
        raise ValueError(f"{Path(path).name}: RUL values must be finite non-negative whole cycles; bad line(s) {lines}")
    return rul.astype("float32")


def check_test_alignment(test_units, true_rul):
    """RUL_FD00x.txt has one line per test unit in unit order 1..N; the predictions must match."""
    units = np.asarray(test_units)
    if len(units) != len(true_rul) or not np.array_equal(units, np.arange(1, len(true_rul) + 1)):
        raise ValueError(f"test units {units[:5].tolist()}... do not match the {len(true_rul)} "
                         "lines of the RUL file (expected units 1..N in order)")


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
        x = np.asarray(x, float)
        if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("MinMax.fit needs a non-empty 2-D array of finite values")
        self.lo = x.min(axis=0)
        span = x.max(axis=0) - self.lo
        self.span = np.where(span == 0, 1.0, span)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        lo, span = getattr(self, "lo", None), getattr(self, "span", None)
        if lo is None or span is None or not (np.isfinite(lo).all() and np.isfinite(span).all() and (span > 0).all()):
            raise ValueError("MinMax is not fitted or has non-finite / non-positive parameters")
        if not np.isfinite(np.asarray(x, float)).all():
            raise ValueError("MinMax.transform received NaN or infinite values")
        out = ((x - lo) / span).astype("float32")
        if not np.isfinite(out).all():
            raise ValueError("MinMax.transform produced non-finite values (float32 overflow)")
        return out


def pad_front(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Repeat the first row if an engine has fewer cycles than the window."""
    if len(x) >= window:
        return x
    return np.vstack([np.repeat(x[:1], window - len(x), axis=0), x])


def make_windows(df: pd.DataFrame, features, window: int = WINDOW):
    """All sliding windows per engine; target is the RUL at the window's last cycle."""
    xs, ys = [], []
    for _, g in order_cycles(df).groupby("unit", sort=True):
        x = pad_front(g[features].to_numpy("float32"), window)
        y = g["rul"].to_numpy("float32")
        y = np.concatenate([np.full(len(x) - len(y), y[0], "float32"), y])
        for end in range(window, len(x) + 1):
            xs.append(x[end - window:end])
            ys.append(y[end - 1])
    x, y = np.stack(xs), np.array(ys, "float32")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and (y >= 0).all()):
        raise ValueError("training windows contain NaN/inf inputs or invalid RUL targets")
    return x, y


def last_windows(df: pd.DataFrame, features, window: int = WINDOW):
    """Only the final window of each test engine, ordered by unit id."""
    units, xs = [], []
    for unit, g in order_cycles(df).groupby("unit", sort=True):
        xs.append(pad_front(g[features].to_numpy("float32"), window)[-window:])
        units.append(unit)
    x = np.stack(xs)
    if not np.isfinite(x).all():
        raise ValueError("test windows contain NaN or infinite inputs")
    return np.array(units), x


def rmse(pred, true) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def phm08_score(pred, true) -> float:
    """Score of the PHM08 data challenge (Saxena et al., 2008), summed over engines; 0 is perfect.
    d = predicted - true RUL: exp(-d/13) - 1 when early (d < 0), exp(d/10) - 1 when late."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.exp(np.where(d < 0, -d / 13, d / 10)) - 1))


RUL_BANDS = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 125), (125, np.inf)]


def error_report(units, pred, true, cap: int = RUL_CAP, late_tol: float = 20.0):
    """Per-engine table and summary of the test errors. Error = predicted - true RUL, so a
    positive error is an over-estimate (failure predicted later than it happens)."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    err = pred - true
    table = pd.DataFrame({"unit": np.asarray(units, int), "true_rul": true, "true_rul_capped": np.minimum(true, cap),
                          "pred_rul": pred, "error": err, "error_vs_capped": pred - np.minimum(true, cap),
                          "abs_error": np.abs(err)})
    pct = [5, 25, 50, 75, 95]
    bands = []
    for lo, hi in RUL_BANDS:
        sel = (true >= lo) & (true < hi)
        e = err[sel]
        bands.append({"true_rul_band": f"[{lo}, {'inf' if np.isinf(hi) else int(hi)})", "engines": int(sel.sum()),
                      "mae": float(np.abs(e).mean()) if len(e) else None,
                      "rmse": float(np.sqrt((e ** 2).mean())) if len(e) else None,
                      "mean_error": float(e.mean()) if len(e) else None})
    summary = {"engines": int(len(err)), "rmse": rmse(pred, true), "rmse_vs_capped": rmse(pred, np.minimum(true, cap)),
               "phm08_score": phm08_score(pred, true),
               "mae": float(np.abs(err).mean()), "mean_error": float(err.mean()),
               f"overestimates_beyond_{late_tol:g}": int((err > late_tol).sum()),
               f"underestimates_beyond_{late_tol:g}": int((err < -late_tol).sum()),
               "error_percentiles": {f"p{p}": float(np.percentile(err, p)) for p in pct},
               "abs_error_percentiles": {f"p{p}": float(np.percentile(np.abs(err), p)) for p in pct},
               "by_true_rul_band": bands,
               "sign_convention": "error = predicted - true RUL; positive = over-estimate (late)"}
    return table, summary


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
