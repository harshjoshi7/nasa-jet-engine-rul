"""Malformed and non-finite input: rejected before scaling and training, earlier outputs kept.

Synthetic C-MAPSS-format files in pytest's temporary folder only; the real data is not touched.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train as T  # noqa: E402
import utils as U  # noqa: E402


def synth(n_units, n_cycles, seed=0, start_unit=1):
    """Rows of a C-MAPSS-like file: unit, cycle, 3 settings, 21 sensors (sensor 1 constant)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(start_unit, start_unit + n_units):
        n = n_cycles if np.isscalar(n_cycles) else n_cycles[u - start_unit]
        drift = np.cumsum(rng.normal(0.01, 0.05, (n, 21)), axis=0)
        for c in range(n):
            s = 500 + drift[c]
            s[0] = 518.67                                                # constant sensor
            rows.append([u, c + 1, *rng.normal(0, 0.002, 2), 100.0, *s])
    return rows


def write(path, rows):
    """Space separated with two trailing spaces per line, like the NASA files."""
    path.write_text("\n".join(" ".join(str(v) for v in r) + "  " for r in rows) + "\n")
    return path


def load(tmp_path, rows):
    return U.load_cmapss(write(tmp_path / "train_FD001.txt", rows))


# ------------------------------------------------------------------------------ loading
def test_clean_file_loads_with_trailing_spaces(tmp_path):
    df = load(tmp_path, synth(3, 40))
    assert list(df.columns) == U.COLUMNS and len(df) == 120
    assert np.isfinite(df[U.COLUMNS[2:]].to_numpy()).all()


@pytest.mark.parametrize("bad", ["NaN", "nan", "inf", "-inf", "Infinity", "abc"])
def test_single_bad_sensor_value_rejected_with_location(tmp_path, bad):
    rows = synth(2, 40)
    rows[0][6] = bad                                                     # unit 1, cycle 1, sensor_2
    with pytest.raises(ValueError, match=r"train_FD001.txt: 1 .*unit 1, cycle 1, sensor_2"):
        load(tmp_path, rows)


def test_multiple_missing_values_counted(tmp_path):
    rows = synth(3, 40)
    for i, col in ((5, 7), (50, 12), (90, 25)):
        rows[i][col] = "nan"
    with pytest.raises(ValueError, match=r": 3 missing"):
        load(tmp_path, rows)


def test_missing_operating_setting_rejected(tmp_path):
    rows = synth(2, 40)
    rows[45][2] = "nan"                                                  # unit 2, cycle 6, setting_1
    with pytest.raises(ValueError, match=r"unit 2, cycle 6, setting_1"):
        load(tmp_path, rows)


def test_entirely_empty_sensor_column_reported_not_shifted(tmp_path):
    rows = synth(2, 40)
    for r in rows:
        r[10] = "nan"                                                    # sensor_6 empty everywhere
    with pytest.raises(ValueError, match=r"80 missing.*sensor_6"):
        load(tmp_path, rows)


def test_wrong_column_count(tmp_path):
    rows = [r[:-1] for r in synth(2, 40)]
    with pytest.raises(ValueError, match="expected 26 columns, got 25"):
        load(tmp_path, rows)


@pytest.mark.parametrize("unit", [0, -1, 1.5, "abc", "nan"])
def test_invalid_engine_ids(tmp_path, unit):
    rows = synth(2, 40)
    for r in rows[:40]:
        r[0] = unit
    with pytest.raises(ValueError, match="unit|cycle"):
        load(tmp_path, rows)


@pytest.mark.parametrize("edit, msg", [
    (lambda rows: rows.__setitem__(5, list(rows[4])), "duplicate"),     # duplicate cycle
    (lambda rows: rows.pop(5), "gaps"),                                 # missing cycle
    (lambda rows: rows[5].__setitem__(1, 6.5), "integer"),              # non-integer cycle
    (lambda rows: rows[5].__setitem__(1, "x"), "integer"),
])
def test_cycle_problems(tmp_path, edit, msg):
    rows = synth(2, 40)
    edit(rows)
    with pytest.raises(ValueError, match=msg):
        load(tmp_path, rows)


def test_shuffled_rows_are_sorted(tmp_path):
    rows = synth(3, 40)
    order = np.random.default_rng(1).permutation(len(rows))
    df = load(tmp_path, [rows[i] for i in order])
    ref = load(tmp_path, rows)
    pd.testing.assert_frame_equal(df, ref)


@pytest.mark.parametrize("text, ok", [("112\n98\n69\n", True), ("112\nnan\n", False), ("112\n-1\n", False),
                                      ("112\n2.5\n", False), ("112\nabc\n", False), ("", False), ("inf\n", False)])
def test_rul_file_values(tmp_path, text, ok):
    p = tmp_path / "RUL_FD001.txt"
    p.write_text(text)
    if ok:
        assert U.load_rul(p).tolist() == [112, 98, 69]
    else:
        with pytest.raises(ValueError):
            U.load_rul(p)


# ------------------------------------------------------------------ scaling and windows
def test_short_histories_and_constant_sensor(tmp_path):
    df = U.add_train_rul(load(tmp_path, synth(3, [5, 40, 31])))
    sensors = [c for c in U.COLUMNS if c.startswith("sensor_")]
    assert U.constant_columns(df, sensors) == ["sensor_1"]
    scaler = U.MinMax().fit(df[sensors].to_numpy("float32"))
    assert scaler.span[0] == 1.0                                         # constant column: unit span
    df[sensors] = scaler.transform(df[sensors].to_numpy("float32"))
    x, y = U.make_windows(df, sensors)
    assert x.shape == (1 + 11 + 2, U.WINDOW, 21) and np.isfinite(x).all() and np.isfinite(y).all()
    units, xt = U.last_windows(df, sensors)
    assert units.tolist() == [1, 2, 3] and np.isfinite(xt).all()


def test_scaler_rejects_invalid_input_and_parameters():
    with pytest.raises(ValueError, match="finite"):
        U.MinMax().fit(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError, match="finite"):
        U.MinMax().fit(np.empty((0, 3)))
    with pytest.raises(ValueError, match="not fitted"):
        U.MinMax().transform(np.ones((2, 2)))
    s = U.MinMax().fit(np.array([[0.0, 1.0], [1.0, 3.0]]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        s.transform(np.array([[np.inf, 1.0]]))
    for attr, val in (("lo", np.array([np.nan, 0.0])), ("span", np.array([0.0, 1.0])), ("span", np.array([1.0, np.inf]))):
        bad = U.MinMax().fit(np.array([[0.0, 1.0], [1.0, 3.0]]))
        setattr(bad, attr, val)
        with pytest.raises(ValueError, match="non-finite / non-positive"):
            bad.transform(np.array([[0.5, 2.0]]))
    with pytest.raises(ValueError, match="overflow"):
        U.MinMax().fit(np.array([[0.0], [1e-40]])).transform(np.array([[1.0]]))


def test_windows_reject_nonfinite_values_that_bypass_loading():
    df = pd.DataFrame({"unit": [1] * 3, "cycle": [1, 2, 3], "s": [0.1, np.inf, 0.3], "rul": [2.0, 1.0, 0.0]})
    with pytest.raises(ValueError, match="NaN/inf"):
        U.make_windows(df, ["s"], window=2)
    with pytest.raises(ValueError, match="NaN or infinite"):
        U.last_windows(df, ["s"], window=2)
    df["s"] = [0.1, 0.2, 0.3]
    df["rul"] = [2.0, np.nan, 0.0]
    with pytest.raises(ValueError, match="invalid RUL"):
        U.make_windows(df, ["s"], window=2)


# -------------------------------------------------------------------------- training
class NaNNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x[:, -1, 0] * self.w + float("nan")


def tiny_data(n=64):
    rng = np.random.default_rng(0)
    x = rng.random((n, 4, 2)).astype("float32")
    y = rng.random(n).astype("float32") * 10
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=16)
    return x, y, loader


def test_nonfinite_model_output_rejected():
    x, _, _ = tiny_data()
    with pytest.raises(FloatingPointError, match="non-finite predictions"):
        T.predict(NaNNet(), x, torch.device("cpu"))


def test_nonfinite_loss_stops_training():
    x, y, loader = tiny_data()
    with pytest.raises(FloatingPointError, match="non-finite training loss in epoch 1"):
        T.fit(NaNNet(), loader, x, y, torch.device("cpu"), epochs=3, patience=2, n_train=len(x))


def test_no_valid_checkpoint_is_an_error():
    x, y, loader = tiny_data()
    with pytest.raises(RuntimeError, match="no valid checkpoint"):
        T.fit(T.RULNet(2), loader, x, y, torch.device("cpu"), epochs=0, patience=2, n_train=len(x))


def test_fit_returns_checkpoint_for_clean_data():
    torch.manual_seed(0)
    x, y, loader = tiny_data()
    best, state, hist = T.fit(T.RULNet(2), loader, x, y, torch.device("cpu"), epochs=2, patience=5, n_train=len(x))
    assert np.isfinite(best) and state is not None and len(hist) == 2


def dataset(folder, bad=None):
    folder.mkdir(parents=True, exist_ok=True)
    train = synth(10, 60, seed=1)
    if bad:
        train[0][6] = bad
    write(folder / "train_FD001.txt", train)
    write(folder / "test_FD001.txt", synth(100, 31, seed=2))
    (folder / "RUL_FD001.txt").write_text("\n".join(str(20 + i % 50) for i in range(100)) + "\n")
    return folder


def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def test_rejected_input_keeps_previous_outputs_then_recovers(tmp_path):
    out = tmp_path / "out"
    T.main(["--data", str(dataset(tmp_path / "good")), "--epochs", "1", "--out", str(out)])
    first = digest(out)
    assert {"lstm_rul.pt", "metrics.json", "test_predictions.csv"} <= set(first)
    with pytest.raises(ValueError, match="sensor_2"):
        T.main(["--data", str(dataset(tmp_path / "bad", bad="nan")), "--epochs", "1", "--out", str(out)])
    assert digest(out) == first                                          # earlier model untouched
    T.main(["--data", str(dataset(tmp_path / "good")), "--epochs", "2", "--out", str(out)])
    assert digest(out)["metrics.json"] != first["metrics.json"]          # recovered: new results written
    assert not list(out.glob(".staging-*"))


def test_failure_while_writing_outputs_keeps_previous(tmp_path, monkeypatch):
    out = tmp_path / "out"
    data = dataset(tmp_path / "good")
    T.main(["--data", str(data), "--epochs", "1", "--out", str(out)])
    first = digest(out)

    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(T.plt.Figure, "savefig", broken)
    with pytest.raises(OSError, match="disk full"):
        T.main(["--data", str(data), "--epochs", "2", "--out", str(out)])
    assert digest(out) == first and not list(out.glob(".staging-*"))
