"""Data-handling regression tests (no training)."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils as U  # noqa: E402

HAS_DATA = any((ROOT / "data").rglob("train_FD001.txt"))


def frame(units, cycles, values):
    return pd.DataFrame({"unit": units, "cycle": cycles, "s": np.asarray(values, float), "rul": 0.0})


def test_windows_follow_numeric_cycle_order():
    df = frame([1, 1, 1], [1, 3, 2], [10, 30, 20])
    x, _ = U.make_windows(df, ["s"], window=2)
    assert x[-1].ravel().tolist() == [20.0, 30.0]
    _, xl = U.last_windows(df, ["s"], window=2)
    assert xl[0].ravel().tolist() == [20.0, 30.0]


def test_cycle_order_is_numeric_not_text():
    df = frame([1] * 11, [str(c) for c in [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 11]], range(11))
    _, xl = U.last_windows(df, ["s"], window=3)
    assert xl[0].ravel().tolist() == [1.0, 0.0, 10.0]     # cycles 9, 10, 11


def test_units_ordered_independently():
    df = frame([2, 1, 2, 1], [2, 2, 1, 1], [22, 12, 21, 11])
    units, xl = U.last_windows(df, ["s"], window=2)
    assert units.tolist() == [1, 2] and xl[:, :, 0].tolist() == [[11, 12], [21, 22]]


@pytest.mark.parametrize("cycles, msg", [([1, 2, 2], "duplicate"), ([1, 2, 4], "gaps"), ([1, 2.5, 3], "integer"),
                                         ([1, None, 3], "integer")])
def test_bad_cycle_sequences_rejected(cycles, msg):
    with pytest.raises(ValueError, match=msg):
        U.order_cycles(frame([1, 1, 1], cycles, [1, 2, 3]))


def test_rul_labels_unaffected_by_row_order():
    a = U.add_train_rul(U.order_cycles(frame([1, 1, 1], [1, 2, 3], [0, 0, 0]).drop(columns="rul")))
    b = U.add_train_rul(U.order_cycles(frame([1, 1, 1], [3, 1, 2], [0, 0, 0]).drop(columns="rul")))
    assert a.rul.tolist() == b.rul.tolist() == [2.0, 1.0, 0.0]


def test_test_alignment():
    U.check_test_alignment(np.arange(1, 101), np.zeros(100))
    with pytest.raises(ValueError):
        U.check_test_alignment(np.arange(1, 100), np.zeros(100))
    with pytest.raises(ValueError):
        U.check_test_alignment(np.array([2, 1]), np.zeros(2))


def test_zip_check(tmp_path):
    html = tmp_path / "html.zip"
    html.write_bytes(b"<!DOCTYPE html><html><body>Not found</body></html>")
    with pytest.raises(ValueError, match="not a zip"):
        U.check_cmapss_zip(html)
    xml = tmp_path / "xml.zip"
    xml.write_bytes(b'<?xml version="1.0" encoding="UTF-8"?>\n<Error><Code>AccessDenied</Code></Error>')
    with pytest.raises(ValueError, match="not a zip"):
        U.check_cmapss_zip(xml)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for n in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
            z.writestr(n, "1 1\n")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("6. Turbofan/CMAPSSData.zip", inner.getvalue())
    assert any(n.endswith("RUL_FD001.txt") for n in U.check_cmapss_zip(good))
    partial = tmp_path / "partial.zip"
    with zipfile.ZipFile(partial, "w") as z:
        z.writestr("train_FD001.txt", "1 1\n")
    with pytest.raises(ValueError, match="does not contain"):
        U.check_cmapss_zip(partial)


def test_error_report_signs_and_bands():
    table, s = U.error_report([1, 2, 3, 4], pred=[40, 10, 100, 130], true=[10, 40, 100, 150])
    assert table.error.tolist() == [30, -30, 0, -20]
    assert s["overestimates_beyond_20"] == 1 and s["underestimates_beyond_20"] == 1   # -20 is not beyond 20
    assert s["mae"] == pytest.approx(20.0)
    bands = {b["true_rul_band"]: b for b in s["by_true_rul_band"]}
    assert bands["[0, 25)"]["engines"] == 1 and bands["[0, 25)"]["mean_error"] == 30
    assert bands["[125, inf)"]["engines"] == 1 and bands["[50, 75)"]["mae"] is None
    assert table.error_vs_capped.tolist() == [30, -30, 0, 5]


@pytest.mark.skipif(not HAS_DATA, reason="C-MAPSS files not present")
def test_fd001_counts_and_split():
    tr = U.load_cmapss(U.find_file(ROOT / "data", "train_FD001.txt"))
    te = U.load_cmapss(U.find_file(ROOT / "data", "test_FD001.txt"))
    rul = np.loadtxt(U.find_file(ROOT / "data", "RUL_FD001.txt"))
    assert (len(tr), len(te), tr.unit.nunique(), te.unit.nunique(), len(rul)) == (20631, 13096, 100, 100, 100)
    trn, val = U.split_engines(tr.unit.unique(), 0.2, 42)
    assert len(trn) == 80 and len(val) == 20 and not set(trn) & set(val)
    sensors = [c for c in U.COLUMNS if c.startswith("sensor_")]
    assert U.constant_columns(tr[tr.unit.isin(trn)], sensors) == [
        "sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]
    units, x = U.last_windows(te, sensors)
    U.check_test_alignment(units, rul)
    assert x.shape == (100, U.WINDOW, len(sensors))


@pytest.mark.skipif(not (ROOT / "data" / "cmapss.zip").exists(), reason="downloaded zip not present")
def test_local_zip_is_valid():
    assert any(n.endswith("train_FD001.txt") for n in U.check_cmapss_zip(ROOT / "data" / "cmapss.zip"))
