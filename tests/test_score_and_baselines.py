"""PHM08 score, baseline features and the fairness of the seed comparison."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import compare_seeds as C  # noqa: E402
import train as T  # noqa: E402
import utils as U  # noqa: E402
from test_data_quality import synth, write  # noqa: E402


def test_phm08_score_by_hand():
    # exact 0; 13 early -> e - 1; 10 late -> e - 1; scores add up
    assert U.phm08_score([50], [50]) == 0
    assert U.phm08_score([37], [50]) == pytest.approx(np.e - 1)
    assert U.phm08_score([60], [50]) == pytest.approx(np.e - 1)
    assert U.phm08_score([50, 37, 60], [50, 50, 50]) == pytest.approx(2 * (np.e - 1))
    assert U.phm08_score([70], [50]) > U.phm08_score([30], [50])          # late costs more than early


def test_error_report_contains_score():
    _, s = U.error_report([1, 2], pred=[60, 37], true=[50, 50])
    assert s["phm08_score"] == pytest.approx(2 * (np.e - 1))


def test_window_features_mean_and_slope():
    t = np.arange(30.0)
    x = np.stack([np.column_stack([2 + 0.5 * t, 7 + 0 * t])])
    assert C.window_features(x)[0] == pytest.approx([2 + 0.5 * 14.5, 7, 0.5, 0])


def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    write(d / "train_FD001.txt", synth(10, 60))
    write(d / "test_FD001.txt", synth(100, 35, seed=1))
    (d / "RUL_FD001.txt").write_text("\n".join(str(20 + i % 90) for i in range(100)) + "\n")
    return d


def test_baselines_do_not_see_validation_or_test_data(tmp_path):
    d = T.prepare(data(tmp_path), 3)
    assert not set(d["train_units"]) & set(d["val_units"])
    a = C.baselines(d, 3)
    changed = dict(d, x_va=d["x_va"] * 0, y_va=d["y_va"] * 0, true_rul=d["true_rul"] * 0)
    b = C.baselines(changed, 3)
    assert all(np.array_equal(a[k], b[k]) for k in a) and all(len(p) == 100 for p in a.values())


def test_training_gets_past_the_constant_guess():
    # Trained on raw cycles the output needs about 20 epochs just to climb from 0 to the mean RUL, and
    # some seeds then stay there. A signal this plain must beat the constant guess within a few epochs.
    torch.manual_seed(1)
    y = torch.linspace(0, 125, 2000)
    x = (y / 125)[:, None, None].repeat(1, 10, 2)
    loader = DataLoader(TensorDataset(x, y), batch_size=50, shuffle=True, generator=torch.Generator().manual_seed(1))
    best, _, _ = T.fit(T.RULNet(2), loader, x.numpy(), y.numpy(), torch.device("cpu"), epochs=5, patience=5, n_train=len(x))
    assert best < 0.5 * float(y.std())


def test_comparison_runs_end_to_end(tmp_path):
    out = tmp_path / "out"
    C.main(["--data", str(data(tmp_path)), "--seeds", "1", "2", "--epochs", "1", "--jobs", "2", "--out", str(out)])
    r = json.loads((out / "seed_comparison.json").read_text())
    assert list(r["summary"]) == ["LSTM", "constant", "linear", "random forest"] and r["seeds"] == [1, 2]
    assert sorted(p.name for p in out.iterdir()) == ["seed_comparison.csv", "seed_comparison.json"]
