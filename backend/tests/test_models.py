import numpy as np
import pytest
import torch

from pm_engine.config import LSTMConfig
from pm_engine.explain.explainers import integrated_gradients
from pm_engine.models.lstm_model import LSTMRegressor, LSTMTrainer


def _toy(n=600, seq=10, f=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, seq, f)).astype(np.float32)
    y = (60 + 30 * X[:, -3:, 0].mean(axis=1)).clip(0, 125).astype(np.float32)
    return X, y


def test_lstm_forward_shape():
    m = LSTMRegressor(n_features=4, hidden_size=8, num_layers=2, dropout=0.1)
    assert m(torch.zeros(5, 12, 4)).shape == (5,)


def test_lstm_trains_checkpoints_and_reloads(tmp_path):
    X, y = _toy()
    cfg = LSTMConfig(hidden_size=16, num_layers=1, max_epochs=8, patience=3, batch_size=64)
    tr = LSTMTrainer(cfg, n_features=3, seq_len=10, rul_cap=125, seed=0, checkpoint_dir=tmp_path)
    tr.fit(X[:500], y[:500], X[500:], y[500:])
    assert (tmp_path / "lstm_best.pt").exists()
    assert tr.history["val_rmse"][tr.best_epoch - 1] <= tr.history["val_rmse"][0]
    pred = tr.predict(X[500:])
    assert pred.min() >= 0 and pred.max() <= 125

    tr.save(tmp_path / "saved")
    loaded = LSTMTrainer.load(tmp_path / "saved")
    np.testing.assert_allclose(loaded.predict(X[500:]), pred, rtol=1e-5, atol=1e-4)


def test_seed_reproducibility(tmp_path):
    X, y = _toy(n=300)
    cfg = LSTMConfig(hidden_size=8, num_layers=1, max_epochs=2, patience=5, batch_size=64)
    a = LSTMTrainer(cfg, 3, 10, 125, seed=5, checkpoint_dir=tmp_path / "a").fit(X, y, X, y).predict(X)
    b = LSTMTrainer(cfg, 3, 10, 125, seed=5, checkpoint_dir=tmp_path / "b").fit(X, y, X, y).predict(X)
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_integrated_gradients_completeness():
    torch.manual_seed(0)
    m = LSTMRegressor(3, 8, 1, 0.0).eval()
    x = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
    res = integrated_gradients(m, x, torch.device("cpu"), target_scale=125.0, steps=256)
    total = res["prediction"] - res["baseline_prediction"]
    assert res["attributions"].shape == (10, 3)
    assert res["attributions"].sum() == pytest.approx(total, abs=0.05 * abs(total) + 0.05)
