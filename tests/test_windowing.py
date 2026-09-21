"""
tests/test_windowing.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for temporal sliding window construction and non-overlapping splits.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.windowing import (
    create_sliding_windows,
    create_non_overlapping_temporal_splits,
)
from src.models.lstm_vae import LSTMVAE


class TestSlidingWindows:
    """Tests for create_sliding_windows."""

    def test_output_shapes(self):
        n_samples, n_features = 100, 8
        seq_len, stride = 10, 2
        X = np.random.randn(n_samples, n_features).astype(np.float32)
        y = np.random.randint(0, 2, size=n_samples)

        windows_X, windows_y = create_sliding_windows(X, y, seq_len=seq_len, stride=stride)

        expected_windows = (n_samples - seq_len) // stride + 1
        assert windows_X.shape == (expected_windows, seq_len, n_features)
        assert windows_y.shape == (expected_windows,)

    def test_label_mode_last(self):
        X = np.zeros((5, 2))
        y = np.array([0, 0, 1, 0, 1])
        # Windows of length 3, stride 1:
        # Win 0: [0, 0, 1] -> last = 1
        # Win 1: [0, 1, 0] -> last = 0
        # Win 2: [1, 0, 1] -> last = 1
        _, win_y = create_sliding_windows(X, y, seq_len=3, stride=1, label_mode="last")
        np.testing.assert_array_equal(win_y, [1, 0, 1])

    def test_label_mode_any(self):
        X = np.zeros((5, 2))
        y = np.array([0, 0, 1, 0, 0])
        # Win 0: [0, 0, 1] -> any = 1
        # Win 1: [0, 1, 0] -> any = 1
        # Win 2: [1, 0, 0] -> any = 1
        _, win_y = create_sliding_windows(X, y, seq_len=3, stride=1, label_mode="any")
        np.testing.assert_array_equal(win_y, [1, 1, 1])

    def test_invalid_parameters_raise(self):
        X = np.zeros((5, 2))
        with pytest.raises(ValueError, match="seq_len must be >= 1"):
            create_sliding_windows(X, seq_len=0)

        with pytest.raises(ValueError, match="stride must be >= 1"):
            create_sliding_windows(X, seq_len=2, stride=0)

        with pytest.raises(ValueError, match="must be >= seq_len"):
            create_sliding_windows(X, seq_len=10)

    def test_non_overlapping_temporal_splits(self):
        n = 100
        X = np.arange(n).reshape(-1, 1).astype(np.float32)
        y = np.zeros(n)
        (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = create_non_overlapping_temporal_splits(
            X, y, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seq_len=5, stride=1
        )

        assert len(X_tr) == 70 - 5 + 1
        assert len(X_va) == 15 - 5 + 1
        assert len(X_te) == 15 - 5 + 1

        # Check maximum value in train is strictly less than minimum value in test
        assert X_tr.max() < X_te.min()

    def test_lstm_vae_forward_with_sequence_windows(self):
        seq_len = 10
        features = 6
        batch_size = 4
        model = LSTMVAE(input_size=features, hidden_size=16, latent_size=8, seq_len=seq_len)

        x_seq = torch.randn(batch_size, seq_len, features)
        x_hat, mu, log_var = model(x_seq)

        assert x_hat.shape == (batch_size, seq_len, features)
        loss = model.compute_loss(x_seq, x_hat, mu, log_var)
        assert loss.total.item() > 0.0

        scores = model.anomaly_scores(x_seq.numpy())
        assert len(scores) == batch_size
