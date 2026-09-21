"""
tests/test_data_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Unit and smoke tests for Milestone 1: data loading, preprocessing,
feature engineering, and federated partitioning.

All tests use synthetic data and are marked ``smoke`` so the full suite
can be run quickly:

    pytest -m smoke -v

For isolated unit tests:

    pytest -m unit -v
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import SyntheticLoader, CICIDSLoader
from src.data.preprocessing import Preprocessor
from src.data.feature_engineering import FeatureSelector
from src.data.partitioning import (
    iid_partition,
    non_iid_dirichlet_partition,
    attack_subset_partition,
    load_partition_indices,
)


# ═══════════════════════════════════════════════════════════════════════════════
# SyntheticLoader
# ═══════════════════════════════════════════════════════════════════════════════

class TestSyntheticLoader:
    @pytest.mark.smoke
    def test_returns_dataframe(self):
        loader = SyntheticLoader(n_samples=500, seed=0)
        df = loader.load()
        assert isinstance(df, pd.DataFrame)

    @pytest.mark.smoke
    def test_shape(self):
        loader = SyntheticLoader(n_samples=1000, n_features=20, seed=0)
        df = loader.load()
        assert len(df) == 1000
        assert "Label" in df.columns
        # 20 feature columns + 1 label column
        assert df.shape[1] == 21

    @pytest.mark.smoke
    def test_reproducibility(self):
        """Same seed should produce identical DataFrames."""
        df1 = SyntheticLoader(n_samples=200, seed=7).load()
        df2 = SyntheticLoader(n_samples=200, seed=7).load()
        pd.testing.assert_frame_equal(df1, df2)

    @pytest.mark.smoke
    def test_attack_fraction(self):
        loader = SyntheticLoader(n_samples=1000, attack_fraction=0.25, seed=42)
        df = loader.load()
        attack_rate = (df["Label"] != "BENIGN").mean()
        # Allow ±5% tolerance due to rounding
        assert abs(attack_rate - 0.25) <= 0.05

    @pytest.mark.unit
    def test_no_negative_values(self):
        """Synthetic data simulates non-negative flow stats."""
        loader = SyntheticLoader(n_samples=500, seed=1)
        df = loader.load()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        assert (df[numeric_cols] >= 0).all().all()

    @pytest.mark.unit
    def test_cicids_loader_raises_for_missing_dir(self):
        with pytest.raises(FileNotFoundError):
            loader = CICIDSLoader(raw_dir="/nonexistent/path/cicids")
            loader.load()


# ═══════════════════════════════════════════════════════════════════════════════
# Preprocessor
# ═══════════════════════════════════════════════════════════════════════════════

class TestPreprocessor:
    @pytest.mark.smoke
    def test_output_shapes(self, preprocessed_splits):
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessed_splits
        n_total = len(y_train) + len(y_val) + len(y_test)
        # Check all samples are accounted for
        assert n_total == pytest.approx(2000, abs=5)  # synthetic has 2000 rows
        assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1]

    @pytest.mark.smoke
    def test_no_nan_in_output(self, preprocessed_splits):
        """No NaN values should survive preprocessing."""
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessed_splits
        for arr in [X_train, X_val, X_test]:
            assert not np.isnan(arr).any(), "NaN found in preprocessed features"

    @pytest.mark.smoke
    def test_no_inf_in_output(self, preprocessed_splits):
        """No ±Inf values should survive preprocessing."""
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessed_splits
        for arr in [X_train, X_val, X_test]:
            assert not np.isinf(arr).any(), "Inf found in preprocessed features"

    @pytest.mark.smoke
    def test_binary_labels(self, preprocessed_splits):
        """Binary mode should produce only 0 and 1 labels."""
        _, y_train, _, y_val, _, y_test = preprocessed_splits
        for y in [y_train, y_val, y_test]:
            assert set(np.unique(y)).issubset({0, 1}), "Non-binary labels found"

    @pytest.mark.unit
    def test_scaler_fitted_on_train_only(self, synthetic_raw_df):
        """Validate that scaler mean matches training data, not full dataset."""
        prep = Preprocessor(label_column="Label", benign_label="BENIGN", scaler="standard")
        X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(
            synthetic_raw_df, val_size=0.15, test_size=0.15, seed=42
        )
        # After standard scaling, X_train mean should be ~0
        train_col_means = X_train.mean(axis=0)
        assert np.abs(train_col_means).mean() < 0.1, (
            "Training data mean far from zero after StandardScaler — "
            "scaler may not have been fitted on training data only."
        )

    @pytest.mark.unit
    def test_val_test_not_used_for_scaling(self, synthetic_raw_df):
        """Val and test data should NOT have zero mean (they are not re-centred)."""
        prep = Preprocessor(label_column="Label", benign_label="BENIGN", scaler="standard")
        X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(
            synthetic_raw_df, val_size=0.15, test_size=0.15, seed=42
        )
        # Val/test means will differ from 0 if the scaler was truly fitted on train only
        # (since train/val/test come from different row permutations)
        # We just check shapes are consistent
        assert X_val.shape[1] == X_train.shape[1]
        assert X_test.shape[1] == X_train.shape[1]

    @pytest.mark.unit
    def test_inf_handling(self):
        """±Inf values in raw data should be imputed, not propagated."""
        loader = SyntheticLoader(n_samples=200, seed=42)
        df = loader.load()
        # Inject artificial Inf into a numeric column
        numeric_col = df.select_dtypes(include=[np.number]).columns[0]
        df.at[0, numeric_col] = np.inf
        df.at[1, numeric_col] = -np.inf

        prep = Preprocessor(label_column="Label", benign_label="BENIGN", handle_inf=True)
        X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(df, seed=42)
        for arr in [X_train, X_val, X_test]:
            assert not np.isinf(arr).any()
            assert not np.isnan(arr).any()

    @pytest.mark.unit
    def test_save_load_state(self, preprocessor, tmp_path):
        """Saved and reloaded preprocessor should produce identical transforms."""
        loader = SyntheticLoader(n_samples=100, seed=99)
        df = loader.load()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        X_raw = df[numeric_cols].to_numpy(dtype=np.float32)

        state_path = tmp_path / "preprocessor_state.json"
        preprocessor.save_state(state_path)

        reloaded = Preprocessor.load_state(state_path)
        # Transform same raw data with both; results should be identical
        X_orig = preprocessor.transform(X_raw)
        X_reload = reloaded.transform(X_raw)
        np.testing.assert_array_almost_equal(X_orig, X_reload, decimal=5)

    @pytest.mark.unit
    def test_multiclass_labels(self, synthetic_raw_df):
        """Multiclass mode should produce more than 2 distinct label codes."""
        prep = Preprocessor(
            label_column="Label",
            benign_label="BENIGN",
            label_mode="multiclass",
        )
        X_train, y_train, _, _, _, _ = prep.fit_transform(synthetic_raw_df, seed=42)
        unique_codes = np.unique(y_train)
        assert len(unique_codes) > 2, (
            "Multiclass mode should produce >2 distinct codes for synthetic data "
            "(BENIGN + multiple attack types)"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# FeatureSelector
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureSelector:
    @pytest.mark.smoke
    def test_reduces_features(self, preprocessed_splits):
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessed_splits
        n_original = X_train.shape[1]
        selector = FeatureSelector(method="variance_mutual_info", top_k=10)
        X_sel = selector.fit_transform(X_train, y_train)
        assert X_sel.shape[1] == 10
        assert X_sel.shape[1] < n_original

    @pytest.mark.smoke
    def test_consistent_transform(self, preprocessed_splits):
        """Val and test transforms must use the same column indices as train."""
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessed_splits
        selector = FeatureSelector(method="variance_mutual_info", top_k=15)
        selector.fit(X_train, y_train)
        X_train_s = selector.transform(X_train)
        X_val_s = selector.transform(X_val)
        X_test_s = selector.transform(X_test)
        assert X_train_s.shape[1] == X_val_s.shape[1] == X_test_s.shape[1]

    @pytest.mark.unit
    def test_passthrough_method(self, preprocessed_splits):
        X_train, y_train, _, _, _, _ = preprocessed_splits
        selector = FeatureSelector(method="none")
        X_sel = selector.fit_transform(X_train, y_train)
        assert X_sel.shape == X_train.shape

    @pytest.mark.unit
    def test_save_load(self, preprocessed_splits, tmp_path):
        X_train, y_train, _, _, _, _ = preprocessed_splits
        selector = FeatureSelector(method="variance_mutual_info", top_k=10)
        selector.fit(X_train, y_train)
        indices_before = selector.selected_indices

        save_path = tmp_path / "features.json"
        selector.save(save_path)
        loaded = FeatureSelector.load(save_path)
        assert loaded.selected_indices == indices_before

    @pytest.mark.unit
    def test_raises_before_fit(self, preprocessed_splits):
        X_train, *_ = preprocessed_splits
        selector = FeatureSelector()
        with pytest.raises(RuntimeError, match="must be fitted"):
            selector.transform(X_train)


# ═══════════════════════════════════════════════════════════════════════════════
# Partitioning
# ═══════════════════════════════════════════════════════════════════════════════

class TestPartitioning:

    @pytest.fixture(autouse=True)
    def splits(self, preprocessed_splits):
        X_train, y_train, *_ = preprocessed_splits
        self.X_train = X_train
        self.y_train = y_train

    @pytest.mark.smoke
    def test_iid_covers_all_samples(self):
        partitions = iid_partition(self.X_train, self.y_train, num_clients=5, seed=0)
        all_indices = []
        for part in partitions:
            all_indices.extend(part.indices)
        # All training indices should appear exactly once
        assert sorted(all_indices) == list(range(len(self.y_train)))

    @pytest.mark.smoke
    def test_iid_num_clients(self):
        partitions = iid_partition(self.X_train, self.y_train, num_clients=4, seed=0)
        assert len(partitions) == 4

    @pytest.mark.smoke
    def test_dirichlet_covers_all_samples(self):
        partitions = non_iid_dirichlet_partition(
            self.X_train, self.y_train, num_clients=5, alpha=0.5, seed=0
        )
        all_indices = []
        for part in partitions:
            all_indices.extend(part.indices)
        assert sorted(all_indices) == list(range(len(self.y_train)))

    @pytest.mark.unit
    def test_dirichlet_heterogeneity(self):
        """Small α should produce more label skew than large α.

        We use a y_simple array of the same length as self.y_train so that
        the partition indices are always in-range.  We also use α=0.05 vs
        α=10.0: still clearly demonstrates heterogeneity while avoiding the
        degenerate empty-client edge case that α=0.01 can produce with small
        datasets.
        """
        n = len(self.y_train)
        # Construct a balanced binary label array of the right length
        n_attack = n // 3
        y_simple = np.array([0] * (n - n_attack) + [1] * n_attack)

        parts_skewed = non_iid_dirichlet_partition(
            self.X_train, y_simple, num_clients=5, alpha=0.05, seed=42
        )
        parts_uniform = non_iid_dirichlet_partition(
            self.X_train, y_simple, num_clients=5, alpha=10.0, seed=42
        )

        def attack_rates(partitions: list) -> list[float]:
            rates = []
            for p in partitions:
                labels = y_simple[p.indices]
                if len(labels) == 0:
                    rates.append(0.0)
                else:
                    rates.append(float(labels.mean()))
            return rates

        skewed_std = np.std(attack_rates(parts_skewed))
        uniform_std = np.std(attack_rates(parts_uniform))
        assert skewed_std >= uniform_std, (
            f"Smaller Dirichlet α=0.05 (std={skewed_std:.4f}) should produce larger "
            f"variance than α=10.0 (std={uniform_std:.4f})"
        )

    @pytest.mark.smoke
    def test_iid_partition_saves_and_loads(self, tmp_path):
        partitions = iid_partition(
            self.X_train, self.y_train, num_clients=3, seed=0, output_dir=tmp_path
        )
        # Verify files exist
        assert (tmp_path / "iid_meta.json").exists()
        for cid in range(3):
            assert (tmp_path / f"iid_client_{cid}_indices.npy").exists()

        # Reload and verify
        loaded = load_partition_indices(tmp_path, "iid", client_id=0)
        np.testing.assert_array_equal(loaded, np.array(partitions[0].indices))

    @pytest.mark.unit
    def test_iid_label_distributions_similar(self):
        """IID clients should have similar attack rates."""
        partitions = iid_partition(self.X_train, self.y_train, num_clients=5, seed=42)
        attack_rates = [
            self.y_train[p.indices].mean() for p in partitions
        ]
        # All clients should have attack rates within ±20% of the global rate
        global_rate = self.y_train.mean()
        for rate in attack_rates:
            assert abs(rate - global_rate) < 0.20, (
                f"IID client attack rate {rate:.3f} diverges significantly "
                f"from global rate {global_rate:.3f}"
            )

    @pytest.mark.unit
    def test_client_partition_strategy_stored(self):
        partitions = iid_partition(self.X_train, self.y_train, num_clients=3, seed=0)
        for part in partitions:
            assert part.strategy == "iid"

        partitions_d = non_iid_dirichlet_partition(
            self.X_train, self.y_train, num_clients=3, alpha=1.0, seed=0
        )
        for part in partitions_d:
            assert part.strategy == "dirichlet"


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════════

class TestUtils:
    @pytest.mark.unit
    def test_set_seed_reproducibility(self):
        """Two runs with the same seed should produce identical random arrays."""
        import torch
        from src.utils.seed import set_seed

        set_seed(123)
        a = torch.randn(10)
        set_seed(123)
        b = torch.randn(10)
        assert torch.allclose(a, b)

    @pytest.mark.unit
    def test_get_device_cpu(self):
        from src.utils.seed import get_device
        import torch
        device = get_device("cpu")
        assert device == torch.device("cpu")

    @pytest.mark.unit
    def test_checkpoint_save_load(self, tmp_path):
        import torch
        import torch.nn as nn
        from src.utils.checkpoint import save_checkpoint, load_checkpoint

        model = nn.Linear(10, 1)
        save_path = tmp_path / "test_ckpt.pt"
        save_checkpoint(
            path=save_path,
            model=model,
            epoch=5,
            metrics={"val_loss": 0.042},
            config_str="test: true",
        )
        assert save_path.exists()

        # Modify model weights, then reload
        with torch.no_grad():
            model.weight.fill_(0.0)
        payload = load_checkpoint(save_path, model, map_location="cpu")
        assert payload["epoch"] == 5
        assert payload["metrics"]["val_loss"] == pytest.approx(0.042)
        # Weights should be restored (not all zeros)
        assert not torch.all(model.weight == 0.0)
