"""
tests/conftest.py
─────────────────────────────────────────────────────────────────────────────
Shared pytest fixtures for FGI-XAD.

All smoke-test fixtures use ``SyntheticLoader`` so they run on any machine
without the real CICIDS-2017 / SWaT / WADI datasets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import SyntheticLoader
from src.data.preprocessing import Preprocessor
from src.data.feature_engineering import FeatureSelector


# ── Synthetic raw DataFrame ────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def synthetic_raw_df() -> pd.DataFrame:
    """Return a reproducible synthetic CICIDS-like DataFrame."""
    loader = SyntheticLoader(n_samples=2_000, n_features=30, attack_fraction=0.20, seed=42)
    return loader.load()


# ── Fitted preprocessor + splits ──────────────────────────────────────────────

@pytest.fixture(scope="session")
def preprocessed_splits(synthetic_raw_df: pd.DataFrame):
    """Return (X_train, y_train, X_val, y_val, X_test, y_test) from synthetic data."""
    prep = Preprocessor(
        label_column="Label",
        benign_label="BENIGN",
        label_mode="binary",
        handle_inf=True,
        handle_nan="median",
        scaler="standard",
    )
    return prep.fit_transform(
        synthetic_raw_df,
        val_size=0.15,
        test_size=0.15,
        stratify=True,
        seed=42,
    )


@pytest.fixture(scope="session")
def preprocessor(synthetic_raw_df: pd.DataFrame) -> Preprocessor:
    """Return a fitted Preprocessor (label_map, scaler, imputation)."""
    prep = Preprocessor(
        label_column="Label",
        benign_label="BENIGN",
        label_mode="binary",
    )
    prep.fit_transform(synthetic_raw_df, seed=42)
    return prep


# ── Feature selector ──────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def selected_splits(preprocessed_splits):
    """Return feature-selected splits."""
    X_train, y_train, X_val, y_val, X_test, y_test = preprocessed_splits
    selector = FeatureSelector(
        method="variance_mutual_info",
        variance_threshold=0.001,
        top_k=20,
    )
    X_train_s = selector.fit_transform(X_train, y_train)
    X_val_s = selector.transform(X_val)
    X_test_s = selector.transform(X_test)
    return (X_train_s, y_train, X_val_s, y_val, X_test_s, y_test), selector
