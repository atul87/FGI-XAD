"""
src/models/classifiers.py
─────────────────────────────────────────────────────────────────────────────
Baseline classifiers for FGI-XAD.

All baselines share a common interface:

    model.fit(X_train, y_train)
    preds  = model.predict(X_test)           # shape (n,)
    probas = model.predict_proba(X_test)     # shape (n, n_classes)
    metrics = model.evaluate(X_test, y_test) # dict of metric name → float

Baselines implemented
---------------------
LogisticRegressionBaseline
    Sklearn LogisticRegression.  Fast, interpretable linear boundary.

RandomForestBaseline
    Sklearn RandomForestClassifier.  Strong non-linear tabular baseline.

MLPBaseline
    PyTorch 3-layer fully-connected network with BatchNorm and Dropout.

LSTMBaseline
    PyTorch single-layer LSTM classifier.  Treats each row as a single
    timestep (sequence_length=1) unless ``sequence_length > 1``.

Each class stores its own ``feature_names`` so SHAP can display them.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import label_binarize

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════════════════════

class BaseClassifier(ABC):
    """Common interface for all FGI-XAD baseline classifiers."""

    def __init__(self, name: str, feature_names: list[str] | None = None) -> None:
        self.name = name
        self.feature_names: list[str] = feature_names or []
        self._is_fitted: bool = False
        self.train_time_seconds: float = 0.0

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "BaseClassifier":
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Compute standard binary-classification metrics.

        Parameters
        ----------
        X : np.ndarray
        y : np.ndarray — ground-truth integer labels

        Returns
        -------
        dict with keys: accuracy, precision, recall, f1, fpr, roc_auc, pr_auc
        """
        from src.evaluation.metrics import compute_metrics
        preds = self.predict(X)
        probas = self.predict_proba(X)
        pos_probas = probas[:, 1] if probas.shape[1] > 1 else probas[:, 0]
        return compute_metrics(y, preds, pos_probas)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, fitted={self._is_fitted})"


# ═══════════════════════════════════════════════════════════════════════════════
# Sklearn wrappers
# ═══════════════════════════════════════════════════════════════════════════════

class LogisticRegressionBaseline(BaseClassifier):
    """Logistic Regression baseline (sklearn).

    Parameters
    ----------
    C : float
        Inverse regularisation strength.
    max_iter : int
        Maximum solver iterations.
    feature_names : list[str] | None
        Human-readable feature names.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__("LogisticRegression", feature_names)
        self._model = LogisticRegression(C=C, max_iter=max_iter, n_jobs=-1, random_state=42)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LogisticRegressionBaseline":
        t0 = time.perf_counter()
        self._model.fit(X_train, y_train)
        self.train_time_seconds = time.perf_counter() - t0
        self._is_fitted = True
        log.info("LR fitted", extra={"train_time_s": round(self.train_time_seconds, 3)})
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)

    @property
    def coef(self) -> np.ndarray:
        """Coefficient vector (useful for feature importance)."""
        return self._model.coef_.flatten()


class RandomForestBaseline(BaseClassifier):
    """Random Forest baseline (sklearn).

    Parameters
    ----------
    n_estimators : int
        Number of trees.
    max_depth : int | None
        Maximum tree depth.  ``None`` → expand until leaves are pure.
    feature_names : list[str] | None
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__("RandomForest", feature_names)
        self._model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=42,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "RandomForestBaseline":
        t0 = time.perf_counter()
        self._model.fit(X_train, y_train)
        self.train_time_seconds = time.perf_counter() - t0
        self._is_fitted = True
        log.info("RF fitted", extra={"train_time_s": round(self.train_time_seconds, 3)})
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)

    @property
    def feature_importances(self) -> np.ndarray:
        """Gini-based feature importances from the RF."""
        return self._model.feature_importances_


# ═══════════════════════════════════════════════════════════════════════════════
# PyTorch helpers
# ═══════════════════════════════════════════════════════════════════════════════

class _EarlyStopping:
    """Simple early stopping tracker."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-5) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._best: float = float("inf")
        self._counter: int = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self._best - self.min_delta:
            self._best = val_loss
            self._counter = 0
        else:
            self._counter += 1
        return self._counter >= self.patience


def _to_tensor(X: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(X, dtype=torch.float32, device=device)


def _to_label_tensor(y: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(y, dtype=torch.long, device=device)


class _PyTorchClassifier(BaseClassifier):
    """Base class for PyTorch-based classifiers."""

    def __init__(
        self,
        name: str,
        n_classes: int = 2,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
        device: str | torch.device = "cpu",
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__(name, feature_names)
        self.n_classes = n_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = torch.device(device) if isinstance(device, str) else device
        self._net: nn.Module | None = None

    def _build_net(self, input_size: int) -> nn.Module:
        raise NotImplementedError

    def _train_epoch(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
    ) -> float:
        self._net.train()  # type: ignore[union-attr]
        perm = torch.randperm(len(X), device=self.device)
        X, y = X[perm], y[perm]
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(X), self.batch_size):
            xb = X[i : i + self.batch_size]
            yb = y[i : i + self.batch_size]
            optimizer.zero_grad()
            logits = self._forward(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / max(n_batches, 1)

    def _forward(self, xb: torch.Tensor) -> torch.Tensor:
        return self._net(xb)  # type: ignore[misc]

    def _val_loss(
        self,
        X_val: torch.Tensor,
        y_val: torch.Tensor,
        criterion: nn.Module,
    ) -> float:
        self._net.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            logits = self._forward(X_val)
            return criterion(logits, y_val).item()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "_PyTorchClassifier":
        input_size = X_train.shape[1]
        self._net = self._build_net(input_size).to(self.device)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        early_stopping = _EarlyStopping(patience=self.patience)

        X_t = _to_tensor(X_train, self.device)
        y_t = _to_label_tensor(y_train, self.device)
        X_v = _to_tensor(X_val, self.device) if X_val is not None else X_t
        y_v = _to_label_tensor(y_val, self.device) if y_val is not None else y_t

        t0 = time.perf_counter()
        best_val_loss = float("inf")
        best_state: dict | None = None

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(X_t, y_t, optimizer, criterion)
            val_loss = self._val_loss(X_v, y_v, criterion)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self._net.state_dict().items()}

            if early_stopping.step(val_loss):
                log.info(
                    f"{self.name} early stop",
                    extra={"epoch": epoch, "val_loss": round(val_loss, 5)},
                )
                break

            if epoch % 10 == 0:
                log.debug(
                    f"{self.name} train",
                    extra={"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5)},
                )

        # Restore best weights
        if best_state is not None:
            self._net.load_state_dict(best_state)

        self.train_time_seconds = time.perf_counter() - t0
        self._is_fitted = True
        log.info(
            f"{self.name} fitted",
            extra={"train_time_s": round(self.train_time_seconds, 3), "best_val_loss": round(best_val_loss, 5)},
        )
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        self._net.eval()  # type: ignore[union-attr]
        X_t = _to_tensor(X, self.device)
        logits = self._forward(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._net.eval()  # type: ignore[union-attr]
        X_t = _to_tensor(X, self.device)
        logits = self._forward(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# MLP Baseline
# ═══════════════════════════════════════════════════════════════════════════════

class _MLPNet(nn.Module):
    """3-layer MLP with BatchNorm and Dropout."""

    def __init__(self, input_size: int, hidden_sizes: list[int], n_classes: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_size = input_size
        for h in hidden_sizes:
            layers += [nn.Linear(in_size, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_size = h
        layers.append(nn.Linear(in_size, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPBaseline(_PyTorchClassifier):
    """3-layer MLP baseline (PyTorch).

    Parameters
    ----------
    hidden_sizes : list[int]
        Sizes of the hidden layers.  Default: [256, 128, 64].
    dropout : float
        Dropout probability applied after each hidden layer.
    lr, epochs, batch_size, patience : training hypers.
    device : torch.device or str.
    feature_names : list[str] | None.
    """

    def __init__(
        self,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.3,
        n_classes: int = 2,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
        device: str | torch.device = "cpu",
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__("MLP", n_classes, lr, epochs, batch_size, patience, device, feature_names)
        self.hidden_sizes = hidden_sizes or [256, 128, 64]
        self.dropout = dropout

    def _build_net(self, input_size: int) -> nn.Module:
        return _MLPNet(input_size, self.hidden_sizes, self.n_classes, self.dropout)


# ═══════════════════════════════════════════════════════════════════════════════
# LSTM Baseline
# ═══════════════════════════════════════════════════════════════════════════════

class _LSTMNet(nn.Module):
    """LSTM followed by a linear classification head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        n_classes: int,
        dropout: float,
        sequence_length: int,
    ) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.feature_size = input_size // sequence_length if sequence_length > 1 else input_size

        self.lstm = nn.LSTM(
            input_size=self.feature_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, input_size) → reshape to (batch, seq_len, features)
        batch = x.shape[0]
        x = x.view(batch, self.sequence_length, self.feature_size)
        out, _ = self.lstm(x)
        # Take the last timestep
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc(last)


class LSTMBaseline(_PyTorchClassifier):
    """LSTM classifier baseline (PyTorch).

    For tabular data, ``sequence_length=1`` treats each row as a single
    timestep.  For sequential data set ``sequence_length > 1``; in that
    case ``input_size`` must be divisible by ``sequence_length``.

    Parameters
    ----------
    hidden_size : int
        LSTM hidden dimension.
    num_layers : int
        Number of stacked LSTM layers.
    sequence_length : int
        Timesteps per sample.
    dropout, lr, epochs, batch_size, patience, device, feature_names.
    """

    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 1,
        sequence_length: int = 1,
        dropout: float = 0.2,
        n_classes: int = 2,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
        device: str | torch.device = "cpu",
        feature_names: list[str] | None = None,
    ) -> None:
        super().__init__("LSTM", n_classes, lr, epochs, batch_size, patience, device, feature_names)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        self.dropout = dropout

    def _build_net(self, input_size: int) -> nn.Module:
        return _LSTMNet(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            n_classes=self.n_classes,
            dropout=self.dropout,
            sequence_length=self.sequence_length,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════════════

def build_baseline_suite(
    feature_names: list[str] | None = None,
    device: str | torch.device = "cpu",
) -> list[BaseClassifier]:
    """Return one instance of every baseline model.

    Parameters
    ----------
    feature_names : list[str] | None
        Passed to each model for SHAP display.
    device : str | torch.device
        PyTorch device for neural baselines.

    Returns
    -------
    list[BaseClassifier]
    """
    return [
        LogisticRegressionBaseline(feature_names=feature_names),
        RandomForestBaseline(feature_names=feature_names),
        MLPBaseline(device=device, feature_names=feature_names),
        LSTMBaseline(device=device, feature_names=feature_names),
    ]
