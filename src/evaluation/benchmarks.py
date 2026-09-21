"""
src/evaluation/benchmarks.py
─────────────────────────────────────────────────────────────────────────────
Baseline benchmark runner for FGI-XAD.

Trains every baseline model, computes metrics on the held-out test set,
saves confusion matrices and ROC/PR curves, and optionally logs everything
to MLflow.

Usage
-----
    from src.evaluation.benchmarks import run_baseline_suite
    results = run_baseline_suite(
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_names=selector.selected_names,
        output_dir="results",
        dataset_name="CICIDS2017",
        use_mlflow=True,
    )
    # results: dict[model_name -> metrics_dict]
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.models.classifiers import (
    BaseClassifier,
    build_baseline_suite,
)
from src.evaluation.metrics import (
    compute_metrics,
    compute_confusion_matrix,
    compute_roc_curve,
    compute_pr_curve,
    format_metrics_table,
)

log = logging.getLogger(__name__)


def run_baseline_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str] | None = None,
    output_dir: str | Path = "results",
    dataset_name: str = "dataset",
    device: str = "cpu",
    use_mlflow: bool = False,
    mlflow_experiment: str = "FGI-XAD-Baselines",
) -> dict[str, dict[str, Any]]:
    """Train all baselines and evaluate on the test set.

    Parameters
    ----------
    X_train, y_train : np.ndarray
        Training features and labels.
    X_val, y_val : np.ndarray
        Validation features and labels (used for early stopping in PyTorch models).
    X_test, y_test : np.ndarray
        Held-out test features and labels.  **Never used during training.**
    feature_names : list[str] | None
        Human-readable feature names for plots.
    output_dir : str | Path
        Root directory for saving plots, confusion matrices, and JSON.
    dataset_name : str
        Used in file naming and MLflow tags.
    device : str
        PyTorch device for MLP/LSTM.
    use_mlflow : bool
        If True, log parameters + metrics + artifacts to MLflow.
    mlflow_experiment : str
        MLflow experiment name (created if absent).

    Returns
    -------
    dict[model_name -> metrics_dict]
        All computed metrics for every baseline.
    """
    out = Path(output_dir)
    metrics_dir = out / "metrics"
    cm_dir = out / "confusion_matrices"
    plots_dir = out / "plots"
    for d in [metrics_dir, cm_dir, plots_dir]:
        d.mkdir(parents=True, exist_ok=True)

    mlflow_run = None
    if use_mlflow:
        try:
            import mlflow
            mlflow.set_experiment(mlflow_experiment)
            log.info("MLflow experiment set", extra={"experiment": mlflow_experiment})
        except ImportError:
            log.warning("MLflow not installed; skipping experiment tracking.")
            use_mlflow = False

    models = build_baseline_suite(feature_names=feature_names, device=device)
    all_results: dict[str, dict[str, Any]] = {}

    for model in models:
        log.info(f"=== Training {model.name} ===")
        t_start = time.perf_counter()

        # ── Train ─────────────────────────────────────────────────────────────
        if hasattr(model, "_net"):
            # PyTorch models accept val data for early stopping
            model.fit(X_train, y_train, X_val=X_val, y_val=y_val)  # type: ignore[call-arg]
        else:
            model.fit(X_train, y_train)

        # ── Evaluate on test set ──────────────────────────────────────────────
        y_pred = model.predict(X_test)
        y_proba_mat = model.predict_proba(X_test)
        y_proba = y_proba_mat[:, 1] if y_proba_mat.shape[1] > 1 else y_proba_mat[:, 0]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        metrics["train_time_s"] = round(model.train_time_seconds, 3)
        metrics["model"] = model.name
        metrics["dataset"] = dataset_name

        all_results[model.name] = metrics

        log.info(
            f"{model.name} results",
            extra={k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        )

        # ── Confusion matrix ──────────────────────────────────────────────────
        cm_path = cm_dir / f"{dataset_name}_{model.name}_cm.png"
        compute_confusion_matrix(
            y_test, y_pred,
            class_names=["Normal", "Attack"],
            save_path=cm_path,
            title=f"{model.name} — {dataset_name}",
        )

        # ── ROC + PR curves ───────────────────────────────────────────────────
        roc_path = plots_dir / f"{dataset_name}_{model.name}_roc.png"
        pr_path = plots_dir / f"{dataset_name}_{model.name}_pr.png"
        compute_roc_curve(y_test, y_proba, save_path=roc_path, model_name=model.name)
        compute_pr_curve(y_test, y_proba, save_path=pr_path, model_name=model.name)

        # ── MLflow logging ────────────────────────────────────────────────────
        if use_mlflow:
            import mlflow
            with mlflow.start_run(run_name=f"{model.name}_{dataset_name}"):
                mlflow.set_tags({"model": model.name, "dataset": dataset_name})
                float_metrics = {k: v for k, v in metrics.items() if isinstance(v, float)}
                mlflow.log_metrics(float_metrics)
                mlflow.log_artifact(str(cm_path))
                mlflow.log_artifact(str(roc_path))
                mlflow.log_artifact(str(pr_path))

    # ── Save JSON summary ─────────────────────────────────────────────────────
    summary_path = metrics_dir / f"baseline_{dataset_name}.json"
    # Convert numpy ints to Python ints for JSON serialisation
    serialisable = {
        name: {k: int(v) if isinstance(v, (np.integer,)) else v for k, v in m.items()}
        for name, m in all_results.items()
    }
    with open(summary_path, "w") as f:
        json.dump(serialisable, f, indent=2)
    log.info("Baseline results saved", extra={"path": str(summary_path)})

    # ── Print comparison table ────────────────────────────────────────────────
    float_results = {
        name: {k: v for k, v in m.items() if isinstance(v, float)}
        for name, m in all_results.items()
    }
    table = format_metrics_table(float_results)
    print(f"\n=== Baseline Results — {dataset_name} ===\n")
    print(table)
    print()

    return all_results
