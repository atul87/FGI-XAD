"""
src/evaluation/metrics.py
─────────────────────────────────────────────────────────────────────────────
Unified evaluation metrics for FGI-XAD.

All metrics are computed from scratch using scikit-learn so that results
are reproducible and not dependent on internal model state.

The single entry-point ``compute_metrics`` returns a flat dict of floats
that MLflow can log directly:

    {
        "accuracy":  0.963,
        "precision": 0.958,
        "recall":    0.961,
        "f1":        0.959,
        "fpr":       0.048,
        "roc_auc":   0.992,
        "pr_auc":    0.987,
        "tn": 1204, "fp": 62, "fn": 37, "tp": 947
    }

Additional helpers
------------------
compute_confusion_matrix  — returns and optionally saves a labelled plot
compute_roc_curve         — returns (fpr_arr, tpr_arr, thresholds)
compute_pr_curve          — returns (precision_arr, recall_arr, thresholds)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    pos_label: int = 1,
) -> dict[str, Any]:
    """Compute the standard FGI-XAD evaluation metric set.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth integer labels (binary: 0 = normal, 1 = attack).
    y_pred : np.ndarray
        Hard predicted labels from ``model.predict(X)``.
    y_proba : np.ndarray | None
        Predicted positive-class probabilities from ``model.predict_proba(X)[:,1]``.
        Required for ROC-AUC and PR-AUC.  If ``None``, those metrics are omitted.
    pos_label : int
        The positive class label (attack class).

    Returns
    -------
    dict[str, Any]
        Keys: accuracy, precision, recall, f1, fpr, roc_auc (if proba given),
        pr_auc (if proba given), tn, fp, fn, tp.
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_auc_score,
        average_precision_score,
    )

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # For binary: [[TN, FP], [FN, TP]]
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    else:
        tn = fp = fn = tp = 0
        fpr = 0.0

    metrics: dict[str, Any] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            metrics["roc_auc"] = float("nan")
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_proba, pos_label=pos_label))
        except ValueError:
            metrics["pr_auc"] = float("nan")

    log.debug("Metrics computed", extra={k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})
    return metrics


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
    save_path: str | Path | None = None,
    title: str = "Confusion Matrix",
) -> np.ndarray:
    """Compute (and optionally save) a normalised confusion matrix plot.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
    class_names : list[str] | None
        Display labels.  Defaults to ["Normal", "Attack"].
    save_path : str | Path | None
        If provided, save the figure to this path (PNG).
    title : str
        Plot title.

    Returns
    -------
    np.ndarray
        The confusion matrix array (counts, not normalised).
    """
    from sklearn.metrics import confusion_matrix as sk_cm
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend

    cm = sk_cm(y_true, y_pred)
    class_names = class_names or ["Normal", "Attack"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    if save_path:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(sp, dpi=150, bbox_inches="tight")
        log.info("Confusion matrix saved", extra={"path": str(sp)})
    plt.close(fig)
    return cm


def compute_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: str | Path | None = None,
    model_name: str = "Model",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute and optionally plot the ROC curve.

    Returns
    -------
    tuple (fpr_arr, tpr_arr, thresholds)
    """
    from sklearn.metrics import roc_curve, roc_auc_score
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg")

    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    if save_path:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr_arr, tpr_arr, lw=2, label=f"{model_name} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("ROC curve saved", extra={"path": str(sp), "auc": round(auc, 4)})

    return fpr_arr, tpr_arr, thresholds


def compute_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: str | Path | None = None,
    model_name: str = "Model",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute and optionally plot the Precision-Recall curve.

    Returns
    -------
    tuple (precision_arr, recall_arr, thresholds)
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score
    import matplotlib.pyplot as plt
    import matplotlib

    matplotlib.use("Agg")

    precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    if save_path:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(recall_arr, precision_arr, lw=2, label=f"{model_name} (AP={ap:.3f})")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("PR curve saved", extra={"path": str(sp), "ap": round(ap, 4)})

    return precision_arr, recall_arr, thresholds


def format_metrics_table(results: dict[str, dict[str, float]]) -> str:
    """Format a dict-of-dicts as a human-readable ASCII table.

    Parameters
    ----------
    results : dict[model_name -> metrics_dict]

    Returns
    -------
    str
        Formatted table string.

    Example
    -------
    >>> print(format_metrics_table({"LR": {"accuracy": 0.91, "f1": 0.89}}))
    Model         Accuracy  Precision  Recall    F1        FPR       ROC-AUC
    LR            0.9100    -          -         0.8900    -         -
    """
    cols = ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"]
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "FPR", "ROC-AUC", "PR-AUC"]
    col_w = 10

    header_row = f"{'Model':<16}" + "".join(f"{h:<{col_w}}" for h in headers[1:])
    sep = "-" * len(header_row)
    rows = [header_row, sep]

    for model_name, m in results.items():
        row = f"{model_name:<16}"
        for col in cols:
            val = m.get(col)
            row += f"{val:.4f}    " if isinstance(val, float) else f"{'N/A':<{col_w}}"
        rows.append(row)

    return "\n".join(rows)
