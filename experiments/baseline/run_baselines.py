"""
experiments/baseline/run_baselines.py
─────────────────────────────────────────────────────────────────────────────
Milestone 2 entry point — Baseline Models.

Loads the processed splits produced by Milestone 1, trains all four
baseline classifiers (LR, RF, MLP, LSTM), and evaluates them on the
held-out test set.

Usage
-----
    # Fast run on synthetic data (no real dataset needed):
    python experiments/baseline/run_baselines.py

    # Run on real CICIDS-2017 processed splits:
    python experiments/baseline/run_baselines.py \\
        --processed-dir data/processed/cicids \\
        --dataset-name CICIDS2017

    # Enable MLflow tracking:
    python experiments/baseline/run_baselines.py --mlflow
"""

from __future__ import annotations

import argparse
import json
import sys
import io
from pathlib import Path

import numpy as np

# Ensure UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed, get_device
from src.utils.logger import configure_logging, get_logger
from src.data.loaders import SyntheticLoader
from src.data.preprocessing import Preprocessor
from src.data.feature_engineering import FeatureSelector
from src.evaluation.benchmarks import run_baseline_suite

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FGI-XAD Milestone 2: Baseline Models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help=(
            "Directory containing X_train.npy, y_train.npy, etc. from Milestone 1. "
            "If absent, re-runs preprocessing on synthetic data."
        ),
    )
    parser.add_argument(
        "--feature-list",
        type=str,
        default=None,
        help="Path to feature_list.json produced by Milestone 1.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="synthetic",
        help="Name tag for saved results.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Root directory for plots and metrics JSON.",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=5_000,
        help="Number of synthetic samples (used when --processed-dir is absent).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlflow", action="store_true", help="Log to MLflow.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def _load_processed_splits(processed_dir: Path) -> tuple:
    """Load .npy splits from a Milestone-1 output directory."""
    def npy(name: str) -> np.ndarray:
        return np.load(processed_dir / f"{name}.npy")

    return (
        npy("X_train"), npy("y_train"),
        npy("X_val"),   npy("y_val"),
        npy("X_test"),  npy("y_test"),
    )


def _build_synthetic_splits(n_samples: int, seed: int) -> tuple:
    """Generate synthetic data and run the preprocessing pipeline."""
    df = SyntheticLoader(n_samples=n_samples, seed=seed).load()
    prep = Preprocessor(
        label_column="Label", benign_label="BENIGN",
        label_mode="binary", handle_inf=True, handle_nan="median", scaler="standard",
    )
    X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(df, seed=seed)
    selector = FeatureSelector(
        method="variance_mutual_info", variance_threshold=0.001, top_k=25,
        feature_names=prep.feature_names,
    )
    X_train = selector.fit_transform(X_train, y_train)
    X_val   = selector.transform(X_val)
    X_test  = selector.transform(X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test, selector.selected_names


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info("=== FGI-XAD Milestone 2: Baseline Models ===",
             extra={"dataset": args.dataset_name, "seed": args.seed})

    feature_names: list[str] | None = None

    # ── Load splits ────────────────────────────────────────────────────────────
    if args.processed_dir:
        processed_dir = PROJECT_ROOT / args.processed_dir
        if not processed_dir.exists():
            log.error("processed-dir not found; run milestone1_run.py first.",
                      extra={"path": str(processed_dir)})
            sys.exit(1)

        log.info("Loading splits from disk", extra={"dir": str(processed_dir)})
        X_train, y_train, X_val, y_val, X_test, y_test = _load_processed_splits(processed_dir)

        # Try to load feature names
        feat_path = Path(args.feature_list) if args.feature_list else processed_dir / "feature_list.json"
        if feat_path.exists():
            feat_data = json.loads(feat_path.read_text())
            feature_names = feat_data.get("selected_names")
    else:
        log.info("No --processed-dir given; using synthetic data")
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names = \
            _build_synthetic_splits(args.synthetic_samples, args.seed)

    log.info(
        "Data ready",
        extra={
            "train": X_train.shape,
            "val": X_val.shape,
            "test": X_test.shape,
            "attack_rate_train": f"{y_train.mean():.3f}",
            "attack_rate_test": f"{y_test.mean():.3f}",
        },
    )

    # ── Run baseline suite ─────────────────────────────────────────────────────
    output_dir = PROJECT_ROOT / args.output_dir
    results = run_baseline_suite(
        X_train, y_train, X_val, y_val, X_test, y_test,
        feature_names=feature_names,
        output_dir=output_dir,
        dataset_name=args.dataset_name,
        device=str(device),
        use_mlflow=args.mlflow,
    )

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n=== Milestone 2 Complete ===")
    print(f"  Models evaluated     : {len(results)}")
    best_name = max(results, key=lambda n: results[n].get("f1", 0.0))
    best_f1   = results[best_name].get("f1", 0.0)
    print(f"  Best F1              : {best_name}  F1={best_f1:.4f}")
    print(f"  Results saved to     : {output_dir / 'metrics'}")
    print(f"\n  Next: python experiments/centralized/train_vae.py  (Milestone 3)")


if __name__ == "__main__":
    main()
