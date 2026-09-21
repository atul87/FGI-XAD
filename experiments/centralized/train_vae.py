"""
experiments/centralized/train_vae.py
─────────────────────────────────────────────────────────────────────────────
Milestone 3 entry point — LSTM-VAE Anomaly Detector.

Trains the LSTM-VAE on NORMAL TRAFFIC ONLY from the training split, then:

  1. Calibrates the anomaly threshold on the validation set (Youden's J).
  2. Evaluates on the held-out test set — never used during training or
     threshold selection.
  3. Saves checkpoint, training history plot, and JSON metrics.

Usage
-----
    # Synthetic data (no real dataset needed):
    python experiments/centralized/train_vae.py

    # CICIDS-2017 processed splits from Milestone 1:
    python experiments/centralized/train_vae.py \\
        --processed-dir data/processed/cicids \\
        --dataset-name CICIDS2017

    # Full hyper-param run:
    python experiments/centralized/train_vae.py \\
        --hidden-size 256 --latent-size 64 --beta 2.0 --epochs 100 \\
        --threshold-method f1_optimal
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

# UTF-8 safe output on Windows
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
from src.models.lstm_vae import LSTMVAE, VAETrainer, evaluate_vae

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 3: LSTM-VAE",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--processed-dir", type=str, default=None,
                   help="Milestone-1 output dir with X_train.npy etc. "
                        "Omit to use synthetic data.")
    p.add_argument("--dataset-name", type=str, default="synthetic")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--synthetic-samples", type=int, default=5000)

    # VAE architecture
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--latent-size", type=int, default=32)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=1.0,
                   help="KL weight (beta-VAE).")
    p.add_argument("--recon-loss", choices=["mse", "bce"], default="mse")

    # Training
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--threshold-method",
                   choices=["youden", "percentile", "f1_optimal"],
                   default="youden")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def _load_splits(processed_dir: Path):
    def npy(name): return np.load(processed_dir / f"{name}.npy")
    return (npy("X_train"), npy("y_train"),
            npy("X_val"),   npy("y_val"),
            npy("X_test"),  npy("y_test"))


def _synthetic_splits(n_samples: int, seed: int):
    df = SyntheticLoader(n_samples=n_samples, seed=seed).load()
    prep = Preprocessor(
        label_column="Label", benign_label="BENIGN",
        label_mode="binary", handle_inf=True, handle_nan="median", scaler="standard",
    )
    X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(df, seed=seed)
    sel = FeatureSelector(method="variance_mutual_info", variance_threshold=0.001,
                          top_k=25, feature_names=prep.feature_names)
    X_train = sel.fit_transform(X_train, y_train)
    X_val   = sel.transform(X_val)
    X_test  = sel.transform(X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test


def _save_history_plot(history: dict, save_path: Path) -> None:
    """Save a training/validation loss curve plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Total loss
        axes[0].plot(history["train_loss"], label="Train loss")
        axes[0].plot(history["val_loss"],   label="Val loss")
        axes[0].set(xlabel="Epoch", ylabel="VAE Loss", title="Training Curve")
        axes[0].legend()

        # Decomposed loss
        axes[1].plot(history["train_recon"], label="Reconstruction")
        axes[1].plot(history["train_kl"],    label="KL divergence")
        axes[1].set(xlabel="Epoch", ylabel="Loss Component", title="Loss Decomposition")
        axes[1].legend()

        plt.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("Training curve saved", extra={"path": str(save_path)})
    except Exception as exc:
        log.warning("Could not save training plot", extra={"error": str(exc)})


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console",
                      log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info("=== FGI-XAD Milestone 3: LSTM-VAE ===",
             extra={"dataset": args.dataset_name, "seed": args.seed,
                    "device": str(device)})

    # ── Load data ──────────────────────────────────────────────────────────────
    if args.processed_dir:
        pd = PROJECT_ROOT / args.processed_dir
        if not pd.exists():
            log.error("processed-dir not found", extra={"path": str(pd)})
            sys.exit(1)
        X_train, y_train, X_val, y_val, X_test, y_test = _load_splits(pd)
    else:
        log.info("No --processed-dir; using synthetic data")
        X_train, y_train, X_val, y_val, X_test, y_test = \
            _synthetic_splits(args.synthetic_samples, args.seed)

    # CRITICAL: VAE trains on NORMAL traffic only
    X_train_normal = X_train[y_train == 0]
    input_size = X_train.shape[1]

    log.info(
        "Data ready",
        extra={
            "train_normal": len(X_train_normal),
            "train_attack_filtered_out": int((y_train == 1).sum()),
            "val": len(y_val),
            "test": len(y_test),
            "input_size": input_size,
        },
    )

    # ── Build model ────────────────────────────────────────────────────────────
    model = LSTMVAE(
        input_size=input_size,
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        seq_len=1,
        num_layers=args.num_layers,
        dropout=args.dropout,
        beta=args.beta,
        reconstruction_loss=args.recon_loss,
    )
    log.info(
        "LSTM-VAE architecture",
        extra={
            "input_size": input_size,
            "hidden_size": args.hidden_size,
            "latent_size": args.latent_size,
            "beta": args.beta,
            "params": sum(p.numel() for p in model.parameters()),
        },
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    out = PROJECT_ROOT / args.output_dir
    ckpt_path = out / "checkpoints" / f"lstm_vae_{args.dataset_name}.pt"

    trainer = VAETrainer(model, lr=args.lr, device=str(device))
    history = trainer.fit(
        X_train_normal=X_train_normal,
        X_val=X_val,
        y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        calibrate_threshold=True,
        threshold_method=args.threshold_method,
        checkpoint_path=ckpt_path,
    )

    # ── Evaluate on test set ───────────────────────────────────────────────────
    log.info("Evaluating on held-out test set")
    test_metrics = evaluate_vae(model, X_test, y_test)
    test_metrics["dataset"] = args.dataset_name
    test_metrics["model"] = "LSTM-VAE"
    test_metrics["epochs_trained"] = len(history["train_loss"])

    log.info(
        "LSTM-VAE test results",
        extra={k: round(v, 4) if isinstance(v, float) else v
               for k, v in test_metrics.items()},
    )

    # ── Save artefacts ─────────────────────────────────────────────────────────
    metrics_dir = out / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"lstm_vae_{args.dataset_name}.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {k: int(v) if isinstance(v, (int, np.integer))
             else round(v, 6) if isinstance(v, float) else v
             for k, v in test_metrics.items()},
            f, indent=2,
        )

    _save_history_plot(history, out / "plots" / f"lstm_vae_{args.dataset_name}_loss.png")

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  FGI-XAD  Milestone 3 Summary — LSTM-VAE")
    print("=" * 62)
    print(f"  Dataset          : {args.dataset_name.upper()}")
    print(f"  Normal train     : {len(X_train_normal)}")
    print(f"  Epochs trained   : {len(history['train_loss'])}")
    print(f"  Threshold        : {model.threshold:.6f}  ({args.threshold_method})")
    print(f"  Accuracy         : {test_metrics.get('accuracy', 0):.4f}")
    print(f"  F1               : {test_metrics.get('f1', 0):.4f}")
    print(f"  ROC-AUC          : {test_metrics.get('roc_auc', 0):.4f}")
    print(f"  PR-AUC           : {test_metrics.get('pr_auc', 0):.4f}")
    print(f"  FPR              : {test_metrics.get('fpr', 0):.4f}")
    print(f"  Checkpoint       : {ckpt_path}")
    print(f"  Metrics saved    : {metrics_path}")
    print("=" * 62)
    print("\n  Next: experiments/federated/run_federated_vae.py  (Milestone 4)")


if __name__ == "__main__":
    main()
