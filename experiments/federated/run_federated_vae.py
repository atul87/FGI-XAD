"""
experiments/federated/run_federated_vae.py
─────────────────────────────────────────────────────────────────────────────
Milestone 4 entry point — Federated LSTM-VAE Training with Flower.

Runs multi-client federated training using FedAvg aggregation over both:
  1. IID Client Partitions
  2. Non-IID Dirichlet Client Partitions (heterogeneous label distributions)

Compares federated performance against centralized baseline.

Usage
-----
    # Run with synthetic data (no dataset required):
    python experiments/federated/run_federated_vae.py

    # Run with processed CICIDS data from Milestone 1:
    python experiments/federated/run_federated_vae.py \\
        --processed-dir data/processed/cicids \\
        --partition-dir data/partitions/cicids \\
        --num-clients 5 --rounds 10
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

# Force UTF-8 encoding on Windows console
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
from src.data.partitioning import (
    iid_partition,
    non_iid_dirichlet_partition,
    ClientPartition,
)
from src.models.lstm_vae import LSTMVAE
from src.federated.simulation import run_federated_simulation

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 4: Federated Learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--processed-dir", type=str, default=None)
    p.add_argument("--partition-dir", type=str, default=None)
    p.add_argument("--dataset-name", type=str, default="synthetic")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--synthetic-samples", type=int, default=5000)

    # Federated hyperparams
    p.add_argument("--num-clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--dirichlet-alpha", type=float, default=0.5)

    # VAE architecture
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--latent-size", type=int, default=32)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def _load_data_and_partitions(args: argparse.Namespace) -> tuple:
    """Load splits and partitions from disk or build synthetic."""
    if args.processed_dir:
        pd = PROJECT_ROOT / args.processed_dir
        X_train = np.load(pd / "X_train.npy")
        y_train = np.load(pd / "y_train.npy")
        X_val   = np.load(pd / "X_val.npy")
        y_val   = np.load(pd / "y_val.npy")
        X_test  = np.load(pd / "X_test.npy")
        y_test  = np.load(pd / "y_test.npy")
    else:
        df = SyntheticLoader(n_samples=args.synthetic_samples, seed=args.seed).load()
        prep = Preprocessor(label_column="Label", benign_label="BENIGN", label_mode="binary")
        X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(df, seed=args.seed)
        sel = FeatureSelector(method="variance_mutual_info", top_k=25, feature_names=prep.feature_names)
        X_train = sel.fit_transform(X_train, y_train)
        X_val   = sel.transform(X_val)
        X_test  = sel.transform(X_test)

    # Build partitions
    iid_parts = iid_partition(X_train, y_train, num_clients=args.num_clients, seed=args.seed)
    dirichlet_parts = non_iid_dirichlet_partition(
        X_train, y_train, num_clients=args.num_clients, alpha=args.dirichlet_alpha, seed=args.seed
    )

    return X_train, y_train, X_val, y_val, X_test, y_test, iid_parts, dirichlet_parts


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info(
        "=== FGI-XAD Milestone 4: Federated Learning ===",
        extra={
            "dataset": args.dataset_name,
            "clients": args.num_clients,
            "rounds": args.rounds,
            "alpha": args.dirichlet_alpha,
        },
    )

    X_train, y_train, X_val, y_val, X_test, y_test, iid_parts, dirichlet_parts = (
        _load_data_and_partitions(args)
    )

    input_size = X_train.shape[1]
    out = PROJECT_ROOT / args.output_dir
    ckpt_dir = out / "checkpoints"

    # ── 1. Run IID Federated Simulation ───────────────────────────────────────
    log.info("--- Starting IID Federated Simulation ---")
    model_iid = LSTMVAE(
        input_size=input_size,
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        num_layers=args.num_layers,
        beta=args.beta,
    ).to(device)

    _, history_iid, metrics_iid = run_federated_simulation(
        global_model=model_iid,
        partitions=iid_parts,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=ckpt_dir,
        device=device,
    )

    # ── 2. Run Non-IID Dirichlet Simulation ───────────────────────────────────
    log.info("--- Starting Dirichlet Non-IID Federated Simulation ---")
    model_dirichlet = LSTMVAE(
        input_size=input_size,
        hidden_size=args.hidden_size,
        latent_size=args.latent_size,
        num_layers=args.num_layers,
        beta=args.beta,
    ).to(device)

    _, history_dirichlet, metrics_dirichlet = run_federated_simulation(
        global_model=model_dirichlet,
        partitions=dirichlet_parts,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=ckpt_dir,
        device=device,
    )

    # ── 3. Save Metrics & Results ──────────────────────────────────────────────
    metrics_dir = out / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"federated_{args.dataset_name}.json"

    results_summary = {
        "dataset": args.dataset_name,
        "num_clients": args.num_clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "dirichlet_alpha": args.dirichlet_alpha,
        "iid_metrics": metrics_iid,
        "dirichlet_metrics": metrics_dirichlet,
    }

    with open(summary_path, "w") as f:
        json.dump(results_summary, f, indent=2)

    # ── Print Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  FGI-XAD  Milestone 4 Summary — Federated Learning (Flower)")
    print("=" * 64)
    print(f"  Dataset               : {args.dataset_name.upper()}")
    print(f"  Clients               : {args.num_clients}")
    print(f"  Communication Rounds  : {args.rounds}")
    print(f"  Local Epochs          : {args.local_epochs}")
    print(f"  Dirichlet Alpha (α)   : {args.dirichlet_alpha}")
    print("-" * 64)
    print("  IID Federated Test F1         : "
          f"{metrics_iid.get('f1', 0.0):.4f}  (AUC: {metrics_iid.get('roc_auc', 0.0):.4f})")
    print("  Dirichlet Non-IID Test F1     : "
          f"{metrics_dirichlet.get('f1', 0.0):.4f}  (AUC: {metrics_dirichlet.get('roc_auc', 0.0):.4f})")
    print("=" * 64)
    print(f"\n  Results saved to: {summary_path}")
    print("  Next: experiments/federated/run_dp_federated.py  (Milestone 5)")


if __name__ == "__main__":
    main()
