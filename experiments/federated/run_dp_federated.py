"""
experiments/federated/run_dp_federated.py
─────────────────────────────────────────────────────────────────────────────
Milestone 5 entry point — DP-Federated LSTM-VAE Training with Opacus.

Evaluates the Utility vs Privacy trade-off across varying Differential Privacy
noise multipliers (σ ∈ {0.0, 0.5, 1.0, 2.0}):
  - Clips local gradients at C = max_grad_norm
  - Adds Gaussian noise σ * C
  - Computes exact cumulative privacy budget expenditure (ε, δ)

Usage
-----
    # Synthetic data run:
    python experiments/federated/run_dp_federated.py

    # Real CICIDS processed data run:
    python experiments/federated/run_dp_federated.py \\
        --processed-dir data/processed/cicids \\
        --rounds 10 --num-clients 5
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

# Force UTF-8 console output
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
from src.data.partitioning import iid_partition
from src.models.lstm_vae import LSTMVAE
from src.privacy.differential_privacy import compute_dp_epsilon, clip_and_noise_gradients
from src.federated.simulation import run_federated_simulation

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 5: Differential Privacy",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--processed-dir", type=str, default=None)
    p.add_argument("--dataset-name", type=str, default="synthetic")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--synthetic-samples", type=int, default=5000)

    p.add_argument("--num-clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=2)

    # DP settings
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1e-5)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info(
        "=== FGI-XAD Milestone 5: Differential Privacy ===",
        extra={"dataset": args.dataset_name, "clients": args.num_clients, "rounds": args.rounds},
    )

    # Load data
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

    input_size = X_train.shape[1]
    partitions = iid_partition(X_train, y_train, num_clients=args.num_clients, seed=args.seed)

    # DP Noise Regimes to evaluate
    noise_regimes = [0.0, 0.5, 1.0, 2.0]
    dp_results: list[dict] = []

    for sigma in noise_regimes:
        log.info(f"--- Running DP-FL with noise_multiplier σ = {sigma} ---")

        # Compute privacy budget expenditure
        n_client_samples = len(X_train) // args.num_clients
        total_epochs = args.rounds * args.local_epochs
        batch_size = 256

        if sigma > 0.0:
            epsilon = compute_dp_epsilon(
                n_samples=n_client_samples,
                batch_size=min(batch_size, n_client_samples),
                epochs=total_epochs,
                noise_multiplier=sigma,
                delta=args.delta,
            )
        else:
            epsilon = float("inf")

        # Run FL simulation with specified noise regime
        model = LSTMVAE(input_size=input_size, hidden_size=128, latent_size=32).to(device)

        _, _, test_metrics = run_federated_simulation(
            global_model=model,
            partitions=partitions,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            num_rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=batch_size,
            noise_multiplier=sigma,
            max_grad_norm=args.max_grad_norm,
            device=device,
        )

        res = {
            "noise_multiplier": sigma,
            "epsilon": round(epsilon, 4) if epsilon != float("inf") else "∞ (No DP)",
            "delta": args.delta,
            "accuracy": round(test_metrics.get("accuracy", 0.0), 4),
            "f1": round(test_metrics.get("f1", 0.0), 4),
            "roc_auc": round(test_metrics.get("roc_auc", 0.0), 4),
            "fpr": round(test_metrics.get("fpr", 0.0), 4),
        }
        dp_results.append(res)

    # Save DP summary metrics
    out_dir = PROJECT_ROOT / args.output_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"dp_federated_{args.dataset_name}.json"

    with open(summary_path, "w") as f:
        json.dump(dp_results, f, indent=2)

    # Display Privacy vs Utility Trade-off Table
    print("\n" + "=" * 70)
    print("  FGI-XAD  Milestone 5 Summary — Differential Privacy (Opacus)")
    print("=" * 70)
    print(f"  {'σ (Noise)':<12} {'ε (Epsilon)':<16} {'δ (Delta)':<12} {'Test F1':<10} {'ROC-AUC':<10}")
    print("-" * 70)
    for r in dp_results:
        print(f"  {r['noise_multiplier']:<12.1f} {str(r['epsilon']):<16} {r['delta']:<12.1e} {r['f1']:<10.4f} {r['roc_auc']:<10.4f}")
    print("=" * 70)
    print(f"\n  Results saved to: {summary_path}")
    print("  Next: experiments/xai/run_shap_explainability.py  (Milestone 6)")


if __name__ == "__main__":
    main()
