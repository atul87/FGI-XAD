"""
experiments/xai/run_shap_explainability.py
─────────────────────────────────────────────────────────────────────────────
Milestone 6 entry point — SHAP Explainability Pipeline.

Loads trained LSTM-VAE (or baseline models), identifies anomalous traffic
instances, and computes SHAP feature attribution vectors.

Key Outputs:
- Per-sample top feature drivers
- Global feature importance rankings across attack traffic
- SHAP summary plots
- DRL-ready XAI feature attribution state vectors (Milestone 7 bridge)

Usage
-----
    # Run with synthetic data and trained VAE checkpoint:
    python experiments/xai/run_shap_explainability.py

    # Run with custom dataset:
    python experiments/xai/run_shap_explainability.py \\
        --processed-dir data/processed/cicids \\
        --checkpoint results/checkpoints/lstm_vae_synthetic.pt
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
from src.models.lstm_vae import LSTMVAE, VAETrainer
from src.xai.shap_explainer import SHAPExplainer

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 6: SHAP Explainability",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--processed-dir", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--dataset-name", type=str, default="synthetic")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--synthetic-samples", type=int, default=5000)
    p.add_argument("--explain-samples", type=int, default=50)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info("=== FGI-XAD Milestone 6: SHAP Explainability ===", extra={"dataset": args.dataset_name})

    feature_names: list[str] | None = None

    # Load data
    if args.processed_dir:
        pd = PROJECT_ROOT / args.processed_dir
        X_train = np.load(pd / "X_train.npy")
        y_train = np.load(pd / "y_train.npy")
        X_val   = np.load(pd / "X_val.npy")
        y_val   = np.load(pd / "y_val.npy")
        X_test  = np.load(pd / "X_test.npy")
        y_test  = np.load(pd / "y_test.npy")

        feat_path = pd / "feature_list.json"
        if feat_path.exists():
            feature_names = json.loads(feat_path.read_text()).get("selected_names")
    else:
        df = SyntheticLoader(n_samples=args.synthetic_samples, seed=args.seed).load()
        prep = Preprocessor(label_column="Label", benign_label="BENIGN", label_mode="binary")
        X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(df, seed=args.seed)
        sel = FeatureSelector(method="variance_mutual_info", top_k=25, feature_names=prep.feature_names)
        X_train = sel.fit_transform(X_train, y_train)
        X_val   = sel.transform(X_val)
        X_test  = sel.transform(X_test)
        feature_names = sel.selected_names

    input_size = X_train.shape[1]
    X_train_normal = X_train[y_train == 0]

    # Load model or train a lightweight model
    model = LSTMVAE(input_size=input_size, hidden_size=128, latent_size=32).to(device)

    if args.checkpoint and Path(args.checkpoint).exists():
        log.info("Loading VAE from checkpoint", extra={"path": args.checkpoint})
        VAETrainer.load_checkpoint(args.checkpoint, model, device=device)
    else:
        log.info("No checkpoint provided; training fast VAE for SHAP explanation")
        trainer = VAETrainer(model, device=device)
        trainer.fit(X_train_normal, X_val, y_val, epochs=10, batch_size=256, patience=5)

    # Initialize SHAP explainer
    explainer = SHAPExplainer(
        predict_fn=model.anomaly_scores,
        background_data=X_train_normal,
        feature_names=feature_names,
        n_background_samples=30,
    )

    # Explain test attack instances
    attack_mask = y_test == 1
    X_attacks = X_test[attack_mask] if attack_mask.any() else X_test[:20]

    log.info(f"Explaining {min(len(X_attacks), args.explain_samples)} attack instances with SHAP")
    shap_vals, global_rankings = explainer.explain_dataset(
        X_attacks, max_samples=args.explain_samples
    )

    # Explain single sample and extract DRL state vector
    sample_exp = explainer.explain_instance(X_attacks[0], top_k=5)
    drl_state_vec = explainer.generate_drl_state_features(X_attacks[0], top_k=5)

    # Save results & plot
    out_dir = PROJECT_ROOT / args.output_dir
    plots_dir = out_dir / "plots"
    metrics_dir = out_dir / "metrics"
    for d in [plots_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)

    explainer.plot_summary(X_attacks, save_path=plots_dir / f"shap_summary_{args.dataset_name}.png")

    summary_file = metrics_dir / f"shap_rankings_{args.dataset_name}.json"
    with open(summary_file, "w") as f:
        json.dump(
            {
                "global_rankings": global_rankings[:15],
                "sample_top_features": sample_exp["top_features"],
                "drl_state_vector_norm": float(np.linalg.norm(drl_state_vec)),
            },
            f, indent=2,
        )

    # Summary report
    print("\n" + "=" * 66)
    print("  FGI-XAD  Milestone 6 Summary — SHAP Explainability")
    print("=" * 66)
    print(f"  Dataset                     : {args.dataset_name.upper()}")
    print(f"  Attacks explained           : {min(len(X_attacks), args.explain_samples)}")
    print(f"  Top 3 global attack drivers :")
    for feat_name, imp in global_rankings[:3]:
        print(f"    - {feat_name:<30} (SHAP importance: {imp:.6f})")
    print("-" * 66)
    print(f"  DRL state vector shape      : {drl_state_vec.shape}")
    print(f"  DRL state vector norm       : {np.linalg.norm(drl_state_vec):.4f}")
    print("=" * 66)
    print(f"\n  Plot saved to: {plots_dir / f'shap_summary_{args.dataset_name}.png'}")
    print(f"  Metrics saved to: {summary_file}")
    print("  Next: experiments/drl/train_defense_agent.py  (Milestone 7)")


if __name__ == "__main__":
    main()
