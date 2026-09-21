"""
experiments/integration/run_full_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Milestone 8 entry point — Full FGI-XAD End-to-End Pipeline Integration.

Executes complete workflow:
  Raw Data → Preprocessing → Feature Selection → Federated LSTM-VAE (with DP)
           → SHAP XAI Attributions → Autonomous DRL Defense Action

Usage
-----
    # Run full end-to-end pipeline:
    python experiments/integration/run_full_pipeline.py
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
from src.pipeline import FGIXADPipeline

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 8: Full Pipeline Integration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--synthetic-samples", type=int, default=3000)
    p.add_argument("--num-clients", type=int, default=3)
    p.add_argument("--fl-rounds", type=int, default=3)
    p.add_argument("--dp-noise", type=float, default=0.5)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info("=== FGI-XAD Milestone 8: Full Pipeline Integration ===")

    # 1. Load raw data
    df = SyntheticLoader(n_samples=args.synthetic_samples, seed=args.seed).load()

    # 2. Instantiate and fit master pipeline
    pipeline = FGIXADPipeline(
        num_clients=args.num_clients,
        fl_rounds=args.fl_rounds,
        dp_noise_multiplier=args.dp_noise,
        top_k_features=25,
        device=device,
    )

    pipeline.fit(df, seed=args.seed)

    # 3. Predict on unseen sample batch
    sample_df = df.iloc[-10:].copy()
    predictions = pipeline.predict_sample(sample_df)

    out_dir = PROJECT_ROOT / args.output_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "full_pipeline_predictions.json"

    pred_dicts = [
        {
            "sample_id": p.sample_id,
            "is_anomaly": p.is_anomaly,
            "anomaly_score": round(p.anomaly_score, 4),
            "recommended_action": p.recommended_action,
            "top_drivers": [f"{name} ({val:.4f})" for name, val in p.top_feature_drivers],
        }
        for p in predictions
    ]

    with open(summary_path, "w") as f:
        json.dump(pred_dicts, f, indent=2)

    # Print Summary
    print("\n" + "=" * 72)
    print("  FGI-XAD  Milestone 8 Summary — Full End-to-End Pipeline")
    print("=" * 72)
    print(f"  Processed Samples   : {len(predictions)}")
    print(f"  Calibrated Threshold: {pipeline.model.threshold:.6f}")
    print("-" * 72)
    print("  Sample End-to-End Pipeline Execution Results:")
    for p in predictions[:5]:
        status = "ALERT (ANOMALY)" if p.is_anomaly else "NORMAL"
        print(f"  [{status:<15}] Score: {p.anomaly_score:<8.4f} -> Action: {p.recommended_action:<15}")
        print(f"     Top Drivers: {', '.join([f'{n}:{v:.2f}' for n, v in p.top_feature_drivers[:2]])}")
    print("=" * 72)
    print(f"\n  Results saved to: {summary_path}")
    print("  Next: experiments/evaluation/run_ablation_study.py  (Milestone 9)")


if __name__ == "__main__":
    main()
