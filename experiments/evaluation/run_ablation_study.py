"""
experiments/evaluation/run_ablation_study.py
─────────────────────────────────────────────────────────────────────────────
Milestone 9 entry point — Systematic Component Ablation & Statistical Study.

Evaluates 5 Configurations:
  1. Full FGI-XAD
  2. w/o Differential Privacy
  3. w/o Federated Learning
  4. w/o XAI (SHAP)
  5. w/o Generative VAE (Supervised Baseline)

Statistical Outputs:
  - 95% Confidence Intervals for F1, ROC-AUC, and DRL Reward
  - Paired t-test p-values comparing Full FGI-XAD against ablations (p < 0.05)

Usage
-----
    python experiments/evaluation/run_ablation_study.py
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
from src.evaluation.ablation import AblationStudy, perform_ttest

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 9: Ablation & Statistical Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--synthetic-samples", type=int, default=2000)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info("=== FGI-XAD Milestone 9: Ablation & Statistical Evaluation ===")

    # Load data
    df = SyntheticLoader(n_samples=args.synthetic_samples, seed=args.seed).load()
    prep = Preprocessor(label_column="Label", benign_label="BENIGN", label_mode="binary")
    X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(df, seed=args.seed)
    sel = FeatureSelector(method="variance_mutual_info", top_k=20, feature_names=prep.feature_names)
    X_train = sel.fit_transform(X_train, y_train)
    X_val   = sel.transform(X_val)
    X_test  = sel.transform(X_test)

    configs = [
        "Full FGI-XAD",
        "w/o Differential Privacy",
        "w/o Federated Learning",
        "w/o XAI (SHAP)",
        "Supervised Baseline",
    ]

    study = AblationStudy(
        X_train, y_train, X_val, y_val, X_test, y_test,
        seeds=[42, 43],
        device=device,
    )

    results = []
    for cfg in configs:
        log.info(f"Evaluating configuration: {cfg}")
        res = study.run_configuration(cfg)
        results.append(res)

    full_res = results[0]
    output_summary = []

    for res in results:
        t_stat, p_val = perform_ttest(full_res.f1_scores, res.f1_scores) if res.config_name != "Full FGI-XAD" else (0.0, 1.0)
        output_summary.append({
            "configuration": res.config_name,
            "f1_mean": round(res.f1_mean, 4),
            "f1_ci95": [round(c, 4) for c in res.f1_ci95],
            "auc_mean": round(res.auc_mean, 4),
            "reward_mean": round(res.reward_mean, 2),
            "p_value_vs_full": round(p_val, 4) if p_val != 1.0 else "N/A (Baseline)",
        })

    out_dir = PROJECT_ROOT / args.output_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "ablation_study_summary.json"

    with open(summary_path, "w") as f:
        json.dump(output_summary, f, indent=2)

    # Print Summary Table
    print("\n" + "=" * 78)
    print("  FGI-XAD  Milestone 9 Summary — Ablation & Statistical Significance")
    print("=" * 78)
    print(f"  {'Configuration':<26} {'F1 (Mean ± CI95)':<22} {'ROC-AUC':<10} {'Reward':<10} {'p-value':<8}")
    print("-" * 78)
    for r in output_summary:
        ci_str = f"{r['f1_mean']:.3f} [{r['f1_ci95'][0]:.3f},{r['f1_ci95'][1]:.3f}]"
        print(f"  {r['configuration']:<26} {ci_str:<22} {r['auc_mean']:<10.4f} {r['reward_mean']:<10.1f} {str(r['p_value_vs_full']):<8}")
    print("=" * 78)
    print(f"\n  Results saved to: {summary_path}")
    print("  Next: backend/main.py & frontend/  (Milestone 10)")


if __name__ == "__main__":
    main()
