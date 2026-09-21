"""
experiments/milestone1_run.py
-----------------------------------------------------------------------------
Milestone 1 end-to-end entry point.

Runs the complete data pipeline:

    Load data (CICIDS-2017 if available, synthetic otherwise)
        |
    Preprocessing (clean -> split -> scale)
        |
    Feature selection (variance + mutual information)
        |
    Federated partitioning (IID, Dirichlet non-IID, attack-subset)
        |
    Save processed splits + partitions + metadata
        |
    Print summary report

Usage
-----
    # Run with synthetic data (no real dataset required):
    python experiments/milestone1_run.py

    # Run with real CICIDS-2017 data:
    python experiments/milestone1_run.py --dataset cicids --raw-dir data/raw/CICIDS2017

    # Run with a custom number of clients:
    python experiments/milestone1_run.py --num-clients 5 --alpha 0.3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Force UTF-8 on Windows stdout so box-drawing / arrow chars render correctly.
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add project root to sys.path so `src` imports work when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.seed import set_seed, get_device
from src.utils.logger import configure_logging, get_logger
from src.data.loaders import CICIDSLoader, SyntheticLoader
from src.data.preprocessing import Preprocessor
from src.data.feature_engineering import FeatureSelector
from src.data.partitioning import (
    iid_partition,
    non_iid_dirichlet_partition,
    attack_subset_partition,
)
from src.data.research_validity import build_run_manifest, validate_research_gate, write_json

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FGI-XAD Milestone 1: Data Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=["cicids", "synthetic"],
        default="synthetic",
        help="Dataset to use. 'synthetic' runs without any real data.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/CICIDS2017",
        help="Path to the CICIDS-2017 raw CSV directory (used when --dataset cicids).",
    )
    parser.add_argument("--num-clients", type=int, default=5, help="Number of federated clients.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dirichlet concentration parameter for non-IID partitioning.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--split-protocol", choices=["auto", "random_stratified", "group_held_out"],
        default="auto",
        help="Use group-held-out for CICIDS and random stratification only for explicit synthetic runs.",
    )
    parser.add_argument(
        "--final-research-run", action="store_true",
        help="Fail unless the Research Validity Gate passes (real CICIDS + group-held-out protocol).",
    )
    parser.add_argument("--top-k-features", type=int, default=30, help="Top-K features to select.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/cicids",
        help="Directory to save processed splits and partition metadata.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=5_000,
        help="Number of samples to generate in synthetic mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_protocol = (
        "group_held_out" if args.dataset == "cicids" else "random_stratified"
    ) if args.split_protocol == "auto" else args.split_protocol
    if args.final_research_run and (args.dataset != "cicids" or split_protocol != "group_held_out"):
        raise ValueError("--final-research-run requires --dataset cicids and --split-protocol group_held_out")

    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info(
        "=== FGI-XAD Milestone 1: Data Pipeline ===",
        extra={"dataset": args.dataset, "device": str(device), "seed": args.seed},
    )

    t_start = time.perf_counter()

    # -- Step 1: Load raw data -------------------------------------------------
    log.info("Step 1/5: Loading data")
    if args.dataset == "cicids":
        raw_dir = PROJECT_ROOT / args.raw_dir
        loader = CICIDSLoader(raw_dir=raw_dir)
        # Deliberately fail closed: synthetic data must be explicitly requested.
        df = loader.load()
    else:
        df = SyntheticLoader(n_samples=args.synthetic_samples, seed=args.seed).load()

    log.info("Raw data loaded", extra={"shape": df.shape, "columns": list(df.columns[:5])})

    # -- Step 2: Preprocessing -------------------------------------------------
    log.info("Step 2/5: Preprocessing (clean -> split -> scale)")
    prep = Preprocessor(
        label_column="Label",
        benign_label="BENIGN",
        label_mode="binary",
        handle_inf=True,
        handle_nan="median",
        scaler="standard",
    )
    X_train, y_train, X_val, y_val, X_test, y_test = prep.fit_transform(
        df, val_size=0.15, test_size=0.15, stratify=True, seed=args.seed,
        split_protocol=split_protocol,
    )

    log.info(
        "Splits created",
        extra={
            "train": X_train.shape,
            "val": X_val.shape,
            "test": X_test.shape,
            "train_attack_rate": f"{y_train.mean():.3f}",
            "val_attack_rate": f"{y_val.mean():.3f}",
            "test_attack_rate": f"{y_test.mean():.3f}",
        },
    )

    # -- Step 3: Feature selection ---------------------------------------------
    log.info("Step 3/5: Feature selection (variance + mutual information)")
    selector = FeatureSelector(
        method="variance_mutual_info",
        variance_threshold=0.001,
        top_k=args.top_k_features,
        feature_names=prep.feature_names,
    )
    X_train_s = selector.fit_transform(X_train, y_train)
    X_val_s = selector.transform(X_val)
    X_test_s = selector.transform(X_test)

    log.info(
        "Feature selection complete",
        extra={
            "original_features": X_train.shape[1],
            "selected_features": X_train_s.shape[1],
            "top_5_features": selector.selected_names[:5],
        },
    )

    # -- Step 4: Save processed splits -----------------------------------------
    log.info("Step 4/5: Saving processed splits")
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X_train.npy", X_train_s)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val_s)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test.npy", X_test_s)
    np.save(output_dir / "y_test.npy", y_test)

    prep.save_state(output_dir / "preprocessor_state.json")
    selector.save(output_dir / "feature_list.json")
    write_json(output_dir / "split_manifest.json", prep.last_split_manifest)

    raw_files = loader.loaded_files if args.dataset == "cicids" else []
    run_config = {
        "dataset": args.dataset, "raw_dir": str(args.raw_dir), "split_protocol": split_protocol,
        "num_clients": args.num_clients, "dirichlet_alpha": args.alpha, "top_k_features": args.top_k_features,
    }
    manifest = build_run_manifest(
        dataset="CICIDS2017" if args.dataset == "cicids" else "synthetic",
        seed=args.seed, split_protocol=split_protocol, raw_files=raw_files,
        feature_list=selector.selected_names,
        filtering_counts={"raw_rows": len(df), "train_rows": len(y_train), "val_rows": len(y_val), "test_rows": len(y_test)},
        config=run_config, project_root=PROJECT_ROOT,
    )
    write_json(output_dir / "run_manifest.json", manifest)

    log.info("Processed splits saved", extra={"output_dir": str(output_dir)})

    # -- Step 5: Federated partitioning ----------------------------------------
    log.info("Step 5/5: Creating federated partitions")
    partition_dir = PROJECT_ROOT / f"data/partitions/{args.dataset}"

    # IID
    iid_parts = iid_partition(
        X_train_s, y_train,
        num_clients=args.num_clients,
        seed=args.seed,
        output_dir=partition_dir / "iid",
    )

    # Non-IID Dirichlet
    dirichlet_parts = non_iid_dirichlet_partition(
        X_train_s, y_train,
        num_clients=args.num_clients,
        alpha=args.alpha,
        seed=args.seed,
        output_dir=partition_dir / "dirichlet",
    )
    if args.final_research_run:
        validate_research_gate(
            dataset="CICIDS2017", split_manifest=prep.last_split_manifest,
            threshold_provenance={"split": "validation"},
        )

    # -- Summary ---------------------------------------------------------------
    t_elapsed = time.perf_counter() - t_start

    summary = {
        "dataset": args.dataset,
        "seed": args.seed,
        "raw_shape": list(df.shape),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "n_features_original": int(X_train.shape[1]),
        "n_features_selected": int(X_train_s.shape[1]),
        "train_attack_rate": float(y_train.mean()),
        "val_attack_rate": float(y_val.mean()),
        "test_attack_rate": float(y_test.mean()),
        "num_clients": args.num_clients,
        "iid_client_sizes": [p.n_samples for p in iid_parts],
        "dirichlet_alpha": args.alpha,
        "dirichlet_client_sizes": [p.n_samples for p in dirichlet_parts],
        "elapsed_seconds": round(t_elapsed, 2),
        "split_protocol": split_protocol,
    }

    summary_path = PROJECT_ROOT / "results/metrics/milestone1_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print human-readable report
    print("\n" + "=" * 60)
    print("  FGI-XAD  Milestone 1 Summary")
    print("=" * 60)
    print(f"  Dataset              : {args.dataset.upper()}")
    print(f"  Raw shape            : {df.shape}")
    print(f"  Train / Val / Test   : {len(y_train)} / {len(y_val)} / {len(y_test)}")
    print(f"  Attack rate (train)  : {y_train.mean():.3f}")
    print(f"  Attack rate (val)    : {y_val.mean():.3f}")
    print(f"  Attack rate (test)   : {y_test.mean():.3f}")
    print(f"  Features selected    : {X_train_s.shape[1]} / {X_train.shape[1]}")
    print(f"  Top features         : {', '.join(selector.selected_names[:5])}")
    print(f"  Federated clients    : {args.num_clients}")
    print(f"  IID client sizes     : {[p.n_samples for p in iid_parts]}")
    print(f"  Dirichlet α          : {args.alpha}")
    print(f"  Dirichlet sizes      : {[p.n_samples for p in dirichlet_parts]}")
    print(f"  Elapsed              : {t_elapsed:.2f}s")
    print(f"  Summary saved to     : {summary_path}")
    print("═" * 60)
    print("\n✓ Milestone 1 complete. All outputs saved to:", output_dir)
    print("  Next: run experiments/baseline/run_baselines.py  (Milestone 2)")


if __name__ == "__main__":
    main()
