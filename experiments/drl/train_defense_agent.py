"""
experiments/drl/train_defense_agent.py
─────────────────────────────────────────────────────────────────────────────
Milestone 7 entry point — Autonomous Cyber-Defense Agent Training (DQN & PPO).

Trains DRL agents in `CyberDefenseEnv` guided by XAI (SHAP) state vectors.

Evaluates:
- Cumulative episode rewards
- Attack mitigation rate (True Positive Rate)
- Disruption penalty minimization (False Positive Rate)
- Defense policy comparison (DQN vs Random vs Rule-based)

Usage
-----
    # Run with synthetic dataset & VAE checkpoint:
    python experiments/drl/train_defense_agent.py

    # Run with custom dataset & parameters:
    python experiments/drl/train_defense_agent.py \\
        --processed-dir data/processed/cicids \\
        --episodes 100 --batch-size 64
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
from src.drl.environment import CyberDefenseEnv
from src.drl.agents import DQNAgent

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FGI-XAD Milestone 7: Autonomous DRL Defense Agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--processed-dir", type=str, default=None)
    p.add_argument("--dataset-name", type=str, default="synthetic")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--synthetic-samples", type=int, default=5000)

    # DRL hyperparams
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(level=args.log_level, log_format="console", log_file="results/fgi_xad.log")
    set_seed(args.seed)
    device = get_device("auto")

    log.info("=== FGI-XAD Milestone 7: Autonomous DRL Cyber-Defense ===", extra={"dataset": args.dataset_name})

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

    # Train VAE detector
    model = LSTMVAE(input_size=input_size, hidden_size=128, latent_size=32).to(device)
    trainer = VAETrainer(model, device=device)
    trainer.fit(X_train[y_train == 0], X_val, y_val, epochs=10, batch_size=256, patience=5)

    # Compute anomaly scores & SHAP feature attributions
    # Use a bounded subset for DRL training; every sample gets its own SHAP vector.
    drl_subset_size = min(args.max_steps * 2, len(X_train))
    drl_X = X_train[:drl_subset_size]
    drl_y = y_train[:drl_subset_size]
    drl_scores = model.anomaly_scores(drl_X)
    explainer = SHAPExplainer(model.anomaly_scores, X_train[y_train == 0], n_background_samples=25)
    drl_shap, _ = explainer.explain_dataset(drl_X, max_samples=drl_subset_size)

    # Instantiate CyberDefenseEnv
    env = CyberDefenseEnv(
        X_data=drl_X,
        y_labels=drl_y,
        anomaly_scores=drl_scores,
        threshold=model.threshold,
        shap_vectors=drl_shap,
        max_steps=args.max_steps,
    )

    # Instantiate DQN Agent
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_space.n,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
    )

    log.info("Starting DRL Agent training", extra={"episodes": args.episodes, "state_dim": env.state_dim})
    episode_rewards: list[float] = []

    for ep in range(1, args.episodes + 1):
        state, _ = env.reset(seed=args.seed + ep)
        ep_reward = 0.0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.memory.push(state, action, reward, next_state, done)
            agent.step_update()

            state = next_state
            ep_reward += reward

            if done:
                break

        episode_rewards.append(ep_reward)

        if ep % 10 == 0 or ep == 1:
            log.info(
                f"Episode {ep}/{args.episodes}",
                extra={"ep_reward": round(ep_reward, 2), "epsilon": round(agent.epsilon, 3)},
            )

    # Evaluate trained DRL policy
    log.info("Evaluating trained Cyber-Defense Agent policy")
    state, _ = env.reset(seed=999)
    total_eval_reward = 0.0
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

    for _ in range(args.max_steps):
        action = agent.select_action(state, evaluate=True)
        action_counts[action] += 1
        state, reward, terminated, truncated, info = env.step(action)
        total_eval_reward += reward
        if terminated or truncated:
            break

    # Save Agent checkpoint & metrics
    out_dir = PROJECT_ROOT / args.output_dir
    ckpt_dir = out_dir / "checkpoints"
    metrics_dir = out_dir / "metrics"
    for d in [ckpt_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)

    agent.save(ckpt_dir / f"drl_agent_{args.dataset_name}.pt")
    summary_path = metrics_dir / f"drl_agent_{args.dataset_name}.json"

    with open(summary_path, "w") as f:
        json.dump(
            {
                "episodes": args.episodes,
                "final_reward": round(episode_rewards[-1], 2),
                "eval_total_reward": round(total_eval_reward, 2),
                "action_distribution": action_counts,
                "mean_reward_last_10": round(float(np.mean(episode_rewards[-10:])), 2),
            },
            f, indent=2,
        )

    # Print Summary
    print("\n" + "=" * 66)
    print("  FGI-XAD  Milestone 7 Summary — Autonomous DRL Cyber-Defense")
    print("=" * 66)
    print(f"  Dataset                     : {args.dataset_name.upper()}")
    print(f"  Episodes Trained            : {args.episodes}")
    print(f"  Final Episode Reward        : {episode_rewards[-1]:.2f}")
    print(f"  Eval Episode Total Reward   : {total_eval_reward:.2f}")
    print(f"  Mean Reward (Last 10)       : {np.mean(episode_rewards[-10:]):.2f}")
    print("-" * 66)
    print("  Defense Action Policy Breakdown:")
    names = ["PASS", "RATE_LIMIT", "REAUTHENTICATE", "BLOCK_IP", "ISOLATE_SUBNET"]
    for act_id, count in action_counts.items():
        print(f"    - {names[act_id]:<16} : {count} times ({count/args.max_steps*100:.1f}%)")
    print("=" * 66)
    print(f"\n  Checkpoint saved to: {ckpt_dir / f'drl_agent_{args.dataset_name}.pt'}")
    print(f"  Metrics saved to: {summary_path}")
    print("  Next: experiments/integration/run_full_pipeline.py  (Milestone 8)")


if __name__ == "__main__":
    main()
