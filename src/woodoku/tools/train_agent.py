"""Entry point: python -m woodoku.tools.train_agent [options]"""
from __future__ import annotations
import argparse
from woodoku.agent.train import train
from woodoku.agent.eval import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-timesteps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--n-epochs", type=int, default=4)
    args = ap.parse_args()

    out = train(
        total_timesteps=args.total_timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        log_dir=args.log_dir,
        learning_rate=args.learning_rate,
        n_epochs=args.n_epochs,
    )
    print(f"saved: {out}")
    print(evaluate(out, n_episodes=args.eval_episodes))


if __name__ == "__main__":
    main()
