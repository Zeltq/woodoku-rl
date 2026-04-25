"""Train MaskablePPO on WoodokuEnv with VecNormalize for reward normalization."""
from __future__ import annotations
import os
from pathlib import Path

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from woodoku.env.woodoku_env import WoodokuEnv
from woodoku.env.piece_generator import UniformGenerator
from woodoku.agent.policy import WoodokuFeatures


def make_env(seed: int):
    def _init():
        env = WoodokuEnv(piece_generator=UniformGenerator(seed=seed))
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
        return env
    return _init


def train(
    total_timesteps: int = 2_000_000,
    n_envs: int = 16,
    seed: int = 0,
    log_dir: str | None = None,
    save_dir: str = "checkpoints",
    learning_rate: float = 1e-4,
    n_epochs: int = 4,
) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    vec = DummyVecEnv([make_env(seed + i) for i in range(n_envs)])
    vec = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0)

    model = MaskablePPO(
        policy="MultiInputPolicy",
        env=vec,
        policy_kwargs=dict(
            features_extractor_class=WoodokuFeatures,
            features_extractor_kwargs=dict(features_dim=256),
        ),
        n_steps=2048,
        batch_size=512,
        n_epochs=n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        learning_rate=learning_rate,
        verbose=1,
        seed=seed,
        tensorboard_log=log_dir,
    )
    model.learn(total_timesteps=total_timesteps)

    out = os.path.join(save_dir, f"ppo_woodoku_seed{seed}.zip")
    model.save(out)
    vec.save(out.replace(".zip", "_vecnorm.pkl"))
    return out
