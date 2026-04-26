"""Train MaskablePPO on WoodokuEnv with VecNormalize for reward normalization."""

from __future__ import annotations
import os
import time
import datetime
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from woodoku.env.woodoku_env import WoodokuEnv
from woodoku.env.piece_generator import UniformGenerator
from woodoku.agent.policy import WoodokuFeatures


class ProgressCallback(BaseCallback):
    def __init__(self, total_timesteps: int) -> None:
        super().__init__()
        self._total = total_timesteps
        self._t0: float = 0.0
        self._cur: np.ndarray = np.array([])   # шагов с начала эпизода, per-env
        self._finished: list[int] = []          # длины завершённых эпизодов в роллауте

    def _on_training_start(self) -> None:
        self._t0 = time.monotonic()
        self._cur = np.zeros(self.training_env.num_envs, dtype=np.int32)

    def _on_step(self) -> bool:
        self._cur += 1
        for i, done in enumerate(self.locals.get("dones", [])):
            if done:
                self._finished.append(int(self._cur[i]))
                self._cur[i] = 0
        return True

    def _on_rollout_end(self) -> bool:
        elapsed = time.monotonic() - self._t0
        progress = self.num_timesteps / self._total
        eta_str = (
            str(datetime.timedelta(seconds=int(elapsed / progress - elapsed)))
            if progress > 0 else "?"
        )
        mean_len = f"{np.mean(self._finished):.1f}" if self._finished else "?"
        print(f"  [{self.num_timesteps}/{self._total}]  eta {eta_str}  mean_steps/ep {mean_len}")
        self._finished = []
        return True


def make_env(seed: int):
    def _init():
        env = WoodokuEnv(piece_generator=UniformGenerator(seed=seed))
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
        return env

    return _init


def train(
    total_timesteps: int = 2_000_000,
    n_envs: int = 32,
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
    model.learn(total_timesteps=total_timesteps, callback=ProgressCallback(total_timesteps))

    out = os.path.join(save_dir, f"ppo_woodoku_seed{seed}.zip")
    model.save(out)
    vec.save(out.replace(".zip", "_vecnorm.pkl"))
    return out
