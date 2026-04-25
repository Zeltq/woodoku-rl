"""Evaluate a trained agent; metric is steps_survived (completed trios)."""
from __future__ import annotations
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from woodoku.env.woodoku_env import WoodokuEnv
from woodoku.env.piece_generator import UniformGenerator


def evaluate(model_path: str, n_episodes: int = 50) -> dict:
    model = MaskablePPO.load(model_path)
    steps_list = []
    for ep in range(n_episodes):
        env = ActionMasker(
            WoodokuEnv(piece_generator=UniformGenerator(seed=1000 + ep)),
            lambda e: e.unwrapped.action_masks(),
        )
        obs, _ = env.reset()
        while True:
            mask = env.unwrapped.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, term, trunc, info = env.step(int(action))
            if term or trunc:
                steps_list.append(info.get("steps_survived", 0))
                break
    return {
        "mean_steps": float(np.mean(steps_list)),
        "std_steps":  float(np.std(steps_list)),
        "max_steps":  int(np.max(steps_list)),
        "n":          n_episodes,
    }
