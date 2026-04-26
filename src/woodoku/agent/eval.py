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
        total_steps = 0
        while True:
            mask = env.unwrapped.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, term, trunc, _ = env.step(int(action))
            total_steps += 1
            if term or trunc:
                break
        steps_list.append(total_steps)
    return {
        "mean_steps": float(np.mean(steps_list)),
        "std_steps":  float(np.std(steps_list)),
        "max_steps":  int(np.max(steps_list)),
        "n":          n_episodes,
    }
