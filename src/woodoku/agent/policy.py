"""Feature extractor for WoodokuEnv's Dict observation."""
from __future__ import annotations
import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class WoodokuFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)

        # Board branch: (B, 1, 9, 9) → flatten → 64*9*9 = 5184
        self.board_net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )

        # Pieces branch: flatten (B, 3, 5, 5)=75 → 64
        self.pieces_net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(75, 64), nn.ReLU(),
        )

        # active: (B, 3) — passed through as-is
        merged_dim = 64 * 9 * 9 + 64 + 3
        self.head = nn.Sequential(
            nn.Linear(merged_dim, features_dim), nn.ReLU(),
        )

    def forward(self, obs: dict) -> torch.Tensor:
        board  = obs["board"].float().unsqueeze(1)   # (B, 1, 9, 9)
        pieces = obs["pieces"].float()               # (B, 3, 5, 5)
        active = obs["active"].float()               # (B, 3)
        b = self.board_net(board)
        p = self.pieces_net(pieces)
        return self.head(torch.cat([b, p, active], dim=1))
