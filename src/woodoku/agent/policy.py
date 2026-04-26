from __future__ import annotations
import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ResBlock(nn.Module):
    """Residual block. Не меняет размер — только углубляет признаки."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.net(x))


class WoodokuFeatures(BaseFeaturesExtractor):
    """
    Feature extractor для WoodokuEnv.

    Board branch: Conv2d(1→64) + 3×ResBlock → receptive field покрывает
    всю доску 9×9. Flatten → 64*9*9 = 5184.

    Pieces branch: flatten(3×5×5=75) → Linear(75, 128) → ReLU.

    Active: (3,) конкатенируем напрямую.

    Итого: 5184 + 128 + 3 = 5315 → Linear(5315, features_dim) → ReLU.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 256,
    ) -> None:
        super().__init__(observation_space, features_dim)

        # Board branch
        # Conv2d(1→64, k=3) + 3 ResBlock — receptive field 9×9
        self.board_net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),  # (B, 64, 9, 9)
            nn.ReLU(),
            ResBlock(64),  # receptive field: 5×5
            ResBlock(64),  # receptive field: 7×7
            ResBlock(64),  # receptive field: 9×9 — вся доска
            nn.Flatten(),  # → 64 * 9 * 9 = 5184
        )

        # Pieces branch
        self.pieces_net = nn.Sequential(
            nn.Flatten(),  # 3 * 5 * 5 = 75
            nn.Linear(75, 128),
            nn.ReLU(),
        )

        # Active: (3,) — pass-through
        merged_dim = 64 * 9 * 9 + 128 + 3  # 5184 + 128 + 3 = 5315

        self.head = nn.Sequential(
            nn.Linear(merged_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: dict) -> torch.Tensor:
        board = obs["board"].float().unsqueeze(1)  # (B, 1, 9, 9)
        pieces = obs["pieces"].float()  # (B, 3, 5, 5)
        active = obs["active"].float()  # (B, 3)

        b = self.board_net(board)
        p = self.pieces_net(pieces)
        return self.head(torch.cat([b, p, active], dim=1))
