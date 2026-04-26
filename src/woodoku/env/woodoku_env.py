"""WoodokuEnv: gymnasium environment for the RL agent.

Episode structure
-----------------
- reset(): empty board, draw 3 pieces, all 3 slots active.
- step(action): decode (slot, row, col). If slot inactive or move illegal,
  episode terminates (this should never happen with correct masking, but
  defends against unmasked agents). Else apply move, give reward, mark slot
  inactive. When all 3 slots inactive, draw a new trio and reactivate all 3.
- terminated when no legal placement exists for any active piece.

The env never auto-orders the trio. The agent picks slot order via action.

Observation / Action / Mask: see observation.py / action.py.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from woodoku.core.rules import (
    apply_move, get_legal_moves_mask, is_terminal,
    empty_board,
)
from woodoku.core.shapes import SHAPE_GRIDS
from woodoku.core.types import BoardArray, PieceID, BOARD_SIZE
from .action import ACTION_SPACE_SIZE, decode, N_SLOTS
from .observation import piece_to_canvas, PIECE_OBS_DIM
from .piece_generator import PieceGenerator, UniformGenerator


class WoodokuEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        piece_generator: PieceGenerator | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self._gen: PieceGenerator = piece_generator or UniformGenerator()
        self.render_mode = render_mode

        self.observation_space = spaces.Dict({
            "board":  spaces.Box(0, 1, (BOARD_SIZE, BOARD_SIZE), dtype=np.uint8),
            "pieces": spaces.Box(0, 1, (N_SLOTS, PIECE_OBS_DIM, PIECE_OBS_DIM), dtype=np.uint8),
            "active": spaces.Box(0, 1, (N_SLOTS,), dtype=np.uint8),
        })
        self.action_space = spaces.Discrete(ACTION_SPACE_SIZE)

        self._board: BoardArray = empty_board()
        self._pieces: list[PieceID] = []
        self._active: np.ndarray = np.zeros(N_SLOTS, dtype=np.uint8)

    # -- gym API ---------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self._gen.reset(seed)
        self._board = empty_board()
        self._draw_new_trio()
        return self._obs(), self._info()

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        # Недопустимые действия (заглушённый слот / незаконное размещение) завершают эпизод.
        # При правильной маскировке это не должно происходить; ветка защищает от немаскированных агентов.
        slot, row, col = decode(int(action))

        if not self._active[slot]:
            return self._obs(), 0.0, True, False, self._info(invalid="inactive_slot")
        sid = self._pieces[slot]
        mask = get_legal_moves_mask(self._board, sid)
        if not mask[row, col]:
            return self._obs(), 0.0, True, False, self._info(invalid="illegal_placement")

        new_board, n_placed, n_cleared = apply_move(self._board, sid, row, col)
        self._board = new_board
        self._active[slot] = 0

        if not self._active.any():
            self._draw_new_trio()

        active_pieces = tuple(
            self._pieces[i] for i in range(N_SLOTS) if self._active[i]
        )
        terminated = is_terminal(self._board, active_pieces)

        # Плотный reward: +1 за каждое успешное размещение, 0 при game over.
        # Специально убран -10 за смерть и бонусы за очистки — value function
        # не обучалась при разреженном сигнале (explained_variance < 0.09 за 1M шагов).
        reward = 0.0 if terminated else 1.0

        return self._obs(), reward, terminated, False, self._info()

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        rows = []
        for r in range(BOARD_SIZE):
            rows.append(" ".join("■" if self._board[r, c] else "·"
                                 for c in range(BOARD_SIZE)))
        rows.append(f"pieces: {self._pieces}  active: {self._active.tolist()}")
        return "\n".join(rows)

    # -- masking (consumed by sb3-contrib MaskablePPO) -------------------------

    def action_masks(self) -> np.ndarray:
        """Bool-маска (243,): True — действие легально. Раскладка: slot*81 + row*9 + col."""
        m = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        for slot in range(N_SLOTS):
            if not self._active[slot]:
                continue
            sid = self._pieces[slot]
            sub = get_legal_moves_mask(self._board, sid).reshape(-1)
            base = slot * BOARD_SIZE * BOARD_SIZE
            m[base:base + BOARD_SIZE * BOARD_SIZE] = sub
        return m

    # -- helpers ---------------------------------------------------------------

    def _draw_new_trio(self) -> None:
        self._pieces = list(self._gen.next_three())
        self._active = np.ones(N_SLOTS, dtype=np.uint8)

    def _obs(self) -> dict:
        pieces = np.stack([
            piece_to_canvas(self._pieces[i]) if self._active[i]
            else np.zeros((PIECE_OBS_DIM, PIECE_OBS_DIM), dtype=np.uint8)
            for i in range(N_SLOTS)
        ])
        return {
            "board":  self._board.copy(),
            "pieces": pieces,
            "active": self._active.copy(),
        }

    def _info(self, **extra) -> dict:
        return {
            "pieces": tuple(self._pieces),
            "active": self._active.copy(),
            **extra,
        }
