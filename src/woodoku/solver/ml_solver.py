"""ML-based solver: wraps a trained MaskablePPO model as a Solver.

Plays 3 steps on a temporary WoodokuEnv initialised from the current board
state, collects the (shape_id, row, col) of each placement, and returns them
as the move list expected by bot/loop.py.
"""
from __future__ import annotations
import numpy as np
from sb3_contrib import MaskablePPO

from woodoku.env.woodoku_env import WoodokuEnv
from woodoku.env.piece_generator import UniformGenerator
from woodoku.env.action import decode
from woodoku.core.types import PieceID


class MLSolver:
    """Solver backed by a trained MaskablePPO model."""

    def __init__(self, model_path: str) -> None:
        self.model = MaskablePPO.load(model_path)

    def solve(
        self,
        board: list[list[int]],
        piece_ids: list[int],
    ) -> list[tuple[int, int, int]] | None:
        """
        Return 3 moves as (shape_id, row, col) or None on game over.

        Creates a temporary env, overrides its board with the current screen
        state, then runs the model for exactly 3 steps.
        """
        board_arr = np.array(board, dtype=np.uint8)
        p0, p1, p2 = piece_ids[0], piece_ids[1], piece_ids[2]

        # UniformGenerator нужен только чтобы _draw_new_trio() не упал после 3-го шага.
        # Реальное состояние доски и фигур подменяется прямо через атрибуты ниже —
        # это намеренный workaround: env не имеет публичного метода загрузки состояния.
        env = WoodokuEnv(piece_generator=UniformGenerator())
        env.reset()

        env._board = board_arr.copy()
        env._pieces = [p0, p1, p2]
        env._active = np.ones(3, dtype=np.uint8)

        moves: list[tuple[int, int, int]] = []
        for step in range(3):
            mask = env.action_masks()
            if not mask.any():
                return None  # no legal placement — game over

            obs = env._obs()
            action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
            slot, row, col = decode(int(action))
            shape_id: PieceID = env._pieces[slot]
            moves.append((shape_id, row, col))

            _, _, terminated, _, _ = env.step(int(action))

            # After steps 1 and 2: if remaining pieces can't be placed → game over.
            # After step 3: termination refers to the *next* trio; not our concern.
            if terminated and step < 2:
                return None

        return moves

    def close(self) -> None:
        pass
