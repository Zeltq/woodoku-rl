"""Type aliases used across the codebase. No behavior, only names."""
from __future__ import annotations
from typing import TypeAlias
import numpy as np

# 9×9 board: 0 = empty, 1 = filled.
BoardArray: TypeAlias = np.ndarray  # shape (9, 9), dtype uint8
PieceID: TypeAlias = int
# (shape_id, row, col) — top-left corner placement.
MoveTuple: TypeAlias = tuple[PieceID, int, int]

BOARD_SIZE: int = 9
N_PIECES_PER_TURN: int = 3
