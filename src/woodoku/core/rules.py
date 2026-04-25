"""Pure-function game rules. No state, no IO, no logging.

Mirrors the simulator in go-solver/main.go. Cross-checked against the Go
implementation by tools/crosscheck_simulator.py.

Conventions:
    - Board is np.ndarray, shape (9, 9), dtype uint8.
        0 = empty, 1 = filled.
    - All functions are pure: they never mutate inputs.
    - Returned boards are always fresh arrays (use .copy() liberally; perf
      can be tuned later if profiling shows need).
"""
from __future__ import annotations
import numpy as np
from .shapes import SHAPE_GRIDS, SHAPE_SIZES
from .types import BoardArray, PieceID, BOARD_SIZE


def is_legal_move(board: BoardArray, shape_id: PieceID, row: int, col: int) -> bool:
    """True iff `shape_id` can be placed with top-left at (row, col)."""
    h, w = SHAPE_SIZES[shape_id]
    if row < 0 or col < 0 or row + h > BOARD_SIZE or col + w > BOARD_SIZE:
        return False
    grid = SHAPE_GRIDS[shape_id]
    region = board[row:row + h, col:col + w]
    return not np.any((grid == 1) & (region == 1))


def get_legal_moves_mask(board: BoardArray, shape_id: PieceID) -> np.ndarray:
    """
    Return a (9, 9) bool mask: True at (r, c) iff `shape_id` can be placed
    with top-left there. Cells where shape would overflow the board are False.
    """
    h, w = SHAPE_SIZES[shape_id]
    mask = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=bool)
    if h > BOARD_SIZE or w > BOARD_SIZE:
        return mask
    grid = SHAPE_GRIDS[shape_id].astype(bool)
    for r in range(BOARD_SIZE - h + 1):
        for c in range(BOARD_SIZE - w + 1):
            region = board[r:r + h, c:c + w]
            if not np.any(grid & (region == 1)):
                mask[r, c] = True
    return mask


def _check_and_clear(board: BoardArray) -> tuple[BoardArray, int]:
    """
    Apply Woodoku clear rules: any full row, full column, or full 3×3 box
    is cleared. Cleared cells are zeroed simultaneously (not cascaded).

    Returns (new_board, n_cleared_cells).
    """
    to_clear = np.zeros_like(board, dtype=bool)

    # Full rows
    full_rows = np.all(board == 1, axis=1)
    to_clear[full_rows, :] = True
    # Full cols
    full_cols = np.all(board == 1, axis=0)
    to_clear[:, full_cols] = True
    # Full 3×3 boxes
    for br in range(0, BOARD_SIZE, 3):
        for bc in range(0, BOARD_SIZE, 3):
            if np.all(board[br:br + 3, bc:bc + 3] == 1):
                to_clear[br:br + 3, bc:bc + 3] = True

    n = int(to_clear.sum())
    new_board = board.copy()
    new_board[to_clear] = 0
    return new_board, n


def apply_move(
    board: BoardArray,
    shape_id: PieceID,
    row: int,
    col: int,
) -> tuple[BoardArray, int, int]:
    """
    Place `shape_id` at (row, col) and resolve clears.

    Returns:
        new_board:   board after placement and clears
        n_placed:    cells added by the piece (= popcount of shape grid)
        n_cleared:   cells removed by clears (rows + cols + boxes)

    Raises ValueError if the move is illegal.
    """
    if not is_legal_move(board, shape_id, row, col):
        raise ValueError(f"illegal move: shape={shape_id} at ({row}, {col})")

    h, w = SHAPE_SIZES[shape_id]
    grid = SHAPE_GRIDS[shape_id]
    new_board = board.copy()
    new_board[row:row + h, col:col + w] |= grid

    n_placed = int(grid.sum())
    new_board, n_cleared = _check_and_clear(new_board)
    return new_board, n_placed, n_cleared


def score_for_move(n_placed: int, n_cleared: int) -> float:
    """
    Reward for one move. Baseline: linear in placed + cleared cells.

    NOTE: real Woodoku scoring has nonlinear combo bonuses. For the first
    training run we use the simple linear form — deliberate decision per
    architecture plan. Refine later only after a baseline agent works.
    """
    return float(n_placed + 2 * n_cleared)


def is_terminal(board: BoardArray, available_pieces: tuple[PieceID, ...]) -> bool:
    """
    True iff none of the `available_pieces` can be placed anywhere on
    `board`. Empty `available_pieces` is also terminal.
    """
    if not available_pieces:
        return True
    for sid in available_pieces:
        if get_legal_moves_mask(board, sid).any():
            return False
    return True


def empty_board() -> BoardArray:
    return np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
