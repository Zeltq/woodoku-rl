"""Unit tests for core/rules.py. These are independent of any RL framework."""
from __future__ import annotations
import numpy as np
import pytest
from woodoku.core.rules import (
    apply_move, is_legal_move, get_legal_moves_mask,
    is_terminal, empty_board, score_for_move, _check_and_clear,
)
from woodoku.core.shapes import SHAPE_GRIDS, ALL_SHAPE_IDS


def test_empty_board_all_legal_for_single_cell():
    b = empty_board()
    mask = get_legal_moves_mask(b, 100)  # 1×1 shape
    assert mask.sum() == 81


def test_horizontal_5_only_fits_in_5_columns_per_row():
    b = empty_board()
    mask = get_legal_moves_mask(b, 505)  # 1×5
    assert mask.shape == (9, 9)
    # row count: 9 rows, col count: 9-5+1=5
    assert mask.sum() == 9 * 5


def test_apply_move_places_correctly():
    b = empty_board()
    new, placed, cleared = apply_move(b, 400, 0, 0)  # 2×2 block
    assert placed == 4 and cleared == 0
    assert new[0, 0] == 1 and new[1, 1] == 1
    assert new[2, 2] == 0  # outside the placement
    # Original unchanged.
    assert b.sum() == 0


def test_clear_full_row():
    b = empty_board()
    b[0, :] = 1
    new, n = _check_and_clear(b)
    assert n == 9
    assert new[0].sum() == 0


def test_clear_full_box():
    b = empty_board()
    b[:3, :3] = 1
    new, n = _check_and_clear(b)
    assert n == 9
    assert new[:3, :3].sum() == 0


def test_clear_intersection_counted_once():
    """Row 0 and col 0 both full: shared cell (0,0) cleared, not double-counted."""
    b = empty_board()
    b[0, :] = 1
    b[:, 0] = 1
    new, n = _check_and_clear(b)
    # row 0 = 9 cells, col 0 = 9 cells, intersection 1 cell. Cleared = 17.
    assert n == 17


def test_illegal_move_raises():
    b = empty_board()
    b[0, 0] = 1
    with pytest.raises(ValueError):
        apply_move(b, 100, 0, 0)


def test_terminal_when_all_pieces_unplaceable():
    # Almost-full board with one specific empty cell only fitting a 1×1.
    b = np.ones((9, 9), dtype=np.uint8)
    b[4, 4] = 0
    # 1×1 still fits → not terminal
    assert not is_terminal(b, (100,))
    # But a 2×2 doesn't fit anywhere
    assert is_terminal(b, (400,))


def test_legal_mask_shape_and_dtype():
    b = empty_board()
    for sid in ALL_SHAPE_IDS[:10]:  # sample
        m = get_legal_moves_mask(b, sid)
        assert m.shape == (9, 9)
        assert m.dtype == bool
