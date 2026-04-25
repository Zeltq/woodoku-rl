"""Action encoding: Discrete(3 * 9 * 9 = 243) <-> (slot, row, col).

Slot index refers to the position in the current trio (0..2). When a slot
is consumed (its piece placed), the env keeps that slot index reserved
until all 3 are used; further actions targeting a consumed slot are masked
out. After the third placement the env draws a new trio and slots reset.
"""
from __future__ import annotations
from woodoku.core.types import BOARD_SIZE

N_SLOTS = 3
ACTION_SPACE_SIZE = N_SLOTS * BOARD_SIZE * BOARD_SIZE  # 243


def encode(slot: int, row: int, col: int) -> int:
    assert 0 <= slot < N_SLOTS
    assert 0 <= row < BOARD_SIZE
    assert 0 <= col < BOARD_SIZE
    return slot * BOARD_SIZE * BOARD_SIZE + row * BOARD_SIZE + col


def decode(action: int) -> tuple[int, int, int]:
    assert 0 <= action < ACTION_SPACE_SIZE
    slot, rem = divmod(action, BOARD_SIZE * BOARD_SIZE)
    row, col = divmod(rem, BOARD_SIZE)
    return slot, row, col
