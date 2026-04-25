"""Observation encoding.

Observation is a Dict:
    board    : (9, 9)   uint8   — current board, 0/1
    pieces   : (3, 5, 5) uint8  — current trio, each padded to 5x5 (MAX_SHAPE_DIM)
                                  with the shape grid in the top-left, zeros elsewhere
    active   : (3,)     uint8   — 1 iff slot's piece has not yet been placed this trio

Why pad to (5, 5): the largest shapes are 5x1, 1x5, and 4x4. 5x5 fits all.
Padding aligns shapes to top-left so the model sees a consistent layout.
"""
from __future__ import annotations
import numpy as np
from woodoku.core.shapes import SHAPE_GRIDS, MAX_SHAPE_DIM
from woodoku.core.types import PieceID

PIECE_OBS_DIM = MAX_SHAPE_DIM  # = 5


def piece_to_canvas(shape_id: PieceID) -> np.ndarray:
    canvas = np.zeros((PIECE_OBS_DIM, PIECE_OBS_DIM), dtype=np.uint8)
    g = SHAPE_GRIDS[shape_id]
    canvas[:g.shape[0], :g.shape[1]] = g
    return canvas
