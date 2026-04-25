"""All Woodoku shapes. Single source of truth for the Python side.

Mirrors the `shapes` map in go-solver/main.go. The cross-check tool in
tools/crosscheck_simulator.py asserts that this mirror is exact.
"""
from __future__ import annotations
import numpy as np

SHAPES: dict[int, frozenset[tuple[int, int]]] = {
    100: frozenset([(0, 0)]),
    200: frozenset([(0, 0), (0, 1)]),
    201: frozenset([(0, 0), (1, 0)]),
    202: frozenset([(0, 1), (1, 0)]),
    203: frozenset([(0, 0), (1, 1)]),
    300: frozenset([(0, 0), (0, 1), (0, 2)]),
    301: frozenset([(0, 1), (1, 0), (1, 1)]),
    302: frozenset([(0, 0), (1, 0), (1, 1)]),
    303: frozenset([(0, 0), (1, 0), (2, 0)]),
    304: frozenset([(0, 0), (0, 1), (1, 1)]),
    305: frozenset([(0, 0), (0, 1), (1, 0)]),
    306: frozenset([(0, 0), (1, 1), (2, 2)]),
    307: frozenset([(0, 2), (1, 1), (2, 0)]),
    400: frozenset([(0, 0), (0, 1), (1, 0), (1, 1)]),
    401: frozenset([(0, 0), (1, 0), (2, 0), (3, 0)]),
    402: frozenset([(0, 0), (0, 1), (0, 2), (1, 0)]),
    403: frozenset([(0, 1), (0, 2), (1, 0), (1, 1)]),
    404: frozenset([(0, 0), (1, 0), (1, 1), (2, 0)]),
    405: frozenset([(0, 0), (0, 1), (1, 1), (1, 2)]),
    406: frozenset([(0, 0), (1, 0), (1, 1), (1, 2)]),
    407: frozenset([(0, 0), (0, 1), (0, 2), (0, 3)]),
    408: frozenset([(0, 0), (0, 1), (1, 1), (2, 1)]),
    409: frozenset([(0, 1), (1, 0), (1, 1), (2, 1)]),
    410: frozenset([(0, 0), (1, 0), (1, 1), (2, 1)]),
    411: frozenset([(0, 2), (1, 0), (1, 1), (1, 2)]),
    412: frozenset([(0, 0), (0, 1), (0, 2), (1, 2)]),
    413: frozenset([(0, 1), (1, 0), (1, 1), (2, 0)]),
    414: frozenset([(0, 1), (1, 0), (1, 1), (1, 2)]),
    415: frozenset([(0, 1), (1, 1), (2, 0), (2, 1)]),
    416: frozenset([(0, 0), (0, 1), (0, 2), (1, 1)]),
    417: frozenset([(0, 0), (1, 1), (2, 2), (3, 3)]),
    418: frozenset([(0, 3), (1, 2), (2, 1), (3, 0)]),
    419: frozenset([(0, 0), (0, 1), (1, 0), (2, 0)]),
    500: frozenset([(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]),
    501: frozenset([(0, 0), (1, 0), (1, 1), (1, 2), (2, 0)]),
    502: frozenset([(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]),
    503: frozenset([(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]),
    504: frozenset([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]),
    505: frozenset([(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]),
    506: frozenset([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]),
    507: frozenset([(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)]),
    508: frozenset([(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]),
    509: frozenset([(0, 2), (1, 0), (1, 1), (1, 2), (2, 2)]),
    510: frozenset([(0, 1), (1, 1), (2, 0), (2, 1), (2, 2)]),
    511: frozenset([(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)]),
    512: frozenset([(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)]),
    513: frozenset([(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]),
    514: frozenset([(0, 0), (0, 1), (1, 1), (2, 0), (2, 1)]),
}

CELLS_TO_ID: dict[frozenset[tuple[int, int]], int] = {
    cells: sid for sid, cells in SHAPES.items()
}

SHAPE_SIZES: dict[int, tuple[int, int]] = {
    100: (1, 1), 200: (1, 2), 201: (2, 1), 202: (2, 2), 203: (2, 2),
    300: (1, 3), 301: (2, 2), 302: (2, 2), 303: (3, 1), 304: (2, 2), 305: (2, 2),
    306: (3, 3), 307: (3, 3),
    400: (2, 2), 401: (4, 1), 402: (2, 3), 403: (2, 3), 404: (3, 2), 405: (2, 3),
    406: (2, 3), 407: (1, 4), 408: (3, 2), 409: (3, 2), 410: (3, 2), 411: (2, 3),
    412: (2, 3), 413: (3, 2), 414: (2, 3), 415: (3, 2), 416: (2, 3),
    417: (4, 4), 418: (4, 4), 419: (3, 2),
    500: (3, 3), 501: (3, 3), 502: (3, 3), 503: (3, 3), 504: (3, 3),
    505: (1, 5), 506: (5, 1), 507: (3, 3), 508: (3, 3), 509: (3, 3), 510: (3, 3),
    511: (2, 3), 512: (2, 3), 513: (3, 2), 514: (3, 2),
}

# Backward-compat alias
SHAPE_SIZE = SHAPE_SIZES


def _build_grid(shape_id: int) -> np.ndarray:
    h, w = SHAPE_SIZES[shape_id]
    g = np.zeros((h, w), dtype=np.uint8)
    for r, c in SHAPES[shape_id]:
        g[r, c] = 1
    return g


SHAPE_GRIDS: dict[int, np.ndarray] = {sid: _build_grid(sid) for sid in SHAPES}

ALL_SHAPE_IDS: tuple[int, ...] = tuple(sorted(SHAPES.keys()))

MAX_SHAPE_DIM: int = max(max(h, w) for h, w in SHAPE_SIZES.values())  # = 5
