"""
Board and piece geometry detection from a BGR screenshot.

Pure geometry: board layout fractions, game area detection, piece zones.
No CV colour logic — that lives in masks.py.
"""

from __future__ import annotations
import numpy as np
import cv2

# ── board layout constants (fractions of the game content area) ───────────────
BOARD_LEFT_FRAC   = 0.03   # board left  edge as fraction of game width
BOARD_TOP_FRAC    = 0.17   # board top   edge as fraction of game height
BOARD_WIDTH_FRAC  = 0.94   # board width as fraction of game width


def _find_game_area(img: np.ndarray) -> tuple[int, int, int, int]:
    """
    Return (x, y, w, h) of the game content area (excludes letterbox black bars).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    col_density = np.sum(gray > 25, axis=0).astype(np.float32)
    threshold   = h_img * 0.30

    game_cols = np.where(col_density > threshold)[0]
    if len(game_cols) == 0:
        return 0, 0, w_img, h_img

    gx = int(game_cols[0])
    gw = int(game_cols[-1]) - gx + 1
    return gx, 0, gw, h_img


def find_board(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """
    Return (x, y, w, h) of the 9×9 board in *img*.
    Uses hardcoded fractions inside the non-black game area.
    The board is always forced to be square (h == w).
    """
    gx, gy, gw, gh = _find_game_area(img)

    size = int(gw * BOARD_WIDTH_FRAC)
    bx   = gx + int(gw * BOARD_LEFT_FRAC)
    by   = gy + int(gh * BOARD_TOP_FRAC) + size // 18

    h_img, w_img = img.shape[:2]
    bx = max(0, min(bx, w_img - size))
    by = max(0, min(by, h_img - size))

    return bx, by, size, size


def find_piece_areas(
    img: np.ndarray,
    board_rect: tuple[int, int, int, int],
) -> list[tuple[int, int, int, int]]:
    """
    Return 3 (x, y, w, h) rects for the piece zones below the board.
    """
    bx, by, bw, bh = board_rect
    top_skip    = int(bh * 0.40) // 3
    zone_height = int(bh * 0.425)
    zone_top    = by + bh + top_skip - int(zone_height * 0.15)
    zone_width  = bw // 3

    return [
        (bx + i * zone_width, zone_top, zone_width, zone_height)
        for i in range(3)
    ]
