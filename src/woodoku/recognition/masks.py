"""HSV colour masks for board and piece detection."""

from __future__ import annotations
import numpy as np
import cv2

# "piece / filled-cell" colour: light beige
_PIECE_HSV_LO = np.array([15,  30, 140], dtype=np.uint8)
_PIECE_HSV_HI = np.array([50, 200, 255], dtype=np.uint8)

# "empty board cell" colour: dark reddish-brown
_CELL_HSV_LO  = np.array([ 0,  50,  15], dtype=np.uint8)
_CELL_HSV_HI  = np.array([25, 230, 170], dtype=np.uint8)


def _piece_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask: 255 where pixels match the light beige piece colour."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, _PIECE_HSV_LO, _PIECE_HSV_HI)


def _cell_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask: 255 where pixels match the dark board-cell colour."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, _CELL_HSV_LO, _CELL_HSV_HI)


def piece_color_debug_mask(img: np.ndarray) -> np.ndarray:
    """Return the raw piece colour mask — useful for calibration."""
    return _piece_mask(img)


def board_cell_debug_mask(img: np.ndarray) -> np.ndarray:
    """Return the raw cell colour mask — useful for calibration."""
    return _cell_mask(img)
