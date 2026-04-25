"""
Main game loop: capture → detect → solve → click, repeat.

Press Ctrl+C to stop.  Move mouse to top-left corner for emergency abort.
"""

from __future__ import annotations
import time
import traceback
from typing import Callable

from woodoku.core.shapes import SHAPE_SIZES
from woodoku.bot.logger import log_turn, log_warning, log_game_over

RETRY_DELAY = 2.0
MAX_FAILURES = 10


def _detect_pieces(img, piece_rects: list, detect_piece_fn) -> list[int] | None:
    """Detect all 3 piece IDs; return None if any fails."""
    ids = []
    for i, rect in enumerate(piece_rects):
        pid = detect_piece_fn(img, rect)
        if pid is None:
            print(f"  [warn] piece {i+1} not detected")
            return None
        ids.append(pid)
    return ids


def run_loop(
    *,
    dry_run: bool = False,
    capture_fn: Callable | None = None,
    find_board_fn: Callable | None = None,
    read_board_fn: Callable | None = None,
    find_piece_areas_fn: Callable | None = None,
    detect_piece_fn: Callable | None = None,
    solve_fn: Callable | None = None,
    execute_fn: Callable | None = None,
    solver=None,
) -> None:
    """
    Main automation loop.

    dry_run=True: detect and solve but don't click (safe for testing).
    Dependencies are injected by tools/run_bot.py.
    If `solver` (a Solver instance) is provided, it takes precedence over solve_fn.
    """
    print("Starting Woodoku CV bot …  (Ctrl+C to quit, mouse top-left to abort)")
    if dry_run:
        print("DRY RUN: moves will be printed but not executed.")

    _solve_fn = (solver.solve if solver is not None else solve_fn)

    consecutive_failures = 0
    turn = 0

    try:
        while True:
            # ── 1. capture ────────────────────────────────────────────────────
            img, window_offset = capture_fn()

            # ── 2. find board ─────────────────────────────────────────────────
            board_rect = find_board_fn(img)
            if board_rect is None:
                consecutive_failures += 1
                print(f"[{consecutive_failures}/{MAX_FAILURES}] Board not found — is Woodoku visible?")
                if consecutive_failures >= MAX_FAILURES:
                    print("Too many failures, stopping.")
                    break
                time.sleep(RETRY_DELAY)
                continue

            # ── 3. read board state ───────────────────────────────────────────
            board_state = read_board_fn(img, board_rect)

            # ── 4. find & detect pieces ───────────────────────────────────────
            piece_rects = find_piece_areas_fn(img, board_rect)
            piece_ids   = _detect_pieces(img, piece_rects, detect_piece_fn)
            if piece_ids is None:
                consecutive_failures += 1
                msg = f"Piece detection failed ({consecutive_failures}/{MAX_FAILURES})"
                print(f"[{consecutive_failures}/{MAX_FAILURES}] Piece detection failed — retrying …")
                log_warning(msg)
                if consecutive_failures >= MAX_FAILURES:
                    print("Too many failures, stopping.")
                    break
                time.sleep(RETRY_DELAY)
                continue

            consecutive_failures = 0
            turn += 1
            print(f"\n=== Turn {turn} ===  pieces: {piece_ids}")

            # ── 5. solve ──────────────────────────────────────────────────────
            board_list = board_state.tolist() if hasattr(board_state, "tolist") else board_state
            moves = _solve_fn(board_list, piece_ids)
            if moves is None:
                print("Solver says GAME OVER (or no valid moves).")
                log_game_over(turn)
                break

            for shape_id, row, col in moves:
                h, w = SHAPE_SIZES.get(shape_id, (1, 1))
                print(f"  shape {shape_id:3d} ({h}×{w}) → board[{row}][{col}]")

            log_turn(turn, board_state, piece_ids, moves, SHAPE_SIZES)

            # ── 6. execute ────────────────────────────────────────────────────
            if not dry_run:
                execute_fn(
                    moves,
                    piece_ids,
                    piece_rects,
                    board_rect,
                    window_offset,
                    SHAPE_SIZES,
                )

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception:
        traceback.print_exc()
    finally:
        if solver is not None:
            solver.close()
