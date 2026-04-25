"""Entry point: play real Woodoku using a trained ML model.

Usage:
    python -m woodoku.tools.run_bot --model path/to/model.zip
    python -m woodoku.tools.run_bot --model path/to/model.zip --dry
"""
from __future__ import annotations
import argparse

from woodoku.capture.screen            import get_game_image
from woodoku.recognition.geometry      import find_board, find_piece_areas
from woodoku.recognition.cv_classifier import read_board, detect_piece_id
from woodoku.automation.mouse          import execute_moves
from woodoku.bot.loop                  import run_loop
from woodoku.solver.ml_solver          import MLSolver

DEFAULT_MODEL = "checkpoints/ppo_woodoku_seed0.zip"


def main() -> None:
    ap = argparse.ArgumentParser(description="Woodoku bot driven by ML model")
    ap.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="Path to MaskablePPO .zip checkpoint",
    )
    ap.add_argument("--dry", action="store_true", help="Detect and solve but don't click")
    args = ap.parse_args()

    solver = MLSolver(model_path=args.model)
    print(f"Loaded model: {args.model}")

    run_loop(
        dry_run=args.dry,
        capture_fn=get_game_image,
        find_board_fn=find_board,
        read_board_fn=read_board,
        find_piece_areas_fn=find_piece_areas,
        detect_piece_fn=detect_piece_id,
        execute_fn=execute_moves,
        solver=solver,
    )


if __name__ == "__main__":
    main()
