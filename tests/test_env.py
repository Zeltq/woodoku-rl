from __future__ import annotations
import numpy as np
import pytest
from woodoku.env.woodoku_env import WoodokuEnv
from woodoku.env.piece_generator import FixedGenerator, UniformGenerator
from woodoku.env.action import encode, ACTION_SPACE_SIZE


def test_reset_returns_valid_obs():
    env = WoodokuEnv()
    obs, info = env.reset(seed=0)
    assert obs["board"].shape == (9, 9) and obs["board"].sum() == 0
    assert obs["pieces"].shape == (3, 5, 5)
    assert obs["active"].tolist() == [1, 1, 1]
    assert env.action_space.n == ACTION_SPACE_SIZE


def test_action_mask_legal_at_start():
    env = WoodokuEnv(piece_generator=UniformGenerator(seed=42))
    env.reset(seed=42)
    mask = env.action_masks()
    assert mask.dtype == bool
    assert mask.any()
    assert mask.shape == (ACTION_SPACE_SIZE,)


def test_step_with_legal_action():
    gen = FixedGenerator([(100, 100, 100)])  # three 1x1
    env = WoodokuEnv(piece_generator=gen)
    env.reset()
    obs, r, term, trunc, info = env.step(encode(0, 0, 0))
    assert not term and not trunc
    assert r > 0
    assert obs["active"][0] == 0 and obs["active"][1] == 1 and obs["active"][2] == 1


def test_step_illegal_terminates():
    """Without proper masking, illegal action terminates the episode safely."""
    gen = FixedGenerator([(100, 100, 100)])
    env = WoodokuEnv(piece_generator=gen)
    env.reset()
    env.step(encode(0, 0, 0))
    obs, r, term, trunc, info = env.step(encode(1, 0, 0))
    assert term
    assert r == 0.0
    assert info.get("invalid") == "illegal_placement"


def test_three_steps_redraw_trio():
    gen = FixedGenerator([(100, 100, 100), (200, 200, 200)])
    env = WoodokuEnv(piece_generator=gen)
    env.reset()
    env.step(encode(0, 0, 0))
    env.step(encode(1, 0, 1))
    obs, r, term, trunc, info = env.step(encode(2, 0, 2))
    assert obs["active"].tolist() == [1, 1, 1]  # new trio
    assert info["pieces"][0] == 200


def test_action_mask_after_partial_placement():
    gen = FixedGenerator([(100, 100, 100)])
    env = WoodokuEnv(piece_generator=gen)
    env.reset()
    env.step(encode(0, 0, 0))
    mask = env.action_masks()
    # Slot 0 fully masked out (inactive)
    assert not mask[:81].any()
    # Slot 1 still active and 1x1 → can go on 80 remaining empty cells
    assert mask[81:81 + 81].sum() == 80


def test_full_episode_terminates():
    """Run with uniform generator, random masked actions, verify termination."""
    rng = np.random.default_rng(0)
    env = WoodokuEnv(piece_generator=UniformGenerator(seed=0))
    env.reset(seed=0)
    for _ in range(2000):
        mask = env.action_masks()
        if not mask.any():
            pytest.fail("mask empty before terminated flag")
        legal = np.flatnonzero(mask)
        a = int(rng.choice(legal))
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            return
    pytest.fail("episode did not terminate in 2000 steps")
