import numpy as np
import pytest

from gomoku_research.env.gomoku import GomokuEnv


def play_actions(env, actions):
    for a in actions:
        env.step(a)


def test_horizontal_win_detection():
    env = GomokuEnv()
    # X: (0,0)(0,1)(0,2)(0,3)(0,4), O filler elsewhere
    actions = [0, 6, 1, 7, 2, 8, 3, 9, 4]
    play_actions(env, actions)
    assert env.terminated
    assert env.winner == 1
    assert env.winning_line is not None
    assert len(env.winning_line) == 5


def test_vertical_win_detection():
    env = GomokuEnv()
    actions = [0, 1, 6, 2, 12, 3, 18, 4, 24]
    play_actions(env, actions)
    assert env.terminated
    assert env.winner == 1


def test_diagonal_win_detection_edge_case():
    env = GomokuEnv()
    actions = [0, 1, 7, 2, 14, 3, 21, 4, 28]
    play_actions(env, actions)
    assert env.terminated
    assert env.winner == 1


def test_anti_diagonal_win_detection():
    env = GomokuEnv()
    actions = [4, 0, 9, 1, 14, 2, 19, 3, 24]
    play_actions(env, actions)
    assert env.terminated
    assert env.winner == 1


def test_illegal_move_rejected():
    env = GomokuEnv()
    env.step(0)
    with pytest.raises(ValueError):
        env.step(0)


def test_legal_action_mask():
    env = GomokuEnv()
    env.step(0)
    env.step(1)
    mask = env.legal_action_mask()
    assert mask.shape == (36,)
    assert mask[0] == 0
    assert mask[1] == 0
    assert mask.sum() == 34


def test_observation_perspective_correctness():
    env = GomokuEnv()
    env.step(0)  # black moves
    obs = env.get_observation()
    # white to move; from white perspective black stones are in opponent channel
    assert obs[0].sum() == 0
    assert obs[1, 0, 0] == 1.0


def test_random_self_play_never_invalid():
    env = GomokuEnv()
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.reset()
        while not env.terminated:
            legal = env.legal_actions()
            action = int(rng.choice(legal))
            env.step(action)
        assert env.move_count <= 36
