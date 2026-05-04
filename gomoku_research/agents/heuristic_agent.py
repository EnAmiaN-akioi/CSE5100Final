from __future__ import annotations

from typing import Optional

import numpy as np

from gomoku_research.env.gomoku import GomokuEnv


class HeuristicAgent:
    """Simple tactical policy: win if possible, block if needed, otherwise prefer center."""

    def __init__(self, center_bonus: float = 0.05):
        self.center_bonus = float(center_bonus)

    def _is_winning_action(self, env: GomokuEnv, action: int, player: int) -> bool:
        test_env = env.clone()
        test_env.current_player = player
        try:
            result = test_env.step(action)
        except ValueError:
            return False
        return bool(result.terminated and result.info['winner'] == player)

    def select_action(self, env: GomokuEnv, **kwargs) -> int:
        legal = env.legal_actions()
        player = env.current_player
        opp = -player

        for a in legal:
            if self._is_winning_action(env, int(a), player):
                return int(a)
        for a in legal:
            if self._is_winning_action(env, int(a), opp):
                return int(a)

        center = (env.board_size - 1) / 2.0
        scores = []
        for a in legal:
            r, c = divmod(int(a), env.board_size)
            dist = abs(r - center) + abs(c - center)
            scores.append(-dist + self.center_bonus * np.random.randn())
        return int(legal[int(np.argmax(scores))])
