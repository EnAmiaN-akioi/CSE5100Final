from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from gomoku_research.env.gomoku import GomokuEnv


@dataclass
class GameRecord:
    winner: int
    num_moves: int
    black_agent: str
    white_agent: str
    first_player_won: bool
    move_history: List[int]


@dataclass
class MatchSummary:
    games: int
    black_wins: int
    white_wins: int
    draws: int
    avg_game_length: float
    first_player_win_rate: float
    wall_clock_sec: float


def play_game(
    black_agent,
    white_agent,
    env: Optional[GomokuEnv] = None,
    seed: Optional[int] = None,
    return_record: bool = False,
):
    env = env or GomokuEnv()
    env.reset(seed=seed)
    history: List[int] = []
    while not env.terminated:
        agent = black_agent if env.current_player == 1 else white_agent
        action = int(agent.select_action(env))
        env.step(action)
        history.append(action)
    record = GameRecord(
        winner=int(env.winner),
        num_moves=int(env.move_count),
        black_agent=black_agent.__class__.__name__,
        white_agent=white_agent.__class__.__name__,
        first_player_won=bool(env.winner == 1),
        move_history=history,
    )
    return (env, record) if return_record else env


def evaluate_matchup(
    black_agent,
    white_agent,
    games: int,
    env_kwargs: Optional[Dict] = None,
    seed: int = 0,
) -> Tuple[MatchSummary, List[GameRecord]]:
    env_kwargs = env_kwargs or {'board_size': 9, 'win_length': 5}
    records: List[GameRecord] = []
    black_wins = white_wins = draws = 0
    lengths = []
    start = time.time()
    for i in range(games):
        env, record = play_game(
            black_agent,
            white_agent,
            env=GomokuEnv(**env_kwargs),
            seed=seed + i,
            return_record=True,
        )
        records.append(record)
        lengths.append(record.num_moves)
        if env.winner == 1:
            black_wins += 1
        elif env.winner == -1:
            white_wins += 1
        else:
            draws += 1
    elapsed = time.time() - start
    summary = MatchSummary(
        games=games,
        black_wins=black_wins,
        white_wins=white_wins,
        draws=draws,
        avg_game_length=float(np.mean(lengths) if lengths else 0.0),
        first_player_win_rate=float(black_wins / max(games, 1)),
        wall_clock_sec=float(elapsed),
    )
    return summary, records
