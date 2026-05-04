# -*- coding: utf-8 -*-
"""
Tactical AlphaZero training variant for Gomoku.

This keeps MCTS in self-play and evaluation, but enables the immediate
win/block tactical oracle in mcts_alphaZero.py.
"""

from __future__ import print_function

import argparse
from collections import defaultdict

from mcts_pure import MCTSPlayer as MCTS_Pure
from mcts_alphaZero import MCTSPlayer
from train import TrainPipeline, str_to_bool


class TacticalTrainPipeline(TrainPipeline):
    def __init__(
        self,
        init_model=None,
        board_size=9,
        win_length=5,
        device='auto',
        use_gpu=True,
        n_playout=200,
        c_puct=5.0,
        game_batch_num=500,
        batch_size=512,
        check_freq=50,
        pure_mcts_playout_num=1000,
    ):
        TrainPipeline.__init__(
            self,
            init_model=init_model,
            csv_path='training_logs/tactical_train_progress_9x9.csv',
            current_policy_path='tactical_policy_9x9/current_policy.model',
            best_policy_path='tactical_policy_9x9/best_policy.model',
            board_width=board_size,
            board_height=board_size,
            n_in_row=win_length,
            use_gpu=use_gpu,
            device=device,
            n_playout=n_playout,
            c_puct=c_puct,
            game_batch_num=game_batch_num,
            batch_size=batch_size,
            check_freq=check_freq,
            pure_mcts_playout_num=pure_mcts_playout_num,
        )
        self.mcts_player = MCTSPlayer(
            self.policy_value_net.policy_value_fn,
            c_puct=self.c_puct,
            n_playout=self.n_playout,
            is_selfplay=1,
            use_tactical_boost=True,
        )

    def policy_evaluate(self, n_games=10):
        """Evaluate tactical AlphaZero MCTS against pure MCTS."""
        current_mcts_player = MCTSPlayer(
            self.policy_value_net.policy_value_fn,
            c_puct=self.c_puct,
            n_playout=self.n_playout,
            use_tactical_boost=True,
        )
        pure_mcts_player = MCTS_Pure(
            c_puct=5,
            n_playout=self.pure_mcts_playout_num,
        )
        win_cnt = defaultdict(int)
        for i in range(n_games):
            winner = self.game.start_play(
                current_mcts_player,
                pure_mcts_player,
                start_player=i % 2,
                is_shown=0,
            )
            win_cnt[winner] += 1
        win_ratio = 1.0 * (win_cnt[1] + 0.5 * win_cnt[-1]) / n_games
        print("num_playouts:{}, win: {}, lose: {}, tie:{}".format(
            self.pure_mcts_playout_num,
            win_cnt[1],
            win_cnt[2],
            win_cnt[-1],
        ))
        self.last_eval_info = {
            'eval_win': win_cnt[1],
            'eval_loss': win_cnt[2],
            'eval_tie': win_cnt[-1],
            'win_ratio': win_ratio,
        }
        return win_ratio


def make_parser():
    parser = argparse.ArgumentParser(description='Train tactical AlphaZero Gomoku on 9x9.')
    parser.add_argument('--init-model', default=None)
    parser.add_argument('--board-size', type=int, default=9)
    parser.add_argument('--win-length', type=int, default=5)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--use-gpu', type=str_to_bool, default=True)
    parser.add_argument('--n-playout', type=int, default=200)
    parser.add_argument('--c-puct', type=float, default=5.0)
    parser.add_argument('--game-batch-num', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--check-freq', type=int, default=50)
    parser.add_argument('--pure-mcts-playout-num', type=int, default=1000)
    return parser


if __name__ == '__main__':
    args = make_parser().parse_args()
    training_pipeline = TacticalTrainPipeline(
        init_model=args.init_model,
        board_size=args.board_size,
        win_length=args.win_length,
        device=args.device,
        use_gpu=args.use_gpu,
        n_playout=args.n_playout,
        c_puct=args.c_puct,
        game_batch_num=args.game_batch_num,
        batch_size=args.batch_size,
        check_freq=args.check_freq,
        pure_mcts_playout_num=args.pure_mcts_playout_num,
    )
    training_pipeline.run()
