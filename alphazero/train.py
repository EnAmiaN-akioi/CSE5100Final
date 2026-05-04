# -*- coding: utf-8 -*-
"""
Training pipeline of AlphaZero for Gomoku.

Updated for:
- PyTorch policy-value network by default
- 9x9 board, 5 in a row
- CUDA / auto device support
- separate 9x9 model/log folders
"""

from __future__ import print_function

import argparse
import random
import numpy as np
from collections import defaultdict, deque

from game import Board, Game
from mcts_pure import MCTSPlayer as MCTS_Pure
from mcts_alphaZero import MCTSPlayer
from policy_value_net_pytorch import PolicyValueNet
from training_utils import CSVLogger, ensure_parent_dir


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower().strip()
    if value in ("1", "true", "yes", "y", "cuda", "gpu"):
        return True
    if value in ("0", "false", "no", "n", "cpu"):
        return False
    raise argparse.ArgumentTypeError("Expected true/false, yes/no, 1/0, cuda/gpu, or cpu.")


class TrainPipeline(object):
    def __init__(
        self,
        init_model=None,
        csv_path='training_logs/train_progress_9x9.csv',
        current_policy_path='baseline_policy_9x9/current_policy.model',
        best_policy_path='baseline_policy_9x9/best_policy.model',
        board_width=9,
        board_height=9,
        n_in_row=5,
        use_gpu=False,
        device='auto',
        n_playout=200,
        c_puct=5,
        game_batch_num=500,
        batch_size=512,
        check_freq=50,
        pure_mcts_playout_num=1000,
    ):
        # params of the board and the game
        self.board_width = int(board_width)
        self.board_height = int(board_height)
        self.n_in_row = int(n_in_row)
        self.board = Board(
            width=self.board_width,
            height=self.board_height,
            n_in_row=self.n_in_row,
        )
        self.game = Game(self.board)

        # training params
        self.learn_rate = 2e-3
        self.lr_multiplier = 1.0
        self.temp = 1.0
        self.n_playout = int(n_playout)
        self.c_puct = float(c_puct)
        self.buffer_size = 10000
        self.batch_size = int(batch_size)
        self.data_buffer = deque(maxlen=self.buffer_size)
        self.play_batch_size = 1
        self.epochs = 5
        self.kl_targ = 0.02
        self.check_freq = int(check_freq)
        self.game_batch_num = int(game_batch_num)
        self.best_win_ratio = 0.0
        self.current_policy_path = current_policy_path
        self.best_policy_path = best_policy_path
        self.csv_logger = CSVLogger(csv_path)
        self.last_update_info = {}
        self.last_eval_info = {}
        self.pure_mcts_playout_num = int(pure_mcts_playout_num)
        self.device = device
        self.use_gpu = use_gpu

        if init_model:
            self.policy_value_net = PolicyValueNet(
                self.board_width,
                self.board_height,
                model_file=init_model,
                use_gpu=use_gpu,
                device=device,
            )
        else:
            self.policy_value_net = PolicyValueNet(
                self.board_width,
                self.board_height,
                use_gpu=use_gpu,
                device=device,
            )

        print(
            "AlphaZero training config: board={}x{} n_in_row={} action_size={} "
            "device={} n_playout={} batch_size={} game_batch_num={}".format(
                self.board_width,
                self.board_height,
                self.n_in_row,
                self.board_width * self.board_height,
                self.policy_value_net.device,
                self.n_playout,
                self.batch_size,
                self.game_batch_num,
            )
        )

        self.mcts_player = MCTSPlayer(
            self.policy_value_net.policy_value_fn,
            c_puct=self.c_puct,
            n_playout=self.n_playout,
            is_selfplay=1,
        )

    def get_equi_data(self, play_data):
        """Augment the data set by rotation and flipping."""
        extend_data = []
        for state, mcts_prob, winner in play_data:
            for i in [1, 2, 3, 4]:
                # rotate counterclockwise
                equi_state = np.array([np.rot90(s, i) for s in state])
                equi_mcts_prob = np.rot90(
                    np.flipud(mcts_prob.reshape(self.board_height, self.board_width)),
                    i,
                )
                extend_data.append((
                    equi_state,
                    np.flipud(equi_mcts_prob).flatten(),
                    winner,
                ))

                # flip horizontally
                equi_state = np.array([np.fliplr(s) for s in equi_state])
                equi_mcts_prob = np.fliplr(equi_mcts_prob)
                extend_data.append((
                    equi_state,
                    np.flipud(equi_mcts_prob).flatten(),
                    winner,
                ))
        return extend_data

    def collect_selfplay_data(self, n_games=1):
        """Collect self-play data for training."""
        for i in range(n_games):
            winner, play_data = self.game.start_self_play(
                self.mcts_player,
                temp=self.temp,
            )
            play_data = list(play_data)[:]
            self.episode_len = len(play_data)

            play_data = self.get_equi_data(play_data)
            self.data_buffer.extend(play_data)

    def policy_update(self):
        """Update the policy-value net."""
        mini_batch = random.sample(self.data_buffer, self.batch_size)
        state_batch = [data[0] for data in mini_batch]
        mcts_probs_batch = [data[1] for data in mini_batch]
        winner_batch = [data[2] for data in mini_batch]

        old_probs, old_v = self.policy_value_net.policy_value(state_batch)

        kl = 0.0
        loss = 0.0
        entropy = 0.0

        for i in range(self.epochs):
            loss, entropy = self.policy_value_net.train_step(
                state_batch,
                mcts_probs_batch,
                winner_batch,
                self.learn_rate * self.lr_multiplier,
            )
            new_probs, new_v = self.policy_value_net.policy_value(state_batch)
            kl = np.mean(np.sum(
                old_probs * (
                    np.log(old_probs + 1e-10) -
                    np.log(new_probs + 1e-10)
                ),
                axis=1,
            ))
            if kl > self.kl_targ * 4:
                break

        if kl > self.kl_targ * 2 and self.lr_multiplier > 0.1:
            self.lr_multiplier /= 1.5
        elif kl < self.kl_targ / 2 and self.lr_multiplier < 10:
            self.lr_multiplier *= 1.5

        winner_array = np.array(winner_batch)
        winner_var = np.var(winner_array)
        if winner_var < 1e-12:
            explained_var_old = 0.0
            explained_var_new = 0.0
        else:
            explained_var_old = (
                1 - np.var(winner_array - old_v.flatten()) / winner_var
            )
            explained_var_new = (
                1 - np.var(winner_array - new_v.flatten()) / winner_var
            )

        print((
            "kl:{:.5f},"
            "lr_multiplier:{:.3f},"
            "loss:{},"
            "entropy:{},"
            "explained_var_old:{:.3f},"
            "explained_var_new:{:.3f}"
        ).format(
            kl,
            self.lr_multiplier,
            loss,
            entropy,
            explained_var_old,
            explained_var_new,
        ))

        self.last_update_info = {
            'loss': loss,
            'entropy': entropy,
            'kl': kl,
            'lr_multiplier': self.lr_multiplier,
            'explained_var_old': explained_var_old,
            'explained_var_new': explained_var_new,
        }
        return loss, entropy

    def policy_evaluate(self, n_games=10):
        """
        Evaluate the trained policy by playing against the pure MCTS player.
        """
        current_mcts_player = MCTSPlayer(
            self.policy_value_net.policy_value_fn,
            c_puct=self.c_puct,
            n_playout=self.n_playout,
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

    def _write_progress_row(self, batch, update_info, eval_info,
                            evaluated, current_model_saved,
                            best_model_saved):
        row = {
            'batch': batch,
            'episode_len': self.episode_len,
            'buffer_size': len(self.data_buffer),
            'lr_multiplier': self.lr_multiplier,
            'evaluated': int(evaluated),
            'pure_mcts_playout_num': self.pure_mcts_playout_num,
            'best_win_ratio': self.best_win_ratio,
            'current_model_saved': int(current_model_saved),
            'best_model_saved': int(best_model_saved),
        }
        row.update(update_info)
        row.update(eval_info)
        self.csv_logger.log(row)

    def run(self):
        """Run the training pipeline."""
        try:
            for i in range(self.game_batch_num):
                update_info = {}
                eval_info = {}
                evaluated = False
                current_model_saved = False
                best_model_saved = False

                self.collect_selfplay_data(self.play_batch_size)
                print("batch i:{}, episode_len:{}".format(i + 1, self.episode_len))

                if len(self.data_buffer) > self.batch_size:
                    loss, entropy = self.policy_update()
                    update_info = self.last_update_info

                if (i + 1) % self.check_freq == 0:
                    print("current self-play batch: {}".format(i + 1))
                    win_ratio = self.policy_evaluate()
                    eval_info = self.last_eval_info
                    evaluated = True

                    ensure_parent_dir(self.current_policy_path)
                    self.policy_value_net.save_model(self.current_policy_path)
                    current_model_saved = True

                    if win_ratio > self.best_win_ratio:
                        print("New best policy!!!!!!!!")
                        self.best_win_ratio = win_ratio

                        ensure_parent_dir(self.best_policy_path)
                        self.policy_value_net.save_model(self.best_policy_path)
                        best_model_saved = True

                        if (self.best_win_ratio == 1.0 and
                                self.pure_mcts_playout_num < 5000):
                            self.pure_mcts_playout_num += 1000
                            self.best_win_ratio = 0.0

                self._write_progress_row(
                    i + 1,
                    update_info,
                    eval_info,
                    evaluated,
                    current_model_saved,
                    best_model_saved,
                )
        except KeyboardInterrupt:
            print('\n\rquit')


def make_parser():
    parser = argparse.ArgumentParser(description='Train AlphaZero Gomoku on 9x9.')
    parser.add_argument('--init-model', default=None)
    parser.add_argument('--board-size', type=int, default=9)
    parser.add_argument('--win-length', type=int, default=5)
    parser.add_argument('--device', default='auto', help='auto, cuda, cuda:0, or cpu')
    parser.add_argument('--use-gpu', type=str_to_bool, default=True)
    parser.add_argument('--n-playout', type=int, default=200)
    parser.add_argument('--c-puct', type=float, default=5.0)
    parser.add_argument('--game-batch-num', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--check-freq', type=int, default=50)
    parser.add_argument('--pure-mcts-playout-num', type=int, default=1000)
    parser.add_argument('--csv-path', default='training_logs/train_progress_9x9.csv')
    parser.add_argument('--current-policy-path', default='baseline_policy_9x9/current_policy.model')
    parser.add_argument('--best-policy-path', default='baseline_policy_9x9/best_policy.model')
    return parser


if __name__ == '__main__':
    args = make_parser().parse_args()
    training_pipeline = TrainPipeline(
        init_model=args.init_model,
        csv_path=args.csv_path,
        current_policy_path=args.current_policy_path,
        best_policy_path=args.best_policy_path,
        board_width=args.board_size,
        board_height=args.board_size,
        n_in_row=args.win_length,
        use_gpu=args.use_gpu,
        device=args.device,
        n_playout=args.n_playout,
        c_puct=args.c_puct,
        game_batch_num=args.game_batch_num,
        batch_size=args.batch_size,
        check_freq=args.check_freq,
        pure_mcts_playout_num=args.pure_mcts_playout_num,
    )
    training_pipeline.run()
