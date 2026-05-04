# -*- coding: utf-8 -*-
"""
Human vs AI models with a graphical board.

Updated for:
- 9x9 board
- PyTorch-trained AlphaZero models
- CUDA / auto device support
"""

from __future__ import print_function

import argparse
import copy
import threading

try:
    import tkinter as tk
    from tkinter import messagebox
except ImportError:  # pragma: no cover
    tk = None
    messagebox = None

from game import Board
from mcts_alphaZero import MCTSPlayer
from policy_value_net_pytorch import PolicyValueNet


class GomokuGUI(object):
    """Tkinter front end for human vs AI play."""

    def __init__(self, board, mcts_player, model_file, start_player=0):
        self.board = board
        self.mcts_player = mcts_player
        self.model_file = model_file
        self.human_player = self.board.players[0]
        self.ai_player = self.board.players[1]
        self.ai_thinking = False
        self.game_over = False
        self.game_id = 0

        self.root = tk.Tk()
        self.root.title('AlphaZero Gomoku 9x9')
        self.root.resizable(False, False)
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

        self.margin = 40
        self.cell_size = 52
        self.canvas_width = self.margin * 2 + self.cell_size * self.board.width
        self.canvas_height = self.margin * 2 + self.cell_size * self.board.height

        self.start_player_var = tk.IntVar(value=start_player)
        self.status_var = tk.StringVar()

        self._build_ui()
        self.new_game()

    def _build_ui(self):
        container = tk.Frame(self.root, padx=12, pady=12)
        container.pack(fill='both', expand=True)

        board_frame = tk.Frame(container)
        board_frame.grid(row=0, column=0, rowspan=3, padx=(0, 12))

        self.canvas = tk.Canvas(
            board_frame,
            width=self.canvas_width,
            height=self.canvas_height,
            bg='#d9b57a',
            highlightthickness=0,
        )
        self.canvas.pack()
        self.canvas.bind('<Button-1>', self._on_canvas_click)

        controls = tk.Frame(container)
        controls.grid(row=0, column=1, sticky='nw')

        title = tk.Label(
            controls,
            text='AlphaZero Gomoku 9x9',
            font=('Helvetica', 18, 'bold'),
            anchor='w',
        )
        title.pack(anchor='w')

        subtitle = tk.Label(
            controls,
            text='Click a square to place a move. The AI will respond automatically.',
            justify='left',
            wraplength=260,
            anchor='w',
        )
        subtitle.pack(anchor='w', pady=(8, 16))

        options = tk.LabelFrame(controls, text='Game Setup', padx=10, pady=10)
        options.pack(fill='x', pady=(0, 12))

        tk.Radiobutton(
            options,
            text='Human first',
            variable=self.start_player_var,
            value=0,
            command=self.new_game,
        ).pack(anchor='w')
        tk.Radiobutton(
            options,
            text='AI first',
            variable=self.start_player_var,
            value=1,
            command=self.new_game,
        ).pack(anchor='w')

        buttons = tk.Frame(controls)
        buttons.pack(fill='x', pady=(0, 12))

        tk.Button(buttons, text='New Game', command=self.new_game, width=14).pack(
            fill='x'
        )

        status_box = tk.LabelFrame(controls, text='Status', padx=10, pady=10)
        status_box.pack(fill='x')
        self.status_label = tk.Label(
            status_box,
            textvariable=self.status_var,
            justify='left',
            wraplength=260,
            anchor='w',
        )
        self.status_label.pack(anchor='w')

        info = tk.Label(
            controls,
            text='Board coordinates use row, col with row 0 at the bottom.',
            justify='left',
            wraplength=260,
            anchor='w',
        )
        info.pack(anchor='w', pady=(12, 0))

    def new_game(self):
        self.game_id += 1
        self.board.init_board(start_player=self.start_player_var.get())
        self.game_over = False
        self.ai_thinking = False
        self._set_status('New game started. ' + self._turn_text())
        self._redraw()
        self._maybe_start_ai_turn()

    def run(self):
        self.root.mainloop()

    def _set_status(self, message):
        self.status_var.set(message)

    def _turn_text(self):
        if self.board.get_current_player() == self.human_player:
            return 'Your turn.'
        return 'AI is thinking.' if self.ai_thinking else 'AI turn.'

    def _on_close(self):
        self.root.destroy()

    def _on_canvas_click(self, event):
        if self.game_over or self.ai_thinking:
            return
        if self.board.get_current_player() != self.human_player:
            return

        move = self._event_to_move(event.x, event.y)
        if move is None:
            return
        if move not in self.board.availables:
            self._set_status('That square is already occupied. ' + self._turn_text())
            return

        self.board.do_move(move)
        self._redraw()
        end, winner = self.board.game_end()
        if end:
            self._finish_game(winner)
            return

        self._set_status('You moved. AI is thinking.')
        self._maybe_start_ai_turn()

    def _event_to_move(self, x, y):
        col = int((x - self.margin) / float(self.cell_size))
        row_from_top = int((y - self.margin) / float(self.cell_size))
        if not (0 <= col < self.board.width and 0 <= row_from_top < self.board.height):
            return None
        row = self.board.height - 1 - row_from_top
        return self.board.location_to_move([row, col])

    def _move_to_canvas_center(self, move):
        row, col = self.board.move_to_location(move)
        x = self.margin + col * self.cell_size + self.cell_size / 2.0
        y = self.margin + (self.board.height - 1 - row) * self.cell_size + self.cell_size / 2.0
        return x, y

    def _redraw(self):
        self.canvas.delete('all')
        self._draw_grid()
        self._draw_pieces()
        self._draw_last_move_marker()

    def _draw_grid(self):
        left = self.margin
        top = self.margin
        right = self.margin + self.cell_size * self.board.width
        bottom = self.margin + self.cell_size * self.board.height

        self.canvas.create_rectangle(left, top, right, bottom, fill='#d9b57a', outline='black', width=2)

        for col in range(self.board.width + 1):
            x = self.margin + col * self.cell_size
            self.canvas.create_line(x, top, x, bottom, fill='black')

        for row in range(self.board.height + 1):
            y = self.margin + row * self.cell_size
            self.canvas.create_line(left, y, right, y, fill='black')

        for col in range(self.board.width):
            x = self.margin + col * self.cell_size + self.cell_size / 2.0
            self.canvas.create_text(x, self.margin / 2.0, text=str(col), fill='#333333')

        for row in range(self.board.height):
            y = self.margin + (self.board.height - 1 - row) * self.cell_size + self.cell_size / 2.0
            self.canvas.create_text(self.margin / 2.0, y, text=str(row), fill='#333333')

    def _draw_pieces(self):
        radius = self.cell_size * 0.38
        for move, player in self.board.states.items():
            x, y = self._move_to_canvas_center(move)
            fill = '#111111' if player == self.human_player else '#f7f3e8'
            outline = '#000000'
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=fill, outline=outline, width=2)

    def _draw_last_move_marker(self):
        if self.board.last_move == -1:
            return
        x, y = self._move_to_canvas_center(self.board.last_move)
        radius = self.cell_size * 0.12
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill='#c0392b', outline='')

    def _maybe_start_ai_turn(self):
        if self.game_over or self.ai_thinking:
            return
        if self.board.get_current_player() != self.ai_player:
            self._set_status('Your turn.')
            return

        self.ai_thinking = True
        self._set_status('AI is thinking...')
        board_snapshot = copy.deepcopy(self.board)
        game_id = self.game_id
        thread = threading.Thread(
            target=self._compute_ai_move,
            args=(board_snapshot, game_id),
            daemon=True,
        )
        thread.start()

    def _compute_ai_move(self, board_snapshot, game_id):
        move = self.mcts_player.get_action(board_snapshot)
        try:
            self.root.after(0, lambda: self._apply_ai_move(move, game_id))
        except tk.TclError:
            pass

    def _apply_ai_move(self, move, game_id):
        if game_id != self.game_id:
            return
        if self.game_over:
            self.ai_thinking = False
            return

        self.ai_thinking = False
        if self.board.get_current_player() != self.ai_player:
            return
        if move not in self.board.availables:
            self._set_status('AI selected an invalid move. Starting a new game is recommended.')
            return

        self.board.do_move(move)
        self._redraw()
        end, winner = self.board.game_end()
        if end:
            self._finish_game(winner)
        else:
            self._set_status(self._turn_text())

    def _finish_game(self, winner):
        self.game_over = True
        self.ai_thinking = False
        self._redraw()
        if winner == -1:
            message = 'Game over. It is a tie.'
        elif winner == self.human_player:
            message = 'Game over. You win.'
        else:
            message = 'Game over. AI wins.'
        self._set_status(message)
        messagebox.showinfo('Gomoku', message)


def make_parser():
    parser = argparse.ArgumentParser(description='Play against AlphaZero Gomoku.')
    parser.add_argument('--board-size', type=int, default=9)
    parser.add_argument('--win-length', type=int, default=5)
    parser.add_argument('--model-file', default='baseline_policy_9x9/best_policy.model')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--use-gpu', default='true')
    parser.add_argument('--n-playout', type=int, default=200)
    parser.add_argument('--c-puct', type=float, default=5.0)
    return parser


def run():
    args = make_parser().parse_args()
    use_gpu = str(args.use_gpu).lower() in ('1', 'true', 'yes', 'y', 'cuda', 'gpu')

    try:
        if tk is None or messagebox is None:
            raise RuntimeError('tkinter is required to launch the GUI')

        board = Board(
            width=args.board_size,
            height=args.board_size,
            n_in_row=args.win_length,
        )

        best_policy = PolicyValueNet(
            args.board_size,
            args.board_size,
            model_file=args.model_file,
            use_gpu=use_gpu,
            device=args.device,
        )
        mcts_player = MCTSPlayer(
            best_policy.policy_value_fn,
            c_puct=args.c_puct,
            n_playout=args.n_playout,
        )

        app = GomokuGUI(board, mcts_player, args.model_file, start_player=0)
        app.run()
    except KeyboardInterrupt:
        print('\n\rquit')
    except Exception as error:
        print('Unable to start the GUI: {}'.format(error))


if __name__ == '__main__':
    run()
