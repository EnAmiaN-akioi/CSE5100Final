from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr

from gomoku_research.agents.dqn import DQNAgent
from gomoku_research.env.gomoku import GomokuEnv


@dataclass
class PlaySession:
    env: GomokuEnv
    agent_type: str
    checkpoint_path: str
    human_side: int
    device: str = 'cpu'
    agent: object | None = None

    def load_agent(self):
        if self.agent_type == 'dqn':
            self.agent = DQNAgent.from_checkpoint(self.checkpoint_path, device=self.device)
        else:
            raise ValueError(f'Unknown agent_type: {self.agent_type}')

    def restart(self):
        self.env.reset()
        if self.agent is None:
            self.load_agent()
        if self.human_side == -1:
            self.bot_move_if_needed()

    def bot_move_if_needed(self):
        while not self.env.terminated and self.env.current_player != self.human_side:
            action = int(self.agent.select_action(self.env))
            self.env.step(action)

    def human_move(self, action: int) -> str:
        if self.env.terminated:
            return 'Game is over. Press restart.'
        if self.env.current_player != self.human_side:
            return 'It is not your turn.'
        try:
            self.env.step(action)
        except ValueError:
            return 'Invalid move: that cell is already occupied.'
        self.bot_move_if_needed()
        if self.env.terminated:
            if self.env.winner == 0:
                return 'Draw.'
            return 'You win!' if self.env.winner == self.human_side else 'Bot wins.'
        return 'Your move.' if self.env.current_player == self.human_side else 'Bot thinking...'


def checkpoint_choices(root: str | Path = 'artifacts') -> List[str]:
    root = Path(root)
    return sorted(str(p) for p in root.glob('**/checkpoints/*.pt'))


def board_labels(env: GomokuEnv) -> List[str]:
    labels = []
    win_set = set(env.winning_line or [])
    for r in range(env.board_size):
        for c in range(env.board_size):
            cell = int(env.board[r, c])
            label = '·'
            if cell == 1:
                label = '●'
            elif cell == -1:
                label = '○'
            if (r, c) in win_set:
                label = f'[{label}]'
            labels.append(label)
    return labels


def status_text(session: PlaySession) -> str:
    if session.env.terminated:
        if session.env.winner == 0:
            return 'Game over: draw.'
        who = 'Black' if session.env.winner == 1 else 'White'
        return f'Game over: {who} wins.'
    turn = 'You' if session.env.current_player == session.human_side else 'Bot'
    color = 'Black' if session.env.current_player == 1 else 'White'
    return f'{turn} to move ({color}).'


def create_app(artifacts_root: str = 'artifacts', device: str = 'cpu'):
    board_size = 6
    action_count = board_size * board_size
    with gr.Blocks(title='Gomoku 6x6 Human vs DQN') as demo:
        gr.Markdown('# Gomoku 6x6 Human vs DQN')
        with gr.Row():
            checkpoint = gr.Dropdown(choices=checkpoint_choices(artifacts_root), label='Checkpoint', interactive=True)
            agent_type = gr.Dropdown(choices=['dqn'], value='dqn', label='Agent type')
            human_side = gr.Dropdown(choices=['black', 'white'], value='black', label='Your side')
        with gr.Row():
            load_btn = gr.Button('Load / Restart')
            refresh_btn = gr.Button('Refresh checkpoints')
        status = gr.Markdown('Load a checkpoint to start.')
        state = gr.State(None)

        button_grid: List[gr.Button] = []
        for r in range(board_size):
            with gr.Row():
                for c in range(board_size):
                    btn = gr.Button(value='·', min_width=40)
                    button_grid.append(btn)

        def refresh_choices():
            return gr.update(choices=checkpoint_choices(artifacts_root))

        def load_game(checkpoint_path, agent_type_value, human_side_value):
            if not checkpoint_path:
                return None, 'Please choose a checkpoint.', *[gr.update(value='·') for _ in range(action_count)]
            session = PlaySession(
                env=GomokuEnv(board_size=board_size, win_length=5),
                agent_type=agent_type_value,
                checkpoint_path=checkpoint_path,
                human_side=1 if human_side_value == 'black' else -1,
                device=device,
            )
            session.restart()
            labels = board_labels(session.env)
            return session, status_text(session), *[gr.update(value=lab) for lab in labels]

        refresh_btn.click(refresh_choices, outputs=[checkpoint])
        load_btn.click(load_game, inputs=[checkpoint, agent_type, human_side], outputs=[state, status, *button_grid])

        def click_cell(session, idx):
            if session is None:
                return None, 'Load a checkpoint first.', *[gr.update(value='·') for _ in range(action_count)]
            msg = session.human_move(idx)
            labels = board_labels(session.env)
            return session, f'{status_text(session)}\n\n{msg}', *[gr.update(value=lab) for lab in labels]

        for idx, btn in enumerate(button_grid):
            btn.click(lambda session, idx=idx: click_cell(session, idx), inputs=[state], outputs=[state, status, *button_grid])

    return demo
