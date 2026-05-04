from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from gomoku_research.agents.dqn import DQNAgent, DQNNet, DQNTrainer, ReplayBuffer, resolve_torch_device
from gomoku_research.agents.heuristic_agent import HeuristicAgent
from gomoku_research.agents.random_agent import RandomAgent
from gomoku_research.evaluation.evaluate import evaluate_matchup
from gomoku_research.env.gomoku import GomokuEnv
from gomoku_research.utils.checkpoint import save_checkpoint
from gomoku_research.utils.io import save_csv, save_json
from gomoku_research.utils.progress import format_duration


LOGGER = logging.getLogger(__name__)


def build_opponent(name: str):
    name = name.lower()
    if name == 'random':
        return RandomAgent()
    if name == 'heuristic':
        return HeuristicAgent()
    raise ValueError(f'Unknown DQN opponent: {name}')


def linear_schedule(step: int, start: float, end: float, decay_steps: int) -> float:
    if step >= decay_steps:
        return float(end)
    alpha = step / max(decay_steps, 1)
    return float(start + alpha * (end - start))


def normalize_env_cfg(env_cfg: Dict) -> Dict:
    out = dict(env_cfg)
    out['board_size'] = int(out.get('board_size', 9))
    out['win_length'] = int(out.get('win_length', 5))
    out['strict_illegal'] = bool(out.get('strict_illegal', True))
    return out


def run_dqn_training(cfg: Dict, run_dir: str | Path, device: str = 'cpu') -> Dict:
    run_dir = Path(run_dir)
    env_cfg = normalize_env_cfg(cfg['env'])
    cfg['env'] = env_cfg
    train_cfg = cfg['training']
    model_cfg = cfg.get('model', {})
    device_obj = resolve_torch_device(device)
    device_str = str(device_obj)

    env = GomokuEnv(**env_cfg)
    cfg.setdefault('model', {})['action_size'] = int(env.action_size)
    cfg['model']['board_size'] = int(env.board_size)

    online = DQNNet(board_size=env.board_size, channels=model_cfg.get('channels', 64))
    target = DQNNet(board_size=env.board_size, channels=model_cfg.get('channels', 64))
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=train_cfg.get('lr', 1e-3))
    trainer = DQNTrainer(
        online_net=online,
        target_net=target,
        optimizer=optimizer,
        device=device_obj,
        gamma=train_cfg.get('gamma', 0.99),
        grad_clip=train_cfg.get('grad_clip', 5.0),
    )
    acting_agent = DQNAgent(online, device=device_obj)

    replay = ReplayBuffer(train_cfg.get('replay_capacity', 50000))
    opponent_type = train_cfg.get('opponent', 'self')
    fixed_opponent = None if opponent_type == 'self' else build_opponent(opponent_type)
    network_side = int(train_cfg.get('network_side', 1))

    total_steps = int(train_cfg.get('total_steps', 30000))
    batch_size = int(train_cfg.get('batch_size', 128))
    warmup_steps = int(train_cfg.get('warmup_steps', 1000))
    train_freq = int(train_cfg.get('train_freq', 4))
    target_sync_interval = int(train_cfg.get('target_sync_interval', 500))
    checkpoint_interval = int(train_cfg.get('checkpoint_interval', 5000))
    eval_interval = int(train_cfg.get('eval_interval', 3000))
    eval_games = int(train_cfg.get('eval_games', 20))
    eps_start = float(train_cfg.get('epsilon_start', 1.0))
    eps_end = float(train_cfg.get('epsilon_end', 0.05))
    eps_decay_steps = int(train_cfg.get('epsilon_decay_steps', total_steps))
    small_step_penalty = float(train_cfg.get('small_step_penalty', 0.0))
    log_interval = int(train_cfg.get('log_interval', max(1000, total_steps // 100)))
    log_interval = max(1, log_interval)
    next_log_step = min(log_interval, total_steps)

    logs: List[Dict] = []
    jsonl_path = run_dir / 'train_log.jsonl'
    summaries: List[Dict] = []
    illegal_count = 0
    action_count = 0
    td_losses = deque(maxlen=200)
    entropies = deque(maxlen=200)
    q_gaps = deque(maxlen=200)
    q_means = deque(maxlen=200)
    start_time = time.time()

    LOGGER.info(
        'Starting DQN training: run_dir=%s device=%s board=%dx%d win_length=%d action_size=%d '
        'steps=%d opponent=%s network_side=%d replay_capacity=%d batch_size=%d train_freq=%d '
        'eval_interval=%d eval_games=%d',
        run_dir,
        device_str,
        env.board_size,
        env.board_size,
        env.win_length,
        env.action_size,
        total_steps,
        opponent_type,
        network_side,
        replay.capacity,
        batch_size,
        train_freq,
        eval_interval,
        eval_games,
    )

    obs, _ = env.reset()
    while action_count < total_steps:
        epsilon = linear_schedule(action_count, eps_start, eps_end, eps_decay_steps)
        acting_player = env.current_player
        network_turn = opponent_type == 'self' or acting_player == network_side
        if network_turn:
            action, info = acting_agent.select_action(env, epsilon=epsilon, return_info=True)
        else:
            action = fixed_opponent.select_action(env)
            info = {'policy_entropy': 0.0, 'q_mean': 0.0, 'q_max': 0.0}

        legal_before = env.legal_action_mask().astype(bool)
        if not legal_before[action]:
            illegal_count += 1
        prev_obs = env.get_observation().copy()
        result = env.step(action)
        next_obs = result.observation.copy()
        reward = float(result.reward - small_step_penalty)
        done = bool(result.terminated)
        next_mask = env.legal_action_mask().copy()

        if network_turn:
            replay.add(prev_obs, int(action), reward, next_obs, next_mask, done)
            action_count += 1
            entropies.append(float(info.get('policy_entropy', 0.0)))
            q_means.append(float(info.get('q_mean', 0.0)))
        if len(replay) >= max(batch_size, warmup_steps) and action_count % train_freq == 0 and action_count > 0:
            batch = replay.sample(batch_size)
            stats = trainer.train_step(batch)
            td_losses.append(stats['td_loss'])
            q_gaps.append(stats['online_target_q_gap'])

        if action_count > 0 and action_count % target_sync_interval == 0:
            trainer.sync_target()

        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

        if action_count > 0 and action_count % eval_interval == 0:
            eval_agent = DQNAgent(online, device=device_obj)
            random_summary, _ = evaluate_matchup(
                eval_agent,
                RandomAgent(),
                eval_games,
                env_kwargs=env_cfg,
            )
            heuristic_summary, _ = evaluate_matchup(
                eval_agent,
                HeuristicAgent(),
                max(4, eval_games // 2),
                env_kwargs=env_cfg,
            )
            row = {
                'step': action_count,
                'epsilon': epsilon,
                'td_loss_mean': float(np.mean(td_losses) if td_losses else 0.0),
                'q_mean': float(np.mean(q_means) if q_means else 0.0),
                'policy_entropy': float(np.mean(entropies) if entropies else 0.0),
                'online_target_q_gap': float(np.mean(q_gaps) if q_gaps else 0.0),
                'illegal_action_rate': float(illegal_count / max(action_count, 1)),
                'win_rate_vs_random': float(random_summary.black_wins / max(random_summary.games, 1)),
                'win_rate_vs_heuristic': float(heuristic_summary.black_wins / max(heuristic_summary.games, 1)),
                'board_size': int(env.board_size),
                'action_size': int(env.action_size),
                'device': device_str,
                'elapsed_sec': float(time.time() - start_time),
            }
            logs.append(row)
            with jsonl_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
            save_csv(logs, run_dir / 'train_metrics.csv')
            save_json(logs, run_dir / 'train_metrics.json')
            LOGGER.info(
                'DQN eval step=%d random_win=%.3f heuristic_win=%.3f epsilon=%.3f '
                'td_loss=%.5f q_gap=%.5f elapsed=%s',
                action_count,
                row['win_rate_vs_random'],
                row['win_rate_vs_heuristic'],
                row['epsilon'],
                row['td_loss_mean'],
                row['online_target_q_gap'],
                format_duration(row['elapsed_sec']),
            )

        if action_count > 0 and action_count % checkpoint_interval == 0:
            ckpt_path = run_dir / 'checkpoints' / f'dqn_step_{action_count}.pt'
            payload = {
                'model_state': online.state_dict(),
                'target_state': target.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'config': cfg,
                'step': action_count,
            }
            save_checkpoint(ckpt_path, payload)
            summaries.append({'checkpoint': str(ckpt_path), 'step': action_count})
            LOGGER.info('DQN checkpoint saved at step=%d path=%s', action_count, ckpt_path)

        if action_count >= next_log_step:
            elapsed = time.time() - start_time
            steps_per_sec = action_count / max(elapsed, 1e-8)
            remaining = (total_steps - action_count) / max(steps_per_sec, 1e-8)
            LOGGER.info(
                'DQN progress %d/%d (%.1f%%) epsilon=%.3f replay=%d td_loss=%.5f '
                'q_gap=%.5f elapsed=%s eta=%s speed=%.1f steps/s',
                action_count,
                total_steps,
                100.0 * action_count / max(total_steps, 1),
                epsilon,
                len(replay),
                float(np.mean(td_losses) if td_losses else 0.0),
                float(np.mean(q_gaps) if q_gaps else 0.0),
                format_duration(elapsed),
                format_duration(remaining),
                steps_per_sec,
            )
            while next_log_step <= action_count:
                next_log_step += log_interval

    final_ckpt = run_dir / 'checkpoints' / 'dqn_final.pt'
    save_checkpoint(
        final_ckpt,
        {
            'model_state': online.state_dict(),
            'target_state': target.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'config': cfg,
            'step': action_count,
        },
    )
    final_summary = {
        'agent': 'dqn',
        'final_checkpoint': str(final_ckpt),
        'steps': action_count,
        'board_size': int(env.board_size),
        'win_length': int(env.win_length),
        'action_size': int(env.action_size),
        'device': device_str,
        'cuda_available': bool(torch.cuda.is_available()),
        'elapsed_sec': float(time.time() - start_time),
        'illegal_action_rate': float(illegal_count / max(action_count, 1)),
        'final_td_loss_mean': float(np.mean(td_losses) if td_losses else 0.0),
        'final_policy_entropy_mean': float(np.mean(entropies) if entropies else 0.0),
        'final_online_target_q_gap': float(np.mean(q_gaps) if q_gaps else 0.0),
    }
    save_json(final_summary, run_dir / 'summary.json')
    LOGGER.info(
        'Finished DQN training: steps=%d checkpoint=%s elapsed=%s td_loss=%.5f q_gap=%.5f',
        action_count,
        final_ckpt,
        format_duration(final_summary['elapsed_sec']),
        final_summary['final_td_loss_mean'],
        final_summary['final_online_target_q_gap'],
    )
    return final_summary
