from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List

import torch

from gomoku_research.agents.dqn import DQNAgent
from gomoku_research.agents.heuristic_agent import HeuristicAgent
from gomoku_research.agents.random_agent import RandomAgent
from gomoku_research.evaluation.evaluate import evaluate_matchup
from gomoku_research.evaluation.plotting import make_training_plots
from gomoku_research.evaluation.report import build_markdown_report
from gomoku_research.training.train_dqn import run_dqn_training
from gomoku_research.utils.config import dump_config, load_config
from gomoku_research.utils.io import save_csv, save_json
from gomoku_research.utils.metadata import make_run_dir, save_run_metadata
from gomoku_research.utils.seed import set_global_seed


DEFAULT_BOARD_SIZE = 9
DEFAULT_WIN_LENGTH = 5


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )


def pick_device(arg_device: str | None = None) -> str:
    requested = (arg_device or 'auto').lower().strip()
    if requested in {'auto', ''}:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            try:
                return 'cuda' if torch.cuda.is_available() else 'cpu'
            except Exception:
                return 'cpu'
    if requested in {'gpu', 'cuda'} or requested.startswith('cuda'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            try:
                return requested.replace('gpu', 'cuda') if torch.cuda.is_available() else 'cpu'
            except Exception:
                return 'cpu'
    return requested


def build_agent(spec: str, device: str = 'cpu'):
    if spec == 'random':
        return RandomAgent()
    if spec == 'heuristic':
        return HeuristicAgent()
    if spec.startswith('dqn:'):
        return DQNAgent.from_checkpoint(spec.split(':', 1)[1], device=device)
    raise ValueError(f'Unknown agent spec: {spec}')


def env_kwargs_from_args(args) -> Dict:
    return {
        'board_size': int(getattr(args, 'board_size', DEFAULT_BOARD_SIZE)),
        'win_length': int(getattr(args, 'win_length', DEFAULT_WIN_LENGTH)),
        'strict_illegal': bool(getattr(args, 'strict_illegal', True)),
    }


def command_dry_run(args):
    cfg = load_config(args.config)
    seed = int(cfg.get('seed', args.seed or 0))
    run_dir = make_run_dir(args.artifacts_root, args.run_name)
    save_run_metadata(run_dir, cfg, seed, repo_dir=Path(__file__).resolve().parents[1])
    dump_config(cfg, run_dir / 'resolved_config.yaml')
    print(run_dir)


def command_train(args):
    configure_logging()
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get('seed', 0))
    cfg['seed'] = seed
    set_global_seed(seed)
    run_name = args.run_name or f"{cfg.get('agent', 'run')}"
    run_dir = make_run_dir(args.artifacts_root, run_name)
    device = pick_device(args.device or cfg.get('device', 'auto'))
    cfg['device'] = device
    save_run_metadata(run_dir, cfg, seed, repo_dir=Path(__file__).resolve().parents[1])
    dump_config(cfg, run_dir / 'resolved_config.yaml')
    if cfg['agent'] == 'dqn':
        summary = run_dqn_training(cfg, run_dir, device=device)
    else:
        raise ValueError(f"Unsupported agent type {cfg['agent']}")
    print(json.dumps(summary, indent=2))
    return run_dir


def command_eval(args):
    device = pick_device(args.device)
    black = build_agent(args.black, device=device)
    white = build_agent(args.white, device=device)
    summary, records = evaluate_matchup(
        black,
        white,
        games=args.games,
        env_kwargs=env_kwargs_from_args(args),
        seed=args.seed,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary.__dict__, out_dir / 'eval_summary.json')
    save_csv([r.__dict__ for r in records], out_dir / 'game_records.csv')
    print(json.dumps(summary.__dict__, indent=2))


def command_plot(args):
    make_training_plots(args.metrics_csv, args.output_dir, args.x_key)
    print(args.output_dir)


def command_report(args):
    path = build_markdown_report(args.run_dirs, args.output_path)
    print(path)


def command_play(args):
    from gomoku_research.play.app import create_app

    app = create_app(artifacts_root=args.artifacts_root, device=pick_device(args.device))
    app.launch(server_name=args.server_name, server_port=args.server_port, share=False)


def command_run_matrix(args):
    configure_logging()
    cfg = load_config(args.config)
    rows: List[Dict] = []
    root = Path(args.artifacts_root)
    matrix_name = cfg.get('name', 'matrix')
    matrix_dir = make_run_dir(root / 'matrix', matrix_name)
    save_json(cfg, matrix_dir / 'matrix_config.json')
    matrix_device = pick_device(args.device or cfg.get('device', 'auto'))
    for job in cfg.get('jobs', []):
        job_cfg = load_config(job['config'])
        if 'overrides' in job:
            from gomoku_research.utils.config import deep_update
            job_cfg = deep_update(job_cfg, job['overrides'])
        seed = int(job.get('seed', job_cfg.get('seed', 0)))
        job_cfg['seed'] = seed
        job_cfg['device'] = pick_device(args.device or job_cfg.get('device', matrix_device))
        set_global_seed(seed)
        run_dir = make_run_dir(matrix_dir / 'train_jobs', job.get('name', job_cfg.get('agent', 'job')))
        save_run_metadata(run_dir, job_cfg, seed, repo_dir=Path(__file__).resolve().parents[1])
        dump_config(job_cfg, run_dir / 'resolved_config.yaml')
        if job_cfg['agent'] == 'dqn':
            summary = run_dqn_training(job_cfg, run_dir, device=job_cfg['device'])
        else:
            raise ValueError(f"Unsupported agent type {job_cfg['agent']}")
        row = {'job_name': job.get('name', run_dir.name), 'run_dir': str(run_dir), **summary}
        rows.append(row)
        save_csv(rows, matrix_dir / 'matrix_summary.csv')
        save_json(rows, matrix_dir / 'matrix_summary.json')
    print(matrix_dir)


def make_parser():
    parser = argparse.ArgumentParser(description='Reproducible 9x9 Gomoku DQN research codebase.')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('dry-run')
    p.add_argument('--config', required=True)
    p.add_argument('--artifacts-root', default='artifacts')
    p.add_argument('--run-name', default='dry_run')
    p.add_argument('--seed', type=int, default=None)
    p.set_defaults(func=command_dry_run)

    p = sub.add_parser('train')
    p.add_argument('--config', required=True)
    p.add_argument('--artifacts-root', default='artifacts')
    p.add_argument('--run-name', default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--device', default=None, help='auto, cpu, cuda, cuda:0, etc.')
    p.set_defaults(func=command_train)

    p = sub.add_parser('eval')
    p.add_argument('--black', required=True)
    p.add_argument('--white', required=True)
    p.add_argument('--games', type=int, default=32)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default=None, help='auto, cpu, cuda, cuda:0, etc.')
    p.add_argument('--board-size', type=int, default=DEFAULT_BOARD_SIZE)
    p.add_argument('--win-length', type=int, default=DEFAULT_WIN_LENGTH)
    p.add_argument('--strict-illegal', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(func=command_eval)

    p = sub.add_parser('plot')
    p.add_argument('--metrics-csv', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--x-key', required=True)
    p.set_defaults(func=command_plot)

    p = sub.add_parser('report')
    p.add_argument('--run-dirs', nargs='+', required=True)
    p.add_argument('--output-path', required=True)
    p.set_defaults(func=command_report)

    p = sub.add_parser('play')
    p.add_argument('--artifacts-root', default='artifacts')
    p.add_argument('--device', default=None, help='auto, cpu, cuda, cuda:0, etc.')
    p.add_argument('--server-name', default='127.0.0.1')
    p.add_argument('--server-port', type=int, default=7860)
    p.set_defaults(func=command_play)

    p = sub.add_parser('run-matrix')
    p.add_argument('--config', required=True)
    p.add_argument('--artifacts-root', default='artifacts')
    p.add_argument('--device', default=None, help='auto, cpu, cuda, cuda:0, etc.')
    p.set_defaults(func=command_run_matrix)
    return parser


def main(argv: List[str] | None = None):
    parser = make_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    main()
