from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

ROOT = Path(__file__).resolve().parents[1]
ALPHAZERO_DIR = ROOT / "alphazero"
if str(ALPHAZERO_DIR) not in sys.path:
    sys.path.insert(0, str(ALPHAZERO_DIR))

from game import Board  # noqa: E402
from mcts_alphaZero import MCTSPlayer, PolicyValuePlayer  # noqa: E402
from policy_value_net_numpy import PolicyValueNetNumpy  # noqa: E402
from policy_value_net_pytorch import PolicyValueNet  # noqa: E402

from gomoku_research.agents.dqn import DQNAgent  # noqa: E402
from gomoku_research.env.gomoku import GomokuEnv  # noqa: E402


# ============================================================
# Changed for 9x9 Gomoku
# Old:
# BOARD_SIZE = 6
# WIN_LENGTH = 5
# ============================================================
BOARD_SIZE = 9
WIN_LENGTH = 5


# ============================================================
# IMPORTANT:
# These paths must point to NEW 9x9 checkpoints.
# Old 6x6 checkpoints cannot be reused directly because:
# 6x6 action size = 36
# 9x9 action size = 81
# ===========================================================
DQN_REGULAR = ROOT / "artifacts/dqn_20260502_134505/checkpoints/dqn_final.pt"
DQN_ENHANCED = ROOT / "artifacts/dqn_20260502_134815/checkpoints/dqn_final.pt"
AZ_ORIGINAL = ROOT / "alphazero/baseline_policy_9x9/current_policy.model"
AZ_RAW = ROOT / "alphazero/raw_policy_9x9/current_policy.model"
AZ_ENHANCED = ROOT / "alphazero/tactical_policy_9x9/current_policy.model"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str
    path: Path
    variant: str
    uses_mcts: bool = False
    tactical: bool = False
    raw_policy: bool = False


MODEL_SPECS = [
    ModelSpec(
        key="regular_dqn",
        label="Regular DQN",
        family="DQN",
        path=DQN_REGULAR,
        variant="standard value-based baseline",
    ),
    ModelSpec(
        key="enhanced_dqn",
        label="Enhanced DQN",
        family="DQN",
        path=DQN_ENHANCED,
        variant="longer training budget and replay",
    ),
    ModelSpec(
        key="original_alphazero",
        label="Original AlphaZero",
        family="AlphaZero",
        path=AZ_ORIGINAL,
        variant="policy-value network with MCTS",
        uses_mcts=True,
    ),
    ModelSpec(
        key="raw_alphazero",
        label="AlphaZero without MCTS",
        family="AlphaZero",
        path=AZ_RAW,
        variant="policy-value network without MCTS",
        raw_policy=True,
    ),
    ModelSpec(
        key="enhanced_alphazero",
        label="Enhanced AlphaZero",
        family="AlphaZero",
        path=AZ_ENHANCED,
        variant="MCTS with tactical win/block boost",
        uses_mcts=True,
        tactical=True,
    ),
]


def resolve_device(device: str) -> str:
    """
    Resolve requested device safely.

    Use:
        --device cuda
    when running on a GPU machine.

    If CUDA is requested but unavailable, the code falls back to CPU instead
    of crashing immediately.
    """
    requested = str(device).lower().strip()

    if requested in {"gpu", "cuda"}:
        if torch.cuda.is_available():
            return "cuda"
        print("CUDA requested but torch.cuda.is_available() is False. Falling back to CPU.")
        return "cpu"

    if requested.startswith("cuda"):
        if torch.cuda.is_available():
            return requested
        print(f"{requested} requested but CUDA is unavailable. Falling back to CPU.")
        return "cpu"

    return requested


def set_global_seed(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TournamentAgent:
    def __init__(self, spec: ModelSpec):
        self.spec = spec

    def select_action(self, env: GomokuEnv) -> int:
        raise NotImplementedError


class DQNTournamentAgent(TournamentAgent):
    def __init__(self, spec: ModelSpec, device: str):
        super().__init__(spec)
        self.device = device
        self.agent = DQNAgent.from_checkpoint(spec.path, device=device)

    def select_action(self, env: GomokuEnv) -> int:
        return int(self.agent.select_action(env, epsilon=0.0))


class AlphaZeroTournamentAgent(TournamentAgent):
    def __init__(self, spec: ModelSpec, alpha_playouts: int, c_puct: float, device: str = "cpu"):
        super().__init__(spec)

        # ===== CHANGED: load PyTorch AlphaZero model instead of NumPy/pickle model =====
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()

        policy_net = PolicyValueNet(
            BOARD_SIZE,
            BOARD_SIZE,
            model_file=str(spec.path),
            use_gpu=use_gpu,
        )
        # ===== END CHANGED =====

        if spec.raw_policy:
            self.player = PolicyValuePlayer(policy_net.policy_value_fn)
        else:
            self.player = MCTSPlayer(
                policy_net.policy_value_fn,
                c_puct=c_puct,
                n_playout=alpha_playouts,
                use_tactical_boost=spec.tactical,
            )

    def select_action(self, env: GomokuEnv) -> int:
        board = env_to_alpha_board(env)
        alpha_move = int(self.player.get_action(board))
        action = alpha_to_env_action(alpha_move)

        if action not in set(int(a) for a in env.legal_actions()):
            raise RuntimeError(
                f"{self.spec.label} selected illegal action {action} "
                f"(alpha move {alpha_move})."
            )

        return action


def env_to_alpha_action(action: int) -> int:
    row, col = divmod(int(action), BOARD_SIZE)
    return (BOARD_SIZE - 1 - row) * BOARD_SIZE + col


def alpha_to_env_action(action: int) -> int:
    row, col = divmod(int(action), BOARD_SIZE)
    return (BOARD_SIZE - 1 - row) * BOARD_SIZE + col


def occupied_env_actions(env: GomokuEnv) -> set[int]:
    return {int(action) for action, value in enumerate(env.board.reshape(-1)) if int(value) != 0}


def env_to_alpha_board(env: GomokuEnv) -> Board:
    board = Board(width=BOARD_SIZE, height=BOARD_SIZE, n_in_row=WIN_LENGTH)
    board.init_board(start_player=0)

    states: dict[int, int] = {}
    for env_action, value in enumerate(env.board.reshape(-1)):
        if int(value) == 0:
            continue
        alpha_action = env_to_alpha_action(env_action)
        states[alpha_action] = 1 if int(value) == 1 else 2

    board.states = states
    board.availables = [
        env_to_alpha_action(action)
        for action in range(env.action_size)
        if action not in occupied_env_actions(env)
    ]
    board.current_player = 1 if env.current_player == 1 else 2
    board.last_move = -1 if env.last_action is None else env_to_alpha_action(env.last_action)

    return board


def validate_model_paths() -> None:
    missing = []
    for spec in MODEL_SPECS:
        if not spec.path.exists():
            missing.append((spec.label, spec.path))

    if missing:
        message_lines = [
            "Missing model checkpoint files.",
            "",
            "Because this file is now configured for a 9x9 board, you must retrain",
            "DQN and AlphaZero and update the checkpoint paths before running a full tournament.",
            "",
            "Missing files:",
        ]

        for label, path in missing:
            message_lines.append(f"- {label}: {path}")

        message_lines.extend(
            [
                "",
                "Reminder:",
                "- 6x6 models usually output 36 actions.",
                "- 9x9 models must output 81 actions.",
                "- Old 6x6 checkpoints cannot be reused directly for 9x9.",
                "",
                "You can still run with --dry-run only after these paths exist.",
            ]
        )

        raise FileNotFoundError("\n".join(message_lines))


def load_agents(device: str, alpha_playouts: int, c_puct: float) -> dict[str, TournamentAgent]:
    validate_model_paths()

    agents: dict[str, TournamentAgent] = {}

    for spec in MODEL_SPECS:
        if spec.family == "DQN":
            agents[spec.key] = DQNTournamentAgent(spec, device=device)
        else:
            agents[spec.key] = AlphaZeroTournamentAgent(
   	    spec,
	    alpha_playouts=alpha_playouts,
	    c_puct=c_puct,
	    device=device,
	)

    return agents


def play_game(
    black: TournamentAgent,
    white: TournamentAgent,
    seed: int,
    device: str,
) -> dict[str, Any]:
    set_global_seed(seed, device=device)

    env = GomokuEnv(board_size=BOARD_SIZE, win_length=WIN_LENGTH)
    env.reset(seed=seed)

    history: list[int] = []

    while not env.terminated:
        agent = black if env.current_player == 1 else white
        action = int(agent.select_action(env))
        env.step(action)
        history.append(action)

    if env.winner == 1:
        winner_key = black.spec.key
        winner_label = black.spec.label
        winner_color = "black"
    elif env.winner == -1:
        winner_key = white.spec.key
        winner_label = white.spec.label
        winner_color = "white"
    else:
        winner_key = "draw"
        winner_label = "Draw"
        winner_color = "draw"

    return {
        "seed": seed,
        "board_size": BOARD_SIZE,
        "win_length": WIN_LENGTH,
        "black_key": black.spec.key,
        "black_model": black.spec.label,
        "white_key": white.spec.key,
        "white_model": white.spec.label,
        "winner_key": winner_key,
        "winner_model": winner_label,
        "winner_color": winner_color,
        "is_draw": int(env.winner == 0),
        "num_moves": int(env.move_count),
        "move_history": json.dumps(history),
    }


def tournament_schedule(games_per_color: int) -> list[tuple[ModelSpec, ModelSpec, ModelSpec, ModelSpec, int]]:
    schedule = []

    for i, spec_a in enumerate(MODEL_SPECS):
        for spec_b in MODEL_SPECS[i + 1 :]:
            for repeat in range(games_per_color):
                schedule.append((spec_a, spec_b, spec_a, spec_b, repeat))
            for repeat in range(games_per_color):
                schedule.append((spec_a, spec_b, spec_b, spec_a, repeat))

    return schedule


def score_for(record: dict[str, Any], model_key: str) -> float:
    if record["winner_key"] == "draw":
        return 0.5
    return 1.0 if record["winner_key"] == model_key else 0.0


def bootstrap_ci(scores: Iterable[float], samples: int, rng: np.random.Generator) -> tuple[float, float]:
    values = np.array(list(scores), dtype=float)

    if values.size == 0:
        return float("nan"), float("nan")

    if values.size == 1 or samples <= 0:
        return float(values.mean()), float(values.mean())

    estimates = np.empty(samples, dtype=float)

    for index in range(samples):
        estimates[index] = rng.choice(values, size=values.size, replace=True).mean()

    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def wilson_ci(wins: int, games: int, z_value: float = 1.96) -> tuple[float, float]:
    if games <= 0:
        return float("nan"), float("nan")

    phat = wins / games
    denom = 1 + z_value**2 / games
    center = (phat + z_value**2 / (2 * games)) / denom
    margin = z_value * np.sqrt((phat * (1 - phat) + z_value**2 / (4 * games)) / games) / denom

    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def summarize_pairwise(
    records: list[dict[str, Any]],
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for i, spec_a in enumerate(MODEL_SPECS):
        for spec_b in MODEL_SPECS[i + 1 :]:
            pair_records = [
                record
                for record in records
                if {record["black_key"], record["white_key"]} == {spec_a.key, spec_b.key}
            ]

            a_scores = [score_for(record, spec_a.key) for record in pair_records]
            b_scores = [score_for(record, spec_b.key) for record in pair_records]

            a_wins = sum(1 for record in pair_records if record["winner_key"] == spec_a.key)
            b_wins = sum(1 for record in pair_records if record["winner_key"] == spec_b.key)
            draws = sum(1 for record in pair_records if record["winner_key"] == "draw")
            games = len(pair_records)

            a_ci = bootstrap_ci(a_scores, bootstrap_samples, rng)
            b_ci = bootstrap_ci(b_scores, bootstrap_samples, rng)

            a_win_ci = wilson_ci(a_wins, games)
            b_win_ci = wilson_ci(b_wins, games)

            row = {
                "model_a_key": spec_a.key,
                "model_a": spec_a.label,
                "model_b_key": spec_b.key,
                "model_b": spec_b.label,
                "games": games,
                "model_a_wins": a_wins,
                "model_b_wins": b_wins,
                "draws": draws,
                "model_a_score": f"{sum(a_scores):.3f}",
                "model_b_score": f"{sum(b_scores):.3f}",
                "model_a_score_rate": f"{np.mean(a_scores) if a_scores else float('nan'):.6f}",
                "model_b_score_rate": f"{np.mean(b_scores) if b_scores else float('nan'):.6f}",
                "model_a_score_ci_low": f"{a_ci[0]:.6f}",
                "model_a_score_ci_high": f"{a_ci[1]:.6f}",
                "model_b_score_ci_low": f"{b_ci[0]:.6f}",
                "model_b_score_ci_high": f"{b_ci[1]:.6f}",
                "model_a_win_rate": f"{a_wins / games if games else float('nan'):.6f}",
                "model_a_win_ci_low": f"{a_win_ci[0]:.6f}",
                "model_a_win_ci_high": f"{a_win_ci[1]:.6f}",
                "model_b_win_rate": f"{b_wins / games if games else float('nan'):.6f}",
                "model_b_win_ci_low": f"{b_win_ci[0]:.6f}",
                "model_b_win_ci_high": f"{b_win_ci[1]:.6f}",
            }

            row.update(color_split_for_pair(pair_records, spec_a, spec_b))
            rows.append(row)

    return rows


def color_split_for_pair(records: list[dict[str, Any]], spec_a: ModelSpec, spec_b: ModelSpec) -> dict[str, str]:
    out: dict[str, str] = {}

    for spec in [spec_a, spec_b]:
        for color in ["black", "white"]:
            color_records = [record for record in records if record[f"{color}_key"] == spec.key]
            scores = [score_for(record, spec.key) for record in color_records]

            out[f"{spec.key}_{color}_games"] = str(len(color_records))
            out[f"{spec.key}_{color}_score_rate"] = f"{np.mean(scores) if scores else float('nan'):.6f}"

    return out


def summarize_leaderboard(
    records: list[dict[str, Any]],
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for spec in MODEL_SPECS:
        model_records = [
            record
            for record in records
            if spec.key in (record["black_key"], record["white_key"])
        ]

        scores = [score_for(record, spec.key) for record in model_records]
        wins = sum(1 for record in model_records if record["winner_key"] == spec.key)
        draws = sum(1 for record in model_records if record["winner_key"] == "draw")
        losses = len(model_records) - wins - draws

        score_ci = bootstrap_ci(scores, bootstrap_samples, rng)
        win_ci = wilson_ci(wins, len(model_records))

        black_records = [record for record in model_records if record["black_key"] == spec.key]
        white_records = [record for record in model_records if record["white_key"] == spec.key]

        black_scores = [score_for(record, spec.key) for record in black_records]
        white_scores = [score_for(record, spec.key) for record in white_records]

        rows.append(
            {
                "model_key": spec.key,
                "model": spec.label,
                "family": spec.family,
                "variant": spec.variant,
                "games": len(model_records),
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "score": f"{sum(scores):.3f}",
                "score_rate": f"{np.mean(scores) if scores else float('nan'):.6f}",
                "score_ci_low": f"{score_ci[0]:.6f}",
                "score_ci_high": f"{score_ci[1]:.6f}",
                "win_rate": f"{wins / len(model_records) if model_records else float('nan'):.6f}",
                "win_ci_low": f"{win_ci[0]:.6f}",
                "win_ci_high": f"{win_ci[1]:.6f}",
                "black_games": len(black_records),
                "black_score_rate": f"{np.mean(black_scores) if black_scores else float('nan'):.6f}",
                "white_games": len(white_records),
                "white_score_rate": f"{np.mean(white_scores) if white_scores else float('nan'):.6f}",
            }
        )

    rows.sort(key=lambda row: float(row["score_rate"]), reverse=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []

    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def relabel_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = {spec.key: spec.label for spec in MODEL_SPECS}

    for record in records:
        black_key = record.get("black_key", "")
        white_key = record.get("white_key", "")
        winner_key = record.get("winner_key", "")

        if black_key in labels:
            record["black_model"] = labels[black_key]
        if white_key in labels:
            record["white_model"] = labels[white_key]
        if winner_key in labels:
            record["winner_model"] = labels[winner_key]

        pair_key = str(record.get("pair_key", ""))

        if "__" in pair_key:
            left_key, right_key = pair_key.split("__", 1)
            if left_key in labels and right_key in labels:
                record["pair_label"] = f"{labels[left_key]} vs {labels[right_key]}"

    return records


def write_config(path: Path, args: argparse.Namespace, device: str) -> None:
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "board_size": BOARD_SIZE,
        "win_length": WIN_LENGTH,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "games_per_color": args.games_per_color,
        "alpha_playouts": args.alpha_playouts,
        "alpha_c_puct": args.alpha_c_puct,
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "models": [
            {
                "key": spec.key,
                "label": spec.label,
                "family": spec.family,
                "variant": spec.variant,
                "path": str(spec.path.relative_to(ROOT)),
                "uses_mcts": spec.uses_mcts,
                "tactical": spec.tactical,
                "raw_policy": spec.raw_policy,
            }
            for spec in MODEL_SPECS
        ],
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def refresh_config_labels(path: Path, args: argparse.Namespace, device: str) -> None:
    specs = {spec.key: spec for spec in MODEL_SPECS}

    if not path.exists():
        write_config(path, args, device=device)
        return

    payload = json.loads(path.read_text(encoding="utf-8"))

    payload["board_size"] = BOARD_SIZE
    payload["win_length"] = WIN_LENGTH
    payload["device"] = device
    payload["cuda_available"] = torch.cuda.is_available()

    for model in payload.get("models", []):
        spec = specs.get(model.get("key"))

        if spec is None:
            continue

        model.update(
            {
                "label": spec.label,
                "family": spec.family,
                "variant": spec.variant,
                "uses_mcts": spec.uses_mcts,
                "tactical": spec.tactical,
                "raw_policy": spec.raw_policy,
            }
        )

    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def plot_leaderboard(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [row["model"] for row in rows]
    values = np.array([float(row["score_rate"]) for row in rows])
    lows = np.array([float(row["score_ci_low"]) for row in rows])
    highs = np.array([float(row["score_ci_high"]) for row in rows])

    lower_err = values - lows
    upper_err = highs - values

    colors = ["#377eb8" if row["family"] == "DQN" else "#4daf4a" for row in rows]

    plt.figure(figsize=(10, 5.8))
    plt.bar(
        np.arange(len(rows)),
        values,
        yerr=[lower_err, upper_err],
        capsize=5,
        color=colors,
        alpha=0.86,
    )
    plt.xticks(np.arange(len(rows)), labels, rotation=20, ha="right")
    plt.ylabel("score rate")
    plt.ylim(0, 1.05)
    plt.title("Five-Model Tournament Leaderboard with 95% Bootstrap CIs")
    plt.grid(True, axis="y", alpha=0.28)

    for index, value in enumerate(values):
        plt.text(index, value + 0.035, f"{value:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_dir / "leaderboard_with_ci.png", dpi=180)
    plt.close()


def plot_pairwise_heatmap(records: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [spec.label for spec in MODEL_SPECS]
    matrix = np.full((len(MODEL_SPECS), len(MODEL_SPECS)), 0.5, dtype=float)

    for row_index, row_spec in enumerate(MODEL_SPECS):
        for col_index, col_spec in enumerate(MODEL_SPECS):
            if row_index == col_index:
                continue

            games = [
                record
                for record in records
                if {record["black_key"], record["white_key"]} == {row_spec.key, col_spec.key}
            ]

            scores = [score_for(record, row_spec.key) for record in games]
            matrix[row_index, col_index] = float(np.mean(scores)) if scores else np.nan

    plt.figure(figsize=(8.5, 7.2))
    image = plt.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn")
    plt.colorbar(image, label="row model score rate")
    plt.xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    plt.yticks(np.arange(len(labels)), labels)
    plt.title("Pairwise Tournament Score Rates")

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            plt.text(
                col_index,
                row_index,
                f"{matrix[row_index, col_index]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(out_dir / "pairwise_score_heatmap.png", dpi=180)
    plt.close()


def plot_color_split(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [row["model"] for row in rows]
    black = np.array([float(row["black_score_rate"]) for row in rows])
    white = np.array([float(row["white_score_rate"]) for row in rows])

    x_values = np.arange(len(rows))
    width = 0.36

    plt.figure(figsize=(10, 5.8))
    plt.bar(
        x_values - width / 2,
        black,
        width,
        label="as black",
        color="#222222",
        alpha=0.82,
    )
    plt.bar(
        x_values + width / 2,
        white,
        width,
        label="as white",
        color="#dddddd",
        edgecolor="#555555",
        alpha=0.95,
    )
    plt.xticks(x_values, labels, rotation=20, ha="right")
    plt.ylabel("score rate")
    plt.ylim(0, 1.05)
    plt.title("Tournament Color Split")
    plt.grid(True, axis="y", alpha=0.28)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "color_split_summary.png", dpi=180)
    plt.close()


def refresh_outputs_from_games(args: argparse.Namespace, out_dir: Path, device: str) -> None:
    games_path = out_dir / "tournament_games.csv"

    if not games_path.exists():
        raise FileNotFoundError(f"Cannot refresh plots because {games_path} does not exist.")

    records = relabel_records(read_csv_records(games_path))

    pairwise = summarize_pairwise(
        records,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 1000,
    )
    leaderboard = summarize_leaderboard(
        records,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 2000,
    )

    write_csv(games_path, records)
    write_csv(out_dir / "pairwise_summary.csv", pairwise)
    write_csv(out_dir / "leaderboard.csv", leaderboard)

    refresh_config_labels(out_dir / "tournament_config.json", args, device=device)

    plot_leaderboard(leaderboard, out_dir)
    plot_pairwise_heatmap(records, out_dir)
    plot_color_split(leaderboard, out_dir)

    print(f"Refreshed tournament summaries and plots from {games_path}")


def run_tournament(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_from_games:
        refresh_outputs_from_games(args, out_dir, device=device)
        return

    if args.dry_run:
        schedule = tournament_schedule(args.games_per_color)

        print("Configuration:")
        print(f"- Board size: {BOARD_SIZE}x{BOARD_SIZE}")
        print(f"- Win length: {WIN_LENGTH}")
        print(f"- Requested device: {args.device}")
        print(f"- Resolved device: {device}")
        print(f"- CUDA available: {torch.cuda.is_available()}")
        print(f"- Scheduled games: {len(schedule)}")
        print(f"- AlphaZero MCTS playouts: {args.alpha_playouts}")
        print("")

        print("Model paths:")
        for spec in MODEL_SPECS:
            status = "FOUND" if spec.path.exists() else "MISSING"
            print(f"- [{status}] {spec.label}: {spec.path.relative_to(ROOT)}")

        return

    agents = load_agents(
        device=device,
        alpha_playouts=args.alpha_playouts,
        c_puct=args.alpha_c_puct,
    )

    write_config(out_dir / "tournament_config.json", args, device=device)

    records: list[dict[str, Any]] = []
    schedule = tournament_schedule(args.games_per_color)
    start = time.time()

    for game_index, (pair_a, pair_b, black_spec, white_spec, repeat) in enumerate(schedule, start=1):
        seed = args.seed + game_index - 1

        record = play_game(
            agents[black_spec.key],
            agents[white_spec.key],
            seed=seed,
            device=device,
        )

        record.update(
            {
                "game_id": game_index,
                "pair_key": f"{pair_a.key}__{pair_b.key}",
                "pair_label": f"{pair_a.label} vs {pair_b.label}",
                "repeat": repeat,
                "device": device,
                "elapsed_sec": f"{time.time() - start:.3f}",
            }
        )

        records.append(record)

        if args.progress_interval and (
            game_index == 1
            or game_index % args.progress_interval == 0
            or game_index == len(schedule)
        ):
            print(
                f"{game_index}/{len(schedule)} games "
                f"({100 * game_index / len(schedule):.1f}%) "
                f"elapsed={time.time() - start:.1f}s "
                f"device={device}"
            )

    pairwise = summarize_pairwise(
        records,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 1000,
    )
    leaderboard = summarize_leaderboard(
        records,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed + 2000,
    )

    write_csv(out_dir / "tournament_games.csv", records)
    write_csv(out_dir / "pairwise_summary.csv", pairwise)
    write_csv(out_dir / "leaderboard.csv", leaderboard)

    plot_leaderboard(leaderboard, out_dir)
    plot_pairwise_heatmap(records, out_dir)
    plot_color_split(leaderboard, out_dir)

    print(f"Wrote tournament outputs to {out_dir}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a color-swapped five-model Gomoku tournament on a 9x9 board."
    )

    parser.add_argument("--games-per-color", type=int, default=20)
    parser.add_argument("--alpha-playouts", type=int, default=200)
    parser.add_argument("--alpha-c-puct", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--output-dir", default="final_report/tournament_9x9")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--progress-interval", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--plot-from-games",
        action="store_true",
        help="Refresh summaries and plots from an existing tournament_games.csv without replaying games.",
    )

    return parser


def main() -> None:
    args = make_parser().parse_args()
    run_tournament(args)


if __name__ == "__main__":
    main()
