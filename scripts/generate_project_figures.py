from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "final_report" / "figures"
SUMMARY_PATH = ROOT / "final_report" / "model_comparison_summary.csv"

DQN_RUNS = [
    {
        "name": "Regular DQN",
        "variant": "standard value-based baseline",
        "path": ROOT
        / "artifacts/matrix/dqn_seed42_20260420_094923/train_jobs/"
        / "dqn_seed42_20260420_094923/train_metrics.csv",
    },
    {
        "name": "Enhanced DQN",
        "variant": "longer training budget and replay",
        "path": ROOT
        / "artifacts/matrix/dqn_seed42_20260420_094923/train_jobs/"
        / "dqn_strong_seed42_20260420_094948/train_metrics.csv",
    },
]

ALPHAZERO_RUNS = [
    {
        "name": "Original AlphaZero",
        "variant": "policy-value network with MCTS",
        "path": ROOT / "alphazero/training_logs/train_progress.csv",
    },
    {
        "name": "AlphaZero without MCTS",
        "variant": "policy-value network without MCTS",
        "path": ROOT / "alphazero/training_logs/raw_train_progress.csv",
    },
    {
        "name": "Enhanced AlphaZero",
        "variant": "MCTS with tactical win/block boost",
        "path": ROOT / "alphazero/training_logs/tactical_train_progress.csv",
    },
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_float(value: str | None) -> float:
    if value is None or value == "":
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def column(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([parse_float(row.get(key)) for row in rows], dtype=float)


def finite_pair(x_values: np.ndarray, y_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(x_values) & np.isfinite(y_values)
    return x_values[mask], y_values[mask]


def last_finite(values: np.ndarray, default: float = np.nan) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return default
    return float(finite[-1])


def max_finite(values: np.ndarray, default: float = np.nan) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return default
    return float(np.max(finite))


def evaluated_row(rows: list[dict[str, str]]) -> dict[str, str]:
    for row in reversed(rows):
        if parse_float(row.get("evaluated")) == 1 and np.isfinite(parse_float(row.get("win_ratio"))):
            return row
    return rows[-1]


def setup_axes(title: str, xlabel: str, ylabel: str):
    ax = plt.gca()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.28)
    return ax


def plot_series(rows: list[dict[str, str]], x_key: str, y_key: str, label: str, **kwargs) -> None:
    x_values, y_values = finite_pair(column(rows, x_key), column(rows, y_key))
    if x_values.size:
        plt.plot(x_values, y_values, label=label, linewidth=2.0, **kwargs)


def write_summary(summary_rows: list[dict[str, str]]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "family",
        "variant",
        "training_x",
        "training_points",
        "final_logged_win_rate",
        "best_logged_win_rate",
        "evaluation_opponent",
        "secondary_logged_win_rate",
        "secondary_opponent",
        "final_loss_metric",
        "final_loss_value",
        "source_csv",
    ]
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def make_dqn_training_curves(dqn_data: list[tuple[dict[str, object], list[dict[str, str]]]]) -> None:
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    for spec, rows in dqn_data:
        plot_series(rows, "step", "win_rate_vs_heuristic", f"{spec['name']} vs heuristic")
        plot_series(rows, "step", "win_rate_vs_random", f"{spec['name']} vs random", linestyle="--")
    setup_axes("DQN Logged Win Rates", "training steps", "win rate")
    plt.ylim(-0.02, 1.02)
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 2)
    for spec, rows in dqn_data:
        plot_series(rows, "step", "td_loss_mean", str(spec["name"]))
    setup_axes("TD Loss", "training steps", "mean smooth L1 loss")
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 3)
    for spec, rows in dqn_data:
        plot_series(rows, "step", "epsilon", str(spec["name"]))
    setup_axes("Exploration Schedule", "training steps", "epsilon")
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 4)
    for spec, rows in dqn_data:
        plot_series(rows, "step", "online_target_q_gap", str(spec["name"]))
    setup_axes("Online/Target Q Gap", "training steps", "absolute Q gap")
    plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "dqn_training_curves.png", dpi=180)
    plt.close()


def make_alphazero_training_curves(az_data: list[tuple[dict[str, object], list[dict[str, str]]]]) -> None:
    plt.figure(figsize=(12, 8))
    plots = [
        ("loss", "Training Loss", "loss"),
        ("entropy", "Policy Entropy", "entropy"),
        ("kl", "Policy KL Divergence", "KL"),
        ("best_win_ratio", "Best Logged Win Ratio", "win ratio"),
    ]
    for index, (key, title, ylabel) in enumerate(plots, start=1):
        plt.subplot(2, 2, index)
        for spec, rows in az_data:
            plot_series(rows, "batch", key, str(spec["name"]))
        setup_axes(title, "self-play batch", ylabel)
        if key == "best_win_ratio":
            plt.ylim(-0.02, 1.02)
        plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "alphazero_training_curves.png", dpi=180)
    plt.close()


def make_logged_win_rate_comparison(summary_rows: list[dict[str, str]]) -> None:
    names = [row["model"] for row in summary_rows]
    final_values = np.array([float(row["final_logged_win_rate"]) for row in summary_rows])
    best_values = np.array([float(row["best_logged_win_rate"]) for row in summary_rows])
    colors = ["#377eb8" if row["family"] == "DQN" else "#4daf4a" for row in summary_rows]
    x_values = np.arange(len(names))

    plt.figure(figsize=(11, 6.2))
    bars = plt.bar(x_values, final_values, color=colors, alpha=0.82, label="final logged win rate")
    plt.scatter(x_values, best_values, color="black", marker="D", s=55, label="best logged win rate")
    for bar, value in zip(bars, final_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for x, value in zip(x_values, best_values):
        plt.text(x, min(value + 0.06, 0.98), f"best {value:.2f}", ha="center", fontsize=8)

    labels = [
        f"{row['model']}\nvs {row['evaluation_opponent']}" for row in summary_rows
    ]
    plt.xticks(x_values, labels, rotation=0, fontsize=9)
    plt.ylabel("logged evaluation win rate")
    plt.title("Five-Model Logged Win-Rate Comparison")
    plt.ylim(0, 1.08)
    plt.grid(True, axis="y", alpha=0.28)
    plt.legend(loc="upper left", fontsize=9)
    plt.figtext(
        0.5,
        0.01,
        "Comparison uses logged evaluations: DQN vs heuristic; AlphaZero variants vs pure MCTS.",
        ha="center",
        fontsize=9,
    )
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(FIGURE_DIR / "logged_win_rate_comparison.png", dpi=180)
    plt.close()


def make_model_training_summary(
    summary_rows: list[dict[str, str]],
    dqn_data: list[tuple[dict[str, object], list[dict[str, str]]]],
    az_data: list[tuple[dict[str, object], list[dict[str, str]]]],
) -> None:
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    names = [row["model"] for row in summary_rows]
    final_values = [float(row["final_logged_win_rate"]) for row in summary_rows]
    colors = ["#377eb8" if row["family"] == "DQN" else "#4daf4a" for row in summary_rows]
    plt.bar(np.arange(len(names)), final_values, color=colors, alpha=0.82)
    plt.xticks(np.arange(len(names)), names, rotation=25, ha="right")
    setup_axes("Final Logged Evaluation", "", "win rate")
    plt.ylim(0, 1.05)

    plt.subplot(2, 2, 2)
    for spec, rows in dqn_data:
        plot_series(rows, "step", "win_rate_vs_heuristic", str(spec["name"]))
    setup_axes("DQN vs Heuristic", "training steps", "win rate")
    plt.ylim(-0.02, 1.02)
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 3)
    for spec, rows in az_data:
        plot_series(rows, "batch", "best_win_ratio", str(spec["name"]))
    setup_axes("AlphaZero vs Pure MCTS", "self-play batch", "best win ratio")
    plt.ylim(-0.02, 1.02)
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 4)
    for spec, rows in az_data:
        plot_series(rows, "batch", "loss", str(spec["name"]))
    setup_axes("AlphaZero Loss", "self-play batch", "loss")
    plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "model_training_summary.png", dpi=180)
    plt.close()


def build_summary(
    dqn_data: list[tuple[dict[str, object], list[dict[str, str]]]],
    az_data: list[tuple[dict[str, object], list[dict[str, str]]]],
) -> list[dict[str, str]]:
    summary_rows: list[dict[str, str]] = []
    for spec, rows in dqn_data:
        heuristic = column(rows, "win_rate_vs_heuristic")
        random_rates = column(rows, "win_rate_vs_random")
        loss = column(rows, "td_loss_mean")
        step = column(rows, "step")
        summary_rows.append(
            {
                "model": str(spec["name"]),
                "family": "DQN",
                "variant": str(spec["variant"]),
                "training_x": str(int(last_finite(step, 0))),
                "training_points": str(len(rows)),
                "final_logged_win_rate": f"{last_finite(heuristic, 0.0):.6f}",
                "best_logged_win_rate": f"{max_finite(heuristic, 0.0):.6f}",
                "evaluation_opponent": "heuristic",
                "secondary_logged_win_rate": f"{last_finite(random_rates, 0.0):.6f}",
                "secondary_opponent": "random",
                "final_loss_metric": "td_loss_mean",
                "final_loss_value": f"{last_finite(loss, 0.0):.6f}",
                "source_csv": str(Path(spec["path"]).relative_to(ROOT)),
            }
        )

    for spec, rows in az_data:
        row = evaluated_row(rows)
        win_ratio = parse_float(row.get("win_ratio"))
        best_win = max_finite(column(rows, "best_win_ratio"), 0.0)
        loss = column(rows, "loss")
        batch = column(rows, "batch")
        summary_rows.append(
            {
                "model": str(spec["name"]),
                "family": "AlphaZero",
                "variant": str(spec["variant"]),
                "training_x": str(int(last_finite(batch, 0))),
                "training_points": str(len(rows)),
                "final_logged_win_rate": f"{win_ratio if np.isfinite(win_ratio) else 0.0:.6f}",
                "best_logged_win_rate": f"{best_win:.6f}",
                "evaluation_opponent": "pure MCTS",
                "secondary_logged_win_rate": "",
                "secondary_opponent": "",
                "final_loss_metric": "loss",
                "final_loss_value": f"{last_finite(loss, 0.0):.6f}",
                "source_csv": str(Path(spec["path"]).relative_to(ROOT)),
            }
        )
    return summary_rows


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    dqn_data = [(spec, read_csv(Path(spec["path"]))) for spec in DQN_RUNS]
    az_data = [(spec, read_csv(Path(spec["path"]))) for spec in ALPHAZERO_RUNS]
    summary_rows = build_summary(dqn_data, az_data)
    write_summary(summary_rows)
    make_dqn_training_curves(dqn_data)
    make_alphazero_training_curves(az_data)
    make_logged_win_rate_comparison(summary_rows)
    make_model_training_summary(summary_rows, dqn_data, az_data)
    print(f"Wrote figures to {FIGURE_DIR}")
    print(f"Wrote summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
