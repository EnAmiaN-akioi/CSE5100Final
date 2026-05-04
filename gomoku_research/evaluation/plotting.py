from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt


def load_csv(path: str | Path) -> List[dict]:
    with Path(path).open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def to_float(rows: List[dict], key: str) -> List[float]:
    vals = []
    for row in rows:
        v = row.get(key, '')
        if v != '':
            vals.append(float(v))
    return vals


def make_training_plots(metrics_csv: str | Path, out_dir: str | Path, x_key: str) -> None:
    rows = load_csv(metrics_csv)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xs = to_float(rows, x_key)
    for key in rows[0].keys():
        if key == x_key:
            continue
        try:
            ys = to_float(rows, key)
        except ValueError:
            continue
        if len(ys) != len(xs) or not ys:
            continue
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys)
        plt.xlabel(x_key)
        plt.ylabel(key)
        plt.title(f'{key} vs {x_key}')
        plt.tight_layout()
        plt.savefig(out_dir / f'{key}.png', dpi=160)
        plt.close()
