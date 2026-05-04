# Gomoku DQN Research Codebase

This repository is a single-machine, reproducible research scaffold for training and evaluating DQN agents on **6x6 Gomoku**.

The game uses:

- a **6x6** board,
- standard alternating play,
- **5 in a row, column, or diagonal** as the win condition,
- legal move masking over 36 actions,
- fixed official seed **42**.

## What is included

- shared `GomokuEnv`
- DQN training pipeline
- one standard DQN config
- one stronger DQN config
- two-job experiment matrix for the official runs
- standardized evaluation harness
- plotting and markdown report helpers
- local human-vs-DQN play mode with **Gradio**
- smoke tests for fast verification

## Repository layout

```text
configs/
  dqn/
  eval/
  experiments/
  play/
gomoku_research/
  env/
  agents/
  training/
  evaluation/
  play/
  utils/
scripts/
tests/
artifacts/
```

## Install

```bash
conda create -y -n gomoku310 python=3.10
conda activate gomoku310
pip install -r requirements.txt
python -m pip install --upgrade pip setuptools wheel
pip install -e .
```

If `conda` is not installed yet, install Miniconda first:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
```

## Main entrypoints

### Dry run

Creates a timestamped run directory and writes metadata.

```bash
python scripts/dry_run.py --config configs/dqn/smoke.yaml --artifacts-root artifacts
```

### Train DQN

Standard DQN run, seed 42:

```bash
python scripts/train.py --config configs/dqn/base.yaml --artifacts-root artifacts
```

Stronger DQN run, seed 42:

```bash
python scripts/train.py --config configs/dqn/strong.yaml --artifacts-root artifacts
```

### Run the official matrix

Runs the standard DQN and strong DQN jobs sequentially, both with seed 42.

```bash
python scripts/run_matrix.py --config configs/experiments/dqn_seed42_matrix.yaml --artifacts-root artifacts
```

### Evaluate two agents

```bash
python scripts/eval.py \
  --black random \
  --white heuristic \
  --games 16 \
  --output-dir artifacts/evals/random_vs_heuristic
```

```bash
python scripts/eval.py \
  --black dqn:artifacts/dqn_run/checkpoints/dqn_final.pt \
  --white heuristic \
  --games 200 \
  --output-dir artifacts/evals/dqn_vs_heuristic
```

Supported agent specs:

- `random`
- `heuristic`
- `dqn:/path/to/checkpoint.pt`

### Plot training curves

```bash
python scripts/plot.py \
  --metrics-csv artifacts/your_dqn_run/train_metrics.csv \
  --output-dir artifacts/your_dqn_run/plots \
  --x-key step
```

### Generate a markdown report bundle

```bash
python scripts/report.py \
  --run-dirs artifacts/dqn_run artifacts/dqn_strong_run \
  --output-path artifacts/final_report.md
```

### Local play mode

```bash
python scripts/play.py --artifacts-root artifacts
```

Then open the local Gradio URL in your browser.

## What `scripts/run_matrix.py` does

```bash
python scripts/run_matrix.py --config configs/experiments/dqn_seed42_matrix.yaml
```

This command:

1. loads the matrix YAML,
2. creates a top-level matrix artifact directory,
3. runs each job sequentially,
4. stores each job in its own timestamped subdirectory,
5. writes cumulative machine-readable summaries to:
   - `matrix_summary.csv`
   - `matrix_summary.json`

## Official experiment design

The repository now conducts exactly two DQN training runs:

- `dqn_seed42`: standard DQN using `configs/dqn/base.yaml`
- `dqn_strong_seed42`: stronger DQN using `configs/dqn/strong.yaml`

Both runs use:

- board size `6`
- win length `5`
- seed `42`
- self-play DQN training

## Reproducibility guarantees

Each run saves:

- resolved config
- seed
- timestamp
- git hash when available
- hardware info when available
- metrics CSV/JSON
- summary JSON
- checkpoints

## Minimum verification checklist

```bash
pytest -q
```

Then run:

```bash
python scripts/train.py --config configs/dqn/smoke.yaml --artifacts-root artifacts
```

## Current design choices

- board size fixed to **6x6**
- win condition fixed to **5 in a row, column, or diagonal**
- official training seed fixed to **42**
- DQN-only research workflow
- no distributed training
- no transformers
- no large-scale hyperparameter search
- no cloud-only workflow assumptions
