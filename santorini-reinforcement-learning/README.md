# Santorini Reinforcement Learning

A self-play reinforcement learning project comparing CNN and residual policy-value networks for the board game Santorini with Monte Carlo Tree Search (MCTS).

## Overview

The notebook implements a 5×5 Santorini environment without God Powers, legal move generation, neural-network-guided search, self-play training, and evaluation against random, greedy, and lower-budget MCTS opponents. CNN and residual networks are compared using training curves and checkpoint evaluations.

## Pipeline

```text
Santorini board state → Policy/value network → MCTS → Self-play games
                               ↑                         │
                               └──── Replay + training ──┘
```

## Experiments

- Four-channel board encoding with worker positions, board heights, and player turn.
- Training configuration: 120 iterations, 10 self-play games per iteration, and a replay buffer of up to 5,000 examples.
- Analysis of loss, policy entropy, KL divergence, value accuracy, win rate, and game length.
- Saved notebook outputs and an HTML export document the original experiment; results have not been rerun as part of repository organization.

## Tech Stack

| Component | Details |
|---|---|
| Learning | PyTorch, CNN and residual policy-value networks |
| Search | Monte Carlo Tree Search and self-play |
| Analysis | NumPy, pandas, Matplotlib, Seaborn |
| Workflow | Jupyter Notebook, exported HTML report |

## Running the Notebook

From this project directory:

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

For a quick review, open `project.html` in a browser or inspect the notebook's saved outputs. The HTML file is the original export; its code examples predate the `artifacts/` path cleanup.

Run the notebook with this directory as its working directory. The setup currently selects CPU. Review the training settings before executing the training cell: it starts a full self-play run and writes checkpoints and statistics to `artifacts/`.

The included `.npz` files allow inspection of recorded training statistics. Model weights remain available locally but are excluded from Git by the repository's `*.pth` rule. The original bundle is missing `netCNN_iter30.pth`, which some evaluation cells reference; regenerate it through training before running those comparisons. The training cell selects `NetCNN`; reproducing the residual-network experiment requires selecting `NetRes8` and using distinct checkpoint/statistics filenames. This is an experimental notebook, not an automated end-to-end runner.

## Files

| File | Description |
|---|---|
| `project.ipynb` | Environment, models, MCTS, training, and evaluation |
| `project.html` | Original self-contained HTML export with results |
| `artifacts/training_stats_cnn.npz` | Recorded CNN training statistics |
| `artifacts/training_stats.npz` | Recorded residual-network training statistics |
| `artifacts/*.pth` | Local model checkpoints, excluded from Git |
| `requirements.txt` | Notebook dependencies, without verified version pins |

---

> **Course project** — DSAN 6500, Georgetown University.
