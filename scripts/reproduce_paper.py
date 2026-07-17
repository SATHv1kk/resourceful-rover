#!/usr/bin/env python3
"""Reproduce the paper end to end: 10 runs x 5000 episodes, then Figure 1.

    python scripts/reproduce_paper.py

Takes a couple of minutes on a laptop CPU. Results land in ``results/`` and the
figure in ``figures/training_progress.png``.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from resourceful_rover import TrainConfig, moving_average, train_all_runs
from resourceful_rover.plotting import plot_training_progress

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def main() -> int:
    config = TrainConfig()  # the paper's defaults: 5000 episodes, 10 runs
    print(f"Training {config.n_runs} runs x {config.episodes} episodes ...")
    start = time.time()
    all_rewards, agents = train_all_runs(train_config=config)
    print(f"Done in {time.time() - start:.1f}s")

    RESULTS.mkdir(exist_ok=True)
    np.save(RESULTS / "rewards.npy", all_rewards)
    np.savetxt(RESULTS / "rewards.csv", all_rewards, delimiter=",", fmt="%.2f")
    for i, agent in enumerate(agents):
        agent.save(RESULTS / f"q_table_run{i}.npz")

    path = plot_training_progress(
        all_rewards,
        window=config.moving_average_window,
        out_path=FIGURES / "training_progress.png",
    )

    curve = moving_average(all_rewards, config.moving_average_window).mean(axis=0)
    offset = config.moving_average_window
    print("\n--- Comparison with the paper ---")
    print(f"{'Metric':<34}{'Paper':>10}{'This run':>12}")
    print(f"{'Trough of the smoothed curve':<34}{'~-125':>10}{curve.min():>12.1f}")
    print(f"{'Plateau (best smoothed reward)':<34}{'~-108':>10}{curve.max():>12.1f}")
    print(f"{'Final smoothed reward':<34}{'~-108':>10}{curve[-1]:>12.1f}")
    print(f"\nTrough at episode {int(curve.argmin()) + offset}, "
          f"peak at episode {int(curve.argmax()) + offset}")
    print(f"Figure: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
