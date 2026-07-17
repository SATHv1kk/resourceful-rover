"""Figure 1 reproduction (paper, Section III)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .train import moving_average


def plot_training_progress(
    all_rewards: np.ndarray,
    window: int = 100,
    out_path: str | Path = "figures/training_progress.png",
    title: str = "Q-Learning Training Progress",
    show: bool = False,
):
    """Plot mean reward with a +/-1 std band, as in Figure 1.

    ``all_rewards`` is the ``(n_runs, episodes)`` matrix from
    :func:`~resourceful_rover.train.train_all_runs`. Each run is smoothed with
    a ``window``-episode moving average first, then averaged across runs.
    """
    import matplotlib

    matplotlib.use("Agg" if not show else matplotlib.get_backend())
    import matplotlib.pyplot as plt

    all_rewards = np.atleast_2d(np.asarray(all_rewards, dtype=np.float64))
    smoothed = moving_average(all_rewards, window)
    mean = smoothed.mean(axis=0)
    std = smoothed.std(axis=0)
    episodes = np.arange(window, window + mean.shape[0])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(episodes, mean, color="#c1440e", linewidth=1.8, label="Mean reward")
    ax.fill_between(
        episodes,
        mean - std,
        mean + std,
        color="#c1440e",
        alpha=0.2,
        label="±1 Std Dev",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Total reward (MA={window})")
    ax.set_title(
        f"{title}\n{all_rewards.shape[0]} runs, {all_rewards.shape[1]} episodes, "
        f"simplified state with water depletion"
    )
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path
