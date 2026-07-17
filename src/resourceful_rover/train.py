"""Training and evaluation loops (paper, Section II-F)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .agent import QLearningAgent
from .config import AgentConfig, EnvConfig, TrainConfig
from .environment import MarsColonyEnv, RoverState


@dataclass
class EpisodeStats:
    """What happened during a single episode."""

    total_reward: float
    steps: int
    ice_delivered: int
    obstacle_hits: int
    terminated: bool  # True if the colony ran dry


def run_episode(
    env: MarsColonyEnv, agent: QLearningAgent, learn: bool = True
) -> EpisodeStats:
    """Play one episode, optionally updating the Q-table."""
    state: RoverState = env.reset()
    total_reward = 0.0
    ice_delivered = 0
    obstacle_hits = 0

    while True:
        action = agent.select_action(state) if learn else agent.greedy_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        if learn:
            agent.update(state, action, reward, next_state, terminated)

        total_reward += reward
        ice_delivered += info["delivered"]
        obstacle_hits += int(info["hit_obstacle"])
        state = next_state

        if terminated or truncated:
            return EpisodeStats(
                total_reward=total_reward,
                steps=info["steps"],
                ice_delivered=ice_delivered,
                obstacle_hits=obstacle_hits,
                terminated=terminated,
            )


def train_single_run(
    seed: int,
    env_config: EnvConfig | None = None,
    agent_config: AgentConfig | None = None,
    episodes: int = 5000,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, QLearningAgent]:
    """Train one agent for ``episodes`` episodes.

    Returns the per-episode total rewards and the trained agent. The env and
    the agent get distinct seeds derived from ``seed`` so that layout sampling
    and action sampling do not share a stream.
    """
    env = MarsColonyEnv(config=env_config, seed=seed)
    agent = QLearningAgent(
        config=agent_config,
        grid_size=env.config.grid_size,
        seed=seed + 10_000,
    )

    rewards = np.zeros(episodes, dtype=np.float64)
    for episode in range(episodes):
        rewards[episode] = run_episode(env, agent, learn=True).total_reward
        agent.decay_epsilon()
        if progress is not None and (episode + 1) % 500 == 0:
            progress(episode + 1, episodes)
    return rewards, agent


def train_all_runs(
    env_config: EnvConfig | None = None,
    agent_config: AgentConfig | None = None,
    train_config: TrainConfig | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, list[QLearningAgent]]:
    """Run the full experiment: ``n_runs`` independent seeds.

    Returns a ``(n_runs, episodes)`` reward matrix and the trained agents.
    """
    train_config = train_config or TrainConfig()
    all_rewards = np.zeros((train_config.n_runs, train_config.episodes))
    agents: list[QLearningAgent] = []

    for run in range(train_config.n_runs):
        seed = train_config.base_seed + run
        if verbose:
            print(f"Run {run + 1}/{train_config.n_runs} (seed={seed}) ...", flush=True)
        rewards, agent = train_single_run(
            seed=seed,
            env_config=env_config,
            agent_config=agent_config,
            episodes=train_config.episodes,
        )
        all_rewards[run] = rewards
        agents.append(agent)
        if verbose:
            tail = rewards[-100:].mean()
            print(f"  final 100-episode mean reward: {tail:.1f}", flush=True)

    return all_rewards, agents


def evaluate(
    agent: QLearningAgent,
    episodes: int = 100,
    env_config: EnvConfig | None = None,
    seed: int = 12345,
) -> dict[str, float]:
    """Measure a trained agent's greedy policy on fresh layouts."""
    env = MarsColonyEnv(config=env_config, seed=seed)
    stats = [run_episode(env, agent, learn=False) for _ in range(episodes)]
    return {
        "mean_reward": float(np.mean([s.total_reward for s in stats])),
        "std_reward": float(np.std([s.total_reward for s in stats])),
        "mean_steps": float(np.mean([s.steps for s in stats])),
        "mean_ice_delivered": float(np.mean([s.ice_delivered for s in stats])),
        "mean_obstacle_hits": float(np.mean([s.obstacle_hits for s in stats])),
        "dry_out_rate": float(np.mean([s.terminated for s in stats])),
    }


def moving_average(values: np.ndarray, window: int = 100) -> np.ndarray:
    """Trailing moving average along the last axis (paper, Section III)."""
    if window <= 1:
        return np.asarray(values, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] < window:
        raise ValueError(
            f"need at least {window} points for a {window}-wide moving average, "
            f"got {values.shape[-1]}"
        )
    kernel = np.ones(window) / window
    return np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"), -1, values
    )
