"""Training-loop tests, plus a slow check that learning actually happens."""

from __future__ import annotations

import numpy as np
import pytest

from resourceful_rover import (
    MarsColonyEnv,
    QLearningAgent,
    TrainConfig,
    evaluate,
    moving_average,
    run_episode,
    train_all_runs,
    train_single_run,
)


# ----------------------------------------------------------------------
# Episode loop
# ----------------------------------------------------------------------
def test_run_episode_reports_consistent_stats():
    env, agent = MarsColonyEnv(seed=0), QLearningAgent(seed=0)
    stats = run_episode(env, agent)
    assert 1 <= stats.steps <= env.config.max_steps
    assert stats.ice_delivered >= 0
    assert stats.obstacle_hits >= 0
    assert isinstance(stats.terminated, bool)


def test_an_episode_ends_by_dry_out_or_at_the_step_cap():
    env, agent = MarsColonyEnv(seed=1), QLearningAgent(seed=1)
    for _ in range(30):
        stats = run_episode(env, agent)
        assert stats.terminated or stats.steps == env.config.max_steps


def test_learning_changes_the_q_table():
    env, agent = MarsColonyEnv(seed=0), QLearningAgent(seed=0)
    run_episode(env, agent, learn=True)
    assert np.any(agent.q_table != 0.0)


def test_evaluation_leaves_the_q_table_untouched():
    env, agent = MarsColonyEnv(seed=0), QLearningAgent(seed=0)
    agent.q_table[:] = np.arange(600).reshape(10, 10, 6)
    before = agent.q_table.copy()
    run_episode(env, agent, learn=False)
    assert np.array_equal(agent.q_table, before)


# ----------------------------------------------------------------------
# Training driver
# ----------------------------------------------------------------------
def test_train_single_run_returns_one_reward_per_episode():
    rewards, agent = train_single_run(seed=0, episodes=50)
    assert rewards.shape == (50,)
    assert isinstance(agent, QLearningAgent)


def test_training_decays_epsilon_once_per_episode():
    _, agent = train_single_run(seed=0, episodes=100)
    assert agent.epsilon == pytest.approx(0.4 * 0.9995**100)


def test_train_all_runs_shapes_the_matrix_as_runs_by_episodes():
    config = TrainConfig(episodes=20, n_runs=3)
    rewards, agents = train_all_runs(train_config=config, verbose=False)
    assert rewards.shape == (3, 20)
    assert len(agents) == 3


def test_independent_runs_differ():
    config = TrainConfig(episodes=30, n_runs=2)
    rewards, _ = train_all_runs(train_config=config, verbose=False)
    assert not np.array_equal(rewards[0], rewards[1])


def test_training_is_reproducible_from_a_seed():
    a, _ = train_single_run(seed=5, episodes=40)
    b, _ = train_single_run(seed=5, episodes=40)
    assert np.array_equal(a, b)


def test_evaluate_reports_every_metric():
    _, agent = train_single_run(seed=0, episodes=100)
    metrics = evaluate(agent, episodes=10)
    assert set(metrics) == {
        "mean_reward",
        "std_reward",
        "mean_steps",
        "mean_ice_delivered",
        "mean_obstacle_hits",
        "dry_out_rate",
    }
    assert 0.0 <= metrics["dry_out_rate"] <= 1.0


# ----------------------------------------------------------------------
# Moving average
# ----------------------------------------------------------------------
def test_moving_average_shortens_the_series_by_window_minus_one():
    smoothed = moving_average(np.arange(10, dtype=float), window=3)
    assert smoothed.shape == (8,)
    assert smoothed[0] == pytest.approx(1.0)  # mean of 0, 1, 2


def test_moving_average_works_row_wise():
    values = np.array([[1.0] * 5, [3.0] * 5])
    smoothed = moving_average(values, window=2)
    assert smoothed.shape == (2, 4)
    assert np.allclose(smoothed[0], 1.0)
    assert np.allclose(smoothed[1], 3.0)


def test_window_of_one_is_a_no_op():
    values = np.arange(5, dtype=float)
    assert np.array_equal(moving_average(values, window=1), values)


def test_moving_average_rejects_a_window_longer_than_the_series():
    with pytest.raises(ValueError):
        moving_average(np.arange(5, dtype=float), window=100)


# ----------------------------------------------------------------------
# The paper's headline result
# ----------------------------------------------------------------------
@pytest.mark.slow
def test_agent_improves_from_its_trough_to_its_plateau():
    """Reproduce the shape of Figure 1 on 3 seeds instead of 10.

    The paper's curve first *drops* to about -125 as the agent starts paying
    real movement costs, and only climbs "particularly between episodes 1500
    and 4500". Measuring improvement before ~2500 episodes therefore reads as
    a regression; the trough is the honest baseline to compare against.
    """
    config = TrainConfig(episodes=5000, n_runs=3)
    rewards, _ = train_all_runs(train_config=config, verbose=False)
    trough = rewards[:, 1500:2500].mean()
    plateau = rewards[:, -500:].mean()
    assert plateau > trough + 5.0, (
        f"no learning: trough={trough:.1f}, plateau={plateau:.1f}"
    )


@pytest.mark.slow
def test_final_performance_stays_negative_as_the_paper_reports():
    """The plateau is the paper's headline limitation, not a bug to fix.

    A position-only state cannot see the water level or the carried ice, so the
    policy never fully outruns movement cost and the -100 dry-out penalty.
    """
    config = TrainConfig(episodes=5000, n_runs=3)
    rewards, _ = train_all_runs(train_config=config, verbose=False)
    plateau = rewards[:, -500:].mean()
    assert -130 < plateau < 0, f"plateau={plateau:.1f} outside the reported regime"


@pytest.mark.slow
def test_rewards_stay_inside_the_range_the_reward_table_allows():
    config = TrainConfig(episodes=300, n_runs=2)
    rewards, _ = train_all_runs(train_config=config, verbose=False)
    # Floor: 150 steps of obstacle bumps plus the dry-out penalty.
    assert rewards.min() >= -(150 * 5) - 100
    assert rewards.max() <= 150 * 10 * 5
