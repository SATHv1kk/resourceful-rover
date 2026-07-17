"""Agent tests: Q-table shape, the update rule, and epsilon decay."""

from __future__ import annotations

import numpy as np
import pytest

from resourceful_rover import AgentConfig, QLearningAgent, RoverState


@pytest.fixture
def agent():
    return QLearningAgent(seed=0)


# ----------------------------------------------------------------------
# Section II-C: table and state projection
# ----------------------------------------------------------------------
def test_q_table_is_10x10x6(agent):
    assert agent.q_table.shape == (10, 10, 6)


def test_q_table_starts_at_zero(agent):
    assert np.all(agent.q_table == 0.0)


def test_simplified_state_keeps_position_and_drops_the_rest():
    state = RoverState(row=3, col=7, water_level=25, ice_held=4)
    assert QLearningAgent.simplified_state(state) == (3, 7)


def test_water_and_ice_do_not_change_the_action(agent):
    """The paper's core limitation: identical positions are indistinguishable."""
    agent.epsilon = 0.0
    agent.q_table[2, 2] = [0, 0, 0, 0, 0, 9.0]
    thirsty = RoverState(2, 2, water_level=1, ice_held=0)
    flush = RoverState(2, 2, water_level=30, ice_held=5)
    assert agent.greedy_action(thirsty) == agent.greedy_action(flush) == 5


# ----------------------------------------------------------------------
# Section II-C: the update rule
# ----------------------------------------------------------------------
def test_update_matches_the_q_learning_formula(agent):
    state = RoverState(1, 1, 30, 0)
    next_state = RoverState(1, 2, 29, 0)
    agent.q_table[1, 1, 3] = 2.0
    agent.q_table[1, 2] = [5.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    agent.update(state, 3, reward=-1.0, next_state=next_state, terminated=False)

    # Q <- 2.0 + 0.1 * (-1.0 + 0.9 * 5.0 - 2.0) = 2.0 + 0.1 * 1.5 = 2.15
    assert agent.q_table[1, 1, 3] == pytest.approx(2.15)


def test_terminal_update_drops_the_bootstrap(agent):
    state = RoverState(1, 1, 1, 0)
    next_state = RoverState(1, 2, 0, 0)
    agent.q_table[1, 1, 3] = 2.0
    agent.q_table[1, 2] = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]

    agent.update(state, 3, reward=-101.0, next_state=next_state, terminated=True)

    # Q <- 2.0 + 0.1 * (-101.0 + 0 - 2.0) = 2.0 - 10.3 = -8.3
    assert agent.q_table[1, 1, 3] == pytest.approx(-8.3)


def test_update_touches_only_the_chosen_action(agent):
    state = RoverState(4, 4, 30, 0)
    agent.update(state, 2, -1.0, RoverState(4, 3, 29, 0), False)
    touched = agent.q_table[4, 4]
    assert touched[2] != 0.0
    assert np.all(np.delete(touched, 2) == 0.0)


# ----------------------------------------------------------------------
# Section II-E: exploration
# ----------------------------------------------------------------------
def test_epsilon_starts_at_0_4(agent):
    assert agent.epsilon == pytest.approx(0.4)


def test_epsilon_decays_by_0_9995_per_episode(agent):
    agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.4 * 0.9995)


def test_epsilon_floors_at_0_01(agent):
    for _ in range(50_000):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.01)


def test_epsilon_reaches_roughly_0_033_after_the_5000_training_episodes(agent):
    """0.4 * 0.9995^5000 ~= 0.0328, so the floor is never actually reached."""
    for _ in range(5000):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.4 * 0.9995**5000, rel=1e-6)
    assert agent.epsilon > 0.01


def test_greedy_selection_picks_the_best_action(agent):
    agent.epsilon = 0.0
    agent.q_table[0, 0] = [1.0, 7.0, 2.0, 0.0, 0.0, 0.0]
    assert agent.select_action(RoverState(0, 0, 30, 0)) == 1


def test_ties_are_broken_randomly_not_by_index():
    """An all-zero table must not collapse to always-NORTH."""
    agent = QLearningAgent(seed=1)
    agent.epsilon = 0.0
    state = RoverState(0, 0, 30, 0)
    chosen = {agent.select_action(state) for _ in range(200)}
    assert len(chosen) == 6


def test_epsilon_one_is_pure_exploration(agent):
    agent.epsilon = 1.0
    agent.q_table[0, 0] = [0.0, 0.0, 0.0, 0.0, 0.0, 100.0]
    state = RoverState(0, 0, 30, 0)
    chosen = [agent.select_action(state) for _ in range(300)]
    assert len(set(chosen)) == 6
    assert chosen.count(5) < 100  # nowhere near always-greedy


def test_same_seed_gives_the_same_action_sequence():
    a, b = QLearningAgent(seed=3), QLearningAgent(seed=3)
    state = RoverState(0, 0, 30, 0)
    assert [a.select_action(state) for _ in range(50)] == [
        b.select_action(state) for _ in range(50)
    ]


# ----------------------------------------------------------------------
# Persistence and config
# ----------------------------------------------------------------------
def test_save_then_load_round_trips(agent, tmp_path):
    agent.q_table[3, 3, 2] = 12.5
    agent.decay_epsilon()
    path = tmp_path / "q.npz"
    agent.save(path)

    restored = QLearningAgent.load(path)
    assert np.array_equal(restored.q_table, agent.q_table)
    assert restored.epsilon == pytest.approx(agent.epsilon)


def test_agent_uses_the_paper_hyperparameters(agent):
    assert agent.config.learning_rate == 0.1
    assert agent.config.discount_factor == 0.9
    assert agent.config.epsilon_start == 0.4
    assert agent.config.epsilon_min == 0.01
    assert agent.config.epsilon_decay == 0.9995


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"learning_rate": 1.5},
        {"discount_factor": -0.1},
        {"epsilon_start": 0.005, "epsilon_min": 0.01},
        {"epsilon_decay": 0.0},
    ],
)
def test_agent_config_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        AgentConfig(**kwargs)
