"""Environment tests: every rule is checked against the paper's Section II."""

from __future__ import annotations

import numpy as np
import pytest

from resourceful_rover import Action, CellType, EnvConfig, MarsColonyEnv


@pytest.fixture
def env():
    return MarsColonyEnv(seed=42)


def _clear_grid(env: MarsColonyEnv) -> None:
    """Wipe the random layout so a test can place exactly what it needs."""
    env.grid[:] = CellType.EMPTY


# ----------------------------------------------------------------------
# Section II-A: environment design
# ----------------------------------------------------------------------
def test_grid_is_10x10(env):
    env.reset()
    assert env.grid.shape == (10, 10)


def test_layout_has_the_specified_feature_counts(env):
    env.reset()
    counts = {t: int((env.grid == t).sum()) for t in CellType}
    assert counts[CellType.BASE] == 1
    assert counts[CellType.ICE] == 8
    assert counts[CellType.OBSTACLE] == 5
    assert counts[CellType.EMPTY] == 100 - 14


def test_features_occupy_unique_cells(env):
    env.reset()
    occupied = int((env.grid != CellType.EMPTY).sum())
    assert occupied == 14


def test_rover_starts_at_origin_on_an_empty_cell(env):
    state = env.reset()
    assert (state.row, state.col) == (0, 0)
    assert env.grid[0, 0] == CellType.EMPTY


def test_episode_starts_with_30_water_and_no_ice(env):
    state = env.reset()
    assert state.water_level == 30
    assert state.ice_held == 0


def test_layout_is_randomized_across_episodes(env):
    layouts = set()
    for _ in range(20):
        env.reset()
        layouts.add(env.grid.tobytes())
    assert len(layouts) > 1


def test_same_seed_reproduces_the_same_layout():
    a, b = MarsColonyEnv(seed=7), MarsColonyEnv(seed=7)
    a.reset()
    b.reset()
    assert np.array_equal(a.grid, b.grid)


# ----------------------------------------------------------------------
# Section II-B: dynamics
# ----------------------------------------------------------------------
def test_each_move_action_shifts_the_rover_one_cell(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 5, 5
    for action, expected in [
        (Action.NORTH, (4, 5)),
        (Action.SOUTH, (6, 5)),
        (Action.WEST, (5, 4)),
        (Action.EAST, (5, 6)),
    ]:
        env.row, env.col = 5, 5
        env._done = False
        state, _, _, _, _ = env.step(action)
        assert (state.row, state.col) == expected


def test_boundary_blocks_movement(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 0, 0
    state, reward, _, _, info = env.step(Action.NORTH)
    assert (state.row, state.col) == (0, 0)
    assert reward == -1  # movement cost only, not the obstacle penalty
    assert info["hit_obstacle"] is False


def test_obstacle_blocks_movement_and_costs_five(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 5, 5
    env.grid[5, 6] = CellType.OBSTACLE
    state, reward, _, _, info = env.step(Action.EAST)
    assert (state.row, state.col) == (5, 5)
    assert reward == -5
    assert info["hit_obstacle"] is True


def test_harvest_on_ice_picks_up_one_unit(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 3, 3
    env.grid[3, 3] = CellType.ICE
    state, reward, _, _, _ = env.step(Action.HARVEST)
    assert state.ice_held == 1
    assert reward == 0


def test_harvest_off_ice_does_nothing(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 3, 3
    state, reward, _, _, _ = env.step(Action.HARVEST)
    assert state.ice_held == 0
    assert reward == 0


def test_harvest_respects_the_capacity_of_five(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 3, 3
    env.grid[3, 3] = CellType.ICE
    for _ in range(8):
        env._done = False
        state, _, _, _, _ = env.step(Action.HARVEST)
    assert state.ice_held == 5


def test_delivering_ice_pays_ten_per_unit_and_refills_the_colony(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 2, 2
    env.grid[2, 2] = CellType.BASE
    env.ice_held = 3
    env.water_level = 20
    state, reward, _, _, info = env.step(Action.RETURN_TO_BASE)
    assert reward == 30
    assert state.ice_held == 0
    assert state.water_level == 23  # +3 delivered, no depletion this step
    assert info["delivered"] == 3


def test_returning_empty_pays_two(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 2, 2
    env.grid[2, 2] = CellType.BASE
    env.ice_held = 0
    state, reward, _, _, _ = env.step(Action.RETURN_TO_BASE)
    assert reward == 2


def test_returning_away_from_base_scores_zero_and_still_depletes(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 2, 2
    env.ice_held = 2
    env.water_level = 20
    state, reward, _, _, _ = env.step(Action.RETURN_TO_BASE)
    assert reward == 0
    assert state.ice_held == 2  # ice is not lost
    assert state.water_level == 19  # an invalid return does not skip depletion


# ----------------------------------------------------------------------
# Section II-B: water depletion
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "action", [Action.NORTH, Action.SOUTH, Action.WEST, Action.EAST, Action.HARVEST]
)
def test_water_drops_by_one_on_every_non_base_action(env, action):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 5, 5
    before = env.water_level
    state, _, _, _, _ = env.step(action)
    assert state.water_level == before - 1


def test_acting_at_the_base_skips_depletion(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 4, 4
    env.grid[4, 4] = CellType.BASE
    env.water_level = 20
    state, _, _, _, _ = env.step(Action.RETURN_TO_BASE)
    # Action 5 at the base, even with no ice, skips the -1 for that step.
    assert state.water_level == 20


# ----------------------------------------------------------------------
# Section II-B: termination
# ----------------------------------------------------------------------
def test_colony_running_dry_terminates_with_a_100_penalty(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 5, 5
    env.water_level = 1
    state, reward, terminated, truncated, _ = env.step(Action.HARVEST)
    assert state.water_level == 0
    assert terminated is True
    assert truncated is False
    assert reward == -100  # 0 for harvest, -100 for the dry colony


def test_dry_out_penalty_stacks_on_the_action_reward(env):
    env.reset()
    _clear_grid(env)
    env.row, env.col = 5, 5
    env.water_level = 1
    _, reward, terminated, _, _ = env.step(Action.EAST)
    assert terminated is True
    assert reward == -101  # -1 movement, -100 dry colony


def test_episode_truncates_at_150_steps(env):
    env.reset()
    _clear_grid(env)
    env.water_level = 10_000  # keep the colony alive long enough to hit the cap
    truncated = False
    for _ in range(EnvConfig.max_steps):
        _, _, terminated, truncated, info = env.step(Action.HARVEST)
    assert info["steps"] == 150
    assert truncated is True
    assert terminated is False


def test_stepping_a_finished_episode_raises(env):
    env.reset()
    _clear_grid(env)
    env.water_level = 1
    env.step(Action.HARVEST)
    with pytest.raises(RuntimeError):
        env.step(Action.HARVEST)


def test_an_idle_episode_lasts_exactly_as_long_as_the_water(env):
    """30 water, 1 lost per step, so the colony dies on step 30."""
    env.reset()
    _clear_grid(env)
    total = 0
    for _ in range(30):
        _, reward, terminated, _, info = env.step(Action.HARVEST)
        total += reward
    assert info["steps"] == 30
    assert terminated is True
    assert total == -100  # harvest scores 0 throughout, then the dry penalty


# ----------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------
def test_render_marks_the_rover_and_every_feature(env):
    env.reset()
    text = env.render()
    assert "R" in text and "B" in text and "*" in text and "#" in text
    assert "water=" in text


def test_config_rejects_an_overfull_grid():
    with pytest.raises(ValueError):
        EnvConfig(grid_size=3, n_ice=8, n_obstacles=5)
