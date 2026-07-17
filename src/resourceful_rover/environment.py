"""The Mars colony grid world (paper, Section II-A, II-B, II-D).

The environment follows the Gymnasium-style ``reset``/``step`` convention but
has no Gymnasium dependency: ``step`` returns
``(state, reward, terminated, truncated, info)``.

Terminated vs truncated matters for the learning update. ``terminated`` means
the colony ran dry (water <= 0), a true absorbing state with no future value.
``truncated`` means the 150-step cap was reached while the episode was still
viable, so its future value should still be bootstrapped. See
``agent.QLearningAgent.update``.
"""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import numpy as np

from .config import EnvConfig


class CellType(IntEnum):
    """Grid cell encoding (paper, Section II-A)."""

    EMPTY = 0
    ICE = 1
    OBSTACLE = 2
    BASE = 3


class Action(IntEnum):
    """The six discrete actions (paper, Section II-B)."""

    NORTH = 0
    SOUTH = 1
    WEST = 2
    EAST = 3
    HARVEST = 4
    RETURN_TO_BASE = 5


N_ACTIONS = len(Action)

# Row/column deltas. North decreases the row index, so row 0 is the top edge.
_MOVES: dict[int, tuple[int, int]] = {
    Action.NORTH: (-1, 0),
    Action.SOUTH: (1, 0),
    Action.WEST: (0, -1),
    Action.EAST: (0, 1),
}


class RoverState(NamedTuple):
    """The full state S_t (paper, Appendix A).

    The Q-learning agent of the paper indexes its table with ``(row, col)``
    only; ``water_level`` and ``ice_held`` are observable but deliberately
    unused, which is the limitation the paper sets out to demonstrate.
    """

    row: int
    col: int
    water_level: int
    ice_held: int


class MarsColonyEnv:
    """Randomized 10x10 Martian grid world.

    A fresh layout is drawn on every ``reset``, per Section II-A: "Randomized
    placement ensures new exploration challenges each episode."
    """

    def __init__(self, config: EnvConfig | None = None, seed: int | None = None):
        self.config = config or EnvConfig()
        self._rng = np.random.default_rng(seed)
        size = self.config.grid_size
        self.grid = np.zeros((size, size), dtype=np.int8)
        self.row = self.config.start_row
        self.col = self.config.start_col
        self.water_level = self.config.initial_water
        self.ice_held = 0
        self.steps = 0
        self._done = True

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> RoverState:
        """Draw a new layout and return the initial state."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        cfg = self.config
        self.grid = np.zeros((cfg.grid_size, cfg.grid_size), dtype=np.int8)

        # Place features on unique cells. The rover's start cell is excluded so
        # that the rover can never begin inside an obstacle; the paper does not
        # state this explicitly but every other reading produces an
        # inconsistent start state.
        start = self._to_index(cfg.start_row, cfg.start_col)
        candidates = np.array([i for i in range(cfg.grid_size**2) if i != start])
        n_features = cfg.n_bases + cfg.n_ice + cfg.n_obstacles
        chosen = self._rng.choice(candidates, size=n_features, replace=False)

        offset = 0
        for cell_type, count in (
            (CellType.BASE, cfg.n_bases),
            (CellType.ICE, cfg.n_ice),
            (CellType.OBSTACLE, cfg.n_obstacles),
        ):
            for flat in chosen[offset : offset + count]:
                r, c = self._from_index(int(flat))
                self.grid[r, c] = cell_type
            offset += count

        self.row = cfg.start_row
        self.col = cfg.start_col
        self.water_level = cfg.initial_water
        self.ice_held = 0
        self.steps = 0
        self._done = False
        return self.state

    def step(self, action: int) -> tuple[RoverState, int, bool, bool, dict]:
        """Apply one action and advance the simulation by a single time step."""
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        action = Action(action)

        cfg = self.config
        reward = 0
        hit_obstacle = False
        delivered = 0
        # "unless the rover performed Action 5 while at the base in the current
        # step" (Section II-B) -- being at the base is what matters, not
        # whether ice was actually delivered.
        acted_at_base = (
            action is Action.RETURN_TO_BASE
            and self.grid[self.row, self.col] == CellType.BASE
        )

        if action in _MOVES:
            dr, dc = _MOVES[action]
            new_row, new_col = self.row + dr, self.col + dc
            if not self._in_bounds(new_row, new_col):
                # Blocked by a boundary: the rover stays put and pays only the
                # movement cost.
                reward = cfg.reward_move
            elif self.grid[new_row, new_col] == CellType.OBSTACLE:
                reward = cfg.reward_obstacle
                hit_obstacle = True
            else:
                self.row, self.col = new_row, new_col
                reward = cfg.reward_move

        elif action is Action.HARVEST:
            if (
                self.grid[self.row, self.col] == CellType.ICE
                and self.ice_held < cfg.rover_capacity
            ):
                self.ice_held += 1
            # Harvesting always scores 0 ("Other" row of the reward table).

        elif action is Action.RETURN_TO_BASE:
            if acted_at_base:
                if self.ice_held > 0:
                    delivered = self.ice_held
                    reward = cfg.reward_per_ice_unit * delivered
                    self.water_level += delivered
                    self.ice_held = 0
                else:
                    reward = cfg.reward_return_empty
            # An invalid return (away from base) scores 0.

        if not acted_at_base:
            self.water_level -= 1

        self.steps += 1
        terminated = self.water_level <= 0
        if terminated:
            reward += cfg.reward_water_depleted
        truncated = (not terminated) and self.steps >= cfg.max_steps
        self._done = terminated or truncated

        info = {
            "hit_obstacle": hit_obstacle,
            "delivered": delivered,
            "steps": self.steps,
        }
        return self.state, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def state(self) -> RoverState:
        """The full state S_t = (row, col, water_level, ice_held)."""
        return RoverState(self.row, self.col, self.water_level, self.ice_held)

    def _in_bounds(self, row: int, col: int) -> bool:
        n = self.config.grid_size
        return 0 <= row < n and 0 <= col < n

    def _to_index(self, row: int, col: int) -> int:
        return row * self.config.grid_size + col

    def _from_index(self, flat: int) -> tuple[int, int]:
        return divmod(flat, self.config.grid_size)

    def render(self) -> str:
        """Return an ASCII picture of the grid for demos and debugging."""
        symbols = {
            CellType.EMPTY: ".",
            CellType.ICE: "*",
            CellType.OBSTACLE: "#",
            CellType.BASE: "B",
        }
        lines = []
        for r in range(self.config.grid_size):
            row_chars = []
            for c in range(self.config.grid_size):
                if (r, c) == (self.row, self.col):
                    row_chars.append("R")
                else:
                    row_chars.append(symbols[CellType(int(self.grid[r, c]))])
            lines.append(" ".join(row_chars))
        header = (
            f"step={self.steps:3d}  water={self.water_level:3d}  "
            f"ice_held={self.ice_held}/{self.config.rover_capacity}"
        )
        legend = "R=rover  B=base  *=ice  #=obstacle  .=empty"
        return f"{header}\n" + "\n".join(lines) + f"\n{legend}"
