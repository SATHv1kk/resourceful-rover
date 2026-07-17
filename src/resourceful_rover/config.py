"""Hyperparameters and environment constants for The Resourceful Rover.

Every default in this module is taken directly from the paper
(Methodology section II and Appendix B). Changing a default here changes
the experiment, so treat these values as the reference configuration.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    """Environment settings (paper, Section II-A and II-B)."""

    grid_size: int = 10
    n_ice: int = 8
    n_obstacles: int = 5
    n_bases: int = 1
    initial_water: int = 30
    rover_capacity: int = 5
    max_steps: int = 150
    start_row: int = 0
    start_col: int = 0

    # Reward table (paper, Section II-D).
    reward_per_ice_unit: int = 10
    reward_return_empty: int = 2
    reward_move: int = -1
    reward_obstacle: int = -5
    reward_water_depleted: int = -100

    def __post_init__(self) -> None:
        cells = self.grid_size * self.grid_size
        # The rover's start cell is reserved, hence the +1.
        needed = self.n_ice + self.n_obstacles + self.n_bases + 1
        if needed > cells:
            raise ValueError(
                f"cannot place {needed} unique cells on a "
                f"{self.grid_size}x{self.grid_size} grid"
            )
        if self.rover_capacity < 1:
            raise ValueError("rover_capacity must be at least 1")
        if self.initial_water < 1:
            raise ValueError("initial_water must be at least 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")


@dataclass(frozen=True)
class AgentConfig:
    """Tabular Q-learning settings (paper, Section II-C and Appendix B)."""

    learning_rate: float = 0.1  # alpha
    discount_factor: float = 0.9  # gamma
    epsilon_start: float = 0.4
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.9995  # multiplicative, applied once per episode

    def __post_init__(self) -> None:
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= self.discount_factor <= 1:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0 <= self.epsilon_min <= self.epsilon_start <= 1:
            raise ValueError("require 0 <= epsilon_min <= epsilon_start <= 1")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")


@dataclass(frozen=True)
class TrainConfig:
    """Training protocol (paper, Section II-F and Appendix B)."""

    episodes: int = 5000
    n_runs: int = 10
    base_seed: int = 0
    moving_average_window: int = 100

    def __post_init__(self) -> None:
        if self.episodes < 1:
            raise ValueError("episodes must be at least 1")
        if self.n_runs < 1:
            raise ValueError("n_runs must be at least 1")
        if self.moving_average_window < 1:
            raise ValueError("moving_average_window must be at least 1")
