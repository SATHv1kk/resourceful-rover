"""The Resourceful Rover: an RL-driven Mars colony survival game.

A reference implementation of the tabular Q-learning experiment described in
"The Resourceful Rover: An RL-Driven Mars Colony Survival Game" by Sathvik Koti
(Robotics and Embedded AI, Maynooth University).
"""

from .agent import QLearningAgent
from .config import AgentConfig, EnvConfig, TrainConfig
from .environment import Action, CellType, MarsColonyEnv, RoverState
from .train import (
    EpisodeStats,
    evaluate,
    moving_average,
    run_episode,
    train_all_runs,
    train_single_run,
)

__version__ = "1.0.0"

__all__ = [
    "Action",
    "AgentConfig",
    "CellType",
    "EnvConfig",
    "EpisodeStats",
    "MarsColonyEnv",
    "QLearningAgent",
    "RoverState",
    "TrainConfig",
    "evaluate",
    "moving_average",
    "run_episode",
    "train_all_runs",
    "train_single_run",
    "__version__",
]
