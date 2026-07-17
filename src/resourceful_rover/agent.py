"""Tabular Q-learning agent (paper, Section II-C and II-E)."""

from __future__ import annotations

import numpy as np

from .config import AgentConfig
from .environment import N_ACTIONS, RoverState


class QLearningAgent:
    """Q-learning over a position-only state.

    The Q-table is ``grid_size x grid_size x 6``: the agent indexes it with
    ``s' = (row, col)`` and discards the water level and carried ice from the
    full state. That projection is the paper's central experimental choice, and
    the reward plateau it produces is the result the paper reports.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        grid_size: int = 10,
        seed: int | None = None,
    ):
        self.config = config or AgentConfig()
        self.grid_size = grid_size
        self.q_table = np.zeros((grid_size, grid_size, N_ACTIONS), dtype=np.float64)
        self.epsilon = self.config.epsilon_start
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def simplified_state(state: RoverState) -> tuple[int, int]:
        """Project the full state S_t down to the Q-table index s' = (row, col)."""
        return (state.row, state.col)

    def select_action(self, state: RoverState) -> int:
        """Pick an action with the decaying epsilon-greedy rule."""
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(N_ACTIONS))
        return self.greedy_action(state)

    def greedy_action(self, state: RoverState) -> int:
        """Best known action, breaking ties uniformly at random.

        Random tie-breaking matters: the table starts at all zeros, so
        ``argmax`` alone would make every untouched cell return NORTH and give
        the agent a systematic drift that has nothing to do with what it
        learned.
        """
        values = self.q_table[self.simplified_state(state)]
        best = np.flatnonzero(values == values.max())
        return int(self._rng.choice(best))

    def update(
        self,
        state: RoverState,
        action: int,
        reward: float,
        next_state: RoverState,
        terminated: bool,
    ) -> None:
        """Apply the Q-update from Section II-C.

        Q(s'_t, A_t) <- Q(s'_t, A_t)
                        + alpha * [R_{t+1} + gamma * max_a' Q(s'_{t+1}, a')
                                   - Q(s'_t, A_t)]

        On termination the bootstrap term is dropped, since a dried-out colony
        has no successor from which to collect future reward. Truncation at
        MAX_STEPS still bootstraps: the episode was cut short, not finished.
        """
        s = self.simplified_state(state)
        s_next = self.simplified_state(next_state)
        best_next = 0.0 if terminated else float(self.q_table[s_next].max())
        target = reward + self.config.discount_factor * best_next
        td_error = target - self.q_table[s][action]
        self.q_table[s][action] += self.config.learning_rate * td_error

    def decay_epsilon(self) -> None:
        """Decay epsilon once per episode, clamped at epsilon_min."""
        self.epsilon = max(
            self.config.epsilon_min, self.epsilon * self.config.epsilon_decay
        )

    def save(self, path) -> None:
        """Persist the Q-table and current epsilon."""
        np.savez_compressed(path, q_table=self.q_table, epsilon=self.epsilon)

    @classmethod
    def load(cls, path, config: AgentConfig | None = None) -> QLearningAgent:
        """Restore an agent saved with :meth:`save`."""
        data = np.load(path)
        agent = cls(config=config, grid_size=int(data["q_table"].shape[0]))
        agent.q_table = data["q_table"]
        agent.epsilon = float(data["epsilon"])
        return agent
