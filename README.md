# The Resourceful Rover

**An RL-Driven Mars Colony Survival Game**

[![CI](https://github.com/SATHv1kk/resourceful-rover/actions/workflows/ci.yml/badge.svg)](https://github.com/SATHv1kk/resourceful-rover/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reference implementation of the tabular Q-learning experiment from *"The Resourceful Rover: An RL-Driven Mars Colony Survival Game"* by **Sathvik Koti** (Robotics and Embedded AI, Maynooth University).

A rover on a randomized 10×10 Martian grid must harvest water ice and deliver it to the colony base while the colony's water supply drains one unit per time step. The agent learns with tabular Q-learning over a **position-only state**, and the experiment's purpose is to show exactly what that simplification costs: the agent learns to navigate and deliver, but its reward plateaus below zero because it cannot see the colony's water level or the ice it is carrying.

![Training progress](figures/training_progress.png)

## Result

Reproduced from the paper's own configuration — 10 independent runs × 5000 episodes, 100-episode moving average:

| Metric | Paper | This implementation |
| --- | --- | --- |
| Trough of the smoothed curve | ~ -125 | **-126.0** (episode 2388) |
| Plateau / peak smoothed reward | ~ -108 | **-106.4** (episode 4803) |
| Smoothed reward near episode 4600 | ~ -108 | **-108.1** |
| Where the curve climbs | eps. 1500–4500 | -125.1 → -108.1 across that span |

The curve's shape matches the paper's Figure 1: an initial dip as the agent starts paying real movement costs, a climb concentrated between episodes 1500 and 4500, and a plateau that stays negative.

## Install

```bash
git clone https://github.com/SATHv1kk/resourceful-rover.git
cd resourceful-rover
pip install -e ".[dev]"
```

Runtime needs only `numpy`; `matplotlib` is used for figures.

## Usage

Reproduce the paper (10 runs × 5000 episodes, roughly two minutes on a laptop CPU):

```bash
python scripts/reproduce_paper.py
```

Or drive it through the CLI:

```bash
rover train --runs 10 --episodes 5000 --out results   # train and plot
rover evaluate --model results/q_table_run0.npz       # greedy evaluation
rover demo --model results/q_table_run0.npz           # watch an episode in ASCII
rover demo                                            # untrained, for comparison
```

As a library:

```python
from resourceful_rover import MarsColonyEnv, QLearningAgent, run_episode

env = MarsColonyEnv(seed=0)
agent = QLearningAgent(seed=0)

for episode in range(5000):
    stats = run_episode(env, agent)
    agent.decay_epsilon()

print(agent.q_table.shape)  # (10, 10, 6)
```

## The environment

A 10×10 grid. Every episode draws a fresh layout of **1 base, 8 ice deposits and 5 obstacles** on unique cells; the rover starts at `(0, 0)` with the colony holding **30** water.

| Cell | Code | Symbol |
| --- | --- | --- |
| Empty | 0 | `.` |
| Ice deposit | 1 | `*` |
| Obstacle | 2 | `#` |
| Base | 3 | `B` |

**Actions:** `0` North, `1` South, `2` West, `3` East, `4` Harvest, `5` Return to Base.

**Rules.** Movement is blocked by boundaries and obstacles. Harvesting adds one ice unit when the rover stands on ice and is below its capacity of 5. Action 5 at the base adds all carried ice to the colony's water and empties the hold. Water falls by 1 each step *unless* the rover performed Action 5 at the base that step. An episode ends when water reaches 0 or at 150 steps.

**Rewards** (paper, Section II-D):

| Event | Reward |
| --- | --- |
| Deliver ice at base (Action 5, ice > 0) | +10 per unit |
| Return to base with no ice (Action 5) | +2 |
| Movement (Actions 0–3) | -1 |
| Hit an obstacle (Actions 0–3) | -5 |
| Colony water ≤ 0 | -100 |
| Anything else | 0 |

## The agent

Tabular Q-learning on a **10 × 10 × 6** table indexed by `s' = (row, col)`:

```
Q(s'_t, A_t) <- Q(s'_t, A_t) + α [ R_{t+1} + γ max_a' Q(s'_{t+1}, a') - Q(s'_t, A_t) ]
```

| Hyperparameter | Value |
| --- | --- |
| Learning rate α | 0.1 |
| Discount factor γ | 0.9 |
| ε (start → min, decay) | 0.4 → 0.01, ×0.9995 per episode |
| Episodes | 5000 |
| Max steps per episode | 150 |
| Independent runs | 10 |

The full state is `(row, col, water_level, ice_held)`, but the agent indexes only on position. That is the paper's deliberate experimental choice, and the reason the reward plateaus: the Q-value of "return to base" gets averaged over carrying 5 ice and carrying none, and the agent can never prioritize delivery when the colony is nearly dry. `tests/test_agent.py::test_water_and_ice_do_not_change_the_action` pins this behaviour down.

## Implementation notes

Where the paper leaves a detail open, this implementation makes the choice explicit rather than silently picking one:

- **The ε floor of 0.01 is never reached.** With ×0.9995 over 5000 episodes, ε lands at 0.4 × 0.9995^5000 ≈ **0.033**. Both the decay rate and the floor are implemented exactly as written; the floor simply does not bind within the paper's training budget.
- **Boundary bumps cost -1, obstacle bumps cost -5.** The reward table prices "Hit Obstacle" separately from "Movement", so a boundary block charges only the movement cost.
- **The rover's start cell is excluded from feature placement.** The paper does not say so, but any other reading lets the rover start inside an obstacle.
- **Action 5 at the base skips depletion even with no ice.** Section II-B suspends depletion when "the rover performed Action 5 while at the base", which does not condition on ice actually changing hands.
- **Terminal transitions drop the bootstrap term.** A dried-out colony has no successor state, so its target is just the reward. Hitting the 150-step cap is truncation, not termination, and still bootstraps.
- **Ties are broken randomly.** The table starts at all zeros; plain `argmax` would make every unvisited cell return North and give the agent a systematic drift unrelated to anything it learned.

## Tests

```bash
pytest                  # everything
pytest -m "not slow"    # 65 fast tests, under a second
pytest -m slow          # training-trajectory checks
```

68 tests cover every rule in the reward table, the dynamics, termination, the update rule, ε decay, reproducibility, and the shape of the learning curve.

## Layout

```
resourceful-rover/
├── src/resourceful_rover/
│   ├── config.py         # every hyperparameter from Appendix B
│   ├── environment.py    # the grid world, dynamics, rewards
│   ├── agent.py          # tabular Q-learning
│   ├── train.py          # episode and training loops, evaluation, smoothing
│   ├── plotting.py       # Figure 1
│   └── cli.py            # rover train | evaluate | demo
├── tests/
├── scripts/reproduce_paper.py
└── figures/
```

## Future work

The paper's own roadmap, in rough order of expected payoff:

- **Function approximation** (DQN or linear) to use the full state without an exponential table.
- **Algorithm comparison** against SARSA / SARSA(λ).
- **Hierarchical RL** decomposing into "find nearest ice" and "return to base".
- **Hyperparameter search** over α, γ and the ε schedule.
- **A richer environment**: variable ice yields, dust storms, an explicit battery model.

## Citation

```bibtex
@misc{koti2025resourcefulrover,
  author = {Koti, Sathvik},
  title  = {The Resourceful Rover: An RL-Driven Mars Colony Survival Game},
  year   = {2025},
  school = {Maynooth University},
  note   = {Robotics and Embedded AI}
}
```

## References

1. R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
2. C. J. C. H. Watkins, *Learning from Delayed Rewards*, Ph.D. dissertation, Univ. of Cambridge, 1989.
3. C. J. C. H. Watkins and P. Dayan, "Q-learning," *Machine Learning*, vol. 8, no. 3–4, pp. 279–292, 1992.
4. R. S. Sutton, D. A. McAllester, S. P. Singh, and Y. Mansour, "Policy gradient methods for reinforcement learning with function approximation," in *NeurIPS*, vol. 12, 2000, pp. 1057–1063.

## License

MIT — see [LICENSE](LICENSE).
