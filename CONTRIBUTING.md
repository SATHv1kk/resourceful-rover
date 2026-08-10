# Contributing

Thanks for your interest in this project.

## What this repository is

The reference implementation accompanying my paper *"The Resourceful Rover: An RL-Driven Mars
Colony Survival Game"* (Maynooth University). It reproduces the paper's own reported training
curve and formally pins down the paper's central experimental finding — that indexing the
Q-table on position only causes the reward to plateau — as an executable test, not just a claim.

## Where contributions are most useful

The paper's own roadmap (README "Future work") is the best guide:

1. **Function approximation** (DQN or linear) to use the full `(row, col, water_level, ice_held)`
   state without an exponential table
2. **Algorithm comparison** against SARSA / SARSA(λ)
3. **Hierarchical RL** decomposing into "find nearest ice" and "return to base"
4. **Hyperparameter search** over α, γ, and the ε schedule
5. **A richer environment** — variable ice yields, dust storms, an explicit battery model

## Ground rules

- **Where the paper leaves a detail ambiguous, state your interpretation explicitly** rather than
  silently picking one — see the README's "Implementation notes" for the pattern (five places
  where I did exactly this, each with the reasoning written out).
- **If you change the environment or reward table, update the tests.** The 68 tests pin down
  every reward-table entry, the dynamics, termination/truncation semantics, and the shape of the
  learning curve — a change that doesn't come with a matching test update is very likely to
  silently break the paper reproduction.
- **Reproducibility matters here.** Seeds should stay deterministic; if you add randomness
  anywhere, thread a seed through it.

## Development setup

```bash
git clone https://github.com/SATHv1kk/resourceful-rover.git
cd resourceful-rover
pip install -e ".[dev]"
pytest                  # everything
pytest -m "not slow"    # 65 fast tests, under a second
```

## Pull requests

1. Fork and branch from `main`
2. Keep the change focused — one concern per PR
3. Run `pytest` locally before opening the PR
4. If the change affects the reported numbers, note the before/after in the PR description

## Licensing

This project is licensed under the **MIT License**. By contributing, you agree that your
contributions will be licensed under the same terms.

## Code of Conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
