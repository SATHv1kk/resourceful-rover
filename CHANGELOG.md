# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

There are no tagged releases yet.

## [Unreleased]

Nothing yet.

---

## [1.0.0]

The reference implementation of the paper's tabular Q-learning experiment.

### Added

- `MarsColonyEnv` — a 10×10 randomized-per-episode grid world (1 base, 8 ice deposits, 5
  obstacles), Gymnasium-style `reset()`/`step()` API with explicit `terminated` vs `truncated`
  semantics
- `QLearningAgent` — tabular Q-learning over a position-only state, with random tie-breaking on
  ties and correct bootstrap handling on true termination vs. truncation
- CLI (`rover train|evaluate|demo`) and an ASCII episode visualizer
- `scripts/reproduce_paper.py` — reproduces the paper's 10-run × 5000-episode configuration in
  about two minutes on a laptop CPU
- 68 tests (65 fast, sub-second; 3 slow training-trajectory checks) covering the reward table,
  dynamics, termination/truncation, the Bellman update, epsilon decay, and reproducibility
- `docs`/README "Implementation notes" documenting five places where the paper's write-up left a
  detail ambiguous, with the interpretation chosen and why

### Verified

- Reproduced the paper's reported training curve: trough ≈ −126.0 (episode 2388, paper ~−125),
  plateau ≈ −106.4 (episode 4803, paper ~−108)
