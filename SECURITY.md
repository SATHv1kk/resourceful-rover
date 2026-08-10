# Security Policy

## Scope

This is a research/educational reinforcement-learning repository — a grid-world simulation and a
tabular Q-learning agent. There is no network service, no user data, and no real-world actuation
behind it. It is **not production software** and carries no security guarantees, mostly because
there's no meaningful attack surface to guarantee anything about.

## Known characteristics

| | Characteristic |
|---|---|
| 📦 | **Runtime dependency is just NumPy.** Matplotlib is only needed for figures. The dependency surface is intentionally small. |
| 🎲 | **No externally-supplied untrusted input.** The CLI (`rover train\|evaluate\|demo`) takes local file paths and numeric hyperparameters — there's no network-facing or otherwise adversarial input path. |

## Reporting a vulnerability

If you find a genuine security issue in this code (e.g. in dependency handling or the CLI's file
I/O), please open an issue describing it. This is an academic repository with a single
maintainer — there's no formal disclosure SLA, but I'll look at it.

## Supported versions

There are no tagged releases; only the current state of the default branch is maintained.

This code is provided for **research and educational purposes**, without warranty, under the
[MIT License](LICENSE).
