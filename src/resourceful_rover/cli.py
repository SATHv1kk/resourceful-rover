"""Command line interface: ``rover train | evaluate | demo``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .agent import QLearningAgent
from .config import TrainConfig
from .environment import Action, MarsColonyEnv
from .train import evaluate, train_all_runs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rover",
        description="The Resourceful Rover: an RL-driven Mars colony survival game.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train agents and reproduce Figure 1")
    train.add_argument("--episodes", type=int, default=TrainConfig.episodes)
    train.add_argument("--runs", type=int, default=TrainConfig.n_runs)
    train.add_argument("--seed", type=int, default=TrainConfig.base_seed)
    train.add_argument("--window", type=int, default=TrainConfig.moving_average_window)
    train.add_argument("--out", type=Path, default=Path("results"))
    train.add_argument("--no-plot", action="store_true", help="skip figure generation")

    ev = sub.add_parser("evaluate", help="evaluate a saved Q-table greedily")
    ev.add_argument("--model", type=Path, required=True)
    ev.add_argument("--episodes", type=int, default=100)
    ev.add_argument("--seed", type=int, default=12345)

    demo = sub.add_parser("demo", help="watch one episode play out in ASCII")
    demo.add_argument("--model", type=Path, default=None)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--max-render-steps", type=int, default=40)

    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    train_config = TrainConfig(
        episodes=args.episodes,
        n_runs=args.runs,
        base_seed=args.seed,
        moving_average_window=args.window,
    )
    all_rewards, agents = train_all_runs(train_config=train_config)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rewards.npy", all_rewards)
    np.savetxt(out / "rewards.csv", all_rewards, delimiter=",", fmt="%.2f")
    for i, agent in enumerate(agents):
        agent.save(out / f"q_table_run{i}.npz")

    first = all_rewards[:, : args.window].mean()
    last = all_rewards[:, -args.window :].mean()
    print(f"\nSaved rewards and {len(agents)} Q-tables to {out.resolve()}")
    print(f"First {args.window} episodes, mean reward: {first:.1f}")
    print(f"Final {args.window} episodes, mean reward: {last:.1f}")

    if not args.no_plot:
        try:
            from .plotting import plot_training_progress

            path = plot_training_progress(
                all_rewards, window=args.window, out_path=out / "training_progress.png"
            )
            print(f"Figure written to {path.resolve()}")
        except ImportError:
            print("matplotlib not installed; skipping the figure.")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    agent = QLearningAgent.load(args.model)
    metrics = evaluate(agent, episodes=args.episodes, seed=args.seed)
    print(f"Greedy evaluation over {args.episodes} fresh layouts:")
    for key, value in metrics.items():
        print(f"  {key:20s} {value:8.2f}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    env = MarsColonyEnv(seed=args.seed)
    if args.model is not None:
        agent = QLearningAgent.load(args.model)
        agent.epsilon = 0.0
        label = f"greedy policy from {args.model}"
    else:
        agent = QLearningAgent(seed=args.seed)
        agent.epsilon = 1.0
        label = "untrained agent (random policy)"

    print(f"Demo: {label}\n")
    state = env.reset()
    print(env.render())
    total = 0.0
    for _ in range(env.config.max_steps):
        action = agent.select_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if env.steps <= args.max_render_steps:
            print(f"\naction={Action(action).name}  reward={reward:+d}")
            print(env.render())
        if terminated or truncated:
            break

    ending = "colony ran dry" if terminated else "reached the step limit"
    print(f"\nEpisode over after {env.steps} steps ({ending}). Total reward: {total:.0f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return {
        "train": _cmd_train,
        "evaluate": _cmd_evaluate,
        "demo": _cmd_demo,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
