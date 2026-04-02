"""Interactive CLI for exploring the ReasoningEconomicsEnv project."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

from . import __version__
from .baselines import (
    DifficultyOracleBaseline,
    GreedyMaxBaseline,
    LinUCBBaseline,
    UniformBaseline,
)
from .env.config import EnvConfig
from .env.reason_budget_env import ReasonBudgetEnv
from .eval.evaluate import evaluate_agent


REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_RESULTS_PATH = REPO_ROOT / "eval_results.json"


class _Ansi:
    reset = "\033[0m"
    bold = "\033[1m"
    dim = "\033[2m"
    cyan = "\033[36m"
    green = "\033[32m"
    yellow = "\033[33m"
    magenta = "\033[35m"
    red = "\033[31m"


def _supports_color() -> bool:
    return sys.stdout.isatty()


def _style(text: str, *codes: str) -> str:
    if not _supports_color() or not codes:
        return text
    return "".join(codes) + text + _Ansi.reset


def _header(title: str, subtitle: str | None = None) -> None:
    width = min(shutil.get_terminal_size((100, 24)).columns, 100)
    line = "=" * width
    print(_style(line, _Ansi.cyan))
    print(_style(title, _Ansi.bold, _Ansi.cyan))
    if subtitle:
        print(_style(subtitle, _Ansi.dim))
    print(_style(line, _Ansi.cyan))


def _subheader(title: str) -> None:
    print()
    print(_style(title, _Ansi.bold, _Ansi.green))
    print(_style("-" * len(title), _Ansi.green))


def _print_table(headers: list[str], rows: Iterable[Iterable[object]]) -> None:
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    header_line = "  ".join(h.ljust(widths[idx]) for idx, h in enumerate(headers))
    divider = "  ".join("-" * widths[idx] for idx in range(len(headers)))
    print(_style(header_line, _Ansi.bold))
    print(divider)
    for row in rows:
        print("  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)))


def _budget_bar(current: int, total: int, width: int = 24) -> str:
    total = max(total, 1)
    current = max(0, min(current, total))
    filled = int(round((current / total) * width))
    return "[" + "#" * filled + "." * (width - filled) + f"] {current}/{total}"


def _load_recorded_results() -> dict | None:
    if not EVAL_RESULTS_PATH.exists():
        return None
    try:
        with open(EVAL_RESULTS_PATH) as handle:
            return json.load(handle)
    except Exception:
        return None


def _build_agents(config: EnvConfig, seed: int) -> dict[str, object]:
    return {
        "uniform": UniformBaseline(config),
        "greedy_max": GreedyMaxBaseline(config),
        "oracle": DifficultyOracleBaseline(config),
        "bandit": LinUCBBaseline(config, seed=seed),
    }


def _prepare_oracle(agent: object, env: ReasonBudgetEnv) -> None:
    if hasattr(agent, "set_difficulty") and env._episode:
        agent.set_difficulty(env._episode[0].difficulty)


def _advance_oracle(agent: object, env: ReasonBudgetEnv) -> None:
    if hasattr(agent, "set_difficulty"):
        if env._step_idx < len(env._episode):
            agent.set_difficulty(env._episode[env._step_idx].difficulty)


def _run_guided_episode(agent_name: str, seed: int, pause: bool) -> None:
    config = EnvConfig(seed=seed)
    env = ReasonBudgetEnv(config)
    agents = _build_agents(config, seed)
    agent = agents[agent_name]

    _header(
        "ReasonBudget Lab: Guided Episode",
        f"Agent={agent_name} | seed={seed} | budget={config.total_budget} | questions={config.questions_per_episode}",
    )
    print("You are watching the agent trade off accuracy against compute spend.")
    print("Each row is one RL step: observe -> act -> reward -> move to next question.")

    obs = env.reset()
    if hasattr(agent, "reset"):
        agent.reset()
    _prepare_oracle(agent, env)

    rows = []
    total_reward = 0.0
    step = 0
    while True:
        step += 1
        question = env._episode[env._step_idx]
        action = agent.get_action(obs)
        result = env.step(action)
        if hasattr(agent, "update"):
            agent.update(result.reward)
        _advance_oracle(agent, env)

        total_reward += result.reward
        correctness = "correct" if result.info["was_correct"] else "wrong"
        rows.append([
            step,
            question.difficulty,
            result.info["tokens_allocated"],
            result.info["tokens_used"],
            correctness,
            f"{result.reward:+.3f}",
            result.info["remaining_budget"],
        ])

        print()
        print(_style(f"Step {step}", _Ansi.bold, _Ansi.yellow))
        print(f"Question id: {question.question_id}")
        print(f"Difficulty:  {question.difficulty}")
        print(f"Action:      allocate {result.info['tokens_allocated']} tokens")
        print(f"Outcome:     {correctness}, used {result.info['tokens_used']} tokens")
        print(f"Reward:      {result.reward:+.3f}")
        print(f"Budget:      {_budget_bar(result.info['remaining_budget'], config.total_budget)}")
        if pause and not result.done:
            input("Press Enter for the next step...")

        obs = result.observation
        if result.done:
            break

    _subheader("Episode Summary")
    _print_table(
        ["step", "difficulty", "allocated", "used", "outcome", "reward", "budget_left"],
        rows,
    )
    correct_steps = sum(1 for row in rows if row[4] == "correct")
    accuracy = correct_steps / max(1, len(rows))
    print()
    print(f"Total reward: {total_reward:.3f}")
    print(f"Accuracy:     {accuracy:.3f}")
    print(f"Budget used:  {config.total_budget - env._remaining_budget}/{config.total_budget}")


def _command_overview(args: argparse.Namespace) -> None:
    config = EnvConfig(seed=args.seed)
    recorded = _load_recorded_results()

    _header(
        "ReasonBudget Lab",
        "A terminal-first tour of the repo, the RL environment, and the learning loop.",
    )
    print(f"Version: {__version__}")
    print(f"Repo:    {REPO_ROOT}")
    print()
    print(_style("Project in one sentence:", _Ansi.bold), "learn how to spend reasoning tokens wisely.")

    _subheader("RL Mapping")
    rows = [
        ("Observation", "question embedding + budget state + running history"),
        ("Action", "integer token allocation for the current question"),
        ("Reward", "correctness minus cost plus efficiency bonus"),
        ("Episode", f"{config.questions_per_episode} questions under a {config.total_budget}-token cap"),
        ("Policy", "baseline heuristic or PPO-trained neural network"),
    ]
    _print_table(["Concept", "This repo"], rows)

    _subheader("Current Config")
    cfg_rows = [
        ("total_budget", config.total_budget),
        ("min_tokens", config.min_tokens),
        ("max_tokens", config.max_tokens),
        ("budget_tiers", ",".join(str(t) for t in config.budget_tiers)),
        ("solver_type", config.solver_type),
        ("embedding_dim", config.embedding_dim),
    ]
    _print_table(["Key", "Value"], cfg_rows)

    if recorded:
        _subheader("Recorded Baseline Results")
        eval_rows = []
        for name in ("uniform", "greedy_max", "oracle", "bandit"):
            result = recorded.get(name)
            if not result:
                continue
            eval_rows.append([
                name,
                f"{result['mean_accuracy']:.3f}",
                f"{result['mean_reward']:.3f}",
                f"{result['mean_budget_utilization']:.1%}",
            ])
        _print_table(["agent", "accuracy", "reward", "budget"], eval_rows)
        print()
        print("Takeaway: reward is not the same as raw accuracy.")
        print("The agent is judged on being correct and compute-efficient at the same time.")

    _subheader("Best Files To Read")
    file_rows = [
        ("Environment core", "reasonbudget_gym/env/reason_budget_env.py"),
        ("Question sampler", "reasonbudget_gym/env/episode_sampler.py"),
        ("Reward logic", "reasonbudget_gym/env/reward.py"),
        ("Cached solver", "reasonbudget_gym/solver/cached_solver.py"),
        ("Policy network", "reasonbudget_gym/policy/allocation_policy.py"),
        ("Training loop", "reasonbudget_gym/training/ppo_train.py"),
    ]
    _print_table(["Area", "Path"], file_rows)

    _subheader("Recommended Next Commands")
    print("python -m reasonbudget_gym.cli menu")
    print("python -m reasonbudget_gym.cli episode --agent uniform --pause")
    print("python -m reasonbudget_gym.cli baselines --episodes 10")
    print("python -m reasonbudget_gym.cli train-smoke --episodes 100")


def _command_episode(args: argparse.Namespace) -> None:
    _run_guided_episode(args.agent, args.seed, args.pause)


def _command_baselines(args: argparse.Namespace) -> None:
    config = EnvConfig(seed=args.seed)
    _header(
        "ReasonBudget Lab: Baseline Comparison",
        f"Running {args.episodes} episodes per baseline with seed {args.seed}.",
    )
    results = []
    for name, agent in _build_agents(config, args.seed).items():
        print(f"Evaluating {name}...")
        res = evaluate_agent(name, agent, config, args.episodes, args.seed)
        results.append([
            name,
            f"{res['mean_accuracy']:.3f}",
            f"{res['mean_reward']:.3f}",
            f"{res['mean_budget_utilization']:.1%}",
        ])

    print()
    _print_table(["agent", "accuracy", "reward", "budget"], results)
    print()
    print("Read the table like a researcher:")
    print("accuracy asks 'how often right?', reward asks 'was the tradeoff worth it?'")


def _command_train_smoke(args: argparse.Namespace) -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed in this environment.")
        print("Install the training extras first: pip install -e '.[train]'")
        raise SystemExit(1)

    _header(
        "ReasonBudget Lab: PPO Smoke Run",
        f"Episodes={args.episodes} | output_dir={args.output_dir}",
    )
    print("This launches the existing training loop so you can watch reward and accuracy move.")
    command = [
        sys.executable,
        "-m",
        "reasonbudget_gym.training.ppo_train",
        "--n_episodes",
        str(args.episodes),
        "--seed",
        str(args.seed),
        "--output_dir",
        args.output_dir,
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _command_serve(args: argparse.Namespace) -> None:
    _header(
        "ReasonBudget Lab: API Server",
        f"Starting FastAPI/OpenEnv server on port {args.port}",
    )
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "reasonbudget_gym.server.app:app",
        "--port",
        str(args.port),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _command_menu(args: argparse.Namespace) -> None:
    while True:
        _header(
            "ReasonBudget Interactive Menu",
            "Pick a guided path. This is meant to make the repo feel like a lab, not a pile of files.",
        )
        print("1. Project overview")
        print("2. Guided episode with uniform baseline")
        print("3. Guided episode with oracle baseline")
        print("4. Compare baselines")
        print("5. PPO smoke training")
        print("6. Print quick-start commands")
        print("0. Exit")
        print()
        choice = input("Select an option: ").strip()

        if choice == "1":
            _command_overview(argparse.Namespace(seed=args.seed))
        elif choice == "2":
            _run_guided_episode("uniform", args.seed, pause=True)
        elif choice == "3":
            _run_guided_episode("oracle", args.seed, pause=True)
        elif choice == "4":
            episodes_raw = input("How many episodes per baseline? [10]: ").strip() or "10"
            _command_baselines(argparse.Namespace(episodes=int(episodes_raw), seed=args.seed))
        elif choice == "5":
            episodes_raw = input("How many PPO episodes? [100]: ").strip() or "100"
            output_dir = input("Output dir [runs/cli-smoke]: ").strip() or "runs/cli-smoke"
            _command_train_smoke(
                argparse.Namespace(episodes=int(episodes_raw), seed=args.seed, output_dir=output_dir)
            )
        elif choice == "6":
            print()
            print("scripts/rl-lab.sh")
            print("scripts/rl-overview.sh")
            print("scripts/rl-demo.sh uniform")
            print("scripts/rl-server.sh 8000")
        elif choice == "0":
            print("See you in the lab.")
            return
        else:
            print("Please pick one of the menu options.")

        input("\nPress Enter to return to the menu...")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive CLI for ReasonBudgetEnv")
    subparsers = parser.add_subparsers(dest="command", required=True)

    overview = subparsers.add_parser("overview", help="Print the high-value project summary")
    overview.add_argument("--seed", type=int, default=42)
    overview.set_defaults(func=_command_overview)

    episode = subparsers.add_parser("episode", help="Run one guided episode")
    episode.add_argument("--agent", choices=["uniform", "greedy_max", "oracle", "bandit"], default="uniform")
    episode.add_argument("--seed", type=int, default=42)
    episode.add_argument("--pause", action="store_true", help="Pause between steps")
    episode.set_defaults(func=_command_episode)

    baselines = subparsers.add_parser("baselines", help="Compare baseline agents")
    baselines.add_argument("--episodes", type=int, default=10)
    baselines.add_argument("--seed", type=int, default=42)
    baselines.set_defaults(func=_command_baselines)

    train = subparsers.add_parser("train-smoke", help="Run a small PPO training job")
    train.add_argument("--episodes", type=int, default=100)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output-dir", default="runs/cli-smoke")
    train.set_defaults(func=_command_train_smoke)

    serve = subparsers.add_parser("serve", help="Start the FastAPI/OpenEnv server")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_command_serve)

    menu = subparsers.add_parser("menu", help="Open the interactive menu")
    menu.add_argument("--seed", type=int, default=42)
    menu.set_defaults(func=_command_menu)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
