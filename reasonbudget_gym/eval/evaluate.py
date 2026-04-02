"""
Evaluation harness: run all 4 baselines for N episodes and collect metrics.

Usage:
    python -m reasonbudget_gym.eval.evaluate --n_episodes 50 --seed 42 --output eval_results.json
"""
import argparse
import json
import numpy as np

from ..env.config import EnvConfig
from ..env.reason_budget_env import ReasonBudgetEnv
from ..baselines import UniformBaseline, GreedyMaxBaseline, DifficultyOracleBaseline, LinUCBBaseline


def run_episode(env, agent, config):
    obs = env.reset()
    if hasattr(agent, "set_difficulty") and env._episode:
        agent.set_difficulty(env._episode[0].difficulty)
    done = False
    total_reward = 0.0
    correct = 0
    tokens = 0
    steps = 0
    per_step = []

    while not done:
        action = agent.get_action(obs)
        result = env.step(action)
        if hasattr(agent, "update"):
            agent.update(result.reward)
        if hasattr(agent, "set_difficulty"):
            ep = env._episode
            if env._step_idx < len(ep):
                agent.set_difficulty(ep[env._step_idx].difficulty)

        total_reward += result.reward
        if result.info.get("was_correct"):
            correct += 1
        tokens += result.info.get("tokens_allocated", 0)
        steps += 1
        per_step.append({
            "step": steps,
            "tokens_allocated": result.info.get("tokens_allocated", 0),
            "was_correct": result.info.get("was_correct", False),
            "difficulty": result.info.get("difficulty", "unknown"),
            "remaining_budget": result.info.get("remaining_budget", 0),
            "reward": result.reward,
        })
        done = result.done
        obs = result.observation

    return {
        "total_reward": total_reward,
        "accuracy": correct / max(1, steps),
        "total_tokens_used": tokens,
        "budget_utilization": tokens / config.total_budget,
        "steps": steps,
        "per_step": per_step,
    }


def evaluate_agent(name, agent, config, n_episodes, seed):
    env = ReasonBudgetEnv(config)
    agent.reset()
    episodes = []
    for i in range(n_episodes):
        env.config.seed = seed + i
        env.sampler.rng.seed(seed + i)
        episodes.append(run_episode(env, agent, config))

    rewards = [e["total_reward"] for e in episodes]
    accs = [e["accuracy"] for e in episodes]
    utils = [e["budget_utilization"] for e in episodes]
    return {
        "agent": name,
        "n_episodes": n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_budget_utilization": float(np.mean(utils)),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="eval_results.json")
    args = parser.parse_args()

    config = EnvConfig(seed=args.seed)
    agents = {
        "uniform": UniformBaseline(config),
        "greedy_max": GreedyMaxBaseline(config),
        "oracle": DifficultyOracleBaseline(config),
        "bandit": LinUCBBaseline(config, seed=args.seed),
    }

    results = {}
    print(f"Evaluating {len(agents)} agents × {args.n_episodes} episodes")
    for name, agent in agents.items():
        print(f"  {name}...", end=" ", flush=True)
        res = evaluate_agent(name, agent, config, args.n_episodes, args.seed)
        results[name] = res
        print(f"acc={res['mean_accuracy']:.3f}  reward={res['mean_reward']:.3f}")

    print(f"\n{'Agent':<15} {'Accuracy':>10} {'Reward':>10} {'Budget%':>10}")
    print("-" * 50)
    for name, res in results.items():
        print(f"{name:<15} {res['mean_accuracy']:>10.3f} {res['mean_reward']:>10.3f} {res['mean_budget_utilization']:>9.1%}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
