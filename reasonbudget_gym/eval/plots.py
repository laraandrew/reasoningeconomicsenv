"""Generate comparison charts from eval_results.json."""
import json
from pathlib import Path


def agent_comparison(results_path: str, output_path: str = "docs/agent_comparison.png"):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(results_path) as f:
        results = json.load(f)

    agents = list(results.keys())
    accs = [results[a]["mean_accuracy"] for a in agents]
    rewards = [results[a]["mean_reward"] for a in agents]
    acc_stds = [results[a]["std_accuracy"] for a in agents]
    x = np.arange(len(agents))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Baseline Agent Comparison — ReasoningEconomicsEnv", fontsize=13, fontweight="bold")

    bars1 = ax1.bar(x, accs, 0.5, yerr=acc_stds, capsize=4, color=colors, alpha=0.85)
    ax1.set_title("Mean Accuracy")
    ax1.set_xticks(x); ax1.set_xticklabels(agents, rotation=15)
    ax1.set_ylim(0, 1.1)
    for b, v in zip(bars1, accs):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)

    bars2 = ax2.bar(x, rewards, 0.5, color=colors, alpha=0.85)
    ax2.set_title("Mean Episode Reward")
    ax2.set_xticks(x); ax2.set_xticklabels(agents, rotation=15)
    for b, v in zip(bars2, rewards):
        ax2.text(b.get_x() + b.get_width()/2, v + abs(v)*0.03 + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def budget_pacing(results_path: str, output_path: str = "docs/budget_pacing.png"):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(results_path) as f:
        results = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {"uniform": "#4C72B0", "greedy_max": "#DD8452", "oracle": "#55A868", "bandit": "#C44E52"}

    for name, res in results.items():
        episodes = res["episodes"]
        max_steps = max(len(ep["per_step"]) for ep in episodes)
        mat = np.zeros((len(episodes), max_steps))
        for i, ep in enumerate(episodes):
            cumsum = 0
            for j, s in enumerate(ep["per_step"]):
                cumsum += s["tokens_allocated"]
                mat[i, j] = cumsum
            mat[i, len(ep["per_step"]):] = cumsum

        mean = mat.mean(0); std = mat.std(0)
        steps = np.arange(1, max_steps + 1)
        c = colors.get(name, "gray")
        ax.plot(steps, mean, label=name, color=c, linewidth=2)
        ax.fill_between(steps, mean - std, mean + std, color=c, alpha=0.15)

    ax.axhline(y=4000, color="black", linestyle="--", linewidth=1.5, label="Budget (4000)")
    ax.set_xlabel("Question #"); ax.set_ylabel("Cumulative Tokens")
    ax.set_title("Budget Pacing by Agent — Mean ± 1 SD", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    import sys
    f = sys.argv[1] if len(sys.argv) > 1 else "eval_results.json"
    agent_comparison(f)
    budget_pacing(f)
