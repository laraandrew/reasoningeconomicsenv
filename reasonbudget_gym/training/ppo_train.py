"""
PPO training loop for the token budget allocation policy.

Usage:
    python -m reasonbudget_gym.training.ppo_train \
        --n_episodes 500 \
        --ppo_epochs 4 \
        --clip_eps 0.2 \
        --value_coef 0.5 \
        --entropy_coef 0.01 \
        --output_dir runs/ppo_run1

Training procedure:
1. Roll out N episodes using the current policy (stochastic)
2. Compute returns and GAE advantages
3. Run PPO update for K epochs over the rollout buffer
4. Log metrics and save checkpoint every 50 episodes
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from ..env.config import EnvConfig
from ..env.reason_budget_env import ReasonBudgetEnv


def collect_rollout(env: ReasonBudgetEnv, policy, config: EnvConfig) -> dict:
    """Run one episode and collect (obs, action_frac, log_prob, reward, value, done)."""
    obs = env.reset()
    flat_obs = env.flat_observation(obs)

    observations, action_fracs, log_probs, rewards, values, dones = [], [], [], [], [], []
    done = False
    total_reward = 0.0
    correct_count = 0
    steps = 0

    while not done:
        action_int, log_prob, value = policy.get_action(flat_obs)
        result = env.step(action_int)

        # Normalise action to [0, 1]
        frac = (action_int - config.min_tokens) / max(1, config.max_tokens - config.min_tokens)
        frac = max(0.0, min(1.0, frac))

        observations.append(flat_obs)
        action_fracs.append(frac)
        log_probs.append(log_prob)
        rewards.append(result.reward)
        values.append(value)
        dones.append(result.done)

        if result.info.get("was_correct"):
            correct_count += 1
        total_reward += result.reward
        steps += 1
        done = result.done
        flat_obs = env.flat_observation(result.observation)

    return {
        "observations": observations,
        "action_fracs": action_fracs,
        "log_probs": log_probs,
        "rewards": rewards,
        "values": values,
        "dones": dones,
        "total_reward": total_reward,
        "accuracy": correct_count / max(1, steps),
        "steps": steps,
    }


def compute_returns_and_advantages(
    rewards, values, dones, gamma=0.99, lam=0.95
):
    """Compute GAE advantages and discounted returns."""
    n = len(rewards)
    advantages = [0.0] * n
    returns = [0.0] * n
    gae = 0.0
    next_value = 0.0

    for t in reversed(range(n)):
        mask = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_value * mask - values[t]
        gae = delta + gamma * lam * mask * gae
        advantages[t] = gae
        next_value = values[t]

    for t in range(n):
        returns[t] = advantages[t] + values[t]

    return advantages, returns


def ppo_update(policy, rollouts: list, clip_eps: float, value_coef: float,
               entropy_coef: float, ppo_epochs: int, batch_size: int = 64):
    """Run PPO updates over the collected rollouts."""
    import torch

    # Flatten all rollouts
    all_obs, all_fracs, all_lp, all_adv, all_ret = [], [], [], [], []
    for r in rollouts:
        all_obs.extend(r["observations"])
        all_fracs.extend(r["action_fracs"])
        all_lp.extend(r["log_probs"])
        all_adv.extend(r["advantages"])
        all_ret.extend(r["returns"])

    obs_t = torch.tensor(all_obs, dtype=torch.float32)
    fracs_t = torch.tensor(all_fracs, dtype=torch.float32).unsqueeze(1)
    old_lp_t = torch.tensor(all_lp, dtype=torch.float32).unsqueeze(1)
    adv_t = torch.tensor(all_adv, dtype=torch.float32).unsqueeze(1)
    ret_t = torch.tensor(all_ret, dtype=torch.float32).unsqueeze(1)

    # Normalise advantages
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    n = obs_t.shape[0]
    total_loss = 0.0
    n_updates = 0

    for _ in range(ppo_epochs):
        idx = torch.randperm(n)
        for start in range(0, n, batch_size):
            b_idx = idx[start:start + batch_size]
            b_obs = obs_t[b_idx]
            b_fracs = fracs_t[b_idx]
            b_old_lp = old_lp_t[b_idx]
            b_adv = adv_t[b_idx]
            b_ret = ret_t[b_idx]

            new_lp, entropy, values = policy.evaluate_actions(b_obs, b_fracs)

            ratio = torch.exp(new_lp - b_old_lp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * b_adv
            actor_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, b_ret)
            entropy_loss = -entropy.mean()

            loss = actor_loss + value_coef * value_loss + entropy_coef * entropy_loss

            policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 0.5)
            policy.optimizer.step()

            total_loss += loss.item()
            n_updates += 1

    return total_loss / max(1, n_updates)


def train(args):
    if not _TORCH_AVAILABLE:
        print("ERROR: PyTorch not installed. Run: pip install torch", file=sys.stderr)
        sys.exit(1)

    config = EnvConfig(seed=args.seed)
    env = ReasonBudgetEnv(config)
    obs_dim = env.observation_dim

    from ..policy.allocation_policy import AllocationPolicy
    policy = AllocationPolicy(
        obs_dim=obs_dim,
        max_tokens=config.max_tokens,
        min_tokens=config.min_tokens,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    print(f"Starting PPO training: {args.n_episodes} episodes, obs_dim={obs_dim}")
    print(f"Output dir: {output_dir}")

    for episode in range(1, args.n_episodes + 1):
        # Collect rollout
        rollout = collect_rollout(env, policy, config)
        advantages, returns = compute_returns_and_advantages(
            rollout["rewards"], rollout["values"], rollout["dones"]
        )
        rollout["advantages"] = advantages
        rollout["returns"] = returns

        # PPO update
        loss = ppo_update(
            policy, [rollout],
            clip_eps=args.clip_eps,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            ppo_epochs=args.ppo_epochs,
        )

        record = {
            "episode": episode,
            "reward": rollout["total_reward"],
            "accuracy": rollout["accuracy"],
            "loss": loss,
            "steps": rollout["steps"],
        }
        history.append(record)

        if episode % 10 == 0:
            recent = history[-10:]
            avg_r = sum(r["reward"] for r in recent) / len(recent)
            avg_a = sum(r["accuracy"] for r in recent) / len(recent)
            print(f"  Ep {episode:4d} | avg_reward={avg_r:.3f} | avg_acc={avg_a:.3f} | loss={loss:.4f}")

        if episode % 50 == 0:
            ckpt_path = output_dir / f"policy_ep{episode}.pt"
            policy.save(str(ckpt_path))
            print(f"  Saved checkpoint: {ckpt_path}")

    # Final save
    policy.save(str(output_dir / "policy_final.pt"))
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Final checkpoint: {output_dir / 'policy_final.pt'}")
    final_10 = history[-10:]
    print(f"Last 10 episodes — avg reward: {sum(r['reward'] for r in final_10)/10:.3f}, "
          f"avg accuracy: {sum(r['accuracy'] for r in final_10)/10:.3f}")


def main():
    parser = argparse.ArgumentParser(description="PPO training for ReasonBudgetEnv")
    parser.add_argument("--n_episodes", type=int, default=500)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--value_coef", type=float, default=0.5)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="runs/ppo_run1")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
