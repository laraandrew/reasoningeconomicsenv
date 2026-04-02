"""Reward function for the ReasonBudgetEnv."""
from .config import EnvConfig


def compute_reward(
    was_correct: bool,
    tokens_allocated: int,
    tokens_used: int,
    remaining_budget_before: int,
    questions_remaining: int,
    config: EnvConfig,
) -> float:
    """
    Compute the per-step reward.

    R = correctness_term − β * cost_penalty + γ * efficiency_bonus

    correctness_term: +correct_reward if correct, else wrong_penalty
    cost_penalty:     tokens_used / total_budget   (fractional spend)
    efficiency_bonus: savings as fraction of budget if correct
                      0 if wrong (no credit for being cheap and wrong)
    """
    # Correctness signal
    if was_correct:
        correctness_term = config.correct_reward
    else:
        correctness_term = config.wrong_penalty

    # Cost penalty — proportional to tokens burned this step
    cost_penalty = tokens_used / config.total_budget

    # Efficiency bonus — reward for underspending when correct
    if was_correct and tokens_allocated > 0:
        savings = max(0, tokens_allocated - tokens_used)
        efficiency_bonus = savings / config.total_budget
    else:
        efficiency_bonus = 0.0

    reward = (
        correctness_term
        - config.cost_penalty_weight * cost_penalty
        + config.efficiency_bonus_weight * efficiency_bonus
    )
    return float(reward)
