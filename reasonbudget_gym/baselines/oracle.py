"""
DifficultyOracle baseline: knows question difficulty, allocates proportionally.

This is an upper bound — in practice the agent doesn't see difficulty labels.
"""
from ..env.models import Observation
from ..env.config import EnvConfig

# Token multipliers by difficulty (relative units)
DIFFICULTY_MULTIPLIERS = {
    "gsm8k": 0.5,
    "math_l1_l2": 0.75,
    "math_l3": 1.25,
    "math_l4_l5": 2.0,
}
DEFAULT_MULTIPLIER = 1.0


class DifficultyOracleBaseline:
    """
    Allocates tokens proportional to question difficulty.

    Requires `info['difficulty']` in the observation (injected by the env).
    Falls back to uniform if difficulty is unknown.
    """

    name = "oracle"

    def __init__(self, config: EnvConfig):
        self.config = config
        self._current_difficulty = "gsm8k"

    def set_difficulty(self, difficulty: str):
        """Called by evaluation harness after env.step() returns info."""
        self._current_difficulty = difficulty

    def get_action(self, obs: Observation) -> int:
        mult = DIFFICULTY_MULTIPLIERS.get(self._current_difficulty, DEFAULT_MULTIPLIER)
        base = obs.remaining_budget / max(1, obs.questions_remaining)
        allocation = int(base * mult)
        allocation = max(self.config.min_tokens, min(allocation, self.config.max_tokens))
        allocation = min(allocation, obs.remaining_budget)
        return max(self.config.min_tokens, allocation)

    def reset(self):
        self._current_difficulty = "gsm8k"
