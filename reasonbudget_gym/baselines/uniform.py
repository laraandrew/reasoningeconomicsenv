"""Uniform allocation baseline: split budget equally across all questions."""
from ..env.models import Observation
from ..env.config import EnvConfig


class UniformBaseline:
    """Allocates remaining_budget / questions_remaining tokens each step."""

    name = "uniform"

    def __init__(self, config: EnvConfig):
        self.config = config

    def get_action(self, obs: Observation) -> int:
        if obs.questions_remaining == 0:
            return self.config.min_tokens
        allocation = int(obs.remaining_budget / obs.questions_remaining)
        allocation = max(self.config.min_tokens, min(allocation, self.config.max_tokens))
        return allocation

    def reset(self):
        pass
