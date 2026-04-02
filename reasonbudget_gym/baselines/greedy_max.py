"""GreedyMax baseline: always allocate the maximum fair share."""
from ..env.models import Observation
from ..env.config import EnvConfig


class GreedyMaxBaseline:
    """Allocates max_tokens each step regardless of budget state."""

    name = "greedy_max"

    def __init__(self, config: EnvConfig):
        self.config = config

    def get_action(self, obs: Observation) -> int:
        return min(self.config.max_tokens, obs.remaining_budget)

    def reset(self):
        pass
