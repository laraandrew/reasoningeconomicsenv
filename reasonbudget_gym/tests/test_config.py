import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from reasonbudget_gym.env.config import EnvConfig


def test_default_config():
    c = EnvConfig()
    assert c.total_budget == 4000
    assert c.min_tokens == 50
    assert c.max_tokens == 800
    assert len(c.budget_tiers) == 5
    assert c.questions_per_episode == 10


def test_custom_config():
    c = EnvConfig(total_budget=2000, questions_per_episode=5)
    assert c.total_budget == 2000
    assert c.questions_per_episode == 5


def test_reward_weights():
    c = EnvConfig()
    assert c.correct_reward > 0
    assert c.cost_penalty_weight >= 0
    assert c.efficiency_bonus_weight >= 0
