import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from reasonbudget_gym.env.config import EnvConfig
from reasonbudget_gym.env.reward import compute_reward


def test_correct_positive():
    r = compute_reward(True, 200, 180, 2000, 5, EnvConfig())
    assert r > 0


def test_wrong_expensive_negative():
    r = compute_reward(False, 800, 800, 4000, 1, EnvConfig(cost_penalty_weight=0.5))
    assert r < 0


def test_efficiency_bonus():
    cfg = EnvConfig(efficiency_bonus_weight=0.5)
    r_cheap = compute_reward(True, 400, 50, 2000, 5, cfg)
    r_full = compute_reward(True, 400, 400, 2000, 5, cfg)
    assert r_cheap > r_full
