import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from reasonbudget_gym.env.config import EnvConfig
from reasonbudget_gym.env.reason_budget_env import ReasonBudgetEnv
from reasonbudget_gym.baselines.uniform import UniformBaseline


def test_full_episode():
    config = EnvConfig(questions_per_episode=5, total_budget=2000)
    env = ReasonBudgetEnv(config)
    agent = UniformBaseline(config)

    obs = env.reset()
    assert obs.questions_remaining == 5
    assert not obs.done

    done = False
    steps = 0
    total_reward = 0.0
    while not done:
        result = env.step(agent.get_action(obs))
        total_reward += result.reward
        done = result.done
        obs = result.observation
        steps += 1
        assert steps <= 20

    assert obs.done
    assert steps == 5
    assert -20 < total_reward < 20


def test_reset_clears_state():
    config = EnvConfig(questions_per_episode=3, total_budget=1000)
    env = ReasonBudgetEnv(config)
    env.reset()
    env.step(100); env.step(100)
    obs = env.reset()
    assert obs.questions_remaining == 3
    assert obs.remaining_budget == 1000
    assert len(obs.history) == 0
