import importlib.util
import os
import unittest

CURRENT_DIR = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
REWARD_PATH = os.path.join(ROOT, "env", "reward.py")

spec = importlib.util.spec_from_file_location("reward_module", REWARD_PATH)
reward_module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(reward_module)
compute_reward = reward_module.compute_reward


class RewardTests(unittest.TestCase):
    def test_compute_reward_handles_zero_questions(self):
        reward = compute_reward(
            was_correct=True,
            tokens_allocated=100,
            total_budget=1000,
            num_questions=0,
        )
        self.assertAlmostEqual(reward, 1.09, places=6)


if __name__ == "__main__":
    unittest.main()
