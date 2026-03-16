import importlib.util
import pathlib
import unittest

REWARD_PATH = pathlib.Path(__file__).resolve().parents[1] / "env" / "reward.py"
spec = importlib.util.spec_from_file_location("reward_module", REWARD_PATH)
reward_module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(reward_module)
compute_reward = reward_module.compute_reward


class RewardImportPathTests(unittest.TestCase):
    def test_compute_reward_returns_float(self):
        reward = compute_reward(
            was_correct=True,
            tokens_allocated=10,
            total_budget=100,
            num_questions=10,
        )
        self.assertIsInstance(reward, float)


if __name__ == "__main__":
    unittest.main()
