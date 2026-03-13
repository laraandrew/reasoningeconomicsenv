import importlib.util
import pathlib
import unittest

config_path = pathlib.Path(__file__).resolve().parents[1] / "env" / "config.py"
spec = importlib.util.spec_from_file_location("env_config_module", config_path)
config_module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(config_module)
EnvConfig = config_module.EnvConfig


class EnvConfigBudgetValidationTests(unittest.TestCase):
    def test_uses_explicit_total_budget_when_valid(self):
        cfg = EnvConfig(total_budget=500)
        self.assertEqual(cfg.get_total_budget(), 500)

    def test_rejects_non_positive_total_budget(self):
        with self.assertRaises(ValueError):
            EnvConfig(total_budget=0).get_total_budget()

    def test_rejects_non_positive_num_questions(self):
        with self.assertRaises(ValueError):
            EnvConfig(num_questions=0).get_total_budget()

    def test_rejects_invalid_token_bounds(self):
        with self.assertRaises(ValueError):
            EnvConfig(min_tokens=0).get_total_budget()
        with self.assertRaises(ValueError):
            EnvConfig(min_tokens=20, max_tokens=10).get_total_budget()

    def test_rejects_non_positive_budget_ratio_without_total_budget(self):
        with self.assertRaises(ValueError):
            EnvConfig(total_budget=None, budget_ratio=0).get_total_budget()


if __name__ == "__main__":
    unittest.main()
