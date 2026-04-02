import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_cli_overview_runs():
    result = subprocess.run(
        [sys.executable, "-m", "reasonbudget_gym.cli", "overview"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ReasonBudget Lab" in result.stdout
    assert "RL Mapping" in result.stdout


def test_cli_episode_runs_without_pause():
    result = subprocess.run(
        [sys.executable, "-m", "reasonbudget_gym.cli", "episode", "--agent", "uniform", "--seed", "7"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Guided Episode" in result.stdout
    assert "Episode Summary" in result.stdout
