"""Remote HTTP client for the ReasonBudgetEnv server."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import requests
    _OK = True
except ImportError:
    _OK = False


@dataclass
class RemoteObs:
    question_embedding: List[float]
    remaining_budget: int
    questions_remaining: int
    budget_per_remaining: float
    accuracy_so_far: float
    history: List[dict]
    done: bool
    episode_id: Optional[str] = None


@dataclass
class RemoteResult:
    observation: RemoteObs
    reward: float
    done: bool
    info: Dict[str, Any]


class ReasonBudgetClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        if not _OK:
            raise ImportError("pip install requests")
        self.url = base_url.rstrip("/")

    def health(self): return requests.get(f"{self.url}/health").json()
    def info(self): return requests.get(f"{self.url}/info").json()

    def reset(self, seed=None) -> RemoteObs:
        r = requests.post(f"{self.url}/reset", json={"seed": seed})
        r.raise_for_status()
        return RemoteObs(**r.json())

    def step(self, token_allocation: int) -> RemoteResult:
        r = requests.post(f"{self.url}/step", json={"token_allocation": token_allocation})
        r.raise_for_status()
        d = r.json()
        return RemoteResult(observation=RemoteObs(**d["observation"]),
                            reward=d["reward"], done=d["done"], info=d["info"])
