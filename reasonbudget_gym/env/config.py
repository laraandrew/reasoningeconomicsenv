"""Environment configuration dataclass."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class EnvConfig:
    """Configuration for the ReasonBudgetEnv."""

    # Token budget
    total_budget: int = 4000
    min_tokens: int = 50
    max_tokens: int = 800
    budget_tiers: List[int] = field(default_factory=lambda: [50, 100, 200, 400, 800])

    # Episode structure
    questions_per_episode: int = 10
    seed: int = 42

    # Reward weights
    correct_reward: float = 1.0
    wrong_penalty: float = -0.1
    cost_penalty_weight: float = 0.0002   # β
    efficiency_bonus_weight: float = 0.3  # γ

    # Solver
    solver_type: str = "cached"           # "cached" | "live"
    cache_path: str = "data/response_cache.json"

    # Dataset
    dataset_name: str = "meta-math/MetaMathQA"
    max_cache_questions: int = 500

    # Embedding
    embedding_dim: int = 384
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_path: str = "data/embeddings.npy"
