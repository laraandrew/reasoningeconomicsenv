"""Data models shared across the environment."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class QuestionMeta:
    """Metadata for a single question in an episode."""
    question_id: str
    question_text: str
    ground_truth: str
    difficulty: str          # gsm8k | math_l1_l2 | math_l3 | math_l4_l5
    embedding: List[float]   # 384-dim sentence-transformer encoding


@dataclass
class StepInfo:
    """Record of one completed step."""
    tokens_allocated: int
    tokens_used: int
    was_correct: bool


@dataclass
class Observation:
    """Full observation returned to the agent at each step."""
    question_embedding: List[float]  # 384-dim
    remaining_budget: int
    questions_remaining: int
    budget_per_remaining: float
    accuracy_so_far: float
    history: List[StepInfo]
    done: bool = False
    episode_id: Optional[str] = None


@dataclass
class StepResult:
    """Result of env.step()."""
    observation: Observation
    reward: float
    done: bool
    info: dict = field(default_factory=dict)
