"""Abstract base class for solvers."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class SolverResult:
    """Result of a solver attempt."""
    answer: str
    was_correct: bool
    tokens_used: int
    response_text: str = ""


class BaseSolver(ABC):
    """Attempt to answer a question within a token budget."""

    @abstractmethod
    def solve(
        self,
        question_id: str,
        question_text: str,
        ground_truth: str,
        token_budget: int,
    ) -> SolverResult:
        ...
