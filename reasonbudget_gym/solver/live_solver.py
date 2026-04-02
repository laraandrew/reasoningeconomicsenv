"""
LiveSolver — calls DeepSeek-R1 via Together AI for real inference.

Requires TOGETHER_API_KEY environment variable.
Not used by default; switch solver_type to 'live' to enable.
"""
import os
import re
from .base import BaseSolver, SolverResult
from ..env.config import EnvConfig


class LiveSolver(BaseSolver):
    """Call DeepSeek-R1 API for live reasoning."""

    MODEL = "deepseek-ai/DeepSeek-R1"

    def __init__(self, config: EnvConfig):
        self.config = config
        try:
            from together import Together
            self._client = Together(api_key=os.environ["TOGETHER_API_KEY"])
        except ImportError:
            raise ImportError("Install `together` package: pip install together")
        except KeyError:
            raise EnvironmentError("TOGETHER_API_KEY not set")

    def solve(
        self,
        question_id: str,
        question_text: str,
        ground_truth: str,
        token_budget: int,
    ) -> SolverResult:
        prompt = (
            f"Solve the following math problem step by step.\n\n"
            f"Problem: {question_text}\n\n"
            f"Provide your final answer as: The answer is <answer>"
        )
        response = self._client.chat.completions.create(
            model=self.MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=token_budget,
        )
        text = response.choices[0].message.content or ""
        tokens_used = response.usage.completion_tokens if response.usage else token_budget

        # Extract answer
        m = re.search(r"[Tt]he answer is[:\s]+([^\n.]+)", text)
        answer = m.group(1).strip() if m else text.strip().split("\n")[-1]

        # Simple correctness check
        was_correct = (
            ground_truth.strip().lower() in answer.lower()
            or answer.lower() in ground_truth.strip().lower()
        )
        return SolverResult(
            answer=answer,
            was_correct=was_correct,
            tokens_used=tokens_used,
            response_text=text[:500],
        )
