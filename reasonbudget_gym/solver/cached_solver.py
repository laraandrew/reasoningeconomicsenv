"""
CachedSolver — serves pre-computed solver results from a JSON cache.

Cache schema:
{
  "entries": {
    "<question_id>": {
      "<budget_tier>": {
        "answer": str,
        "was_correct": bool,
        "tokens_used": int,
        "response_text": str
      }
    }
  },
  "eval_ids": [list of question_ids for holdout]
}
"""
import json
import os
from pathlib import Path

from .base import BaseSolver, SolverResult
from ..env.config import EnvConfig


class CachedSolver(BaseSolver):
    """Look up pre-computed results from a JSON cache file."""

    def __init__(self, config: EnvConfig):
        self.config = config
        self._cache: dict = {}
        self._eval_ids: list = []
        self._load_cache()

    def _load_cache(self):
        # Resolve relative path from project root
        cache_path = Path(self.config.cache_path)
        if not cache_path.is_absolute():
            # Try relative to package root, then cwd
            pkg_root = Path(__file__).parent.parent
            candidate = pkg_root / self.config.cache_path
            if candidate.exists():
                cache_path = candidate
        if not cache_path.exists():
            # Cache missing — will return fallback results
            return
        with open(cache_path) as f:
            data = json.load(f)
        self._cache = data.get("entries", {})
        self._eval_ids = data.get("eval_ids", [])

    def _nearest_tier(self, budget: int) -> str:
        """Return the nearest budget tier <= budget (or smallest if budget < min)."""
        tiers = sorted(int(t) for t in (list(self._cache.values())[0].keys()
                                        if self._cache else [50, 100, 200, 400, 800]))
        best = tiers[0]
        for t in tiers:
            if t <= budget:
                best = t
        return str(best)

    def solve(
        self,
        question_id: str,
        question_text: str,
        ground_truth: str,
        token_budget: int,
    ) -> SolverResult:
        if question_id not in self._cache:
            # Fallback: simulate based on budget tier ratio
            return self._fallback(ground_truth, token_budget)

        tier = self._nearest_tier(token_budget)
        entry = self._cache[question_id].get(tier, self._cache[question_id].get(
            str(sorted(int(k) for k in self._cache[question_id])[0])
        ))
        return SolverResult(
            answer=entry["answer"],
            was_correct=entry["was_correct"],
            tokens_used=entry["tokens_used"],
            response_text=entry.get("response_text", ""),
        )

    def _fallback(self, ground_truth: str, token_budget: int) -> SolverResult:
        """When question not in cache, use a deterministic heuristic."""
        import hashlib
        h = int(hashlib.md5(ground_truth.encode()).hexdigest(), 16)
        # Probability of correctness grows with budget
        p = min(0.9, 0.3 + token_budget / 1600)
        correct = (h % 100) < int(p * 100)
        used = int(token_budget * 0.85)
        return SolverResult(
            answer=ground_truth if correct else "unknown",
            was_correct=correct,
            tokens_used=used,
            response_text="[fallback]",
        )
