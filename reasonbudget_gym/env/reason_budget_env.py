"""
ReasonBudgetEnv — core RL environment for token budget allocation.

Compatible with OpenEnv v0.2.x (step/reset interface).
"""
import uuid
from typing import Optional

from .config import EnvConfig
from .episode_sampler import EpisodeSampler
from .models import Observation, StepInfo, StepResult
from .reward import compute_reward


class ReasonBudgetEnv:
    """
    Sequential token budget allocation environment.

    At each step the agent observes the current question embedding plus
    budget state and chooses how many tokens to allocate.  The solver
    attempts the question with that limit and returns a correctness signal.
    """

    def __init__(self, config: Optional[EnvConfig] = None):
        self.config = config or EnvConfig()
        self.sampler = EpisodeSampler(self.config)
        self._solver = None
        self._reset_state()

    # ------------------------------------------------------------------
    # Solver lazy init
    # ------------------------------------------------------------------
    @property
    def solver(self):
        if self._solver is None:
            if self.config.solver_type == "cached":
                from ..solver.cached_solver import CachedSolver
                self._solver = CachedSolver(self.config)
            else:
                from ..solver.live_solver import LiveSolver
                self._solver = LiveSolver(self.config)
        return self._solver

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------
    def reset(self) -> Observation:
        """Start a new episode. Returns first observation."""
        self._reset_state()
        self._episode = self.sampler.sample_episode()
        self._episode_id = str(uuid.uuid4())[:8]
        return self._make_observation()

    def step(self, token_allocation: int) -> StepResult:
        """Take a step: allocate tokens to the current question."""
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")

        # Clamp allocation to valid range and remaining budget
        token_allocation = max(self.config.min_tokens,
                               min(token_allocation, self.config.max_tokens))
        token_allocation = min(token_allocation, self._remaining_budget)
        if token_allocation < self.config.min_tokens:
            token_allocation = self.config.min_tokens  # allow overspend on last Q

        question = self._episode[self._step_idx]
        budget_before = self._remaining_budget

        # Solve
        result = self.solver.solve(
            question_id=question.question_id,
            question_text=question.question_text,
            ground_truth=question.ground_truth,
            token_budget=token_allocation,
        )

        # Accounting
        tokens_used = min(result.tokens_used, token_allocation)
        self._remaining_budget -= token_allocation
        self._step_idx += 1
        self._history.append(StepInfo(
            tokens_allocated=token_allocation,
            tokens_used=tokens_used,
            was_correct=result.was_correct,
        ))
        if result.was_correct:
            self._correct_count += 1

        # Reward
        reward = compute_reward(
            was_correct=result.was_correct,
            tokens_allocated=token_allocation,
            tokens_used=tokens_used,
            remaining_budget_before=budget_before,
            questions_remaining=len(self._episode) - self._step_idx,
            config=self.config,
        )

        # Done?
        self._done = (
            self._step_idx >= len(self._episode)
            or self._remaining_budget < self.config.min_tokens
        )

        obs = self._make_observation()
        return StepResult(
            observation=obs,
            reward=reward,
            done=self._done,
            info={
                "was_correct": result.was_correct,
                "tokens_allocated": token_allocation,
                "tokens_used": tokens_used,
                "difficulty": question.difficulty,
                "remaining_budget": self._remaining_budget,
                "step": self._step_idx,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _reset_state(self):
        self._episode = []
        self._episode_id = None
        self._step_idx = 0
        self._remaining_budget = self.config.total_budget
        self._history = []
        self._correct_count = 0
        self._done = False

    def _make_observation(self) -> Observation:
        if self._step_idx < len(self._episode):
            q = self._episode[self._step_idx]
            emb = q.embedding
        else:
            emb = [0.0] * self.config.embedding_dim

        n_remaining = max(0, len(self._episode) - self._step_idx)
        bpr = self._remaining_budget / n_remaining if n_remaining > 0 else 0.0
        acc = self._correct_count / self._step_idx if self._step_idx > 0 else 0.0

        return Observation(
            question_embedding=emb,
            remaining_budget=self._remaining_budget,
            questions_remaining=n_remaining,
            budget_per_remaining=bpr,
            accuracy_so_far=acc,
            history=list(self._history),
            done=self._done,
            episode_id=self._episode_id,
        )

    @property
    def observation_dim(self) -> int:
        """Flat observation dimension (embedding + 4 scalars)."""
        return self.config.embedding_dim + 4

    def flat_observation(self, obs: Observation) -> list:
        """Flatten observation to a list of floats for the policy."""
        scalars = [
            obs.remaining_budget / self.config.total_budget,
            obs.questions_remaining / self.config.questions_per_episode,
            obs.budget_per_remaining / self.config.max_tokens,
            obs.accuracy_so_far,
        ]
        return list(obs.question_embedding) + scalars
