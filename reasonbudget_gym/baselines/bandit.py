"""
LinUCB bandit baseline: learns token allocation from question embeddings.

Uses a simplified contextual bandit (LinUCB) where:
- Context = question embedding (384-dim, but we project to 16-dim for speed)
- Arms = discrete budget tiers [50, 100, 200, 400, 800]
- Reward = observed correctness signal
"""
import math
import numpy as np
from ..env.models import Observation
from ..env.config import EnvConfig

PROJ_DIM = 16  # Projection dimension for efficiency


class LinUCBBaseline:
    """
    Linear UCB contextual bandit for token allocation.

    Projects 384-dim embeddings to PROJ_DIM via random projection,
    then maintains a separate LinUCB arm for each budget tier.
    """

    name = "bandit"

    def __init__(self, config: EnvConfig, alpha: float = 1.0, seed: int = 42):
        self.config = config
        self.alpha = alpha
        self.tiers = config.budget_tiers
        np.random.seed(seed)
        # Random projection matrix: 384 -> PROJ_DIM
        self._proj = np.random.randn(config.embedding_dim, PROJ_DIM) / math.sqrt(PROJ_DIM)
        d = PROJ_DIM + 4  # projected emb + 4 scalars
        # Per-arm LinUCB parameters
        self._A = {t: np.eye(d) for t in self.tiers}
        self._b = {t: np.zeros(d) for t in self.tiers}
        self._last_context = None
        self._last_arm = None

    def _context(self, obs: Observation) -> np.ndarray:
        emb = np.array(obs.question_embedding, dtype=float)
        proj = emb @ self._proj
        scalars = np.array([
            obs.remaining_budget / self.config.total_budget,
            obs.questions_remaining / self.config.questions_per_episode,
            obs.budget_per_remaining / self.config.max_tokens,
            obs.accuracy_so_far,
        ])
        return np.concatenate([proj, scalars])

    def get_action(self, obs: Observation) -> int:
        ctx = self._context(obs)
        self._last_context = ctx

        # Only consider tiers we can afford
        affordable = [t for t in self.tiers if t <= obs.remaining_budget]
        if not affordable:
            affordable = [self.tiers[0]]

        ucb_scores = {}
        for arm in affordable:
            A_inv = np.linalg.inv(self._A[arm])
            theta = A_inv @ self._b[arm]
            ucb = theta @ ctx + self.alpha * math.sqrt(ctx @ A_inv @ ctx)
            ucb_scores[arm] = ucb

        best_arm = max(ucb_scores, key=ucb_scores.__getitem__)
        self._last_arm = best_arm
        return best_arm

    def update(self, reward: float):
        """Update LinUCB parameters after observing a reward."""
        if self._last_context is None or self._last_arm is None:
            return
        ctx = self._last_context
        arm = self._last_arm
        self._A[arm] += np.outer(ctx, ctx)
        self._b[arm] += reward * ctx

    def reset(self):
        pass
