"""
MLP policy for token budget allocation.

Architecture:
  - Shared trunk: FC(obs_dim → 256) → ReLU → FC(256 → 128) → ReLU
  - Actor head: FC(128 → 1) producing mean, with learned log_std
    Output: Gaussian(mean, std) over normalised token allocation
  - Value head: FC(128 → 1)

The action is a continuous value in [0, 1] representing fraction of
max_tokens to allocate. It is scaled to an integer allocation at step time.
"""
import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Normal
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _require_torch():
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for AllocationPolicy. "
            "Install it with: pip install torch"
        )


class _PolicyNet(nn.Module if _TORCH_AVAILABLE else object):
    """Neural network backbone for the allocation policy."""

    def __init__(self, obs_dim: int, hidden: int = 256):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch required")
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        self.actor_mean = nn.Linear(hidden // 2, 1)
        self.log_std = nn.Parameter(torch.zeros(1))
        self.value_head = nn.Linear(hidden // 2, 1)

    def forward(self, x):
        h = self.trunk(x)
        mean = torch.sigmoid(self.actor_mean(h))  # in (0, 1)
        std = torch.exp(self.log_std).clamp(0.01, 1.0)
        value = self.value_head(h)
        return mean, std, value


class AllocationPolicy:
    """
    High-level wrapper around the policy network.

    Provides get_action() compatible with the baseline interface,
    plus PPO-specific methods (evaluate_actions, value).
    """

    def __init__(self, obs_dim: int, max_tokens: int, min_tokens: int = 50):
        _require_torch()
        self.obs_dim = obs_dim
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.net = _PolicyNet(obs_dim)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=3e-4)

    def _obs_to_tensor(self, obs_flat: list) -> "torch.Tensor":
        return torch.tensor(obs_flat, dtype=torch.float32).unsqueeze(0)

    def get_action(self, obs_flat: list) -> tuple:
        """
        Returns (action_int, log_prob, value_estimate).

        action_int: token allocation as integer
        """
        self.net.eval()
        with torch.no_grad():
            x = self._obs_to_tensor(obs_flat)
            mean, std, value = self.net(x)
            dist = Normal(mean, std)
            sample = dist.sample().clamp(0.0, 1.0)
            log_prob = dist.log_prob(sample).squeeze()

        frac = sample.item()
        action_int = int(self.min_tokens + frac * (self.max_tokens - self.min_tokens))
        return action_int, log_prob.item(), value.squeeze().item()

    def evaluate_actions(self, obs_batch, action_fracs):
        """
        Compute log_probs, entropy, values for a batch.

        obs_batch:    Tensor [B, obs_dim]
        action_fracs: Tensor [B, 1]  (normalised actions in [0,1])
        """
        self.net.train()
        mean, std, values = self.net(obs_batch)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(action_fracs)
        entropy = dist.entropy()
        return log_probs, entropy, values

    def save(self, path: str):
        _require_torch()
        torch.save({
            "net_state": self.net.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "obs_dim": self.obs_dim,
            "max_tokens": self.max_tokens,
            "min_tokens": self.min_tokens,
        }, path)

    def load(self, path: str):
        _require_torch()
        ckpt = torch.load(path, map_location="cpu")
        self.net.load_state_dict(ckpt["net_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])

    def reset(self):
        pass
