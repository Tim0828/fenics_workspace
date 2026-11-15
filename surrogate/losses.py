"""Training losses (plan §5). M4 uses the data term only."""

from __future__ import annotations

import torch

CHANNELS = ("u", "v", "p")


def charbonnier(residual: torch.Tensor, epsilon: float) -> torch.Tensor:
    """sqrt(r^2 + eps^2) - eps: quadratic for |r| << eps, linear beyond."""
    return torch.sqrt(residual * residual + epsilon * epsilon) - epsilon


def data_loss(prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
              epsilon: float = 1e-3,
              channel_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)):
    """Weighted Charbonnier loss on the normalised fields.

    ``prediction`` and ``target`` are ``(B, 3, ny, nx)``, ``weight`` is
    ``(B, ny, nx)`` (zero in the obstacle). Each channel is averaged with the
    node weights; the total is the channel-weighted sum. Computed in float32.
    Returns ``(total, {channel: value})``.
    """
    residual = prediction.float() - target.float()
    weight = weight.float()[:, None]
    per_channel = ((charbonnier(residual, epsilon) * weight).sum(dim=(0, 2, 3))
                   / weight.sum().clamp_min(1e-12))
    total = sum(w * per_channel[k] for k, w in enumerate(channel_weights))
    return total, {name: per_channel[k].detach() for k, name in enumerate(CHANNELS)}
