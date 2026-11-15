"""Training losses (plan §5). M4 uses the data term only."""

from __future__ import annotations

import torch

CHANNELS = ("u", "v", "p")


def charbonnier(residual: torch.Tensor, epsilon: float) -> torch.Tensor:
    """sqrt(r^2 + eps^2) - eps: quadratic for |r| << eps, linear beyond.

    Written as r^2 / (sqrt(r^2 + eps^2) + eps), which is the same function
    but does not lose precision for |r| << eps.
    """
    square = residual * residual
    return square / (torch.sqrt(square + epsilon * epsilon) + epsilon)


def data_loss(prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
              epsilon: float = 1e-3,
              channel_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)):
    """Weighted Charbonnier loss on the normalised fields.

    ``prediction`` and ``target`` are ``(B, 3, ny, nx)``, ``weight`` is
    ``(B, ny, nx)`` (zero in the obstacle). Each channel is a weighted mean
    over the nodes of a sample, then averaged over the samples, so every
    sample counts equally (like the per-sample metrics). The total is the
    channel-weighted sum. Computed in float32. Returns
    ``(total, {channel: value})``.
    """
    residual = prediction.float() - target.float()
    weight = weight.float()[:, None]
    per_sample = ((charbonnier(residual, epsilon) * weight).sum(dim=(2, 3))
                  / weight.sum(dim=(2, 3)).clamp_min(1e-12))
    per_channel = per_sample.mean(dim=0)
    total = sum(w * per_channel[k] for k, w in enumerate(channel_weights))
    return total, {name: per_channel[k].detach() for k, name in enumerate(CHANNELS)}
