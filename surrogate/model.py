"""U-Net surrogate for the steady channel flow (plan §5).

Input: ``inputs`` ``(B, C_in, ny, nx)`` (SDF, mask, coordinates), the Re
feature ``(B, 1)`` and the smooth fluid mask ``(B, ny, nx)``. Output: the
normalised fields ``(B, 3, ny, nx)`` (u, v, p).

* Residual blocks (GroupNorm, GELU, 3x3 convolutions); every block is
  conditioned on Re through FiLM (feature-wise scale and shift).
* ``levels`` resolution levels; stride-2 convolutions down, nearest
  upsampling plus convolution up, skip connections by concatenation.
* Hard no-slip inside the obstacle: the velocity channels are multiplied by
  the fluid mask. Pressure is not masked.
* Inputs whose size is not divisible by ``2 ** (levels - 1)`` are padded
  (replicate) and the output is cropped back.
* ``checkpoint_levels`` > 0 recomputes the blocks of the finest levels in
  the backward pass instead of storing their activations (activation
  checkpointing): at 1024 x 192 the full-resolution levels dominate memory.
* ``normalise_transitions``: GroupNorm on the residual stream where it moves
  between levels (before every down- and upsampling convolution and on the
  concatenated input of every up level). The blocks only normalise the input
  of their branch, so without this the 1x1 skip gains multiply through all
  levels; in the first M4 run the stream grew to ~1e5 in a few steps and
  overflowed fp16. With it, growth is limited to one level's gain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass
class UNetConfig:
    in_channels: int = 4
    out_channels: int = 3
    base_channels: int = 32
    channel_multipliers: tuple[int, ...] = (1, 2, 4, 8, 8)
    blocks_per_level: int = 2
    condition_features: int = 1
    condition_dim: int = 64
    checkpoint_levels: int = 0  # finest levels recomputed in backward
    normalise_transitions: bool = True  # False: architecture of the first M4 run

    @property
    def levels(self) -> int:
        return len(self.channel_multipliers)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["channel_multipliers"] = list(self.channel_multipliers)
        return data


def _groups(channels: int) -> int:
    return min(8, channels)


class ResidualBlock(nn.Module):
    """Pre-activation residual block with FiLM conditioning."""

    def __init__(self, in_channels: int, out_channels: int, condition_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.film = nn.Linear(condition_dim, 2 * out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, 1))
        # FiLM starts as the identity modulation (scale 1, shift 0), so
        # training starts from an unconditioned U-Net. The Re embedding gets
        # gradients once FiLM has moved away from zero (after one step).
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        scale, shift = self.film(condition)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.gelu(h))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, config: UNetConfig = UNetConfig()):
        super().__init__()
        self.config = config
        c = config.condition_dim
        self.condition = nn.Sequential(
            nn.Linear(config.condition_features, c), nn.GELU(), nn.Linear(c, c))
        widths = [config.base_channels * m for m in config.channel_multipliers]
        self.stem = nn.Conv2d(config.in_channels, widths[0], 3, padding=1)

        def norm(channels: int) -> nn.Module:
            if config.normalise_transitions:
                return nn.GroupNorm(_groups(channels), channels)
            return nn.Identity()

        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        self.down_norms = nn.ModuleList()
        channels = widths[0]
        skips = []
        for level, width in enumerate(widths):
            blocks = nn.ModuleList()
            for _ in range(config.blocks_per_level):
                blocks.append(ResidualBlock(channels, width, c))
                channels = width
            self.down.append(blocks)
            skips.append(channels)
            if level < len(widths) - 1:
                self.down_norms.append(norm(channels))
                self.downsample.append(nn.Conv2d(channels, channels, 3, stride=2,
                                                 padding=1))
        self.middle = nn.ModuleList([ResidualBlock(channels, channels, c),
                                     ResidualBlock(channels, channels, c)])

        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        self.up_input_norms = nn.ModuleList()
        self.up_norms = nn.ModuleList()
        for level in reversed(range(len(widths))):
            width = widths[level]
            self.up_input_norms.append(norm(channels + skips[level]))
            blocks = nn.ModuleList([ResidualBlock(channels + skips[level], width, c)])
            for _ in range(config.blocks_per_level - 1):
                blocks.append(ResidualBlock(width, width, c))
            self.up.append(blocks)
            channels = width
            if level > 0:
                self.up_norms.append(norm(channels))
                self.upsample.append(nn.Conv2d(channels, channels, 3, padding=1))
        self.head = nn.Sequential(nn.GroupNorm(_groups(channels), channels), nn.GELU(),
                                  nn.Conv2d(channels, config.out_channels, 1))

    def forward(self, inputs: torch.Tensor, reynolds: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        ny, nx = inputs.shape[-2:]
        factor = 2 ** (self.config.levels - 1)
        pad_y, pad_x = (-ny) % factor, (-nx) % factor
        if pad_y or pad_x:
            inputs = F.pad(inputs, (0, pad_x, 0, pad_y), mode="replicate")
        condition = self.condition(reynolds)

        def apply(block, h, level):
            if level < self.config.checkpoint_levels and self.training:
                return checkpoint(block, h, condition, use_reentrant=False)
            return block(h, condition)

        h = self.stem(inputs)
        skips = []
        for level, blocks in enumerate(self.down):
            for block in blocks:
                h = apply(block, h, level)
            skips.append(h)
            if level < len(self.downsample):
                h = self.downsample[level](self.down_norms[level](h))
        for block in self.middle:
            h = block(h, condition)
        for k, blocks in enumerate(self.up):
            level = len(self.up) - 1 - k
            h = self.up_input_norms[k](torch.cat((h, skips[-1 - k]), dim=1))
            for block in blocks:
                h = apply(block, h, level)
            if k < len(self.upsample):
                h = self.upsample[k](F.interpolate(self.up_norms[k](h), scale_factor=2,
                                                   mode="nearest"))
        out = self.head(h)[..., :ny, :nx]
        # Hard no-slip: zero velocity inside the obstacle.
        velocity = out[:, :2] * mask[:, None]
        return torch.cat((velocity, out[:, 2:]), dim=1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
