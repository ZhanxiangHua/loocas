"""Convolutions, padding and upsampling on a latitude-longitude grid that wraps around the globe.

Crossing a pole means arriving on the opposite side of the Earth: the row beyond the pole is the nearest row, shifted by
180 degrees. Wind components also change sign there, because "north" and "east" flip.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


def sphere_pad(x: torch.Tensor, pad: int = 1, sign: Optional[torch.Tensor] = None, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Add `pad` rows and columns around (B, C, H, W), continuing over the poles and around the date line.

    `sign` and `offset`, shape (1, C, 1, 1), change the rows beyond the poles to `sign * x + offset`. A normalised wind
    z = (u - mean) / std must become (-u - mean) / std = -z - 2 * mean / std.
    """
    if pad <= 0:
        return x
    half = x.shape[-1] // 2
    south = torch.roll(torch.flip(x[:, :, :pad], dims=[2]), shifts=half, dims=3)
    north = torch.roll(torch.flip(x[:, :, -pad:], dims=[2]), shifts=half, dims=3)
    if sign is not None:
        s = sign.to(device=x.device, dtype=x.dtype)
        south, north = south * s, north * s
    if offset is not None:
        o = offset.to(device=x.device, dtype=x.dtype)
        south, north = south + o, north + o
    return F.pad(torch.cat([south, x, north], dim=2), (pad, pad, 0, 0), mode="circular")


def upsample_2x(x: torch.Tensor) -> torch.Tensor:
    """Bilinear upsampling (B, C, H, W) -> (B, C, 2H, 2W) that is also smooth across the poles and the date line."""
    up = F.interpolate(sphere_pad(x, 1), scale_factor=2.0, mode="bilinear", align_corners=False)
    return up[:, :, 2:-2, 2:-2]


class SphereConv(nn.Module):
    """3x3 convolution with `sphere_pad`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Create the convolution; the padding is done by hand in `forward`."""
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0)

    def forward(self, x: torch.Tensor, sign: Optional[torch.Tensor] = None, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, C_in, H, W) -> (B, C_out, H, W). `sign` and `offset` are passed to `sphere_pad`."""
        return self.conv(sphere_pad(x, 1, sign, offset))


class SphereResBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm and GELU, plus a residual connection."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        """Create both convolutions and their normalisations."""
        super().__init__()
        self.conv1, self.norm1 = SphereConv(channels, channels), nn.GroupNorm(groups, channels)
        self.conv2, self.norm2 = SphereConv(channels, channels), nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> same shape."""
        h = F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(x + self.norm2(self.conv2(h)))
