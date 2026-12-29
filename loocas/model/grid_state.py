"""The loop's second state: features at full resolution, refined by ConvNeXt blocks in every pass.

Attention works on tokens of 2x2 grid cells and exchanges information over the whole globe. The state here keeps every single grid cell
and exchanges information between neighbours. The two states meet in every pass.

Where the ideas come from:
  * ConvNeXt blocks: Liu et al. 2022, https://arxiv.org/abs/2201.03545.
  * repeating them with shared weights: Looped ConvNeXt, https://arxiv.org/abs/2612.37755.
  * New here: every pass has its own 7x7 filters and only the channel mixing is shared; two loop states of different resolution that
    exchange in every pass.
All code in this file is our own.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

from loocas.model.layers import LowRankAdaLN, init_weight, rms_norm
from loocas.model.sphere import sphere_pad

EXPANSION, MODULATION_RANK = 4, 16


class ConvBlock(nn.Module):
    """7x7 filter for every channel, then a wider channel mix. Step length and loop depth enter as in the Transformer block (adaLN).

    The mixing layers are nn.Linear and not 1x1 convolutions, because `training/optim.py` gives only 2-D matrices to Muon.
    """

    def __init__(self, width: int, condition: int, passes: int, expansion: int = EXPANSION) -> None:
        """`condition`: size of the conditioning vector. `passes`: number of loop passes, each with its own filters."""
        super().__init__()
        self.kernels = nn.Parameter(torch.empty(passes, width, 1, 7, 7))
        self.mix_in, self.mix_out = nn.Linear(width, expansion * width), nn.Linear(expansion * width, width)
        self.modulation = LowRankAdaLN(condition, MODULATION_RANK, 3 * width)
        self.gate = nn.Parameter(torch.empty(width))
        self.reset()

    def reset(self) -> None:
        """Initial weights, as in the rest of the network."""
        for w in (self.kernels, self.mix_in.weight, self.mix_out.weight):
            init_weight(w)
        nn.init.zeros_(self.mix_in.bias)
        nn.init.zeros_(self.mix_out.bias)
        nn.init.constant_(self.gate, 0.1)
        self.modulation.reset()

    def forward(self, x: torch.Tensor, c: torch.Tensor, r: int) -> torch.Tensor:
        """(B, H, W, C) -> same shape, in pass r."""
        shift, scale, gate = self.modulation(c)[:, None, None].chunk(3, dim=-1)
        h = F.conv2d(sphere_pad(x.permute(0, 3, 1, 2), 3), self.kernels[r].to(dtype=x.dtype), groups=x.shape[-1]).permute(0, 2, 3, 1)
        h = F.layer_norm(h, (h.shape[-1],), eps=1e-6) * (1 + scale) + shift
        return x + (self.gate + gate) * self.mix_out(F.gelu(self.mix_in(h)))


def exchange(grid: torch.Tensor, z: torch.Tensor, up: nn.Linear, down: nn.Linear, blocks: nn.ModuleList, repeats: int, c: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pass r at full resolution: tokens -> grid, convolution blocks, grid -> tokens. Returns both states."""
    b, h, w, _ = grid.shape
    grid = grid + F.pixel_shuffle(up(z).transpose(1, 2).reshape(b, -1, h // 2, w // 2), 2).permute(0, 2, 3, 1)
    for _ in range(repeats):
        for block in blocks:  # the same blocks in every repeat
            grid = block(grid, c, r)
    grid = rms_norm(grid)
    return grid, z + down(F.pixel_unshuffle(grid.permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2))
