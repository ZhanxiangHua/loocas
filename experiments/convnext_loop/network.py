"""The variants of the experiment. The best one, AC, has become Loocas.

    loocas   the first version of Loocas: attention blocks only
    B        core block B is two ConvNeXt blocks on the tokens, run three times in every pass, instead of attention
    AC       A: the loop has a second state at full resolution, with two ConvNeXt blocks that run three times in every pass
             C: a smaller LoRA and smaller step and depth embedders, which pay for A
    ABC      all of them

A and C are part of the package (loocas/model/grid_state.py, `ModelConfig`), so only B is defined here.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from loocas.config import ATTENTION_ONLY, ModelConfig
from loocas.model.grid_state import ConvBlock
from loocas.model.network import Loocas

VARIANTS = ("loocas", "B", "AC", "ABC")


class TokenConvolutions(nn.Module):
    """Takes the place of core block B. The coda, which reuses B in Loocas, reuses block A with the coda's LoRA."""

    def __init__(self, width: int, passes: int, rows: int, core_a: nn.Module) -> None:
        """`rows`: number of token rows."""
        super().__init__()
        self.blocks, self.rows, self.r = nn.ModuleList(ConvBlock(width, width, passes, 3) for _ in range(2)), rows, 0
        self.core_a = (core_a,)                          # in a tuple, so that its weights are not registered twice

    def loop_pass(self, x: torch.Tensor, c: torch.Tensor, *_) -> Tuple[torch.Tensor, None]:
        """Called like `Block.loop_pass`, but there are no keys and values. The network sets `r` before."""
        b, n, d = x.shape
        x = x.reshape(b, self.rows, -1, d)
        for _ in range(3):
            for block in self.blocks:  # the same blocks in every repeat
                x = block(x, c, self.r)
        return x.reshape(b, n, d), None

    def end_pass(self, *args) -> torch.Tensor:
        """The coda."""
        return self.core_a[0].end_pass(*args)


class Network(Loocas):
    """Loocas with convolutions on the tokens in the place of core block B. The number of loops is fixed, because every pass has its own filters."""

    def __init__(self, config: ModelConfig) -> None:
        """Replace the block of the finished network."""
        super().__init__(config)
        self.core_b = TokenConvolutions(config.width, config.loops, self.rows, self.core_a)

    def _loop_pass(self, r: int, *args) -> Tuple[torch.Tensor, tuple]:
        """Tell the block which filters to use."""
        self.core_b.r = r
        return super()._loop_pass(r, *args)


def build(variant: str, **size) -> Loocas:
    """A new network. `size`: other values of `ModelConfig`, used for small test networks."""
    assert variant in VARIANTS, variant
    if "C" not in variant:
        size = {**ATTENTION_ONLY, **size}
    return (Network if "B" in variant else Loocas)(ModelConfig(**size))
