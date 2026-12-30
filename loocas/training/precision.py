"""Training in float32 with attention, and the inside of the convolution blocks, in bfloat16. And torch.compile for the blocks.

In bfloat16, the gradient of a trained network has an error that does not average out over batches
(experiments/convnext_loop/precision_check.py): 108% of the gradient over 64 starts, against 33% with this mixture, which takes about 9%
more time. Forecasts stay in bfloat16: they lose less than 0.15% on average.

The convolution blocks work on 32,768 points with up to 768 channels. In float32, they need more than the 40 GB of a GPU. Their input,
output and the sum of the two are float32.
"""
from __future__ import annotations

import torch

from loocas.model.grid_state import ConvBlock
from loocas.model.layers import Block


def full(x):
    """Tensors in float32, also inside tuples. Times stay in float64."""
    if isinstance(x, torch.Tensor):
        return x.float() if x.is_floating_point() and x.dtype != torch.float64 else x
    return tuple(full(y) for y in x) if isinstance(x, tuple) else x


def in_precision(f, bf16: bool):
    """`f`, always in bfloat16 autocast or always in float32."""
    def g(*args, **kwargs):
        """Call `f` in the chosen precision."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            return f(*args, **kwargs) if bf16 else f(*[full(a) for a in args], **kwargs)
    return g


def train_in_float32(model: torch.nn.Module) -> None:
    """Training passes of `model` use float32 except in attention and convolution blocks.

    Passes without gradients keep the precision of the caller. Call this before compiling.
    """
    for m in model.modules():
        if isinstance(m, Block):
            m._attention = in_precision(m._attention, True)
        elif isinstance(m, ConvBlock):
            m.forward = in_precision(m.forward, True)
    usual, float32 = model.forward, in_precision(model.forward, False)
    model.forward = lambda *args, **kwargs: (float32 if model.training and torch.is_grad_enabled() else usual)(*args, **kwargs)


def compile_blocks(model: torch.nn.Module) -> None:
    """Compile the Transformer and the convolution blocks, one version for every pass, batch size and kind of step.

    Beyond its limits PyTorch would stop using compiled code, also between a step and its recomputation, which then fails.
    """
    config = torch._dynamo.config
    config.cache_size_limit, config.recompile_limit, config.accumulated_recompile_limit = 64, 512, 4096
    for m in model.modules():
        if isinstance(m, Block):
            m._run = torch.compile(m._run, dynamic=False)
        elif isinstance(m, ConvBlock):
            m.compile(dynamic=False)                      # in place, so the names of the weights stay the same
