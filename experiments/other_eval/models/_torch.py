"""Small helpers for the PyTorch models."""
from __future__ import annotations

import sys
import types

import torch
import torch.nn.functional as F


def plain_xformers() -> None:
    """Stand-in for the two xformers functions that Stormer and Sonny use. PyTorch's own attention computes the same."""
    ops = types.ModuleType("xformers.ops")
    ops.unbind = torch.unbind
    ops.memory_efficient_attention = lambda q, k, v, attn_bias=None, p=0.0: F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_bias).transpose(1, 2)
    package = types.ModuleType("xformers")
    package.ops = ops
    sys.modules.update({"xformers": package, "xformers.ops": ops})


class Placeholder:
    """Stands for any object in a checkpoint that is not a tensor, such as an optimizer class."""

    def __init__(self, *args, **kwargs):
        """Accept anything."""

    def __setstate__(self, state):
        """Forget the content."""


def load_tensors(path) -> dict:
    """The "state_dict" of a checkpoint. Other objects in the file become placeholders, so that the file cannot run code."""
    found = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    with torch.serialization.safe_globals([(Placeholder, name) for name in found]):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]


def make_compilable(model: torch.nn.Module) -> None:
    """Two changes to the input layer that Stormer and Sonny share, only for torch.compile. The forecasts stay the same.

    1. The positions of the variables are Python numbers. As numbers on the GPU, they split the compiled program into many parts.
    2. The attention that combines the variables is written out. It consists of thousands of small problems, more than PyTorch's fast
       attention can take in one call, and the compiled program stops with an error.
    """
    for layer in [m for m in model.modules() if hasattr(m, "get_var_ids")]:  # Sonny has two such layers
        def combine(query, key, value, attention=layer.channel_agg):
            """The same as `attention(query, key, value)` for key = value, without the weights that nobody uses."""
            split = lambda x: x.unflatten(-1, (attention.num_heads, -1)).transpose(1, 2)
            q, k, v = (split(F.linear(x, w, b)) for x, w, b in zip((query, key, value), attention.in_proj_weight.chunk(3), attention.in_proj_bias.chunk(3)))
            weights = torch.softmax(q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5, dim=-1)
            return attention.out_proj((weights @ v).transpose(1, 2).flatten(2)), None
        layer.channel_agg.forward = combine
        layer.get_var_ids = lambda names, device, positions=layer.channel_map: [positions[n] for n in names]


def info(model: torch.nn.Module, **more) -> dict:
    """Common entries of the description of a model."""
    return {"parameters": sum(p.numel() for p in model.parameters()), "torch": torch.__version__, "wait": torch.cuda.synchronize, **more}
