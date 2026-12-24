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
        pass

    def __setstate__(self, state):
        pass


def load_tensors(path) -> dict:
    """The "state_dict" of a checkpoint. Other objects in the file become placeholders, so that the file cannot run code."""
    found = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    with torch.serialization.safe_globals([(Placeholder, name) for name in found]):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]


def info(model: torch.nn.Module, **more) -> dict:
    """Common entries of the description of a model."""
    return {"parameters": sum(p.numel() for p in model.parameters()), "torch": torch.__version__, "wait": torch.cuda.synchronize, **more}
