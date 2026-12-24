"""Stormer (Nguyen et al. 2024, https://arxiv.org/abs/2312.03876, https://github.com/tung-nd/stormer), patch size 2.

This is the "homogeneous" inference of the paper: the mean of three forecasts with steps of 6, 12 and 24 hours, 70 network calls to day
10. The main results of the paper use the mean of 32 selected step sequences instead, which costs more. The precision is float16
autocast, as in the released training settings; the released inference script does not set it and would run in float32, much slower.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch

from models._torch import info, load_tensors, make_compilable, plain_xformers


def load(weights: Path, device: str, compiled: bool, intervals=(6, 12, 24)):
    """See timing.py."""
    plain_xformers()
    repo = weights / "stormer"
    sys.path.append(str(repo))
    from stormer.models.hub.stormer import Stormer
    names = re.findall(r'"([a-z0-9_]+)",', (repo / "inference.py").read_text().split("variables = [")[1].split("]")[0])
    model = Stormer(in_img_size=[128, 256], variables=names, patch_size=2, hidden_size=1024, depth=24, num_heads=16, mlp_ratio=4)
    saved = load_tensors(weights / "weights/stormer/stormer_1.40625_patch_size_2.ckpt")
    model.load_state_dict({k.removeprefix("net."): v for k, v in saved.items() if k.startswith("net.")}, strict=True)
    model = model.to(device).eval()
    about = info(model, networks=1, calls=sum(240 // h for h in intervals), steps=sum(240 // h for h in intervals), grid="128x256", precision="float16")

    def constant(name: str) -> torch.Tensor:
        """One of the released normalisation files as (1, 69, 1, 1)."""
        z = np.load(repo / f"normalization_constants/{name}.npz")
        return torch.tensor(np.concatenate([z[v] for v in names]).astype("float32"), device=device).view(1, -1, 1, 1)
    mean, std, change = constant("normalize_mean"), constant("normalize_std"), {h: constant(f"normalize_diff_std_{h}") for h in intervals}
    # needed to run at all in 16 bit: PyTorch's fast attention cannot take the 8192 small attention problems that combine the variables
    combine = model.embedding.channel_agg.forward

    def combine_variables(*args, **kwargs):
        """The same attention, computed with plain matrix products."""
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return combine(*args, **kwargs)
    model.embedding.channel_agg.forward = combine_variables
    if compiled:
        make_compilable(model)
    network = torch.compile(model) if compiled else model
    start = mean + 0.1 * std * torch.randn(1, 69, 128, 256, device=device)

    @torch.no_grad()
    def forecast(members: int):
        """Daily means of the forecasts with different step lengths."""
        total = 0.0
        for hours in intervals:  # one complete forecast per step length
            x, days, length = start.expand(members, -1, -1, -1), [], torch.full((members,), hours / 10, device=device)
            for step in range(1, 240 // hours + 1):
                with torch.autocast("cuda", dtype=torch.float16):
                    y = network((x - mean) / std, names, length)
                x = x + y.float() * change[hours]
                if step * hours % 24 == 0:
                    days.append(x)
            total = total + torch.stack(days)
        yield from total / len(intervals)
    return forecast, about
