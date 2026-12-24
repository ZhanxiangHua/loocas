"""Stormer (Nguyen et al. 2024, https://arxiv.org/abs/2312.03876, https://github.com/tung-nd/stormer), patch size 2.

This is the "homogeneous" inference of the paper: the mean of three forecasts with steps of 6, 12 and 24 hours, 70 network calls to day
10. The main results of the paper use the mean of 32 selected step sequences instead, which costs more. The released
inference script runs in float32. It was trained in 16 bit.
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
    about = info(model, networks=1, calls=sum(240 // h for h in intervals), steps=sum(240 // h for h in intervals), grid="128x256", precision="float32")

    def constant(name: str) -> torch.Tensor:
        """One of the released normalisation files as (1, 69, 1, 1)."""
        z = np.load(repo / f"normalization_constants/{name}.npz")
        return torch.tensor(np.concatenate([z[v] for v in names]).astype("float32"), device=device).view(1, -1, 1, 1)
    mean, std, change = constant("normalize_mean"), constant("normalize_std"), {h: constant(f"normalize_diff_std_{h}") for h in intervals}
    if compiled:
        make_compilable(model)
    network = torch.compile(model) if compiled else model
    start = mean + 0.1 * std * torch.randn(1, 69, 128, 256, device=device)

    @torch.no_grad()
    def average(begin: torch.Tensor) -> torch.Tensor:
        """Daily means of the forecasts with different step lengths: (day, start, variable, lat, lon) in physical units."""
        members = len(begin)
        total = 0.0
        for hours in intervals:  # one complete forecast per step length
            x, days, length = begin, [], torch.full((members,), hours / 10, device=device)
            for step in range(1, 240 // hours + 1):
                x = x + network((x - mean) / std, names, length) * change[hours]
                if step * hours % 24 == 0:
                    days.append(x)
            total = total + torch.stack(days)
        return total / len(intervals)

    def forecast(members: int):
        """For timing.py: `members` equal starts."""
        yield from average(start.expand(members, -1, -1, -1))
    forecast.average, forecast.names = average, names  # for skill.py
    return forecast, about
