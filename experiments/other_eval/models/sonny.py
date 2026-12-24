"""Sonny (Cheon 2026, https://arxiv.org/abs/2603.21284, https://github.com/jmj2316/Sonny).

The scores in the paper are means of three forecasts with steps of 6, 12 and 24 hours: 40 + 20 + 10 = 70 network calls to day 10.
Released precision: float16 autocast.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from models._torch import info, make_compilable, plain_xformers


def load(weights: Path, device: str, compiled: bool, intervals=(6, 12, 24)):
    """See timing.py."""
    from safetensors.torch import load_file
    plain_xformers()
    sys.path.append(str(weights / "sonny_github"))
    from networks.sonny import Sonny
    released = weights / "sonny_hf"
    settings = json.loads((released / "config.json").read_text())["init_args"]
    names = settings["variables"]
    model = Sonny(**settings)
    model.load_state_dict(load_file(str(released / "sonny_final.safetensors")), strict=True)
    model = model.to(device).eval()
    about = info(model, networks=1, calls=sum(240 // h for h in intervals), steps=sum(240 // h for h in intervals), grid="120x240", precision="float16")

    def constant(name: str) -> torch.Tensor:
        """One of the released normalisation files as (1, 69, 1, 1)."""
        z = np.load(released / f"normalization/{name}.npz")
        return torch.tensor(np.concatenate([z[v] for v in names]).astype("float32"), device=device).view(1, -1, 1, 1)
    mean, std, change = constant("normalize_mean"), constant("normalize_std"), {h: constant(f"normalize_diff_std_{h}") for h in intervals}
    if compiled:
        make_compilable(model)
    network, start = torch.compile(model) if compiled else model, mean + 0.1 * std * torch.randn(1, 69, 120, 240, device=device)

    @torch.no_grad()
    def average(begin: torch.Tensor) -> torch.Tensor:
        """Daily means of the forecasts with different step lengths: (day, start, variable, lat, lon) in physical units."""
        members, total = len(begin), 0.0
        for hours in intervals:  # one complete forecast per step length
            x, days, length = begin, [], torch.full((members,), hours / 10, device=device)
            for step in range(1, 240 // hours + 1):
                with torch.autocast("cuda", dtype=torch.float16):
                    y = network((x - mean) / std, names, length)
                x = x + y.float() * change[hours]
                if step * hours % 24 == 0:
                    days.append(x)
            total = total + torch.stack(days)
        return total / len(intervals)

    def forecast(members: int):
        """For timing.py: `members` equal starts."""
        yield from average(start.expand(members, -1, -1, -1))
    forecast.average, forecast.names = average, names  # for skill.py
    return forecast, about
