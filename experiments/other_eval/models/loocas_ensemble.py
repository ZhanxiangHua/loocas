"""Loocas, ensemble model. 13 steps to day 10. The weights are part of this repository."""
from __future__ import annotations

from pathlib import Path

import torch

from loocas.config import steps_to
from loocas.model.checkpoint import load_model
from loocas.rollout import past_hours, rollout
from models._torch import info

ROOT = Path(__file__).resolve().parents[3]


def load(weights: Path, device: str, compiled: bool, kind: str = "ensemble", turbo: bool = False):
    """See timing.py."""
    model, norm = load_model(ROOT / f"checkpoints/loocas-{kind}.safetensors", torch.device(device))
    steps, t0 = steps_to(240), torch.tensor([438288.0], dtype=torch.float64, device=device)
    observed = {h: norm.denormalize(0.1 * torch.randn(1, 69, 128, 256, device=device)) for h in past_hours(steps)}
    about = info(model, networks=1, calls=len(steps), steps=len(steps), grid="128x256", precision="bfloat16")
    if turbo:
        from loocas.inference.turbo.engine import TurboEngine
        engine = TurboEngine(model, norm)
        run = lambda states, t0, members: engine.run(states, t0[:1], steps, members, torch.Generator(device).manual_seed(0))
    else:
        network = torch.compile(model) if compiled else model
        run = lambda states, t0, members: rollout(network, norm, states, t0, steps, members, generator=torch.Generator(device).manual_seed(0))

    def forecast(members: int):
        """An ensemble from one start. The deterministic model runs a batch of `members` starts instead."""
        states, noisy = (observed, members) if kind == "ensemble" else ({h: x.expand(members, -1, -1, -1) for h, x in observed.items()}, 0)
        with torch.no_grad():
            for lead, state, *_ in run(states, t0 if kind == "ensemble" else t0.expand(members), noisy):  # one state per step
                yield state
    return forecast, about
