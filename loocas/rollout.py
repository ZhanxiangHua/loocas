"""Chains single steps of the network into a forecast. Used by training, evaluation and inference alike."""
from __future__ import annotations

from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.checkpoint import checkpoint

from loocas.data.stats import Normalizer
from loocas.model.network import Loocas


def past_hours(steps: Sequence[Tuple[int, int]]) -> List[int]:
    """Observed times a forecast needs, in hours relative to the start (for example [-12, 0]).

    A step of length dt also uses the change over the dt hours before it.
    """
    return sorted({0} | {lead - 2 * dt for dt, lead in steps if lead - 2 * dt < 0})


def rollout(model: Loocas, norm: Normalizer, observed: Mapping[int, torch.Tensor], t0_hours: torch.Tensor, steps: Sequence[Tuple[int, int]], members: int = 0,
            paired: bool = False, generator: Optional[torch.Generator] = None, grad_from: int = 0, keep_last: int = 0) -> Iterator[Tuple[int, torch.Tensor, torch.Tensor]]:
    """Run a forecast and yield (lead time in hours, physical state, normalised state) after every step.

    observed    physical ERA5 states (B, 69, H, W) for every entry of `past_hours(steps)`
    t0_hours    (B,) start times in hours since 1970-01-01 00 UTC
    steps       (step length, lead time) pairs, see loocas.config.STEPS
    members     0: deterministic forecasts of B starts. M: an ensemble of M members for one start (B = 1)
    grad_from   steps before this one run without gradients
    keep_last   the last steps keep their activations in memory; earlier ones are recomputed in the backward pass
    """
    spread = (lambda a: a.expand(members, -1, -1, -1)) if members else (lambda a: a)
    history: Dict[int, torch.Tensor] = {h: spread(observed[h]) for h in past_hours(steps)}
    x = norm.normalize(history[0])
    batch, now = x.shape[0], 0
    t0 = t0_hours.expand(batch) if members else t0_hours
    for i, (dt, lead) in enumerate(steps):               # one network call per forecast step
        with_grad = torch.is_grad_enabled() and i >= grad_from
        recompute = with_grad and i < len(steps) - keep_last
        with torch.set_grad_enabled(with_grad):
            change = norm.normalize_change(history[now] - history[now - dt], dt)
            step_hours, time = torch.full((batch,), float(dt), device=x.device), t0 + float(now)

            def step(x_: torch.Tensor, change_: torch.Tensor, step_hours=step_hours, time=time, recompute=recompute) -> torch.Tensor:
                """The network in bfloat16. Cast weights are not cached when the step will be recomputed."""
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x_.is_cuda, cache_enabled=not recompute):
                    return model(x_, change_, step_hours, time, members=members, paired=paired, generator=generator)

            prediction = checkpoint(step, x, change, use_reentrant=False) if recompute else step(x, change)
            x = norm.advance(x, prediction, dt)
            physical = norm.denormalize(x)
        history[lead], now = physical, lead
        for h in [h for h in history if h < lead - 24]:  # no later step looks back more than 24 hours
            del history[h]
        yield lead, physical, x
