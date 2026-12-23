"""Optimiser, learning-rate schedule and weight averaging.

Where the ideas come from:
  * Muon for the weight matrices, AdamW for the rest: Muon (Jordan et al. 2024, https://github.com/KellerJordan/Muon) with the
    learning-rate matching of Moonshot (https://arxiv.org/abs/2502.16982); the same split is used by U-Cast
    (https://arxiv.org/abs/2604.09041) and Sonny-ENS (https://arxiv.org/abs/2611.01614).
  * constant rate followed by a 1 - sqrt decay: Haegele et al. 2024 (https://arxiv.org/abs/2405.18392).
"""
from __future__ import annotations

import contextlib
import math
from typing import Dict, Iterator

import torch
import torch.distributed as dist
from torch import nn

NOT_MUON = ("loop_noise.", "grid_noise.", "step_embedder.", "depth_embedder.", "location_embed.")


class Optimizer:
    """`torch.optim.Muon` for the matrices inside the Transformer and `torch.optim.AdamW` for everything else."""

    def __init__(self, model: nn.Module, use_muon: bool = True) -> None:
        """Sorts the trainable parameters. Convolutions, 3-D LoRA tensors, noise layers and embeddings go to AdamW."""
        muon, decay, no_decay = [], [], []
        for name, p in model.named_parameters():  # every parameter goes to exactly one group
            if not p.requires_grad:
                continue
            if use_muon and p.ndim == 2 and min(p.shape) >= 8 and not name.startswith(NOT_MUON):
                muon.append(p)
            elif p.ndim >= 2 and "norm" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        self.parameters = muon + decay + no_decay
        groups = [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}]
        self.parts = [torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.95), eps=1e-8, fused=self.parameters[0].is_cuda)]
        if muon:
            self.parts.append(torch.optim.Muon(muon, weight_decay=0.05, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw"))

    def step(self, lr: float, max_norm: float) -> float:
        """Average the gradients over all GPUs, limit their norm and update. Returns the norm.

        A step with a gradient that is not finite is skipped on all GPUs.
        """
        grads = [p.grad for p in self.parameters if p.grad is not None]
        if dist.is_initialized():  # one large message instead of hundreds of small ones
            flat = torch.cat([g.reshape(-1) for g in grads])
            dist.all_reduce(flat)
            flat /= dist.get_world_size()
            # copy the averages back into the single gradients
            for g, part in zip(grads, flat.split([g.numel() for g in grads])):
                g.copy_(part.view_as(g))
        norm = float(nn.utils.clip_grad_norm_(self.parameters, max_norm))
        if math.isfinite(norm):
            # the optimisers for matrices (Muon) and for all other weights (AdamW)
            for part in self.parts:
                # set the learning rate of this update
                for group in part.param_groups:
                    group["lr"] = lr
                part.step()
        # clear the gradients for the next update
        for part in self.parts:
            part.zero_grad(set_to_none=True)
        return norm

    def state_dict(self) -> list:
        """For resuming."""
        return [part.state_dict() for part in self.parts]

    def load_state_dict(self, state: list) -> None:
        """Counterpart of `state_dict`."""
        # one saved state per optimiser
        for part, s in zip(self.parts, state):
            part.load_state_dict(s)


def learning_rate(step: int, steps: int, peak: float, final: float, warmup: int, decay: float, start: float = 0.0, shape: str = "sqrt") -> float:
    """Rate of update `step` (0, 1, ...): linear warm-up from `start`, constant, then a decay over the last `decay` share of the stage.

    `shape`: "sqrt" for 1 - sqrt(progress), which falls fast at first; "cosine" for half a cosine wave.
    """
    if step < warmup:
        return start + (peak - start) * (step + 1) / warmup
    begin = max(warmup, steps - round(decay * steps))
    if step < begin or decay <= 0:
        return peak
    progress = min(1.0, (step - begin) / max(1, steps - begin))
    fall = 1.0 - math.sqrt(progress) if shape == "sqrt" else 0.5 * (1.0 + math.cos(math.pi * progress))
    return final + (peak - final) * fall


class AverageWeights:
    """Exponential moving average (EMA) of the trainable weights. Validation and saved models use the average."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        """Starts from the current weights. The decay is smaller during the first updates."""
        self.decay, self.updates = decay, 0
        self.names, self.parameters = map(list, zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad]))
        self.average = [p.detach().clone() for p in self.parameters]

    @torch.no_grad()
    def update(self) -> None:
        """Call once after every optimiser step."""
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        torch._foreach_lerp_(self.average, [p.detach() for p in self.parameters], 1.0 - decay)

    @contextlib.contextmanager
    def applied(self) -> Iterator[None]:
        """Inside `with ema.applied():` the model uses the averaged weights."""
        current = [p.detach().clone() for p in self.parameters]
        with torch.no_grad():
            torch._foreach_copy_(self.parameters, self.average)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.parameters, current)

    def state_dict(self) -> Dict:
        """For resuming."""
        return {"updates": self.updates, "average": dict(zip(self.names, self.average))}

    def load_state_dict(self, state: Dict) -> None:
        """Counterpart of `state_dict`."""
        self.updates = state["updates"]
        with torch.no_grad():
            torch._foreach_copy_(self.average, [state["average"][n].to(p) for n, p in zip(self.names, self.parameters)])
