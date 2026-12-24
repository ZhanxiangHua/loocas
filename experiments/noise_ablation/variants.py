"""Variants of the noise layers of Loocas-ENS. They are made from the released network, whose code stays unchanged.

released      one spatial scale, no memory, with the state gate
three_scales  the three fields that the loop mixes have different scales: 1,050-2,500, 350-900 and 150-350 km
memory        noise persists from one forecast step to the next, R_t = rho R_(t-1) + sqrt(1 - rho^2) e_t with a learned rho per field that
              starts at 0.6, and every member keeps its style vector. The idea comes from the SPPT scheme of ECMWF
no_gate       the state gate stays at 1
per_cell      independent noise in every grid cell, as in SDL (https://arxiv.org/abs/2512.18815), instead of smooth fields

Names can be joined: `three_scales+memory` is the first design of Loocas-ENS.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors import safe_open
from torch import nn

from loocas.config import ModelConfig
from loocas.data.stats import Normalizer
from loocas.model.network import Loocas
from loocas.model.noise import SphereNoise, draw_style, pairs

NAMES = ("released", "three_scales", "memory", "no_gate", "per_cell")
SCALES = ((6.0, 2.5), (18.0, 2.0), (40.0, 1.5))  # Matern (tau, alpha), from large to small


class CellNoise(nn.Module):
    """Stands in for SphereNoise: variance 1 and no relation between cells."""

    def __init__(self, rows: int, columns: int) -> None:
        """Size of the grid."""
        super().__init__()
        self.rows, self.columns = rows, columns
        self.register_buffer("where", torch.zeros(()), persistent=False)  # knows the device

    def forward(self, members: int, starts: int, channels: int, paired: bool, generator=None) -> torch.Tensor:
        """The same shape and the same pairs as SphereNoise."""
        shape = ((members + 1) // 2 if paired else members, starts, channels, self.rows, self.columns)
        x = torch.randn(shape, device=self.where.device, dtype=torch.float32, generator=generator)
        return pairs(x, members, -1.0) if paired else x


class Memory:
    """The noise of the current forecast, by the start time of each step. Steps that are recomputed in the backward pass find the same past."""

    def __init__(self, model: Loocas) -> None:
        """Watch the clock of the forecast and add memory to both noise layers."""
        self.now, self.kept = 0.0, []
        model.register_forward_pre_hook(self.look_at_clock)
        self.attach(model.loop_noise, model.loop_noise.components)
        self.attach(model.grid_noise, 1)

    def look_at_clock(self, model: nn.Module, inputs: tuple) -> None:
        """The fourth argument of the network is the time of the state."""
        self.now = float(inputs[3][0])

    def clear(self) -> None:
        """A new forecast begins."""
        for kept in self.kept:  # one record per noise layer
            kept.clear()

    def attach(self, layer: nn.Module, fields: int) -> None:
        """Replace `layer.draw` by one that continues the noise of the step before."""
        fresh, kept = layer.draw, {}
        layer.rho = nn.Parameter(torch.full((fields,), 0.4055))  # sigmoid = 0.6
        self.kept.append(kept)

        def draw(members, starts, paired, generator, dtype):
            """New noise, mixed with that of the latest earlier step if there is one."""
            noise, style = fresh(members, starts, paired, generator, torch.float32)
            earlier = [t for t in kept if t < self.now]
            if earlier:
                old, style = kept[max(earlier)]
                rho = torch.sigmoid(layer.rho).clamp(max=0.99).view(-1, 1, 1, 1)
                noise = rho * old + torch.sqrt(1 - rho * rho) * noise
            kept[self.now] = noise.detach(), style
            return noise.to(dtype=dtype), style.to(dtype=dtype)
        layer.draw = draw


def split(variant: str) -> set:
    """The parts of a variant name."""
    parts = set(variant.split("+"))
    assert parts <= set(NAMES), f"unknown variant {variant}, choose from {NAMES}"
    return parts - {"released"}


def apply(model: Loocas, variant: str) -> Loocas:
    """Change the noise layers of a network in place, before it goes to the GPU."""
    parts, loop = split(variant), model.loop_noise
    model.memory = None
    if "three_scales" in parts and "per_cell" not in parts:
        assert loop.components == len(SCALES)
        loop.noises = nn.ModuleList(SphereNoise(loop.noise.rows, loop.noise.columns, *scale) for scale in SCALES)

        def draw(members, starts, paired, generator, dtype):
            """As LoopNoise.draw, with one scale per field."""
            fields = [n(members, starts, loop.channels, paired, generator).flatten(0, 1).flatten(2).transpose(1, 2) for n in loop.noises]
            style = draw_style(loop.style_dim, members, starts, paired, fields[0].device, generator)
            return torch.stack(fields).to(dtype=dtype), style.to(dtype=dtype)
        loop.draw = draw
    if "per_cell" in parts:
        for layer in (loop, model.grid_noise):  # in the loop and in the decoder
            layer.noise = CellNoise(layer.noise.rows, layer.noise.columns)
    if "memory" in parts:
        model.memory = Memory(model)
    return model


def freeze(model: Loocas, variant: str, several_steps: bool) -> None:
    """Parameters that a variant does not train: the gate if there is none, and the memory while training on single steps."""
    if "no_gate" in split(variant):
        for name, p in model.named_parameters():  # both noise layers
            if name.startswith(("loop_noise.gate", "grid_noise.gate")):
                p.requires_grad_(False)
    if model.memory is not None:
        model.loop_noise.rho.requires_grad_(several_steps)
        model.grid_noise.rho.requires_grad_(several_steps)


def load(path: Path | str, device: torch.device | str, variant: str) -> Tuple[Loocas, Normalizer]:
    """As loocas.model.checkpoint.load_model, for a released model or for one that was trained as this variant."""
    with safe_open(str(path), framework="pt") as f:
        config = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(f.metadata()["config"]).items()}
        tensors: Dict[str, torch.Tensor] = {k: f.get_tensor(k) for k in f.keys()}
    norm = Normalizer({k.removeprefix("stats."): v for k, v in tensors.items() if k.startswith("stats.")})
    model = apply(Loocas(ModelConfig(**config)), variant)
    missing, unknown = model.load_state_dict({k: v for k, v in tensors.items() if not k.startswith("stats.")}, strict=False)
    assert not unknown and all(k.endswith(".rho") for k in missing), f"{path} does not fit the variant {variant}: {missing} {unknown}"
    if "no_gate" in split(variant):
        for layer in (model.loop_noise, model.grid_noise):  # 1 + tanh(0) = 1
            nn.init.zeros_(layer.gate_up.weight)
            nn.init.zeros_(layer.gate_up.bias)
    model.set_normalization(norm.arrays["state_mean"], norm.arrays["state_std"])
    return model.to(device).eval(), norm.to(device)
