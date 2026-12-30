"""Random noise on the sphere, and the two places where Loocas adds it to make an ensemble.

Where the ideas come from:
  * Adding noise as `factor * noise * style * gain` inside a trained deterministic network: Stochastic Decomposition
    Layers (SDL), Schreck et al. 2025, https://arxiv.org/abs/2512.18815, code in https://github.com/NCAR/miles-credit.
  * Smooth Gaussian fields on the sphere with a Matern spectrum: NVIDIA Earth2Studio, perturbation/spherical.py,
    https://github.com/NVIDIA/earth2studio. The transform below is our own plain PyTorch code.
  * New here: the noise is added inside the shared loop, so one small module acts at every pass. How strongly it acts
    depends on the loop depth, the step length and, through a gate, on the state of the atmosphere.

Every forecast step draws new noise. There is no memory from one step to the next.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from loocas.model.layers import init_weight


def legendre_table(rows: int, degrees: int) -> np.ndarray:
    """Orthonormal associated Legendre functions P[l, m, row] at the cell centres, in float64 (zero for m > l).

    Normalised so that P[l, 0]^2 + 2 * sum_m P[l, m]^2 = (2 l + 1) / (4 pi) at every latitude.
    """
    lat = -90.0 + (np.arange(rows, dtype=np.float64) + 0.5) * (180.0 / rows)
    x, s = np.cos(np.deg2rad(90.0 - lat)), np.sin(np.deg2rad(90.0 - lat))
    p = np.zeros((degrees, degrees, rows))
    p[0, 0] = 1.0 / math.sqrt(4.0 * math.pi)
    for m in range(1, degrees):                          # diagonal l = m
        p[m, m] = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * s * p[m - 1, m - 1]
    for m in range(degrees - 1):                         # first off-diagonal l = m + 1
        p[m + 1, m] = math.sqrt(2.0 * m + 3.0) * x * p[m, m]
    for m in range(degrees - 2):                         # all higher degrees from the two below
        for l in range(m + 2, degrees):
            d = float(l * l - m * m)
            a = math.sqrt((4.0 * l * l - 1.0) / d)
            b = math.sqrt(((2.0 * l + 1.0) * ((l - 1) ** 2 - m * m)) / ((2.0 * l - 3.0) * d))
            p[l, m] = a * x * p[l - 1, m] - b * p[l - 2, m]
    return p


def matern_spectrum(tau: float, alpha: float, degrees: int) -> np.ndarray:
    """Amplitude per degree l of a field with covariance (tau^2 - Laplacian)^-alpha, scaled to variance 1 at every point.

    A larger `tau` gives a shorter correlation length; a larger `alpha` gives a smoother field.
    """
    l = np.arange(degrees, dtype=np.float64)
    power = np.where(l > 0.0, (l * (l + 1.0) + tau * tau) ** (-alpha), 0.0)
    variance = float(np.sum((2.0 * l + 1.0) / (4.0 * math.pi) * power))
    return np.sqrt(power / variance)


def pairs(draw: torch.Tensor, members: int, sign: float) -> torch.Tensor:
    """Turn ceil(members / 2) draws into `members`: 0 and 1 share a draw, 2 and 3 the next one, and so on.

    The second member of a pair gets `sign` times the draw. With an odd number, the last draw is used once.
    """
    n = members // 2
    twins = torch.stack([draw[:n], sign * draw[:n]], dim=1).flatten(0, 1)
    return torch.cat([twins, draw[n:]], dim=0) if members % 2 else twins


class SphereNoise(nn.Module):
    """Draws smooth Gaussian fields with mean 0 and variance 1 at every point of the globe, also at the poles."""

    def __init__(self, rows: int, columns: int, tau: float, alpha: float) -> None:
        """Tabulate the Legendre functions and the Matern spectrum for a (rows, columns) grid."""
        super().__init__()
        self.rows, self.columns = rows, columns
        spectrum = torch.from_numpy(matern_spectrum(tau, alpha, rows).astype(np.float32))
        order_scale = torch.full((rows,), np.float32(1.0 / math.sqrt(2.0)))        # real and imaginary part share the variance
        order_scale[0] = 1.0
        self.register_buffer("legendre", torch.from_numpy(legendre_table(rows, rows).astype(np.float32)), persistent=False)
        self.register_buffer("amplitude", torch.tril(spectrum[:, None] * order_scale[None, :]), persistent=False)

    def forward(self, members: int, starts: int, channels: int, paired: bool, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """(members, starts, channels, rows, columns). With `paired`, members 2k and 2k + 1 get opposite fields."""
        n = self.rows
        draws = (members + 1) // 2 if paired else members
        with torch.amp.autocast(self.legendre.device.type, enabled=False):
            shape = (draws, starts, channels, n, n)
            real = torch.randn(shape, device=self.legendre.device, dtype=torch.float32, generator=generator)
            imag = torch.randn(shape, device=self.legendre.device, dtype=torch.float32, generator=generator)
            if paired:
                real, imag = pairs(real, members, -1.0), pairs(imag, members, -1.0)
            imag[..., 0] = 0.0                            # the zonal mean of a real field is real
            real = torch.einsum("ebclm,lmh->ebchm", real * self.amplitude, self.legendre)
            imag = torch.einsum("ebclm,lmh->ebchm", imag * self.amplitude, self.legendre)
            missing = self.columns // 2 + 1 - n           # the short waves the grid could hold but the noise does not have
            if missing > 0:
                real, imag = F.pad(real, (0, missing)), F.pad(imag, (0, missing))
            return torch.fft.irfft(torch.complex(real, imag), n=self.columns, dim=-1, norm="forward")


def draw_style(dim: int, members: int, starts: int, paired: bool, device: torch.device, generator: Optional[torch.Generator]) -> torch.Tensor:
    """One random vector per member, (members * starts, dim). Paired members share it, so that their noise cancels exactly."""
    z = torch.randn(((members + 1) // 2 if paired else members, starts, dim), device=device, dtype=torch.float32, generator=generator)
    return (pairs(z, members, 1.0) if paired else z).reshape(members * starts, dim)


class LoopNoise(nn.Module):
    """Noise added to the tokens after every loop pass:

        factor * lift(noise) * style(member) * gain(depth, step length) * gate(state)

    All passes of a step see the same three independent draws of one spatial scale; the loop depth decides how they are mixed.
    The gains start at zero, so before ensemble training the model is exactly the deterministic one.
    """

    def __init__(self, width: int, centers: torch.Tensor, rows: int, columns: int, channels: int, components: int, style_dim: int,
                 gate_rank: int, factor: float, spectrum: Tuple[float, float]) -> None:
        """`centers`: depths of the basis functions; `components`: number of independent draws that are mixed."""
        super().__init__()
        self.channels, self.components, self.style_dim, self.factor = channels, components, style_dim, factor
        self.strength = 1.0                               # multiplies the noise at run time; 1 = as trained, 0 = none
        n = len(centers)
        self.noise = SphereNoise(rows, columns, *spectrum)
        self.component_logits = nn.Parameter(torch.zeros(n, components))
        self.noise_proj = nn.Linear(channels, width, bias=False)
        self.style_proj = nn.Linear(style_dim, width)
        self.depth_gain = nn.Parameter(torch.zeros(n, width))
        self.step_gain = nn.Linear(1, width, bias=False)
        self.gate_norm = nn.LayerNorm(width, eps=1e-6)
        self.gate_down, self.gate_up = nn.Linear(width, gate_rank), nn.Linear(gate_rank, width)

    def reset(self) -> None:
        """Initial values: component k is preferred at a different depth, all gains are zero, the gate is 1."""
        n = len(self.component_logits)
        place = torch.linspace(0.0, 1.0, n)[:, None] - torch.linspace(0.0, 1.0, self.components)[None]
        with torch.no_grad():
            self.component_logits.copy_(2.0 - 4.0 * place.abs())
        nn.init.orthogonal_(self.noise_proj.weight)
        init_weight(self.style_proj.weight)
        nn.init.ones_(self.style_proj.bias)
        init_weight(self.gate_down.weight)
        # start without any effect
        for p in (self.depth_gain, self.step_gain.weight, self.gate_down.bias, self.gate_up.weight, self.gate_up.bias):
            nn.init.zeros_(p)

    def draw(self, members: int, starts: int, paired: bool, generator: Optional[torch.Generator], dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Noise for one forecast step: fields (components, members * starts, tokens, channels) and style vectors."""
        fields = [self.noise(members, starts, self.channels, paired, generator).flatten(0, 1).flatten(2).transpose(1, 2)
                  for _ in range(self.components)]
        style = draw_style(self.style_dim, members, starts, paired, fields[0].device, generator)
        return torch.stack(fields).to(dtype=dtype), style.to(dtype=dtype)

    def forward(self, state: torch.Tensor, weights_at_depth: torch.Tensor, step_days: torch.Tensor, fields: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """What to add to `state` (B, N, width) at this pass. `step_days`: step length in days, (B, 1)."""
        dtype = state.dtype
        # random field: the mixture of the three draws for this depth, brought from 32 to d channels
        logits = torch.einsum("k,kb->b", weights_at_depth.to(self.component_logits.dtype), self.component_logits)
        mix = F.softmax(logits, dim=0) * self.strength
        lifted = self.noise_proj(torch.einsum("b,btnc->tnc", mix.to(dtype=fields.dtype), fields))
        # member style: one factor per channel
        style = self.style_proj(style).unsqueeze(1).to(dtype=dtype)
        # learned strength for this depth and step length; the variance also grows in proportion to the step length, as in a random walk
        gain = torch.einsum("k,kd->d", weights_at_depth.to(self.depth_gain.dtype), self.depth_gain).view(1, 1, -1)
        gain = gain + self.step_gain(step_days.to(dtype=self.step_gain.weight.dtype)).unsqueeze(1)
        gain = gain.to(dtype=dtype) * torch.sqrt(step_days.float().clamp_min(1e-3)).unsqueeze(-1).to(dtype=dtype)
        # state gate between 0 and 2: more or less noise, depending on the weather
        gate = 1.0 + torch.tanh(self.gate_up(F.silu(self.gate_down(self.gate_norm(state)))))
        return (self.factor * lifted.to(dtype=dtype)) * style * gain * gate.to(dtype=dtype)


class GridNoise(nn.Module):
    """The same kind of noise with a shorter length scale, added once per step to the full-resolution features."""

    def __init__(self, width: int, rows: int, columns: int, channels: int, style_dim: int, gate_rank: int, factor: float, spectrum: Tuple[float, float]) -> None:
        """`width`: number of full-resolution feature maps."""
        super().__init__()
        self.width, self.channels, self.style_dim, self.factor = width, channels, style_dim, factor
        self.strength = 1.0                               # as in LoopNoise
        self.noise = SphereNoise(rows, columns, *spectrum)
        self.noise_proj = nn.Conv2d(channels, width, kernel_size=1, bias=False)
        self.style_proj = nn.Linear(style_dim, width)
        self.gain = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.step_gain = nn.Linear(1, width, bias=False)
        self.gate_down, self.gate_up = nn.Conv2d(width, gate_rank, kernel_size=1), nn.Conv2d(gate_rank, width, kernel_size=1)

    def reset(self) -> None:
        """Initial values: zero gains and a gate of 1."""
        nn.init.orthogonal_(self.noise_proj.weight.view(self.width, -1))
        init_weight(self.style_proj.weight)
        nn.init.ones_(self.style_proj.bias)
        init_weight(self.gate_down.weight)
        # start without any effect
        for p in (self.gain, self.step_gain.weight, self.gate_down.bias, self.gate_up.weight, self.gate_up.bias):
            nn.init.zeros_(p)

    def draw(self, members: int, starts: int, paired: bool, generator: Optional[torch.Generator], dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Noise for one forecast step: fields (members * starts, channels, H, W) and style vectors."""
        fields = self.noise(members, starts, self.channels, paired, generator).flatten(0, 1)
        return fields.to(dtype=dtype), draw_style(self.style_dim, members, starts, paired, fields.device, generator).to(dtype=dtype)

    def forward(self, features: torch.Tensor, step_days: torch.Tensor, fields: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """Features (B, width, H, W) with noise added."""
        dtype = features.dtype
        lifted = self.noise_proj(fields)
        style = self.style_proj(style).view(-1, self.width, 1, 1)
        gain = self.gain.to(dtype=dtype) + self.step_gain(step_days.to(dtype=self.step_gain.weight.dtype)).view(-1, self.width, 1, 1).to(dtype=dtype)
        gain = gain * torch.sqrt(step_days.float().clamp_min(1e-3)).view(-1, 1, 1, 1).to(dtype=dtype)
        gate = 1.0 + torch.tanh(self.gate_up(F.silu(self.gate_down(features))))
        return features + (self.factor * self.strength) * lifted * style * gain * gate
