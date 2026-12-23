"""Sunlight at the top of the atmosphere, computed from the date. The model needs no external forcing file."""
from __future__ import annotations

import math

import torch
from torch import nn

from loocas.config import GRID_LAT, GRID_LON


class Sunlight(nn.Module):
    """Five input channels for the interval [t0, t1], from the cosine of the solar zenith angle (0 at night):

    value at t1, mean over the interval, change over the interval, and sine and cosine of the time of year.
    """

    def __init__(self, points: int = 13) -> None:
        """`points`: number of times in the interval used for the mean (trapezoidal rule)."""
        super().__init__()
        self.points = points
        lat = torch.deg2rad(-90.0 + (torch.arange(GRID_LAT, dtype=torch.float64) + 0.5) * (180.0 / GRID_LAT))
        lon = torch.deg2rad(torch.arange(GRID_LON, dtype=torch.float64) * (360.0 / GRID_LON))
        weight = torch.ones(points, dtype=torch.float64)
        weight[0] = weight[-1] = 0.5
        self.register_buffer("sin_lat", torch.sin(lat).view(1, 1, -1, 1), persistent=False)
        self.register_buffer("cos_lat", torch.cos(lat).view(1, 1, -1, 1), persistent=False)
        self.register_buffer("lon", lon.view(1, 1, 1, -1), persistent=False)
        self.register_buffer("index", torch.arange(points, dtype=torch.float64).view(1, points), persistent=False)
        self.register_buffer("weight", (weight / (points - 1)).view(1, points, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, t0_hours: torch.Tensor, t1_hours: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Times in hours since 1970-01-01 00 UTC, shape (B,) -> (B, 5, H, W). Computed in float64."""
        with torch.amp.autocast(t0_hours.device.type, enabled=False):
            t0, t1 = t0_hours.double().unsqueeze(1), t1_hours.double().unsqueeze(1)
            t = t0 + (t1 - t0) / float(self.points - 1) * self.index
            day = (t - 262980.0) / 24.0                                                       # days since 2000-01-01 12 UTC
            year_angle = (2.0 * math.pi / 365.2422) * torch.remainder(day + 0.5, 365.2422)
            declination = -0.40910518 * torch.cos(year_angle + 0.1720)
            hour_angle = ((torch.remainder(t, 24.0) - 12.0) * (math.pi / 12.0))[..., None, None] + self.lon
            sin_d, cos_d = torch.sin(declination)[..., None, None], torch.cos(declination)[..., None, None]
            mu = torch.clamp(self.sin_lat * sin_d + self.cos_lat * cos_d * torch.cos(hour_angle), min=0.0)
            end, mean = mu[:, -1], (mu * self.weight).sum(dim=1)
            angle = year_angle[:, -1].view(-1, 1, 1)
            out = torch.stack([end, mean, end - mu[:, 0], torch.sin(angle).expand_as(end), torch.cos(angle).expand_as(end)], dim=1)
        return out.to(dtype=dtype)
