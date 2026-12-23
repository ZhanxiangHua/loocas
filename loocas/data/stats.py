"""Mean and standard deviation of the state and of its change over 12 and 24 hours, and the conversions that use them."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from loocas.config import HUMIDITY_INDEX, VARIABLES

STEP_LENGTHS = (12, 24)
KEYS = ["state_mean", "state_std"] + [f"diff{dt}_{kind}" for dt in STEP_LENGTHS for kind in ("mean", "std")]


class Normalizer:
    """Converts between physical units and the normalised units of the network."""

    def __init__(self, arrays: Mapping[str, torch.Tensor], device: torch.device | str = "cpu") -> None:
        """`arrays`: one vector of 69 values for every name in KEYS."""
        self.arrays = {k: torch.as_tensor(arrays[k], dtype=torch.float32).flatten().cpu() for k in KEYS}
        assert all(v.numel() == len(VARIABLES) for v in self.arrays.values())
        on_device = lambda k: self.arrays[k].to(device).view(1, -1, 1, 1)
        self.mean, self.std = on_device("state_mean"), on_device("state_std")
        self.diff_mean = {dt: on_device(f"diff{dt}_mean") for dt in STEP_LENGTHS}
        self.diff_std = {dt: on_device(f"diff{dt}_std") for dt in STEP_LENGTHS}
        self.humidity = torch.tensor(HUMIDITY_INDEX, device=device)

    @classmethod
    def from_file(cls, path: Path | str, device: torch.device | str = "cpu") -> "Normalizer":
        """Read the .npz file written by `loocas.data.compute_stats`."""
        with np.load(path) as f:
            return cls({k: torch.from_numpy(f[k].astype(np.float32)) for k in KEYS}, device)

    def to(self, device: torch.device | str) -> "Normalizer":
        """The same statistics on another device."""
        return Normalizer(self.arrays, device)

    def tensors(self) -> Dict[str, torch.Tensor]:
        """All vectors by name, for saving."""
        return dict(self.arrays)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Physical state (..., 69, H, W) -> normalised state."""
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised state -> physical state."""
        return x * self.std + self.mean

    def normalize_change(self, change: torch.Tensor, step_hours: int) -> torch.Tensor:
        """Physical change over `step_hours` -> normalised change."""
        return (change - self.diff_mean[step_hours]) / self.diff_std[step_hours]

    def advance(self, x: torch.Tensor, change: torch.Tensor, step_hours: int) -> torch.Tensor:
        """Normalised state plus predicted normalised change -> next normalised state.

        Humidity is kept above zero with a very sharp softplus (idea from https://github.com/NVlabs/miniwx).
        """
        new = self.denormalize(x.float()) + change.float() * self.diff_std[step_hours] + self.diff_mean[step_hours]
        new = new.clone()
        new[:, self.humidity] = F.softplus(new[:, self.humidity], beta=1e6)
        return self.normalize(new)
