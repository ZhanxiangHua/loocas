"""Makes forecasts from a checkpoint: the simple interface for users, also used by the evaluation.

    python -m loocas.inference.forecast --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 \\
        --start 2020-01-01T00 --out forecast.nc

downloads the starting states and writes mean and spread of the ensemble for 14 days.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from loocas.config import GRID_LAT, GRID_LON, STEPS, VAR_INDEX, VARIABLES, steps_to
from loocas.data.store import ERA5Store, OnlineStore, check_times
from loocas.model.checkpoint import load_model
from loocas.rollout import past_hours, rollout


def split_members(members: int, chunk: int) -> List[int]:
    """Members per batch, for example 50 with chunk 26 -> [26, 24]."""
    sizes = [chunk] * (members // chunk)
    return sizes + ([members % chunk] if members % chunk else [])


class Forecaster:
    """Loads a model once and runs any number of forecasts.

    >>> f = Forecaster("checkpoints/loocas-ensemble.safetensors")
    >>> for lead, states in f.run(store, store.index_of("2020-01-01T00"), members=50):
    ...     print(lead, states.shape)    # 12 torch.Size([50, 69, 128, 256]), physical units
    """

    def __init__(self, checkpoint: Path | str, device: torch.device | str = "cuda", engine: str = "standard", chunk: int = 26) -> None:
        """`engine`: "standard" is the plain PyTorch model, "turbo" the fast one (NVIDIA GPUs only). `chunk`: members per batch."""
        self.device, self.chunk = torch.device(device), chunk
        self.model, self.norm = load_model(checkpoint, self.device)
        self.turbo = None
        if engine == "turbo":
            from loocas.inference.turbo.engine import TurboEngine
            self.turbo = TurboEngine(self.model, self.norm)

    @torch.no_grad()
    def run(self, store: ERA5Store, start: int, steps: Sequence[Tuple[int, int]] = STEPS, members: int = 0) -> Iterator[Tuple[int, torch.Tensor]]:
        """Yield (lead time in hours, states (members, 69, 128, 256)) for every step. `start`: position in the store.

        The noise seed is the start time, so a repeated forecast is identical. A deterministic forecast has one member.
        """
        observed = {h: torch.from_numpy(store.read([start + h // 6])).to(self.device) for h in past_hours(steps)}
        t0 = torch.tensor([store.hours(start)], dtype=torch.float64, device=self.device)
        generator = torch.Generator(self.device).manual_seed(int(store.hours(start)))
        sizes = split_members(members, self.chunk) or [0]
        if len(sizes) == 1:
            yield from self._batch(observed, t0, steps, sizes[0], generator)
            return
        # A large ensemble runs in several batches. They wait on the GPU if there is room, otherwise in main memory.
        needed = members * len(steps) * observed[0].numel() * 4
        roomy = self.device.type == "cuda" and torch.cuda.get_device_properties(self.device).total_memory > 4 * needed
        place = self.device if roomy else torch.device("cpu")
        parts = []
        for size in sizes:  # one batch of members after the other
            parts.append([(lead, state.to(place)) for lead, state in self._batch(observed, t0, steps, size, generator)])
        for same_lead in zip(*parts):  # join the batches again, one lead time after the other
            yield same_lead[0][0], torch.cat([state for _, state in same_lead]).to(self.device)

    def _batch(self, observed, t0: torch.Tensor, steps: Sequence[Tuple[int, int]], members: int, generator: torch.Generator) -> Iterator[Tuple[int, torch.Tensor]]:
        """One batch of members with the chosen engine."""
        if self.turbo is not None:
            yield from self.turbo.run(observed, t0, steps, members, generator)
            return
        for lead, state, _ in rollout(self.model, self.norm, observed, t0, steps, members, generator=generator):  # drop the normalised state
            yield lead, state


def save_forecast(path: Path, start: np.datetime64, forecast: Iterator[Tuple[int, torch.Tensor]], variables: Sequence[str], members: bool) -> None:
    """Write a forecast as NetCDF: every member, or only mean and spread if `members` is off. One array per variable and level."""
    import xarray as xr
    index, leads, blocks = [VAR_INDEX[v] for v in variables], [], []
    for lead, state in forecast:  # keep only what is asked for
        x = state[:, index]
        if not members:
            x = torch.stack([x.mean(0), x.std(0)]) if len(x) > 1 else x
        leads.append(np.timedelta64(lead, "h").astype("timedelta64[ns]"))
        blocks.append(x.cpu().numpy())
    data = np.stack(blocks, axis=1)  # (member or statistic, lead, variable, lat, lon)
    first, labels = ("member", np.arange(len(data))) if members or len(data) == 1 else ("statistic", ["mean", "spread"])
    coords = {first: labels, "lead_time": leads, "latitude": -90 + (np.arange(GRID_LAT) + 0.5) * 180 / GRID_LAT, "longitude": np.arange(GRID_LON) * 360 / GRID_LON}
    ds = xr.Dataset({v: ((first, "lead_time", "latitude", "longitude"), data[:, :, i]) for i, v in enumerate(variables)}, coords, {"start_time": str(start), "model": "Loocas"})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="h5netcdf")
    print(f"wrote {path}: {dict(ds.sizes)}")


def open_start(start: np.datetime64, data_dir: Optional[Path]) -> ERA5Store | OnlineStore:
    """The data for one forecast, from prepared files or online. A ValueError explains what is missing."""
    needed = [start - np.timedelta64(h, "h") for h in (12, 6, 0)]
    if data_dir is None:
        return OnlineStore(needed)
    year = start.astype("datetime64[Y]").item().year
    years = [y for y in (year - 1, year) if (data_dir / f"{y}.npy").exists()]
    store = ERA5Store(data_dir, years) if years else None
    check_times(needed, store.times if store else np.array([], dtype="datetime64[h]"), str(data_dir))
    return store


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--start", required=True, help="start of the forecast (UTC), for example 2020-01-01T00")
    p.add_argument("--out", type=Path, required=True, help="NetCDF file to write")
    p.add_argument("--members", type=int, default=0, help="ensemble size; 0 = deterministic")
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--variables", nargs="+", default=["geopotential_500", "temperature_850", "2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind"],
                   choices=VARIABLES, metavar="NAME", help="names as in loocas.config.VARIABLES")
    p.add_argument("--all-members", action="store_true", help="write every member instead of mean and spread")
    p.add_argument("--data-dir", type=Path, help="prepared ERA5 files; without it, the starting states are downloaded")
    p.add_argument("--engine", choices=["standard", "turbo"], default="standard")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    try:
        start = np.datetime64(a.start, "h")
        store = open_start(start, a.data_dir)
    except ValueError as error:  # a date that cannot be read or is not available
        p.error(str(error))
    forecaster = Forecaster(a.checkpoint, a.device, a.engine)
    save_forecast(a.out, start, forecaster.run(store, store.index_of(start), steps_to(24 * a.days), a.members), a.variables, a.all_members)


if __name__ == "__main__":
    main()
