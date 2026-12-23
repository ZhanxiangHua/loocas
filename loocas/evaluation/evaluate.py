"""Scores a model on one year with the WeatherBench protocol and writes a file in the official format.

    torchrun --standalone --nproc_per_node=4 -m loocas.evaluation.evaluate --checkpoint checkpoints/loocas-ensemble.safetensors \\
        --members 50 --year 2020 --data-dir data/era5 --ref-dir data/reference --out-dir results/ensemble

By default every 00 and 12 UTC start of the year, 14 days. Every finished start is saved in <out-dir>/starts, so the same
command continues after an interruption. Use --members 0 with the deterministic checkpoint. On one GPU, replace
`torchrun --standalone --nproc_per_node=4` by `python`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.distributed as dist

from loocas.config import TEST_YEAR, steps_to
from loocas.data.store import ERA5Store, forecast_starts
from loocas.evaluation.grid import SURFACE, UPPER, ToWeatherBenchGrid, region_weights
from loocas.evaluation.metrics import score_fields, summarize, to_dataset
from loocas.inference.forecast import Forecaster


class Reference:
    """ERA5 truth and climatology on the 1.5 degree grid."""

    def __init__(self, ref_dir: Path, year: int, device: torch.device) -> None:
        """Open the files written by `loocas.data.download reference`."""
        import xarray as xr
        self.device = device
        self.truth = xr.open_zarr(ref_dir / f"era5_240x121_{year}.zarr").sortby("latitude")
        self.climatology = xr.open_zarr(ref_dir / "clim_1990_2019_240x121.zarr").sortby("latitude")
        land = self.truth["land_sea_mask"].transpose("longitude", "latitude").values
        lat, lon = (self.truth[k].values.astype(np.float64) for k in ("latitude", "longitude"))
        self.regions, weights = region_weights(lat, lon, land)
        self.weights = torch.from_numpy(weights).to(device)
        self._cache: Dict[tuple, np.ndarray] = {}

    def _get(self, key: tuple, ds, dim: str, position: int, block: int) -> torch.Tensor:
        """Entry `position` along `dim`: (23, lon, lat). Whole blocks are loaded, because neighbouring entries are needed soon."""
        first = position // block * block
        if (*key, first) not in self._cache:
            if len(self._cache) >= 8:  # keep the memory small
                self._cache.pop(next(iter(self._cache)))
            part = ds.isel({dim: slice(first, first + block)}).load()
            surface = [part[v].transpose(dim, "longitude", "latitude").values[:, None] for v in SURFACE]
            upper = [part[v].transpose(dim, "level", "longitude", "latitude").values for v in UPPER]
            self._cache[(*key, first)] = np.concatenate(surface + upper, axis=1)
        return torch.from_numpy(self._cache[(*key, first)][position - first]).to(self.device, torch.float64)

    def truth_at(self, time: np.datetime64) -> torch.Tensor:
        """ERA5 at a time."""
        times, t = self.truth.time.values, time.astype("datetime64[ns]")
        i = int(np.searchsorted(times, t))
        assert i < len(times) and times[i] == t, f"no truth for {time}"
        return self._get(("truth",), self.truth.drop_vars("land_sea_mask"), "time", i, 16)

    def climatology_at(self, time: np.datetime64) -> torch.Tensor:
        """Mean of 1990-2019 for this day of the year and hour."""
        t = time.astype("datetime64[s]").item()
        return self._get(("climatology", t.hour), self.climatology.sel(hour=t.hour), "dayofyear", t.timetuple().tm_yday - 1, 32)


def parse_args() -> argparse.Namespace:
    """Command line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="a .safetensors file")
    p.add_argument("--members", type=int, default=50, help="ensemble size; 0 = deterministic")
    p.add_argument("--year", type=int, default=TEST_YEAR)
    p.add_argument("--every", type=int, default=1, help="use every n-th start; 4 gives a quick estimate")
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--engine", choices=["standard", "turbo"], default="standard")
    p.add_argument("--chunk", type=int, default=26, help="members per batch; lower it if memory runs out (changes the random numbers)")
    return p.parse_args()


def every_nth(starts: Sequence[int], n: int) -> List[int]:
    """Every n-th start. For an even n, 00 and 12 UTC take turns, because plain steps would only give 00 UTC."""
    picked = [i + (i // n % 2 if n % 2 == 0 else 0) for i in range(0, len(starts), n)]
    return [starts[i] for i in picked if i < len(starts)]


def main() -> None:
    """Run all forecasts, one start at a time on every GPU, and combine the scores."""
    a = parse_args()
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if world > 1:
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=3))
    folder = a.out_dir / "starts"
    folder.mkdir(parents=True, exist_ok=True)
    forecaster = Forecaster(a.checkpoint, device=device, engine=a.engine, chunk=a.chunk)
    store, reference, to_grid = ERA5Store(a.data_dir, [a.year - 1, a.year]), Reference(a.ref_dir, a.year, device), ToWeatherBenchGrid(device)
    steps, starts = steps_to(24 * a.days), every_nth(forecast_starts(store, a.year), a.every)
    names = [str(store.times[i]).replace("-", "") for i in starts]  # 20200101T00
    mine = list(zip(starts, names))[rank::world]
    for n, (start, name) in enumerate(mine):  # every GPU takes its own share of the starts
        path = folder / f"{name}.npy"
        if path.exists():
            continue
        clock, scores = time.monotonic(), []
        for lead, state in forecaster.run(store, start, steps, members=a.members):  # score each lead time as soon as it is there
            valid = store.times[start] + np.timedelta64(lead, "h")
            fields = score_fields(to_grid(state), reference.truth_at(valid), reference.climatology_at(valid), reference.weights)
            scores.append(fields.cpu().numpy())
        temporary = path.with_name(f".{name}.npy")
        np.save(temporary, np.stack(scores, axis=1))  # (metric, lead, region, variable)
        temporary.replace(path)
        if rank == 0:
            print(f"{n + 1} of {len(mine)}: {name} in {time.monotonic() - clock:.1f} s", flush=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        finish(a, folder, names, [lead for _, lead in steps], reference.regions)
    if world > 1:
        dist.destroy_process_group()


def finish(a: argparse.Namespace, folder: Path, names: List[str], leads: List[int], regions: List[str]) -> None:
    """Average over all starts, write the score file and print the main numbers."""
    ds = to_dataset(summarize(np.stack([np.load(folder / f"{n}.npy") for n in names]), a.members), leads, regions)
    ds.attrs = {"checkpoint": Path(a.checkpoint).name, "members": a.members, "starts": len(names), "engine": a.engine}
    path = a.out_dir / f"loocas_vs_era5_240x121_{a.year}.nc"
    ds.to_netcdf(path, engine="h5netcdf")
    days = [d for d in (1, 3, 5, 7, 10, 14) if 24 * d in leads]
    at, metric = dict(lead_time=[np.timedelta64(24 * d, "h") for d in days], region="global"), "crps" if a.members else "rmse"
    table = {v: ds[f"{metric}.{v}"].sel(at).values.round(4).tolist() for v in SURFACE}
    table["geopotential_500"] = ds[f"{metric}.geopotential"].sel(at).sel(level=500).values.round(2).tolist()
    print(f"{metric} on days {days}, {len(names)} starts\n{json.dumps(table, indent=1)}\nwrote {path}")


if __name__ == "__main__":
    main()
