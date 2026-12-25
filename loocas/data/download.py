"""Downloads ERA5 from the public WeatherBench 2 archive and prepares it for Loocas.

    python -m loocas.data.download train --data-dir data/era5 --years 1979-2021
    python -m loocas.data.download reference --ref-dir data/reference --year 2020

`train` writes one `YYYY.npy` (13.2 GB) per year on our 1.4 degree grid, plus `static.npy`. `reference` writes the ERA5 truth and
the climatology on the 1.5 degree WeatherBench grid, and the official scores of other models.

Data: WeatherBench 2 (Rasp et al. 2024, https://arxiv.org/abs/2308.15560, https://github.com/google-research/weatherbench2),
made from ERA5 (Hersbach et al. 2020, Copernicus Climate Change Service). Reading the archive needs no account.
Forecasts from dates that WeatherBench 2 does not have start from ARCO-ERA5 (Carver and Merose 2023,
https://github.com/google-research/arco-era5), which is also public and ends about a week ago.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np

from loocas.config import GRID_LAT, GRID_LON, PRESSURE_LEVELS, STATIC_VARS, SURFACE_VARS, UPPER_VARS, VARIABLES
from loocas.data.store import times_of_year

BUCKET = "gs://weatherbench2"
ERA5_FINE = f"{BUCKET}/datasets/era5/1959-2022-6h-512x256_equiangular_conservative.zarr"
ERA5_RECENT = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ERA5_REFERENCE = f"{BUCKET}/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
CLIMATOLOGY = f"{BUCKET}/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
OFFICIAL_SCORES = f"{BUCKET}/benchmark_results"


def coarsen_2x(x: np.ndarray) -> np.ndarray:
    """Area-preserving average from (..., 256, 512) to our (..., 128, 256) grid.

    Latitude: two fine rows make one coarse row, weighted by their area. Longitude: cells are centred on 0 degrees, so a
    coarse cell covers one fine cell fully and half of each neighbour, which gives the weights 1/4, 1/2, 1/4.
    """
    area = np.diff(np.sin(np.deg2rad(np.linspace(-90.0, 90.0, 2 * GRID_LAT + 1))))
    south, north = area[0::2, None], area[1::2, None]
    x = np.asarray(x, dtype=np.float64)
    odd = x[..., 1::2]
    x = 0.5 * x[..., 0::2] + 0.25 * np.roll(odd, 1, axis=-1) + 0.25 * odd
    return (x[..., 0::2, :] * (south / (south + north)) + x[..., 1::2, :] * (north / (south + north))).astype(np.float32)


def open_archive(uri: str):
    """Open a public WeatherBench 2 dataset with latitudes from south to north."""
    import xarray as xr
    return xr.open_zarr(uri, storage_options={"token": "anon"}).sortby("latitude")


def open_recent():
    """Open ARCO-ERA5: hourly, 0.25 degrees with both poles, latitudes from north to south."""
    import xarray as xr
    return xr.open_zarr(ERA5_RECENT, storage_options={"token": "anon"}, chunks=None)


def recent_times(ds) -> Tuple[np.ndarray, np.datetime64]:
    """All 6-hourly times for which ARCO-ERA5 has data, and the last day of the final ERA5. Later days are preliminary (ERA5T).

    The time axis of the archive goes on to 2050 without data, so its attributes tell where the data end.
    """
    first, final, last = (np.datetime64(ds.attrs[k], "D") for k in ("valid_time_start", "valid_time_stop", "valid_time_stop_era5t"))
    return np.arange(first.astype("datetime64[h]"), (last + 1).astype("datetime64[h]"), np.timedelta64(6, "h")), final


def load(ds, tries: int = 5):
    """Load a piece of a remote dataset, trying again after network errors."""
    for attempt in range(tries):  # wait 2, 4, 8, ... seconds between attempts
        try:
            return ds.load()
        except Exception as error:
            if attempt == tries - 1:
                raise
            print(f"download failed ({error}), trying again", flush=True)
            time.sleep(2.0 ** (attempt + 1))


def normalize_static(name: str, x: np.ndarray) -> np.ndarray:
    """Land-sea mask to [-1, 1]; the other static fields to area-weighted mean 0 and standard deviation 1."""
    x = x.astype(np.float64)
    if name == "land_sea_mask":
        return (2.0 * np.clip(x, 0.0, 1.0) - 1.0).astype(np.float32)
    w = np.cos(np.deg2rad(-90.0 + (np.arange(GRID_LAT) + 0.5) * (180.0 / GRID_LAT)))
    w = w / w.sum()
    mean = float(np.dot(w, x.mean(axis=1)))
    variance = float(np.dot(w, ((x - mean) ** 2).mean(axis=1)))
    return ((x - mean) / np.sqrt(max(variance, 1e-12))).astype(np.float32)


def read_states(ds, times: np.ndarray) -> np.ndarray:
    """ERA5 at `times` on our grid, (len(times), 69, 128, 256)."""
    block = load(ds[SURFACE_VARS + UPPER_VARS].sel(time=times.astype("datetime64[ns]"), level=PRESSURE_LEVELS))
    surface = [coarsen_2x(block[v].transpose("time", "latitude", "longitude").values)[:, None] for v in SURFACE_VARS]
    upper = [coarsen_2x(block[v].transpose("time", "level", "latitude", "longitude").values) for v in UPPER_VARS]
    states = np.concatenate(surface + upper, axis=1)
    assert np.isfinite(states).all(), f"missing values between {times[0]} and {times[-1]}"
    return states


def quarter_degree_weights() -> Tuple[np.ndarray, np.ndarray]:
    """Area-preserving averages from the 721 x 1440 grid of ERA5 to 256 x 512 cells, as in WeatherBench 2: (256, 721) and (512, 1440).

    A weight is the share of the new cell that the old cell covers. The first and the last old row are half cells at the poles.
    """
    edge = lambda x: np.sin(np.deg2rad(np.clip(x, -90.0, 90.0)))
    old, new = edge(-90.125 + 0.25 * np.arange(722)), edge(-90.0 + 180.0 / 256 * np.arange(257))
    lat = np.clip(np.minimum(new[1:, None], old[None, 1:]) - np.maximum(new[:-1, None], old[None, :-1]), 0.0, None)
    width, centre = 360.0 / 512, lambda n: np.arange(n) * 360.0 / n
    distance = np.abs((centre(512)[:, None] - centre(1440)[None] + 180.0) % 360.0 - 180.0)  # both kinds of cells are centred on 0 degrees
    lon = np.clip((width + 0.25) / 2 - distance, 0.0, 0.25)
    return lat / lat.sum(1, keepdims=True), lon / lon.sum(1, keepdims=True)


def read_recent_states(ds, times: np.ndarray) -> np.ndarray:
    """ARCO-ERA5 at `times` on our grid, (len(times), 69, 128, 256). One time is a download of several hundred MB."""
    lat, lon = quarter_degree_weights()

    def one(job) -> np.ndarray:
        """One variable at one time, (levels, 128, 256)."""
        name, time = job
        x = load(ds[name].sel(time=time.astype("datetime64[ns]"))).sel(**({"level": PRESSURE_LEVELS} if name in UPPER_VARS else {})).values
        x = x[..., ::-1, :].astype(np.float64).reshape(-1, 721, 1440)     # from south to north
        return coarsen_2x(lat @ x @ lon.T)

    jobs = [(name, time) for time in times for name in SURFACE_VARS + UPPER_VARS]
    with ThreadPoolExecutor(4) as pool:
        states = np.concatenate(list(pool.map(one, jobs))).reshape(len(times), len(VARIABLES), GRID_LAT, GRID_LON)
    assert np.isfinite(states).all(), f"missing values between {times[0]} and {times[-1]}"
    return states


def download_static(ds, data_dir: Path) -> None:
    """Write `static.npy`, (4, 128, 256), if it is not there yet."""
    path = data_dir / "static.npy"
    if not path.exists():
        fields = [normalize_static(v, coarsen_2x(load(ds[v].transpose("latitude", "longitude")).values)) for v in STATIC_VARS]
        np.save(path, np.stack(fields))


def download_year(ds, year: int, data_dir: Path, chunk: int = 80) -> None:
    """Write `YYYY.npy`. A finished year is skipped; an unfinished one starts again. `chunk`: time steps loaded at once."""
    path, times = data_dir / f"{year}.npy", times_of_year(year)
    if path.exists():
        print(f"{path} exists, skipped")
        return
    temporary = data_dir / f".{year}.{os.getpid()}.npy"
    out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(len(times), len(VARIABLES), GRID_LAT, GRID_LON))
    for start in range(0, len(times), chunk):  # 20 days at a time
        out[start:start + chunk] = read_states(ds, times[start:start + chunk])
        print(f"{year}: {min(start + chunk, len(times))} of {len(times)} time steps", flush=True)
    out.flush()
    del out
    temporary.replace(path)


def write_zarr(ds, path: Path) -> None:
    """Write a dataset under a temporary name first, so that an interrupted download is never mistaken for a finished one."""
    for v in ds.variables:  # drop the chunk layout of the archive
        ds[v].encoding = {}
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    ds.to_zarr(temporary, mode="w", consolidated=True)
    temporary.rename(path)
    print(f"wrote {path}")


def download_reference(ref_dir: Path, year: int) -> None:
    """ERA5 truth of `year` (and two weeks after it) and the 1990-2019 climatology on the 1.5 degree grid, 00 and 12 UTC."""
    names, levels = SURFACE_VARS + ["10m_wind_speed"] + UPPER_VARS + ["wind_speed"], [500, 700, 850]
    truth, climatology = ref_dir / f"era5_240x121_{year}.zarr", ref_dir / "clim_1990_2019_240x121.zarr"
    if not truth.exists():
        times = np.arange(np.datetime64(f"{year}-01-01T00"), np.datetime64(f"{year + 1}-01-16T00"), np.timedelta64(12, "h"))
        ds = open_archive(ERA5_REFERENCE)[names + ["land_sea_mask"]].sel(time=times.astype("datetime64[ns]"), level=levels)
        write_zarr(ds.chunk({"time": 16}), truth)
    if not climatology.exists():
        ds = open_archive(CLIMATOLOGY)[names].sel(hour=[0, 12], level=levels)
        write_zarr(ds.chunk({"hour": 1, "dayofyear": 32}), climatology)


def download_scores(ref_dir: Path, year: int) -> None:
    """Official WeatherBench scores of other models, for comparison: `scores/*_vs_era5_240x121_<year>.nc`."""
    import fsspec
    fs = fsspec.filesystem("gs", token="anon")
    (ref_dir / "scores").mkdir(parents=True, exist_ok=True)
    for remote in fs.glob(f"{OFFICIAL_SCORES}/*_vs_era5_240x121_{year}.nc"):  # one file per model
        local = ref_dir / "scores" / Path(remote).name
        if not local.exists():
            fs.get(remote, str(local))
            print(f"wrote {local}")


def parse_years(text: str) -> List[int]:
    """"2019" -> [2019]; "1979-1981" -> [1979, 1980, 1981]."""
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    train = sub.add_parser("train", help="ERA5 on the 1.4 degree grid, for training and as initial states")
    train.add_argument("--data-dir", type=Path, required=True)
    train.add_argument("--years", type=parse_years, default=parse_years("1979-2021"), help="for example 2020 or 1979-2021")
    reference = sub.add_parser("reference", help="truth, climatology and official scores on the 1.5 degree grid")
    reference.add_argument("--ref-dir", type=Path, required=True)
    reference.add_argument("--year", type=int, default=2020)
    reference.add_argument("--scores-only", action="store_true", help="only the official scores of other models")
    a = p.parse_args()
    if a.what == "train":
        a.data_dir.mkdir(parents=True, exist_ok=True)
        ds = open_archive(ERA5_FINE)
        download_static(ds, a.data_dir)
        for year in a.years:  # start several processes with different years to go faster
            download_year(ds, year, a.data_dir)
    else:
        a.ref_dir.mkdir(parents=True, exist_ok=True)
        if not a.scores_only:
            download_reference(a.ref_dir, a.year)
        download_scores(a.ref_dir, a.year)


if __name__ == "__main__":
    main()
