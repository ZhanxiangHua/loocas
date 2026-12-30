"""2 m temperature of Loocas and IFS-ENS before five heatwaves. No choice depends on a forecast.

    python experiments/heatwave/run.py observe --out runs/heatwave                                   # ERA5 and IFS-ENS from the public archive
    python experiments/heatwave/run.py forecast --out runs/heatwave --data-dir data/era5 --checkpoint checkpoints/loocas-ensemble.safetensors
    python experiments/heatwave/run.py forecast --out runs/heatwave --data-dir data/era5 --checkpoint checkpoints/loocas-deterministic.safetensors --members 0
    python experiments/heatwave/run.py score --out runs/heatwave

Events: all heatwaves of 2020 and 2021 in ExtremeWeatherBench (https://github.com/brightbandtech/ExtremeWeatherBench, events.yaml), with
its dates and boxes. Peak: the 00 or 12 UTC time (Loocas forecasts exist only then) within the dates at which the land in the box is
warmest in ERA5. Starts: 1 to 10 days before the peak. All fields are on the 1.5 degree WeatherBench grid, longitude first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EVENTS = {  # name: (first day, last day, south, north, west, east)
    "pacific_northwest_2021": ("2021-06-20T00", "2021-07-03T00", 39.0, 65.0, -136.75, -105.75),
    "western_russia_2021": ("2021-06-18T00", "2021-06-30T00", 40.25, 65.25, 15.25, 56.0),
    "canada_plains_2021": ("2021-05-30T00", "2021-06-09T00", 39.5, 53.5, -120.0, -87.0),
    "new_zealand_2021": ("2021-01-12T18", "2021-01-18T18", -48.0, -35.75, 165.5, 178.25),
    "australia_2020": ("2020-11-25T00", "2020-12-01T00", -36.25, -22.25, 128.5, 153.5)}
DAYS, T2M = range(1, 11), "2m_temperature"
ERA5 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
IFS = "gs://weatherbench2/datasets/ifs_ens/2018-2022-240x121_equiangular_with_poles_conservative.zarr"


def box_weights(name: str, lat: np.ndarray, lon: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Area weights (lon, lat) of the land in the box of an event, with sum 1."""
    _, _, south, north, west, east = EVENTS[name]
    inside = (((lon - west) % 360 <= east - west)[:, None]) & ((lat >= south) & (lat <= north))[None]
    w = inside * (land > 0.5) * np.cos(np.deg2rad(lat))[None]
    return w / w.sum()


def observe(out: Path) -> None:
    """Find the peaks in ERA5 and save ERA5 and the IFS members at the peaks."""
    import xarray as xr
    open_ = lambda url: xr.open_zarr(url, consolidated=True, storage_options={"token": "anon"}, decode_timedelta=True).sortby("latitude")
    era5, ifs, peaks = open_(ERA5), open_(IFS)[T2M], {}
    lat, lon = era5.latitude.values, era5.longitude.values
    land = era5["land_sea_mask"].transpose("longitude", "latitude").values
    for name, (first, last, *_) in EVENTS.items():
        x = era5[T2M].sel(time=slice(np.datetime64(first), np.datetime64(last)))
        x = x.isel(time=np.isin(x.time.dt.hour, (0, 12))).transpose("time", "longitude", "latitude").load()
        mean = (x.values * box_weights(name, lat, lon, land)).sum((1, 2))
        peak = x.time.values[int(mean.argmax())]
        peaks[name] = str(peak.astype("datetime64[h]"))
        starts = [peak - np.timedelta64(24 * d, "h") for d in DAYS]
        members = np.stack([ifs.sel(time=s, prediction_timedelta=peak - s).transpose("number", "longitude", "latitude").values for s in starts])
        np.savez(out / f"{name}_observed.npz", era5=x.values[int(mean.argmax())], ifs=members.astype(np.float32), lat=lat, lon=lon, land=land, days=list(DAYS))
        print(name, "peak", peaks[name], f"land mean {mean.max() - 273.15:.1f} C", flush=True)
    (out / "peaks.json").write_text(json.dumps(peaks, indent=1))


def forecast(a: argparse.Namespace) -> None:
    """50 members of Loocas from every start, or with `--members 0` the deterministic forecast; saves the state at the peak."""
    import torch
    from loocas.config import steps_to
    from loocas.data.store import ERA5Store
    from loocas.evaluation.grid import SCORED, ToWeatherBenchGrid
    from loocas.inference.forecast import Forecaster
    store, model, grid = ERA5Store(a.data_dir, [2020, 2021]), Forecaster(a.checkpoint), ToWeatherBenchGrid("cuda")
    for name, peak in json.loads((a.out / "peaks.json").read_text()).items():
        found = []
        for d in DAYS:  # the last state of a forecast of d days is the peak
            for lead, state in model.run(store, store.index_of(np.datetime64(peak, "h") - np.timedelta64(24 * d, "h")), steps_to(24 * d), a.members):
                pass
            assert lead == 24 * d
            found.append(grid(state)[:, SCORED.index(T2M)].float().cpu().numpy())
        np.savez(a.out / f"{name}_{'loocas' if a.members else 'deterministic'}.npz", **{"loocas" if a.members else "deterministic": np.stack(found)}, days=list(DAYS))
        print(name, "done", flush=True)


def fair_crps(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair CRPS at every point; members first."""
    m = len(x)
    c = (2 * np.arange(1, m + 1) - m - 1) / (m * (m - 1))
    return np.abs(x - y).mean(0) - np.tensordot(c, np.sort(x, 0), 1)


def score(out: Path) -> None:
    """Land mean of the box: observed, ensemble mean and range, share of members at least as warm as ERA5 minus 1 K, and CRPS of the fields."""
    table = {}
    for name in EVENTS:
        o, ours = np.load(out / f"{name}_observed.npz"), np.load(out / f"{name}_loocas.npz")["loocas"].astype(float)
        w, y = box_weights(name, o["lat"], o["lon"], o["land"]), o["era5"].astype(float)
        truth, table[name] = float((y * w).sum()), {"era5_C": round(float((y * w).sum()) - 273.15, 2)}
        for model, x in (("loocas", ours), ("ifs_ens", o["ifs"].astype(float))):
            mean = (x * w).sum((-2, -1))
            table[name][model] = {"error_of_mean_K": (mean.mean(1) - truth).round(2).tolist(), "spread_K": mean.std(1, ddof=1).round(2).tolist(),
                                  "share_within_1K_or_warmer": (mean > truth - 1).mean(1).round(2).tolist(),
                                  "crps_K": [round(float((fair_crps(x[i], y) * w).sum()), 3) for i in range(len(x))]}
        print(name, json.dumps(table[name]))
    (out / "scores.json").write_text(json.dumps(table, indent=1))


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["observe", "forecast", "score"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--members", type=int, default=50, help="0: the deterministic forecast")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    forecast(a) if a.part == "forecast" else {"observe": observe, "score": score}[a.part](a.out)


if __name__ == "__main__":
    main()
