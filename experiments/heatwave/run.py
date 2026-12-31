"""2 m temperature of Loocas and IFS-ENS before 17 heatwaves. No choice depends on a forecast.

    python experiments/heatwave/run.py observe --out runs/heatwave                                   # ERA5 and IFS-ENS from the public archive
    python experiments/heatwave/run.py forecast --out runs/heatwave --data-dir data/era5 --checkpoint checkpoints/loocas-ensemble.safetensors
    python experiments/heatwave/run.py forecast --out runs/heatwave --data-dir data/era5 --checkpoint checkpoints/loocas-deterministic.safetensors --members 0
    python experiments/heatwave/run.py score --out runs/heatwave

Events: all heatwaves of 2020 to 2022 in ExtremeWeatherBench (https://github.com/brightbandtech/ExtremeWeatherBench, events.yaml), with
its dates and boxes. These are the years after our training period for which the members of IFS-ENS are public. Peak: the 00 or 12 UTC time (Loocas forecasts exist only then) within the dates at which the land in the box is
warmest in ERA5. Starts: 1 to 10 days before the peak. All fields are on the 1.5 degree WeatherBench grid, longitude first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

EVENTS = {  # name: (first day, last day, south, north, west, east)
    "pacific_northwest_2021": ("2021-06-20T00", "2021-07-03T00", 39.0, 65.0, -136.75, -105.75),
    "western_russia_2021": ("2021-06-18T00", "2021-06-30T00", 40.25, 65.25, 15.25, 56.0),
    "canada_plains_2021": ("2021-05-30T00", "2021-06-09T00", 39.5, 53.5, -120.0, -87.0),
    "new_zealand_2021": ("2021-01-12T18", "2021-01-18T18", -48.0, -35.75, 165.5, 178.25),
    "australia_2020": ("2020-11-25T00", "2020-12-01T00", -36.25, -22.25, 128.5, 153.5),
    "west_australia_2022": ("2022-01-15T00", "2022-01-25T00", -35.5, -28.5, 113.25, 119.25),
    "east_antarctica_2022": ("2022-03-12T00", "2022-03-26T00", -85.5, -64.5, 101.0, 145.75),
    "india_2022": ("2022-04-24T00", "2022-05-04T00", 20.75, 41.75, 58.0, 76.0),
    "upper_midwest_2022": ("2022-05-07T00", "2022-05-17T00", 31.5, 47.5, -102.25, -82.25),
    "mid_atlantic_2022": ("2022-05-17T00", "2022-05-24T00", 33.75, 41.75, -83.0, -74.0),
    "california_2022": ("2022-06-07T00", "2022-06-15T00", 31.5, 42.5, -123.75, -104.75),
    "france_2022": ("2022-06-09T00", "2022-06-21T00", 31.0, 51.0, -9.0, 10.0),
    "japan_2022": ("2022-06-20T00", "2022-07-05T00", 33.25, 42.25, 126.25, 142.25),
    "texas_2022": ("2022-06-30T00", "2022-07-18T00", 25.25, 37.25, -103.25, -90.25),
    "uk_july_2022": ("2022-07-15T00", "2022-07-23T00", 37.0, 54.0, -7.75, 2.25),
    "uk_august_2022": ("2022-08-08T00", "2022-08-16T00", 41.0, 56.0, -6.75, 8.25),
    "germany_2022": ("2022-12-23T00", "2022-12-31T00", 46.0, 55.0, -2.0, 17.0)}
DAYS, T2M = range(1, 11), "2m_temperature"
ERA5 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
IFS = "gs://weatherbench2/datasets/ifs_ens/2018-2022-240x121_equiangular_with_poles_conservative.zarr"


def title(name: str) -> str:
    """Name of an event in figures: pacific_northwest_2021 becomes Pacific Northwest 2021."""
    return name.replace("_", " ").title().replace("Uk ", "UK ").replace("Mid A", "Mid-A")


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
    peaks = {name: np.datetime64(peak, "h") for name, peak in json.loads((a.out / "peaks.json").read_text()).items()}
    first, last = min(peaks.values()) - np.timedelta64(24 * max(DAYS) + 24, "h"), max(peaks.values())
    store, model, grid = ERA5Store(a.data_dir, range(first.astype(object).year, last.astype(object).year + 1)), Forecaster(a.checkpoint), ToWeatherBenchGrid("cuda")
    for name, peak in peaks.items():
        found = []
        for d in DAYS:  # the last state of a forecast of d days is the peak
            for lead, state in model.run(store, store.index_of(peak - np.timedelta64(24 * d, "h")), steps_to(24 * d), a.members):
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


def land_means(out: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Names of the events, their land mean in ERA5 (events,) and that of every member (Loocas and IFS-ENS, events, days, members), in Celsius."""
    truth, members = [], []
    for name in EVENTS:
        o, ours = np.load(out / f"{name}_observed.npz"), np.load(out / f"{name}_loocas.npz")["loocas"]
        w = box_weights(name, o["lat"], o["lon"], o["land"])
        mean = lambda x: (x.astype(float) * w).sum((-2, -1)) - 273.15
        truth.append(mean(o["era5"]))
        members.append([mean(ours), mean(o["ifs"])])
    return list(EVENTS), np.array(truth), np.array(members).transpose(1, 0, 2, 3)


def score(out: Path) -> None:
    """For every event and as a mean over all: error of the ensemble mean, shares of members that reach the peak, and CRPS, by starting day.

    The 90% range is that of the mean difference between both ensembles when the events are drawn again with replacement.
    """
    names, truth, members = land_means(out)
    gap = members - truth[:, None, None]
    fields = np.empty(gap.shape[:3])
    for e, name in enumerate(names):  # CRPS of the maps, averaged over the land in the box
        o, ours = np.load(out / f"{name}_observed.npz"), np.load(out / f"{name}_loocas.npz")["loocas"]
        w = box_weights(name, o["lat"], o["lon"], o["land"])
        fields[:, e] = [[(fair_crps(x.astype(float), o["era5"].astype(float)) * w).sum() for x in model] for model in (ours, o["ifs"])]
    numbers = {"error_of_mean_K": gap.mean(-1), "spread_K": gap.std(-1, ddof=1), "share_as_warm_as_era5": (gap >= 0).mean(-1), "share_within_1K_or_warmer": (gap >= -1).mean(-1),
               "crps_of_land_mean_K": fair_crps(np.moveaxis(members, -1, 0), truth[:, None]), "crps_K": fields}
    table = {name: {"era5_C": round(float(truth[e]), 2), **{model: {k: x[m, e].round(3).tolist() for k, x in numbers.items()} for m, model in enumerate(("loocas", "ifs_ens"))}}
             for e, name in enumerate(names)}
    again = np.random.default_rng(0).integers(0, len(names), (10000, len(names)))
    everything = table["all"] = {}
    for k, x in numbers.items():  # the mean over all events
        low, high = np.quantile((x[0] - x[1])[again].mean(1), [0.05, 0.95], axis=0)
        everything[k] = {"loocas": x[0].mean(0).round(3).tolist(), "ifs_ens": x[1].mean(0).round(3).tolist(), "difference_90_percent_range": np.stack([low, high], 1).round(3).tolist(),
                         "events_loocas_higher": (x[0] > x[1]).sum(0).tolist()}
        print(k, *(f"\n  {part:28s}{v}" for part, v in everything[k].items()))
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
