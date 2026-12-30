"""Writes docs/heat.js: the heatwave of June 2021 in ERA5, both ensembles and our deterministic forecast, for the project page.

    python docs/make_heat.py --heatwave-dir runs/heatwave

The input comes from experiments/heatwave (parts `observe` and `forecast`, the latter also with `--members 0`). All values are on the 1.5 degree
WeatherBench grid, in tenths of a degree Celsius, for one time: the peak on 30 June 2021 at 00 UTC. The places are Lytton for its record,
Walla Walla, because the warmest cell in ERA5 lies beside it, and three large cities. Seattle is left out: its cell is mostly coast and had only 24 °C.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME, HOT = "pacific_northwest_2021", 35.0           # event, and the temperature of the map with chances
SOUTH, NORTH, WEST, EAST = 37.5, 63.0, -139.5, -102.0
PLACES = {"Lytton": (50.23, -121.58), "Portland": (45.52, -122.68), "Walla Walla": (46.07, -118.33), "Calgary": (51.05, -114.07), "Edmonton": (53.55, -113.49)}


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--heatwave-dir", type=Path, required=True)
    folder = p.parse_args().heatwave_dir
    o = np.load(folder / f"{NAME}_observed.npz")
    lat, lon = o["lat"], (o["lon"] + 180) % 360 - 180
    rows, columns = np.nonzero((lat >= SOUTH) & (lat <= NORTH))[0][::-1], np.nonzero((lon >= WEST) & (lon <= EAST))[0]      # north first
    region = lambda x: np.swapaxes(x[..., columns, :][..., rows], -1, -2) - 273.15                                          # (..., lat, lon) in Celsius
    models = {"loocas": region(np.load(folder / f"{NAME}_loocas.npz")["loocas"]), "ifs": region(o["ifs"])}                  # (days, members, lat, lon)
    era5, deterministic = region(o["era5"]), region(np.load(folder / f"{NAME}_deterministic.npz")["deterministic"])[:, 0]
    land = region(o["land"]) + 273.15 > 0.5
    lat, lon = lat[rows], lon[columns]
    whole = lambda x, k=10: np.round(k * x).astype(int).tolist()

    data = {"lat": lat.tolist(), "lon": lon.tolist(), "hot": HOT, "era5": whole(era5.ravel()), "deterministic": whole(deterministic.reshape(10, -1)), "places": []}
    for key, x in models.items():  # four maps for each starting day
        flat = lambda y: y.reshape(len(y), -1)
        data[key] = {"mean": whole(flat(x.mean(1))), "p95": whole(flat(np.quantile(x, 0.95, axis=1))), "max": whole(flat(x.max(1))), "chance": whole(flat((x >= HOT).mean(1)), 100)}
    for name, (y, x) in PLACES.items():  # the nearest cell that is mostly land
        far = np.hypot(lat[:, None] - y, (lon[None] - x) * np.cos(np.deg2rad(y))) + 99 * ~land
        i, j = np.unravel_index(far.argmin(), far.shape)
        entry = {"name": name, "lat": y, "lon": x, "cell": int(i * len(lon) + j), "loocas": whole(np.sort(models["loocas"][:, :, i, j])), "ifs": whole(np.sort(models["ifs"][:, :, i, j]))}
        data["places"].append(entry)
        show = lambda v: " ".join(f"{t:5.1f}" for t in v)
        print(f"{name}: cell {lat[i]} {lon[j]}, ERA5 {era5[i, j]:.1f}\n  days ahead 1 to 10\n  deterministic {show(deterministic[:, i, j])}")
        for key, m in models.items():  # mean, 95th percentile and warmest member
            v = m[:, :, i, j]
            print(f"  {key:6s} mean  {show(v.mean(1))}\n         95%   {show(np.quantile(v, 0.95, axis=1))}\n         max   {show(v.max(1))}")
    # how often the truth lies above everything a forecast allowed for, over the land in the box
    where = land & (lat[:, None] >= 39) & (lat[:, None] <= 65) & (lon[None] >= -136.75) & (lon[None] <= -105.75)
    area = (np.cos(np.deg2rad(lat))[:, None] * where) / (np.cos(np.deg2rad(lat))[:, None] * where).sum()
    error = lambda x: ((x - era5) * area).sum((1, 2)).round(2).tolist()                                                    # of the land mean, in K
    warmer = lambda x: [round(100 * float(((era5 > v) * area).sum())) for v in x]                                          # % of the land where ERA5 is warmer
    data["land"] = {"deterministic": {"error": error(deterministic), "mean": warmer(deterministic)}}
    for key, x in models.items():  # the same for the ensembles
        data["land"][key] = {"error": error(x.mean(1)), "mean": warmer(x.mean(1)), "p95": warmer(np.quantile(x, 0.95, axis=1)), "max": warmer(x.max(1))}
    print("land in the box, days 1 to 10: error of the mean in K, and share where ERA5 is warmer than the forecast in %")
    for key, numbers in data["land"].items():  # one line for every number
        for title, v in numbers.items():
            print(f"  {key:13s} {title:5s}", v)
    (ROOT / "docs/heat.js").write_text("// written by docs/make_heat.py\nconst HEATWAVE = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("kB", (ROOT / "docs/heat.js").stat().st_size // 1000, "grid", era5.shape)


if __name__ == "__main__":
    main()
