"""Writes docs/heat.js: 17 heatwaves in ERA5, both ensembles and our deterministic forecast, for the project page.

    python docs/make_heat.py --heatwave-dir runs/heatwave

The input comes from experiments/heatwave (parts `observe` and `forecast`, the latter also with `--members 0`). All values are on the 1.5 degree
WeatherBench grid, for one time per event: its peak in ERA5. The file holds

    share    % of the members that are at least as warm as ERA5 (`warm`) or at most 1 degree colder (`near`), as a mean over all events
    events   for every event the same shares, the regional temperature of every member in tenths of a degree Celsius, and maps

A map has one byte per grid cell, north first: `low` + byte * `step` in degrees Celsius. The bytes are written in base 64.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/heatwave"))
from run import EVENTS, box_weights, land_means, title  # noqa: E402


def view(name: str, lat: np.ndarray, lon: np.ndarray) -> tuple:
    """Rows and columns of a map that is about as wide as high and has the box of the event in its middle."""
    _, _, south, north, west, east = EVENTS[name]
    stretch = np.cos(np.deg2rad((south + north) / 2))                    # length of a degree of longitude, relative to one of latitude
    size = max(north - south + 5, (east - west) * stretch + 5, 14)       # degrees of latitude
    south, north = max(-90, (south + north - size) / 2), min(90, (south + north + size) / 2)
    west, east = (west + east - size / stretch) / 2, (west + east + size / stretch) / 2
    west, east = west - max(0, east - 178.5), min(east, 178.5)           # no map crosses 180 degrees
    return np.nonzero((lat >= south) & (lat <= north))[0][::-1], np.array([i for i in np.argsort(lon) if west <= lon[i] <= east])


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--heatwave-dir", type=Path, required=True)
    folder = p.parse_args().heatwave_dir
    names, truth, members = land_means(folder)
    gap, peaks = members - truth[:, None, None], json.loads((folder / "peaks.json").read_text())
    whole = lambda x, k=10: np.round(k * np.asarray(x)).astype(int).tolist()
    share = {key: {m: 100 * (gap[i] >= limit).mean(-1) for i, m in enumerate(("loocas", "ifs"))} for key, limit in (("warm", 0), ("near", -1))}
    data = {"share": {k: {m: x.mean(0).round(1).tolist() for m, x in v.items()} for k, v in share.items()}, "events": []}
    lead = (share["near"]["loocas"] - share["near"]["ifs"])[:, :5].mean(1)
    for e in np.argsort(-lead):                                          # the largest lead of Loocas over days 1 to 5 first
        name = names[e]
        o, ours, single = (np.load(folder / f"{name}_{kind}.npz") for kind in ("observed", "loocas", "deterministic"))
        lat, lon = o["lat"], (o["lon"] + 180) % 360 - 180
        rows, columns = view(name, lat, lon)
        region = lambda x: np.swapaxes(x[..., columns, :][..., rows], -1, -2) - 273.15                                      # (..., lat, lon), north first
        maps = {"era5": region(o["era5"]), "deterministic": region(single["deterministic"][:, 0])}
        for key, x in (("loocas", ours["loocas"]), ("ifs", o["ifs"])):  # three statistics of the 50 members, one map per starting day
            x = region(x)
            maps |= {f"{key}_mean": x.mean(1), f"{key}_p95": np.quantile(x, 0.95, axis=1), f"{key}_max": x.max(1)}
        low, high = min(x.min() for x in maps.values()), max(x.max() for x in maps.values())
        step = (high - low) / 255
        pack = lambda x: base64.b64encode(np.round((x - low) / step).astype(np.uint8).tobytes()).decode()
        w = box_weights(name, lat, o["lon"], o["land"])
        colours = [int(5 * np.floor(np.quantile(maps["era5"], 0.02) / 5)), int(5 * np.ceil(maps["era5"].max() / 5))]        # ends of the colour scale
        data["events"].append({
            "name": title(name)[:-5], "peak": peaks[name], "box": EVENTS[name][2:], "lat": lat[rows].round(1).tolist(), "lon": lon[columns].round(1).tolist(),
            "era5": whole(truth[e]), "deterministic": whole((single["deterministic"][:, 0] * w).sum((1, 2)) - 273.15),
            "loocas": whole(np.sort(members[0, e])), "ifs": whole(np.sort(members[1, e])),
            "share": {k: {m: whole(x[e], 1) for m, x in v.items()} for k, v in share.items()},
            "colours": colours, "low": round(float(low), 3), "step": round(float(step), 6), "maps": {k: pack(x) for k, x in maps.items()}})
        print(f"{title(name):26s} peak {peaks[name]}, {truth[e]:.1f} °C, map {len(rows)} x {len(columns)}, precision {step / 2:.2f} °C, lead {lead[e]:.0f} points")
    (ROOT / "docs/heat.js").write_text("// written by docs/make_heat.py\nconst HEATWAVES = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("kB", (ROOT / "docs/heat.js").stat().st_size // 1000, json.dumps(data["share"]))


if __name__ == "__main__":
    main()
