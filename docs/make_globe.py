"""Writes the data behind the globe of the project page (docs/globe.js) from real forecasts.

    python docs/make_globe.py forecast --data-dir data/era5 --out runs/globe/forecast.npz      # CPU is enough
    python docs/make_globe.py pack --forecast runs/globe/forecast.npz --design runs/figures/design_data.npz \\
        --cyclone-dir runs/cyclones --heatwave-dir runs/heatwave \\
        --coastline ne_50m_coastline.shp --land ne_50m_land.shp

The inputs of `pack` come from experiments/paper_figures/design_data.py, experiments/cyclones and experiments/heatwave. Coastline and land are
Natural Earth, 1:50 million (public domain). A map becomes one grey PNG with all frames below each other, north at the top. The PNGs are stored as text
inside globe.js, because browsers do not let WebGL read image files when the page is opened from a local disk.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import struct
from pathlib import Path
from typing import Iterator, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START = "2020-09-16T00"             # also the start of the scored forecast for Hurricane Teddy
LEADS = [12, 24, 36, 48, 60, 72, 96, 120]  # hours of the hurricane tracks, as in experiments/cyclones


def forecast(a: argparse.Namespace) -> None:
    """One ensemble member for 14 days, and ERA5 at the same times: humidity at 700 hPa in kg/kg."""
    from loocas.config import STEPS, VAR_INDEX
    from loocas.data.store import ERA5Store
    from loocas.inference.forecast import Forecaster

    store, index = ERA5Store(a.data_dir, [2020]), VAR_INDEX["specific_humidity_700"]
    start = store.index_of(np.datetime64(START, "h"))
    leads, member = [0], [store.read([start])[0, index]]
    for lead, state in Forecaster(a.checkpoint, a.device).run(store, start, STEPS, members=1):  # one forecast step after the other
        leads.append(lead)
        member.append(state[0, index].float().cpu().numpy())
        print("hour", lead, flush=True)
    era5 = [store.read([start + lead // 6])[0, index] for lead in leads]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, leads=leads, member=np.stack(member), era5=np.stack(era5))


def as_map(frames: np.ndarray, low: float, high: float, lon0: float = 0.0) -> dict:
    """Frames (n, lat from south, lon) as one grey PNG, with the longitude of the first column and the latitude of the first row."""
    from PIL import Image

    n, height, width = frames.shape
    step = 360 / width
    top = 90.0 if height % 2 else 90 - step / 2      # grids with an odd number of latitudes contain the poles
    grey, file = np.round(255 * np.clip((frames - low) / (high - low), 0, 1)).astype(np.uint8)[:, ::-1], io.BytesIO()
    Image.fromarray(grey.reshape(-1, width)).save(file, "PNG", optimize=True)
    return {"frames": n, "height": height, "width": width, "low": low, "high": high, "lon0": lon0, "top": top, "step": step,
            "png": "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()}


def simplify(line: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker: drop points that are closer than `tolerance` degrees to the simplified line."""
    keep, todo = np.zeros(len(line), bool), [(0, len(line) - 1)]
    keep[[0, -1]] = True
    while todo:  # split at the point that is farthest from the straight line
        i, j = todo.pop()
        if j < i + 2:
            continue
        d, p = line[j] - line[i], line[i + 1:j] - line[i]
        length = np.hypot(*d)
        far = np.abs(d[0] * p[:, 1] - d[1] * p[:, 0]) / length if length > 0 else np.hypot(*p.T)
        k = int(far.argmax())
        if far[k] > tolerance:
            keep[i + 1 + k] = True
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return line[keep]


def shapes(path: Path, kind: int) -> Iterator[np.ndarray]:
    """All parts (points, 2) of a shapefile with lines (kind 3) or polygons (kind 5), in degrees."""
    data, at = path.read_bytes(), 100
    while at < len(data):  # one record at a time: header, box, number of parts and points, parts, points
        size = 2 * struct.unpack(">i", data[at + 4:at + 8])[0]
        body = data[at + 8:at + 8 + size]
        at += 8 + size
        if struct.unpack("<i", body[:4])[0] != kind:
            continue
        parts, points = struct.unpack("<2i", body[36:44])
        first = [*struct.unpack(f"<{parts}i", body[44:44 + 4 * parts]), points]
        xy = np.frombuffer(body, "<f8", 2 * points, 44 + 4 * parts).reshape(-1, 2)
        yield from (xy[i:j] for i, j in zip(first, first[1:]))


def coastline(path: Path, tolerance: float = 0.12) -> List[List[int]]:
    """Lines as flat lists [lon, lat, lon, lat, ...] in hundredths of a degree. Islands smaller than 0.6 degrees are left out."""
    return [np.round(100 * simplify(xy, tolerance)).astype(int).ravel().tolist() for xy in shapes(path, 3) if np.ptp(xy, axis=0).max() > 0.6]


def land_mask(path: Path, width: int = 1440) -> np.ndarray:
    """1 on land, 0 on water, (1, lat from south, lon from -180)."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (width, width // 2), 0)
    draw = ImageDraw.Draw(image)
    for xy in shapes(path, 5):  # outer rings run clockwise, holes the other way round
        x, y = xy.T
        clockwise = np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1])) > 0
        draw.polygon([(float(a), float(b)) for a, b in zip((x + 180) * width / 360, (90 - y) * width / 360)], fill=1 if clockwise else 0)
    return np.asarray(image)[None, ::-1].astype(np.float32)


def storms(folder: Path) -> List[dict]:
    """Tracks of the scored forecast of every 2020 hurricane (first test in experiments/cyclones), in tenths of a degree."""
    starts = json.loads((folder / "scores.json").read_text())["starts"]
    best, tracks, out = json.loads((folder / "best_tracks_2020.json").read_text()), np.load(folder / "tracks.npz"), []
    whole = lambda x: [[None if not np.isfinite(v).all() else [round(10 * float(v[0])), round(10 * float(v[1]))] for v in member] for member in x[..., :2]]
    for name, start in starts.items():  # storms that Loocas lost at the start have no tracks to draw
        t0 = np.datetime64(start)
        members = {model: tracks[f"{name}|{start}|{model}"] for model in ("loocas", "ifs")}
        if np.isfinite(members["loocas"][:, 1, 0]).sum() < 20:
            print("left out:", name, start)
            continue
        times = [str(t0 + np.timedelta64(h, "h"))[:16] for h in range(0, LEADS[-1] + 1, 6)]
        observed = [[h * 6, round(10 * best[name][t][0]), round(10 * best[name][t][1])] for h, t in enumerate(times) if t in best[name]]
        out.append({"name": name.title(), "start": start, "best": observed, **{model: whole(x) for model, x in members.items()}})
    return out


def pack(a: argparse.Namespace) -> None:
    """Write docs/globe.js."""
    run, design = np.load(a.forecast), np.load(a.design)
    ahead = np.load(a.heatwave_dir / "pacific_northwest_2021_loocas.npz")["loocas"].mean(1)      # (1 to 10 days ahead, lon, lat)
    seen = np.load(a.heatwave_dir / "pacific_northwest_2021_observed.npz")
    assert list(seen["days"]) == list(range(1, 11)) and seen["lat"][0] < 0
    heat = np.concatenate([ahead[::-1], seen["era5"][None]]).transpose(0, 2, 1) - 273.15         # 10 days ahead first, ERA5 last
    noise = design["loop"] / design["loop"].max()
    maps = {
        "member": as_map(run["member"], 0, 0.011), "era5": as_map(run["era5"], 0, 0.011), "heat": as_map(heat, -20, 44),
        "noise": as_map(noise, 0, float(np.quantile(noise[0], 0.995)), lon0=360 / 256 / 2),     # one value per token of 2 x 2 grid cells
        "land": as_map(land_mask(a.land), 0, 1, lon0=-180 + 0.125),
    }
    data = {"start": START, "leads": run["leads"].tolist(), "maps": maps, "track_hours": LEADS, "storms": storms(a.cyclone_dir), "coast": coastline(a.coastline)}
    (ROOT / "docs/globe.js").write_text("// written by docs/make_globe.py\nconst GLOBE = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("kB per map", {k: len(m["png"]) // 1000 for k, m in maps.items()})
    print("coast points", sum(map(len, data["coast"])) // 2, "storms", [s["name"] for s in data["storms"]])


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/loocas-ensemble.safetensors")
    f.add_argument("--data-dir", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--device", default="cpu")
    f.set_defaults(call=forecast)
    k = sub.add_parser("pack")
    for name in ("--forecast", "--design", "--cyclone-dir", "--heatwave-dir", "--coastline", "--land"):  # all inputs are needed
        k.add_argument(name, type=Path, required=True)
    k.set_defaults(call=pack)
    a = p.parse_args()
    a.call(a)


if __name__ == "__main__":
    main()
