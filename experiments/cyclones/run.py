"""Tracks of the Atlantic hurricanes of 2020 in Loocas and IFS-ENS. All rules were fixed before the first forecast.

    python experiments/cyclones/run.py observe --out runs/cyclones --best-tracks ibtracs.NA.csv      # best tracks, IFS-ENS and ERA5 of 2019
    python experiments/cyclones/run.py check --out runs/cyclones                                     # the tracker on ERA5 of 2019
    python experiments/cyclones/run.py forecast --out runs/cyclones --data-dir data/era5 --checkpoint checkpoints/loocas-ensemble.safetensors
    python experiments/cyclones/run.py score --out runs/cyclones

Best tracks: IBTrACS v04r01, North Atlantic, https://www.ncei.noaa.gov/products/international-best-track-archive (file ibtracs.NA.list.v04r01.csv).
Storms: every Atlantic storm of 2020 that reached 64 kt. Main test, after Hyan (https://arxiv.org/abs/2612.05152): one start per storm, the
first 00 or 12 UTC with a best track that is at most 48 hours before peak wind. Second test: every 00 UTC at which the storm has 34 kt.
Scores: great-circle distance between the centres of member and best track, while the observed wind is at least 34 kt and at least 20 members
of both models have a track. Errors are averaged over members, then over the starts of a storm, then over storms.

Tracker: from ExtremeWeatherBench (https://github.com/brightbandtech/ExtremeWeatherBench, MIT licence), which follows TempestExtremes. A centre
is a minimum of sea-level pressure below 1015 hPa inside a closed contour that is 1 hPa higher and stays within 5.5 degrees. The limits of
ExtremeWeatherBench (1010 hPa and 2 hPa) miss a third of the storms of 2019 on this coarse grid, so they were relaxed on ERA5 of 2019. Its warm-core
test is left out, because the IFS-ENS archive has no level above 500 hPa. ExtremeWeatherBench only accepts centres close to the best track,
which would hide large errors; here each member is followed on its own from the observed centre at the start. All fields are on the 1.5 degree
WeatherBench grid, longitude first, at the lead times of Loocas.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import label

LEADS, MEMBERS, FEWEST = [12, 24, 36, 48, 60, 72, 96, 120], 50, 20
CONTOUR, CONTOUR_RADIUS, HIGHEST = 100.0, 5.5, 101500.0  # Pa, degrees, Pa; chosen with `check`
REACH = {12: 6.0, 24: 10.0}                              # largest distance in degrees between a centre and its first guess, by hours since the last centre
MSLP, HOUR = "mean_sea_level_pressure", np.timedelta64(1, "h")
ERA5 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
IFS = "gs://weatherbench2/datasets/ifs_ens/2018-2022-240x121_equiangular_with_poles_conservative.zarr"
LAT, LON = np.linspace(-90, 90, 121), np.arange(240) * 1.5


def distance(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in degrees."""
    a, b, c = np.deg2rad(lat1), np.deg2rad(lat2), np.deg2rad(np.subtract(lon1, lon2))
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(c / 2) ** 2, 0, 1))))


def vertex(low: float, middle: float, high: float) -> float:
    """Place of the minimum of a parabola through three neighbouring points, in grid steps from the middle one."""
    bend = low - 2 * middle + high
    return float(np.clip(0.5 * (low - high) / bend, -0.5, 0.5)) if bend > 0 else 0.0


def centres(field: np.ndarray, lat: float, lon: float, reach: float, contour: float = CONTOUR) -> List[Tuple[float, float, float, float]]:
    """All cyclone centres within `reach` degrees of a point: (distance to the point, latitude, longitude, pressure). field (lon, lat) in Pa."""
    half = 12 + int(np.ceil(reach / 1.5 / max(np.cos(np.deg2rad(min(abs(lat), 70))), 0.3)))
    i0, j0 = int(round(lon / 1.5)), int(round((lat + 90) / 1.5))
    i, j = np.arange(i0 - half, i0 + half + 1), np.arange(max(j0 - 14, 0), min(j0 + 15, 121))
    x, lats, lons = field[np.ix_(i % 240, j)], LAT[j], i * 1.5
    found = []
    inner = x[1:-1, 1:-1]
    around = np.min([x[1 + a:x.shape[0] - 1 + a, 1 + b:x.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], axis=0)
    for p, q in np.argwhere((inner < around) & (inner < HIGHEST)) + 1:  # one local minimum at a time
        clat = lats[q] + 1.5 * vertex(x[p, q - 1], x[p, q], x[p, q + 1])
        clon = lons[p] + 1.5 * vertex(x[p - 1, q], x[p, q], x[p + 1, q])
        d = float(distance(clat, clon, lat, lon))
        if d > reach:
            continue
        regions, _ = label(x < x[p, q] + contour)
        a, b = np.nonzero(regions == regions[p, q])
        if distance(lats[b], lons[a], lats[q], lons[p]).max() <= CONTOUR_RADIUS:  # the contour closes nearby
            found.append((d, clat, clon, float(x[p, q])))
    return sorted(found)


def track(fields: np.ndarray, lat: float, lon: float, contour: float = CONTOUR) -> np.ndarray:
    """(lead, 3) latitude, longitude and pressure of the centre at LEADS, NaN after the track is lost. fields (lead, lon, lat) in Pa."""
    out, before, now, last = np.full((len(LEADS), 3), np.nan), None, (lat, lon), 0
    for n, lead in enumerate(LEADS):  # the first guess goes on in the direction of the last step
        step, guess = lead - last, now
        if before is not None:
            share = step / before[2]
            guess = (now[0] + (now[0] - before[0]) * share, now[1] + (now[1] - before[1]) * share)
        found = centres(fields[n], *guess, REACH[step], contour)
        if not found:
            break
        out[n] = found[0][1:]
        before, now, last = (*now, step), found[0][1:3], lead
    return out


def best_tracks(path: Path, season: str) -> Dict[str, Dict[str, tuple]]:
    """{storm: {time: (latitude, longitude, wind in kt)}} of one season, names of storms that reached 34 kt."""
    storms: Dict[str, Dict[str, tuple]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):  # one line per time
            if r["SEASON"] == season and r["TRACK_TYPE"] == "main" and r["USA_WIND"].strip():
                storms.setdefault(r["NAME"], {})[r["ISO_TIME"][:16].replace(" ", "T")] = (float(r["LAT"]), float(r["LON"]) % 360, float(r["USA_WIND"]))
    return {k: v for k, v in storms.items() if k != "UNNAMED" and max(w for *_, w in v.values()) >= 34}


def starts(storm: Dict[str, tuple]) -> Tuple[str, List[str]]:
    """Start of the main test and starts of the second test for one storm."""
    peak = np.datetime64(max(storm, key=lambda t: storm[t][2]))  # the first time with the highest wind
    main = next(t for t in sorted(storm) if t[11:] in ("00:00", "12:00") and np.datetime64(t) >= peak - 48 * HOUR)
    return main, [t for t in sorted(storm) if t[11:] == "00:00" and storm[t][2] >= 34]


def hurricanes(out: Path) -> Dict[str, Dict[str, tuple]]:
    """Storms of 2020 with at least 64 kt."""
    return {k: v for k, v in json.loads((out / "best_tracks_2020.json").read_text()).items() if max(w for *_, w in v.values()) >= 64}


def all_starts(out: Path) -> List[str]:
    """Every start needed by one of the two tests."""
    return sorted({t for s in hurricanes(out).values() for t in [starts(s)[0], *starts(s)[1]]})


def file_name(model: str, start: str) -> str:
    """File with the sea-level pressure of one start: (member, lead, lon, lat)."""
    return f"{model}_{start[:13]}.npz"


def observe(a: argparse.Namespace) -> None:
    """Save the best tracks, the IFS members and, for the check of the tracker, ERA5 of 2019."""
    import xarray as xr
    open_ = lambda url: xr.open_zarr(url, consolidated=True, chunks=None, storage_options={"token": "anon"}, decode_timedelta=True)[MSLP].sortby("latitude")
    for season in ("2019", "2020"):  # two seasons
        (a.out / f"best_tracks_{season}.json").write_text(json.dumps(best_tracks(a.best_tracks, season)))
    ifs, todo = open_(IFS), [t for t in all_starts(a.out) if not (a.out / file_name("ifs", t)).exists()]
    print(f"{len(all_starts(a.out))} starts, {len(todo)} to download", flush=True)

    def fetch(start: str) -> None:
        """All members of one start."""
        x = ifs.sel(time=np.datetime64(start), prediction_timedelta=[h * HOUR for h in LEADS]).transpose("number", "prediction_timedelta", "longitude", "latitude")
        np.savez(a.out / file_name("ifs", start), x=x.values.astype(np.float32))
        print(start, flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, todo))
    if not (a.out / "era5_2019.npz").exists():
        x = open_(ERA5).sel(time=slice("2019-05-01", "2019-12-05"))
        x = x.isel(time=np.isin(x.time.dt.hour, (0, 12))).transpose("time", "longitude", "latitude")
        np.savez(a.out / "era5_2019.npz", x=x.values.astype(np.float32), time=x.time.values)


def check(a: argparse.Namespace) -> None:
    """Follow all storms of 2019 in ERA5 from every 00 UTC with 34 kt: share of centres found and distance to the best track."""
    d = np.load(a.out / "era5_2019.npz")
    x, index = d["x"], {str(t)[:16]: i for i, t in enumerate(d["time"])}
    for contour in (50.0, 100.0, 200.0):  # Pa; CONTOUR is the one used
        found: Dict[int, list] = {h: [] for h in LEADS}
        for storm in json.loads((a.out / "best_tracks_2019.json").read_text()).values():  # one storm at a time
            for t in starts(storm)[1]:
                times = [str(np.datetime64(t) + h * HOUR)[:16] for h in LEADS]
                got = track(np.stack([x[index[s]] for s in times]), *storm[t][:2], contour)
                for h, s, g in zip(LEADS, times, got):  # only while the storm has 34 kt
                    if s in storm and storm[s][2] >= 34:
                        found[h].append(float(distance(*g[:2], *storm[s][:2])) * 111.195)
        print(f"contour {contour / 100:.0f} hPa | " + " | ".join(
            f"{h} h: {np.isfinite(v).mean() * 100:.0f}% of {len(v)}, median {np.nanmedian(v):.0f} km, 90% below {np.nanquantile(v, 0.9):.0f}" for h, v in found.items()))


def forecast(a: argparse.Namespace) -> None:
    """50 members of Loocas from every start."""
    from loocas.config import steps_to
    from loocas.data.store import ERA5Store
    from loocas.evaluation.grid import SCORED, ToWeatherBenchGrid
    from loocas.inference.forecast import Forecaster
    store, model, grid = ERA5Store(a.data_dir, [2020]), Forecaster(a.checkpoint), ToWeatherBenchGrid("cuda")
    for start in all_starts(a.out):
        if (a.out / file_name("loocas", start)).exists():
            continue
        fields = {lead: grid(state)[:, SCORED.index(MSLP)].float().cpu().numpy() for lead, state in
                  model.run(store, store.index_of(np.datetime64(start, "h")), steps_to(max(LEADS)), MEMBERS) if lead in LEADS}
        np.savez(a.out / file_name("loocas", start), x=np.stack([fields[h] for h in LEADS], 1))
        print(start, flush=True)


def errors(out: Path, storm: Dict[str, tuple], start: str) -> dict:
    """Tracks of both models and, per lead, the errors in km: mean over members, of the mean position, and the members with a track."""
    result = {}
    for model in ("loocas", "ifs"):
        x = np.load(out / file_name(model, start))["x"]
        tracks = np.stack([track(member, *storm[start][:2]) for member in x])
        rows = []
        for n, h in enumerate(LEADS):  # NaN where the storm is weaker than 34 kt or gone
            now = storm.get(str(np.datetime64(start) + h * HOUR)[:16])
            ok = np.isfinite(tracks[:, n, 0])
            if now is None or now[2] < 34 or not ok.any():
                rows.append([np.nan, np.nan, int(ok.sum())])
            else:
                mean = tracks[ok, n].mean(0)
                rows.append([float(distance(tracks[ok, n, 0], tracks[ok, n, 1], *now[:2]).mean()) * 111.195, float(distance(*mean[:2], *now[:2])) * 111.195, int(ok.sum())])
        result[model], result[f"{model}_tracks"] = np.array(rows), tracks
    return result


def score(a: argparse.Namespace) -> None:
    """Both tests: table of errors, and all tracks for the figure."""
    storms, table, saved = hurricanes(a.out), {}, {}
    jobs = [(name, t) for name, s in storms.items() for t in sorted({starts(s)[0], *starts(s)[1]})]
    from multiprocessing import Pool
    with Pool(8) as pool:
        found = dict(zip(jobs, pool.starmap(errors, [(a.out, storms[n], t) for n, t in jobs])))
    for (name, t), e in found.items():
        saved.update({f"{name}|{t}|{m}": e[f"{m}_tracks"].astype(np.float32) for m in ("loocas", "ifs")})
    np.savez_compressed(a.out / "tracks.npz", **saved)
    rng = np.random.default_rng(0)
    for test in ("one_start", "all_starts"):  # the main test and the second test
        table[test] = {}
        for n, h in enumerate(LEADS):
            by_storm, tracked, used = [], [], 0
            for name, s in storms.items():  # mean over the starts of one storm where both models have enough tracks
                e = [found[name, t] for t in ([starts(s)[0]] if test == "one_start" else starts(s)[1])]
                e = [np.stack([x["loocas"][n], x["ifs"][n]]) for x in e]
                tracked += [x[:, 2] for x in e if np.isfinite(x[:, 0]).all()]
                e = [x[:, :2] for x in e if np.isfinite(x[:, 0]).all() and x[:, 2].min() >= FEWEST]
                used += len(e)
                if e:
                    by_storm.append(np.mean(e, 0))
            v = np.array(by_storm)  # (storm, model, error)
            again = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)  # other samples of storms
            ratio = again[:, 0] / again[:, 1] - 1
            table[test][h] = {"storms": len(v), "starts": used, "members_mean_km": v[:, :, 0].mean(0).round(1).tolist(), "std_between_storms_km": v[:, :, 0].std(0, ddof=1).round(1).tolist(),
                              "mean_track_km": v[:, :, 1].mean(0).round(1).tolist(), "std_mean_track_km": v[:, :, 1].std(0, ddof=1).round(1).tolist(),
                              "storms_better": [int((v[:, 0, k] < v[:, 1, k]).sum()) for k in (0, 1)],
                              "change_percent": ((v[:, 0].mean(0) / v[:, 1].mean(0) - 1) * 100).round(1).tolist(),
                              "change_90_percent_range": (np.quantile(ratio, [0.05, 0.95], axis=0).T * 100).round(1).tolist(), "members_tracked": np.mean(tracked, 0).round(1).tolist()}
            print(test, h, json.dumps(table[test][h]))
    table["starts"] = {name: starts(s)[0] for name, s in storms.items()}
    (a.out / "scores.json").write_text(json.dumps(table, indent=1))


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["observe", "check", "forecast", "score"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--best-tracks", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"observe": observe, "check": check, "forecast": forecast, "score": score}[a.part](a)


if __name__ == "__main__":
    main()
