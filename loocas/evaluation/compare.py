"""Compares our score file with the official WeatherBench scores of other models.

    python -m loocas.evaluation.compare --ours results/ensemble/loocas_vs_era5_240x121_2020.nc --ref-dir data/reference --models ens gencast

For every model: on how many of 19 variables we are better, and by how much on average, at days 1, 3, 5, 7, 10 and 14.
Wind speeds are left out, because they follow from the two wind components. The score files contain them.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from loocas.evaluation.grid import LEVELS, SCORED, SURFACE, UPPER

COUNTED = [i for i, v in enumerate(SCORED) if "wind_speed" not in v]  # positions of the 19 compared variables
LOWER_IS_BETTER = {"crps": True, "mean_rmse": True, "rmse": True, "acc": False}


def scores(ds, metric: str, day: int, region: str = "global") -> Optional[np.ndarray]:
    """23 scores (nan where the file has none), or None if the lead time or the metric is missing."""
    lead = np.timedelta64(24 * day, "h").astype("timedelta64[ns]")
    if lead not in ds.lead_time.values:
        return None
    at, out = ds.sel(lead_time=lead), []
    if "region" in ds.dims:
        at = at.sel(region=region)
    for v in SURFACE + [(v, level) for v in UPPER for level in LEVELS]:  # the same order as `grid.SCORED`
        name, level = v if isinstance(v, tuple) else (v, None)
        x = at.get(f"{metric}.{name}")
        if x is not None and level is not None:
            x = x.sel(level=level) if level in x.level.values else None
        out.append(np.nan if x is None else float(x))
    return None if np.isnan(out).all() else np.array(out)


def main() -> None:
    """Command line, see the top of this file."""
    import xarray as xr
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--year", type=int, default=2020)
    p.add_argument("--models", nargs="+", help="for example: ens hres graphcast; default: every file in <ref-dir>/scores")
    p.add_argument("--metric", choices=list(LOWER_IS_BETTER), help="default: crps for an ensemble, rmse otherwise")
    p.add_argument("--region", default="global")
    a = p.parse_args()
    ours = xr.open_dataset(a.ours, decode_timedelta=True)
    metric = a.metric or ("crps" if "crps.geopotential" in ours else "rmse")
    ending, days = f"_vs_era5_240x121_{a.year}.nc", (1, 3, 5, 7, 10, 14)
    files = [a.ref_dir / "scores" / f"{m}{ending}" for m in a.models] if a.models else sorted((a.ref_dir / "scores").glob(f"*{ending}"))
    print(f"{metric}, {a.region}: variables where we are better / variables compared, mean ratio ours / theirs\n{'':34s}" + "".join(f"{f'day {d}':>15s}" for d in days))
    for path in files:  # one line per model
        with xr.open_dataset(path, decode_timedelta=True) as theirs:
            cells = []
            for d in days:  # one cell per lead time
                x, y = scores(ours, metric, d, a.region), scores(theirs, metric, d, a.region)
                if y is None and metric == "mean_rmse":  # scores of an ensemble mean may be stored as plain RMSE
                    y = scores(theirs, "rmse", d, a.region)
                x, y = (None if z is None else z[COUNTED] for z in (x, y))
                both = np.isfinite(x) & np.isfinite(y) if x is not None and y is not None else np.zeros(1, bool)
                if not both.any():
                    cells.append(f"{'-':>15s}")
                    continue
                better = (x < y if LOWER_IS_BETTER[metric] else x > y)[both].sum()
                cells.append(f"{f'{better}/{both.sum()} {np.mean(x[both] / y[both]):.3f}':>15s}")
        if any("/" in c for c in cells):
            print(f"{path.name.removesuffix(ending):34s}" + "".join(cells))


if __name__ == "__main__":
    main()
