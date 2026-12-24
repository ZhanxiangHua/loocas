"""Downloads the ERA5 states that U-Cast starts from: one year, every 12 hours, public WeatherBench archive, 1.5 degrees, about 6 GB.

    python skill_inputs.py --weights $OTHER_MODELS --year 2020

Writes <weights>/inputs/u_cast_<year>.npy with (time, 70 variables, longitude, latitude from south to north), in the order of U-Cast's
settings, and a small file with the constant fields. Repeat the command after an interruption. Stormer starts from the data of Loocas.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

STORE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"


def main() -> None:
    """Load blocks of 8 times in parallel and write them into one file."""
    import dask
    import xarray as xr
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--year", type=int, default=2020)
    a = p.parse_args()
    dask.config.set(scheduler="synchronous")
    settings = yaml.safe_load((a.weights / "u-cast/configs/config_inference.yaml").read_text())["datamodule"]
    names, folder = settings["input_vars"], a.weights / "inputs"
    # the first forecast also needs the state 12 hours earlier
    times = np.arange(f"{a.year - 1}-12-31T12", f"{a.year + 1}-01-01T00", 12, dtype="datetime64[h]")
    ds = xr.open_zarr(STORE, consolidated=True, storage_options={"token": "anon"}).sortby("latitude")
    ds = ds.sel(time=times.astype("datetime64[ns]"))
    done, final = folder / f"u_cast_{a.year}.parts", folder / f"u_cast_{a.year}.npy"
    done.mkdir(parents=True, exist_ok=True)
    partial = final.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(partial, mode="r+" if partial.exists() else "w+", dtype="<f4", shape=(len(times), len(names), 240, 121))
    groups = {}
    # variables with a level belong together, because one read brings all levels
    for c, name in enumerate(names):
        base, _, level = name.rpartition("_")
        key, level = (base, int(level)) if level.isdigit() else (name, None)
        groups.setdefault(key, []).append((c, level))

    def block(job) -> None:
        """One variable at eight times."""
        key, first = job
        flag = done / f"{key}_{first}"
        if flag.exists():
            return
        part = ds[key].isel(time=slice(first, first + 8)).load()
        for c, level in groups[key]:  # one level at a time
            field = part if level is None else part.sel(level=level)
            out[first:first + 8, c] = field.transpose("time", "longitude", "latitude").values
        flag.touch()
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(block, [(key, first) for first in range(0, len(times), 8) for key in groups]))
    constant = {k: ds[k].load() for k in settings["static_fields"]}
    constant = {k: (v.isel(time=0) if "time" in v.dims else v).transpose("longitude", "latitude").values for k, v in constant.items()}
    np.savez(folder / f"u_cast_{a.year}_constant.npz", times=times, names=np.array(names), **constant)
    out.flush()
    partial.replace(final)
    print("wrote", final)


if __name__ == "__main__":
    main()
