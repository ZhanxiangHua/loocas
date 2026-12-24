"""Forecasts of one year with U-Cast, Stormer or Sonny, scored in the same way as Loocas. For models without official 2020 scores.

    python skill.py u_cast --weights $OTHER_MODELS --ref-dir data/reference --out-dir results/skill --shard 0/4     # one per GPU
    python skill.py u_cast --weights $OTHER_MODELS --ref-dir data/reference --out-dir results/skill --finish

u_cast   the deep ensemble of the paper: 50 members from four networks (13, 13, 12, 12), run by the authors' own functions
stormer  mean of three forecasts with steps of 6, 12 and 24 hours; needs --data-dir, the 1.4 degree data of Loocas
sonny    the same mean; starts from the 1.5 degree states of skill_inputs.py

Every start gets one file with everything needed for later questions, for 23 variables on the 1.5 degree grid of WeatherBench:
  scores    (METRICS, lead, region, variable), averages over 34 regions; products f, o: forecast and truth minus climatology
  spectra   zonal power (lead, KINDS, BANDS, variable, wavenumber)
  ranks     how often the truth has each rank among the members (lead, variable, members + 1)
  mean, std ensemble mean and spread at every point, on full days; `deviation`: all members of four variables
--finish joins the starts, and writes a file with the names of the official WeatherBench scores.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"  # no progress bars from the released code

import numpy as np
import torch

from loocas.data.store import ERA5Store, forecast_starts
from loocas.evaluation.evaluate import Reference
from loocas.evaluation.grid import LAT, SCORED, ToWeatherBenchGrid
from loocas.evaluation.metrics import fair_crps, summarize, to_dataset
from loocas.evaluation.metrics import METRICS as BASIC

METRICS = BASIC + ["mae_of_mean", "member_mae", "member_mse", "member_fo", "member_ff"]
KINDS, BANDS = ["members", "ensemble_mean", "era5"], {"30-60": (30, 60), "0-20": (0, 20)}
KEEP_MEMBERS = ["2m_temperature", "mean_sea_level_pressure", "10m_wind_speed", "geopotential_500"]


def record(p: torch.Tensor, truth: torch.Tensor, climatology: torch.Tensor, weights: torch.Tensor) -> dict:
    """All scores of one lead time. p: (members, 23, lon, lat)."""
    error, mean = p - truth, p.mean(0)
    f, o, single = mean - climatology, truth - climatology, p - climatology
    var = p.var(0) if len(p) > 1 else torch.zeros_like(mean)
    maps = [fair_crps(error), (mean - truth) ** 2, var, mean - truth, f * o, f * f, o * o, (mean - truth).abs(), error.abs().mean(0),
            (error ** 2).mean(0), (single * o).mean(0), (single ** 2).mean(0)]
    lat, power = torch.from_numpy(np.abs(LAT)).to(p.device), []
    for x in (p, mean[None], truth[None]):  # in the order of KINDS
        q = torch.fft.rfft(x, dim=-2).abs().square() / p.shape[-2] ** 2
        power.append(torch.stack([q[..., (lat >= south) & (lat <= north)].mean((0, -1)) for south, north in BANDS.values()]))
    ranks = (p < truth).sum(0).flatten(1)
    return {"scores": torch.stack([torch.einsum("cxy,rxy->rc", m, weights) for m in maps]).cpu().numpy(), "spectra": torch.stack(power).float().cpu().numpy(),
            "ranks": torch.stack([torch.bincount(r, minlength=len(p) + 1) for r in ranks]).int().cpu().numpy(), "mean": mean.float().cpu().numpy(),
            "std": var.sqrt().float().cpu().numpy(), "deviation": (p - mean)[:, [SCORED.index(v) for v in KEEP_MEMBERS]].half().cpu().numpy()}


class UCast:
    """The four networks of the deep ensemble. Everything between input and output is the released code."""
    leads, members = list(range(12, 241, 12)), 50

    def __init__(self, a: argparse.Namespace, device: torch.device) -> None:
        """Load the networks, the normalisation and the input file."""
        import yaml
        sys.path.append(str(a.weights / "u-cast"))
        import run_inference_standalone as released
        from models.u_cast import network
        settings = yaml.safe_load((a.weights / "u-cast/configs/config_inference.yaml").read_text())
        self.released, self.device, self.names = released, device, settings["datamodule"]["input_vars"]
        files = ["ucast.ckpt", "ucast_de2.ckpt", "ucast_de3.ckpt", "ucast_de4.ckpt"]
        self.networks = [network(a.weights, a.weights / "u-cast", settings, str(device), f) for f in files]
        self.states = np.load(a.weights / f"inputs/u_cast_{a.year}.npy", mmap_mode="r")
        constant = np.load(a.weights / f"inputs/u_cast_{a.year}_constant.npz")
        self.times = constant["times"]
        fields = np.stack([constant[k] for k in settings["datamodule"]["static_fields"]]).astype(np.float32)
        self.static = torch.from_numpy((fields - fields.mean((1, 2), keepdims=True)) / fields.std((1, 2), keepdims=True))
        import xarray as xr
        stats, sst = a.weights / "weights/u-cast", "sea_surface_temperature"
        lowest = float(xr.open_dataset(stats / "era5_min.nc")[sst].values.item())
        land = np.isnan(self.states[0, self.names.index(sst)])
        self.normalizer = released.NaNCleaner(released.load_normalizer(stats, self.names), mask=land, sea_surface_temperature=lowest).to(device)
        self.starts = list(self.times[1:])

    def run(self, start: np.datetime64):
        """Yield (lead, fields (50, 23, lon, lat)). The random numbers depend only on the start."""
        i = int(np.searchsorted(self.times, start))
        now = torch.from_numpy(np.array(self.states[i - 1:i + 1])).to(self.device)
        hours = start + 12 * np.arange(-1, 21).astype("timedelta64[h]")
        batch = {"dynamics_normed": self.normalizer.normalize({v: now[:, c].clone() for c, v in enumerate(self.names)}),
                 "dynamics_raw": {v: torch.zeros(len(hours), 1, 1) for v in self.names},  # only for scores of the released code, which we do not use
                 "forcing": self.released.compute_forcings(hours, np.linspace(0, 358.5, 240), (240, 121)), "static_condition": self.static}
        torch.manual_seed(int(start.astype("datetime64[h]").astype(np.int64)))
        runs = [self.released.run_autoregressive_inference(model, batch, self.names, self.normalizer, window=2, prediction_horizon=20, ensemble_size=n,
                                                           device=str(self.device))["preds_raw"]
                for model, n in zip(self.networks, self.released._distribute_members(self.members, 4))]
        for j, lead in enumerate(self.leads):  # one lead time at a time
            get = lambda v: torch.cat([r[v][:, j] for r in runs]).to(self.device, torch.float64)
            fields = []
            for v in SCORED:  # wind speed comes from the two components
                parts = [v.replace("wind_speed", f"{c}_component_of_wind") for c in "uv"]
                fields.append(torch.hypot(get(parts[0]), get(parts[1])) if "wind_speed" in v else get(v))
            yield lead, torch.stack(fields, 1)


class Stormer:
    """The mean of three step lengths, on the grid of Loocas."""
    leads, members = list(range(24, 241, 24)), 0

    def __init__(self, a: argparse.Namespace, device: torch.device) -> None:
        """Load the network and open the data."""
        from loocas.config import VARIABLES
        from models.stormer import load
        self.forecast, _ = load(a.weights, str(device), a.compile)
        self.device, self.to_grid = device, ToWeatherBenchGrid(device)
        self.store = ERA5Store(a.data_dir, [a.year - 1, a.year])
        self.starts = [self.store.times[i] for i in forecast_starts(self.store, a.year)]
        self.order = [VARIABLES.index(v) for v in self.forecast.names]
        self.back = [self.forecast.names.index(v) for v in VARIABLES]

    def run(self, start: np.datetime64):
        """Yield (lead, fields (1, 23, lon, lat))."""
        i = self.store.index_of(start)
        x = torch.from_numpy(self.store.read(range(i, i + 1))[:, self.order]).to(self.device)
        for lead, state in zip(self.leads, self.forecast.average(x)):  # one state per day
            yield lead, self.to_grid(state[:, self.back].float())


class Sonny:
    """The mean of three step lengths, on the grid of WeatherBench without the row at the south pole."""
    leads, members = list(range(24, 241, 24)), 0

    def __init__(self, a: argparse.Namespace, device: torch.device) -> None:
        """Load the network and open the states."""
        from models.sonny import load
        self.forecast, _ = load(a.weights, str(device), a.compile)
        self.states, constant = np.load(a.weights / f"inputs/u_cast_{a.year}.npy", mmap_mode="r"), np.load(a.weights / f"inputs/u_cast_{a.year}_constant.npz")
        self.device, self.times, names = device, constant["times"], [str(n) for n in constant["names"]]
        self.starts, self.order = list(self.times[1:]), [names.index(v) for v in self.forecast.names]

    def run(self, start: np.datetime64):
        """Yield (lead, fields (1, 23, lon, lat))."""
        now = np.array(self.states[int(np.searchsorted(self.times, start))])[self.order, :, 1:]
        days = self.forecast.average(torch.from_numpy(now).to(self.device).transpose(-1, -2)[None])
        for lead, state in zip(self.leads, days):  # one state per day; the missing row is a copy of its neighbour
            x = torch.cat([state[:, :, :1], state], 2).transpose(-1, -2).double()
            get = lambda v: x[:, self.forecast.names.index(v)]
            fields = [torch.hypot(*(get(v.replace("wind_speed", f"{c}_component_of_wind")) for c in "uv")) if "wind_speed" in v else get(v) for v in SCORED]
            yield lead, torch.stack(fields, 1)


def finish(a: argparse.Namespace, folder: Path, model) -> None:
    """Join all starts and write the two result files."""
    files = sorted(folder.glob("[0-9]*.npz"))
    parts = [np.load(f) for f in files]
    joined = {k: np.stack([p[k] for p in parts]) for k in ("scores", "spectra", "ranks")}
    regions = [str(r) for r in np.load(folder / "regions.npy")]
    np.savez(a.out_dir / f"{a.model}_full_scores_{a.year}.npz", starts=np.array([f.stem for f in files]), leads=model.leads, regions=regions, variables=SCORED,
             metrics=METRICS, spectra_kinds=KINDS, spectra_bands=list(BANDS), **joined)
    s = joined["scores"].astype(np.float64)
    summary = summarize(s[:, [METRICS.index(m) for m in BASIC]], model.members)
    summary["mae"] = s[:, METRICS.index("mae_of_mean")].mean(0)
    ds = to_dataset(summary, model.leads, regions)
    # error of the wind vector, from the errors of its two components
    for name, u in (("10m_wind", "10m_u_component_of_wind"), ("wind", "u_component_of_wind")):
        key = "mean_rmse" if model.members else "rmse"
        ds[f"vector_{key}.{name}"] = np.sqrt(ds[f"{key}.{u}"] ** 2 + ds[f"{key}.{u.replace('u_comp', 'v_comp')}"] ** 2)
    ds.attrs = {"model": a.model, "members": model.members, "starts": len(files)}
    ds.to_netcdf(a.out_dir / f"{a.model}_vs_era5_240x121_{a.year}.nc", engine="h5netcdf")
    metric = "crps" if model.members else "rmse"
    print(f"{len(files)} starts, {metric} on days 1, 3, 5, 7, 10")
    for v in ("geopotential_500", "temperature_850", "2m_temperature"):  # a first look
        print(v, summary[metric][[model.leads.index(24 * d) for d in (1, 3, 5, 7, 10)], 0, SCORED.index(v)].round(3).tolist())


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=["u_cast", "stormer", "sonny"])
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--year", type=int, default=2020)
    p.add_argument("--shard", default="0/1", help="i/n: every n-th start, beginning with the i-th")
    p.add_argument("--limit", type=int, help="only so many starts, spread over the year, for a test")
    p.add_argument("--compile", action="store_true", help="Stormer and Sonny: the compiled version, same forecasts")
    p.add_argument("--finish", action="store_true")
    a = p.parse_args()
    kind, folder = {"u_cast": UCast, "stormer": Stormer, "sonny": Sonny}[a.model], a.out_dir / f"{a.model}_{a.year}"
    folder.mkdir(parents=True, exist_ok=True)
    if a.finish:
        return finish(a, folder, kind)
    device = torch.device("cuda")
    model, reference = kind(a, device), Reference(a.ref_dir, a.year, device)
    np.save(folder / f".regions{os.getpid()}.npy", np.array(reference.regions))
    (folder / f".regions{os.getpid()}.npy").replace(folder / "regions.npy")
    starts = model.starts if not a.limit else [model.starts[i] for i in np.linspace(0, len(model.starts) - 1, a.limit).astype(int)]
    i, n = map(int, a.shard.split("/"))
    for count, start in enumerate(starts[i::n]):  # one start at a time
        path = folder / f"{str(start.astype('datetime64[h]')).replace('-', '')}.npz"
        if path.exists():
            continue
        clock, parts = time.monotonic(), []
        with torch.no_grad():
            for lead, fields in model.run(start):  # score each lead time and forget the forecast
                assert torch.isfinite(fields).all(), f"{start}: not finite at {lead} h"
                valid = start + np.timedelta64(lead, "h")
                parts.append(record(fields, reference.truth_at(valid), reference.climatology_at(valid), reference.weights))
        days = [j for j, lead in enumerate(model.leads) if lead % 24 == 0]
        out = {k: np.stack([x[k] for x in parts], 1 if k == "scores" else 0) for k in ("scores", "spectra", "ranks")}
        out |= {k: np.stack([parts[j][k] for j in days]) for k in (("mean", "std", "deviation") if model.members else ("mean",))}
        temporary = path.with_name(f".{path.name}")
        np.savez(temporary, **out)
        temporary.replace(path)
        print(f"shard {a.shard}: {count + 1} of {len(starts[i::n])}, {path.stem}, {time.monotonic() - clock:.1f} s", flush=True)


if __name__ == "__main__":
    main()
