"""Year means behind the appendix: power spectra, rank histograms and scores of all 69 variables. Needs a GPU for `run`.

    python experiments/paper_figures/appendix_data.py run checkpoints/loocas-ensemble.safetensors --members 50 --data-dir data/era5 --ref-dir data/reference --out-dir runs/appendix
    python experiments/paper_figures/appendix_data.py run checkpoints/loocas-deterministic.safetensors --members 0 --data-dir data/era5 --ref-dir data/reference --out-dir runs/appendix
    python experiments/paper_figures/appendix_data.py convert experiments/other_eval/results/skill/u_cast_full_scores_2020.npz --out-dir runs/appendix      # also for stormer
    python experiments/paper_figures/appendix_data.py wb2 --out-dir runs/appendix

`run` makes the forecasts of one year. --shard i/n takes every n-th start; when all shards are done, repeat the command with --finish.
`convert` takes the spectra from a file of other_eval/skill.py.
`wb2` downloads the curves of FuXi, Pangu-Weather, GraphCast and IFS behind the spectra page of WeatherBench 2 (a few MB).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "other_eval"))
from skill import BANDS, KINDS, record  # noqa: E402

from loocas.config import VARIABLES, steps_to  # noqa: E402
from loocas.data.store import ERA5Store, forecast_starts  # noqa: E402
from loocas.evaluation.evaluate import Reference  # noqa: E402
from loocas.evaluation.grid import SCORED, ToWeatherBenchGrid  # noqa: E402
from loocas.evaluation.metrics import fair_crps  # noqa: E402
from loocas.inference.forecast import Forecaster  # noqa: E402

WB2_PAGE = "https://researchsites.withgoogle.com/weatherbench/spectra/_dash-update-component"
WB2_VARIABLES = {"Z500": ("Geopotential", 500), "T850": ("Temperature", 850), "Q700": ("Specific Humidity", 700), "U850": ("U Component of Wind", 850), "T2m": ("2m Temperature", 500)}
NATIVE = ["crps", "mse", "var"]  # on the 1.4 degree grid of the model


def native(x: torch.Tensor, truth: torch.Tensor, area: torch.Tensor) -> np.ndarray:
    """NATIVE as area-weighted global means. x: (members, 69, H, W) -> (metric, 69)."""
    error = (x - truth).double()
    var = error.var(0) if len(x) > 1 else torch.zeros_like(error[0])
    return (torch.stack([fair_crps(error), error.mean(0) ** 2, var]) * area).mean((-2, -1)).cpu().numpy()


def run(a: argparse.Namespace, folder: Path) -> None:
    """Forecasts of one shard; every start gets its own file."""
    device = torch.device("cuda")
    forecaster, to_grid = Forecaster(a.file, device=device), ToWeatherBenchGrid(device)
    store, reference = ERA5Store(a.data_dir, [a.year - 1, a.year, a.year + 1]), Reference(a.ref_dir, a.year, device)
    area = torch.cos(torch.deg2rad(-90 + (torch.arange(128, dtype=torch.float64, device=device) + 0.5) * 180 / 128))[:, None]
    area, (i, n) = area / area.mean(), map(int, a.shard.split("/"))
    starts = forecast_starts(store, a.year)
    if a.limit:
        starts = [starts[k] for k in np.linspace(0, len(starts) - 1, a.limit).astype(int)]
    for start in starts[i::n]:  # one start at a time
        path = folder / f"{start}.npz"
        if path.exists():
            continue
        parts = []
        for lead, state in forecaster.run(store, start, steps_to(24 * a.days), a.members):  # score each lead time and forget the state
            valid = store.times[start] + np.timedelta64(lead, "h")
            scores = record(to_grid(state), reference.truth_at(valid), reference.climatology_at(valid), reference.weights)
            truth = torch.from_numpy(store.read([start + lead // 6])).to(device)
            parts.append({"spectra": scores["spectra"], "ranks": scores["ranks"], "native": native(state, truth, area)})
        temporary = path.with_name(f".{path.name}")
        np.savez(temporary, **{k: np.stack([x[k] for x in parts]) for k in parts[0]})
        temporary.replace(path)
        print(f"shard {a.shard}: start {start}", flush=True)


def finish(a: argparse.Namespace, folder: Path, kind: str) -> None:
    """Average over all starts and write the files that appendix.py reads."""
    files, total = sorted(folder.glob("[0-9]*.npz")), {}
    for file in files:  # the sum over all starts
        with np.load(file) as d:
            for k in d.files:
                total[k] = total.get(k, 0) + d[k].astype(np.float64)
    leads = [lead for _, lead in steps_to(24 * a.days)]
    kinds = KINDS if a.members else ["forecast", "ensemble_mean", "era5"]
    save_spectra(a.out_dir / f"spectra/loocas_{kind}.npz", total["spectra"] / len(files), leads, kinds, list(BANDS), SCORED)
    np.savez(a.out_dir / f"native_{kind}.npz", scores=total["native"].transpose(1, 0, 2) / len(files), metrics=NATIVE, leads=leads, variables=VARIABLES)
    if a.members:
        np.savez(a.out_dir / "ranks_loocas.npz", counts=total["ranks"], leads=leads, variables=SCORED)
    print(f"{len(files)} starts, files in {a.out_dir}")


def save_spectra(path: Path, power: np.ndarray, leads, kinds, bands, variables) -> None:
    """power: (lead, kind, band, variable, wavenumber)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, power=power, leads=leads, kinds=kinds, bands=bands, variables=variables)


def download_wb2(folder: Path) -> None:
    """One JSON file per variable and lead time, as the web page receives it."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (variable, level) in WB2_VARIABLES.items():  # variables
        for hours in (24, 120, 240):  # lead times shown in the paper
            file = folder / f"{name}_{hours:03d}h.json"
            if file.exists():
                continue
            values = dict(variable=variable, level=level, lead_time_h=hours, wavenumber="Wavenumber", markers=[])
            body = {"output": "graph.figure", "outputs": {"id": "graph", "property": "figure"}, "changedPropIds": ["lead_time_h.value"],
                    "inputs": [{"id": k, "property": "value", "value": x} for k, x in values.items()], "state": [{"id": "graph", "property": "figure"}]}
            request = urllib.request.Request(WB2_PAGE, json.dumps(body).encode(), {"Content-Type": "application/json"})
            file.write_bytes(urllib.request.urlopen(request, timeout=30).read())
            time.sleep(0.5)  # be polite


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["run", "convert", "wb2"])
    p.add_argument("file", type=Path, nargs="?", help="run: a checkpoint; convert: a file *_full_scores_*.npz")
    p.add_argument("--members", type=int, default=50, help="0 = deterministic forecast")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--ref-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--year", type=int, default=2020)
    p.add_argument("--days", type=int, default=10)
    p.add_argument("--shard", default="0/1", help="i/n: every n-th start, beginning with the i-th")
    p.add_argument("--limit", type=int, help="only so many starts, spread over the year, for a test")
    p.add_argument("--finish", action="store_true")
    a = p.parse_args()
    if a.task == "wb2":
        return download_wb2(a.out_dir / "wb2_spectra")
    if a.file is None:
        p.error("this task needs a file")
    if a.task == "convert":
        with np.load(a.file) as d:
            name = a.file.name.split("_full_scores")[0]
            return save_spectra(a.out_dir / f"spectra/{name}.npz", d["spectra"].astype(np.float64).mean(0), d["leads"], d["spectra_kinds"], d["spectra_bands"], d["variables"])
    kind = "ens" if a.members else "det"
    folder = a.out_dir / f"starts_{kind}"
    folder.mkdir(parents=True, exist_ok=True)
    if not a.finish:
        run(a, folder)
    if a.finish or a.shard == "0/1":
        finish(a, folder, kind)


if __name__ == "__main__":
    main()
