"""Compares finished runs of train.py on 2019. The first run is the reference; positive changes mean that the other run is worse.

    torchrun --standalone --nproc_per_node=4 experiments/noise_ablation/evaluate.py runs/noise/released runs/noise/no_gate --data-dir data/era5

Forecasts of 10 days with 16 members from 64 starts, in 8 blocks of starts, with the same random numbers for every run. Changes are means
over 19 variables (without wind speeds, which follow from U and V) and five lead times; the number after ± is the standard error over the
blocks. The RMSE is that of the ensemble mean, corrected for the finite number of members. Scores are kept in <run>/scores.npz.
2020 is not used.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import variants
from loocas.config import TRAINING_STEPS, VALIDATION_YEAR, steps_to
from loocas.data.datasets import RolloutWindows, spread_starts
from loocas.data.store import ERA5Store
from loocas.training import validate
from train import forget_first

BLOCKS, DAYS = 8, range(1, 11)
COLUMNS = [validate.NAMES.index(v) for v in validate.IFS_2020["ens_crps"] if "wind_speed" not in v]


def score(run: Path, a: argparse.Namespace, rank: int, world: int, device: torch.device) -> None:
    """Forecast from all starts and write (block, day, variable) arrays."""
    variant = json.loads((run / "run.json").read_text())["variant"]
    model, norm = variants.load(run / "ensemble_rollout.safetensors", device, variant)
    store = ERA5Store(a.data_dir, [VALIDATION_YEAR - 1, VALIDATION_YEAR])
    starts, found = spread_starts(store, VALIDATION_YEAR, a.starts, 240), {"crps": [], "rmse": [], "ratio": []}
    for b in range(BLOCKS):  # blocks of starts give the uncertainty
        s = validate.forecast_scores(model, norm, RolloutWindows(store, 240, starts[b::BLOCKS]), steps_to(240, TRAINING_STEPS), a.members, rank, world)
        get = lambda key: torch.stack([s[24 * d][key] for d in DAYS]).cpu().numpy()
        ratio = get("spread_skill")
        found["crps"].append(get("crps"))
        found["rmse"].append(get("rmse") / np.sqrt(1 + ratio ** 2 / a.members))  # error of the mean of infinitely many members
        found["ratio"].append(ratio)
    if rank == 0:
        np.savez(run / "scores.npz", variables=validate.NAMES, members=a.members, starts=len(starts), **{k: np.stack(v) for k, v in found.items()})


def change(base: dict, run: dict, key: str, days: slice) -> tuple:
    """Mean change in percent and its standard error. Squared errors are averaged over blocks, not their roots."""
    x, y = (f[key][:, days][:, :, COLUMNS] for f in (base, run))
    mean = (lambda z: np.sqrt((z ** 2).mean(0))) if key == "rmse" else (lambda z: z.mean(0))
    return 100 * (mean(y) / mean(x) - 1).mean(), 100 * (y / x - 1).mean((1, 2)).std(ddof=1) / len(x) ** 0.5


def compare(runs: list) -> None:
    """Print the table."""
    base = np.load(runs[0] / "scores.npz")
    print("| Run | Days | CRPS | RMSE | Spread / error |\n|:--|:--|--:|--:|--:|")
    for run in runs:  # two lines per run
        x = np.load(run / "scores.npz")
        assert (x["starts"], x["members"]) == (base["starts"], base["members"]), f"{run} was scored with other settings"
        for text, days in (("1-5", slice(0, 5)), ("6-10", slice(5, 10))):
            (c, dc), (r, dr) = change(base, x, "crps", days), change(base, x, "rmse", days)
            print(f"| {run.name} | {text} | {c:+.2f}% ± {dc:.2f} | {r:+.2f}% ± {dr:.2f} | {x['ratio'][:, days][:, :, COLUMNS].mean():.3f} |")


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--starts", type=int, default=64)
    p.add_argument("--members", type=int, default=16)
    a = p.parse_args()
    if a.starts < BLOCKS:
        p.error(f"--starts must be at least {BLOCKS}, one for each block")
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    todo = [r for r in a.runs if not (r / "scores.npz").exists()]
    if todo:
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        if world > 1:
            dist.init_process_group("nccl")
        validate.rollout = forget_first(validate.rollout)
        for run in todo:  # finished scores are not computed again
            score(run, a, rank, world, device)
        if world > 1:
            dist.destroy_process_group()
    if rank == 0:
        compare(a.runs)


if __name__ == "__main__":
    main()
