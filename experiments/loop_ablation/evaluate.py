"""Scores a run of train.py, or a released model, on 2019 with every number of loops K and picks the K where the skill saturates.

    torchrun --standalone --nproc_per_node=4 experiments/loop_ablation/evaluate.py runs/loop/x1_poisson --data-dir data/era5

Forecasts of 10 days (12 h steps to day 3, then 24 h) from the same starts for every K and every run. Writes <run>/k_sweep.npz:
rmse (K, lead, variable), power (K, lead, 2), and <run>/k_best.json. 2020 is not used.

The rule for the best K was fixed before any run was scored: the smallest K from 2 to 10 whose score is at most 0.5% above the lowest one.
Score: mean over 19 WeatherBench variables (wind speeds follow from U and V and are left out) and days 1, 3 and 5 of RMSE divided by the RMSE of IFS-HRES.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from loocas.config import TRAINING_STEPS, VALIDATION_YEAR, saved_config, steps_to
from loocas.data.datasets import RolloutWindows, spread_starts
from loocas.data.stats import Normalizer
from loocas.data.store import ERA5Store
from loocas.model.checkpoint import load_model
from loocas.training.validate import IFS_2020, NAMES, forecast_scores, relative_to_ifs
from train import Network


def load(run: Path, device: torch.device):
    """The final model of a run folder, or a model file of the released kind."""
    if run.suffix == ".safetensors":
        return *load_model(run, device), False
    about = json.loads((run / "run.json").read_text())
    with safe_open(str(run / "base.safetensors"), framework="pt") as f:
        config = saved_config(json.loads(f.metadata()["config"]))
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    norm = Normalizer({k.removeprefix("stats."): v for k, v in tensors.items() if k.startswith("stats.")})
    model = Network(config, about["flat"])
    model.load_state_dict({k: v for k, v in tensors.items() if not k.startswith("stats.")})
    model.set_normalization(norm.arrays["state_mean"], norm.arrays["state_std"])
    return model.to(device).eval(), norm.to(device), about["flat"]


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, help="default: the run folder")
    p.add_argument("--starts", type=int, default=128)
    p.add_argument("--loops", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12])
    a = p.parse_args()
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    if world > 1:
        dist.init_process_group("nccl")
    model, norm, flat = load(a.run, device)
    if model.config.grid_state_channels and max(a.loops) > model.config.loops:
        p.error(f"a model with a full-resolution state has filters for {model.config.loops} passes only, use --loops {model.config.loops}")
    store, steps, out = ERA5Store(a.data_dir, [VALIDATION_YEAR - 1, VALIDATION_YEAR]), steps_to(240, TRAINING_STEPS), a.out or a.run
    data = RolloutWindows(store, 240, spread_starts(store, VALIDATION_YEAR, a.starts, 240))
    loops, rmse, power, table = [model.config.loops] if flat else a.loops, [], [], {}
    scored = [i for i, v in enumerate(IFS_2020["hres_rmse"]) if "wind_speed" not in v]  # 19 variables: wind speeds follow from U and V
    for k in loops:  # the same forecasts with every K
        model.config = dataclasses.replace(model.config, loops=k)
        scores = forecast_scores(model, norm, data, steps, 0, rank, world)
        rmse.append(torch.stack([scores[h]["rmse"] for _, h in steps]).cpu().numpy())
        power.append(torch.stack([scores[h]["power"] for _, h in steps]).cpu().numpy())
        table[k] = float(relative_to_ifs(scores, [24, 72, 120], 0)[:, scored].mean())
        if rank == 0:
            print(f"K {k:2d}: score {table[k]:.4f}, Z500 day 1 {scores[24]['rmse'][NAMES.index('geopotential_500')]:.1f}, "
                  f"day 5 {scores[120]['rmse'][NAMES.index('geopotential_500')]:.1f}, day 10 {scores[240]['rmse'][NAMES.index('geopotential_500')]:.1f}", flush=True)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "k_sweep.npz", loops=loops, leads=[h for _, h in steps], variables=NAMES, rmse=np.stack(rmse), power=np.stack(power), starts=len(data))
        allowed = {k: s for k, s in table.items() if 2 <= k <= 10}
        best = min(k for k, s in allowed.items() if s <= 1.005 * min(allowed.values()))
        (out / "k_best.json").write_text(json.dumps({"best": best, "score": table}, indent=1))
        print("best K", best)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
