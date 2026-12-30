"""Error and small-scale detail of several deterministic models out to day 10, from the same starts of 2019.

    torchrun --standalone --nproc_per_node=4 experiments/convnext_loop/compare_days.py --data-dir data/era5 --out runs/day10.json \\
        --models runs/loocas/rollout_all/003876.safetensors runs/loocas/rollout_all/004104.safetensors

This is how the checkpoint of the stage `rollout` was chosen. `score` is the mean of RMSE / IFS-HRES over 23 variables. `power` is the power of
31 to 60 waves per latitude circle relative to ERA5, for Z500 and U850. `not_better` lists the variables with a larger error than IFS-HRES.
--per-month N takes N starts at 00 UTC and N at 12 UTC from every month, evenly spread, instead of --starts.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from loocas.config import TRAINING_STEPS, VALIDATION_YEAR, steps_to
from loocas.data.datasets import ERA5Store, RolloutWindows, spread_starts
from loocas.model.checkpoint import load_model
from loocas.training.validate import IFS_2020, NAMES, forecast_scores, relative_to_ifs

DAYS = tuple(range(1, 11))


def even_starts(store: ERA5Store, n: int) -> list:
    """`n` starts at 00 UTC and `n` at 12 UTC from every month of the validation year whose 10-day forecasts end within the year."""
    first, last = np.datetime64(f"{VALIDATION_YEAR}-01-01T00", "h"), np.datetime64(f"{VALIDATION_YEAR}-12-31T18", "h") - np.timedelta64(240, "h")
    hours, months, picked = store.times.astype(np.int64) % 24, store.times.astype("datetime64[M]").astype(np.int64) % 12, []
    for month in range(12):
        for hour in (0, 12):
            ok = np.nonzero((store.times >= first) & (store.times <= last) & (months == month) & (hours == hour))[0]
            middle = (np.arange(n) + (0.25 if hour == 0 else 0.75)) / n * len(ok)  # 12 UTC starts lie between the 00 UTC starts
            picked += [int(i) for i in ok[middle.astype(int)]]
    assert len(set(picked)) == 24 * n
    return sorted(picked)


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True, metavar="FILE")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--starts", type=int, default=64)
    p.add_argument("--per-month", type=int, default=0)
    a = p.parse_args()
    rank, world, device = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    store = ERA5Store(a.data_dir, [VALIDATION_YEAR - 1, VALIDATION_YEAR])
    data = RolloutWindows(store, 240, even_starts(store, a.per_month) if a.per_month else spread_starts(store, VALIDATION_YEAR, a.starts, 240))
    found = json.loads(a.out.read_text()) if a.out.exists() else {}
    for entry in a.models:  # results are added to those in the file
        model, norm = load_model(entry, device)
        scores = forecast_scores(model.eval(), norm, data, steps_to(240, TRAINING_STEPS), 0, rank, world)
        ratio = relative_to_ifs(scores, [24 * d for d in DAYS], 0)
        found[entry] = {"days": DAYS, "starts": len(data), "ratio": ratio.tolist(),
                        "not_better": [[v for v, x in zip(IFS_2020["hres_rmse"], r) if x >= 1] for r in ratio], "score": [float(r.mean()) for r in ratio], "wins": [int((r < 1).sum()) for r in ratio],
                        "power": [scores[24 * d]["power"].tolist() for d in DAYS], "rmse": {h: dict(zip(NAMES, s["rmse"].tolist())) for h, s in scores.items()}}
        if rank == 0:
            x = found[entry]
            print(entry, "\n  days", DAYS, "RMSE / IFS-HRES", [round(v, 3) for v in x["score"]], "better on", x["wins"], "of 23")
            print("  worst ratio", [round(max(r), 3) for r in x["ratio"]], "not better", {d: v for d, v in zip(DAYS, x["not_better"]) if v})
            print("  detail Z500, U850", [[round(v, 2) for v in q] for q in x["power"]], flush=True)
    if rank == 0:
        a.out.write_text(json.dumps(found))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
