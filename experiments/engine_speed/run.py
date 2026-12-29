"""Speed, memory and accuracy of the turbo engine against the plain PyTorch model on the GPU of this machine.

    python experiments/engine_speed/run.py checkpoints/loocas-ensemble.safetensors data/era5 --out experiments/engine_speed/results/a100.json

Speed: one member for 60 steps of 12 hours, and 50 members for 14 days in batches of 26 and 24. Loading and the first call, which
compiles, do not count. Accuracy: both are compared with the plain model in 32 bit, with the same noise, over four days.
Some cards without a fan of their own, such as the L40, get hot and slow down within a minute. `--cool 55` waits before every measured
run until the card is at 55 degrees Celsius.
On GPUs without bfloat16 units, such as the V100, PyTorch emulates this format, so the plain model is very slow there.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from loocas.config import STEPS, VAR_INDEX, steps_to
from loocas.data.store import ERA5Store
from loocas.inference.turbo.engine import TurboEngine
from loocas.model.checkpoint import load_model
from loocas.rollout import past_hours, rollout


def wait_until_cool(limit: float) -> None:
    """Wait until the GPU is at most `limit` degrees Celsius warm, 10 minutes at the longest."""
    for _ in range(300):  # one look every two seconds
        if float(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True).split()[0]) <= limit:
            return
        time.sleep(2)
    raise RuntimeError(f"the GPU did not cool down to {limit} degrees")


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("data_dir", type=Path)
    p.add_argument("--start", default="2019-03-05T00")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cool", type=float, help="wait before every measured run until the GPU has at most this temperature")
    a = p.parse_args()
    model, norm = load_model(a.checkpoint, "cuda")
    turbo, start = TurboEngine(model, norm), np.datetime64(a.start, "h")
    store = ERA5Store(a.data_dir, [start.astype("datetime64[Y]").item().year])
    i = store.index_of(start)
    observed = {h: torch.from_numpy(store.read([i + h // 6])).cuda() for h in past_hours(STEPS + ((24, 24),))}
    t0 = torch.tensor([store.hours(i)], dtype=torch.float64, device="cuda")

    def run(engine: str, steps, members: int):
        """All states of one forecast, one after the other."""
        noise = torch.Generator("cuda").manual_seed(5)
        if engine == "turbo":
            yield from turbo.run(observed, t0, steps, members, noise)
        else:
            with torch.no_grad():
                yield from ((lead, x) for lead, x, _ in rollout(model, norm, observed, t0, steps, members, generator=noise))

    def seconds(engine: str, steps, batches, repeats: int):
        """Median time for all batches, after a short first call; None if the memory is too small."""
        times = []
        try:
            for repeat in range(repeats + 1):  # the first run is not counted
                torch.cuda.synchronize()
                if a.cool:
                    wait_until_cool(a.cool)
                begin = time.perf_counter()
                for members in batches:
                    for _ in run(engine, steps, members):  # the states are not used
                        pass
                torch.cuda.synchronize()
                times.append(time.perf_counter() - begin)
        except torch.OutOfMemoryError:
            return None
        return float(np.median(times[1:]))

    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    real = torch.amp.autocast
    with mock.patch("torch.amp.autocast", lambda *_, **__: real("cuda", enabled=False)):  # the plain model in 32 bit
        exact = dict(run("standard", steps_to(96), 2))
    z = VAR_INDEX["geopotential_500"]
    for engine in ("turbo", "standard"):
        x = dict(run(engine, steps_to(96), 2))
        result[f"{engine}_z500_difference_day4"] = float((x[96] - exact[96])[:, z].square().mean().sqrt())
        torch.cuda.reset_peak_memory_stats()
        result[f"{engine}_1_member_60_steps"] = seconds(engine, [(12, 12 * k) for k in range(1, 61)], [1], 3)
        result[f"{engine}_50_members_14_days"] = seconds(engine, STEPS, [26, 24], 2)
        result[f"{engine}_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
