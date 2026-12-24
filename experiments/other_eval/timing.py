"""Times a 10-day forecast of one model, in the same way for all models.

    python timing.py sonny --weights $OTHER_MODELS --out results/a100/sonny.json
    python timing.py u_cast --weights $OTHER_MODELS --members 1 10 --compile

Every model is a file in models/ with one function:

    load(weights: Path, device: str, compiled: bool) -> (forecast, info)

`forecast(members)` runs 10 days and yields the state after every step, on the GPU. `info` describes the model; info["wait"] is a
function that waits until the GPU has finished.

The clock starts with the inputs on the GPU and stops when the last state is there. Loading, compiling and writing do not count. The
result is the median of several forecasts after warm-up. "ms_per_step" is that time divided by members and by info["steps"], the number
of times the state is moved forward: all networks and all denoising calls of a step belong to it. "seconds_50_members" is the
time for 50 members in equal batches of that size, one after the other. Precision is the one of the released code.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path


def gpu_state() -> dict:
    """Name, clock, temperature, driver and memory in use of the GPUs, as nvidia-smi reports them."""
    keys = ["name", "driver_version", "memory.total", "memory.used", "clocks.sm", "temperature.gpu", "clocks_throttle_reasons.active"]
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(keys)}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return dict(zip(keys, [x.strip() for x in out.splitlines()[0].split(",")])) if out.strip() else {}


def run(forecast, members: int, wait) -> tuple:
    """One forecast: seconds and number of states."""
    wait()
    start, states = time.perf_counter(), 0
    for _ in forecast(members):  # the states are not used
        states += 1
    wait()
    return time.perf_counter() - start, states


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="name of a file in models/")
    p.add_argument("--weights", type=Path, required=True, help="folder that fetch.sh has filled")
    p.add_argument("--members", type=int, nargs="+", default=[1], help="batch sizes to time, in rising order; divisors of 50")
    p.add_argument("--compile", action="store_true", help="use torch.compile (PyTorch models only)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    before = gpu_state()
    forecast, info = importlib.import_module(f"models.{a.model}").load(a.weights, "cuda", a.compile)
    wait = info.pop("wait")
    result = {"model": a.model, "compiled": a.compile, **info, "host": platform.node(), "gpu_before": before, "times": []}
    for members in a.members:  # batch sizes from small to large, until a larger one no longer helps
        try:
            first, states = run(forecast, members, wait)
            slow = first > 120  # long forecasts vary little and need fewer repeats
            for _ in range(0 if slow else a.warmup):  # not counted
                run(forecast, members, wait)
            seconds = [run(forecast, members, wait)[0] for _ in range(2 if slow else a.repeats)]
            middle = statistics.median(seconds)
            row = {"members": members, "seconds": middle, "min": min(seconds), "max": max(seconds), "first_call": first, "states": states,
                   "seconds_50_members": middle * 50 / members, "ms_per_step": 1000 * middle / members / info["steps"]}
        except Exception as e:  # out of memory has a different type in every framework
            row = {"members": members, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        earlier = [t["seconds_50_members"] for t in result["times"]]
        result["times"].append(row)
        print(a.model, "compiled" if a.compile else "as released", json.dumps(row), flush=True)
        result["gpu_after"] = gpu_state()
        if a.out:  # after every batch size, so that an interruption loses little
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(result, indent=1))
        if "error" in row or (earlier and row["seconds_50_members"] > 0.97 * min(earlier)):
            break


if __name__ == "__main__":
    main()
