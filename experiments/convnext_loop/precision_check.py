"""What does bfloat16 cost? Gradients, forecasts and time of Loocas in bfloat16, in float32 and with a mixture. One GPU.

    python experiments/convnext_loop/precision_check.py --data-dir data/era5 --model base.safetensors --forecasts base.safetensors loocas-deterministic.safetensors

Matrix products in "float32" use TF32 (10 instead of 23 bits; bfloat16 has 7), as in all our training.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from loocas.config import TRAINING_STEPS, TRAIN_YEARS, VALIDATION_YEAR, steps_to
from loocas.data.datasets import OneStepPairs, RolloutWindows, spread_starts
from loocas.data.store import ERA5Store
from loocas.model.checkpoint import load_model
from loocas.model.grid_state import ConvBlock
from loocas.model.layers import Block
from loocas.training.losses import OneStepLoss
from loocas.training.precision import in_precision
from loocas.training.validate import NAMES, forecast_scores

SHOWN = ["geopotential_500", "temperature_500", "u_component_of_wind_500", "v_component_of_wind_500", "temperature_850", "2m_temperature"]


def set_mode(model, mode: str) -> None:
    """Undo the last mode and wrap the parts of the network that this one changes."""
    blocks, convolutions = ([m for m in model.modules() if isinstance(m, kind)] for kind in (Block, ConvBlock))
    for m, names in [(model, ("forward", "_encode", "_decode"))] + [(b, ("_run", "_attention")) for b in blocks] + [(b, ("forward",)) for b in convolutions]:
        for name in names:
            m.__dict__.pop(name, None)
    if mode == "bf16":
        model.forward = in_precision(model.forward, True)
    elif mode == "float32":
        model.forward = in_precision(model.forward, False)
    elif mode.startswith("float32, attention"):
        for b in convolutions if "convolutions" in mode else []:
            b.forward = in_precision(b.forward, True)
        for b in blocks:
            b._attention = in_precision(b._attention, True)
        model.forward = in_precision(model.forward, False)
    elif mode == "bf16, encoder and decoder float32":
        model._encode, model._decode = in_precision(model._encode, False), in_precision(model._decode, False)
        model.forward = in_precision(model.forward, True)


MODES = ["float32", "bf16", "float32, attention bf16", "float32, attention and convolutions bf16", "bf16, encoder and decoder float32"]


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--forecasts", type=Path, nargs="*", default=[])
    p.add_argument("--batches", type=int, default=32)
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 64
    device = torch.device("cuda")

    # 1. forecasts for 64 starts of 2019
    store = ERA5Store(a.data_dir, [VALIDATION_YEAR - 1, VALIDATION_YEAR])
    data = RolloutWindows(store, 120, spread_starts(store, VALIDATION_YEAR, 64, 120))
    for path in a.forecasts:
        model, norm = load_model(path, device)
        found = {}
        for mode in MODES[:2]:
            set_mode(model, mode)
            found[mode] = forecast_scores(model, norm, data, steps_to(120, TRAINING_STEPS))
        for h in (24, 72, 120):
            change = 100 * (found["bf16"][h]["rmse"] / found["float32"][h]["rmse"] - 1)
            print(f"{path.stem} day {h // 24}: RMSE of bf16 against float32, mean {float(change.mean()):+.3f}%  "
                  + " ".join(f"{v} {float(change[NAMES.index(v)]):+.3f}%" for v in SHOWN), flush=True)

    # 2. gradients: does the difference average out over batches?
    model, norm = load_model(a.model, device)
    model.train().requires_grad_(True)
    criterion, pairs = OneStepLoss(device), OneStepPairs(ERA5Store(a.data_dir, [TRAIN_YEARS[-1]]))

    def batch(n: int, size: int):
        """`size` starts, different for every n."""
        items = [pairs[(int(pairs.starts[(37 * (n * size + j)) % len(pairs)]), 12)] for j in range(size)]
        return torch.stack([i[0] for i in items]).to(device), torch.stack([i[1] for i in items]).to(device)

    def backward(frames, hours) -> float:
        """Loss of a 12 h step; leaves the gradients in the model."""
        before, now, after = frames.unbind(1)
        change = lambda d: norm.normalize_change(d, 12)
        loss = criterion.rmse(model(norm.normalize(now), change(now - before), torch.full((len(now),), 12.0, device=device), hours, loops=4), change(after - now))
        loss.backward()
        return loss.detach()
    total, single = {m: 0.0 for m in MODES}, {m: [] for m in MODES}
    for n in range(a.batches):
        x, g = batch(n, 2), {}
        for mode in MODES:
            set_mode(model, mode)
            model.zero_grad(set_to_none=True)
            backward(*x)
            g[mode] = torch.cat([q.grad.flatten().double() for q in model.parameters() if q.grad is not None])
            total[mode] = total[mode] + g[mode]
            single[mode].append(float((g[mode] - g["float32"]).norm() / g["float32"].norm()))
        if n + 1 in (1, 4, 16, a.batches):
            t = total["float32"]
            print(f"mean gradient of {2 * (n + 1)} starts, distance to float32: " + " | ".join(
                f"{m}: {float((total[m] - t).norm() / t.norm()):.3f}, cosine {float(total[m] @ t / total[m].norm() / t.norm()):.3f}" for m in MODES[1:])
                + f" | norm of the float32 mean {float(t.norm()) / (n + 1):.3f}", flush=True)
    print("single batches: " + " | ".join(f"{m}: {sum(v) / len(v):.3f}" for m, v in single.items()), flush=True)

    # 3. time and memory of one update with batch 4, compiled as in training
    x = batch(0, 4)
    for mode in MODES:
        set_mode(model, mode)
        for b in (m for m in model.modules() if isinstance(m, Block)):
            b._run = torch.compile(b._run, dynamic=False)
        for b in (m for m in model.modules() if isinstance(m, ConvBlock)):
            b.compile(dynamic=False)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for i in range(13):
                if i == 3:
                    torch.cuda.synchronize()
                    clock = time.monotonic()
                backward(*x)
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            print(f"{mode}: {(time.monotonic() - clock) / 10:.3f} s per batch of 4, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
        except torch.OutOfMemoryError:
            print(f"{mode}: out of memory with batch 4", flush=True)


if __name__ == "__main__":
    main()
