"""Short pretraining runs that answer: do convolution blocks in the loop make a network of the same size learn faster?

    torchrun --standalone --nproc_per_node=4 experiments/convnext_loop/train.py --variant ABC --data-dir data/era5 --out-dir runs/convnext/ABC

The variants are described in network.py. Data, loss, schedule and length (two epochs, K = 4) are those of experiments/loop_ablation, whose runs
x1_4_s42 and x1_4_s43 are the reference. The same command continues an interrupted run. `--speed-test 100` only measures: it makes 100 updates without
validation and then times one forecast step.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist

from loocas.model.grid_state import ConvBlock
from loocas.training import train as released
from network import VARIANTS, build


class Trainer(released.Trainer):
    """The released trainer with another network and a fixed number of loops."""

    def __init__(self, a: argparse.Namespace, stages: dict) -> None:
        """Replace the network that the released trainer would build."""
        released.Loocas = lambda *_: build(a.variant)
        super().__init__(a, stages)
        self.model.recompute_grid = a.recompute_grid
        if a.convolutions_compiled:
            torch._dynamo.config.cache_size_limit = 64   # one version for every pass and batch size
            for m in self.model.modules():
                if isinstance(m, ConvBlock):
                    m.compile(dynamic=False)             # in place, so the names of the weights stay the same

    def loss(self, c: dict, step: int, batch: tuple):
        """One 12 h or 24 h step with K = 4."""
        frames, t0, last = batch
        dt = int(last[0])
        x, previous, target, next_state = self.one_step(frames, dt)
        with self.autocast():
            prediction = self.model(x, previous, torch.full((len(x),), float(dt), device=self.device), t0)
        return self.criterion(prediction, target, self.after(x, prediction, dt), next_state, dt), {"dt": dt}

    @torch.no_grad()
    def time_step(self, repeats: int = 20) -> float:
        """Seconds for one forecast step of one start on one GPU, without torch.compile."""
        self.model.eval()
        x, hours, t0 = torch.randn(1, 69, 128, 256, device=self.device), torch.full((1,), 24.0, device=self.device), torch.full((1,), 438288.0, device=self.device, dtype=torch.float64)
        for i in range(repeats + 5):  # five steps to warm up
            if i == 5:
                torch.cuda.synchronize()
                begin = time.monotonic()
            with self.autocast():
                self.model(x, 0.1 * x, hours, t0)
        torch.cuda.synchronize()
        return (time.monotonic() - begin) / repeats


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hours", type=float, default=1e9)
    p.add_argument("--recompute-grid", action="store_true", help="recompute the full-resolution work in the backward pass: less memory, more time")
    p.add_argument("--compile", dest="convolutions_compiled", action="store_true", help="torch.compile for the convolution blocks")
    p.add_argument("--speed-test", type=int, metavar="UPDATES")
    p.add_argument("--log-every", type=int, default=50)
    a = p.parse_args()
    a.init, a.workers, a.train_years, a.stages = None, 4, None, ["base"]
    steps = a.speed_test or round(1825 * a.epochs)
    stage = {"type": "one_step", "from": None, "steps": steps, "batch": 4, "lr": 5e-4, "final_lr": 1e-5, "warmup": min(300, steps // 4), "decay": 0.35,
             "ema": 0.998, "clip": 1.0, "steps_12h": 0.7, "validate": 0 if a.speed_test else steps // 8}
    trainer = Trainer(a, {"base": stage})
    noise = {id(q) for q in trainer.model.noise_parameters()}
    if trainer.rank == 0:
        about = {"variant": a.variant, "epochs": a.epochs, "seed": a.seed, "stage": stage, "gpus": trainer.world, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                 "recompute_grid": a.recompute_grid, "compile": a.convolutions_compiled, "config": dataclasses.asdict(trainer.model.config),
                 "parameters": sum(q.numel() for q in trainer.model.parameters() if id(q) not in noise)}
        (a.out_dir / "run.json").write_text(json.dumps(about, indent=1))
        print(about, flush=True)
    trainer.train("base")
    if trainer.device.type == "cuda":
        trainer.log(f"largest memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        if a.speed_test:
            trainer.log(f"one forecast step {1000 * trainer.time_step():.1f} ms")
    if trainer.world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
