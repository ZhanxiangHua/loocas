"""Short pretraining runs that answer: how should the number of loops K be chosen in training, and does sharing weights pay off?

    torchrun --standalone --nproc_per_node=4 experiments/loop_ablation/train.py --data-dir data/era5 --out-dir runs/loop/x1_poisson --size x1 --loops poisson

The network is the first version of Loocas, with attention blocks only. Everything but the tested choice is the first stage ("base") of Loocas, with two epochs instead of 55, a schedule scaled to that length, and
without the extra loss in the middle of the loop, so that the way K is drawn is the only difference between runs. The same command
continues an interrupted run.

--loops   poisson   K from 2 to 10, Poisson with a log-normal rate as in Huginn (https://arxiv.org/abs/2502.05171); used for Loocas
          uniform   K from 2 to 10, all equally likely
          <number>  always the same K
--size    width of the network, see SIZES; parameters grow with its square, everything else stays the same
--flat    no sharing: every pass has its own two blocks, and so have the blocks before and after the loop (2 K + 2 blocks in total).
          Needs a fixed K. Without sharing, the LoRA that adapts shared weights to the pass has no use and is switched off.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from loocas.config import ATTENTION_ONLY, ModelConfig
from loocas.model.network import Loocas, count_parameters
from loocas.training import train as released

# name: (width, hidden width of the feed-forward layer); heads always have 32 features
SIZES = {"x0.25": (160, 384), "x0.5": (288, 704), "x1": (448, 1088), "x2": (704, 1712), "flat_same_size": (256, 544)}
MAX_K = 10


class Network(Loocas):
    """Loocas that can also give every pass its own blocks, and that recomputes whole passes to save memory."""

    def __init__(self, config: ModelConfig, flat: bool = False) -> None:
        """`flat`: no shared weights."""
        super().__init__(config)
        self.recompute_passes, self.flat_a, self.flat_b = False, None, None
        if flat:
            def fresh(block: nn.Module) -> nn.Module:
                """A block of the same shape with its own initial weights."""
                new = copy.deepcopy(block)
                for m in new.modules():  # as in Loocas.reset
                    if isinstance(m, nn.Linear):
                        released_init(m.weight)
                new.reset()
                return new
            self.flat_a, self.flat_b = (nn.ModuleList(fresh(b) for _ in range(config.loops)) for b in (self.core_a, self.core_b))
            self.freeze_sharing_parts()

    def freeze_sharing_parts(self) -> None:
        """Without sharing: no LoRA (B stays 0) and no keys and values of another block."""
        for name, p in self.named_parameters():
            if self.flat_a is not None and ("lora" in name or "kv_anchor" in name):
                p.requires_grad_(False)

    def _loop_pass(self, r, z, condition, inject_dynamics, inject_thermo, first, *rest):
        """One pass, with its own blocks if nothing is shared."""
        shared = self.core_a, self.core_b
        if self.flat_a is not None:
            first = None

        def run(z_, condition_, dynamics_, thermo_):
            """The pass of Loocas. The blocks are chosen in here, because a recomputed pass runs again later."""
            if self.flat_a is not None:
                self._modules["core_a"], self._modules["core_b"] = self.flat_a[r], self.flat_b[r]
            try:
                return super(Network, self)._loop_pass(r, z_, condition_, dynamics_, thermo_, first, *rest)
            finally:
                self._modules["core_a"], self._modules["core_b"] = shared
        if self.recompute_passes and torch.is_grad_enabled():
            return checkpoint(run, z, condition, inject_dynamics, inject_thermo, use_reentrant=False)
        return run(z, condition, inject_dynamics, inject_thermo)


def released_init(weight: torch.Tensor) -> None:
    """The initial weights of Loocas."""
    from loocas.model.layers import init_weight
    init_weight(weight)


def draw(rule: str, seed: int, step: int) -> int:
    """K for one update, equal on all GPUs."""
    if rule == "poisson":
        return released.random_loops(seed, step)
    if rule == "uniform":
        return int(np.random.default_rng([seed, 1, step]).integers(2, MAX_K + 1))
    return int(rule)


class Trainer(released.Trainer):
    """The released trainer with another network and another rule for K."""

    def __init__(self, a: argparse.Namespace, stages: dict) -> None:
        """Replace the network that the released trainer would build."""
        width, ffn = SIZES[a.size]
        self.train_k = a.loops
        config = ModelConfig(width=width, heads=width // 32, ffn_width=ffn, loops=int(a.loops) if a.loops.isdigit() else 4, **{**ATTENTION_ONLY, "embedder_width": width})
        released.Loocas = lambda *_: Network(config, a.flat)
        super().__init__(a, stages)

    def prepare(self, c: dict) -> None:
        """The released trainer makes all weights trainable, so the parts that a network without sharing does not use are frozen again."""
        super().prepare(c)
        self.model.freeze_sharing_parts()

    def loss(self, c: dict, step: int, batch: tuple):
        """One step with a K drawn by the rule; gradients flow through all passes."""
        frames, t0, last = batch
        dt, k = int(last[0]), draw(self.train_k, self.a.seed + 101, step)
        x, previous, target, next_state = self.one_step(frames, dt)
        self.model.recompute_passes = k * self.model.config.width > self.a.memory * 448
        with self.autocast():
            prediction = self.model(x, previous, torch.full((len(x),), float(dt), device=self.device), t0, loops=k)
        return self.criterion(prediction, target, self.after(x, prediction, dt), next_state, dt), {"dt": dt, "loops": k}


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--size", choices=list(SIZES), default="x1")
    p.add_argument("--loops", required=True)
    p.add_argument("--flat", action="store_true")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hours", type=float, default=1e9)
    p.add_argument("--memory", type=float, default=6, help="more passes than this (at the width of x1) are recomputed in the backward pass")
    p.add_argument("--validate", type=int, help="updates between validations; default: 8 per run")
    p.add_argument("--log-every", type=int, default=50)
    a = p.parse_args()
    a.init, a.workers, a.train_years, a.stages = None, 4, None, ["base"]
    steps = round(1825 * a.epochs)
    stage = {"type": "one_step", "from": None, "steps": steps, "batch": 4, "lr": 5e-4, "final_lr": 1e-5, "warmup": min(300, steps // 4), "decay": 0.35,
             "ema": 0.998, "clip": 1.0, "steps_12h": 0.7, "validate": a.validate or steps // 8}
    trainer = Trainer(a, {"base": stage})
    noise = {id(q) for q in trainer.model.noise_parameters()}
    if trainer.rank == 0:
        about = {"size": a.size, "loops": a.loops, "flat": a.flat, "epochs": a.epochs, "seed": a.seed, "stage": stage, "gpus": trainer.world,
                 "parameters": sum(q.numel() for q in trainer.model.parameters() if q.requires_grad and id(q) not in noise)}
        (a.out_dir / "run.json").write_text(json.dumps(about, indent=1))
        print(about, flush=True)
    trainer.train("base")
    if trainer.device.type == "cuda":
        trainer.log(f"largest memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if trainer.world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
