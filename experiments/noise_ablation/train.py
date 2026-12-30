"""Trains the ensemble with a changed noise layer: which parts of the noise layer are needed?

    torchrun --standalone --nproc_per_node=4 experiments/noise_ablation/train.py --variant no_gate \\
        --data-dir data/era5 --init checkpoints/attention-only-rollout.safetensors --out-dir runs/noise/no_gate

README.md says how to get this starting model, the first version of Loocas.

Every variant (see variants.py) starts from the same deterministic model, with the same seed, data order and settings: the three ensemble
stages of configs/loocas.yaml, shortened to 1,000 + 5,000 + 2,000 updates, or to 300 + 200 + 100 with --short. The same command continues
an interrupted run. Compare finished runs with evaluate.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch.distributed as dist

import variants
from loocas.training import train as released
from loocas.training import validate

STAGES = ["noise_warmup", "ensemble", "ensemble_rollout"]
LONG = ["ensemble.steps=5000", "ensemble_rollout.steps=2000", "ensemble_rollout.lr=3.5e-5", "ensemble_rollout.final_lr=3.5e-5", "ensemble_rollout.decay=0"]
SHORT = LONG + ["noise_warmup.steps=300", "ensemble.steps=200", "ensemble.warmup=30", "ensemble.validate=200", "ensemble_rollout.steps=100",
                "ensemble_rollout.ramp=30", "ensemble_rollout.warmup=15", "ensemble_rollout.validate=100"]


class Trainer(released.Trainer):
    """The released trainer with another noise layer."""

    def prepare(self, c: dict) -> None:
        """Also freeze what the variant does not use."""
        super().prepare(c)
        variants.freeze(self.model, self.a.variant, c["type"] == "ensemble_rollout")

    def loss(self, c: dict, step: int, batch: tuple):
        """Every batch is a new forecast, so it starts without a memory."""
        if self.model.memory is not None:
            self.model.memory.clear()
        return super().loss(c, step, batch)


def forget_first(rollout):
    """Forecasts for scores also start without a memory."""
    def run(model, *args, **kwargs):
        """Clear the memory, then forecast."""
        if model.memory is not None:
            model.memory.clear()
        yield from rollout(model, *args, **kwargs)
    return run


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, help=f"{', '.join(variants.NAMES)}, or several joined with +")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True, help="deterministic model, the result of the stage `rollout`")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--short", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="STAGE.SETTING=VALUE")
    p.add_argument("--hours", type=float, default=1e9, help="stop and save after this time")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-years", type=int, nargs="*", help="only for tests; default 1979-2018")
    p.add_argument("--log-every", type=int, default=50)
    a = p.parse_args()
    variants.split(a.variant)
    released.load_model = lambda path, device: variants.load(path, device, a.variant)
    validate.rollout = forget_first(validate.rollout)
    config = Path(__file__).resolve().parents[2] / "configs/attention_only.yaml"  # the network of this study
    stages = released.load_stages(config, (SHORT if a.short else LONG) + a.set)
    stages.pop("network")
    trainer = Trainer(a, stages)
    assert not trainer.model.config.grid_state_channels, "this study needs the first version of Loocas, see README.md"
    if trainer.rank == 0:
        about = {"variant": a.variant, "seed": a.seed, "init": str(a.init), "stages": {s: trainer.stages[s] for s in STAGES}}
        (a.out_dir / "run.json").write_text(json.dumps(about, indent=1))
    trainer.log(f"noise variant: {a.variant}")
    for name in STAGES:  # stop at the first stage that did not finish in time
        if not trainer.train(name):
            break
        trainer.a.init = None
    if trainer.world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
