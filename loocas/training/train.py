"""Trains Loocas, stage by stage. The settings of every stage are in configs/loocas.yaml.

    torchrun --standalone --nproc_per_node=4 -m loocas.training.train --data-dir data/era5 --out-dir runs/loocas

runs all stages in order. `--stages ensemble ensemble_rollout --init checkpoints/...` runs only some of them, starting from a given
model. The same command continues where it stopped: the state is saved every 25 minutes and when `--hours` is over. Every stage
writes <stage>.safetensors, the averaged weights with the best score on 2019; the next stage starts from it.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader

from loocas.config import TRAINING_STEPS, TRAIN_YEARS, VALIDATION_YEAR, VARIABLES, ModelConfig, steps_to
from loocas.data.datasets import OneStepPairs, RolloutWindows, ShuffledStarts, StepLengthBatches, spread_starts
from loocas.data.stats import Normalizer
from loocas.data.store import ERA5Store
from loocas.model.checkpoint import load_model, save_model
from loocas.model.network import Loocas, count_parameters
from loocas.rollout import rollout
from loocas.training.losses import WAVE_MAX, EnsembleLoss, OneStepLoss, RelativeRMSE, Sharpness, ensemble_weights, waves
from loocas.training.optim import AverageWeights, Optimizer, learning_rate
from loocas.training.precision import compile_blocks, train_in_float32
from loocas.training.validate import forecast_scores, relative_to_ifs, windows

MEMBERS = 4  # training members: two pairs with opposite noise
FLOOR_DAYS, FLOOR_POWER = (3, 5, 7, 10), (0.50, 0.42, 0.32, 0.25)  # long_rollout: least small-scale power relative to ERA5


def random_loops(seed: int, step: int) -> int:
    """Number of loops for one update of the base stage: 2 to 10, about 5 to 6 on average, equal on all GPUs.

    Poisson with a log-normal rate, as in Huginn (https://arxiv.org/abs/2502.05171). It teaches the loop to refine the state step
    by step. Only for `loops: random`, as in the first version of Loocas; a network with a full-resolution state always uses four.
    """
    rng = np.random.default_rng([seed, step])
    rate = math.exp(rng.normal(math.log(5.0) - 0.5 * 0.42 ** 2, 0.42))
    return min(10, max(2, int(rng.poisson(rate)) + 1))


def rollout_plan(c: dict, step: int, seed: int) -> Tuple[List[Tuple[int, int]], int]:
    """Forecast steps for one update, and the first of them that is trained. Depends only on the step, so all GPUs agree."""
    if c["type"] == "ensemble_rollout":  # 4 steps (2 days) growing to all steps
        full = steps_to(24 * c["days"], TRAINING_STEPS)
        return full[:min(len(full), 4 + round(4 * step / max(1, c["ramp"])))], 0
    if "window" not in c:  # short forecasts first, then long ones
        return steps_to(24 * (c["short_days"] if step < c["short_share"] * c["steps"] else c["days"]), TRAINING_STEPS), 0
    rng = np.random.default_rng([seed, 14, step])
    if rng.random() < c["anchor_share"]:  # the first days, to keep their quality
        return list(TRAINING_STEPS[:c["anchor_steps"]]), 0
    n = int(rng.integers(c["anchor_steps"] + 1, len(steps_to(24 * c["days"], TRAINING_STEPS)) + 1))
    return list(TRAINING_STEPS[:n]), n - c["window"]  # run freely up to the window, then train through it


class Trainer:
    """Holds the model, the data and the state of the current stage."""

    def __init__(self, a: argparse.Namespace, stages: Dict[str, dict]) -> None:
        """Connect the GPUs, open the data and build or load the model."""
        self.a, self.stages, self.clock = a, stages, time.monotonic()
        self.rank, self.world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
        self.device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.set_float32_matmul_precision("high")
        if self.world > 1:
            dist.init_process_group("nccl" if self.device.type == "cuda" else "gloo", timeout=datetime.timedelta(minutes=45))
        self.out = a.out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.store = ERA5Store(a.data_dir, a.train_years or TRAIN_YEARS)
        self.validation = ERA5Store(a.data_dir, [VALIDATION_YEAR - 1, VALIDATION_YEAR])
        self.usual: Optional[torch.Tensor] = None
        torch.manual_seed(a.seed)
        if a.init:
            self.load(a.init)
        else:
            self.norm = Normalizer.from_file(a.data_dir / "stats.npz", self.device)
            self.model = Loocas(ModelConfig(**getattr(a, "network", {})))
            self.model.static_fields.copy_(torch.from_numpy(np.load(a.data_dir / "static.npy"))[None])
            self.model.set_normalization(self.norm.arrays["state_mean"], self.norm.arrays["state_std"])
            self.model.to(self.device)
            self.speed_up()

    def load(self, path: Path) -> None:
        """Continue with the model of a file."""
        self.model, self.norm = load_model(path, self.device)
        self.speed_up()

    def speed_up(self) -> None:
        """Set the precision of training, and compile the blocks."""
        if self.device.type == "cuda" and getattr(self.a, "precision", "bf16") == "mixed":
            train_in_float32(self.model)
        if self.device.type == "cuda" and getattr(self.a, "compile", False):
            compile_blocks(self.model)

    def log(self, text: str) -> None:
        """Print once, not once per GPU."""
        if self.rank == 0:
            print(text, flush=True)

    # ---- data --------------------------------------------------------------------------------------------------------------
    def batches(self, c: dict, start: int) -> Iterator[tuple]:
        """Endless training batches on the GPU, beginning with batch number `start`."""
        seed = self.a.seed + 1000 * (1 + list(self.stages).index(c["name"]))
        if "steps_12h" in c:
            data = OneStepPairs(self.store)
            sampler = StepLengthBatches(data, c["batch"], self.rank, self.world, (c["steps_12h"], 1 - c["steps_12h"]), seed)
        else:
            data = RolloutWindows(self.store, 24 * c["days"])
            sampler = ShuffledStarts(data, c["batch"], self.rank, self.world, seed)
        workers = self.a.workers
        loader = DataLoader(data, batch_sampler=sampler, num_workers=workers, pin_memory=self.device.type == "cuda",
                            prefetch_factor=2 if workers else None)
        done = start
        while True:  # one round per epoch
            sampler.go_to(done)
            # one batch per round, copied to the GPU
            for frames, t0, last in loader:
                yield frames.to(self.device, non_blocking=True), t0.to(self.device), last
                done += 1

    @torch.no_grad()
    def usual_amplitude(self) -> torch.Tensor:
        """Root mean square amplitude of every east-west wave in ERA5, from 64 states of the last training year: (69, H, WAVE_MAX)."""
        if self.usual is None:
            starts, power = spread_starts(self.store, int(str(self.store.times[-1])[:4]), 64, 24), 0.0
            # add up the power of 64 states spread over the year
            for i in starts:
                x = self.norm.normalize(torch.from_numpy(self.store.read([i])).to(self.device))
                power = power + waves(x)[0].abs().square()
            self.usual = (power / len(starts)).sqrt()
            assert self.usual.shape[-1] == WAVE_MAX
        return self.usual

    def reference(self, c: dict) -> Dict[int, torch.Tensor]:
        """Errors of the model at the start of the stage, per lead time, on the last training year. Losses are relative to them."""
        path = self.out / f"{c['name']}_reference.npz"
        if not path.exists():
            ensemble, year = c["type"] == "ensemble_rollout", int(str(self.store.times[-1])[:4])
            lead = 24 * c.get("days", 1)
            data = RolloutWindows(self.store, lead, spread_starts(self.store, year, 16 if ensemble else 64, lead))
            plans = [steps_to(lead, TRAINING_STEPS)] if "days" in c else [[(12, 12)], [(24, 24)]]
            found: Dict[int, torch.Tensor] = {}
            for steps in plans:  # one forecast, or one for each step length
                scores = forecast_scores(self.model, self.norm, data, steps, 8 if ensemble else 0, self.rank, self.world)
                found.update({h: s["crps" if ensemble else "rmse"] for h, s in scores.items()})
            if self.rank == 0:
                np.savez(path, **{str(h): v.cpu().numpy() for h, v in found.items()})
            self.wait()
        with np.load(path) as f:
            speeds = 1 if c["type"] == "fine_tune" else 4  # one-step training scores the 10 m wind speed only
            return {int(h): torch.tensor(f[h][:len(VARIABLES) + speeds], dtype=torch.float32, device=self.device) for h in f.files}

    # ---- losses ------------------------------------------------------------------------------------------------------------
    def autocast(self):
        """The network runs in bfloat16 on GPUs, losses in float32."""
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def one_step(self, frames: torch.Tensor, dt: int) -> Tuple[torch.Tensor, ...]:
        """Normalised state, last change, true next change and true next state from the states at t0 - dt, t0 and t0 + dt."""
        before, now, after = frames.unbind(1)
        change = lambda d: self.norm.normalize_change(d, dt)
        return self.norm.normalize(now), change(now - before), change(after - now), self.norm.normalize(after)

    def after(self, x: torch.Tensor, change: torch.Tensor, dt: int) -> torch.Tensor:
        """Normalised state after a normalised change."""
        return x + (change.float() * self.norm.diff_std[dt] + self.norm.diff_mean[dt]) / self.norm.std

    def loss(self, c: dict, step: int, batch: tuple) -> Tuple[torch.Tensor, Dict[str, float]]:
        """The loss of one batch, and numbers for the log."""
        frames, t0, last = batch
        if c["type"] in ("one_step", "ensemble"):
            dt = int(last[0])
            x, previous, target, next_state = self.one_step(frames, dt)
            hours = torch.full((len(x),), float(dt), device=self.device)
        if c["type"] == "one_step":  # the middle of the loop is trained too (idea: Ouro)
            loops = random_loops(self.a.seed + 101, step) if c.get("loops") == "random" else self.model.config.loops
            with self.autocast():
                prediction, middle = self.model(x, previous, hours, t0, loops=loops, grad_loops=6, auxiliary=True)
            first, final = c["auxiliary"]
            share = first + (final - first) * min(1.0, max(0.0, (step - 0.9 * c["steps"]) / (0.1 * c["steps"])))
            loss = self.criterion(prediction, target, self.after(x, prediction, dt), next_state, dt)
            return loss + share * self.criterion.rmse(middle, target), {"dt": dt, "loops": loops}
        if c["type"] == "ensemble":  # all members of all starts in one batch
            many = lambda y: y.repeat(MEMBERS, *[1] * (y.ndim - 1))
            with self.autocast():
                prediction = self.model(many(x), many(previous), many(hours), many(t0), members=MEMBERS, paired=True)
            prediction = prediction.unflatten(0, (MEMBERS, len(x)))
            loss, parts = self.criterion(prediction, target, self.after(x[None], prediction, dt), next_state, self.weights, self.weights)
            return loss, {"dt": dt, **parts}
        if c["type"] == "fine_tune":
            dt = int(last[0])
            observed = {-dt: frames[:, 0], 0: frames[:, 1]}
            (_, state, _), = rollout(self.model, self.norm, observed, t0, [(dt, dt)], keep_last=1)
            return self.criterion(state, frames[:, 2], self.ref[dt]), {"dt": dt}
        return self.rollout_loss(c, step, windows(frames), t0)

    def rollout_loss(self, c: dict, step: int, truth: Dict[int, torch.Tensor], t0: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Weighted mean of the loss over the trained lead times: `lead_weights` of the stage, or 1 for full days and less for the half days in between."""
        plan, first = rollout_plan(c, step, self.a.seed)
        ensemble = c["type"] == "ensemble_rollout"
        weight = {lead: 1.0 if lead % 24 == 0 else (0.15 if ensemble else 0.5) for _, lead in plan[first:]}
        if "lead_weights" in c:
            weight = {lead: c["lead_weights"][lead] for lead in weight}
        total, everything = torch.zeros((), device=self.device), sum(weight.values())
        # one forecast step after the other; add the loss of the trained lead times
        for lead, state, x in rollout(self.model, self.norm, truth, t0, plan, MEMBERS if ensemble else 0, paired=ensemble, grad_from=first, keep_last=c.get("keep_last", 2)):
            if lead not in weight:
                continue
            y, share = truth[lead], weight[lead] / everything
            y_norm = self.norm.normalize(y)
            if ensemble:  # CRPS relative to the reference CRPS at this lead time
                scale = self.norm.diff_std[24]
                w = self.weights * scale.flatten() / self.ref[lead][:len(VARIABLES)]
                loss, _ = self.criterion(((state - y) / scale)[:, None], torch.zeros_like(y), x[:, None], y_norm, w, self.weights)
            else:
                loss, late = self.criterion(state, y, self.ref[lead]), "window" in c and lead > 72
                loss = loss + c["spectral"] * (1 / 3 if late else 1.0) * self.sharpness(x, y_norm)
                if "power_floor" in c:
                    loss = loss + c["power_floor"] * self.sharpness.floor(x, y_norm, float(np.interp(lead / 24, FLOOR_DAYS, FLOOR_POWER)))
            total = total + share * loss
        return total, {"from_day": plan[first][1] / 24, "to_day": plan[-1][1] / 24}

    # ---- validation --------------------------------------------------------------------------------------------------------
    def validate(self, c: dict, step: int) -> float:
        """Score on 2019: mean over 23 variables and several days of RMSE / IFS-HRES or CRPS / IFS-ENS. Lower is better.

        Forecasts whose small scales are far too strong or, for `long_rollout`, too weak get an infinite score.
        """
        ensemble = c["type"].startswith("ensemble")
        leads = [24, 72, 120, 240] if ensemble or "window" in c else [24, 72, 120]
        data = RolloutWindows(self.validation, leads[-1], spread_starts(self.validation, VALIDATION_YEAR, 32 if ensemble else 64, leads[-1]))
        scores = forecast_scores(self.model, self.norm, data, steps_to(leads[-1], TRAINING_STEPS), 8 if ensemble else 0, self.rank, self.world)
        ratio = relative_to_ifs(scores, leads, 8 if ensemble else 0)
        score, power = float(ratio.mean()), scores[leads[-1]]["power"]
        if (c["type"] == "ensemble_rollout" and float(scores[120]["power"].max()) > 1.5) or ("window" in c and float(power.min()) < 0.19):
            score = math.inf
        text = " ".join(f"day {h // 24}: {r.mean():.3f} ({int((r < 1).sum())} of 23 better than IFS)" for h, r in zip(leads, ratio))
        self.log(f"[{c['name']} {step}] 2019 score {score:.4f} | {text} | small-scale power {[round(float(p), 2) for p in power]}")
        return score

    # ---- one stage ---------------------------------------------------------------------------------------------------------
    def prepare(self, c: dict) -> None:
        """Loss functions, weights and trainable parameters of the stage."""
        noise, ensemble = {id(p) for p in self.model.noise_parameters()}, c["type"].startswith("ensemble")
        for p in self.model.parameters():  # noise layers are trained in the ensemble stages, the rest unless `noise_only`
            p.requires_grad_(ensemble if id(p) in noise else not c.get("noise_only", False))
        if not ensemble:
            self.model.coarse_head.requires_grad_(True)
        self.model.checkpoint_blocks = "blocks" in c.get("recompute", ())
        self.model.recompute_grid = "grid" in c.get("recompute", ())
        self.ref = self.reference(c) if c["type"] not in ("one_step", "ensemble") else {}
        if c["type"] == "one_step":
            self.criterion = OneStepLoss(self.device)
        elif ensemble:
            self.criterion = EnsembleLoss(self.usual_amplitude(), c["spectral"])
            self.weights = torch.tensor(ensemble_weights(rollout=c["type"] == "ensemble_rollout"), dtype=torch.float32, device=self.device)
        else:
            self.criterion = RelativeRMSE(self.device, c.get("middle", False))
            self.sharpness = Sharpness(self.usual_amplitude()) if "spectral" in c else None

    def train(self, name: str) -> bool:
        """Run one stage. Returns False if the time was over first; the next call then continues."""
        c, final, resume = {"name": name, **self.stages[name]}, self.out / f"{name}.safetensors", self.out / f"{name}_resume.pt"
        if final.exists():
            self.log(f"[{name}] is finished")
            return True
        source = self.out / f"{c['from']}.safetensors"
        if source.exists():
            self.load(source)
        elif c["from"] and not self.a.init:
            raise FileNotFoundError(f"stage {name} needs {source}, or a model given with --init")
        self.prepare(c)
        optimizer = Optimizer(self.model, use_muon=not c.get("noise_only"))
        average = AverageWeights(self.model, c["ema"]) if c["ema"] else None
        start, best = 0, math.inf
        if resume.exists():
            state = torch.load(resume, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if average:
                average.load_state_dict(state["average"])
            start, best = state["step"], state["best"]
        torch.manual_seed(int(np.random.SeedSequence([self.a.seed, *name.encode(), start, self.rank]).generate_state(1)[0]))  # noise
        self.log(f"[{name}] updates {start} to {c['steps']}, {count_parameters(self.model):,} trainable parameters")
        averaged = average.applied if average else contextlib.nullcontext
        batches, clock, saved = self.batches(c, start), time.monotonic(), time.monotonic()
        self.model.train()
        # one update of the weights per round
        for step in range(start, c["steps"]):
            lr = learning_rate(step, c["steps"], c["lr"], c["final_lr"], c["warmup"], c["decay"], c.get("start_lr", 0.0), c.get("shape", "sqrt"))
            loss, info = self.loss(c, step, next(batches))
            loss.backward()
            norm = optimizer.step(lr, c["clip"])
            if average and math.isfinite(norm):
                average.update()
            done = step + 1
            if done % self.a.log_every == 0 or done == c["steps"]:
                seconds, clock = (time.monotonic() - clock) / self.a.log_every, time.monotonic()
                details = " ".join(f"{k} {float(v):.4g}" for k, v in info.items())
                self.log(f"[{name} {done}/{c['steps']}] loss {float(loss.detach()):.4f} {details} lr {lr:.2e} gradient {norm:.2f} {seconds:.2f} s/update")
            if c["validate"] and (done % c["validate"] == 0 or done == c["steps"]):
                with averaged():
                    score = self.validate(c, done)
                    if c.get("keep_all"):
                        self.save(self.out / f"{name}_all" / f"{done:06d}.safetensors", name, done, score)
                    if score < best:
                        best = score
                        self.save(self.out / f"{name}_best.safetensors", name, done, score)
                clock = time.monotonic()
            stop = self.agree(time.monotonic() - self.clock > 3600 * self.a.hours)
            if done < c["steps"] and (stop or self.agree(time.monotonic() - saved > 1500)):
                self.save_resume(resume, optimizer, average, done, best)
                saved = time.monotonic()
                if stop:
                    self.log(f"[{name}] time is over after {done} updates; run the same command again to continue")
                    return False
        best_path = self.out / f"{name}_best.safetensors"
        with averaged():  # without a validated model, the last weights are the result
            if best_path.exists():
                self.wait()
                if self.rank == 0:
                    best_path.replace(final)
            else:
                self.save(final, name, c["steps"], math.nan)
        self.wait()
        if self.rank == 0:
            resume.unlink(missing_ok=True)
        return True

    # ---- files and communication -------------------------------------------------------------------------------------------
    def save(self, path: Path, stage: str, step: int, score: float) -> None:
        """Write the current weights (inside `averaged()`: the averaged ones)."""
        if self.rank == 0:
            save_model(path, self.model, self.norm, {"stage": stage, "step": str(step), "score_2019": f"{score:.5f}"})
        self.wait()

    def save_resume(self, path: Path, optimizer: Optimizer, average: Optional[AverageWeights], step: int, best: float) -> None:
        """Write everything needed to continue."""
        if self.rank == 0:
            state = {"model": self.model.state_dict(), "optimizer": optimizer.state_dict(), "average": average.state_dict() if average else None,
                     "step": step, "best": best}
            torch.save(state, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        self.wait()

    def wait(self) -> None:
        """Wait until all GPUs are here."""
        if self.world > 1:
            dist.barrier()

    def agree(self, flag: bool) -> bool:
        """The answer of the first GPU, for all GPUs."""
        if self.world == 1:
            return flag
        t = torch.tensor(int(flag), device=self.device)
        dist.broadcast(t, src=0)
        return bool(t)


def load_stages(path: Path, changes: List[str]) -> Dict[str, dict]:
    """Read the stage settings and apply changes such as "rollout.lr=3e-5"."""
    stages = yaml.safe_load(path.read_text())
    # one setting per change
    for change in changes:
        key, value = change.split("=", 1)
        stage, setting = key.split(".", 1)
        assert setting in stages[stage], f"stage {stage} has no setting {setting}"
        value = yaml.safe_load(value)
        old = stages[stage][setting]
        stages[stage][setting] = type(old)(float(value)) if isinstance(old, (int, float)) and not isinstance(old, bool) else value
    return stages


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/loocas.yaml")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stages", nargs="+", help="default: all, in the order of the configuration file")
    p.add_argument("--init", type=Path, help="model that starts the first stage of this run")
    p.add_argument("--set", nargs="*", default=[], metavar="STAGE.SETTING=VALUE")
    p.add_argument("--hours", type=float, default=1e9, help="stop and save after this time, for batch systems with a time limit")
    p.add_argument("--precision", choices=("mixed", "bf16"), default="mixed", help="mixed: float32 with attention and convolution blocks in bfloat16, see precision.py")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="torch.compile for the blocks")
    p.add_argument("--workers", type=int, default=4, help="data loading processes per GPU")
    p.add_argument("--train-years", type=int, nargs="*", help="only for tests; default 1979-2018")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    stages = load_stages(a.config, a.set)
    a.network = stages.pop("network", {})
    trainer = Trainer(a, stages)
    if trainer.rank == 0:
        (a.out_dir / "stages.json").write_text(json.dumps(trainer.stages, indent=1))
    for name in a.stages or trainer.stages:  # stop at the first stage that did not finish in time
        if not trainer.train(name):
            break
        trainer.a.init = None  # later stages start from the result of an earlier one
    if trainer.world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
