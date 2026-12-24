"""ArchesWeather-Mx4 and ArchesWeatherGen (Couairon et al. 2024, https://arxiv.org/abs/2412.12971, https://github.com/INRIA/geoarches).

10 steps of 24 hours to day 10. ArchesWeather-Mx4 is the mean of four networks: 40 calls. ArchesWeatherGen adds a flow-matching network
with 25 calls per step: 290 calls. Precision: float16 autocast, the setting of the command with which the authors reproduce their scores
(`main_hydra ++mode=test`). Only the backbones are compiled, not the date handling around them.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from models._torch import info


def load(weights: Path, device: str, compiled: bool, generative: bool = True):
    """See timing.py."""
    from geoarches.lightning_modules import AvgModule, load_module
    from tensordict import TensorDict
    # the configuration names the networks as modelstore/<name>, relative to the current folder
    store = (weights / "weights/arches").resolve()
    (store / "modelstore").exists() or (store / "modelstore").symlink_to(".")
    here = os.getcwd()
    os.chdir(store)
    names = ["archesweather-m-seed0", "archesweather-m-seed1", "archesweather-m-skip-seed0", "archesweather-m-skip-seed1"]
    model = load_module("archesweathergen", device=device, return_config=False) if generative else AvgModule(names)
    os.chdir(here)
    model = model.to(device).eval()
    networks = list((model.det_model if generative else model).core) + ([model] if generative else [])
    # parameters of the network only: the mean over four networks counts all four
    about = info(model, networks=len(networks), calls=290 if generative else 40, steps=10, grid="121x240", precision="float16")
    if compiled:
        for n in networks:  # each network has its own backbone
            n.backbone.compile()
    torch.set_float32_matmul_precision("medium")  # as in the same command
    draw = lambda *shape: 0.1 * torch.randn(1, *shape, device=device)
    states = [TensorDict({"surface": draw(4, 1, 121, 240), "level": draw(6, 13, 121, 240)}, batch_size=[1], device=device) for _ in range(2)]

    @torch.no_grad()
    def forecast(members: int):
        """The states are normalised, as in the released code."""
        number = lambda value: torch.full((members,), value, device=device)
        before, now = (s.expand(members) for s in states)
        for day in range(10):  # one step per day
            batch = {"prev_state": before, "state": now, "timestamp": number(1577836800 + 86400 * day), "month": number(1), "hour_of_day": number(0),
                     "lead_time_hours": number(24)}
            with torch.autocast("cuda", dtype=torch.float16):
                before, now = now, model.sample(batch, seed=day, disable_tqdm=True) if generative else model(batch)
            yield now
    return forecast, about
