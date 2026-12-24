"""U-Cast (Ruehling Cachay et al. 2026, https://arxiv.org/abs/2604.09041, https://github.com/Rose-STL-Lab/u-cast), one network.

20 steps of 12 hours to day 10. Dropout makes the members different. Released precision: float16 autocast. The deep ensemble of the
paper has four such networks; it costs the same per member. The released script compiles with mode="reduce-overhead".
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

from models._torch import info, load_tensors


def network(weights: Path, repo: Path, settings: dict, device: str, file: str = "ucast.ckpt") -> torch.nn.Module:
    """The network with its averaged weights. Same as `load_model_from_checkpoint` of the released script, but the file cannot run code."""
    import run_inference_standalone as released
    released.set_circular_height_padding()  # replaces conv2d everywhere: maps wrap around in longitude. The script does this in main()
    m, d = settings["model"], settings["datamodule"]
    with torch.device("meta"):  # no random initial weights, they would be overwritten
        model = released.DhariwalUNet(
            in_channels=len(d["input_vars"]) * d["window"] + len(d["static_fields"]) + len(d["forcing_fields"]), out_channels=len(d["output_vars"]),
            model_channels=m["model_channels"], channel_mult=tuple(m["channel_mult"]), num_blocks=m["num_blocks"], attn_levels=tuple(m["attn_levels"]),
            channels_per_head=m.get("channels_per_head", 64), dropout=m["dropout"])
    saved = load_tensors(weights / "weights/u-cast" / file)
    # the averaged weights are stored under names without dots; fixed filters have no average
    average = lambda name: saved.get("model_ema." + name.replace(".", ""), saved["model." + name])
    model.load_state_dict({name: average(name) for name in model.state_dict()}, strict=True, assign=True)
    model = model.to(device).eval()
    released.enable_inference_dropout(model)
    return model


def load(weights: Path, device: str, compiled: bool):
    """See timing.py."""
    repo = weights / "u-cast"
    sys.path.append(str(repo))
    settings = yaml.safe_load((repo / "configs/config_inference.yaml").read_text())
    model = network(weights, repo, settings, device)
    c, steps = len(settings["datamodule"]["input_vars"]), 20
    # one network is timed: the four of the deep ensemble share the members, and each member uses one of them
    about = info(model, networks=4, calls=steps, steps=steps, grid="121x240", precision="float16")
    about["parameters"] *= 4
    run = torch.compile(model, mode="reduce-overhead") if compiled else model
    mean, std, change = torch.zeros(1, c, 1, 1, device=device), torch.ones(1, c, 1, 1, device=device), torch.full((1, c, 1, 1), 0.1, device=device)
    states = 0.1 * torch.randn(2, 1, c, 240, 121, device=device)
    forcing, static = torch.randn(steps, 1, 4, 240, 121, device=device), torch.randn(1, 2, 240, 121, device=device)

    @torch.inference_mode()
    def forecast(members: int):
        """The input is the normalised state at two times. Speed does not depend on the normalisation constants, so they are not read."""
        many = lambda x: x.expand(members, -1, -1, -1)
        before, now = many(states[0]), many(states[1])
        for i in range(steps):  # one network call per step
            if compiled:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", dtype=torch.float16):
                y = run(torch.cat([before, now], 1), dynamical_condition=many(forcing[i]), static_condition=many(static))
            before, now = now, now + y.float() * change
            yield now * std + mean
    return forecast, about
