"""What happens inside the trained ensemble model during one real forecast, for the design figure. Needs a GPU.

    python experiments/paper_figures/design_data.py checkpoints/loocas-ensemble.safetensors data/era5 runs/figures/design_data.npz

The start is five days before the peak of the heatwave shown in the paper. Everything drawn in the figure comes from this run.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from loocas.config import STEPS, VAR_INDEX, steps_to
from loocas.data.store import ERA5Store
from loocas.inference.forecast import Forecaster

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("checkpoint", type=Path)
p.add_argument("data_dir", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
store, f = ERA5Store(a.data_dir, [2021]), Forecaster(a.checkpoint)
start, saved, seen = store.index_of(np.datetime64("2021-06-25T00", "h")), {}, {"loop": [], "gate": [], "strength": []}
layer, grid = f.model.loop_noise, f.model.grid_noise
SHOW = {"q700": "specific_humidity_700", "z500": "geopotential_500", "t2m": "2m_temperature", "u850": "u_component_of_wind_850", "v850": "v_component_of_wind_850"}


def watch(module, inputs, output):
    """Keep the noise added by the first forecast step, as maps of the first member."""
    if len(seen["loop"]) == f.model.config.loops:
        return
    state, weights, step_days, fields, style = inputs
    maps = lambda x: x.float().reshape(64, 128).cpu().numpy()
    gate = 1 + torch.tanh(module.gate_up(torch.nn.functional.silu(module.gate_down(module.gate_norm(state)))))
    gain = torch.einsum("k,kd->d", weights.float(), module.depth_gain) + module.step_gain(step_days[:1].to(module.step_gain.weight.dtype))[0]
    seen["loop"].append(maps(output[0].float().square().mean(-1).sqrt()))      # size of the added noise in every token
    seen["gate"].append(maps((gate[0].float() * gain.abs()).sum(-1) / gain.abs().sum()))  # mean gate, channels weighted by their strength
    seen["strength"].append((gain * step_days[0].sqrt()).float().cpu().numpy())
    if "field" not in saved:
        saved["field"] = fields[0, 0, :, 0].float().reshape(64, 128).cpu().numpy()
        saved["style"] = module.style_proj(style[:4]).float().cpu().numpy()


hook = layer.register_forward_hook(watch)
before, now = store.read([start - STEPS[0][0] // 6, start])  # the first step also reads the change over the hours before it
saved.update({f"now_{k}": now[VAR_INDEX[v]] for k, v in SHOW.items()})
saved.update({f"change_{k}": (now - before)[VAR_INDEX[v]] for k, v in SHOW.items()})
state = None
for lead, new in f.run(store, start, steps_to(120), members=26):  # one batch; keep the last two states
    previous, state = state, new
hook.remove()
for k, v in SHOW.items():
    x = state[:, VAR_INDEX[v]].float()
    saved[f"members_{k}"], saved[f"spread_{k}"] = x[:3].cpu().numpy(), x.std(0).cpu().numpy()
    saved[f"members_change_{k}"] = (x - previous[:, VAR_INDEX[v]].float())[:3].cpu().numpy()  # change over the last step
a.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, lead=lead, **saved, **{k: np.stack(v) for k, v in seen.items()})
for k in ("loop", "gate", "strength"):
    print(k, [(round(float(np.abs(x).mean()), 4), round(float(x.min()), 3), round(float(x.max()), 3)) for x in seen[k]])
print("lead", lead, {k: v.shape for k, v in saved.items()})
