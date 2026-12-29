"""Global fields of one forecast for the maps in the appendix: ERA5, the deterministic forecast and the ensemble. Needs a GPU.

    python experiments/paper_figures/maps_data.py checkpoints data/era5 runs/figures/maps_data.npz

The start is not picked by eye. It is the one of the 732 starts of 2020 whose error of the deterministic forecast (RMSE of Z500 at day 5) is
closest to the median of the year, so the maps show a forecast of ordinary quality.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from loocas.config import VAR_INDEX, steps_to
from loocas.data.store import ERA5Store
from loocas.inference.forecast import Forecaster

VARIABLES = ["geopotential_500", "temperature_850", "specific_humidity_700", "2m_temperature", "10m_u_component_of_wind"]
DAYS = [1, 3, 5, 7, 10]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("checkpoints", type=Path, help="folder with both checkpoints")
p.add_argument("data_dir", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--start", default="2020-05-26T00")
a = p.parse_args()
store, index = ERA5Store(a.data_dir, [2020, 2021]), [VAR_INDEX[v] for v in VARIABLES]
start, saved = store.index_of(np.datetime64(a.start, "h")), {}
saved["era5"] = np.stack([store.read([start + 4 * day])[0][index] for day in DAYS])
for kind, members in (("deterministic", 0), ("ensemble", 50)):  # one model after the other
    states = {}
    for lead, x in Forecaster(a.checkpoints / f"loocas-{kind}.safetensors").run(store, start, steps_to(240), members):
        if lead / 24 in DAYS:
            states[lead] = x[:, index].float()
    kept = [states[24 * day] for day in DAYS]
    if members:  # two members, mean and spread
        saved["members"] = torch.stack([x[:2] for x in kept]).cpu().numpy()
        saved["mean"], saved["spread"] = (torch.stack([f(x) for x in kept]).cpu().numpy() for f in (lambda x: x.mean(0), lambda x: x.std(0)))
    else:
        saved["deterministic"] = torch.stack([x[0] for x in kept]).cpu().numpy()
a.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, variables=VARIABLES, days=DAYS, start=a.start, **{k: x.astype(np.float32) for k, x in saved.items()})
weight = np.cos(np.deg2rad(-90 + (np.arange(128) + 0.5) * 180 / 128))[:, None]
print("Z500 RMSE of the deterministic forecast", np.sqrt(((saved["deterministic"] - saved["era5"])[:, 0] ** 2 * weight).mean((1, 2)) / weight.mean()).round(1))
