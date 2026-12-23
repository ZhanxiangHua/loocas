"""Scores of one forecast, and their combination over a year into the official WeatherBench file format.

CRPS is the fair version (Zamo and Naveau 2018, https://doi.org/10.1007/s11004-017-9709-7), as in WeatherBench-X.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from loocas.evaluation.grid import LEVELS, SCORED, SURFACE, UPPER

METRICS = ["crps", "mse", "var", "bias", "fo", "ff", "oo"]  # f and o: forecast and truth minus climatology


def fair_crps(error: torch.Tensor) -> torch.Tensor:
    """Fair CRPS at every point from errors (members, ...). With one member this is the absolute error."""
    m = error.shape[0]
    skill = error.abs().mean(0)
    if m == 1:
        return skill
    # half the mean of |x_i - x_j| over all pairs, from the sorted members in O(M log M)
    c = (2 * torch.arange(1, m + 1, device=error.device, dtype=error.dtype) - m - 1) / (m * (m - 1))
    return skill - torch.tensordot(c, error.sort(0).values, 1)


def score_fields(forecast: torch.Tensor, truth: torch.Tensor, climatology: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """METRICS averaged over regions, (metric, region, variable).

    forecast (members, variable, lon, lat); truth and climatology (variable, lon, lat); weights (region, lon, lat).
    mse, bias, fo and ff belong to the ensemble mean; var is the variance between members.
    """
    error = forecast - truth
    mean = error.mean(0)
    var = error.var(0) if len(forecast) > 1 else torch.zeros_like(mean)
    f, o = truth + mean - climatology, truth - climatology
    maps = torch.stack([fair_crps(error), mean ** 2, var, mean, f * o, f * f, o * o])
    return torch.einsum("mcxy,rxy->mrc", maps, weights)


def summarize(scores: np.ndarray, members: int) -> Dict[str, np.ndarray]:
    """Yearly scores from per-forecast scores (start, metric, lead, region, variable) -> name: (lead, region, variable).

    Squares are averaged over all starts before the root is taken, as in WeatherBench. `members` = 0: deterministic.
    """
    crps, mse, var, bias, fo, ff, oo = scores.mean(0)
    acc = fo / np.sqrt(ff * oo)
    if not members:
        return {"rmse": np.sqrt(mse), "mse": mse, "bias": bias, "acc": acc, "prediction_activity": np.sqrt(ff)}
    unbiased = np.maximum(mse - var / members, 1e-30)  # what the error of the mean would be with infinitely many members
    return {"crps": crps, "mean_rmse": np.sqrt(mse), "unbiased_mean_rmse": np.sqrt(unbiased),
            "unbiased_spread_skill": np.sqrt(var / unbiased), "ensemble_stddev": np.sqrt(var), "mean_bias": bias, "mean_acc": acc}


def to_dataset(summary: Dict[str, np.ndarray], leads: Sequence[int], regions: List[str]):
    """An xarray dataset with the names and dimensions of the official files, for example `crps.geopotential`."""
    import xarray as xr
    out = {}
    for metric, x in summary.items():  # surface variables have no level dimension
        for v in SURFACE:
            out[f"{metric}.{v}"] = (("lead_time", "region"), x[:, :, SCORED.index(v)])
        # variables on pressure levels
        for v in UPPER:
            out[f"{metric}.{v}"] = (("lead_time", "region", "level"), x[:, :, [SCORED.index(f"{v}_{level}") for level in LEVELS]])
    lead = np.asarray(leads, dtype="timedelta64[h]").astype("timedelta64[ns]")
    return xr.Dataset(out, coords={"lead_time": lead, "region": np.array(regions, dtype=str), "level": np.array(LEVELS, dtype=np.int32)})
