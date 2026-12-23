"""Quick scores on our own grid, used during training to choose checkpoints (on 2019) and as reference errors (on 2018).

The final evaluation on the WeatherBench grid is `loocas.evaluation.evaluate`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from loocas.config import VAR_INDEX, VARIABLES
from loocas.data.datasets import RolloutWindows
from loocas.data.stats import Normalizer
from loocas.evaluation.metrics import fair_crps
from loocas.model.network import Loocas
from loocas.rollout import rollout
from loocas.training.losses import SPEED_NAMES, latitude_weights, small_scale_power, wind_speeds

NAMES: List[str] = VARIABLES + SPEED_NAMES
POWER_VARS = [VAR_INDEX["geopotential_500"], VAR_INDEX["u_component_of_wind_850"]]

# Official WeatherBench 2020 scores of IFS on the 23 scorecard variables: {"hres_rmse" or "ens_crps": {variable: {lead in hours: score}}}.
# They only put our 2019 scores on a common scale. Use the final evaluation for a fair comparison.
IFS_2020 = json.loads((Path(__file__).parent / "ifs_scores_2020.json").read_text())


def windows(frames: torch.Tensor):
    """Access to a window from `RolloutWindows` by lead time in hours: windows(frames)[24] is the state one day after the start."""
    class ByLead(dict):
        """Looks up the entry of a lead time."""

        def __missing__(self, lead: int) -> torch.Tensor:
            """The window starts 24 hours before the forecast and has one state every 12 hours."""
            return frames[:, (lead + 24) // 12]
    return ByLead()


@torch.no_grad()
def forecast_scores(model: Loocas, norm: Normalizer, data: RolloutWindows, steps: Sequence[Tuple[int, int]], members: int = 0,
                    rank: int = 0, world: int = 1, seed: int = 2019) -> Dict[int, Dict[str, torch.Tensor]]:
    """Scores per lead time, averaged over all starts in `data` and all GPUs.

    "rmse" (of the ensemble mean), "crps", "spread_skill": one value for each of NAMES.
    "power": forecast power / ERA5 power of small scales for Z500 and U850. Every start always gets the same noise.
    """
    device, was_training = norm.mean.device, model.training
    model.eval()
    w = latitude_weights(device).view(1, 1, -1, 1)
    average = lambda x: (x * w).mean((-2, -1)).double()
    n, k = len(NAMES), len(POWER_VARS)
    total = torch.zeros(len(steps), 3 * n + 2 * k, dtype=torch.float64, device=device)
    loader = DataLoader(Subset(data, range(rank, len(data), world)), batch_size=1 if members else 4, num_workers=2)
    # every start (or small batch of starts) of this GPU's share
    for frames, t0, index in loader:
        truth = windows(frames.to(device))
        generator = torch.Generator(device).manual_seed(seed + 7919 * int(index[0]))
        # score every lead time of the forecast
        for j, (lead, state, _) in enumerate(rollout(model, norm, truth, t0.to(device), steps, members, generator=generator)):
            y, starts = truth[lead], len(frames)
            x, y_all = torch.cat([state, wind_speeds(state)], 1), torch.cat([y, wind_speeds(y)], 1)
            if members:  # one start, scores of the ensemble
                error = x - y_all
                parts = [average(error.mean(0, keepdim=True) ** 2)[0], average(fair_crps(error)[None])[0], average(error.var(0)[None])[0]]
            else:  # several starts, one forecast each
                error = x - y_all
                parts = [average(error ** 2).sum(0), average(error.abs()).sum(0), torch.zeros(n, device=device)]
            total[j] += torch.cat(parts + [small_scale_power(state)[POWER_VARS] * starts, small_scale_power(y)[POWER_VARS] * starts])
    if dist.is_initialized():
        dist.all_reduce(total)
    total /= len(data)
    model.train(was_training)
    out = {}
    for j, (_, lead) in enumerate(steps):  # from sums of squares to the usual scores
        mse, crps, var, power, true_power = total[j].split([n, n, n, k, k])
        out[lead] = {"rmse": mse.sqrt(), "crps": crps, "power": power / true_power}
        if members:
            out[lead]["spread_skill"] = (var / (mse - var / members).clamp(min=1e-30)).sqrt()
    return out


def relative_to_ifs(scores: Dict[int, Dict[str, torch.Tensor]], leads: Sequence[int], members: int) -> torch.Tensor:
    """(lead, 23) our score / IFS 2020 score: RMSE against IFS-HRES or CRPS against IFS-ENS. Below 1 is better than IFS."""
    metric, reference = ("crps", IFS_2020["ens_crps"]) if members else ("rmse", IFS_2020["hres_rmse"])
    return torch.stack([torch.stack([scores[h][metric][NAMES.index(v)] / reference[v][str(h)] for v in reference]) for h in leads]).cpu()
