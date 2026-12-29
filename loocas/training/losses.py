"""Training losses.

    OneStepLoss    base stage: RMSE per variable, plus a small spectral term
    RelativeRMSE   deterministic fine-tuning: RMSE divided by a reference RMSE at the same lead time
    Sharpness      deterministic rollouts: penalty for losing small-scale detail compared with ERA5
    EnsembleLoss   ensemble stages: fair CRPS, energy score of 3x3 patches, and CRPS of wave amplitudes

Where the ideas come from:
  * variable and latitude weights of the base stage: Stormer (https://github.com/tung-nd/stormer).
  * RMSE per variable instead of one mean squared error: Otter (https://arxiv.org/abs/2603.05445).
  * fair CRPS: Zamo and Naveau 2018 (https://doi.org/10.1007/s11004-017-9709-7).
  * energy score of small patches: NVlabs miniwx (https://github.com/NVlabs/miniwx).
  * CRPS of spectral amplitudes: ATLAS (https://arxiv.org/abs/2601.18111).
  * New here: opposite members are left out of the spread terms, and every wave is divided by its usual ERA5 amplitude.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from loocas.config import GRID_LAT, GRID_LON, PRESSURE_LEVELS, SURFACE_VARS, VAR_INDEX, VARIABLES

LAT = -90.0 + (np.arange(GRID_LAT) + 0.5) * (180.0 / GRID_LAT)
U10, V10 = VAR_INDEX["10m_u_component_of_wind"], VAR_INDEX["10m_v_component_of_wind"]

# Wind speeds that are scored in addition to the 69 variables: at 10 m, 500, 700 and 850 hPa
SPEED_NAMES = ["10m_wind_speed", "wind_speed_500", "wind_speed_700", "wind_speed_850"]
SPEED_U = [U10] + [VAR_INDEX[f"u_component_of_wind_{level}"] for level in (500, 700, 850)]
SPEED_V = [V10] + [VAR_INDEX[f"v_component_of_wind_{level}"] for level in (500, 700, 850)]

WAVE_MAX = 100  # shortest wave in the spectral terms: 100 waves around the Earth = 400 km
WAVE_FLOOR = 5e-5  # smallest wave amplitude that counts, in normalised units; bfloat16 rounding is about 1e-5
BANDS = (10, 20, 40, 70, 100)  # band edges in waves around the Earth: 4000, 2000, 1000, 570 and 400 km


# ---- weights ------------------------------------------------------------------------------------------------------------
def latitude_weights(device: torch.device | str = "cpu") -> torch.Tensor:
    """(H,) weights proportional to the area of a grid cell, mean 1."""
    w = np.cos(np.deg2rad(LAT))
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)


def stormer_weights() -> np.ndarray:
    """(69,) weights of Stormer, mean 1: proportional to pressure; 2 m temperature 1; other surface variables 0.1."""
    surface = {v: 1.0 if v == "2m_temperature" else 0.1 for v in SURFACE_VARS}
    w = np.array([surface[v] if v in surface else float(v.rsplit("_", 1)[1]) / sum(PRESSURE_LEVELS) for v in VARIABLES])
    return w / w.mean()


MIDDLE = [f"{v}_500" for v in ("temperature", "u_component_of_wind", "v_component_of_wind")]


def importance_weights(middle: bool = False) -> np.ndarray:
    """(69,) weights for the deterministic fine-tuning: what trailed IFS-HRES after the base stage counts more.

    Upper air: group weight times pressure / 1000 hPa, doubled for wind and temperature at 400-600 hPa. With `middle`, MIDDLE counts twice
    as much again, and the levels 925 and 1000 hPa give up this weight in equal proportion.
    """
    group = {"geopotential": 3.0, "u_component_of_wind": 1.5, "v_component_of_wind": 1.5, "temperature": 1.0, "specific_humidity": 1.0}
    surface = {"mean_sea_level_pressure": 3.0, "10m_u_component_of_wind": 1.25, "10m_v_component_of_wind": 1.25, "2m_temperature": 1.0}
    w = np.zeros(len(VARIABLES))
    for i, name in enumerate(VARIABLES):  # one weight per variable
        if name in surface:
            w[i] = surface[name]
        else:
            var, level = name.rsplit("_", 1)
            w[i] = group[var] * float(level) / 1000.0
            if level in ("400", "500", "600") and var not in ("geopotential", "specific_humidity"):
                w[i] *= 2.0
    if middle:
        chosen, low = np.isin(VARIABLES, MIDDLE), np.array([v.endswith(("_925", "_1000")) for v in VARIABLES])
        extra = w[chosen].sum()
        w[chosen] *= 2
        w[low] *= 1 - extra / w[low].sum()
    return w


SPEED_WEIGHTS = (2.0, 1.0, 1.0, 1.0)  # in the order of SPEED_NAMES


def ensemble_weights(rollout: bool) -> np.ndarray:
    """(69,) weights of the ensemble stages, mean 1. Surface wind and pressure count slightly more in rollouts."""
    w = np.array([0.0 if v in SURFACE_VARS else float(v.rsplit("_", 1)[1]) / sum(PRESSURE_LEVELS) for v in VARIABLES])
    w[VAR_INDEX["2m_temperature"]] = 0.10
    w[VAR_INDEX["mean_sea_level_pressure"]] = 0.25 if rollout else 0.20
    w[U10] = w[V10] = 0.25 if rollout else 0.15
    for level in (300, 400, 500, 600, 700, 850):  # the troposphere
        w[VAR_INDEX[f"geopotential_{level}"]] *= 2.0
        w[VAR_INDEX[f"u_component_of_wind_{level}"]] *= 1.5
        w[VAR_INDEX[f"v_component_of_wind_{level}"]] *= 1.5
    return w / w.mean()


def wind_speeds(x: torch.Tensor, n: int = len(SPEED_NAMES)) -> torch.Tensor:
    """The first `n` of SPEED_NAMES from physical states: (B, 69, H, W) -> (B, n, H, W)."""
    return (x[:, SPEED_U[:n]] ** 2 + x[:, SPEED_V[:n]] ** 2 + 1e-6).sqrt()


# ---- deterministic losses -----------------------------------------------------------------------------------------------
class OneStepLoss:
    """Weighted mean of the RMSE of every variable, plus 0.02 * sqrt(24 / dt) times a comparison of zonal power spectra."""

    SPECTRUM_VARS = ["geopotential_500", "temperature_850", "u_component_of_wind_500", "v_component_of_wind_500",
                     "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]

    def __init__(self, device: torch.device | str) -> None:
        """Weights for all variables and latitudes. Spectra are compared between 20 and 70 degrees latitude."""
        self.w_lat = latitude_weights(device).view(1, 1, -1, 1)
        self.w = torch.tensor(stormer_weights(), dtype=torch.float32, device=device)
        self.rows = torch.tensor(np.nonzero((np.abs(LAT) >= 20) & (np.abs(LAT) <= 70))[0], device=device)
        w = np.cos(np.deg2rad(LAT[self.rows.cpu().numpy()]))
        self.w_rows = torch.tensor(w / w.sum(), dtype=torch.float32, device=device).view(1, 1, -1, 1)
        self.columns = torch.tensor([VAR_INDEX[v] for v in self.SPECTRUM_VARS], device=device)

    def rmse(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Both are normalised changes (B, 69, H, W)."""
        error = prediction.float() - target.float()
        return (torch.sqrt((error * error * self.w_lat).mean(dim=(0, 2, 3)) + 1e-8) * self.w).mean()

    def _log_spectrum(self, state: torch.Tensor) -> torch.Tensor:
        """Logarithm of the zonal power per variable and wavenumber."""
        x = state.float().index_select(1, self.columns).index_select(2, self.rows)
        f = torch.fft.rfft(x, dim=-1)[..., 1:]
        return torch.log(((f.real ** 2 + f.imag ** 2) * self.w_rows).sum(dim=2) / float(GRID_LON ** 2) + 1e-6)

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor, state: torch.Tensor, true_state: torch.Tensor, step_hours: int) -> torch.Tensor:
        """Normalised changes and the normalised states that follow from them."""
        spectrum = F.mse_loss(self._log_spectrum(state), self._log_spectrum(true_state))
        return self.rmse(prediction, target) + 0.02 * (24.0 / step_hours) ** 0.5 * spectrum


class RelativeRMSE:
    """Weighted mean of RMSE / reference RMSE over the 69 variables and the wind speeds.

    It is 1 at the start of a stage. A 1% gain counts the same at day 1 and at day 5.
    """

    def __init__(self, device: torch.device | str, middle: bool = False) -> None:
        """`middle`: see `importance_weights`."""
        self.w = torch.tensor(np.append(importance_weights(middle), SPEED_WEIGHTS), dtype=torch.float32, device=device)
        self.w_lat = latitude_weights(device).view(1, 1, -1, 1)

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Physical states (B, 69, H, W). `reference`: RMSE of the 69 variables followed by those of the first wind speeds."""
        ref = reference.view(1, -1, 1, 1)
        n = len(reference) - len(VARIABLES)
        e = (prediction.float() - target.float()) / ref[:, :len(VARIABLES)]
        s = (wind_speeds(prediction, n) - wind_speeds(target, n)) / ref[:, len(VARIABLES):]
        mse = torch.cat([(e * e * self.w_lat).mean((0, 2, 3)), (s * s * self.w_lat).mean((0, 2, 3))])
        w = self.w[:len(mse)]
        return ((mse + 1e-6).sqrt() * w).sum() / w.sum()


def waves(x: torch.Tensor) -> torch.Tensor:
    """Fourier coefficients of 1 to WAVE_MAX waves around each latitude circle: (..., H, W) -> complex (..., H, WAVE_MAX)."""
    return torch.fft.rfft(x.float(), dim=-1, norm="forward")[..., 1:WAVE_MAX + 1]


def small_scale_power(x: torch.Tensor) -> torch.Tensor:
    """Power of 31 to 60 waves per latitude circle between 30 and 60 degrees latitude, averaged over the batch: (B, C, H, W) -> (C,)."""
    rows = torch.tensor((np.abs(LAT) >= 30) & (np.abs(LAT) <= 60), device=x.device)
    f = torch.fft.rfft(x[:, :, rows].float(), dim=-1)[..., 31:61]
    return (f.real.square() + f.imag.square()).sum(-1).mean((0, 2))


class Sharpness:
    """Penalty for forecasts that are smoother (or rougher) than ERA5, because RMSE alone rewards blurring.

    Weighted mean over variables and four size bands (400 to 4000 km) of log(forecast power / ERA5 power)^2:
    0 with as much detail as ERA5, 0.13 at 70% and 0.48 at 50% of its power.
    """

    def __init__(self, usual_amplitude: torch.Tensor) -> None:
        """`usual_amplitude`: ERA5 amplitude of each wave (69, H, WAVE_MAX); makes all waves in a band count equally."""
        waves_per_earth = np.arange(1, WAVE_MAX + 1)[None] / np.cos(np.deg2rad(LAT))[:, None]
        bands = np.stack([(waves_per_earth > a) & (waves_per_earth <= b) for a, b in zip(BANDS[:-1], BANDS[1:])]).astype(np.float64)
        w, device = importance_weights(), usual_amplitude.device
        self.bands = torch.tensor(bands / bands.sum((1, 2), keepdims=True), dtype=torch.float32, device=device)
        self.w = torch.tensor(w / w.sum(), dtype=torch.float32, device=device)
        self.usual = usual_amplitude.clamp(min=WAVE_FLOOR)

    def power(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised states (B, 69, H, W) -> mean power per variable and band, about 1 for ERA5."""
        z = waves(x) / self.usual
        return torch.einsum("bchk,nhk->cn", z.real.square() + z.imag.square(), self.bands) / x.shape[0]

    def __call__(self, forecast: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        """The penalty, from normalised states."""
        return ((self.power(forecast) / self.power(truth)).log().square().mean(1) * self.w).sum()

    def floor(self, forecast: torch.Tensor, truth: torch.Tensor, minimum: float) -> torch.Tensor:
        """Extra penalty if the power at 31-60 waves falls below `minimum` times that of ERA5; zero above it."""
        ratio = (small_scale_power(forecast) / small_scale_power(truth)).clamp(min=1e-4)
        return ((np.log(minimum) - ratio.log()).clamp(min=0).square() * self.w).sum()


# ---- ensemble loss ------------------------------------------------------------------------------------------------------
def paired_crps(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fair CRPS at every point for members (M, ...) that come in opposite pairs (0, 1), (2, 3), ...

    The two members of a pair lie further apart than independent members. Counting them in the spread term would reward
    about 1.4 times too much spread with M = 4, so only differences between members of different pairs are used.
    """
    m = x.shape[0]
    assert m >= 4 and m % 2 == 0, "needs at least two pairs"
    x, y = x.float(), y.float()
    ordered, _ = torch.sort(x, dim=0)
    c = (2 * torch.arange(1, m + 1, device=x.device, dtype=x.dtype) - m - 1).view(-1, *([1] * y.dim()))
    all_differences, within_pairs = 2 * (c * ordered).sum(0), 2 * (x[0::2] - x[1::2]).abs().sum(0)
    return (x - y[None]).abs().mean(0) - (all_differences - within_pairs) / (2 * m * (m - 2))


def paired_patch_score(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Energy score of the 3x3 cells around every point, again without the differences within pairs.

    x (M, B, C, H, W), y (B, C, H, W). It rewards members whose neighbouring cells fit together.
    """
    m, b = x.shape[:2]

    def size(d: torch.Tensor) -> torch.Tensor:
        """Root mean square over 3x3 cells."""
        q = F.pad(F.pad(d.float().square(), (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1), mode="replicate")
        return (F.avg_pool2d(q, 3, 1) + 1e-12).sqrt()

    i, j = zip(*[(i, j) for i in range(m) for j in range(i + 1, m) if i // 2 != j // 2])
    skill = size((x - y[None]).flatten(0, 1)).unflatten(0, (m, b)).mean(0)
    spread = size((x[list(i)] - x[list(j)]).flatten(0, 1)).unflatten(0, (len(i), b)).mean(0)
    return skill - 0.5 * spread


class EnsembleLoss:
    """CRPS + 0.25 * patch score + `spectral_weight` * CRPS of wave amplitudes.

    The last term keeps members as sharp as ERA5 and free of grid-scale noise. Each wave is divided by its usual ERA5
    amplitude; otherwise short waves, over 100 times weaker than long ones, would not count.
    """

    def __init__(self, usual_amplitude: torch.Tensor, spectral_weight: float) -> None:
        """`usual_amplitude`: (69, H, WAVE_MAX) in normalised units, see `Trainer.usual_amplitude`."""
        self.usual, self.spectral_weight, device = usual_amplitude.clamp(min=WAVE_FLOOR), spectral_weight, usual_amplitude.device
        self.w_lat = latitude_weights(device).view(1, 1, -1, 1)
        cos, k = np.cos(np.deg2rad(LAT))[:, None], np.arange(1, WAVE_MAX + 1)[None]
        keep = k <= WAVE_MAX * cos  # the same shortest wavelength in km at every latitude
        w = cos * keep / np.maximum(keep.sum(1, keepdims=True), 1)
        self.w_waves = torch.tensor(w / w.sum(), dtype=torch.float32, device=device)

    def amplitude(self, x: torch.Tensor) -> torch.Tensor:
        """Size of every wave relative to its usual size."""
        z = waves(x) / self.usual
        return (z.real.square() + z.imag.square() + 1e-6).sqrt()

    def __call__(self, change: torch.Tensor, true_change: torch.Tensor, state: torch.Tensor, true_state: torch.Tensor,
                 weights: torch.Tensor, wave_weights: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Normalised changes and states, members first: (M, B, 69, H, W). `weights`: (69,) for the first two terms."""
        w = weights.view(1, -1, 1, 1) * self.w_lat
        crps = (paired_crps(change, true_change) * w).mean()
        patch = (paired_patch_score(change, true_change) * w).mean()
        by_variable = (paired_crps(self.amplitude(state), self.amplitude(true_state)) * self.w_waves).sum((-2, -1))
        spectral = (by_variable * wave_weights.view(1, -1)).mean()
        parts = {"crps": crps.detach(), "patch": patch.detach(), "spectral": spectral.detach()}
        return crps + 0.25 * patch + self.spectral_weight * spectral, parts
