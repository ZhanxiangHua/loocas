"""The 1.5 degree WeatherBench grid (240 x 121): conversion of our forecasts, area weights and regions.

Regions and weights follow WeatherBench-X (https://github.com/google-research/weatherbenchX), written new for this package.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from loocas.config import GRID_LAT, GRID_LON, VAR_INDEX

LON, LAT = np.linspace(0.0, 358.5, 240), np.linspace(-90.0, 90.0, 121)
LEVELS = (500, 700, 850)
SURFACE = ["2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind", "10m_wind_speed"]
UPPER = ["geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "wind_speed", "specific_humidity"]
SCORED: List[str] = SURFACE + [f"{v}_{level}" for v in UPPER for level in LEVELS]  # the 23 variables of the scorecards

# name: ((south, north), (west, east))
REGIONS: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "global": ((-90, 90), (0, 360)), "tropics": ((-20, 20), (0, 360)), "northern-hemisphere": ((20, 90), (0, 360)),
    "southern-hemisphere": ((-90, -20), (0, 360)), "europe": ((35, 75), (-12.5, 42.5)), "north-america": ((25, 60), (240, 285)),
    "north-atlantic": ((25, 65), (290, 350)), "north-pacific": ((25, 60), (145, 230)), "east-asia": ((25, 60), (102.5, 150)),
    "ausnz": ((-45, -12.5), (120, 175)), "arctic": ((60, 90), (0, 360)), "antarctic": ((-90, -60), (0, 360)),
    "northern-africa": ((5, 32.5), (-12.5, 37.5)), "southern-africa": ((-30, 5), (12.5, 37.5)), "south-america": ((-40, 5), (-75, -45)),
    "west-asia": ((15, 60), (42.5, 102.5)), "south-east-asia": ((-12.5, 25), (95, 125))}


def region_weights(lat: np.ndarray, lon: np.ndarray, land: np.ndarray) -> Tuple[List[str], np.ndarray]:
    """Names and area weights (region, lon, lat), each summing to 1, for the 17 regions and their land parts.

    `lat` and `lon` must be the coordinates of the truth file. They differ from round numbers by 5e-14 degrees, which decides
    whether a row on the border of a region counts, and the official scores contain that effect. `land`: land-sea mask (lon, lat).
    """
    edges = np.deg2rad(np.concatenate([[-90.0], 0.5 * (lat[:-1] + lat[1:]), [90.0]]))
    area = np.diff(np.sin(edges))
    lon, names, masks = np.mod(lon, 360.0), [], []
    # one mask per region
    for name, ((south, north), (west, east)) in REGIONS.items():
        west, east = np.mod(west, 360.0), np.mod(east, 360.0)
        in_lon = (lon >= west) & (lon <= east) if east > west else (lon >= west) | (lon <= east)  # the second form wraps around
        names.append(name)
        masks.append(in_lon[:, None] & ((lat >= south) & (lat <= north))[None])
    names += [f"{n}_land" for n in names]
    weights = np.stack(masks + [m & land.astype(bool) for m in masks]) * area
    return names, weights / weights.sum((1, 2), keepdims=True)


class ToWeatherBenchGrid:
    """Turns model states (..., 69, 128, 256) into the 23 scored variables (..., 23, 240, 121) by cubic interpolation.

    Wind speed is computed on our own grid first. The poles, 0.7 degrees outside our grid, take the value of our last row.
    Humidity and wind speed are kept at or above zero.
    """

    def __init__(self, device: torch.device | str) -> None:
        """Interpolation is linear in the field values, so it is stored as two matrices."""
        src_lat, src_lon = -90.0 + (np.arange(GRID_LAT) + 0.5) * (180.0 / GRID_LAT), np.arange(GRID_LON) * (360.0 / GRID_LON)
        w_lat = CubicSpline(src_lat, np.eye(GRID_LAT))(np.clip(LAT, src_lat[0], src_lat[-1]))
        closed, unit = np.append(src_lon, 360.0), np.vstack([np.eye(GRID_LON), np.eye(GRID_LON)[:1]])
        w_lon = CubicSpline(closed, unit, bc_type="periodic")(LON)
        self.w_lat, self.w_lon_t = (torch.from_numpy(np.ascontiguousarray(w)).to(device, torch.float64) for w in (w_lat, w_lon.T))
        speeds = [v for v in SCORED if "wind_speed" in v]
        self.plain = [VAR_INDEX.get(v, 0) for v in SCORED]  # wind speed is filled in afterwards
        self.speed = [SCORED.index(v) for v in speeds]
        self.u, self.v = ([VAR_INDEX[v.replace("wind_speed", f"{c}_component_of_wind")] for v in speeds] for c in "uv")
        self.positive = [i for i, v in enumerate(SCORED) if "wind_speed" in v or "humidity" in v]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Physical states -> fields on the 1.5 degree grid, longitude first as in WeatherBench."""
        x = x.double()
        fields = x[..., self.plain, :, :]
        fields[..., self.speed, :, :] = torch.sqrt(x[..., self.u, :, :] ** 2 + x[..., self.v, :, :] ** 2)
        out = (self.w_lat @ fields @ self.w_lon_t).transpose(-2, -1).float()  # WeatherBench stores forecasts in float32
        out[..., self.positive, :, :] = out[..., self.positive, :, :].clamp(min=0.0)
        return out.double()
