"""Everything the rest of the code agrees on: variables, grid, model size and forecast steps.

The 69 variables and their order follow Stormer (Nguyen et al., 2023, https://github.com/tung-nd/stormer).
The split into "dynamics" and "thermodynamics" variables follows the StepsNet idea of Sonny
(https://arxiv.org/abs/2603.21284).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------------------------------------------------
SURFACE_VARS: List[str] = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure"]
UPPER_VARS: List[str] = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity"]
PRESSURE_LEVELS: List[int] = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

VARIABLES: List[str] = SURFACE_VARS + [f"{var}_{level}" for var in UPPER_VARS for level in PRESSURE_LEVELS]
VAR_INDEX: Dict[str, int] = {name: i for i, name in enumerate(VARIABLES)}

# Fields that never change. They are inputs only.
STATIC_VARS: List[str] = ["geopotential_at_surface", "land_sea_mask", "standard_deviation_of_orography", "slope_of_sub_gridscale_orography"]
NUM_SOLAR = 5                                            # channels of the sunlight input, see model/solar.py

# Dynamics: wind, geopotential and pressure. Thermodynamics: temperature and humidity.
DYNAMICS_INDEX: List[int] = [VAR_INDEX[v] for v in ["10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure"]
                             + [f"{var}_{level}" for var in ("geopotential", "u_component_of_wind", "v_component_of_wind") for level in PRESSURE_LEVELS]]
THERMO_INDEX: List[int] = [VAR_INDEX[v] for v in ["2m_temperature"] + [f"{var}_{level}" for var in ("temperature", "specific_humidity") for level in PRESSURE_LEVELS]]
DYNAMICS_STATIC_INDEX: List[int] = [0, 2, 3]             # orography
THERMO_STATIC_INDEX: List[int] = [1]                     # land-sea mask

HUMIDITY_INDEX: List[int] = [i for i, v in enumerate(VARIABLES) if v.startswith("specific_humidity")]
WIND_INDEX: List[int] = [i for i, v in enumerate(VARIABLES) if "component_of_wind" in v]

# ---------------------------------------------------------------------------------------------------------------------
# Grid: 1.40625 degrees. Latitudes are cell centres from south to north, so there is no row on the poles.
# ---------------------------------------------------------------------------------------------------------------------
GRID_LAT, GRID_LON = 128, 256

# ---------------------------------------------------------------------------------------------------------------------
# Years. 2019 was used for every choice we made, 2020 only for the final test.
# ---------------------------------------------------------------------------------------------------------------------
TRAIN_YEARS: List[int] = list(range(1979, 2019))
VALIDATION_YEAR, TEST_YEAR = 2019, 2020

# ---------------------------------------------------------------------------------------------------------------------
# Forecast steps: 12 h steps to SWITCH_DAY, then 24 h steps to day 14. One entry = (step length in hours, lead time in hours).
# The models were trained, and the loop and noise studies made, with a change at day 3 (TRAINING_STEPS).
# ---------------------------------------------------------------------------------------------------------------------
SWITCH_DAY = 4                                           # chosen on 2019


def schedule(switch_day: int, days: int = 14) -> Tuple[Tuple[int, int], ...]:
    """12 h steps to `switch_day`, then 24 h steps."""
    return tuple([(12, h) for h in range(12, 24 * switch_day + 1, 12)] + [(24, h) for h in range(24 * switch_day + 24, 24 * days + 1, 24)])


STEPS, TRAINING_STEPS = schedule(SWITCH_DAY), schedule(3)


def steps_to(lead_hours: int, steps: Tuple[Tuple[int, int], ...] = STEPS) -> List[Tuple[int, int]]:
    """The part of a schedule that ends at `lead_hours`."""
    return [(dt, lead) for dt, lead in steps if lead <= lead_hours]


@dataclass(frozen=True)
class ModelConfig:
    """Size of the network. The defaults are the released 9.9M-parameter model."""

    width: int = 448                                     # features per token
    heads: int = 14                                      # attention heads of 32 features
    ffn_width: int = 1088                                # hidden features of the SwiGLU feed-forward layer
    loops: int = 4                                       # K, how often the two core blocks are repeated
    patch: int = 2                                       # a token is 2 x 2 grid cells
    grid_channels: int = 64                              # full-resolution stem
    decoder_channels: int = 96                           # full-resolution decoder
    modulation_rank: int = 32                            # low-rank adaLN
    core_lora_rank: int = 8                              # LoRA that adapts the core blocks to the loop number
    end_lora_rank: int = 40                              # LoRA that turns the core blocks into prelude and coda
    depth_bases: int = 4                                 # basis functions over loop depth
    embedder_width: int = 128                            # hidden features of the embedders of step length and loop depth
    grid_state_channels: int = 192                       # features of the loop's second state, at full resolution; 0 = no such state
    grid_state_blocks: int = 2                           # different ConvNeXt blocks that work on it
    grid_state_repeats: int = 3                          # how often they run in every pass
    location_channels: int = 16                          # learned features of each location
    patch_features: int = 6                              # features per input channel and token
    noise_channels: int = 32                             # noise fields in the loop, per mixture component
    noise_components: int = 3                            # independent draws that are mixed by loop depth
    grid_noise_channels: int = 16                        # noise fields in the decoder
    style_dim: int = 64                                  # random vector per member that scales the channels
    grid_style_dim: int = 32
    noise_gate_rank: int = 16
    noise_factor: float = 0.235                          # overall scale of the noise, as in SDL
    loop_noise_spectrum: Tuple[float, float] = (18.0, 2.0)    # Matern (tau, alpha): roughly 350-900 km
    grid_noise_spectrum: Tuple[float, float] = (72.0, 1.25)   # Matern (tau, alpha): roughly 90-180 km


# The first version of Loocas has attention blocks only. The loop study and the first released weights use it.
ATTENTION_ONLY = {"core_lora_rank": 28, "embedder_width": 448, "grid_state_channels": 0}


def saved_config(values: Dict) -> ModelConfig:
    """The size of a stored model. Files of the first version do not mention the full-resolution state."""
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
    if "grid_state_channels" not in values:
        values = {**values, "grid_state_channels": 0, "embedder_width": values["width"]}
    return ModelConfig(**values)
