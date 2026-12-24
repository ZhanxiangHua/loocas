"""GenCast (Price et al. 2024, https://doi.org/10.1038/s41586-024-08252-9, https://github.com/google-deepmind/weathernext).

0.25 degrees, the model in WeatherBench. 20 steps of 12 hours to day 10, each with 39 calls of the denoiser: 780 calls. Needs about 60 GB
of GPU memory. The attention for GPUs is chosen as in the released instructions. JAX compiles it always.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from models._jax import forecaster, info, inputs_and_template


def load(weights: Path, device: str, compiled: bool):
    """See timing.py."""
    import haiku as hk
    import jax
    import xarray as xr
    from weathernext.utils import checkpoint, normalization
    from weathernext.weathernext1_gen import gencast, nan_cleaning
    folder = weights / "weights/gencast"
    with open(folder / "params.npz", "rb") as f:
        saved = checkpoint.load(f, gencast.CheckPoint)
    stats = {k: xr.load_dataset(folder / f"{k}.nc") for k in ("diffs_stddev_by_level", "mean_by_level", "stddev_by_level")}
    lowest, network = xr.load_dataset(folder / "min_by_level.nc"), saved.denoiser_architecture_config
    transformer = dataclasses.replace(network.sparse_transformer_config, attention_type="triblockdiag_mha", mask_type="full")
    network = dataclasses.replace(network, sparse_transformer_config=transformer)

    @hk.transform_with_state
    def step(inputs, targets_template, forcings):
        """One step, built as in the released demo."""
        model = gencast.GenCast(sampler_config=saved.sampler_config, task_config=saved.task_config, denoiser_architecture_config=network,
                                noise_config=saved.noise_config, noise_encoder_config=saved.noise_encoder_config)
        model = normalization.InputsAndResiduals(model, **stats)
        model = nan_cleaning.NaNCleaner(predictor=model, reintroduce_nans=True, fill_value=lowest, var_to_clean="sea_surface_temperature")
        return model(inputs, targets_template=targets_template, forcings=forcings)
    run = jax.jit(lambda params, rng, inputs, targets_template, forcings: step.apply(params, {}, rng, inputs, targets_template, forcings)[0])
    params = jax.device_put(saved.params)
    data = inputs_and_template(folder / "example.nc", saved.task_config, 12, 20)
    return forecaster(lambda rng, **x: run(params, rng, **x), *data), info(params, networks=1, calls=780, steps=20, grid="721x1440", precision="as released")
