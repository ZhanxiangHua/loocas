"""GraphCast (Lam et al. 2023, https://doi.org/10.1126/science.adi2336, https://github.com/google-deepmind/weathernext).

0.25 degrees, 37 levels: the model in WeatherBench. 40 steps of 6 hours to day 10. Released precision: bfloat16. JAX compiles it always.
"""
from __future__ import annotations

from pathlib import Path

from models._jax import forecaster, info, inputs_and_template


def load(weights: Path, device: str, compiled: bool):
    """See timing.py."""
    import haiku as hk
    import jax
    import xarray as xr
    from weathernext.utils import casting, checkpoint, normalization
    from weathernext.weathernext1_graph import graphcast
    folder = weights / "weights/graphcast"
    with open(folder / "params.npz", "rb") as f:
        saved = checkpoint.load(f, graphcast.CheckPoint)
    stats = {k: xr.load_dataset(folder / f"{k}.nc") for k in ("diffs_stddev_by_level", "mean_by_level", "stddev_by_level")}

    @hk.transform_with_state
    def step(inputs, targets_template, forcings):
        """One step, built as in the released demo."""
        model = casting.Bfloat16Cast(graphcast.GraphCast(saved.model_config, saved.task_config))
        return normalization.InputsAndResiduals(model, **stats)(inputs, targets_template=targets_template, forcings=forcings)
    run = jax.jit(lambda params, rng, inputs, targets_template, forcings: step.apply(params, {}, rng, inputs, targets_template, forcings)[0])
    params = jax.device_put(saved.params)
    data = inputs_and_template(folder / "example.nc", saved.task_config, 6, 40)
    return forecaster(lambda rng, **x: run(params, rng, **x), *data), info(params, networks=1, calls=40, steps=40, grid="721x1440", precision="bfloat16")
