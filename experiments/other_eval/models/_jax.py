"""Forecasts with the released code of GraphCast and GenCast."""
from __future__ import annotations

import dataclasses

import numpy as np


def inputs_and_template(file, task, hours: int, steps: int) -> tuple:
    """Two observed states from an example file, and empty targets and forcings for `steps` steps.

    The forcings of the first step are repeated: speed does not depend on their values.
    """
    import pandas as pd
    import xarray as xr
    from weathernext.utils import data_utils
    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        xr.load_dataset(file), target_lead_times=slice(f"{hours}h", f"{hours}h"), **dataclasses.asdict(task))
    leads = pd.to_timedelta(np.arange(1, steps + 1) * hours, unit="h")
    forcings = forcings.drop_vars("datetime", errors="ignore").isel(time=[0] * steps).assign_coords(time=leads)
    # empty targets that need no memory
    empty = {k: (v.dims, np.broadcast_to(np.float32(np.nan), [steps if d == "time" else n for d, n in zip(v.dims, v.shape)])) for k, v in targets.items()}
    template = xr.Dataset(empty, {k: v for k, v in targets.coords.items() if k not in ("time", "datetime")}).assign_coords(time=leads)
    return inputs.drop_vars("datetime", errors="ignore"), template, forcings


def forecaster(predict, inputs, template, forcings):
    """The `forecast` function for timing.py. States stay on the GPU."""
    import jax
    from weathernext.utils import rollout
    ready = {}  # the inputs of the current batch size, on the GPU

    def forecast(members: int):
        """`members` forecasts in one batch."""
        if members not in ready:
            ready.clear()
            ready[members] = jax.device_put(inputs.isel(batch=[0] * members))
        many = lambda x: x.isel(batch=[0] * members) if "batch" in x.dims else x
        state = None
        run = rollout.chunked_prediction_generator
        for state in run(predict, jax.random.PRNGKey(0), ready[members], many(template), num_steps_per_chunk=1, forcings=many(forcings)):
            yield state  # one state per step
        jax.block_until_ready(state)
    return forecast


def info(params, **more) -> dict:
    """Common entries of the description of a model."""
    import jax
    return {"parameters": int(sum(x.size for x in jax.tree_util.tree_leaves(params))), "jax": jax.__version__, "wait": lambda: None, **more}
