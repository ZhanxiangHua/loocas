# Guide for coding agents

Loocas is a 9.9M-parameter looped neural network, with Transformer blocks on tokens and ConvNeXt blocks at full resolution, for global weather forecasts. `checkpoints/` has the
deterministic model, the ensemble model, and `loocas-rollout`, from which the ensemble was trained.
If a user gives you this repository or its Hugging Face page and asks for something, read `skills/loocas/SKILL.md` first. It has the
commands and sizes for installing, forecasting, evaluating and training, and answers to common questions.

## Commands

```bash
uv sync                                       # exact tested environment (.venv); or: pip install -e .
uv run loocas check                           # GPU, data, checkpoints; always start here
uv run loocas <command> --help                # download, stats, train, forecast, evaluate, compare
uv run python -m unittest tests.test_model    # CPU, no data
uv run python -m unittest tests.test_experiments   # scripts in experiments/, CPU, no data
uv run python -m unittest tests.test_turbo    # needs an NVIDIA GPU
```

## Map

| Path | Content |
|:--|:--|
| `loocas/config.py` | variables, grid, years, forecast steps, model size |
| `loocas/model/` | `network.py` (one step; its top links the terms of the paper to the names in the code), `layers.py`, `grid_state.py` (the loop's state at full resolution), `noise.py`, `sphere.py`, `solar.py`, `checkpoint.py` |
| `loocas/rollout.py` | chains steps; used by training, evaluation and inference |
| `loocas/data/` | download, statistics, reading, training samples |
| `checkpoints/` | weights with their normalisation constants; `MODEL_CARD.md` describes them |
| `loocas/training/` | `train.py` (all stages), `losses.py`, `optim.py`, `precision.py`, `validate.py`; settings in `configs/loocas.yaml`, those of the first version (attention blocks only) in `configs/attention_only.yaml` |
| `loocas/inference/` | `forecast.py`; `turbo/` is the fast engine |
| `loocas/evaluation/` | WeatherBench scores and comparison with other models |
| `scores/` | our 2020 scores in the WeatherBench format |
| `docs/` | project page: `machine.js` is the opening animation, `film.js` the film of one pass, `globe-view.js` the globe, `heat-view.js` the heatwaves; `make_results.py`, `make_globe.py`, `make_heat.py` and `make_film.py` write its data; after a change to `model/network.py` record the film again |
| `experiments/` | one folder per experiment; `other_eval/` times other published models (`timing.py`, one file per model in `models/`, one environment per family in `envs/`), `loop_ablation/` tests how to train the loop, `convnext_loop/` which convolutions to add to it, `noise_ablation/` which parts of the noise layer matter, `heatwave/` and `cyclones/` compare forecasts of heatwaves and hurricane tracks, `engine_speed/` measures the turbo engine and its single kernels on one GPU, `paper_figures/` draws the figures |

## Rules

- 2019 is for choices, 2020 is only for the final test. Never tune anything on 2020.
- State tensors are (batch, 69, 128, 256), latitude from south to north, longitude from 0. The variable order is `config.VARIABLES`.
- Online starting states (`OnlineStore` in `data/store.py`) come from WeatherBench 2 (1959 to 2021) or ARCO-ERA5 (1940 until about a week ago). If a date is
  not available, tell the user which period is; do not switch to another date without asking.
- Normalisation constants are stored in every checkpoint as `stats.*` (`data/stats.py`, `model/checkpoint.py`). Always use the ones of the checkpoint;
  `data/era5/stats.npz` has the same numbers and is only for training from scratch.
- Say "deterministic forecast" for the forecast without noise, not "single forecast".
- The loop and noise studies use the first version of the model. Its weights are only in the git history (the command is in their READMEs), so never
  rewrite or squash the history.
- Every number in the paper has a script in `experiments/`. A new experiment gets a folder with a README (question, command, result), a line in
  `experiments/README.md` and an entry in `tests/test_experiments.py`.
- Parameter names are part of the checkpoint format. Do not rename them.
- A change to `model/` also needs the same change in `inference/turbo/engine.py`; `tests/test_turbo.py` compares the two.
- Every function has a docstring, and a comment says what each loop does. Files name the sources of borrowed ideas at the top.
- Ask the user before downloads over 10 GB and before training runs.
