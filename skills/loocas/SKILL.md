---
name: loocas
description: Set up and use Loocas, a 9.9M-parameter looped neural network for global weather forecasts. Use when the user mentions Loocas or gives its GitHub or Hugging Face link, or wants to install it, make a deterministic or ensemble forecast, download ERA5 for it, evaluate it on WeatherBench, reproduce the paper's results, train or change it, or understand its configuration.
---

# Loocas

Global forecasts to 14 days: 69 variables on a 1.4° grid. One code base, three checkpoints of 40 MB each in `checkpoints/`:

| File | Use |
|:--|:--|
| `loocas-ensemble.safetensors` | ensemble forecasts with any number of members |
| `loocas-deterministic.safetensors` | deterministic forecast |
| `loocas-rollout.safetensors` | only for training: the ensemble was trained from it |

## First: find out what the user wants and what they have

1. Get the code if it is not there: `git clone <link>`. From a Hugging Face model page: `hf download <repo id> --local-dir loocas`.
2. Install: `uv sync` (exact tested versions). Without uv: `pip install -e .` or `conda env create -f environment.yml`.
3. Run `uv run loocas check`. It shows GPU, disk space, data and checkpoints, and names the command for what is missing.

| The user wants | Needs | Section |
|:--|:--|:--|
| a forecast | nothing else; a GPU for ensembles | Forecast |
| to compare our published scores with other models | a small download, no GPU | Compare |
| to repeat our evaluation | one GPU, about 45 GB of disk | Evaluate |
| to train | 4 GPUs with 40 GB, 570 GB of disk | Train |

Ask before you start a download over 10 GB or a training run, and say how large it is.

## Forecast

```bash
uv run loocas forecast --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 --start 2020-01-01T00 --out forecast.nc
```

- Without `--data-dir`, the starting states come from public archives of ERA5, every 6 hours. No account is needed. WeatherBench 2 is used from 1959 to 2021,
  and ARCO-ERA5 for other dates from 1940 until about a week ago. Both give the same states on our grid.
- For today or a future date there is no ERA5 yet. The command then stops and names the period that is available. Tell the user, and offer the last
  available start; do not replace the date without asking.
- The last two to three months are preliminary ERA5 (ERA5T), and the command says so. Our scores are for 2020; the skill for later years has not been measured.
- `--members 0` with the deterministic checkpoint gives a deterministic forecast. That also works on a CPU, but more slowly.
- The file has mean and spread. `--all-members` writes every member. `--variables` takes names such as `geopotential_500`.
- `--engine turbo` is faster on NVIDIA GPUs. Its first forecast includes compilation, so it pays off for many forecasts.
- The same start time gives the same ensemble.

From Python:

```python
import numpy as np
from loocas.data.store import OnlineStore
from loocas.inference.forecast import Forecaster

start = np.datetime64("2020-01-01T00")
store = OnlineStore([start - np.timedelta64(h, "h") for h in (24, 18, 12, 6, 0)])   # now and the last 24 hours, every 6 hours
model = Forecaster("checkpoints/loocas-ensemble.safetensors", engine="turbo")
for lead_hours, states in model.run(store, store.index_of(start), members=50):      # (50, 69, 128, 256), physical units
    print(lead_hours, states.mean(0).shape)
```

To start from other data, such as an operational analysis of today, write a class with the methods of `OnlineStore`: `index_of`, `hours`, `read` and `__len__`. `read` returns
(n, 69, 128, 256) float32 in the order of `loocas.config.VARIABLES`, latitude from south to north. The model was trained on ERA5;
its skill with other analyses has not been measured.

## Compare

```bash
uv run loocas download reference --ref-dir data/reference --year 2020 --scores-only
uv run loocas compare --ours scores/loocas_ens_vs_era5_240x121_2020.nc --ref-dir data/reference --models ens gencast
```

`ens` is IFS-ENS and `hres` is IFS-HRES. A ratio below 1 means that our error is smaller. Without `--models`, every official file is listed.

## Repeat the experiments of the paper

Each folder in `experiments/` has a `README.md` with the question, the commands and the result: `loop_ablation/` (number of loop passes), `convnext_loop/` (convolutions in the loop),
`noise_ablation/` (parts of the noise layer), `heatwave/`, `cyclones/` (hurricane tracks), `other_eval/` (other models), `paper_figures/` (all figures). First run
`python -m unittest tests.test_experiments`, which needs no GPU or data. The ablations train on 4 GPUs for hours: ask before starting them.

## Time other models on the user's GPU

`experiments/other_eval/` times Loocas, Sonny, Stormer, U-Cast, Pangu-Weather, FuXi, ArchesWeather(Gen), GraphCast and GenCast in the same
way. Its `README.md` has the table of models, the rules and the licences; read it first.

1. Ask which models. Sizes: Sonny 0.1 GB, Pangu 1.2, GenCast 1.3, GraphCast 3.0, ArchesWeather and ArchesWeatherGen 3.3, Stormer 5.6,
   FuXi 6.3, U-Cast 28.7 (timing alone needs only `ucast.ckpt`, 7.2). Ask before more than 10 GB. The files go to a folder outside the repository.
2. `bash fetch.sh FOLDER <names>`.
3. Build only the environments needed: `envs/torch` (Loocas, Sonny, Stormer, U-Cast), `envs/onnx` (Pangu, FuXi), `envs/arches`
   (ArchesWeather, ArchesWeatherGen), `envs/jax` (GraphCast, GenCast).
4. `python timing.py <file in models/> --weights FOLDER --out results/<gpu>/<name>.json`, for PyTorch models also with `--compile`.

GenCast needs 80 GB of GPU memory, GraphCast about 40. On a cluster, unset `LD_LIBRARY_PATH` first: the environments bring their own CUDA
libraries. The runs use random inputs, so they say nothing about skill. For skill use `loocas compare`; `skill.py` there
scores U-Cast and Stormer, which have no official file.

## Evaluate

```bash
uv run loocas download train --data-dir data/era5 --years 2019-2021        # starting states, 40 GB
uv run loocas download reference --ref-dir data/reference --year 2020      # truth, climatology, scores of other models
uv run loocas evaluate --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 --year 2020 --every 4 --engine turbo \
    --data-dir data/era5 --ref-dir data/reference --out-dir results/ensemble
```

- `--every 4` uses a quarter of the 732 starts. Leave it out for the full test.
- The published numbers use all starts and the standard engine.
- Several GPUs: `uv run torchrun --standalone --nproc_per_node=4 -m loocas evaluate ...`.
- It continues after an interruption. If memory runs out, lower `--chunk` (members per batch).
- Protocol: 00 and 12 UTC starts, ERA5 as truth, 240 × 121 grid, cubic interpolation from our grid, fair CRPS, 19 variables in the tables (the score files also hold four wind speeds).

## Train

```bash
uv run loocas download train --data-dir data/era5                          # 1979-2021, 570 GB; one process per range of years is faster
uv run torchrun --standalone --nproc_per_node=4 -m loocas train --data-dir data/era5 --out-dir runs/loocas
```

- This runs all stages. `configs/loocas.yaml` explains every setting; `--set stage.setting=value` changes one.
- Only the ensemble, from our weights: add `--init checkpoints/loocas-rollout.safetensors --stages noise_warmup ensemble ensemble_rollout`.
- Normalisation constants are inside every checkpoint (tensors `stats.*`). `data/era5/stats.npz` in the repository has the same numbers and is read only when training starts from scratch, without `--init`. If the data is in another folder, copy the file there. `loocas stats` computes it again, for example for other training years.
- With a time limit (batch systems), add `--hours 11.5` and run the same command again until every stage is finished.
- `batch` is per GPU. With fewer GPUs, raise `steps` by the same factor to see as much data. The results will not be identical.

## What the main settings mean

| Name | Value | Meaning |
|:--|:--|:--|
| `loops` | 4 | how often the shared blocks are applied in one forecast step; fixed, because every pass has its own 7×7 filters |
| `grid_state_channels` | 192 | size of the loop's second state, which keeps every grid cell; 0 = attention blocks only, as in the first version |
| `STEPS` | 12 h to day 4, then 24 h | 18 forecast steps to day 14 |
| `noise_factor` | 0.235 | overall noise scale, as in SDL; learned gains decide how much is used |
| `spectral` | 0.3 or 0.5 | weight of the loss that keeps small scales realistic |
| `ema` | 0.9995 | averaging of the weights; the averaged model is validated and saved |

## Common problems

- `nvcc` failed or not found: only V100 GPUs need the CUDA compiler for the turbo engine. Use `--engine standard`.
- Credential errors while downloading: remove Google Cloud settings from the environment. The archives are public.
- Scores differ slightly from ours: GPU type and batch size change the rounding, and a chaotic system amplifies it at long lead times.

## Limits to tell the user about

- 1.4° cannot resolve fronts, tropical cyclone cores or local extremes. There is no precipitation.
- This is research software. Do not use it for safety decisions.
- Code: Apache 2.0. Weights: CC BY-NC-SA 4.0, which excludes commercial use.
