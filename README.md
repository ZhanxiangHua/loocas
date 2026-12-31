<div align="center">

# Loocas: a skillful small looped neural network for global weather forecasting

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code license](https://img.shields.io/badge/Code-Apache_2.0-blue.svg)](LICENSE)
[![Weights license](https://img.shields.io/badge/Weights-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE-WEIGHTS)

[![Project page](https://img.shields.io/badge/Project-page-orange.svg)](https://zhanxianghua.github.io/loocas/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.49145-b31b1b.svg)](https://doi.org/10.48550/arXiv.2612.49145)

![Size, speed and skill of Loocas and other learned weather models](docs/frontier.png)

Official code of the paper, with pretrained weights, the full training pipeline and a fast inference engine.<br>
**9.9 million parameters · 50 ten-day forecasts in 12 seconds on one A100 GPU**

</div>

*Size, speed and skill of learned global weather models: mean skill in 2020 over days 1 to 10 and eight variables, against IFS-HRES (left) and IFS-ENS (right), the operational forecasts of the European weather center.
Loocas is the smallest and the fastest model in this comparison.*

Most weather models stack many different layers. Loocas applies the same few blocks four times: two ConvNeXt blocks that refine every grid cell, and
two Transformer blocks that look at the whole globe. Small adapters tell the blocks which pass they are in. Noise that is smooth on the sphere enters inside the loop and turns the deterministic forecast into an
ensemble.

**Why the name?** Loocas is "LoopCast" without the p and the t. We left the full name free on purpose: we hope that someone in the community
builds a better looped weather model and calls it LoopCast.

- **Small:** 9.9M parameters, 40 MB per checkpoint. The weights are part of this repository.
- **Ensemble and deterministic forecasts** to 14 days, 69 variables, 1.4° grid.
- **Training cost:** about 105 A100 GPU-hours for the deterministic model, and about 65 more to turn it into the ensemble. On four GPUs, that is 26 and 16 hours.
- **Skill:** the ensemble has a 3 to 7% lower CRPS than IFS-ENS on days 1 to 10 of 2020 (mean of 19
  variables), and the deterministic forecast has a lower RMSE than IFS-HRES for all 19 variables on all ten days.
- **Open:** data preparation, training, evaluation and a fast inference engine.

## Quick start

```bash
git clone https://github.com/ZhanxiangHua/loocas && cd loocas
uv sync                      # or: pip install -e .   or: conda env create -f environment.yml
uv run loocas check          # what is installed, which GPU, what is missing

# ensemble forecast: mean and spread of 50 members for 14 days
uv run loocas forecast --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 --start 2020-01-01T00 --out ensemble.nc

# deterministic forecast; also works without a GPU
uv run loocas forecast --checkpoint checkpoints/loocas-deterministic.safetensors --members 0 --start 2020-01-01T00 --out deterministic.nc

# the same with the fast engine: add --engine turbo (NVIDIA GPUs only)
uv run loocas forecast --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 --start 2020-01-01T00 --out ensemble.nc --engine turbo
```

The starting states are downloaded from public archives, and no account is needed: WeatherBench 2 for 1959 to 2021, and
[ARCO-ERA5](https://github.com/google-research/arco-era5) for other dates from 1940 until about a week ago. If a date is not available, the command
stops and says which period is. ERA5 of the last two to three months is preliminary and may still change a little. The first forecast with `--engine turbo` is slower because it compiles, so the engine
pays off when one Python process makes many forecasts, as in `loocas evaluate` or with `Forecaster(..., engine="turbo")`; see
[skills/loocas](skills/loocas/SKILL.md).

**With a coding agent:** give it the link to this repository and ask, for example, "make an ensemble forecast for 1 March 2020 and plot Z500".
[AGENTS.md](AGENTS.md) and [skills/loocas](skills/loocas/SKILL.md) tell it how to set up, forecast, evaluate and train.

## Results

ERA5 as truth, year 2020, 732 starts (00 and 12 UTC), WeatherBench grid of 240 × 121 points, 19 variables (wind speeds are not counted, because they follow from the wind components). The other models are
those of Figure 1 of the paper, ordered by size. Their scores are the official WeatherBench files, except for U-Cast, Sonny and Stormer, whose released weights we ran and scored ourselves
([how](experiments/other_eval/README.md)). Each cell shows on how many variables Loocas has the smaller error, and in brackets the mean difference of the error.
**Negative means that Loocas is better.**

<!-- RESULTS -->
Ensemble, 50 members, CRPS:

| Loocas is better than | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|:--|--:|--:|--:|--:|--:|
| IFS-ENS | 15 of 19 (-7.0%) | 19 of 19 (-6.1%) | 19 of 19 (-5.1%) | 19 of 19 (-4.4%) | 19 of 19 (-3.0%) |
| GenCast | 0 of 19 (+14.8%) | 0 of 19 (+5.1%) | 0 of 19 (+3.3%) | 0 of 19 (+2.0%) | 0 of 19 (+1.0%) |
| ArchesWeatherGen | 2 of 19 (+4.9%) | 2 of 19 (+2.6%) | 0 of 19 (+2.0%) | 0 of 19 (+1.4%) | 0 of 19 (+1.0%) |
| U-Cast | 0 of 19 (+12.3%) | 0 of 19 (+5.2%) | 0 of 19 (+3.5%) | 0 of 19 (+2.4%) | 1 of 19 (+1.0%) |

Deterministic forecast, RMSE:

| Loocas is better than | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|:--|--:|--:|--:|--:|--:|
| IFS-HRES | 19 of 19 (-11.9%) | 19 of 19 (-11.6%) | 19 of 19 (-12.4%) | 19 of 19 (-13.3%) | 19 of 19 (-12.9%) |
| Sonny | 18 of 19 (-10.0%) | 19 of 19 (-11.0%) | 19 of 19 (-10.2%) | 19 of 19 (-7.7%) | 18 of 19 (-2.1%) |
| GraphCast | 1 of 19 (+14.7%) | 0 of 19 (+5.9%) | 0 of 19 (+2.5%) | 16 of 19 (-0.6%) | 17 of 19 (-3.0%) |
| Pangu-Weather | 4 of 19 (+0.8%) | 18 of 19 (-2.6%) | 19 of 19 (-5.8%) | 19 of 19 (-8.4%) | 19 of 19 (-9.9%) |
| ArchesWeather-Mx4 | 8 of 19 (+2.7%) | 8 of 19 (+0.5%) | 16 of 19 (-1.3%) | 14 of 19 (-0.7%) | 0 of 19 (+3.1%) |
| Stormer | 7 of 19 (+0.2%) | 9 of 19 (-0.5%) | 4 of 19 (+0.9%) | 2 of 19 (+3.0%) | 0 of 19 (+7.0%) |
| FuXi | 0 of 12 (+11.2%) | 0 of 12 (+4.4%) | 0 of 12 (+1.1%) | 0 of 12 (+8.4%) | 0 of 12 (+12.3%) |
<!-- /RESULTS -->

FuXi is compared on the 12 variables in its official file. The [project page](https://zhanxianghua.github.io/loocas/#results) also shows Sonny-ENS and NeuralGCM-ENS.
All choices were made on 2019, and 2020 was only used for the final scores. Our forecasts are converted from 1.4° to the WeatherBench grid with cubic interpolation.
`uv run loocas compare --help` compares with every official model, and `scores/` has our files.

<!-- TURBO -->
### Speed

Seconds per forecast on one GPU, without loading data and after the first call, which compiles:

| GPU | 50 members, 14 days: turbo | standard | 1 member, 60 steps of 12 h: turbo | standard |
|:--|--:|--:|--:|--:|
| H100 (80 GB) | 8.8 | 28.7 | 0.68 | 2.5 |
| A100 (40 GB) | 16.1 | 50.8 | 1.28 | 4.1 |
| L40 (48 GB) | 25.7 | 75.6 | 1.51 | 3.4 |
| V100 (32 GB) | 62.9 | – | 4.6 | 43.5 |

The V100 has no hardware for bfloat16, the 16-bit format of the standard engine. PyTorch emulates it, which explains the 43.5 s, and 50 members
run out of memory.

The 50 members run in batches of 26 and 24. The turbo engine needs up to 9.6 GB of GPU memory in this test (V100: 10.7 GB), the standard engine 14.1 GB.

The turbo engine gives the same scores: over 183 starts of 2020 with 50 members, CRPS and RMSE averaged over the 19 variables differ by at most 0.2% from the
standard engine on every day, and the spread-skill ratio by less than 0.5%. The scores above are from the standard engine.
<!-- /TURBO -->

## How it works

![One forecast step, the noise layer, and the noise added at each pass](docs/design.png)

```text
state, last change, sunlight, orography
           |
      input layers               make two states: every grid cell, and 8,192 tokens (2x2 grid cells each)
           |
     entry block A               on the tokens
           |
+-- loop: 4 passes, the same weights every time, plus small adapters -----------+
|  2 ConvNeXt blocks, 3 times    on every grid cell, with the tokens added      |
|          |                                                                    |
|       block A                  on the tokens, with the ConvNeXt result added  |
|          |                                                                    |
|       block B                  on the tokens                                  |
|          |                                                                    |
|       local 3x3                neighboring tokens                             |
|          |                                                                    |
|       + noise                  only in the ensemble                           |
|          |                                                                    |
|       rescale                                                                 |
+-------------------------------------------------------------------------------+
           |
     exit block B                reads the tokens of all passes
           |
        decoder                  joins the tokens and the full-resolution state
           |
change over the next 12 or 24 hours
```

One call of the network is one forecast step: 12 hours up to day 4, then 24 hours. A 14-day forecast takes 18 steps.

- **Shared weights.** The entry block prepares the input for the loop, and the exit block reads the results of all passes. They reuse blocks A
  and B, so ten block calls share two sets of weights.
- **Two states.** The loop refines the tokens and a second state that keeps every grid cell. In every pass, the tokens are added to the full-resolution
  state, two ConvNeXt blocks run on it three times, and the result goes back to the tokens. Every pass has its own 7×7 filters; the channel
  mixing is shared. At the same number of parameters this is 6% more accurate than attention alone
  ([experiments/convnext_loop](experiments/convnext_loop)).
- **Local 3×3.** A small convolution that lets neighboring points exchange information. The two blocks look at the whole globe.
- **Noise inside the loop.** One small module acts at every pass. Its strength depends on the loop depth, the step length and the state of
  the atmosphere. Each step draws three independent fields of one spatial scale, and the loop depth decides how they are mixed.
- **Training in stages.** Single steps, then forecasts of several days, then the ensemble with a loss made of CRPS, patches and waves. [configs/loocas.yaml](configs/loocas.yaml) has every setting.

In the code, the input layers are called `stem`, the entry and exit blocks `prelude` and `coda`, the local 3×3 layer `stencil`, the layer that
reads all passes `loop_highway`, and the ConvNeXt blocks of the full-resolution state `grid_blocks`. These names are part of the checkpoints and stay as they are.

## Reproduce

| Step | Command | Size |
|:--|:--|:--|
| Data | `loocas download train --data-dir data/era5` | 570 GB (1979–2021) |
| Statistics (optional, the file is included) | `loocas stats --data-dir data/era5 --out data/era5/stats.npz` | |
| Training | `torchrun --standalone --nproc_per_node=4 -m loocas train --data-dir data/era5 --out-dir runs/loocas` | see below |
| References | `loocas download reference --ref-dir data/reference` | |
| Evaluation | `torchrun --standalone --nproc_per_node=4 -m loocas evaluate --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 --data-dir data/era5 --ref-dir data/reference --out-dir results/ensemble` | |

**Normalization constants.** Every checkpoint holds its own: mean and standard deviation of the 69 variables, and of their changes over 12 and
24 hours, as tensors named `stats.*`. Forecasts, evaluation and training with `--init` read them from there, so nothing else is needed. Only
training from scratch reads `stats.npz` in the data folder. `data/era5/stats.npz` is part of this repository and has the same numbers (1979–2018);
copy it if your data is in another folder.

Measured GPU-hours on A100 (40 GB), four GPUs in parallel:

| Stage | Updates | GPU-hours |
|:--|--:|--:|
| `base` | 80,000 | 49 |
| `finetune` | 54,750 | 32 |
| `rollout`, stopped early | 5,016 | 23 |
| **Deterministic model** | | **about 105** |
| `noise_warmup`, `ensemble`, `ensemble_rollout` | 24,000 | 65 |
| **Ensemble model, all stages** | | **about 170** |

`checkpoints/loocas-rollout.safetensors` is the model from which the ensemble was trained. To train only the ensemble,
add `--init checkpoints/loocas-rollout.safetensors --stages noise_warmup ensemble ensemble_rollout`.

This repository is a cleaned-up version of our research code. Model, losses, schedules and optimizer were checked against the original, but
the full training has not been repeated with the cleaned-up code. Checkpoint choice is simpler here: one score on 23 variables in every stage.

**The first version.** Until December 2026, Loocas had attention blocks only. The loop study and the noise study use that network. Its files still load, and
[configs/attention_only.yaml](configs/attention_only.yaml) has its training stages. Its weights are in the history of this repository, for example
`git show 4827b7e:checkpoints/loocas-rollout.safetensors > checkpoints/attention-only-rollout.safetensors`.

**The experiments of the paper.** Every experiment has a folder with scripts, commands and results, see [experiments](experiments).

## Sources

Loocas builds on ideas from many projects, named at the top of the files that use them and in [NOTICE](NOTICE):
[Stormer](https://github.com/tung-nd/stormer) (variables, tokens, weights),
[Huginn](https://arxiv.org/abs/2502.05171) and the [Universal Transformer](https://arxiv.org/abs/1807.03819) (loops),
[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) (adapters per pass),
[ConvNeXt](https://arxiv.org/abs/2201.03545) and [Looped ConvNeXt](https://arxiv.org/abs/2612.37755) (convolution blocks, and repeating them),
[SDL](https://arxiv.org/abs/2512.18815) (noise layers),
[Sonny](https://arxiv.org/abs/2603.21284), [Otter](https://arxiv.org/abs/2603.05445), [ATLAS](https://arxiv.org/abs/2601.18111),
[Earth2Studio](https://github.com/NVIDIA/earth2studio), [miniwx](https://github.com/NVlabs/miniwx),
[Muon](https://github.com/KellerJordan/Muon) and [WeatherBench](https://github.com/google-research/weatherbenchX).
Training data: ERA5 (Copernicus Climate Change Service / ECMWF, CC BY 4.0) through WeatherBench 2.

## License

Code: [Apache 2.0](LICENSE). Weights: [CC BY-NC-SA 4.0](LICENSE-WEIGHTS), for non-commercial use.

## Citation

If you use Loocas, please cite the [preprint](https://doi.org/10.48550/arXiv.2612.49145):

```bibtex
@misc{hua2026loocas,
  title         = {Loocas: a skillful small looped neural network for global weather forecasting},
  author        = {Hua, Zhanxiang and Ma, Chengqian},
  year          = {2026},
  eprint        = {2612.49145},
  archivePrefix = {arXiv},
  primaryClass  = {physics.ao-ph},
  doi           = {10.48550/arXiv.2612.49145},
  url           = {https://doi.org/10.48550/arXiv.2612.49145}
}
```
