---
license: cc-by-nc-sa-4.0
tags: [weather, forecasting, ensemble, looped-transformer, era5]
---
<!-- Use this file as README.md of the Hugging Face model page. -->
# Loocas

Global weather forecasts to 14 days with 9.9 million parameters: 69 variables, 1.4° grid, deterministic and ensemble forecasts.
Two ConvNeXt blocks at full resolution and two Transformer blocks are applied four times in every forecast step.

| File | Use |
|:--|:--|
| `checkpoints/loocas-ensemble.safetensors` | ensemble with any number of members |
| `checkpoints/loocas-deterministic.safetensors` | deterministic forecast |
| `checkpoints/loocas-rollout.safetensors` | starting point for training the ensemble |

```bash
git clone https://github.com/ZhanxiangHua/loocas && cd loocas
uv sync
uv run loocas forecast --checkpoint checkpoints/loocas-ensemble.safetensors --members 50 --start 2020-01-01T00 --out forecast.nc
```

Coding agents: read `AGENTS.md` and `skills/loocas/SKILL.md`.

- **Training data:** ERA5, 1979 to 2018 for training, 2019 for choices, 2020 for the final test. Source: WeatherBench 2.
- **Results:** the [project page](https://zhanxianghua.github.io/loocas/) and the README of the [code repository](https://github.com/ZhanxiangHua/loocas) compare the scores with IFS and other machine learning models.
- **Limits:** no precipitation; no fronts, tropical cyclone cores or local extremes at 1.4°; tested only from ERA5 states. This is research
  software and not meant for safety decisions.
- **Licence:** weights CC BY-NC-SA 4.0, code Apache 2.0. Contains modified ERA5 data (Copernicus Climate Change Service / ECMWF, CC BY 4.0).
