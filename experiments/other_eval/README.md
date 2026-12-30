# Other models: speed and skill

**Question:** how do size, speed and skill of Loocas compare with other published models?

**Result:** Loocas is the smallest and fastest model, but most larger models forecast better. Mean skill in 2020 over days 1 to 10 and eight variables:

- RMSE against IFS-HRES: Sonny +5.4%, Pangu-Weather +7.4%, Loocas +13.0%, ArchesWeather-Mx4 +13.6%, Stormer +14.9%, GraphCast +15.2%, FuXi +18.6%
- CRPS against IFS-ENS: Loocas +6.5%, ArchesWeatherGen +8.7%, U-Cast +10.1%, GenCast +10.7%

Time for 50 ten-day forecasts (compiled, fastest batch size): Loocas 23.3 s as an ensemble and 22.5 s deterministic, or 12.1 s and 11.9 s in our engine;
the next fastest models are Sonny (30.0 s) and U-Cast (36.4 s).

Checks of our own runs: Stormer has +14.7% in the official file (a similar version). U-Cast's CRPS of Z500 at days 1, 3 and 10 is 19.7, 53.9 and
253.2, against 19.6, 53.5 and 253 in its paper.

Timed on an A100 with 80 GB. The skill comes from the official 2020 scores of
WeatherBench; for U-Cast, Stormer and Sonny, which have none for the timed version, from our own runs (see Skill).

## What is compared

| Model | File in `models/` | Networks | Calls to day 10 | Grid | Environment |
|:--|:--|--:|--:|:--|:--|
| Loocas, deterministic | `loocas_deterministic`, `loocas_deterministic_turbo` | 1 | 14 | 1.4° | `torch` |
| Pangu-Weather, 24 h network | `pangu` | 1 | 10 | 0.25° | `onnx` |
| GraphCast, 37 levels | `graphcast` | 1 | 40 | 0.25° | `jax` |
| FuXi, short and medium | `fuxi` | 2 | 40 | 0.25° | `onnx` |
| Stormer, mean of 6, 12 and 24 h steps | `stormer` | 1 | 70 | 1.4° | `torch` |
| ArchesWeather-Mx4 | `archesweather` | 4 | 40 | 1.5° | `arches` |
| Sonny, mean of 6, 12 and 24 h steps | `sonny` | 1 | 70 | 1.5° | `torch` |
| **Ensembles, per member** | | | | | |
| Loocas, ensemble | `loocas_ensemble`, `loocas_ensemble_turbo` | 1 | 14 | 1.4° | `torch` |
| GenCast | `gencast` | 1 | 780 | 0.25° | `jax` |
| ArchesWeatherGen | `archesweathergen` | 5 | 290 | 1.5° | `arches` |
| U-Cast, deep ensemble | `u_cast` | 4 | 20 | 1.5° | `torch` |

Not included: Sonny-ENS, because its weights for weather forecasts are not published, and NeuralGCM, because it is a hybrid with a
numerical dynamical core. Both have better CRPS than Loocas, and NeuralGCM-ENS has a similar number of parameters. Say so next to any
figure made from this table.

## Run

```bash
export OTHER_MODELS=/path/outside/this/repository
bash fetch.sh $OTHER_MODELS sonny u-cast stormer pangu fuxi arches graphcast gencast    # about 53 GB, or name only some
cd envs/torch && UV_PROJECT_ENVIRONMENT=$OTHER_MODELS/envs/torch uv sync && cd ../..     # the same for onnx, arches and jax
$OTHER_MODELS/envs/torch/bin/python timing.py sonny --weights $OTHER_MODELS --out results/a100/sonny.json
$OTHER_MODELS/envs/torch/bin/python timing.py sonny --weights $OTHER_MODELS --compile --out results/a100/sonny_compile.json
```

There is one environment per software family because the models need different versions of PyTorch, JAX and ONNX Runtime. All of them
bring their own CUDA 12 libraries. Unset `LD_LIBRARY_PATH`, so that libraries from cluster modules do not mix with them.

GenCast needs a GPU with 80 GB, GraphCast one with 40 GB or more.

## Skill

`skill.py` runs U-Cast (deep ensemble: 50 members, 13, 13, 12 and 12 from its four networks) and Stormer and Sonny (mean of the three step lengths) for
every 00 and 12 UTC start of 2020 and scores them as Loocas is scored: CRPS, RMSE, ACC, bias, MAE, activity and spread for 23 variables and 34
regions, rank histograms and power spectra, one file per start. Its top lists the content of the files.

```bash
python skill_inputs.py --weights $OTHER_MODELS                                                             # 7 GB, for U-Cast and Sonny
python skill.py u_cast --weights $OTHER_MODELS --ref-dir ../../data/reference --out-dir results/skill --shard 0/4   # one per GPU: 0/4 to 3/4
python skill.py u_cast --weights $OTHER_MODELS --ref-dir ../../data/reference --out-dir results/skill --finish      # joins them
```

For Sonny replace `u_cast` by `sonny`. For Stormer add `--data-dir ../../data/era5 --compile`. U-Cast and Stormer need about 12 GPU hours each on an A100, and U-Cast 130 GB of disk.

## Rules

- U-Cast's four networks share the members, and each member uses one of them. So its size is four networks, and its time that of one.
- One forecast of 10 days, inputs already on the GPU, clock stopped when the last state is ready. All networks and all averaged forecasts
  of a model count. Loading, compiling and writing files do not.
- Both panels show the time for 50 forecasts of 10 days on one GPU (`seconds_50_members`): 50 members of an ensemble model, or 50 starts or
  perturbed initial states of a deterministic model. Each model runs at its fastest batch size among 1, 2, 5, 10, 25 and 50, one batch after
  the other. The search stops when a larger batch gains less than 3% or does not fit. Pangu-Weather and FuXi are released with a fixed batch
  size of one. The time of one batch is measured and multiplied by the number of batches.
- Both axes are log10. The table also gives the time per step and member (`ms_per_step`) and the step length. A step moves the state forward
  once and includes all networks and denoising calls.
- The figure shows PyTorch models with `torch.compile`; the table also gives the times of the original code. Only U-Cast's own script offers
  compilation. For Sonny and Stormer a plain `torch.compile` fails or is slower than the original code, so we changed their input layer for the
  compiled version (`make_compilable` in `models/_torch.py`). In float32 the
  10-day forecasts of both versions agree to 1e-5 of the spread of each field; in 16 bit they differ by rounding, about 1e-2, as much as
  16 and 32 bit differ in the original code.
- Median of several forecasts after warm-up, on the same GPU type for all models, with nothing else running on it.
- Precision as in each model's released inference code: 16 bit for Loocas, Sonny (model card), U-Cast (`run_inference_standalone.py`), ArchesWeather
  (`main_hydra ++mode=test`, which reproduces the paper; the demo notebook uses 32 bit), GraphCast (demo) and FuXi (ONNX file); 32 bit for Stormer
  (`inference.py`), Pangu-Weather (ONNX file) and GenCast (demo). Stormer was trained in 16 bit and would run faster in it.
  PyTorch models are timed as released and with `torch.compile`; JAX always compiles; ONNX Runtime
  optimises by itself.
- Inputs are random numbers with realistic size. This is only for speed: no skill may be computed from `timing.py`.
- Speed and skill must belong to the same version of a model. The official Stormer scores probably use the mean of 32 step sequences, not
  the 3 timed here (its file does not say).

## Add a model

Write `models/<name>.py` with `load(weights, device, compiled)`, see the top of `timing.py`, add its download to `fetch.sh`, pin its
packages in an existing or new folder in `envs/`, and add a line to the table.

## Licences of the weights

Nothing from other models is copied into this repository. Pangu-Weather: CC BY-NC-SA 4.0. FuXi: the sources contradict each other
(CC BY-NC-SA or CC BY), so treat it as non-commercial. GraphCast, GenCast: CC BY 4.0. Sonny: Apache 2.0. Stormer code: MIT. U-Cast code:
Apache 2.0. ArchesWeather code: BSD 3-Clause. Read the current terms at each source before use.
