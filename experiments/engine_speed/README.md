# Speed of the turbo engine

**Question:** how much faster is the turbo engine than the plain PyTorch model on this GPU, and does it give the same forecast?

**Result:** seconds with noise, without loading and the first call:

| GPU | 1 member, 60 steps of 12 h: PyTorch | turbo | 50 members, 14 days: PyTorch | turbo | Z500 difference after 4 days: PyTorch | turbo |
|:--|--:|--:|--:|--:|--:|--:|
| H100 (80 GB) | 2.44 | 0.68 | 27.1 | 8.3 | 23.8 | 15.3 |
| A100 (40 GB) | 4.05 | 1.28 | 47.9 | 15.1 | 27.7 | 15.9 |
| L40 (48 GB) | 3.41 | 1.51 | 71.2 | 24.3 | 24.2 | 16.0 |
| V100 (32 GB) | 43.1 | 4.5 | out of memory | 58.5 | 22.8 | 1.9 |

The difference is the RMSE (m²/s²) against the plain model in 32 bit with the same noise. The V100 has no hardware for bfloat16 and PyTorch
emulates it, so its 43.1 s are not a fair baseline. The L40 row is the mean of two cards measured with `--cool 65`: without pauses, a badly cooled L40 fell
from 2,300 to 240 MHz and took twice as long.

```bash
python experiments/engine_speed/run.py checkpoints/loocas-ensemble.safetensors data/era5 --out experiments/engine_speed/results/a100.json
```

`kernels.py` times single operations against PyTorch: attention, and the two parts of a ConvNeXt block. The attention times in the paper are from the
development version of the engine.

```bash
python experiments/engine_speed/kernels.py --members 25 --out experiments/engine_speed/results/a100_kernels.json      # V100: --members 17
```

That both engines have the same scores was tested with `loocas evaluate --every 4 --members 50`, once with `--engine turbo` and once without.

The memory that `run.py` prints is higher than the 5.8 GB of one forecast, because it keeps the recorded graphs of several batch sizes.
