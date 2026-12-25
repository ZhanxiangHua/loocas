# Speed of the turbo engine

**Question:** how much faster is the turbo engine than the plain PyTorch model on this GPU, and does it give the same forecast?

**Result:** seconds with noise, without loading and the first call:

| GPU | 1 member, 60 steps of 12 h: PyTorch | turbo | 50 members, 14 days: PyTorch | turbo | Z500 difference after 4 days: PyTorch | turbo |
|:--|--:|--:|--:|--:|--:|--:|
| H100 (80 GB) | 1.36 | 0.38 | 13.2 | 4.5 | 26.1 | 12.0 |
| A100 (40 GB) | 2.50 | 0.75 | 23.3 | 9.0 | 22.3 | 13.0 |
| L40 (48 GB) | 1.65 | 0.99 | 32.1 | 14.7 | 23.9 | 14.5 |
| V100 (32 GB) | 37.4 | 2.9 | out of memory | 38.2 | 21.8 | 1.4 |

The difference is the RMSE (m²/s²) against the plain model in 32 bit with the same noise. The V100 has no hardware for bfloat16 and PyTorch
emulates it, so its 37.4 s are not a fair baseline: with float16, a development version of the plain model took 6.4 s.

```bash
python experiments/engine_speed/run.py checkpoints/loocas-ensemble.safetensors data/era5 --out experiments/engine_speed/results/a100.json
```

The memory that the script prints is higher than the 5.8 GB of one forecast, because it keeps the recorded graphs of several batch sizes.
