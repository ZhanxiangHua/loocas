# Ablation of the noise layer

The networks of this study are the first version of Loocas, with attention blocks only (`configs/attention_only.yaml`). They start from its deterministic
model, which is in the history of this repository; the file with the same name in `checkpoints/` is the new model and does not fit:

```bash
git show 4827b7e:checkpoints/loocas-rollout.safetensors > checkpoints/attention-only-rollout.safetensors
```

**Question:** which parts of the noise layer does the ensemble need?

**Result:** smooth noise on the sphere and the gate that reads the weather. Noise memory between steps and three spatial scales bring nothing,
so the released model does not have them. Change of the CRPS when a part is removed or replaced, 19 variables, 64 starts of 2019:

| Tested change | Reference | Days 1–5 | Days 6–10 |
|:--|:--|--:|--:|
| independent noise per cell (short test) | first design | +1.1% ± 0.2 | +1.5% ± 0.3 |
| no gate | released | +0.6% ± 0.1 | +0.7% ± 0.3 |
| no memory | first design | −0.1% ± 0.1 | +0.2% ± 0.2 |
| one scale instead of three | first design without memory | −0.3% ± 0.1 | −0.6% ± 0.2 |

These numbers come from the development version of the code. The scripts here are the same tests for the released code; they have been tested
with a few updates, but not run in full, so expect small differences. There is one training run per variant, and differences near 0.3% may be
chance.

```bash
D="--data-dir data/era5 --init checkpoints/attention-only-rollout.safetensors"
RUN="torchrun --standalone --nproc_per_node=4 experiments/noise_ablation"
for v in released no_gate three_scales three_scales+memory; do $RUN/train.py --variant $v $D --out-dir runs/noise/$v; done
for v in three_scales+memory three_scales+memory+per_cell; do $RUN/train.py --short --variant $v $D --out-dir runs/noise_short/$v; done
$RUN/evaluate.py runs/noise/released runs/noise/no_gate --data-dir data/era5                      # the reference comes first
$RUN/evaluate.py runs/noise/three_scales+memory runs/noise/three_scales --data-dir data/era5
$RUN/evaluate.py runs/noise/three_scales runs/noise/released --data-dir data/era5
$RUN/evaluate.py runs/noise_short/three_scales+memory runs/noise_short/three_scales+memory+per_cell --data-dir data/era5
```

`variants.py` defines the variants; names can be joined with `+`. A full run has 8,000 updates, `--short` 600.
