# Convolutions in the loop

**Question:** do ConvNeXt blocks in the loop make a network of the same size (below 10 million parameters) more accurate?

**Result:** yes. The best variant, `AC`, is 5.8% better than attention alone and has become Loocas. Mean of two seeds; score on 2019, lower is better:

| Variant | Change | Parameters | GMAC per step | After epoch 1 | After epoch 2 | Final score | |
|:--|:--|--:|--:|--:|--:|--:|--:|
| `loocas`, two seeds | the first version, attention blocks only | 9,928,019 | 816 | 1.425 | 1.229 | 1.215 | |
| `B` | core block B: two ConvNeXt blocks on the tokens, three times per pass, instead of attention | 9,295,945 | 742 | 1.354 | 1.188 | 1.184 | -2.6% |
| `AC`, two seeds | a second loop state at full resolution with two ConvNeXt blocks, three times per pass; smaller LoRA and embedders | 9,919,507 | 1078 | 1.320 | 1.151 | 1.144 | -5.8% |
| `ABC` | both | 9,835,273 | 1005 | 1.329 | 1.162 | 1.156 | -4.9% |

The gains do not add up: `B` helps on its own, but not on top of the full-resolution state. Per epoch, `AC` learns as much as the attention-only
network with 20.1 million parameters (1.138, [`loop_ablation/`](../loop_ablation)). An update takes 0.56 s on 4 A100 with compiled blocks.

Every run has two epochs with K = 4 and is scored on 2019 like the runs of [`loop_ablation/`](../loop_ablation). The scores after each epoch come from the
validation during training. Rule fixed before the runs: a variant counts as better if its final score is 1.197 or lower (1.5%); two seeds of the
reference differ by 0.7%. `AC` got its second seed (43) after the choice: 1.145 against 1.143 for the first. `B` and `ABC` have one seed each.

```bash
python experiments/convnext_loop/cost.py          # parameters and GMAC of all variants, CPU only
torchrun --standalone --nproc_per_node=4 experiments/convnext_loop/train.py --variant AC --data-dir data/era5 --out-dir runs/convnext/AC --compile
torchrun --standalone --nproc_per_node=4 experiments/convnext_loop/evaluate.py runs/convnext/AC --data-dir data/era5 --loops 4
```

Two checks behind the training recipe in `configs/loocas.yaml`:

- `precision_check.py`: in bfloat16, the gradient of a trained network has an error that does not average out over batches (108% of the gradient over 64
  starts). With float32 everywhere except in attention and convolution blocks it is 33%, for 9% more time. Forecasts in bfloat16 lose less than 0.15%.
- `compare_days.py`: error and small-scale detail to day 10 for several checkpoints of the stage `rollout`. This is how update 4,104 was chosen.
