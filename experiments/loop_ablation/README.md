# Loop study

**Question:** how should the number of loop passes K be chosen in training, how many are useful, and does sharing weights pay off?

**Result:** runs in progress.

The score covers 19 variables (no wind speeds, which follow from U and V).

Each run trains the base stage for two epochs with one choice changed: the rule for K (Poisson, uniform, fixed), the width of the network, or
no shared weights. It is then scored on 2019 with K = 1 to 8, 10 and 12. The best K is the smallest one from 2 to 10 whose score is at most 0.5% above the
lowest; this rule was fixed before any run was scored.

```bash
torchrun --standalone --nproc_per_node=4 experiments/loop_ablation/train.py --data-dir data/era5 --out-dir runs/loop/x1_poisson --size x1 --loops poisson
torchrun --standalone --nproc_per_node=4 experiments/loop_ablation/evaluate.py runs/loop/x1_poisson --data-dir data/era5
bash experiments/loop_ablation/run_all.sh data/era5 runs/loop 5.7     # all runs of two epochs in order of importance; the number is the hours left in the job
bash experiments/loop_ablation/run_all.sh data/era5 runs/loop_long 5.7 10 "x1:poisson:42 x1:4:42 x1:8:42 x2:poisson:42 x2:4:42 flat_same_size:4:42:flat x0.25:poisson:42 x0.25:4:42 x1:uniform:42"
                                                                      # the nine runs of ten epochs; repeat the command to continue
```

The same script tests a complete model with other numbers of passes, here the main model before and after its training at K = 4:

```bash
E="torchrun --standalone --nproc_per_node=4 experiments/loop_ablation/evaluate.py"
$E runs/loocas/base_refine.safetensors --out runs/loop/base_full --data-dir data/era5         # end of the stage `base_refine`
$E checkpoints/loocas-rollout.safetensors --out runs/loop/after_k4 --data-dir data/era5
```

**Result for the main model:** trained with random K, it works with any K from 3 to 10, and more than 4 passes gain at most 0.4%. After training
at K = 4 it is 7% better at K = 4, partly because that training included forecasts of several days, and works at no other K.
