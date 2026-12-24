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
bash experiments/loop_ablation/night.sh data/era5 runs/loop 5.7     # all runs in order of importance; hours left as the last argument
```
