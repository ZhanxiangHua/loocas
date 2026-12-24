# Loop study

**Question:** how should the number of loop passes K be chosen in training, how many are useful, and does sharing weights pay off?

**Result after two epochs** (19 runs, mostly one per setting; two runs that differ only in the seed are up to 0.7% apart; the runs of ten epochs are in progress):

- Training at a fixed K = 4 is 3 to 5% better than drawing K at random, but such a model works at no other K.
- With random K, the best K is 4 or 5 at every size (2.7M to 20M), and more passes than 4 gain at most 0.7%. A model trained at K = 8 is 0.9% better
  than one trained at K = 4 and needs 1.8 times the block calls.
- At equal size (about 9.8M) and equal block calls, sharing weights is 2% better than ten separate blocks. Ten separate blocks of full width (27.9M) are
  7% better than the looped model of 9.9M.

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
