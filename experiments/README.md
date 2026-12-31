# Experiments

One folder per experiment, named after the question it answers.

| Folder | Content |
|:--|:--|
| [`other_eval/`](other_eval) | speed and skill of other published models, compared with Loocas |
| [`loop_ablation/`](loop_ablation) | how to choose the number of loop passes in training, by model size, and against networks without shared weights |
| [`convnext_loop/`](convnext_loop) | whether convolution blocks in the loop help a network of the same size; the best variant has become Loocas |
| [`engine_speed/`](engine_speed) | speed, memory and accuracy of the turbo engine on the GPU of this machine |
| [`noise_ablation/`](noise_ablation) | which parts of the noise layer the ensemble needs |
| [`cyclones/`](cyclones) | tracks of the Atlantic hurricanes of 2020, compared with IFS-ENS |
| [`heatwave/`](heatwave) | how early Loocas and IFS-ENS see the 17 heatwaves of 2020 to 2022 |

[`paper_figures/`](paper_figures) draws the figures of the paper from the results of these experiments.

Quick test of all scripts, without a GPU or data: `python -m unittest tests.test_experiments`

Rules for a new experiment:

- Its `README.md` states the question, the command and the result.
- It uses the code in `loocas/` and does not copy it. Where possible, it is only a set of changes to `configs/loocas.yaml`.
- Choices are made on 2019, never on 2020.
- Outputs go to `runs/` or `experiments/<name>/results/`, which are not part of the repository. No script contains a path of one machine.
- Add a line to the table above.
