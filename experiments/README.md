# Experiments

One folder per experiment, named after the question it answers.

| Folder | Content |
|:--|:--|
| [`other_eval/`](other_eval) | speed and skill of other published models, compared with Loocas |
| [`loop_ablation/`](loop_ablation) | how to choose the number of loop passes in training, by model size, and against networks without shared weights |
| [`heatwave/`](heatwave) | how early Loocas and IFS-ENS see the heatwaves of 2020 and 2021 |

Rules for a new experiment:

- Its `README.md` states the question, the command and the result.
- It uses the code in `loocas/` and does not copy it. Where possible, it is only a set of changes to `configs/loocas.yaml`.
- Choices are made on 2019, never on 2020.
- Large outputs go to `results/`, which is not part of the repository.
- Add a line to the table above.
