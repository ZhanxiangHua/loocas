# Experiments

One folder per experiment, named after the question it answers. Only `other_eval/` exists so far.

| Folder | Content |
|:--|:--|
| [`other_eval/`](other_eval) | speed and skill of other published models, compared with Loocas |

Rules for a new experiment:

- Its `README.md` states the question, the command and the result.
- It uses the code in `loocas/` and does not copy it. Where possible, it is only a set of changes to `configs/loocas.yaml`.
- Choices are made on 2019, never on 2020.
- Large outputs go to `results/`, which is not part of the repository.
- Add a line to the table above.
