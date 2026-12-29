"""Scores a run of train.py on 2019 with the evaluation of experiments/loop_ablation, so that the numbers can be compared.

    torchrun --standalone --nproc_per_node=4 experiments/convnext_loop/evaluate.py runs/convnext/ABC --data-dir data/era5 --loops 4
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from loocas.data.stats import Normalizer
from network import build

LOOP_STUDY = Path(__file__).resolve().parents[1] / "loop_ablation"


def load(run: Path, device: torch.device):
    """The final model of a run folder. The third value says that it works only with the K it was trained with."""
    about = json.loads((run / "run.json").read_text())
    with safe_open(str(run / "base.safetensors"), framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    norm = Normalizer({k.removeprefix("stats."): v for k, v in tensors.items() if k.startswith("stats.")})
    model = build(about["variant"])
    model.load_state_dict({k: v for k, v in tensors.items() if not k.startswith("stats.")})
    model.set_normalization(norm.arrays["state_mean"], norm.arrays["state_std"])
    return model.to(device).eval(), norm.to(device), True


def main() -> None:
    """The evaluation of the loop study with the networks of this folder."""
    sys.modules.pop("train", None)
    sys.path.insert(0, str(LOOP_STUDY))                  # it imports its own train.py
    spec = importlib.util.spec_from_file_location("loop_evaluate", LOOP_STUDY / "evaluate.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    study.load = load
    study.main()


if __name__ == "__main__":
    main()
