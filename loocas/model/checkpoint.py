"""Saves and loads models. One .safetensors file holds the weights, the static fields, the normalisation and the model size."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from loocas.config import ModelConfig
from loocas.data.stats import Normalizer
from loocas.model.network import Loocas


def save_model(path: Path | str, model: Loocas, norm: Normalizer, info: Optional[Dict[str, str]] = None) -> None:
    """Write the model. `info`: free text stored next to the weights, for example the training stage."""
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    tensors.update({f"stats.{k}": v.contiguous() for k, v in norm.tensors().items()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f"{path}.tmp")
    save_file(tensors, str(temporary), metadata={"config": json.dumps(asdict(model.config)), **(info or {})})
    temporary.replace(path)                               # never leave a half-written file under the final name


def load_model(path: Path | str, device: torch.device | str = "cpu") -> Tuple[Loocas, Normalizer]:
    """Read a model written by `save_model`. Returns the network in evaluation mode and its normalisation."""
    with safe_open(str(path), framework="pt") as f:
        config = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(f.metadata()["config"]).items()}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    norm = Normalizer({k.removeprefix("stats."): v for k, v in tensors.items() if k.startswith("stats.")})
    model = Loocas(ModelConfig(**config))
    model.load_state_dict({k: v for k, v in tensors.items() if not k.startswith("stats.")})
    model.set_normalization(norm.arrays["state_mean"], norm.arrays["state_std"])
    return model.to(device).eval(), norm.to(device)
