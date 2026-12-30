"""Numbers about a trained model that the paper quotes: parameters by part, how much every pass changes the shared weights, and how far
the noise fields reach. Needs a CPU only.

    python experiments/paper_figures/model_numbers.py checkpoints/loocas-ensemble.safetensors
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from loocas.config import GRID_LAT
from loocas.model.checkpoint import load_model
from loocas.model.layers import depth_of_pass, depth_weights
from loocas.model.network import Loocas
from loocas.model.noise import matern_spectrum

# part of the table: how the names of its parameters begin. The parts with () belong to the blocks, see `part_of`.
PARTS = {"blocks A and B, shared weights": (), "corrections per pass": (), "input layers and embeddings": (
             "location", "location_embed", "stem", "patch_embed", "dynamics_embed", "thermo_embed", "token_norm", "step_embedder"),
         "corrections of entry and exit blocks": ("prelude", "coda_lora", "coda_modulation"), "decoder": ("coarse_head", "decoder"),
         "input added at every pass": ("dynamics_norm", "dynamics_inject", "dynamics_gate", "thermo_norm", "thermo_inject", "thermo_gate", "coda_thermo_gate"),
         "depth": ("depth",), "full-resolution state: blocks": ("grid_blocks",), "full-resolution state: exchange": ("grid_in", "grid_out", "up", "down"),
         "conditioning of the blocks": (), "noise layers": ("loop_noise", "grid_noise"), "mean of the passes": ("loop_highway",), "stencil": ("stencil",)}


def part_of(name: str) -> str:
    """The part of the table that a parameter belongs to."""
    if name.startswith("core_"):
        if ".lora_" in name:
            return "corrections per pass"
        return "conditioning of the blocks" if ".modulation" in name or "_gate" in name else "blocks A and B, shared weights"
    # the longest matching beginning decides
    return max(((len(s), part) for part, starts in PARTS.items() for s in starts if name.startswith(s)), default=(0, name))[1]


def parameters(model: Loocas) -> None:
    """Print the number of parameters of every part."""
    count = dict.fromkeys(PARTS, 0)
    for name, p in model.named_parameters():
        count[part_of(name)] = count.get(part_of(name), 0) + p.numel()
    total = sum(count.values())
    for part, n in sorted(count.items(), key=lambda x: -x[1]):  # largest first
        print(f"{part:40s}{n:10,d} {100 * n / total:5.1f}%")
    print("total", f"{total:,}")


def changes_per_pass(model: Loocas) -> None:
    """Print the size of the corrections relative to the shared matrices, and how alike the 7x7 filters of different passes are."""
    for r in range(model.config.loops):  # passes
        depth = depth_of_pass(r)
        w = depth_weights(depth, model.depth_centers)
        print("pass", r + 1)
        for name, block in (("A", model.core_a), ("B", model.core_b)):
            changes = {}
            for layer in ("qkv", "attention_out", "ffn_in", "ffn_out"):  # Frobenius norm of the correction over that of the matrix
                shared = getattr(block, layer).weight
                changes[layer] = round(float((getattr(block, "lora_" + layer).merged(shared, depth) - shared).norm() / shared.norm()), 3)
            print("  block", name, changes, "share of keys and values from pass 1:", torch.sigmoid(w.to(block.kv_anchor) @ block.kv_anchor).numpy().round(3))
    for i, block in enumerate(model.grid_blocks if model.config.grid_state_channels else ()):  # the two ConvNeXt blocks
        k = torch.nn.functional.normalize(block.kernels.flatten(2), dim=-1)
        alike = torch.einsum("rck,sck->rs", k, k).div(k.shape[1]).numpy().round(2).tolist()
        print(f"ConvNeXt block {i + 1}: mean cosine between the filters of two passes", alike)


def noise_distances(tau: float, alpha: float, degrees: int) -> dict:
    """Distances in km at which the correlation of a noise field has fallen to 0.5 and to 0.2."""
    distance = np.arange(0.0, 6000.0, 5.0)
    power = matern_spectrum(tau, alpha, degrees) ** 2 * (2 * np.arange(degrees) + 1) / (4 * np.pi)
    correlation = np.polynomial.legendre.legval(np.cos(distance / 6371.0), power)
    return {level: float(distance[np.argmax(correlation < level)]) for level in (0.5, 0.2)}


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    model, _ = load_model(p.parse_args().checkpoint, "cpu")
    with torch.no_grad():
        parameters(model)
        changes_per_pass(model)
    # the scale of the loop noise, and the two others of the first design (experiments/noise_ablation/variants.py)
    for title, spectrum in (("loop noise", model.config.loop_noise_spectrum), ("first design, large", (6.0, 2.5)), ("first design, small", (40.0, 1.5))):
        print(f"{title}: correlation falls to 0.5 and 0.2 at", noise_distances(*spectrum, GRID_LAT // model.config.patch), "km")


if __name__ == "__main__":
    main()
