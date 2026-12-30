"""Parameters and computation of the variants, the first columns of the table in README.md. Needs a CPU only.

    python experiments/convnext_loop/cost.py

GMAC: billions of multiplications with an addition in one deterministic forecast step. PyTorch counts matrix products, convolutions and
attention; one GMAC is two of its FLOPs. The noise layers are not counted, because the variants are compared without them.
"""
from __future__ import annotations

import argparse

import torch
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

from network import VARIANTS, build


def attention_flops(q_shape, k_shape, v_shape, *_, **__) -> int:
    """PyTorch's own count for attention, which it does not apply to the CPU version."""
    return sdpa_flop_count(q_shape, k_shape, v_shape)


ATTENTION = {torch.ops.aten._scaled_dot_product_flash_attention_for_cpu: attention_flops}


def main() -> None:
    """Command line, see the top of this file."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    state = torch.zeros(1, 69, 128, 256)
    step_hours, time = torch.full((1,), 24.0), torch.full((1,), 438288.0, dtype=torch.float64)
    for variant in VARIANTS:  # one forecast step of each, on the CPU
        model = build(variant).eval().requires_grad_(False)
        noise = {id(p) for p in model.noise_parameters()}
        size = sum(p.numel() for p in model.parameters() if id(p) not in noise)
        with torch.no_grad(), FlopCounterMode(display=False, custom_mapping=ATTENTION) as counter:
            model(state, state, step_hours, time)
        print(f"{variant:8s}{size:12,d} parameters without noise {sum(p.numel() for p in model.parameters()):12,d} with noise "
              f"{counter.get_total_flops() / 2e9:8.0f} GMAC", flush=True)


if __name__ == "__main__":
    main()
