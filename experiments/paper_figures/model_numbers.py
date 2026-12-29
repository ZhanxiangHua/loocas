"""Numbers about a trained model that the paper quotes: parameters by part, and how much every pass changes the shared weights.

    python experiments/paper_figures/model_numbers.py checkpoints/loocas-ensemble.safetensors
"""
import sys

import torch

from loocas.model.checkpoint import load_model
from loocas.model.layers import depth_of_pass, depth_weights

PARTS = {"blocks A and B, shared weights": (), "corrections per pass": (), "input layers and embeddings": ("location", "location_embed", "stem", "patch_embed", "dynamics_embed", "thermo_embed", "token_norm", "step_embedder"),
         "corrections of entry and exit blocks": ("prelude", "coda_lora", "coda_modulation"), "decoder": ("coarse_head", "decoder"),
         "input added at every pass": ("dynamics_norm", "dynamics_inject", "dynamics_gate", "thermo_norm", "thermo_inject", "thermo_gate", "coda_thermo_gate"),
         "depth": ("depth",), "full-resolution state: blocks": ("grid_blocks",), "full-resolution state: exchange": ("grid_in", "grid_out", "up", "down"),
         "conditioning of the blocks": (), "noise layers": ("loop_noise", "grid_noise"), "mean of the passes": ("loop_highway",), "stencil": ("stencil",)}

model, _ = load_model(sys.argv[1], "cpu")
count = dict.fromkeys(PARTS, 0)
for name, p in model.named_parameters():
    if name.startswith("core_"):
        part = "corrections per pass" if ".lora_" in name else "conditioning of the blocks" if ".modulation" in name or "_gate" in name else "blocks A and B, shared weights"
    else:  # the longest matching beginning decides
        part = max(((len(s), k) for k, starts in PARTS.items() for s in starts if name.startswith(s)), default=(0, name))[1]
    count[part] = count.get(part, 0) + p.numel()
total = sum(count.values())
for part, n in sorted(count.items(), key=lambda x: -x[1]):
    print(f"{part:40s}{n:10,d} {100 * n / total:5.1f}%")
print("total", f"{total:,}")
with torch.no_grad():
    for r in range(model.config.loops):  # passes
        depth = depth_of_pass(r)
        w = depth_weights(depth, model.depth_centers)
        print("pass", r + 1)
        for name, block in (("A", model.core_a), ("B", model.core_b)):
            changes = {}
            for layer in ("qkv", "attention_out", "ffn_in", "ffn_out"):  # size of the correction relative to the shared matrix (Frobenius norm)
                shared = getattr(block, layer).weight
                changes[layer] = round(float((getattr(block, "lora_" + layer).merged(shared, depth) - shared).norm() / shared.norm()), 3)
            print("  block", name, changes, "share of keys and values from pass 1:", torch.sigmoid(w.to(block.kv_anchor) @ block.kv_anchor).numpy().round(3))
    for i, block in enumerate(model.grid_blocks if model.config.grid_state_channels else ()):  # how alike the 7x7 filters of different passes are
        k = torch.nn.functional.normalize(block.kernels.flatten(2), dim=-1)
        print(f"ConvNeXt block {i + 1}: mean cosine between the filters of two passes", torch.einsum("rck,sck->rs", k, k).div(k.shape[1]).numpy().round(2).tolist())
