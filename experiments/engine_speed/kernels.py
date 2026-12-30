"""Time of single operations of the turbo engine and of PyTorch on the GPU of this machine: attention, and the two parts of a ConvNeXt block.

    python experiments/engine_speed/kernels.py --members 25 --out experiments/engine_speed/results/a100_kernels.json

Milliseconds per call and member, the median of many calls on random numbers with the sizes of Loocas. On a V100, use --members 17: the
attention of the engine is compared in float16 there, and the two convolution kernels are left out, because the engine computes the
channel mixing with PyTorch on this GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from loocas.config import GRID_LAT, GRID_LON, ModelConfig
from loocas.inference.turbo import kernels as K
from loocas.inference.turbo.attention import attention, pick_backend
from loocas.model.sphere import sphere_pad


def milliseconds(f: Callable, members: int, calls: int) -> float:
    """Median time of `f` per member. The first calls compile and are not counted."""
    times = []
    for i in range(calls + 5):  # one call per round
        torch.cuda.synchronize()
        begin = time.perf_counter()
        f()
        torch.cuda.synchronize()
        if i >= 5:
            times.append(1000 * (time.perf_counter() - begin))
    return round(float(torch.tensor(times).median()) / members, 3)


def main() -> None:
    """Command line, see the top of this file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--members", type=int, default=25)
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    c, b = ModelConfig(), a.members
    tokens, width = GRID_LAT * GRID_LON // c.patch ** 2, c.width // c.heads
    volta = torch.cuda.get_device_capability()[0] == 7
    dtype = torch.float16 if volta else torch.bfloat16
    normal = lambda *shape, dtype=dtype: torch.randn(*shape, device="cuda", dtype=torch.float32).to(dtype)

    # attention: queries and keys are RMS-normalised, and the queries of the engine contain the factor of the softmax
    q, k, v = (F.rms_norm(normal(b, c.heads, tokens, width, dtype=torch.float32), (width,)).to(dtype) for _ in range(3))
    q_engine, backend = q * (math.log2(math.e) / math.sqrt(width)), pick_backend(dtype)
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "members": b,
              "attention": {"pytorch": milliseconds(lambda: F.scaled_dot_product_attention(q, k, v), b, a.calls),
                            "engine": milliseconds(lambda: attention(q_engine, k, v, backend), b, a.calls)}}
    if not volta:
        # one ConvNeXt block: 7x7 filters with LayerNorm, then the mixing of the channels
        channels, hidden = c.grid_state_channels, 4 * c.grid_state_channels
        x, filters = normal(b, GRID_LAT, GRID_LON, channels), normal(49, channels, dtype=torch.float32) / 7
        w1, w2 = normal(channels, hidden) / hidden ** 0.5, normal(channels, hidden) / hidden ** 0.5
        b1, b2, full = normal(hidden, dtype=torch.float32), normal(channels, dtype=torch.float32), x.float()
        images, kernel = x.permute(0, 3, 1, 2).contiguous(), filters.T.reshape(channels, 1, 7, 7).to(dtype)

        def filters_in_pytorch():
            """As in loocas.model.grid_state.ConvBlock."""
            return F.layer_norm(F.conv2d(sphere_pad(images, 3), kernel, groups=channels).permute(0, 2, 3, 1), (channels,))

        @torch.compile
        def mixing_in_pytorch():
            """Both linear layers and the sum, in compiled form."""
            return full + F.linear(F.gelu(F.linear(x, w1.T, b1.to(dtype))), w2, b2.to(dtype)).float()

        result["filters_and_norm"] = {"pytorch": milliseconds(filters_in_pytorch, b, a.calls),
                                      "engine": milliseconds(lambda: K.filter_norm(x, filters, dtype), b, a.calls)}
        result["channel_mixing"] = {"pytorch": milliseconds(mixing_in_pytorch, b, a.calls),
                                    "engine": milliseconds(lambda: K.mix_channels(full, x, w1, b1, w2, b2), b, a.calls)}
    print(json.dumps(result, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
