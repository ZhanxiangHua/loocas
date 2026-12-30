"""The Transformer block of Loocas and the small layers around it.

Where the ideas come from:
  * adaLN conditioning, 2-D sine-cosine position embedding, final layer: Stormer (https://github.com/tung-nd/stormer),
    which took them from DiT (https://arxiv.org/abs/2212.09748). We use the formulas; the code is our own.
  * low-rank adaLN: PixArt-alpha (https://arxiv.org/abs/2310.00426).
  * shared weights plus LoRA per pass: Relaxed Recursive Transformers (https://arxiv.org/abs/2410.20672).
  * reusing keys and values of the first pass: MoLT / MoLA (https://arxiv.org/abs/2611.34923).
  * residual connection over all loops: LoopRes (https://arxiv.org/abs/2611.31094).
  * latitude-dependent scale and shift in the feed-forward layer: Astra (https://arxiv.org/abs/2610.35545).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

KeyValue = Tuple[torch.Tensor, torch.Tensor]


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN: scale and shift every token of (B, N, D) by vectors of shape (B, D)."""
    return x * (1 + scale[:, None]) + shift[:, None]


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Scale the last dimension to a root mean square of 1, without learned weights."""
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def init_weight(w: torch.Tensor, std: float = 0.02) -> None:
    """Truncated normal initialisation (cut at +-2, as in timm)."""
    nn.init.trunc_normal_(w, std=std, a=-2.0, b=2.0)


def sincos_2d(dim: int, height: int, width: int) -> np.ndarray:
    """Fixed position embedding (height * width, dim): sine and cosine of the column, then of the row, at dim / 4 frequencies."""
    row, column = np.divmod(np.arange(height * width), width)
    frequency = 10000.0 ** (-np.arange(dim // 4) / (dim // 4))
    x, y = np.outer(column, frequency), np.outer(row, frequency)
    return np.concatenate([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=1)


def depth_of_pass(r: int) -> float:
    """Loop pass r = 0, 1, 2, ... as a depth between 0 and 1. It does not depend on the total number of passes."""
    return 1.0 - math.exp(-float(r + 1) / 6.0)


def depth_weights(depth: float, centers: torch.Tensor) -> torch.Tensor:
    """Weights of the depth basis functions at `depth`: a softmax over the squared distance to their centres; sums to 1."""
    diff = float(depth) - centers
    return torch.softmax(-12.0 * (diff * diff), dim=0)


class ScalarEmbedder(nn.Module):
    """Turns a number (step length in days, or loop depth) into a conditioning vector."""

    def __init__(self, width: int, hidden: int, frequencies: int = 64) -> None:
        """`hidden`: width of the small network. `frequencies`: size of the sine-cosine features before it."""
        super().__init__()
        half = frequencies // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / max(half - 1, 1)), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(frequencies, hidden), nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """(B,) -> (B, width)."""
        angle = value.float().unsqueeze(-1) * self.freqs.unsqueeze(0) * (2.0 * math.pi)
        return self.mlp(torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1).to(dtype=self.mlp[0].weight.dtype))


class SphereRoPE(nn.Module):
    """Rotary position embedding on the sphere: whole waves around each latitude circle, so 0 and 360 degrees agree."""

    def __init__(self, height: int, width: int, head_dim: int) -> None:
        """Tabulate the angles; half of the feature pairs encode latitude, the other half longitude."""
        super().__init__()
        assert head_dim == 32, "the wave numbers below are chosen for 32 features per head"
        lat = np.deg2rad(-90.0 + (np.arange(height, dtype=np.float64) + 0.5) * (180.0 / height))
        lon = np.arange(width, dtype=np.float64) * (2.0 * math.pi / width)
        zonal = np.array([1, 2, 3, 4, 6, 8, 12, 16], dtype=np.float64)
        meridional = np.array([1, 2, 4, 6, 8, 12, 16, 24], dtype=np.float64)
        shape = (height, width, 8)
        theta_lat, theta_lon = (lat[:, None] * meridional)[:, None, :], (lon[:, None] * zonal)[None]
        theta = np.concatenate([np.broadcast_to(theta_lat, shape), np.broadcast_to(theta_lon, shape)], axis=-1)
        theta = theta.reshape(height * width, 16)
        # one table for the cosines, one for the sines
        for name, f in (("cos", np.cos), ("sin", np.sin)):
            table = np.concatenate([f(theta), f(theta)], axis=-1).astype(np.float32)
            self.register_buffer(name, torch.from_numpy(table).view(1, 1, height * width, head_dim), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate queries or keys (B, heads, N, 32)."""
        half = x.shape[-1] // 2
        turned = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * self.cos.to(dtype=x.dtype) + turned * self.sin.to(dtype=x.dtype)


class LowRankAdaLN(nn.Module):
    """Predicts shifts, scales and gates from the conditioning vector through a narrow layer. Starts at zero."""

    def __init__(self, width: int, rank: int, out: int) -> None:
        """`out`: number of predicted values, for example 6 * width for a block."""
        super().__init__()
        self.down, self.up = nn.Linear(width, rank, bias=False), nn.Linear(rank, out)

    def reset(self) -> None:
        """Zero output at the start, so every block begins as the identity."""
        init_weight(self.down.weight)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """(B, width) -> (B, out)."""
        return self.up(self.down(F.silu(c)))


class LoRA(nn.Module):
    """Low-rank change of a shared weight matrix: W + B^T A^T / sqrt(rank)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int) -> None:
        """`A` starts random and `B` at zero, so the change starts at zero."""
        super().__init__()
        self.scale = 1.0 / math.sqrt(float(rank))
        self.A, self.B = nn.Parameter(torch.empty(in_dim, rank)), nn.Parameter(torch.zeros(rank, out_dim))
        init_weight(self.A)

    def _merge(self, weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Add the low-rank product to `weight` in float32, also under mixed precision."""
        with torch.amp.autocast(weight.device.type, enabled=False):
            merged = weight.float() + torch.matmul(b.float().transpose(0, 1), a.float().transpose(0, 1)) * self.scale
        return merged.to(dtype=weight.dtype)

    def merged(self, weight: torch.Tensor) -> torch.Tensor:
        """The adapted weight matrix (out_dim, in_dim)."""
        return self._merge(weight, self.A, self.B)


class DepthLoRA(LoRA):
    """LoRA whose matrices change smoothly with loop depth: a weighted mean of a few bases, so any number of loops works."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, centers: torch.Tensor) -> None:
        """`centers`: depths of the basis functions."""
        nn.Module.__init__(self)
        self.scale = 1.0 / math.sqrt(float(rank))
        n = len(centers)
        self.A, self.B = nn.Parameter(torch.empty(n, in_dim, rank)), nn.Parameter(torch.zeros(n, rank, out_dim))
        self.register_buffer("centers", centers.clone(), persistent=False)
        init_weight(self.A)

    def merged(self, weight: torch.Tensor, depth: float) -> torch.Tensor:
        """The weight matrix for the loop pass at `depth`."""
        w = depth_weights(depth, self.centers).to(dtype=self.A.dtype)
        return self._merge(weight, torch.einsum("m,mir->ir", w, self.A), torch.einsum("m,mro->ro", w, self.B))


class BlockLoRA(nn.Module):
    """One LoRA for each of the four weight matrices of a block. Turns a core block into the prelude or the coda."""

    def __init__(self, width: int, ffn_width: int, rank: int) -> None:
        """The four matrices are those of `Block`."""
        super().__init__()
        self.qkv, self.attention_out = LoRA(width, 3 * width, rank), LoRA(width, width, rank)
        self.ffn_in, self.ffn_out = LoRA(width, 2 * ffn_width, rank), LoRA(ffn_width, width, rank)


class Block(nn.Module):
    """Attention over all tokens followed by a SwiGLU feed-forward layer. One set of weights has two uses:

    `loop_pass`  a pass of the loop: weights adapted to the loop depth, keys and values anchored to the first pass;
    `end_pass`   the prelude (before the loop) or the coda (after it), with a LoRA and modulation of its own.
    """

    def __init__(self, width: int, heads: int, ffn_width: int, height: int, modulation_rank: int, lora_rank: int, centers: torch.Tensor) -> None:
        """`height`: number of token rows, for the latitude-dependent scale. `centers`: depths of the LoRA bases."""
        super().__init__()
        self.heads, self.head_dim, self.ffn_width, self.height = heads, width // heads, ffn_width, height
        self.qkv, self.attention_out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6), nn.RMSNorm(self.head_dim, eps=1e-6)
        self.ffn_in, self.ffn_out = nn.Linear(width, 2 * ffn_width), nn.Linear(ffn_width, width)
        # scale and shift of the hidden features for every row of latitude
        self.latitude_scale = nn.Parameter(torch.zeros(1, height, 1, ffn_width))
        self.latitude_shift = nn.Parameter(torch.zeros(1, height, 1, ffn_width))
        self.modulation = LowRankAdaLN(width, modulation_rank, 6 * width)
        # used by `loop_pass` only: gates for every token, corrections for every pass, and the share of the first keys and values
        self.token_gate, self.condition_gate = nn.Linear(width, 2), nn.Linear(width, 2, bias=False)
        lora = lambda in_dim, out_dim: DepthLoRA(in_dim, out_dim, lora_rank, centers)
        self.lora_qkv, self.lora_attention_out = lora(width, 3 * width), lora(width, width)
        self.lora_ffn_in, self.lora_ffn_out = lora(width, 2 * ffn_width), lora(ffn_width, width)
        self.kv_anchor = nn.Parameter(torch.full((len(centers), 2), -2.2))   # sigmoid(-2.2) = 0.1: a weak anchor at first

    def reset(self) -> None:
        """Initial values of everything that is not a plain linear layer."""
        self.modulation.reset()
        for lora in (self.lora_qkv, self.lora_attention_out, self.lora_ffn_in, self.lora_ffn_out):      # start without any change per loop
            init_weight(lora.A)
            nn.init.zeros_(lora.B)

    def _attention(self, x: torch.Tensor, w_qkv: torch.Tensor, w_out: torch.Tensor, rope: SphereRoPE,
                   first: Optional[KeyValue], anchor: Optional[torch.Tensor]) -> Tuple[torch.Tensor, KeyValue]:
        """Attention with the given weight matrices. Returns the output and this pass's keys and values.

        `anchor` = (weight for keys, weight for values) mixes in the keys and values `first` of the first pass.
        """
        b, n, width = x.shape
        q, k, v = F.linear(x, w_qkv, self.qkv.bias).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = F.rms_norm(q, (self.head_dim,), self.q_norm.weight.to(dtype=q.dtype), 1e-6)
        k = F.rms_norm(k, (self.head_dim,), self.k_norm.weight.to(dtype=k.dtype), 1e-6)
        q, k = rope(q).to(dtype=v.dtype), rope(k).to(dtype=v.dtype)
        if first is not None:
            one = torch.ones((), device=v.device, dtype=v.dtype)
            wk, wv = anchor[0].to(dtype=v.dtype), anchor[1].to(dtype=v.dtype)
            k = ((one - wk) * k + wk * first[0].to(dtype=v.dtype)).to(dtype=v.dtype)
            v = ((one - wv) * v + wv * first[1].to(dtype=v.dtype)).to(dtype=v.dtype)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, width)
        return F.linear(out, w_out, self.attention_out.bias), (k, v)

    def _feed_forward(self, x: torch.Tensor, w_in: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
        """SwiGLU with a learned scale and shift for every latitude row."""
        b, n, _ = x.shape
        value, gate = F.linear(x, w_in, self.ffn_in.bias).chunk(2, dim=-1)
        h = (F.silu(gate) * value).view(b, self.height, -1, self.ffn_width)
        h = h * (1.0 + self.latitude_scale.to(dtype=h.dtype)) + self.latitude_shift.to(dtype=h.dtype)
        return F.linear(h.view(b, n, self.ffn_width), w_out, self.ffn_out.bias)

    def _run(self, x: torch.Tensor, modulation: torch.Tensor, weights: Tuple[torch.Tensor, ...], gates: Tuple, rope: SphereRoPE,
             first: Optional[KeyValue] = None, anchor: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, KeyValue]:
        """The block itself: normalise, modulate, transform, normalise, gate, add; first attention, then feed-forward.

        modulation  (B, 6 d) shift, scale and gate for each half, from the conditioning vector
        weights     the four weight matrices, already adapted to this pass
        gates       a factor for every token for each half, or 1
        """
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.chunk(6, dim=1)
        w_qkv, w_attention_out, w_ffn_in, w_ffn_out = weights
        width = x.shape[-1]
        # attention: every token reads the whole globe
        h, kv = self._attention(modulate(F.layer_norm(x, (width,), eps=1e-6), shift_a, scale_a), w_qkv, w_attention_out, rope, first, anchor)
        x = x + gates[0] * gate_a.unsqueeze(1) * rms_norm(h)
        # feed-forward: every token by itself
        h = self._feed_forward(modulate(F.layer_norm(x, (width,), eps=1e-6), shift_f, scale_f), w_ffn_in, w_ffn_out)
        return x + gates[1] * gate_f.unsqueeze(1) * rms_norm(h), kv

    def loop_pass(self, x: torch.Tensor, c: torch.Tensor, rope: SphereRoPE, depth: float, weights_at_depth: torch.Tensor,
                  first: Optional[KeyValue] = None) -> Tuple[torch.Tensor, KeyValue]:
        """One pass of the loop at `depth`. `first`: keys and values of the first pass (None during the first pass itself)."""
        modulation = self.modulation(c)
        gates = (2.0 * torch.sigmoid(self.token_gate(x) + self.condition_gate(c).unsqueeze(1))).chunk(2, dim=-1)    # between 0 and 2
        weights = (self.lora_qkv.merged(self.qkv.weight, depth), self.lora_attention_out.merged(self.attention_out.weight, depth),
                   self.lora_ffn_in.merged(self.ffn_in.weight, depth), self.lora_ffn_out.merged(self.ffn_out.weight, depth))
        anchor = None
        if first is not None:
            anchor = torch.sigmoid(torch.einsum("m,mc->c", weights_at_depth.to(dtype=self.kv_anchor.dtype), self.kv_anchor))
        x, kv = self._run(x, modulation, weights, gates, rope, first, anchor)
        return x, kv if first is None else first

    def end_pass(self, x: torch.Tensor, c: torch.Tensor, rope: SphereRoPE, lora: BlockLoRA, modulation: LowRankAdaLN) -> torch.Tensor:
        """Prelude or coda: the same shared weights with their own LoRA and modulation, and no token gates."""
        weights = (lora.qkv.merged(self.qkv.weight), lora.attention_out.merged(self.attention_out.weight),
                   lora.ffn_in.merged(self.ffn_in.weight), lora.ffn_out.merged(self.ffn_out.weight))
        return self._run(x, modulation(c), weights, (1.0, 1.0), rope)[0]


class ModulatedHead(nn.Module):
    """Stormer's final layer (scale, shift, linear) with low-rank modulation."""

    def __init__(self, width: int, out: int, rank: int) -> None:
        """`out`: output features per token."""
        super().__init__()
        self.linear, self.modulation = nn.Linear(width, out), LowRankAdaLN(width, rank, 2 * width)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """(B, N, width) -> (B, N, out)."""
        shift, scale = self.modulation(c).chunk(2, dim=1)
        return self.linear(modulate(x, shift, scale))


class LoopHighway(nn.Module):
    """Adds an attention-weighted mean of what every loop pass changed, so that early passes are not washed out (LoopRes)."""

    def __init__(self, width: int, centers: torch.Tensor, key_dim: int = 32) -> None:
        """`centers`: depths of the basis functions of the loop keys."""
        super().__init__()
        self.key_dim = key_dim
        self.query_proj, self.key_proj = nn.Linear(width, key_dim, bias=False), nn.Linear(width, key_dim, bias=False)
        self.loop_keys = nn.Parameter(torch.empty(len(centers), key_dim))
        self.gate = nn.Parameter(torch.full((1, 1, width), 0.1))
        self.register_buffer("centers", centers.clone(), persistent=False)
        init_weight(self.loop_keys)

    def forward(self, start: torch.Tensor, last: torch.Tensor, passes: List[torch.Tensor], depths: List[float]) -> torch.Tensor:
        """`start`: state before the loop; `passes`: state after each pass; `last`: state after the last one."""
        q = self.query_proj(last)
        changes, scores = [s - start for s in passes], []
        for change, depth in zip(changes, depths):       # one score per token for every pass
            w = depth_weights(depth, self.centers).to(dtype=self.loop_keys.dtype)
            key = self.key_proj(change) + torch.einsum("m,mk->k", w, self.loop_keys).view(1, 1, self.key_dim).to(dtype=q.dtype)
            scores.append((q * key).sum(dim=-1) / math.sqrt(float(self.key_dim)))
        weight = torch.softmax(torch.stack(scores, dim=0), dim=0)
        mean = (weight.unsqueeze(-1) * torch.stack(changes, dim=0)).sum(dim=0)
        return last + torch.tanh(self.gate).to(dtype=last.dtype) * mean
