"""Attention kernels for the turbo engine, one per GPU generation.

Queries and keys are RMS-normalised, so their products have a known limit (`check_scores`). exp() then cannot overflow, and the kernels
skip the running maximum that general attention kernels need. The factor log2(e) / sqrt(32) is already part of the rotated queries, so
exp(q k / sqrt(32)) becomes exp2(q k). Tiled attention is the idea of FlashAttention (https://arxiv.org/abs/2205.14135). The code is our own.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from loocas.inference.turbo.volta import volta_attention


def check_scores(q_scale: torch.Tensor, k_scale: torch.Tensor, keys: int) -> None:
    """Raise an error if the largest possible attention score could overflow exp() in float32."""
    bound = float(q_scale.abs().max() * k_scale.abs().max()) * math.sqrt(q_scale.numel()) + math.log(keys)
    if bound > 80.0:
        raise ValueError(f"attention scores can reach {bound:.1f}; use engine='standard' for this checkpoint")


@triton.jit
def _two_tiles_kernel(
    Q, K, V, O,
    so_b, so_n, so_h,
    N, H: tl.constexpr, D: tl.constexpr,
    BM_HALF: tl.constexpr, BN: tl.constexpr,
):
    """Two groups of BM_HALF queries share every tile of BN keys and values (fastest on A100 and H100)."""
    m0 = tl.program_id(0) * (2 * BM_HALF)
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    base = bh.to(tl.int64) * N * D

    offs_d = tl.arange(0, D)[None, :]
    om0 = (m0 + tl.arange(0, BM_HALF))[:, None] * D + offs_d
    om1 = (m0 + BM_HALF + tl.arange(0, BM_HALF))[:, None] * D + offs_d
    offs_n = tl.arange(0, BN)[:, None] * D + offs_d

    q0 = tl.load(Q + base + om0)
    q1 = tl.load(Q + base + om1)

    acc0 = tl.zeros([BM_HALF, D], dtype=tl.float32)
    acc1 = tl.zeros([BM_HALF, D], dtype=tl.float32)
    tot0 = tl.zeros([BM_HALF], dtype=tl.float32)
    tot1 = tl.zeros([BM_HALF], dtype=tl.float32)

    # all keys and values, one tile after the other
    for n0 in range(0, N, BN):
        k = tl.load(K + base + n0 * D + offs_n)
        kt = tl.trans(k)
        s0 = tl.dot(q0, kt)
        v = tl.load(V + base + n0 * D + offs_n)
        p0 = tl.math.exp2(s0)
        s1 = tl.dot(q1, kt)   # the Tensor Cores work on s1 while other units compute p0
        tot0 += tl.sum(p0, 1)
        acc0 = tl.dot(p0.to(v.dtype), v, acc0)
        p1 = tl.math.exp2(s1)
        tot1 += tl.sum(p1, 1)
        acc1 = tl.dot(p1.to(v.dtype), v, acc1)

    o_base = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h
    od = tl.arange(0, D)[None, :]
    r0 = (m0 + tl.arange(0, BM_HALF))[:, None].to(tl.int64) * so_n + od
    r1 = (m0 + BM_HALF + tl.arange(0, BM_HALF))[:, None].to(tl.int64) * so_n + od
    tl.store(O + o_base + r0, (acc0 / tot0[:, None]).to(O.dtype.element_ty))
    tl.store(O + o_base + r1, (acc1 / tot1[:, None]).to(O.dtype.element_ty))


@triton.jit
def _one_tile_kernel(
    Q, K, V, O,
    so_b, so_n, so_h,
    N, H: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """One group of BM queries, tiles read through block pointers (fastest on L40 for larger batches)."""
    m0 = tl.program_id(0) * BM
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    base = bh.to(tl.int64) * N * D

    q_blk = tl.make_block_ptr(
        base=Q + base, shape=(N, D), strides=(D, 1),
        offsets=(m0, 0), block_shape=(BM, D), order=(1, 0),
    )
    k_blk = tl.make_block_ptr(
        base=K + base, shape=(D, N), strides=(1, D),
        offsets=(0, 0), block_shape=(D, BN), order=(0, 1),
    )
    v_blk = tl.make_block_ptr(
        base=V + base, shape=(N, D), strides=(D, 1),
        offsets=(0, 0), block_shape=(BN, D), order=(1, 0),
    )

    q = tl.load(q_blk)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    tot = tl.zeros([BM], dtype=tl.float32)

    # all keys and values, one tile after the other
    for _ in range(0, N, BN):
        k = tl.load(k_blk)
        s = tl.dot(q, k)
        p = tl.math.exp2(s)
        tot += tl.sum(p, 1)
        v = tl.load(v_blk)
        acc = tl.dot(p.to(v.dtype), v, acc)
        k_blk = tl.advance(k_blk, (0, BN))
        v_blk = tl.advance(v_blk, (BN, 0))

    o_base = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    o_ptrs = O + o_base + offs_m[:, None].to(tl.int64) * so_n + offs_d[None, :]
    tl.store(o_ptrs, (acc / tot[:, None]).to(O.dtype.element_ty))


@triton.jit
def _pipelined_kernel(
    Q, K, V, O,
    so_b, so_n, so_h,
    N, H: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """One group of BM queries; the next keys are loaded while the current weights are computed (fastest on L40 for small batches)."""
    m0 = tl.program_id(0) * BM
    bh = tl.program_id(1)
    b = bh // H
    h = bh - b * H
    base = bh.to(tl.int64) * N * D

    offs_m = (m0 + tl.arange(0, BM))[:, None] * D + tl.arange(0, D)[None, :]
    offs_n = tl.arange(0, BN)[:, None] * D + tl.arange(0, D)[None, :]
    q = tl.load(Q + base + offs_m)

    acc = tl.zeros([BM, D], dtype=tl.float32)
    tot = tl.zeros([BM], dtype=tl.float32)

    k = tl.load(K + base + offs_n)
    s = tl.dot(q, tl.trans(k))
    # all keys and values, one tile after the other
    for n0 in range(BN, N, BN):
        p = tl.math.exp2(s)
        tot += tl.sum(p, 1)
        v = tl.load(V + base + (n0 - BN) * D + offs_n)
        k_next = tl.load(K + base + n0 * D + offs_n)
        acc = tl.dot(p.to(v.dtype), v, acc)
        s = tl.dot(q, tl.trans(k_next))

    p = tl.math.exp2(s)
    tot += tl.sum(p, 1)
    v = tl.load(V + base + (N - BN) * D + offs_n)
    acc = tl.dot(p.to(v.dtype), v, acc)

    o_base = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h
    om = m0 + tl.arange(0, BM)
    od = tl.arange(0, D)
    tl.store(O + o_base + om[:, None].to(tl.int64) * so_n + od[None, :], (acc / tot[:, None]).to(O.dtype.element_ty))


@torch.library.custom_op("loocas::attention", mutates_args=())
def triton_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """softmax(q k^T) v with the kernel that was fastest on this GPU. (B, heads, N, 32) -> (B, N, heads, 32)."""
    b, h, n, d = q.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
    arguments = (q, k, v, out, out.stride(0), out.stride(1), out.stride(2), n)
    generation = torch.cuda.get_device_capability(q.device)
    if generation == (8, 9) and q.dtype != torch.float32:                                    # L40, RTX 40
        if b >= 4:
            _one_tile_kernel[(n // 256, b * h)](*arguments, H=h, D=d, BM=256, BN=64, num_warps=4, num_stages=3)
        else:
            _pipelined_kernel[(n // 64, b * h)](*arguments, H=h, D=d, BM=64, BN=64, num_warps=4, num_stages=4)
    else:
        keys = 128 if generation == (8, 0) and q.dtype != torch.float32 else 64              # A100; H100 and newer
        _two_tiles_kernel[(n // 128, b * h)](*arguments, H=h, D=d, BM_HALF=64, BN=keys, num_warps=4, num_stages=3)
    return out


@triton_attention.register_fake
def _fake_triton_attention(q, k, v):
    """Shapes and types only, for torch.compile."""
    b, h, n, d = q.shape
    return torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)


def pick_backend(dtype: torch.dtype) -> str:
    """"triton" on A100 and newer, "volta" on V100, "torch" (PyTorch's own attention) for everything else and for exact float32."""
    generation = torch.cuda.get_device_capability()[0]
    if dtype == torch.bfloat16 and generation >= 8:
        return "triton"
    return "volta" if dtype == torch.float16 and generation == 7 else "torch"


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, backend: str) -> torch.Tensor:
    """softmax(q k^T log 2) v for queries that hold the factor above. (B, heads, N, 32) -> (B, N, heads, 32)."""
    if backend == "triton":
        return triton_attention(q, k, v)
    if backend == "volta":
        return volta_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v, scale=math.log(2.0)).transpose(1, 2).contiguous()
