"""Joined GPU kernels for the turbo engine, written in Triton (https://github.com/triton-lang/triton).

The plain model runs many small operations one after the other, and each one reads and writes the whole state. Every function here
does several of them in one pass over the data. The results are the same up to rounding. All code in this file is our own.

Names: a function `f` launches the kernel `_f_kernel`; `_fake_f` tells torch.compile the shapes of its results. In the kernels,
capital letters are pointers and compile-time constants, `row` is a token (over all members), and D = 448 is the model width.
Images are stored with the channels last. Some matrices are padded with zeros to sizes that are fast on the GPU.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gelu(x):
    """Exact GELU."""
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865475))


@triton.jit
def _tanh_exact(x):
    """tanh from one exponential, without overflow."""
    ax = tl.abs(x)
    e = tl.math.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


# ---- Loop entry: state + gates * inputs, then LayerNorm and the token gate ----
@triton.jit
def _inject_norm_gate_kernel(
    Z, INJ, TH, G_DYN, G_TH, TG_W, TG_B,
    OUT_H, OUT_LN, OUT_G,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """One thread block per token. Writes x = Z + G_DYN * INJ + G_TH * TH, LayerNorm(x) and 2 * sigmoid(TG_W x + TG_B)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    z = tl.load(Z + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    inj = tl.load(INJ + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    th = tl.load(TH + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    gd = tl.load(G_DYN + offs, mask=mask, other=0.0).to(tl.float32)
    gt = tl.load(G_TH + offs, mask=mask, other=0.0).to(tl.float32)

    x = z + gd * inj + gt * th
    tl.store(OUT_H + row * D + offs, x, mask=mask)

    mean = tl.sum(tl.where(mask, x, 0.0), axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / D + 1e-6)
    tl.store(OUT_LN + row * D + offs, (diff * rstd).to(OUT_LN.dtype.element_ty), mask=mask)

    xq = x.to(TG_W.dtype.element_ty).to(tl.float32)
    w0 = tl.load(TG_W + offs, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(TG_W + D + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = tl.load(TG_B + 0).to(tl.float32)
    b1 = tl.load(TG_B + 1).to(tl.float32)
    tl.store(OUT_G + row * 2 + 0, 2.0 * tl.sigmoid(tl.sum(xq * w0, axis=0) + b0))
    tl.store(OUT_G + row * 2 + 1, 2.0 * tl.sigmoid(tl.sum(xq * w1, axis=0) + b1))


@torch.library.custom_op("loocas::inject_norm_gate", mutates_args=())
def inject_norm_gate(
    z: torch.Tensor,
    inj: torch.Tensor,
    th: torch.Tensor,
    g_dyn: torch.Tensor,
    g_th: torch.Tensor,
    tg_w: torch.Tensor,
    tg_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Start of a loop pass: (state with the injected input, its LayerNorm, the two token gates)."""
    sh = z.shape
    d = sh[-1]
    m = z.numel() // d
    out_h = torch.empty((m, d), device=z.device, dtype=torch.float32)
    out_ln = torch.empty((m, d), device=z.device, dtype=out_dtype)
    out_g = torch.empty((m, 2), device=z.device, dtype=torch.float32)
    _inject_norm_gate_kernel[(m,)](
        z.reshape(m, d), inj.reshape(m, d), th.reshape(m, d),
        g_dyn, g_th, tg_w, tg_b,
        out_h, out_ln, out_g,
        D=d, BLOCK_D=triton.next_power_of_2(d),
        num_warps=4,
    )
    return out_h.view(sh), out_ln.view(sh), out_g.view(*sh[:-1], 2)


@inject_norm_gate.register_fake
def _fake_inject_norm_gate(z, inj, th, g_dyn, g_th, tg_w, tg_b, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    return (
        torch.empty(z.shape, device=z.device, dtype=torch.float32),
        torch.empty(z.shape, device=z.device, dtype=out_dtype),
        torch.empty((*z.shape[:-1], 2), device=z.device, dtype=torch.float32),
    )


# ---- Queries, keys, values: RMS norm, rotary embedding, anchor to the first pass ----
@triton.jit
def _qkv_rope_kernel(
    QKV, QCOS, QSIN, KCOS, KSIN,
    FIRST_K, FIRST_V, BETA_K, BETA_V,
    Q_OUT, K_OUT, V_OUT,
    sqkv_b, sqkv_n,
    sfk_b, sfk_n, sfk_h,
    sfv_b, sfv_n, sfv_h,
    so_b, so_n, so_h,
    N, H: tl.constexpr, HD: tl.constexpr, HALF_HD: tl.constexpr,
    HAS_FIRST: tl.constexpr,
    WRITE_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """One thread block handles BLOCK_N tokens and HEADS_PER_CTA heads, so the rotation tables are loaded once for several heads."""
    n0 = tl.program_id(0) * BLOCK_N
    pid_bh = tl.program_id(1)
    h_groups = H // HEADS_PER_CTA
    b = pid_bh // h_groups
    h0 = (pid_bh - b * h_groups) * HEADS_PER_CTA

    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_half = tl.arange(0, HALF_HD)

    # The rotation tables are shared by all heads of this thread block
    rc_off = offs_n[:, None].to(tl.int64) * HD + offs_half[None, :]
    qc_lo = tl.load(QCOS + rc_off)
    qc_hi = tl.load(QCOS + rc_off + HALF_HD)
    qs_lo = tl.load(QSIN + rc_off)
    qs_hi = tl.load(QSIN + rc_off + HALF_HD)
    kc_lo = tl.load(KCOS + rc_off)
    kc_hi = tl.load(KCOS + rc_off + HALF_HD)
    ks_lo = tl.load(KSIN + rc_off)
    ks_hi = tl.load(KSIN + rc_off + HALF_HD)

    if HAS_FIRST:
        bk = tl.load(BETA_K).to(tl.float32)
        bv = tl.load(BETA_V).to(tl.float32)

    qkv_base = b.to(tl.int64) * sqkv_b + offs_n[:, None].to(tl.int64) * sqkv_n

    # one attention head after the other
    for hi in tl.static_range(0, HEADS_PER_CTA):
        h = h0 + hi
        q_off = h * HD
        k_off = H * HD + h * HD
        v_off = 2 * H * HD + h * HD
        out_base = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h + offs_n[:, None].to(tl.int64) * so_n

        q_lo = tl.load(QKV + qkv_base + q_off + offs_half[None, :]).to(tl.float32)
        q_hi = tl.load(QKV + qkv_base + q_off + HALF_HD + offs_half[None, :]).to(tl.float32)
        q_ms = (tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HD)[:, None]
        q_rstd = tl.math.rsqrt(q_ms + 1e-6)
        q_lo = q_lo * q_rstd
        q_hi = q_hi * q_rstd

        qo_lo = (q_lo * qc_lo - q_hi * qs_lo).to(Q_OUT.dtype.element_ty)
        qo_hi = (q_hi * qc_hi + q_lo * qs_hi).to(Q_OUT.dtype.element_ty)
        tl.store(Q_OUT + out_base + offs_half[None, :], qo_lo)
        tl.store(Q_OUT + out_base + HALF_HD + offs_half[None, :], qo_hi)

        k_lo = tl.load(QKV + qkv_base + k_off + offs_half[None, :]).to(tl.float32)
        k_hi = tl.load(QKV + qkv_base + k_off + HALF_HD + offs_half[None, :]).to(tl.float32)
        k_ms = (tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HD)[:, None]
        k_rstd = tl.math.rsqrt(k_ms + 1e-6)
        k_lo = k_lo * k_rstd
        k_hi = k_hi * k_rstd

        ko_lo_f = (k_lo * kc_lo - k_hi * ks_lo).to(K_OUT.dtype.element_ty).to(tl.float32)
        ko_hi_f = (k_hi * kc_hi + k_lo * ks_hi).to(K_OUT.dtype.element_ty).to(tl.float32)

        if HAS_FIRST:
            fk_base = b.to(tl.int64) * sfk_b + h.to(tl.int64) * sfk_h + offs_n[:, None].to(tl.int64) * sfk_n
            fk_lo = tl.load(FIRST_K + fk_base + offs_half[None, :]).to(tl.float32)
            fk_hi = tl.load(FIRST_K + fk_base + HALF_HD + offs_half[None, :]).to(tl.float32)
            ko_lo_f = ko_lo_f + bk * (fk_lo - ko_lo_f)
            ko_hi_f = ko_hi_f + bk * (fk_hi - ko_hi_f)

        tl.store(K_OUT + out_base + offs_half[None, :], ko_lo_f.to(K_OUT.dtype.element_ty))
        tl.store(K_OUT + out_base + HALF_HD + offs_half[None, :], ko_hi_f.to(K_OUT.dtype.element_ty))

        if WRITE_V:
            v_lo = tl.load(QKV + qkv_base + v_off + offs_half[None, :]).to(tl.float32)
            v_hi = tl.load(QKV + qkv_base + v_off + HALF_HD + offs_half[None, :]).to(tl.float32)
            if HAS_FIRST:
                fv_base = b.to(tl.int64) * sfv_b + h.to(tl.int64) * sfv_h + offs_n[:, None].to(tl.int64) * sfv_n
                fv_lo = tl.load(FIRST_V + fv_base + offs_half[None, :]).to(tl.float32)
                fv_hi = tl.load(FIRST_V + fv_base + HALF_HD + offs_half[None, :]).to(tl.float32)
                v_lo = v_lo + bv * (fv_lo - v_lo)
                v_hi = v_hi + bv * (fv_hi - v_hi)
            tl.store(V_OUT + out_base + offs_half[None, :], v_lo.to(V_OUT.dtype.element_ty))
            tl.store(V_OUT + out_base + HALF_HD + offs_half[None, :], v_hi.to(V_OUT.dtype.element_ty))


@torch.library.custom_op("loocas::qkv_rope", mutates_args=())
def qkv_rope(qkv: torch.Tensor, qcos: torch.Tensor, qsin: torch.Tensor, kcos: torch.Tensor, ksin: torch.Tensor, first_k: Optional[torch.Tensor],
             first_v: Optional[torch.Tensor], anchor: Optional[torch.Tensor], heads: int, head_dim: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split (B, N, 3 * heads * head_dim) into normalised and rotated Q, K and V of shape (B, heads, N, head_dim).

    With `first_k`, `first_v` and `anchor` (two weights), the keys and values of the first loop pass are mixed in.
    """
    b, n, _ = qkv.shape
    q, k, v = (torch.empty((b, heads, n, head_dim), device=qkv.device, dtype=qkv.dtype) for _ in range(3))
    has_first = first_k is not None
    fk, fv = (first_k, first_v) if has_first else (q, q)
    ak, av = (anchor[0:1], anchor[1:2]) if has_first else (qcos, qcos)
    rows = 32
    together = 7 if torch.cuda.get_device_capability(qkv.device)[0] < 8 else 2      # heads per thread block; 14 heads divide by both
    _qkv_rope_kernel[(n // rows, b * (heads // together))](
        qkv, qcos, qsin, kcos, ksin, fk, fv, ak, av, q, k, v,
        qkv.stride(0), qkv.stride(1),
        fk.stride(0), fk.stride(2), fk.stride(1), fv.stride(0), fv.stride(2), fv.stride(1), q.stride(0), q.stride(2), q.stride(1),
        n, H=heads, HD=head_dim, HALF_HD=head_dim // 2, HAS_FIRST=has_first, WRITE_V=True, BLOCK_N=rows, HEADS_PER_CTA=together,
        num_warps=4,
    )
    return q, k, v


@qkv_rope.register_fake
def _fake_qkv_rope(qkv, qcos, qsin, kcos, ksin, first_k, first_v, anchor, heads: int, head_dim: int):
    """Shapes and types only, for torch.compile."""
    b, n, _ = qkv.shape
    return tuple(torch.empty((b, heads, n, head_dim), device=qkv.device, dtype=qkv.dtype) for _ in range(3))


# ---- Residual: x + gate * RMSNorm(update), together with the norm that the next stage starts with ----
@triton.jit
def _residual_kernel(
    X, SUB, G_CONST, G_TOK,
    AUX_W, AUX_B,
    OUT_X, OUT_Y, OUT_G,
    M, D: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_GTOK: tl.constexpr,
    GTOK_COL: tl.constexpr,
    POST_MODE: tl.constexpr,
):
    """One thread block per token: X + G_CONST * [G_TOK] * RMSNorm(SUB). POST_MODE decides what is written besides the sum:

    0 LayerNorm; 1 LayerNorm and token gates; 2 LayerNorm with weight and bias; 3 the RMS norm of the sum instead of the sum; 4 nothing.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    sub = tl.load(SUB + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    rstd_s = tl.math.rsqrt(tl.sum(sub * sub, axis=0) / D + 1e-6)
    gc = tl.load(G_CONST + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_GTOK:
        gt = tl.load(G_TOK + row * 2 + GTOK_COL).to(tl.float32)
        gc = gc * gt

    x = tl.load(X + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    xn = x + gc * (sub * rstd_s)

    if POST_MODE == 3:
        rstd_x = tl.math.rsqrt(tl.sum(tl.where(mask, xn * xn, 0.0), axis=0) / D + 1e-6)
        tl.store(OUT_X + row * D + offs, (xn * rstd_x).to(OUT_X.dtype.element_ty), mask=mask)
    else:
        tl.store(OUT_X + row * D + offs, xn.to(OUT_X.dtype.element_ty), mask=mask)
        if POST_MODE == 0 or POST_MODE == 1 or POST_MODE == 2:
            mean = tl.sum(tl.where(mask, xn, 0.0), axis=0) / D
            diff = tl.where(mask, xn - mean, 0.0)
            rstd_ln = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / D + 1e-6)
            yn = diff * rstd_ln
            if POST_MODE == 2:
                aw = tl.load(AUX_W + offs, mask=mask, other=0.0).to(tl.float32)
                ab = tl.load(AUX_B + offs, mask=mask, other=0.0).to(tl.float32)
                yn = yn * aw + ab
            tl.store(OUT_Y + row * D + offs, yn.to(OUT_Y.dtype.element_ty), mask=mask)
            if POST_MODE == 1:
                xq = xn.to(AUX_W.dtype.element_ty).to(tl.float32)
                w0 = tl.load(AUX_W + offs, mask=mask, other=0.0).to(tl.float32)
                w1 = tl.load(AUX_W + D + offs, mask=mask, other=0.0).to(tl.float32)
                b0 = tl.load(AUX_B + 0).to(tl.float32)
                b1 = tl.load(AUX_B + 1).to(tl.float32)
                tl.store(OUT_G + row * 2 + 0, 2.0 * tl.sigmoid(tl.sum(xq * w0, axis=0) + b0))
                tl.store(OUT_G + row * 2 + 1, 2.0 * tl.sigmoid(tl.sum(xq * w1, axis=0) + b1))


@torch.library.custom_op("loocas::residual_norm", mutates_args=())
def residual_norm(
    x: torch.Tensor,
    sub: torch.Tensor,
    g_const: torch.Tensor,
    g_tok: Optional[torch.Tensor],
    gtok_col: int,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(x + gate * RMSNorm(sub), its LayerNorm). `gtok_col`: which of the two token gates applies."""
    sh = x.shape
    d = sh[-1]
    m = x.numel() // d
    out_x = torch.empty((m, d), device=x.device, dtype=torch.float32)
    out_y = torch.empty((m, d), device=x.device, dtype=out_dtype)
    has_g = g_tok is not None
    gt = g_tok.reshape(m, 2) if has_g else g_const
    _residual_kernel[(m,)](
        x.reshape(m, d), sub.reshape(m, d), g_const, gt,
        g_const, g_const,
        out_x, out_y, out_x,
        m, D=d, BLOCK_D=triton.next_power_of_2(d),
        HAS_GTOK=has_g, GTOK_COL=gtok_col, POST_MODE=0,
        num_warps=4,
    )
    return out_x.view(sh), out_y.view(sh)


@residual_norm.register_fake
def _fake_residual_norm(x, sub, g_const, g_tok, gtok_col: int, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    return torch.empty(x.shape, device=x.device, dtype=torch.float32), torch.empty(x.shape, device=x.device, dtype=out_dtype)


@torch.library.custom_op("loocas::residual_norm_gate", mutates_args=())
def residual_norm_gate(
    x: torch.Tensor,
    sub: torch.Tensor,
    g_const: torch.Tensor,
    g_tok: torch.Tensor,
    gtok_col: int,
    next_tg_w: torch.Tensor,
    next_tg_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """As `residual_norm`, plus the token gates of the next block."""
    sh = x.shape
    d = sh[-1]
    m = x.numel() // d
    out_x = torch.empty((m, d), device=x.device, dtype=torch.float32)
    out_y = torch.empty((m, d), device=x.device, dtype=out_dtype)
    out_g = torch.empty((m, 2), device=x.device, dtype=torch.float32)
    _residual_kernel[(m,)](
        x.reshape(m, d), sub.reshape(m, d), g_const, g_tok.reshape(m, 2),
        next_tg_w, next_tg_b,
        out_x, out_y, out_g,
        m, D=d, BLOCK_D=triton.next_power_of_2(d),
        HAS_GTOK=True, GTOK_COL=gtok_col, POST_MODE=1,
        num_warps=4,
    )
    return out_x.view(sh), out_y.view(sh), out_g.view(*sh[:-1], 2)


@residual_norm_gate.register_fake
def _fake_residual_norm_gate(x, sub, g_const, g_tok, gtok_col: int, next_tg_w, next_tg_b, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    return (
        torch.empty(x.shape, device=x.device, dtype=torch.float32),
        torch.empty(x.shape, device=x.device, dtype=out_dtype),
        torch.empty((*x.shape[:-1], 2), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("loocas::residual_affine_norm", mutates_args=())
def residual_affine_norm(
    x: torch.Tensor,
    sub: torch.Tensor,
    g_const: torch.Tensor,
    g_tok: torch.Tensor,
    gtok_col: int,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """As `residual_norm`, for a LayerNorm with weight and bias."""
    sh = x.shape
    d = sh[-1]
    m = x.numel() // d
    out_x = torch.empty((m, d), device=x.device, dtype=torch.float32)
    out_y = torch.empty((m, d), device=x.device, dtype=out_dtype)
    _residual_kernel[(m,)](
        x.reshape(m, d), sub.reshape(m, d), g_const, g_tok.reshape(m, 2),
        ln_w, ln_b,
        out_x, out_y, out_x,
        m, D=d, BLOCK_D=triton.next_power_of_2(d),
        HAS_GTOK=True, GTOK_COL=gtok_col, POST_MODE=2,
        num_warps=4,
    )
    return out_x.view(sh), out_y.view(sh)


@residual_affine_norm.register_fake
def _fake_residual_affine_norm(x, sub, g_const, g_tok, gtok_col: int, ln_w, ln_b, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    return torch.empty(x.shape, device=x.device, dtype=torch.float32), torch.empty(x.shape, device=x.device, dtype=out_dtype)


@torch.library.custom_op("loocas::residual_only", mutates_args=())
def residual_only(
    x: torch.Tensor,
    sub: torch.Tensor,
    g_const: torch.Tensor,
    post_rms: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """x + gate * RMSNorm(sub), followed by an RMS norm if `post_rms`."""
    sh = x.shape
    d = sh[-1]
    m = x.numel() // d
    out_x = torch.empty((m, d), device=x.device, dtype=out_dtype)
    _residual_kernel[(m,)](
        x.reshape(m, d), sub.reshape(m, d), g_const, g_const,
        g_const, g_const,
        out_x, out_x, out_x,
        m, D=d, BLOCK_D=triton.next_power_of_2(d),
        HAS_GTOK=False, GTOK_COL=0, POST_MODE=3 if post_rms else 4,
        num_warps=4,
    )
    return out_x.view(sh)


@residual_only.register_fake
def _fake_residual_only(x, sub, g_const, post_rms: bool = False, out_dtype: torch.dtype = torch.float32):
    """Shapes and types only, for torch.compile."""
    return torch.empty(x.shape, device=x.device, dtype=out_dtype)


# ---- SwiGLU with a scale and shift per latitude row ----
@triton.jit
def _swiglu_latitude_kernel(
    UG, LAT_G, LAT_B, OUT,
    FF: tl.constexpr, N_BLOCKS_PER_B: tl.constexpr, BLOCKS_PER_LAT: tl.constexpr,
    TILE_C: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """One thread block handles 16 tokens of one latitude row and 64 features, so one row of the latitude tables is enough."""
    pid0 = tl.program_id(0)
    c_blk = tl.program_id(1).to(tl.int64)

    # Both constants are powers of two (512 and 8)
    tok_blk = pid0 & (N_BLOCKS_PER_B - 1)
    lat_row = (tok_blk // BLOCKS_PER_LAT).to(tl.int64)

    m0 = pid0.to(tl.int64) * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, TILE_C)

    lat_off = lat_row * FF + c_blk * TILE_C + offs_c
    lg = tl.load(LAT_G + lat_off).to(tl.float32)[None, :]
    lb = tl.load(LAT_B + lat_off).to(tl.float32)[None, :]

    ug_base = offs_m[:, None] * (2 * FF) + c_blk * (2 * TILE_C)
    u = tl.load(UG + ug_base + offs_c[None, :]).to(tl.float32)
    g = tl.load(UG + ug_base + TILE_C + offs_c[None, :]).to(tl.float32)

    h = (g * tl.sigmoid(g)) * u * lg + lb
    out_off = offs_m[:, None] * FF + c_blk * TILE_C + offs_c[None, :]
    tl.store(OUT + out_off, h.to(OUT.dtype.element_ty))


@torch.library.custom_op("loocas::swiglu_latitude", mutates_args=())
def swiglu_latitude(
    ug: torch.Tensor,
    lat_g: torch.Tensor,
    lat_b: torch.Tensor,
    grid_w: int = 128,
) -> torch.Tensor:
    """silu(gate) * value * scale(latitude) + shift(latitude). Values and gates alternate in `ug` in groups of 64 features."""
    b, n, two_ff = ug.shape
    ff = two_ff // 2
    m = b * n
    out = torch.empty((b, n, ff), device=ug.device, dtype=ug.dtype)
    tile_c = 64
    block_m = 16
    assert ff % tile_c == 0 and grid_w % block_m == 0 and n % block_m == 0
    _swiglu_latitude_kernel[(m // block_m, ff // tile_c)](
        ug.reshape(m, two_ff), lat_g, lat_b, out.reshape(m, ff),
        FF=ff, N_BLOCKS_PER_B=n // block_m, BLOCKS_PER_LAT=grid_w // block_m,
        TILE_C=tile_c, BLOCK_M=block_m,
        num_warps=4,
    )
    return out


@swiglu_latitude.register_fake
def _fake_swiglu_latitude(ug, lat_g, lat_b, grid_w: int = 128):
    """Shapes and types only, for torch.compile."""
    b, n, two_ff = ug.shape
    return torch.empty((b, n, two_ff // 2), device=ug.device, dtype=ug.dtype)


# ---- 3x3 depthwise stencil on the token grid, continued across the poles ----
@triton.jit
def _sphere_stencil_kernel(
    Z, Y, ST_W, ST_B, OUT,
    B, GH: tl.constexpr, GW: tl.constexpr, HALF_W: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    DO_RMS: tl.constexpr,
):
    """One thread block per token: Z + sum over the 3x3 neighbours of weight * Y + bias. A neighbour beyond a pole is the token 180 degrees away."""
    pid = tl.program_id(0).to(tl.int64)
    n_tok = GH * GW
    b = pid // n_tok
    rem = pid - b * n_tok
    h = rem // GW
    w = rem - h * GW

    offs_d = tl.arange(0, BLOCK_D)
    mask = offs_d < D

    acc = tl.load(ST_B + offs_d, mask=mask, other=0.0).to(tl.float32)
    y_b_base = b * n_tok * D

    # rows below, at and above the token
    for dr in tl.static_range(-1, 2):
        nh = h + dr
        over = (nh < 0) | (nh >= GH)
        rh = tl.maximum(0, tl.minimum(GH - 1, nh))
        # columns left, at and right
        for dc in tl.static_range(-1, 2):
            j = (dr + 1) * 3 + (dc + 1)
            nw_lin = (w + dc) & (GW - 1)
            rw = tl.where(over, nw_lin ^ HALF_W, nw_lin)
            yv = tl.load(Y + y_b_base + (rh * GW + rw) * D + offs_d, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(ST_W + j * D + offs_d, mask=mask, other=0.0).to(tl.float32)
            acc += yv * wv

    z = tl.load(Z + pid * D + offs_d, mask=mask, other=0.0).to(tl.float32)
    zn = z + acc
    if DO_RMS:
        rstd = tl.math.rsqrt(tl.sum(tl.where(mask, zn * zn, 0.0), axis=0) / D + 1e-6)
        zn = zn * rstd
    tl.store(OUT + pid * D + offs_d, zn, mask=mask)


@torch.library.custom_op("loocas::sphere_stencil", mutates_args=())
def sphere_stencil(
    z: torch.Tensor,
    y: torch.Tensor,
    st_w: torch.Tensor,
    st_b: torch.Tensor,
    grid_h: int = 64,
    grid_w: int = 128,
    do_rms: bool = False,
) -> torch.Tensor:
    """z + depthwise 3x3 convolution of y, followed by an RMS norm if `do_rms`."""
    b, n, d = z.shape
    out = torch.empty_like(z)
    _sphere_stencil_kernel[(b * n,)](
        z.reshape(b * n, d), y.reshape(b * n, d), st_w, st_b, out.reshape(b * n, d),
        b, GH=grid_h, GW=grid_w, HALF_W=grid_w // 2,
        D=d, BLOCK_D=triton.next_power_of_2(d), DO_RMS=do_rms,
        num_warps=4,
    )
    return out


@sphere_stencil.register_fake
def _fake_sphere_stencil(z, y, st_w, st_b, grid_h: int = 64, grid_w: int = 128, do_rms: bool = False):
    """Shapes and types only, for torch.compile."""
    return torch.empty_like(z)


# ---- Noise after a loop pass: gate(state), add, RMS norm ----
@triton.jit
def _noise_gate_norm_kernel(
    Z, LIFT, FN_W, FN_B, F1_WT, F1_B, F2_WT, F2_B, SG, OUT,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """One thread block per 16 tokens: gate = 1 + tanh(F2 silu(F1 norm(Z))), then RMSNorm(Z + LIFT * SG * gate)."""
    m0 = tl.program_id(0).to(tl.int64) * BLOCK_M
    b = m0 // N

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_r = tl.arange(0, R)
    mask_d = offs_d < D

    z = tl.load(Z + offs_m[:, None] * D + offs_d[None, :], mask=mask_d[None, :], other=0.0).to(tl.float32)

    mean = tl.sum(z, axis=1) / D
    diff = tl.where(mask_d[None, :], z - mean[:, None], 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=1) / D + 1e-6)
    fn_w = tl.load(FN_W + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    fn_b = tl.load(FN_B + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    zn = tl.where(mask_d[None, :], diff * rstd[:, None] * fn_w[None, :] + fn_b[None, :], 0.0).to(F1_WT.dtype.element_ty)

    w1 = tl.load(F1_WT + offs_d[:, None] * R + offs_r[None, :])
    b1 = tl.load(F1_B + offs_r).to(tl.float32)
    h = tl.dot(zn, w1) + b1[None, :]
    h = (h * tl.sigmoid(h)).to(F2_WT.dtype.element_ty)

    w2 = tl.load(F2_WT + offs_r[:, None] * BLOCK_D + offs_d[None, :])
    b2 = tl.load(F2_B + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    flow = tl.dot(h, w2) + b2[None, :]
    gate = 1.0 + _tanh_exact(flow)

    lift = tl.load(LIFT + offs_m[:, None] * D + offs_d[None, :], mask=mask_d[None, :], other=0.0).to(tl.float32)
    sg = tl.load(SG + b * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    zn2 = z + lift * sg[None, :] * gate

    rstd2 = tl.math.rsqrt(tl.sum(tl.where(mask_d[None, :], zn2 * zn2, 0.0), axis=1) / D + 1e-6)
    out = zn2 * rstd2[:, None]
    tl.store(OUT + offs_m[:, None] * D + offs_d[None, :], out, mask=mask_d[None, :])


@triton.jit
def _noise_pre_kernel(
    Z, FN_W, FN_B, OUT_ZN,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """First part for V100 GPUs: the LayerNorm of the state."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    z = tl.load(Z + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(z, axis=0) / D
    diff = tl.where(mask, z - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / D + 1e-6)
    w = tl.load(FN_W + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(FN_B + offs, mask=mask, other=0.0).to(tl.float32)
    zn = diff * rstd * w + b
    tl.store(OUT_ZN + row * D + offs, zn.to(OUT_ZN.dtype.element_ty), mask=mask)


@triton.jit
def _noise_post_kernel(
    Z, LIFT, FLOW_PAD, F2_B, SG, OUT,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Last part for V100 GPUs: 1 + tanh, add the noise, RMS norm."""
    row = tl.program_id(0).to(tl.int64)
    b = row // N
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    z = tl.load(Z + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    lift = tl.load(LIFT + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    flow = tl.load(FLOW_PAD + row * BLOCK_D + offs, mask=mask, other=0.0).to(tl.float32)
    b2 = tl.load(F2_B + offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(SG + b * D + offs, mask=mask, other=0.0).to(tl.float32)
    gate = 1.0 + _tanh_exact(flow + b2)
    zn2 = z + lift * sg * gate
    rstd2 = tl.math.rsqrt(tl.sum(tl.where(mask, zn2 * zn2, 0.0), axis=0) / D + 1e-6)
    tl.store(OUT + row * D + offs, (zn2 * rstd2).to(OUT.dtype.element_ty), mask=mask)


@torch.library.custom_op("loocas::noise_gate_norm", mutates_args=())
def noise_gate_norm(
    z: torch.Tensor,
    lift: torch.Tensor,
    fn_w: torch.Tensor,
    fn_b: torch.Tensor,
    f1_wt_pad: torch.Tensor,
    f1_b: torch.Tensor,
    f2_wt_pad: torch.Tensor,
    f2_b: torch.Tensor,
    style_gain: torch.Tensor,
) -> torch.Tensor:
    """RMSNorm(z + lift * style_gain * gate(z)). On V100 GPUs Triton cannot use the Tensor Cores, so the two matrix products go to cuBLAS."""
    b, n, d = z.shape
    block_d = f1_wt_pad.shape[0]
    r = f1_wt_pad.shape[1]
    out = torch.empty_like(z)
    if z.is_cuda and torch.cuda.get_device_capability(z.device)[0] < 8:
        # V100
        m = b * n
        w_dtype = f1_wt_pad.dtype
        zn = torch.empty((m, d), device=z.device, dtype=w_dtype)
        _noise_pre_kernel[(m,)](
            z.reshape(m, d), fn_w, fn_b, zn,
            D=d, BLOCK_D=block_d, num_warps=4,
        )
        h = F.silu(torch.addmm(f1_b.to(w_dtype), zn, f1_wt_pad[:d]))
        flow_pad = torch.mm(h, f2_wt_pad)
        _noise_post_kernel[(m,)](
            z.reshape(m, d), lift.reshape(m, d), flow_pad, f2_b, style_gain, out.reshape(m, d),
            n, D=d, BLOCK_D=block_d, num_warps=4,
        )
        return out
    block_m = 16
    assert n % block_m == 0
    _noise_gate_norm_kernel[((b * n) // block_m,)](
        z.reshape(b * n, d), lift.reshape(b * n, d),
        fn_w, fn_b, f1_wt_pad, f1_b, f2_wt_pad, f2_b,
        style_gain, out.reshape(b * n, d),
        n, D=d, BLOCK_D=block_d, R=r, BLOCK_M=block_m,
        num_warps=4,
    )
    return out


@noise_gate_norm.register_fake
def _fake_noise_gate_norm(z, lift, fn_w, fn_b, f1_wt_pad, f1_b, f2_wt_pad, f2_b, style_gain):
    """Shapes and types only, for torch.compile."""
    return torch.empty_like(z)


# ---- Loop highway: attention over the four passes, then the LayerNorm of the coda ----
@triton.jit
def _highway_norm_kernel(
    Z0, O0, O1, O2, O3, TH,
    KZ, K0, K1, K2, QK3,
    KEYS, HW_GATE, CODA_TH,
    OUT_X, OUT_LN,
    D: tl.constexpr, BLOCK_D: tl.constexpr, DK: tl.constexpr,
    INV_SQRT_DK: tl.constexpr,
):
    """One thread block per token. Loads the four states one after the other to keep the number of registers low."""
    row = tl.program_id(0).to(tl.int64)
    ok = tl.arange(0, DK)

    # q = QK3[row, 0:32], k3 = QK3[row, 32:64]
    q = tl.load(QK3 + row * (2 * DK) + ok).to(tl.float32)
    k3 = tl.load(QK3 + row * (2 * DK) + DK + ok).to(tl.float32)
    kz = tl.load(KZ + row * DK + ok).to(tl.float32)
    k0 = tl.load(K0 + row * DK + ok).to(tl.float32)
    k1 = tl.load(K1 + row * DK + ok).to(tl.float32)
    k2 = tl.load(K2 + row * DK + ok).to(tl.float32)

    s0 = tl.sum(q * ((k0 - kz) + tl.load(KEYS + 0 * DK + ok).to(tl.float32)), axis=0) * INV_SQRT_DK
    s1 = tl.sum(q * ((k1 - kz) + tl.load(KEYS + 1 * DK + ok).to(tl.float32)), axis=0) * INV_SQRT_DK
    s2 = tl.sum(q * ((k2 - kz) + tl.load(KEYS + 2 * DK + ok).to(tl.float32)), axis=0) * INV_SQRT_DK
    s3 = tl.sum(q * ((k3 - kz) + tl.load(KEYS + 3 * DK + ok).to(tl.float32)), axis=0) * INV_SQRT_DK

    smax = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
    e0 = tl.math.exp(s0 - smax)
    e1 = tl.math.exp(s1 - smax)
    e2 = tl.math.exp(s2 - smax)
    e3 = tl.math.exp(s3 - smax)
    inv_e = 1.0 / (e0 + e1 + e2 + e3)
    w0 = e0 * inv_e
    w1 = e1 * inv_e
    w2 = e2 * inv_e
    w3 = e3 * inv_e

    od = tl.arange(0, BLOCK_D)
    mask = od < D
    off = row * D + od

    z0 = tl.load(Z0 + off, mask=mask, other=0.0).to(tl.float32)
    agg = w0 * tl.load(O0 + off, mask=mask, other=0.0).to(tl.float32) - z0
    agg += w1 * tl.load(O1 + off, mask=mask, other=0.0).to(tl.float32)
    agg += w2 * tl.load(O2 + off, mask=mask, other=0.0).to(tl.float32)
    o3 = tl.load(O3 + off, mask=mask, other=0.0).to(tl.float32)
    agg += w3 * o3

    th = tl.load(TH + off, mask=mask, other=0.0).to(tl.float32)
    hg = tl.load(HW_GATE + od, mask=mask, other=0.0).to(tl.float32)
    ct = tl.load(CODA_TH + od, mask=mask, other=0.0).to(tl.float32)

    xc = o3 + hg * agg + ct * th
    tl.store(OUT_X + off, xc, mask=mask)

    mean = tl.sum(tl.where(mask, xc, 0.0), axis=0) / D
    diff = tl.where(mask, xc - mean, 0.0)
    rstd = tl.math.rsqrt(tl.sum(diff * diff, axis=0) / D + 1e-6)
    tl.store(OUT_LN + off, (diff * rstd).to(OUT_LN.dtype.element_ty), mask=mask)


@torch.library.custom_op("loocas::highway_norm", mutates_args=())
def highway_norm(
    z0: torch.Tensor,
    o0: torch.Tensor,
    o1: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    th: torch.Tensor,
    kz: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    qk3: torch.Tensor,
    keys: torch.Tensor,
    hw_gate: torch.Tensor,
    coda_th: torch.Tensor,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(input of the coda, its LayerNorm). z0: state before the loop, o0..o3: after each pass, k*: their keys, qk3: query and key of the last pass."""
    b, n, d = z0.shape
    m = b * n
    dk = kz.shape[-1]
    out_x = torch.empty((m, d), device=z0.device, dtype=torch.float32)
    out_ln = torch.empty((m, d), device=z0.device, dtype=out_dtype)
    _highway_norm_kernel[(m,)](
        z0.reshape(m, d), o0.reshape(m, d), o1.reshape(m, d), o2.reshape(m, d), o3.reshape(m, d),
        th.reshape(m, d),
        kz.reshape(m, dk), k0.reshape(m, dk), k1.reshape(m, dk), k2.reshape(m, dk), qk3.reshape(m, 2 * dk),
        keys, hw_gate.reshape(d), coda_th.reshape(d),
        out_x, out_ln,
        D=d, BLOCK_D=triton.next_power_of_2(d), DK=dk, INV_SQRT_DK=1.0 / math.sqrt(dk),
        num_warps=4,
    )
    return out_x.view(b, n, d), out_ln.view(b, n, d)


@highway_norm.register_fake
def _fake_highway_norm(z0, o0, o1, o2, o3, th, kz, k0, k1, k2, qk3, keys, hw_gate, coda_th, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    return torch.empty_like(z0), torch.empty(z0.shape, device=z0.device, dtype=out_dtype)


# ---- LayerNorm of [tokens, location] when the location half is known in advance ----
@triton.jit
def _half_norm_kernel(
    T_DYN, SUM_G, SUM_G2, W_DYN, B_DYN,
    Y_DYN, STATS,
    N, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """One thread block per token. Mean and variance of both halves come from the first half and the stored sums of the second."""
    row = tl.program_id(0).to(tl.int64)
    tok = row % N
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    u = tl.load(T_DYN + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(SUM_G + tok).to(tl.float32)
    sg2 = tl.load(SUM_G2 + tok).to(tl.float32)

    sum_u = tl.sum(u, axis=0)
    mu = (sum_u + sg) / (2.0 * D)
    diff_u = tl.where(mask, u - mu, 0.0)
    ss_u = tl.sum(diff_u * diff_u, axis=0)
    ss_g = sg2 - 2.0 * mu * sg + D * mu * mu
    var = tl.maximum((ss_u + ss_g) / (2.0 * D), 0.0)
    rstd = tl.math.rsqrt(var + 1e-6)

    wd = tl.load(W_DYN + offs, mask=mask, other=0.0).to(tl.float32)
    bd = tl.load(B_DYN + offs, mask=mask, other=0.0).to(tl.float32)
    yd = (diff_u * rstd * wd + bd).to(Y_DYN.dtype.element_ty)

    tl.store(Y_DYN + row * D + offs, yd, mask=mask)
    tl.store(STATS + row * 2 + 0, rstd)
    tl.store(STATS + row * 2 + 1, mu * rstd)


@torch.library.custom_op("loocas::half_norm", mutates_args=())
def half_norm(
    t_dyn: torch.Tensor,
    sum_g: torch.Tensor,
    sum_g2: torch.Tensor,
    w_dyn: torch.Tensor,
    b_dyn: torch.Tensor,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalised first half, and (1 / std, mean / std) per token, from which the engine adds the projected second half."""
    b, n, d = t_dyn.shape
    m = b * n
    y_dyn = torch.empty((m, d), device=t_dyn.device, dtype=out_dtype)
    stats = torch.empty((m, 2), device=t_dyn.device, dtype=torch.float32)
    _half_norm_kernel[(m,)](
        t_dyn.reshape(m, d), sum_g, sum_g2, w_dyn, b_dyn,
        y_dyn, stats,
        n, D=d, BLOCK_D=triton.next_power_of_2(d),
        num_warps=4,
    )
    return y_dyn.view(b, n, d), stats.view(b, n, 2)


@half_norm.register_fake
def _fake_half_norm(t_dyn, sum_g, sum_g2, w_dyn, b_dyn, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    b, n, d = t_dyn.shape
    return torch.empty((b, n, d), device=t_dyn.device, dtype=out_dtype), torch.empty((b, n, 2), device=t_dyn.device, dtype=torch.float32)


# ---- Stem: normalise, take the last change, pad on the sphere, embed the patches ----
@triton.jit
def _stem_pad_kernel(
    XP, XB, S_MEAN, S_INV_STD, D_MEAN, D_INV_STD,
    I_DYN, I_TH, POLE_SIGN, POLE_OFF,
    OUT,
    H: tl.constexpr, W: tl.constexpr, HALF_W: tl.constexpr,
    NV: tl.constexpr, N_DYN: tl.constexpr, N_TH: tl.constexpr,
    OUT_C: tl.constexpr, PIX_TILE: tl.constexpr,
):
    """One thread block writes 6 pixels of a padded row: normalised state and change of both variable groups. Winds flip beyond the poles."""
    # Launch grid: padded rows x groups of 6 pixels (258 = 43 * 6)
    brp = tl.program_id(0).to(tl.int64)
    ctile = tl.program_id(1).to(tl.int64)
    hp = H + 2
    wp = W + 2
    b = brp // hp
    rp = brp - b * hp

    r = rp - 1
    over = (r < 0) | (r >= H)
    rs = tl.maximum(0, tl.minimum(H - 1, r))

    # Constants, shared by all pixels of this thread block
    od = tl.arange(0, 64)
    md = od < N_DYN
    idx_d = tl.load(I_DYN + od, mask=md, other=0)
    sm_d = tl.load(S_MEAN + idx_d, mask=md, other=0.0)
    si_d = tl.load(S_INV_STD + idx_d, mask=md, other=0.0)
    dm_d = tl.load(D_MEAN + idx_d, mask=md, other=0.0)
    di_d = tl.load(D_INV_STD + idx_d, mask=md, other=0.0)
    ps_x = tl.where(over, tl.load(POLE_SIGN + od, mask=md, other=1.0), 1.0)
    po_x = tl.where(over, tl.load(POLE_OFF + od, mask=md, other=0.0), 0.0)
    ps_v = tl.where(over, tl.load(POLE_SIGN + N_DYN + od, mask=md, other=1.0), 1.0)
    po_v = tl.where(over, tl.load(POLE_OFF + N_DYN + od, mask=md, other=0.0), 0.0)

    ot = tl.arange(0, 32)
    mt = ot < N_TH
    idx_t = tl.load(I_TH + ot, mask=mt, other=0)
    sm_t = tl.load(S_MEAN + idx_t, mask=mt, other=0.0)
    si_t = tl.load(S_INV_STD + idx_t, mask=mt, other=0.0)
    dm_t = tl.load(D_MEAN + idx_t, mask=mt, other=0.0)
    di_t = tl.load(D_INV_STD + idx_t, mask=mt, other=0.0)
    base_t = 2 * N_DYN

    op = tl.arange(0, 8)
    mp = (138 + op) < OUT_C
    z8 = tl.zeros([8], dtype=OUT.dtype.element_ty)

    src_row = (b * H * W + rs * W) * NV
    dst_row = (brp * wp + ctile * PIX_TILE) * OUT_C

    # the neighbouring pixels of this thread block
    for k in tl.static_range(PIX_TILE):
        cp = ctile * PIX_TILE + k
        cs_lin = (cp - 1) & (W - 1)
        cs = tl.where(over, cs_lin ^ HALF_W, cs_lin)
        src_base = src_row + cs * NV
        dst_base = dst_row + k * OUT_C

        xp_d = tl.load(XP + src_base + idx_d, mask=md, other=0.0).to(tl.float32)
        xb_d = tl.load(XB + src_base + idx_d, mask=md, other=0.0).to(tl.float32)
        x_d = (xp_d - sm_d) * si_d * ps_x + po_x
        v_d = ((xp_d - xb_d) - dm_d) * di_d * ps_v + po_v
        tl.store(OUT + dst_base + od, x_d.to(OUT.dtype.element_ty), mask=md)
        tl.store(OUT + dst_base + N_DYN + od, v_d.to(OUT.dtype.element_ty), mask=md)

        xp_t = tl.load(XP + src_base + idx_t, mask=mt, other=0.0).to(tl.float32)
        xb_t = tl.load(XB + src_base + idx_t, mask=mt, other=0.0).to(tl.float32)
        x_t = (xp_t - sm_t) * si_t
        v_t = ((xp_t - xb_t) - dm_t) * di_t
        tl.store(OUT + dst_base + base_t + ot, x_t.to(OUT.dtype.element_ty), mask=mt)
        tl.store(OUT + dst_base + base_t + N_TH + ot, v_t.to(OUT.dtype.element_ty), mask=mt)
        tl.store(OUT + dst_base + 138 + op, z8, mask=mp)


@torch.library.custom_op("loocas::stem_pad", mutates_args=())
def stem_pad(
    x_phys: torch.Tensor,
    x_back: torch.Tensor,
    s_mean: torch.Tensor,
    s_inv_std: torch.Tensor,
    d_mean: torch.Tensor,
    d_inv_std: torch.Tensor,
    i_dyn: torch.Tensor,
    i_th: torch.Tensor,
    pole_sign: torch.Tensor,
    pole_off: torch.Tensor,
    out_dtype: torch.dtype,
    out_c: int = 144,
) -> torch.Tensor:
    """Padded input (B, H + 2, W + 2, out_c) of the first convolution, without the constant and the sunlight channels."""
    b, h, w, nv = x_phys.shape
    out = torch.empty((b, h + 2, w + 2, out_c), device=x_phys.device, dtype=out_dtype)
    pix_tile = 6  # 258 = 43 * 6
    assert (w + 2) % pix_tile == 0
    _stem_pad_kernel[(b * (h + 2), (w + 2) // pix_tile)](
        x_phys, x_back, s_mean, s_inv_std, d_mean, d_inv_std,
        i_dyn, i_th, pole_sign, pole_off,
        out,
        H=h, W=w, HALF_W=w // 2, NV=nv, N_DYN=i_dyn.numel(), N_TH=i_th.numel(), OUT_C=out_c, PIX_TILE=pix_tile,
        num_warps=2,
    )
    return out


@stem_pad.register_fake
def _fake_stem_pad(x_phys, x_back, s_mean, s_inv_std, d_mean, d_inv_std, i_dyn, i_th, pole_sign, pole_off, out_dtype: torch.dtype, out_c: int = 144):
    """Shapes and types only, for torch.compile."""
    b, h, w, _ = x_phys.shape
    return torch.empty((b, h + 2, w + 2, out_c), device=x_phys.device, dtype=out_dtype)


@triton.jit
def _stem_patches_kernel(
    XP, XB, S_MEAN, S_INV_STD, D_MEAN, D_INV_STD,
    I_DYN, I_TH,
    VP_W_DYN, VP_B_DYN, VP_W_TH, VP_B_TH,
    PG_DYN, PG_TH,
    GH: tl.constexpr, GW: tl.constexpr, NV: tl.constexpr,
    N_DYN: tl.constexpr, N_TH: tl.constexpr,
    PG_DYN_C: tl.constexpr, PG_TH_C: tl.constexpr,
):
    """One thread block per token: six features for every channel of its 2x2 patch."""
    pid = tl.program_id(0).to(tl.int64)
    n_tok = GH * GW
    b = pid // n_tok
    rem = pid - b * n_tok
    ph = rem // GW
    pw = rem - ph * GW

    H = 2 * GH
    W = 2 * GW
    r0 = 2 * ph
    c0 = 2 * pw
    b_off = b * H * W * NV
    p00 = b_off + (r0 * W + c0) * NV
    p01 = b_off + (r0 * W + c0 + 1) * NV
    p10 = b_off + ((r0 + 1) * W + c0) * NV
    p11 = b_off + ((r0 + 1) * W + c0 + 1) * NV

    od = tl.arange(0, 64)
    md = od < N_DYN
    idx_d = tl.load(I_DYN + od, mask=md, other=0)
    sm_d = tl.load(S_MEAN + idx_d, mask=md, other=0.0)
    si_d = tl.load(S_INV_STD + idx_d, mask=md, other=0.0)
    dm_d = tl.load(D_MEAN + idx_d, mask=md, other=0.0)
    di_d = tl.load(D_INV_STD + idx_d, mask=md, other=0.0)

    xp00 = tl.load(XP + p00 + idx_d, mask=md, other=0.0); xb00 = tl.load(XB + p00 + idx_d, mask=md, other=0.0)
    xp01 = tl.load(XP + p01 + idx_d, mask=md, other=0.0); xb01 = tl.load(XB + p01 + idx_d, mask=md, other=0.0)
    xp10 = tl.load(XP + p10 + idx_d, mask=md, other=0.0); xb10 = tl.load(XB + p10 + idx_d, mask=md, other=0.0)
    xp11 = tl.load(XP + p11 + idx_d, mask=md, other=0.0); xb11 = tl.load(XB + p11 + idx_d, mask=md, other=0.0)

    x00 = (xp00 - sm_d) * si_d; v00 = ((xp00 - xb00) - dm_d) * di_d
    x01 = (xp01 - sm_d) * si_d; v01 = ((xp01 - xb01) - dm_d) * di_d
    x10 = (xp10 - sm_d) * si_d; v10 = ((xp10 - xb10) - dm_d) * di_d
    x11 = (xp11 - sm_d) * si_d; v11 = ((xp11 - xb11) - dm_d) * di_d

    dst_d = pid * PG_DYN_C
    # the six features of every channel, first for the state, then for the change
    for f in tl.static_range(6):
        wx_base = (od * 6 + f) * 4
        bx = tl.load(VP_B_DYN + od * 6 + f, mask=md, other=0.0)
        sx = (x00 * tl.load(VP_W_DYN + wx_base + 0, mask=md, other=0.0)
              + x01 * tl.load(VP_W_DYN + wx_base + 1, mask=md, other=0.0)
              + x10 * tl.load(VP_W_DYN + wx_base + 2, mask=md, other=0.0)
              + x11 * tl.load(VP_W_DYN + wx_base + 3, mask=md, other=0.0) + bx)
        tl.store(PG_DYN + dst_d + od * 6 + f, _gelu(sx).to(PG_DYN.dtype.element_ty), mask=md)

        ch_v = N_DYN + od
        wv_base = (ch_v * 6 + f) * 4
        bv = tl.load(VP_B_DYN + ch_v * 6 + f, mask=md, other=0.0)
        sv = (v00 * tl.load(VP_W_DYN + wv_base + 0, mask=md, other=0.0)
              + v01 * tl.load(VP_W_DYN + wv_base + 1, mask=md, other=0.0)
              + v10 * tl.load(VP_W_DYN + wv_base + 2, mask=md, other=0.0)
              + v11 * tl.load(VP_W_DYN + wv_base + 3, mask=md, other=0.0) + bv)
        tl.store(PG_DYN + dst_d + ch_v * 6 + f, _gelu(sv).to(PG_DYN.dtype.element_ty), mask=md)

    ot = tl.arange(0, 32)
    mt = ot < N_TH
    idx_t = tl.load(I_TH + ot, mask=mt, other=0)
    sm_t = tl.load(S_MEAN + idx_t, mask=mt, other=0.0)
    si_t = tl.load(S_INV_STD + idx_t, mask=mt, other=0.0)
    dm_t = tl.load(D_MEAN + idx_t, mask=mt, other=0.0)
    di_t = tl.load(D_INV_STD + idx_t, mask=mt, other=0.0)

    tp00 = tl.load(XP + p00 + idx_t, mask=mt, other=0.0); tb00 = tl.load(XB + p00 + idx_t, mask=mt, other=0.0)
    tp01 = tl.load(XP + p01 + idx_t, mask=mt, other=0.0); tb01 = tl.load(XB + p01 + idx_t, mask=mt, other=0.0)
    tp10 = tl.load(XP + p10 + idx_t, mask=mt, other=0.0); tb10 = tl.load(XB + p10 + idx_t, mask=mt, other=0.0)
    tp11 = tl.load(XP + p11 + idx_t, mask=mt, other=0.0); tb11 = tl.load(XB + p11 + idx_t, mask=mt, other=0.0)

    tx00 = (tp00 - sm_t) * si_t; tv00 = ((tp00 - tb00) - dm_t) * di_t
    tx01 = (tp01 - sm_t) * si_t; tv01 = ((tp01 - tb01) - dm_t) * di_t
    tx10 = (tp10 - sm_t) * si_t; tv10 = ((tp10 - tb10) - dm_t) * di_t
    tx11 = (tp11 - sm_t) * si_t; tv11 = ((tp11 - tb11) - dm_t) * di_t

    dst_t = pid * PG_TH_C
    # the six features of every channel, first for the state, then for the change
    for f in tl.static_range(6):
        wx_base = (ot * 6 + f) * 4
        bx = tl.load(VP_B_TH + ot * 6 + f, mask=mt, other=0.0)
        sx = (tx00 * tl.load(VP_W_TH + wx_base + 0, mask=mt, other=0.0)
              + tx01 * tl.load(VP_W_TH + wx_base + 1, mask=mt, other=0.0)
              + tx10 * tl.load(VP_W_TH + wx_base + 2, mask=mt, other=0.0)
              + tx11 * tl.load(VP_W_TH + wx_base + 3, mask=mt, other=0.0) + bx)
        tl.store(PG_TH + dst_t + ot * 6 + f, _gelu(sx).to(PG_TH.dtype.element_ty), mask=mt)

        ch_v = N_TH + ot
        wv_base = (ch_v * 6 + f) * 4
        bv = tl.load(VP_B_TH + ch_v * 6 + f, mask=mt, other=0.0)
        sv = (tv00 * tl.load(VP_W_TH + wv_base + 0, mask=mt, other=0.0)
              + tv01 * tl.load(VP_W_TH + wv_base + 1, mask=mt, other=0.0)
              + tv10 * tl.load(VP_W_TH + wv_base + 2, mask=mt, other=0.0)
              + tv11 * tl.load(VP_W_TH + wv_base + 3, mask=mt, other=0.0) + bv)
        tl.store(PG_TH + dst_t + ch_v * 6 + f, _gelu(sv).to(PG_TH.dtype.element_ty), mask=mt)

    op = tl.arange(0, 4)
    mp = (324 + op) < PG_TH_C
    tl.store(PG_TH + dst_t + 324 + op, tl.zeros([4], dtype=PG_TH.dtype.element_ty), mask=mp)


@torch.library.custom_op("loocas::stem_patches", mutates_args=())
def stem_patches(
    x_phys: torch.Tensor,
    x_back: torch.Tensor,
    s_mean: torch.Tensor,
    s_inv_std: torch.Tensor,
    d_mean: torch.Tensor,
    d_inv_std: torch.Tensor,
    i_dyn: torch.Tensor,
    i_th: torch.Tensor,
    vp_w_dyn: torch.Tensor,
    vp_b_dyn: torch.Tensor,
    vp_w_th: torch.Tensor,
    vp_b_th: torch.Tensor,
    out_dtype: torch.dtype,
    pg_th_c: int = 328,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patch features of the dynamics and of the thermodynamics channels."""
    b, h, w, nv = x_phys.shape
    gh, gw = h // 2, w // 2
    n_dyn, n_th = i_dyn.numel(), i_th.numel()
    pg_dyn_c = 2 * n_dyn * 6
    pg_dyn = torch.empty((b, gh * gw, pg_dyn_c), device=x_phys.device, dtype=out_dtype)
    pg_th = torch.empty((b, gh * gw, pg_th_c), device=x_phys.device, dtype=out_dtype)
    _stem_patches_kernel[(b * gh * gw,)](
        x_phys, x_back, s_mean, s_inv_std, d_mean, d_inv_std,
        i_dyn, i_th,
        vp_w_dyn, vp_b_dyn, vp_w_th, vp_b_th,
        pg_dyn, pg_th,
        GH=gh, GW=gw, NV=nv, N_DYN=n_dyn, N_TH=n_th, PG_DYN_C=pg_dyn_c, PG_TH_C=pg_th_c,
        num_warps=2,
    )
    return pg_dyn, pg_th


@stem_patches.register_fake
def _fake_stem_patches(x_phys, x_back, s_mean, s_inv_std, d_mean, d_inv_std, i_dyn, i_th, vp_w_dyn, vp_b_dyn, vp_w_th, vp_b_th, out_dtype: torch.dtype, pg_th_c: int = 328):
    """Shapes and types only, for torch.compile."""
    b, h, w, _ = x_phys.shape
    n = (h // 2) * (w // 2)
    return torch.empty((b, n, 2 * i_dyn.numel() * 6), device=x_phys.device, dtype=out_dtype), torch.empty((b, n, pg_th_c), device=x_phys.device, dtype=out_dtype)


# ---- GroupNorm + bias + residual + GELU + padding on the sphere ----
@triton.jit
def _group_sums_kernel(
    X, BIAS_SP, SOLAR_SP, PART_SUM, PART_SQ,
    B, HW: tl.constexpr, C: tl.constexpr, G: tl.constexpr, CPG: tl.constexpr,
    HAS_BIAS_SP: tl.constexpr, HAS_SOLAR_SP: tl.constexpr,
    BLOCK_PIX: tl.constexpr, NUM_BLOCKS_PIX: tl.constexpr,
):
    """Sums of x and x^2 for one group of channels over 256 pixels."""
    bg = tl.program_id(0).to(tl.int64)
    pb = tl.program_id(1).to(tl.int64)
    b = bg // G
    g = bg - b * G

    offs_p = pb * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
    offs_c = tl.arange(0, 16)
    mask_c = offs_c < CPG
    c_idx = g * CPG + offs_c

    x_ptrs = X + (b * HW + offs_p[:, None]) * C + c_idx[None, :]
    v = tl.load(x_ptrs, mask=mask_c[None, :], other=0.0).to(tl.float32)
    if HAS_BIAS_SP:
        v = v + tl.load(BIAS_SP + offs_p[:, None] * C + c_idx[None, :], mask=mask_c[None, :], other=0.0).to(tl.float32)
    if HAS_SOLAR_SP:
        v = v + tl.load(SOLAR_SP + offs_p[:, None] * C + c_idx[None, :], mask=mask_c[None, :], other=0.0).to(tl.float32)

    v = tl.where(mask_c[None, :], v, 0.0)
    s1 = tl.sum(v)
    s2 = tl.sum(v * v)
    out_idx = bg * NUM_BLOCKS_PIX + pb
    tl.store(PART_SUM + out_idx, s1)
    tl.store(PART_SQ + out_idx, s2)


@triton.jit
def _group_stats_kernel(
    PART_SUM, PART_SQ, MEAN_OUT, RSTD_OUT,
    NUM_BLOCKS_PIX: tl.constexpr, TOTAL_ELEMS: tl.constexpr,
):
    """Mean and 1 / std of a group from the partial sums."""
    bg = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, NUM_BLOCKS_PIX)
    s1 = tl.sum(tl.load(PART_SUM + bg * NUM_BLOCKS_PIX + offs))
    s2 = tl.sum(tl.load(PART_SQ + bg * NUM_BLOCKS_PIX + offs))
    mean = s1 / TOTAL_ELEMS
    var = tl.maximum(s2 / TOTAL_ELEMS - mean * mean, 0.0)
    tl.store(MEAN_OUT + bg, mean)
    tl.store(RSTD_OUT + bg, tl.math.rsqrt(var + 1e-5))


@triton.jit
def _group_apply_kernel(
    X, BIAS_SP, SOLAR_SP, RES, MEAN, RSTD, GN_W, GN_B,
    OUT_UNPAD, OUT_PAD,
    H: tl.constexpr, W: tl.constexpr, HALF_W: tl.constexpr,
    C: tl.constexpr, BLOCK_C: tl.constexpr, CPG: tl.constexpr, G: tl.constexpr,
    HAS_BIAS_SP: tl.constexpr, HAS_SOLAR_SP: tl.constexpr, HAS_RES: tl.constexpr,
    WRITE_UNPAD: tl.constexpr, WRITE_PAD: tl.constexpr,
    PIX_TILE: tl.constexpr,
):
    """One thread block handles PIX_TILE pixels of a row: normalise, scale, add the residual, GELU; writes the plain and/or the padded result."""
    # Launch grid: rows x groups of PIX_TILE pixels
    brow = tl.program_id(0).to(tl.int64)
    ctile = tl.program_id(1).to(tl.int64)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    grp = offs_c // CPG

    if WRITE_PAD:
        hp = H + 2
        wp = W + 2
        b = brow // hp
        rp = brow - b * hp
        r = rp - 1
        r_interior = (r >= 0) & (r < H)
        over = (r < 0) | (r >= H)
        rs = tl.maximum(0, tl.minimum(H - 1, r))
    else:
        b = brow // H
        rs = brow - b * H
        r_interior = True
        over = False

    # Scale and shift per channel, shared by all pixels of this thread block
    mean = tl.load(MEAN + b * G + grp, mask=mask_c, other=0.0)
    rstd = tl.load(RSTD + b * G + grp, mask=mask_c, other=0.0)
    gw = tl.load(GN_W + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    gb = tl.load(GN_B + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    scale = rstd * gw
    shift = gb - mean * scale

    # the neighbouring pixels of this thread block
    for k in tl.static_range(PIX_TILE):
        col = ctile * PIX_TILE + k
        if WRITE_PAD:
            c = col - 1
            in_interior = r_interior & (c >= 0) & (c < W)
            cs_lin = c & (W - 1)
            cs = tl.where(over, cs_lin ^ HALF_W, cs_lin)
            pad_idx = (brow * (W + 2) + col) * C + offs_c
        else:
            cs = col
            in_interior = True
            pad_idx = offs_c

        sp_idx = rs * W + cs
        src_off = (b * H * W + sp_idx) * C + offs_c
        v = tl.load(X + src_off, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_BIAS_SP:
            v = v + tl.load(BIAS_SP + sp_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_SOLAR_SP:
            v = v + tl.load(SOLAR_SP + sp_idx * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        y = v * scale + shift
        if HAS_RES:
            y = y + tl.load(RES + src_off, mask=mask_c, other=0.0).to(tl.float32)
        y = _gelu(y)

        if WRITE_PAD:
            tl.store(OUT_PAD + pad_idx, y.to(OUT_PAD.dtype.element_ty), mask=mask_c)
            if WRITE_UNPAD:
                if in_interior:
                    tl.store(OUT_UNPAD + src_off, y, mask=mask_c)
        else:
            tl.store(OUT_UNPAD + src_off, y, mask=mask_c)


@torch.library.custom_op("loocas::group_norm_gelu_pad", mutates_args=())
def group_norm_gelu_pad(
    x: torch.Tensor,
    gn_w: torch.Tensor,
    gn_b: torch.Tensor,
    bias_sp: Optional[torch.Tensor],
    solar_sp: Optional[torch.Tensor],
    res: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    write_unpad: bool = False,
    write_pad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """gelu(GroupNorm(x + bias + sunlight) + residual). Returns (plain result, padded result); a result that is not asked for is empty."""
    b, h, w, c = x.shape
    g = 8
    cpg = c // g
    hw = h * w
    block_pix = 256
    num_blocks = hw // block_pix

    part_sum = torch.empty((b * g, num_blocks), device=x.device, dtype=torch.float32)
    part_sq = torch.empty((b * g, num_blocks), device=x.device, dtype=torch.float32)
    mean = torch.empty((b, g), device=x.device, dtype=torch.float32)
    rstd = torch.empty((b, g), device=x.device, dtype=torch.float32)

    has_b = bias_sp is not None
    has_s = solar_sp is not None
    has_r = res is not None
    b_t = bias_sp if has_b else x
    s_t = solar_sp if has_s else x
    r_t = res if has_r else x

    _group_sums_kernel[(b * g, num_blocks)](
        x, b_t, s_t, part_sum, part_sq,
        b, HW=hw, C=c, G=g, CPG=cpg,
        HAS_BIAS_SP=has_b, HAS_SOLAR_SP=has_s,
        BLOCK_PIX=block_pix, NUM_BLOCKS_PIX=num_blocks,
        num_warps=4,
    )
    _group_stats_kernel[(b * g,)](
        part_sum, part_sq, mean, rstd,
        NUM_BLOCKS_PIX=num_blocks, TOTAL_ELEMS=hw * cpg,
        num_warps=2,
    )

    out_unpad = torch.empty((b, h, w, c), device=x.device, dtype=torch.float32) if write_unpad else torch.empty((0,), device=x.device, dtype=torch.float32)
    out_pad = torch.empty((b, h + 2, w + 2, c), device=x.device, dtype=out_dtype) if write_pad else torch.empty((0,), device=x.device, dtype=out_dtype)

    if write_pad:
        pix_tile = 6  # 258 = 43 * 6
        grid = (b * (h + 2), (w + 2) // pix_tile)
    else:
        pix_tile = 8  # 256 = 32 * 8
        grid = (b * h, w // pix_tile)

    _group_apply_kernel[grid](
        x, b_t, s_t, r_t, mean, rstd, gn_w, gn_b,
        out_unpad, out_pad,
        H=h, W=w, HALF_W=w // 2, C=c, BLOCK_C=triton.next_power_of_2(c), CPG=cpg, G=g,
        HAS_BIAS_SP=has_b, HAS_SOLAR_SP=has_s, HAS_RES=has_r,
        WRITE_UNPAD=write_unpad, WRITE_PAD=write_pad,
        PIX_TILE=pix_tile,
        num_warps=2,
    )
    return out_unpad, out_pad


@group_norm_gelu_pad.register_fake
def _fake_group_norm_gelu_pad(x, gn_w, gn_b, bias_sp, solar_sp, res, out_dtype: torch.dtype, write_unpad: bool = False, write_pad: bool = True):
    """Shapes and types only, for torch.compile."""
    b, h, w, c = x.shape
    u = torch.empty((b, h, w, c), device=x.device, dtype=torch.float32) if write_unpad else torch.empty((0,), device=x.device, dtype=torch.float32)
    p = torch.empty((b, h + 2, w + 2, c), device=x.device, dtype=out_dtype) if write_pad else torch.empty((0,), device=x.device, dtype=out_dtype)
    return u, p


# ---- Decoder input: bilinear 2x upsampling, joined with the stem features and padded ----
@triton.jit
def _upsample_concat_pad_kernel(
    UT, F_HR, OUT,
    GH: tl.constexpr, GW: tl.constexpr, HALF_GW: tl.constexpr,
    H: tl.constexpr, W: tl.constexpr, HALF_W: tl.constexpr,
    C_DEC: tl.constexpr, C_HR: tl.constexpr,
    UT_STRIDE_TOK: tl.constexpr, UT_OFFSET: tl.constexpr,
    PIX_TILE: tl.constexpr,
):
    """One thread block writes 6 pixels of a padded row. Every pixel mixes its 4 nearest tokens with weights 9, 3, 3, 1 (over 16)."""
    brp = tl.program_id(0).to(tl.int64)
    ctile = tl.program_id(1).to(tl.int64)
    hp = H + 2
    wp = W + 2
    b = brp // hp
    rp = brp - b * hp

    r = rp - 1
    over_f = (r < 0) | (r >= H)
    rs = tl.maximum(0, tl.minimum(H - 1, r))

    ky = rs >> 1
    dy = tl.where((rs & 1) == 0, -1, 1)
    ky_n = ky + dy
    over_c = (ky_n < 0) | (ky_n >= GH)
    ky_n_cl = tl.maximum(0, tl.minimum(GH - 1, ky_n))

    ut_b = b * (GH * GW) * UT_STRIDE_TOK + UT_OFFSET
    oc_dec = tl.arange(0, 128)
    mc_dec = oc_dec < C_DEC
    oc_hr = tl.arange(0, 64)
    mc_hr = oc_hr < C_HR
    out_c = C_DEC + C_HR
    dst_row = (brp * wp + ctile * PIX_TILE) * out_c

    # the neighbouring pixels of this thread block
    for k in tl.static_range(PIX_TILE):
        cp = ctile * PIX_TILE + k
        cs_lin = (cp - 1) & (W - 1)
        cs = tl.where(over_f, cs_lin ^ HALF_W, cs_lin)

        kx = cs >> 1
        dx = tl.where((cs & 1) == 0, -1, 1)
        kx_n = (kx + dx) & (GW - 1)
        kx_pole = tl.where(over_c, kx ^ HALF_GW, kx)
        kx_n_pole = tl.where(over_c, kx_n ^ HALF_GW, kx_n)

        i00 = ut_b + (ky * GW + kx) * UT_STRIDE_TOK
        i01 = ut_b + (ky * GW + kx_n) * UT_STRIDE_TOK
        i10 = ut_b + (ky_n_cl * GW + kx_pole) * UT_STRIDE_TOK
        i11 = ut_b + (ky_n_cl * GW + kx_n_pole) * UT_STRIDE_TOK

        v00 = tl.load(UT + i00 + oc_dec, mask=mc_dec, other=0.0).to(tl.float32)
        v01 = tl.load(UT + i01 + oc_dec, mask=mc_dec, other=0.0).to(tl.float32)
        v10 = tl.load(UT + i10 + oc_dec, mask=mc_dec, other=0.0).to(tl.float32)
        v11 = tl.load(UT + i11 + oc_dec, mask=mc_dec, other=0.0).to(tl.float32)
        ut_val = 0.5625 * v00 + 0.1875 * v01 + 0.1875 * v10 + 0.0625 * v11

        dst = dst_row + k * out_c
        tl.store(OUT + dst + oc_dec, ut_val.to(OUT.dtype.element_ty), mask=mc_dec)
        f_val = tl.load(F_HR + (b * H * W + rs * W + cs) * C_HR + oc_hr, mask=mc_hr, other=0.0).to(OUT.dtype.element_ty)
        tl.store(OUT + dst + C_DEC + oc_hr, f_val, mask=mc_hr)


@torch.library.custom_op("loocas::upsample_concat_pad", mutates_args=())
def upsample_concat_pad(
    dec_head: torch.Tensor,
    f_hr: torch.Tensor,
    ut_offset: int,
    c_dec: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Upsampled decoder tokens joined with the stem features, padded: (B, H + 2, W + 2, c_dec + c_hr)."""
    b, h, w, c_hr = f_hr.shape
    gh, gw = h // 2, w // 2
    out = torch.empty((b, h + 2, w + 2, c_dec + c_hr), device=f_hr.device, dtype=out_dtype)
    pix_tile = 6
    assert (w + 2) % pix_tile == 0
    _upsample_concat_pad_kernel[(b * (h + 2), (w + 2) // pix_tile)](
        dec_head, f_hr, out,
        GH=gh, GW=gw, HALF_GW=gw // 2, H=h, W=w, HALF_W=w // 2,
        C_DEC=c_dec, C_HR=c_hr, UT_STRIDE_TOK=dec_head.shape[-1], UT_OFFSET=ut_offset,
        PIX_TILE=pix_tile,
        num_warps=4,
    )
    return out


@upsample_concat_pad.register_fake
def _fake_upsample_concat_pad(dec_head, f_hr, ut_offset: int, c_dec: int, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    b, h, w, c_hr = f_hr.shape
    return torch.empty((b, h + 2, w + 2, c_dec + c_hr), device=f_hr.device, dtype=out_dtype)


# ---- New state: old state + change, humidity kept above zero ----
@triton.jit
def _state_update_kernel(
    X_PHYS, DEC_HEAD, UOUT, D_STD, D_MEAN, HUM, OUT,
    H: tl.constexpr, W: tl.constexpr, GW: tl.constexpr,
    NV: tl.constexpr, BLOCK_C: tl.constexpr,
    DEC_STRIDE: tl.constexpr, UOUT_C: tl.constexpr,
    PIX_TILE: tl.constexpr,
):
    """One thread block handles 8 pixels: X + (coarse + fine) * D_STD + D_MEAN, with a sharp softplus for humidity."""
    br = tl.program_id(0).to(tl.int64)
    ctile = tl.program_id(1).to(tl.int64)
    b = br // H
    r = br - b * H
    ph = r >> 1
    sr = r & 1

    oc = tl.arange(0, BLOCK_C)
    mc = oc < NV
    ds = tl.load(D_STD + oc, mask=mc, other=0.0).to(tl.float32)
    dm = tl.load(D_MEAN + oc, mask=mc, other=0.0).to(tl.float32)
    is_hum = tl.load(HUM + oc, mask=mc, other=0) != 0

    row_pix = br * W + ctile * PIX_TILE
    tok_row = b * (H // 2) * GW + ph * GW

    # the neighbouring pixels of this thread block
    for k in tl.static_range(PIX_TILE):
        c = ctile * PIX_TILE + k
        pw = c >> 1
        sc = c & 1
        sub_idx = sr * 2 + sc
        pid = row_pix + k
        tok = tok_row + pw

        coarse = tl.load(DEC_HEAD + tok * DEC_STRIDE + sub_idx * NV + oc, mask=mc, other=0.0).to(tl.float32)
        fine = tl.load(UOUT + pid * UOUT_C + oc, mask=mc, other=0.0).to(tl.float32)
        xp = tl.load(X_PHYS + pid * NV + oc, mask=mc, other=0.0).to(tl.float32)

        nxt = xp + (coarse + fine) * ds + dm
        bx = 1e6 * nxt
        sp = tl.where(bx > 20.0, nxt, tl.math.log(1.0 + tl.math.exp(tl.minimum(bx, 20.0))) * 1e-6)
        nxt = tl.where(is_hum, sp, nxt)
        tl.store(OUT + pid * NV + oc, nxt, mask=mc)


@torch.library.custom_op("loocas::state_update", mutates_args=())
def state_update(
    x_phys: torch.Tensor,
    dec_head: torch.Tensor,
    uout: torch.Tensor,
    d_std: torch.Tensor,
    d_mean: torch.Tensor,
    hum_u8: torch.Tensor,
) -> torch.Tensor:
    """The next physical state (B, H, W, 69)."""
    b, h, w, nv = x_phys.shape
    out = torch.empty_like(x_phys)
    pix_tile = 8
    assert w % pix_tile == 0
    _state_update_kernel[(b * h, w // pix_tile)](
        x_phys, dec_head, uout, d_std, d_mean, hum_u8, out,
        H=h, W=w, GW=w // 2, NV=nv, BLOCK_C=triton.next_power_of_2(nv),
        DEC_STRIDE=dec_head.shape[-1], UOUT_C=uout.shape[-1], PIX_TILE=pix_tile,
        num_warps=2,
    )
    return out


@state_update.register_fake
def _fake_state_update(x_phys, dec_head, uout, d_std, d_mean, hum_u8):
    """Shapes and types only, for torch.compile."""
    return torch.empty_like(x_phys)


# ---- The state at full resolution: tokens in, 7x7 filters with LayerNorm, channel mixing, tokens out ----
@triton.jit
def _grid_enter_kernel(G, UP, OUT, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, TILE_C: tl.constexpr, PIX_TILE: tl.constexpr):
    """One thread block handles PIX_TILE pixels of a row and TILE_C channels: G + the part of the token that belongs to the pixel."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * PIX_TILE + tl.arange(0, PIX_TILE)
    c = tl.program_id(2) * TILE_C + tl.arange(0, TILE_C)
    b = row // H
    r = row - b * H
    token = (b * (H // 2) + (r >> 1)) * (W // 2) + (col >> 1)
    part = (r & 1) * 2 + (col & 1)
    at = (row * W + col)[:, None] * C + c[None, :]
    x = tl.load(G + at) + tl.load(UP + (token * 4 + part)[:, None] * C + c[None, :]).to(tl.float32)
    tl.store(OUT + at, x)


@torch.library.custom_op("loocas::grid_enter", mutates_args=())
def grid_enter(grid: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """grid (B, H, W, C) + tokens (B, N, 4 * C), whose features are ordered by pixel of the 2x2 patch and then by channel."""
    b, h, w, c = grid.shape
    out = torch.empty_like(grid)
    _grid_enter_kernel[(b * h, w // 16, c // 64)](grid, up, out, H=h, W=w, C=c, TILE_C=64, PIX_TILE=16, num_warps=4)
    return out


@grid_enter.register_fake
def _fake_grid_enter(grid, up):
    """Shapes and types only, for torch.compile."""
    return torch.empty_like(grid)


@triton.jit
def _filter_norm_kernel(
    X, WEIGHT, OUT,
    H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, TILE_C: tl.constexpr, ROWS: tl.constexpr, COLUMNS: tl.constexpr,
):
    """One thread block handles a patch of ROWS x COLUMNS pixels and all channels: a 7x7 filter for every channel, then LayerNorm over the channels.

    Neighbouring pixels share most of their neighbours, so a patch reads little from slow memory. A row beyond a pole is the nearest row on
    the other side of the globe, shifted by half a circle. C = 3 * TILE_C."""
    patch_row = tl.program_id(0).to(tl.int64)
    pixels = tl.arange(0, ROWS * COLUMNS)
    b = patch_row // (H // ROWS)
    r = (patch_row - b * (H // ROWS)) * ROWS + pixels // COLUMNS
    col = tl.program_id(1) * COLUMNS + pixels % COLUMNS
    offs = tl.arange(0, TILE_C)

    y0 = tl.zeros([ROWS * COLUMNS, TILE_C], dtype=tl.float32)
    y1 = tl.zeros([ROWS * COLUMNS, TILE_C], dtype=tl.float32)
    y2 = tl.zeros([ROWS * COLUMNS, TILE_C], dtype=tl.float32)
    # the 49 neighbours
    for i in tl.static_range(7):
        q = r + i - 3
        south, north = q < 0, q >= H
        line = tl.where(south, -1 - q, tl.where(north, 2 * H - 1 - q, q))
        turn = tl.where(south | north, W // 2, 0)
        for j in tl.static_range(7):
            at = (((b * H + line) * W + ((col + j - 3 + turn) & (W - 1))) * C)[:, None] + offs[None, :]
            w = WEIGHT + (i * 7 + j) * C + offs
            y0 += tl.load(w)[None, :] * tl.load(X + at).to(tl.float32)
            y1 += tl.load(w + TILE_C)[None, :] * tl.load(X + at + TILE_C).to(tl.float32)
            y2 += tl.load(w + 2 * TILE_C)[None, :] * tl.load(X + at + 2 * TILE_C).to(tl.float32)
    mean = ((tl.sum(y0, axis=1) + tl.sum(y1, axis=1) + tl.sum(y2, axis=1)) / C)[:, None]
    y0, y1, y2 = y0 - mean, y1 - mean, y2 - mean
    rstd = tl.math.rsqrt((tl.sum(y0 * y0, axis=1) + tl.sum(y1 * y1, axis=1) + tl.sum(y2 * y2, axis=1)) / C + 1e-6)[:, None]
    at = (((b * H + r) * W + col) * C)[:, None] + offs[None, :]
    tl.store(OUT + at, (y0 * rstd).to(OUT.dtype.element_ty))
    tl.store(OUT + at + TILE_C, (y1 * rstd).to(OUT.dtype.element_ty))
    tl.store(OUT + at + 2 * TILE_C, (y2 * rstd).to(OUT.dtype.element_ty))


@torch.library.custom_op("loocas::filter_norm", mutates_args=())
def filter_norm(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """LayerNorm(7x7 depthwise convolution on the sphere). x: (B, H, W, C); weight: (49, C) in float32."""
    b, h, w, c = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    _filter_norm_kernel[(b * h // 4, w // 16)](x, weight, out, H=h, W=w, C=c, TILE_C=c // 3, ROWS=4, COLUMNS=16, num_warps=8)
    return out


@filter_norm.register_fake
def _fake_filter_norm(x, weight, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    return torch.empty(x.shape, device=x.device, dtype=out_dtype)


@triton.jit
def _mix_channels_kernel(
    X, Y, W1, B1, W2, B2, OUT, LOW,
    C: tl.constexpr, HIDDEN: tl.constexpr, TILE_C: tl.constexpr, TILE_H: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """One thread block handles BLOCK_M pixels: X + W2 gelu(W1 Y + B1) + B2. The wide features in the middle never leave the registers. C = 3 * TILE_C."""
    pixel = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs = tl.arange(0, TILE_C)
    at = pixel[:, None] * C + offs[None, :]
    y0, y1, y2 = tl.load(Y + at), tl.load(Y + at + TILE_C), tl.load(Y + at + 2 * TILE_C)
    o0 = tl.zeros([BLOCK_M, TILE_C], dtype=tl.float32)
    o1 = tl.zeros([BLOCK_M, TILE_C], dtype=tl.float32)
    o2 = tl.zeros([BLOCK_M, TILE_C], dtype=tl.float32)
    hidden = tl.arange(0, TILE_H)
    # groups of features in the middle; "ieee": in float32, Triton would otherwise shorten the inputs to 10 bits
    for h0 in range(0, HIDDEN, TILE_H):
        w = (h0 + hidden)[None, :] + offs[:, None] * HIDDEN                       # both matrices are stored as (C, HIDDEN)
        m = tl.dot(y0, tl.load(W1 + w), input_precision="ieee")
        m = tl.dot(y1, tl.load(W1 + w + TILE_C * HIDDEN), m, input_precision="ieee")
        m = tl.dot(y2, tl.load(W1 + w + 2 * TILE_C * HIDDEN), m, input_precision="ieee")
        m = _gelu(m + tl.load(B1 + h0 + hidden)[None, :]).to(Y.dtype.element_ty)
        o0 = tl.dot(m, tl.trans(tl.load(W2 + w)), o0, input_precision="ieee")
        o1 = tl.dot(m, tl.trans(tl.load(W2 + w + TILE_C * HIDDEN)), o1, input_precision="ieee")
        o2 = tl.dot(m, tl.trans(tl.load(W2 + w + 2 * TILE_C * HIDDEN)), o2, input_precision="ieee")
    o0 += tl.load(X + at) + tl.load(B2 + offs)[None, :]
    o1 += tl.load(X + at + TILE_C) + tl.load(B2 + TILE_C + offs)[None, :]
    o2 += tl.load(X + at + 2 * TILE_C) + tl.load(B2 + 2 * TILE_C + offs)[None, :]
    tl.store(OUT + at, o0)
    tl.store(OUT + at + TILE_C, o1)
    tl.store(OUT + at + 2 * TILE_C, o2)
    tl.store(LOW + at, o0.to(LOW.dtype.element_ty))
    tl.store(LOW + at + TILE_C, o1.to(LOW.dtype.element_ty))
    tl.store(LOW + at + 2 * TILE_C, o2.to(LOW.dtype.element_ty))


@torch.library.custom_op("loocas::mix_channels", mutates_args=())
def mix_channels(x: torch.Tensor, y: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(x + w2 gelu(w1 y + b1) + b2 in float32, the same in the precision of y). w1, w2: (C, hidden); b1, b2 in float32."""
    b, h, w, c = x.shape
    out, low = torch.empty_like(x), torch.empty_like(y)
    _mix_channels_kernel[(b * h * w // 64,)](x, y, w1, b1, w2, b2, out, low, C=c, HIDDEN=w1.shape[1], TILE_C=c // 3, TILE_H=64, BLOCK_M=64, num_warps=4, num_stages=2)
    return out, low


@mix_channels.register_fake
def _fake_mix_channels(x, y, w1, b1, w2, b2):
    """Shapes and types only, for torch.compile."""
    return torch.empty_like(x), torch.empty_like(y)


@triton.jit
def _grid_leave_kernel(X, OUT, TOKENS, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, BLOCK_C: tl.constexpr):
    """One thread block per pixel: RMS norm, written as a pixel and as a part of its token."""
    pid = tl.program_id(0).to(tl.int64)
    row, col = pid // W, pid % W
    b = row // H
    r = row - b * H
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    x = tl.load(X + pid * C + offs, mask=mask, other=0.0)
    x = x * tl.math.rsqrt(tl.sum(x * x, axis=0) / C + 1e-6)
    tl.store(OUT + pid * C + offs, x, mask=mask)
    token = (b * (H // 2) + (r >> 1)) * (W // 2) + (col >> 1)
    tl.store(TOKENS + (token * 4 + (r & 1) * 2 + (col & 1)) * C + offs, x.to(TOKENS.dtype.element_ty), mask=mask)


@torch.library.custom_op("loocas::grid_leave", mutates_args=())
def grid_leave(x: torch.Tensor, out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """(RMS norm of x, the same as tokens (B, N, 4 * C)) in the order of `grid_enter`."""
    b, h, w, c = x.shape
    out, tokens = torch.empty_like(x), torch.empty((b, h * w // 4, 4 * c), device=x.device, dtype=out_dtype)
    _grid_leave_kernel[(b * h * w,)](x, out, tokens, H=h, W=w, C=c, BLOCK_C=triton.next_power_of_2(c), num_warps=2)
    return out, tokens


@grid_leave.register_fake
def _fake_grid_leave(x, out_dtype: torch.dtype):
    """Shapes and types only, for torch.compile."""
    b, h, w, c = x.shape
    return torch.empty_like(x), torch.empty((b, h * w // 4, 4 * c), device=x.device, dtype=out_dtype)
