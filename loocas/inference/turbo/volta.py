"""Attention for V100 GPUs, written in CUDA C++, because Triton cannot use the Tensor Cores of this older generation.

The kernel is compiled with `nvcc` the first time it is needed and kept in ~/.cache/loocas (change with LOOCAS_CACHE). The idea of
computing attention in tiles that fit into fast memory is FlashAttention (https://arxiv.org/abs/2205.14135). The code is our own.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch

SOURCE = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>

using namespace nvcuda;

// softmax(Q K^T) V for 32 features per head in fp16. Q already holds the factor log2(e) / sqrt(32), so exp becomes exp2.
// Each of the WARPS warps handles 32 queries; BN keys and values are processed at a time. s*_b, s*_h, s*_n: strides.
template <int WARPS, int BN>
__global__ void __launch_bounds__(WARPS * 32)
volta_attention(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int64_t sq_b, int64_t sq_h, int64_t sq_n,
    int64_t sk_b, int64_t sk_h, int64_t sk_n,
    int64_t sv_b, int64_t sv_h, int64_t sv_n,
    int64_t so_b, int64_t so_h, int64_t so_n,
    int N, int H
) {
    constexpr int BM = WARPS * 32;
    constexpr int D = 32;
    constexpr int D_PAD = 40;
    constexpr int BN_PAD_S = BN + 4; // 16B aligned, odd mult of 4 -> 0 bank conflicts
    constexpr int BN_PAD_P = BN + 8; // 16B aligned, ldm % 8 == 0 required by WMMA
    constexpr int HALF_BN = BN / 2;

    const int m0 = blockIdx.x * BM;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int THREADS = WARPS * 32;

    const half* Q_bh = Q + b * sq_b + h * sq_h;
    const half* K_bh = K + b * sk_b + h * sk_h;
    const half* V_bh = V + b * sv_b + h * sv_h;
    half* O_bh = O + b * so_b + h * so_h;

    extern __shared__ char smem_raw[];
    half* sK0 = reinterpret_cast<half*>(smem_raw);
    half* sV0 = sK0 + BN * D_PAD;
    half* sK1 = sV0 + BN * D_PAD;
    half* sV1 = sK1 + BN * D_PAD;
    float* sS = reinterpret_cast<float*>(sV1 + BN * D_PAD);
    half* sP = reinterpret_cast<half*>(sS + WARPS * 16 * BN_PAD_S);

    // Queries: through shared memory into registers, 32 rows per warp
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[2][2];
    {
        constexpr int CHUNK_ROWS = (BN >= 64) ? 64 : 32;
        constexpr int N_PASSES = BM / CHUNK_ROWS;
        constexpr int Q_CHUNKS = (CHUNK_ROWS * D) / 8;
        #pragma unroll
        for (int pass = 0; pass < N_PASSES; ++pass) {
            int r_base = pass * CHUNK_ROWS;
            #pragma unroll
            for (int idx = tid; idx < Q_CHUNKS; idx += THREADS) {
                int r = idx >> 2;
                int chk = idx & 3;
                reinterpret_cast<int4*>(sK0 + r * D_PAD)[chk] =
                    reinterpret_cast<const int4*>(Q_bh + (int64_t)(m0 + r_base + r) * sq_n)[chk];
            }
            __syncthreads();
            #pragma unroll
            for (int qt = 0; qt < 2; ++qt) {
                int wr = warp_id * 32 + qt * 16;
                if (wr >= r_base && wr < r_base + CHUNK_ROWS) {
                    int lr = wr - r_base;
                    wmma::load_matrix_sync(q_frag[qt][0], sK0 + lr * D_PAD + 0, D_PAD);
                    wmma::load_matrix_sync(q_frag[qt][1], sK0 + lr * D_PAD + 16, D_PAD);
                }
            }
            __syncthreads();
        }
    }

    const int w_row = lane >> 1;
    const int w_half = lane & 1;
    const int w_s_row = warp_id * 16 + w_row;

    // The weighted sums of V stay in Tensor Core registers
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[2][2];
    #pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
        wmma::fill_fragment(o_frag[qt][0], 0.0f);
        wmma::fill_fragment(o_frag[qt][1], 0.0f);
    }
    float m_max[2] = {-1e30f, -1e30f};
    float l_sum[2] = {0.0f, 0.0f};

    constexpr int KV_CHUNKS = (BN * D) / 8;
    const int n_tiles = N / BN;

    // First tile of keys and values
    #pragma unroll
    for (int idx = tid; idx < KV_CHUNKS; idx += THREADS) {
        int r = idx >> 2;
        int chk = idx & 3;
        reinterpret_cast<int4*>(sK0 + r * D_PAD)[chk] = reinterpret_cast<const int4*>(K_bh + (int64_t)r * sk_n)[chk];
        reinterpret_cast<int4*>(sV0 + r * D_PAD)[chk] = reinterpret_cast<const int4*>(V_bh + (int64_t)r * sv_n)[chk];
    }
    __syncthreads();

    // All keys and values, one tile after the other. While one tile is used, the next one is loaded.
    for (int tile = 0; tile < n_tiles; ++tile) {
        half* curK = (tile & 1) ? sK1 : sK0;
        half* curV = (tile & 1) ? sV1 : sV0;
        half* nxtK = (tile & 1) ? sK0 : sK1;
        half* nxtV = (tile & 1) ? sV0 : sV1;

        #pragma unroll
        for (int qt = 0; qt < 2; ++qt) {
            #pragma unroll
            for (int nb = 0; nb < BN; nb += 16) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
                wmma::fill_fragment(acc_s, 0.0f);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, curK + nb * D_PAD + 0, D_PAD);
                wmma::mma_sync(acc_s, q_frag[qt][0], k_frag, acc_s);
                wmma::load_matrix_sync(k_frag, curK + nb * D_PAD + 16, D_PAD);
                wmma::mma_sync(acc_s, q_frag[qt][1], k_frag, acc_s);
                wmma::store_matrix_sync(sS + (warp_id * 16) * BN_PAD_S + nb, acc_s, BN_PAD_S, wmma::mem_row_major);
            }
            __syncwarp();

            float s_reg[HALF_BN];
            float local_max = -1e30f;
            const float2* s_row2 = reinterpret_cast<const float2*>(sS + w_s_row * BN_PAD_S + w_half * HALF_BN);
            #pragma unroll
            for (int j = 0; j < HALF_BN / 2; ++j) {
                float2 v2 = s_row2[j];
                s_reg[2 * j] = v2.x;
                s_reg[2 * j + 1] = v2.y;
                local_max = fmaxf(local_max, fmaxf(v2.x, v2.y));
            }
            float tile_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));

            float m_new = m_max[qt];
            if (tile == 0) {
                m_new = tile_max;
                m_max[qt] = tile_max;
            } else {
                // The exponentials are relative to the largest score so far. Rescale only if a new score exceeds it by more than 8
                // (2^8 = 256, far below the fp16 limit of 65504); this happens in less than 1% of the tiles.
                bool need_up = (tile_max > m_new + 8.0f);
                if (__ballot_sync(0xffffffff, need_up) != 0) {
                    float shrink = 1.0f;
                    if (need_up) {
                        m_new = tile_max;
                        shrink = exp2f(m_max[qt] - m_new);
                        m_max[qt] = m_new;
                        l_sum[qt] *= shrink;
                    }
                    wmma::store_matrix_sync(sS + (warp_id * 16) * BN_PAD_S + 0, o_frag[qt][0], BN_PAD_S, wmma::mem_row_major);
                    wmma::store_matrix_sync(sS + (warp_id * 16) * BN_PAD_S + 16, o_frag[qt][1], BN_PAD_S, wmma::mem_row_major);
                    __syncwarp();
                    if (need_up) {
                        float2* o_row2 = reinterpret_cast<float2*>(sS + w_s_row * BN_PAD_S + w_half * 16);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float2 v2 = o_row2[j];
                            v2.x *= shrink;
                            v2.y *= shrink;
                            o_row2[j] = v2;
                        }
                    }
                    __syncwarp();
                    wmma::load_matrix_sync(o_frag[qt][0], sS + (warp_id * 16) * BN_PAD_S + 0, BN_PAD_S, wmma::mem_row_major);
                    wmma::load_matrix_sync(o_frag[qt][1], sS + (warp_id * 16) * BN_PAD_S + 16, BN_PAD_S, wmma::mem_row_major);
                }
            }

            float local_sum = 0.0f;
            half2* p_row2 = reinterpret_cast<half2*>(sP + w_s_row * BN_PAD_P + w_half * HALF_BN);
            #pragma unroll
            for (int j = 0; j < HALF_BN / 2; ++j) {
                float p0, p1;
                p0 = exp2f(s_reg[2 * j] - m_new);
                p1 = exp2f(s_reg[2 * j + 1] - m_new);
                local_sum += p0 + p1;
                p_row2[j] = __floats2half2_rn(p0, p1);
            }
            float tile_sum = local_sum + __shfl_xor_sync(0xffffffff, local_sum, 1);
            l_sum[qt] += tile_sum;
            __syncwarp();

            #pragma unroll
            for (int nb = 0; nb < BN; nb += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, sP + (warp_id * 16) * BN_PAD_P + nb, BN_PAD_P);
                wmma::load_matrix_sync(v_frag, curV + nb * D_PAD + 0, D_PAD);
                wmma::mma_sync(o_frag[qt][0], p_frag, v_frag, o_frag[qt][0]);
                wmma::load_matrix_sync(v_frag, curV + nb * D_PAD + 16, D_PAD);
                wmma::mma_sync(o_frag[qt][1], p_frag, v_frag, o_frag[qt][1]);
            }
        }

        if (tile + 1 < n_tiles) {
            int n_base = (tile + 1) * BN;
            #pragma unroll
            for (int idx = tid; idx < KV_CHUNKS; idx += THREADS) {
                int r = idx >> 2;
                int chk = idx & 3;
                reinterpret_cast<int4*>(nxtK + r * D_PAD)[chk] = reinterpret_cast<const int4*>(K_bh + (int64_t)(n_base + r) * sk_n)[chk];
                reinterpret_cast<int4*>(nxtV + r * D_PAD)[chk] = reinterpret_cast<const int4*>(V_bh + (int64_t)(n_base + r) * sv_n)[chk];
            }
        }
        __syncthreads();
    }

    // Divide by the sum of the weights and store
    #pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
        wmma::store_matrix_sync(sS + (warp_id * 16) * BN_PAD_S + 0, o_frag[qt][0], BN_PAD_S, wmma::mem_row_major);
        wmma::store_matrix_sync(sS + (warp_id * 16) * BN_PAD_S + 16, o_frag[qt][1], BN_PAD_S, wmma::mem_row_major);
        __syncwarp();
        float inv_l = 1.0f / l_sum[qt];
        const float2* o_in2 = reinterpret_cast<const float2*>(sS + w_s_row * BN_PAD_S + w_half * 16);
        half2* o_row2 = reinterpret_cast<half2*>(sP + w_s_row * D_PAD + w_half * 16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 v2 = o_in2[j];
            o_row2[j] = __floats2half2_rn(v2.x * inv_l, v2.y * inv_l);
        }
        __syncwarp();
        int r_base = m0 + warp_id * 32 + qt * 16;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = lane + iter * 32;
            int r = idx >> 2;
            int chk = idx & 3;
            reinterpret_cast<int4*>(O_bh + (int64_t)(r_base + r) * so_n)[chk] =
                reinterpret_cast<const int4*>(sP + (warp_id * 16 + r) * D_PAD)[chk];
        }
        __syncwarp();
    }
}

extern "C" int launch_volta_attention(
    const void* Q, const void* K, const void* V, void* O,
    int64_t sq_b, int64_t sq_h, int64_t sq_n, int64_t sk_b, int64_t sk_h, int64_t sk_n,
    int64_t sv_b, int64_t sv_h, int64_t sv_n, int64_t so_b, int64_t so_h, int64_t so_n,
    int B, int H, int N, void* stream
) {
    constexpr int WARPS = 8, BN = 32;
    size_t smem = (size_t)4 * BN * 40 * sizeof(half) + (size_t)WARPS * 16 * (BN + 4) * sizeof(float) + (size_t)WARPS * 16 * (BN + 8) * sizeof(half);
    volta_attention<WARPS, BN><<<dim3(N / (WARPS * 32), B * H), dim3(WARPS * 32), smem, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(Q), reinterpret_cast<const half*>(K), reinterpret_cast<const half*>(V), reinterpret_cast<half*>(O),
        sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, so_b, so_h, so_n, N, H);
    return static_cast<int>(cudaGetLastError());
}
'''


@functools.lru_cache(None)
def library() -> ctypes.CDLL:
    """Compile the kernel, or find the compiled file, and load it."""
    nvcc = shutil.which("nvcc")
    folder = Path(os.environ.get("LOOCAS_CACHE", Path.home() / ".cache" / "loocas"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"volta_{hashlib.sha256(SOURCE.encode()).hexdigest()[:16]}.so"
    if not path.exists():
        if nvcc is None:
            raise RuntimeError("the turbo engine on a V100 needs the CUDA compiler `nvcc`; use engine='standard' instead")
        source, built = path.with_suffix(f".{os.getpid()}.cu"), path.with_suffix(f".{os.getpid()}.so")
        source.write_text(SOURCE)
        run = subprocess.run([nvcc, "-O3", "--use_fast_math", "-std=c++17", "-arch=sm_70", "-shared", "-Xcompiler", "-fPIC", str(source), "-o", str(built)], capture_output=True, text=True)
        source.unlink()
        if run.returncode:
            raise RuntimeError(f"nvcc failed:\n{run.stdout}\n{run.stderr}")
        built.replace(path)
    lib = ctypes.CDLL(str(path))
    lib.launch_volta_attention.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 12 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_volta_attention.restype = ctypes.c_int
    return lib


@torch.library.custom_op("loocas::volta_attention", mutates_args=())
def volta_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention in fp16. q, k, v: (B, heads, N, 32) -> (B, N, heads, 32)."""
    b, h, n, d = q.shape
    out = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
    strides = [s for x in (q, k, v) for s in (x.stride(0), x.stride(1), x.stride(2))] + [out.stride(0), out.stride(2), out.stride(1)]
    stream = torch.cuda.current_stream(q.device).cuda_stream
    error = library().launch_volta_attention(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), *strides, b, h, n, stream)
    if error:
        raise RuntimeError(f"CUDA error {error} in the V100 attention kernel")
    return out


@volta_attention.register_fake
def _fake_volta_attention(q, k, v):
    """Shapes and types only, for torch.compile."""
    b, h, n, d = q.shape
    return torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
