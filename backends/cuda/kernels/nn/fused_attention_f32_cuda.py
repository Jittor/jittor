"""Memory-efficient float32 attention as a CUDA ``nn.fused_attention`` kernel.

cuDNN's fused attention (``cudnn_attention_cuda.py``) is float16/bfloat16 only,
and float32 attention built from matmuls writes the whole ``[..., Lq, Lk]``
score matrix and its softmax to device memory: a 4096-token SD1.5 attention
call with its backward held 2 GiB and took 15 ms. PyTorch answers float32 with
its memory-efficient kernel, which computes the softmax a tile of keys at a
time and never stores the scores. This is that algorithm (FlashAttention-2):

forward
    A block owns 64 queries. It walks the keys a tile at a time, keeping for
    each query a running maximum, a running sum and the weighted values, all
    rescaled whenever the maximum moves. It writes the output, row maximum
    and inverse exponential sum per query.
backward
    A block owns a tile of keys. It walks the queries a tile at a time,
    rebuilds the probabilities from those row statistics, accumulates the key and
    value gradients in registers, and adds its share of each query gradient
    into global memory. Its per-row softmax term, ``sum_k p_k * dP_k``, is the
    same number as ``dO . O``; only on a row whose mass sits on one key does the
    float32 rounding of ``O`` swallow the result, so only those rows pay for the
    reconstruction.

Supports head dimensions up to 128, causal (top-left aligned, as the
composite path builds it) or not, with an optional boolean or additive float
``attn_mask`` broadcast to ``[batch, heads, queries, keys]``, as PyTorch
accepts it, and dropout drawn inside the kernels (the backward draws it
again). A mask that needs a gradient declines.
"""

from functools import lru_cache
from pathlib import Path
import weakref

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.flags import _output_requires_grad
from jittor._runtime.dispatch import register_kernel

_MAX_HEAD_DIM = 128
#: Below this many blocks a forward grid leaves SMs idle; see `_forward`.
_SM_BLOCKS = 128
#: A row recomputes its softmax term when ``1 / sum_k exp(score_k - max)``
#: exceeds this, i.e. when the row's mass is spread over fewer than two keys.
_RECOMPUTE_INV_ABOVE = 0.5

_KERNELS = r"""
#include <cfloat>
#include <curand_kernel.h>

namespace mea {

// Where row `row` of (batch, head) `bh` of a q/k/v-shaped tensor starts: dense
// [b, h, s, d], or [b, s, h, d] -- what a projection reshaped into heads is
// before its transpose(1, 2) runs, which the kernels read in place.
//
// Resolved once per block (`of`), not per element: an address taken through
// `at(bh, r)` inside the tile loads paid a division by `heads` and three 64-bit
// multiplies per element, which halved both kernels -- the backward on
// Qwen3-0.6B training went 26.0 -> 51.1 ms a step.
//
// `group` query heads share one head of this tensor: grouped-query attention
// reads key/value head `h / group` for query head `h` in place, where the
// composite path first copied every key and value head `group` times -- and
// kept the copies for the backward. `heads` is always the query's head count,
// the one the grid's (batch, head) index `bh` is made of.
struct Rows {
    int heads;
    long long batch, head, row;
    int group = 1;
    __device__ __forceinline__ long long base(int bh) const {
        return (bh / heads) * batch + ((bh % heads) / group) * head;
    }
};

// One (batch, head) of a q/k/v-shaped tensor: its first element and the
// distance between rows, which fits an int (it is at most heads * dim).
template <typename T>
struct RowPtr {
    T* p;
    int stride;
    __device__ __forceinline__ RowPtr(T* data, const Rows& rows, int bh)
        : p(data + rows.base(bh)), stride((int)rows.row) {}
    __device__ __forceinline__ T* operator[](int r) const {
        return p + (size_t)r * stride;
    }
};

// Dropout on the probabilities, drawn where they are used: four keys of one
// query row from one Philox call keyed by the call's seed, so the backward
// draws the same bits again rather than storing them. `keep` is 1 - p.
struct Dropout {
    const int* seed;
    float keep;
    __device__ __forceinline__ void mask(int bh, int row, int col4, float (&z)[4]) const {
        uint4 counter = make_uint4((unsigned)col4, (unsigned)row, (unsigned)bh, 0u);
        uint2 key = make_uint2((unsigned)seed[0], (unsigned)seed[1]);
        uint4 bits = curand_Philox4x32_10(counter, key);
        const float threshold = keep * 4294967296.0f;
        const float scale = 1.f / keep;
        z[0] = (float)bits.x < threshold ? scale : 0.f;
        z[1] = (float)bits.y < threshold ? scale : 0.f;
        z[2] = (float)bits.z < threshold ? scale : 0.f;
        z[3] = (float)bits.w < threshold ? scale : 0.f;
    }
};

// The mask of one (batch, head), broadcast by zero strides: MASK is 0 for
// none, 1 for a boolean one (false drops the key) and 2 for an additive float
// bias, PyTorch's two forms of `attn_mask`.
struct Mask {
    const void* data;
    int heads;
    long long batch_stride, head_stride, row_stride, col_stride;
    const float* column_bias = nullptr;
    int key_height = 0;
    __device__ __forceinline__ long long base(int bh) const {
        return (long long)(bh / heads) * batch_stride + (long long)(bh % heads) * head_stride;
    }
};

template <int MASK>
__device__ __forceinline__ float masked(float s, const Mask& mask, long long at) {
    if (MASK == 1) return static_cast<const bool*>(mask.data)[at] ? s : -INFINITY;
    if (MASK == 2) return s + static_cast<const float*>(mask.data)[at];
    return s;
}

// An additive mask's values for four consecutive keys of one row, fetched
// before the scores they are added to are computed: one 16-byte load where the
// row is dense and aligned, as a [b, 1, l, l] or [b, 1, 1, l] mask is. Read an
// element at a time inside the score loop, BERT-base's mask added 53 us to
// each 264 us backward call and 11 to each 122 us forward one.
__device__ __forceinline__ void bias4(const Mask& mask, long long row_at, int col, int lk,
                                      float (&out)[4]) {
    const float* p = static_cast<const float*>(mask.data) + row_at + col * mask.col_stride;
    if (mask.col_stride == 1 && col + 3 < lk && (reinterpret_cast<size_t>(p) & 15) == 0) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
        return;
    }
    #pragma unroll
    for (int c = 0; c < 4; c++) out[c] = col + c < lk ? p[c * mask.col_stride] : 0.f;
}

template <int KEY_WIDTH>
__device__ __forceinline__ void factorized_bias4(const Mask& mask, long long row,
                                                 int col, int lk, float (&out)[4]) {
    const float* height = static_cast<const float*>(mask.data) + row * mask.key_height;
    const float* width = mask.column_bias + row * KEY_WIDTH;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int key = col + c;
        out[c] = key < lk ? height[key / KEY_WIDTH] + width[key % KEY_WIDTH] : 0.f;
    }
}

// The per-row softmax term of the query gradient: sum_k p_k * dP_k, which the
// caller already has as dO . O. Recomputing it from dP only pays off where
// that product loses precision -- a row nearly one-hot has p_1 ~ 1 and the
// remaining mass rounds away inside the float32 output, taking the Q/K
// gradient with it. Every other row takes the caller's value, so a training
// step no longer walks the score matrix once per layer just to rebuild a
// number it already computed; BERT-large's backward was 136 of its 172 ms
// here. Only one double per query is stored, never a score matrix.
// Pack short rows into a block. The diffuse rows then have one active lane
// per warp, while a peaked short row can do its reduction within its warp.
constexpr int ROW_DELTA_THREADS = 256;
constexpr int ROW_DELTA_WARPS = ROW_DELTA_THREADS / 32;

template <int D, bool CAUSAL, int MASK, bool DROPOUT, int ROW_THREADS>
__global__ void row_delta(const float* q, const float* k, const float* v,
        const float* dout, const float* normalizer, const double* approximate,
        double* delta, int lq, int lk, float scale, float recompute_inv,
        Mask mask, Rows ql, Rows kl, Rows vl, Dropout dropout) {
    constexpr int rows_per_block = ROW_DELTA_THREADS / ROW_THREADS;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / ROW_THREADS;
    if (row >= lq) return;
    const int bh = blockIdx.y, tid = threadIdx.x % ROW_THREADS;
    const size_t index = ((size_t)bh * lq + row) * 2;
    const float top = normalizer[index], inv = normalizer[index + 1];
    if (!(inv > recompute_inv)) {
        if (tid == 0) delta[(size_t)bh * lq + row] = approximate[(size_t)bh * lq + row];
        return;
    }
    const RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh),
        dob(dout, ql, bh);
    const long long mask_base = MASK ? mask.base(bh) : 0;
    double weighted = 0., total = 0.;
    for (int col = tid; col < lk; col += ROW_THREADS) {
        if (CAUSAL && col > row) continue;
        float score = 0.f, dp = 0.f;
        #pragma unroll 4
        for (int d = 0; d < D; d++) {
            // Recompute the same FP32 dot products the tiled kernels use.
            score = fmaf(__fmul_rn(qb[row][d], scale), kb[col][d], score);
            dp = fmaf(dob[row][d], vb[col][d], dp);
        }
        if (MASK) score = masked<MASK>(score, mask, mask_base
            + row * mask.row_stride + col * mask.col_stride);
        const float p = score == -INFINITY ? 0.f : __expf(score - top) * inv;
        if (DROPOUT) {
            float z[4];
            dropout.mask(bh, row, col >> 2, z);
            dp *= z[col & 3];
        }
        weighted += (double)p * (double)dp;
        total += (double)p;
    }
    for (int offset = 16; offset; offset >>= 1) {
        weighted += __shfl_down_sync(0xffffffffu, weighted, offset);
        total += __shfl_down_sync(0xffffffffu, total, offset);
    }
    if constexpr (rows_per_block == 1) {
        __shared__ double sums[2][ROW_DELTA_WARPS];
        if ((tid & 31) == 0) {
            sums[0][tid / 32] = weighted;
            sums[1][tid / 32] = total;
        }
        __syncthreads();
        if (tid == 0) {
            #pragma unroll
            for (int warp = 1; warp < ROW_DELTA_WARPS; warp++) {
                weighted += sums[0][warp];
                total += sums[1][warp];
            }
        }
    }
    // Normalize the reconstructed probabilities' small float32 rounding error.
    if (tid == 0) delta[(size_t)bh * lq + row] = total > 0. ? weighted / total : 0.;
}

} // namespace mea

// The forward, register-tiled. 256 threads as 16 row groups x 16 lanes; a
// thread holds RPT query rows x 4 keys of a score tile and RPT rows x D/16
// output columns. Q and K sit in shared memory transposed, [D][rows], so a
// thread reads its RPT queries and its 4 keys at one depth as one float4 each:
// two loads per 16 multiply-adds, where the kernel this replaced made eight
// scalar ones -- 16.2 ms of a Qwen3-0.6B training step's forward, now 9.6.
// The probabilities go through shared memory transposed as well, so the P.V
// loop reads a key's RPT probabilities as one float4.
namespace mea_fwd {

constexpr int THREADS = 256;

__device__ __forceinline__ float lanes16_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    return fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
}

__device__ __forceinline__ float lanes16_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v + __shfl_xor_sync(0xffffffff, v, 1);
}

// What the mask leaves of a ROWS x COLS tile, the same answer in every thread
// of the block: 0 nothing, 1 some of it, 2 all of it. A tile hidden whole is
// skipped, and a boolean mask is not read inside a tile it shows whole -- so
// an explicit causal mask, as Transformers builds one under compilation, costs
// what `is_causal` does: before, the kernel declined it, and every [L, L]
// score matrix was written out instead.
template <int MASK, bool CAUSAL, int ROWS, int COLS>
__device__ __forceinline__ int tile_visibility(const mea::Mask& mask, long long base, int r0,
                                               int c0, int lq, int lk) {
    bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
    if (MASK == 2 && mask.row_stride == 0 && mask.col_stride == 1) {
        if (threadIdx.x < COLS) {
            const int col = c0 + threadIdx.x;
            if (col < lk && (!CAUSAL || col <= min(lq - 1, r0 + ROWS - 1))) {
                const float v = static_cast<const float*>(mask.data)[base + col];
                any_non_neginf = (v != -INFINITY);
                any_non_sentinel = !(v <= -1e38f);
                all_zero = (v == 0.f);
            }
        }
    } else if (MASK == 2 && !CAUSAL && mask.col_stride == 1 && (COLS % 4 == 0)
               && (c0 + COLS <= lk) && (r0 + ROWS <= lq)
               && ((reinterpret_cast<size_t>(static_cast<const float*>(mask.data) + base + c0) & 15u) == 0)
               && ((mask.row_stride & 3) == 0)) {
        constexpr int kVecCols = COLS / 4;
        constexpr int kVecs = ROWS * kVecCols;
        const float* ptr = static_cast<const float*>(mask.data) + base;
        for (int i = threadIdx.x; i < kVecs; i += THREADS) {
            const int row = r0 + i / kVecCols;
            const int col4 = c0 + (i % kVecCols) * 4;
            const float4 v = *reinterpret_cast<const float4*>(ptr + row * mask.row_stride + col4);
            any_non_neginf |= (v.x != -INFINITY) || (v.y != -INFINITY)
                              || (v.z != -INFINITY) || (v.w != -INFINITY);
            any_non_sentinel |= !(v.x <= -1e38f) || !(v.y <= -1e38f)
                                || !(v.z <= -1e38f) || !(v.w <= -1e38f);
            all_zero &= (v.x == 0.f) && (v.y == 0.f) && (v.z == 0.f) && (v.w == 0.f);
        }
    } else {
        for (int i = threadIdx.x; i < ROWS * COLS; i += THREADS) {
            const int row = r0 + i / COLS, col = c0 + i % COLS;
            if (row >= lq || col >= lk || (CAUSAL && col > row)) continue;
            const long long at = base + row * mask.row_stride + col * mask.col_stride;
            if (MASK == 1) {
                const bool shown = static_cast<const bool*>(mask.data)[at];
                any_non_neginf |= shown;
                any_non_sentinel |= shown;
                all_zero &= shown;
            } else {
                const float v = static_cast<const float*>(mask.data)[at];
                any_non_neginf |= (v != -INFINITY);
                any_non_sentinel |= !(v <= -1e38f);
                all_zero &= (v == 0.f);
            }
        }
    }
    if (!__syncthreads_or(any_non_neginf)) return 0;
    if (MASK == 2 && !__syncthreads_or(any_non_sentinel)) return -1;
    return __syncthreads_and(all_zero) ? 2 : 1;
}

template <int RPT>
__device__ __forceinline__ void load_rows(const float* p, float (&out)[RPT]) {
    if constexpr (RPT == 4) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else if constexpr (RPT == 2) {
        const float2 v = *reinterpret_cast<const float2*>(p);
        out[0] = v.x; out[1] = v.y;
    } else {
        #pragma unroll
        for (int r = 0; r < RPT; r++) out[r] = p[r];
    }
}

template <int D, int RPT, bool CAUSAL, int MASK, bool DROPOUT, int KEY_WIDTH = 0>
__global__ void __launch_bounds__(THREADS, (RPT * ((D + 15) / 16) <= 16) ? 2 : 1) forward(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o, float* __restrict__ normalizer,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Dropout dropout, mea::Rows ol) {
    constexpr int BQ = 16 * RPT, BK = 64;
    constexpr int QP = BQ, KP = BK + 4, DPT = (D + 15) / 16;
    constexpr int KV = D * KP > BK * D ? D * KP : BK * D;
    extern __shared__ float smem[];
    float* sq = smem;               // Q^T, [D][QP]
    float* skv = sq + D * QP;       // K^T, [D][KP], then V, [BK][D]
    float* sp = skv + KV;           // P^T, [BK][QP]
    const int bh = blockIdx.y, q0 = blockIdx.x * BQ;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> obase(o, ol, bh);
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    const long long mask_base = MASK ? mask.base(bh) : 0;
    const bool q_al = ((D & 3) == 0) && ((reinterpret_cast<size_t>(qb.p) & 15u) == 0) && ((qb.stride & 3) == 0);
    const bool k_al = ((D & 3) == 0) && ((reinterpret_cast<size_t>(kb.p) & 15u) == 0) && ((kb.stride & 3) == 0);
    const bool v_al = ((D & 3) == 0) && ((reinterpret_cast<size_t>(vb.p) & 15u) == 0) && ((vb.stride & 3) == 0);
    if constexpr ((D & 3) == 0) {
        if (q_al) {
            constexpr int D4 = D / 4;
            for (int i = threadIdx.x; i < BQ * D4; i += THREADS) {
                const int r = i / D4, c4 = (i - r * D4) * 4;
                if (q0 + r < lq) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb[q0 + r] + c4);
                    sq[(c4 + 0) * QP + r] = q4.x * scale;
                    sq[(c4 + 1) * QP + r] = q4.y * scale;
                    sq[(c4 + 2) * QP + r] = q4.z * scale;
                    sq[(c4 + 3) * QP + r] = q4.w * scale;
                } else {
                    sq[(c4 + 0) * QP + r] = 0.f;
                    sq[(c4 + 1) * QP + r] = 0.f;
                    sq[(c4 + 2) * QP + r] = 0.f;
                    sq[(c4 + 3) * QP + r] = 0.f;
                }
            }
        } else {
            for (int i = threadIdx.x; i < BQ * D; i += THREADS) {
                const int r = i / D, c = i - r * D;
                sq[c * QP + r] = q0 + r < lq ? qb[q0 + r][c] * scale : 0.f;
            }
        }
    } else {
        for (int i = threadIdx.x; i < BQ * D; i += THREADS) {
            const int r = i / D, c = i - r * D;
            sq[c * QP + r] = q0 + r < lq ? qb[q0 + r][c] * scale : 0.f;
        }
    }

    float m[RPT], l[RPT], acc[RPT][DPT];
    #pragma unroll
    for (int r = 0; r < RPT; r++) {
        m[r] = -INFINITY; l[r] = 0.f;
        #pragma unroll
        for (int c = 0; c < DPT; c++) acc[r][c] = 0.f;
    }
    const int kend = CAUSAL ? min(lk, q0 + BQ) : lk;
    bool skipped_sentinel = false;
    for (int pass = 0; pass < 2; ++pass) {
        for (int k0 = 0; k0 < kend; k0 += BK) {
            float bias[RPT][4];
            int shown = 2;
            if constexpr (MASK >= 2) {
                bool any_non_neginf = false, any_non_sentinel = false;
                #pragma unroll
                for (int r = 0; r < RPT; r++) {
                    const int row = q0 + ty * RPT + r;
                    if (row < lq) {
                        if constexpr (MASK == 3)
                            mea::factorized_bias4<KEY_WIDTH>(mask, mask_base + row,
                                                             k0 + tx * 4, lk, bias[r]);
                        else
                            mea::bias4(mask, mask_base + row * mask.row_stride,
                                       k0 + tx * 4, lk, bias[r]);
                        #pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const int col = k0 + tx * 4 + c;
                            if (col < lk && (!CAUSAL || col <= row)) {
                                const float bv = bias[r][c];
                                any_non_neginf |= (bv != -INFINITY);
                                any_non_sentinel |= !(bv <= -1e38f);
                            }
                        }
                    }
                }
                if (!__syncthreads_or(any_non_neginf)) shown = 0;
                else if (!__syncthreads_or(any_non_sentinel)) shown = -1;
                else shown = 1;
            } else if (MASK == 1) {
                shown = tile_visibility<MASK, CAUSAL, BQ, BK>(
                    mask, mask_base, q0, k0, lq, lk);
            }
            if (pass == 0) {
                if (shown == 0) continue;
                if (shown < 0) { skipped_sentinel = true; continue; }
            } else {
                if (shown >= 0) continue;
            }
            __syncthreads();
            if constexpr ((D & 3) == 0) {
                if (k_al) {
                    constexpr int D4 = D / 4;
                    for (int i = threadIdx.x; i < BK * D4; i += THREADS) {
                        const int r = i / D4, c4 = (i - r * D4) * 4;
                        if (k0 + r < lk) {
                            const float4 k4 = *reinterpret_cast<const float4*>(kb[k0 + r] + c4);
                            skv[(c4 + 0) * KP + r] = k4.x;
                            skv[(c4 + 1) * KP + r] = k4.y;
                            skv[(c4 + 2) * KP + r] = k4.z;
                            skv[(c4 + 3) * KP + r] = k4.w;
                        } else {
                            skv[(c4 + 0) * KP + r] = 0.f;
                            skv[(c4 + 1) * KP + r] = 0.f;
                            skv[(c4 + 2) * KP + r] = 0.f;
                            skv[(c4 + 3) * KP + r] = 0.f;
                        }
                    }
                } else {
                    for (int i = threadIdx.x; i < BK * D; i += THREADS) {
                        const int r = i / D, c = i - r * D;
                        skv[c * KP + r] = k0 + r < lk ? kb[k0 + r][c] : 0.f;
                    }
                }
            } else {
                for (int i = threadIdx.x; i < BK * D; i += THREADS) {
                    const int r = i / D, c = i - r * D;
                    skv[c * KP + r] = k0 + r < lk ? kb[k0 + r][c] : 0.f;
                }
            }
            __syncthreads();
            float s[RPT][4];
            #pragma unroll
            for (int r = 0; r < RPT; r++) {
                #pragma unroll
                for (int c = 0; c < 4; c++) s[r][c] = 0.f;
            }
            #pragma unroll 4
            for (int d = 0; d < D; d++) {
                float qv[RPT];
                load_rows<RPT>(sq + d * QP + ty * RPT, qv);
                const float4 kv = *reinterpret_cast<const float4*>(skv + d * KP + tx * 4);
                #pragma unroll
                for (int r = 0; r < RPT; r++) {
                    s[r][0] = fmaf(qv[r], kv.x, s[r][0]);
                    s[r][1] = fmaf(qv[r], kv.y, s[r][1]);
                    s[r][2] = fmaf(qv[r], kv.z, s[r][2]);
                    s[r][3] = fmaf(qv[r], kv.w, s[r][3]);
                }
            }
            #pragma unroll
            for (int r = 0; r < RPT; r++) {
                const int row = q0 + ty * RPT + r;
                float top = -INFINITY;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int col = k0 + tx * 4 + c;
                    if (col >= lk || (CAUSAL && col > row)) s[r][c] = -INFINITY;
                    else if (MASK >= 2 && shown != 2 && row < lq) s[r][c] += bias[r][c];
                    else if (MASK == 1 && shown == 1 && row < lq)
                        s[r][c] = mea::masked<MASK>(s[r][c], mask, mask_base
                            + row * mask.row_stride + col * mask.col_stride);
                    top = fmaxf(top, s[r][c]);
                }
                const float next = fmaxf(m[r], lanes16_max(top));
                const float keep = next == -INFINITY ? 1.f : __expf(m[r] - next);
                float sum = 0.f;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    s[r][c] = next == -INFINITY ? 0.f : __expf(s[r][c] - next);
                    sum += s[r][c];
                }
                l[r] = l[r] * keep + lanes16_sum(sum);
                m[r] = next;
                #pragma unroll
                for (int c = 0; c < DPT; c++) acc[r][c] *= keep;
            }
            if (DROPOUT) {
                // The softmax's statistics stay those of the undropped row; only
                // what multiplies V is dropped.
                #pragma unroll
                for (int r = 0; r < RPT; r++) {
                    float z[4];
                    dropout.mask(bh, q0 + ty * RPT + r, (k0 >> 2) + tx, z);
                    #pragma unroll
                    for (int c = 0; c < 4; c++) s[r][c] *= z[c];
                }
            }
            #pragma unroll
            for (int c = 0; c < 4; c++)
                #pragma unroll
                for (int r = 0; r < RPT; r++) sp[(tx * 4 + c) * QP + ty * RPT + r] = s[r][c];
            __syncthreads();
            if constexpr ((D & 3) == 0) {
                if (v_al) {
                    constexpr int D4 = D / 4;
                    for (int i = threadIdx.x; i < BK * D4; i += THREADS) {
                        const int r = i / D4, c4 = (i - r * D4) * 4;
                        *reinterpret_cast<float4*>(skv + r * D + c4) =
                            (k0 + r < lk) ? *reinterpret_cast<const float4*>(vb[k0 + r] + c4)
                                          : make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                } else {
                    for (int i = threadIdx.x; i < BK * D; i += THREADS) {
                        const int r = i / D, c = i - r * D;
                        skv[r * D + c] = k0 + r < lk ? vb[k0 + r][c] : 0.f;
                    }
                }
            } else {
                for (int i = threadIdx.x; i < BK * D; i += THREADS) {
                    const int r = i / D, c = i - r * D;
                    skv[r * D + c] = k0 + r < lk ? vb[k0 + r][c] : 0.f;
                }
            }
            __syncthreads();
            #pragma unroll 2
            for (int j = 0; j < BK; j++) {
                float p[RPT];
                load_rows<RPT>(sp + j * QP + ty * RPT, p);
                #pragma unroll
                for (int c = 0; c < DPT; c++) {
                    const int col = tx + c * 16;
                    const float vv = col < D ? skv[j * D + col] : 0.f;
                    #pragma unroll
                    for (int r = 0; r < RPT; r++) acc[r][c] = fmaf(p[r], vv, acc[r][c]);
                }
            }
        }
        if (pass == 0) {
            if (!skipped_sentinel) break;
            bool any_empty = false;
            #pragma unroll
            for (int r = 0; r < RPT; r++)
                if (q0 + ty * RPT + r < lq && !(m[r] > -1e30f)) any_empty = true;
            if (!__syncthreads_or(any_empty)) break;
        }
    }
    #pragma unroll
    for (int r = 0; r < RPT; r++) {
        const int row = q0 + ty * RPT + r;
        if (row >= lq) continue;
        const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
        float* ob = obase[row];
        #pragma unroll
        for (int c = 0; c < DPT; c++) {
            const int col = tx + c * 16;
            if (col < D) ob[col] = acc[r][c] * inv;
        }
        // Keep the maximum and normalization separate: at finfo.min,
        // adding log(l) loses it, and exp(score - lse) would return 1.
        if (tx == 0 && normalizer) {
            const size_t index = ((size_t)bh * lq + row) * 2;
            normalizer[index] = m[r];
            normalizer[index + 1] = inv;
        }
    }
}

constexpr int SHORT_THREADS = 128;

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v + __shfl_xor_sync(0xffffffff, v, 1);
}

template <int D, int DPT>
struct VecRow {
    __device__ __forceinline__ static void load(
            const float* __restrict__ p, int lane, bool, float (&out)[DPT]) {
        #pragma unroll
        for (int c = 0; c < DPT; ++c) {
            const int idx = lane + c * 32;
            out[c] = idx < D ? p[idx] : 0.f;
        }
    }
    __device__ __forceinline__ static void store(
            float* __restrict__ p, int lane, bool, const float (&in)[DPT], float inv) {
        #pragma unroll
        for (int c = 0; c < DPT; ++c) {
            const int idx = lane + c * 32;
            if (idx < D) p[idx] = in[c] * inv;
        }
    }
};

template <>
struct VecRow<64, 2> {
    __device__ __forceinline__ static void load(
            const float* __restrict__ p, int lane, bool aligned, float (&out)[2]) {
        if (aligned) {
            const float2 v = *reinterpret_cast<const float2*>(p + lane * 2);
            out[0] = v.x; out[1] = v.y;
        } else {
            const int base = lane * 2;
            out[0] = p[base]; out[1] = p[base + 1];
        }
    }
    __device__ __forceinline__ static void store(
            float* __restrict__ p, int lane, bool aligned, const float (&in)[2], float inv) {
        if (aligned) {
            *reinterpret_cast<float2*>(p + lane * 2) = make_float2(in[0] * inv, in[1] * inv);
        } else {
            const int base = lane * 2;
            p[base] = in[0] * inv; p[base + 1] = in[1] * inv;
        }
    }
};

template <>
struct VecRow<128, 4> {
    __device__ __forceinline__ static void load(
            const float* __restrict__ p, int lane, bool aligned, float (&out)[4]) {
        if (aligned) {
            const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
            out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
        } else {
            const int base = lane * 4;
            out[0] = p[base]; out[1] = p[base + 1];
            out[2] = p[base + 2]; out[3] = p[base + 3];
        }
    }
    __device__ __forceinline__ static void store(
            float* __restrict__ p, int lane, bool aligned, const float (&in)[4], float inv) {
        if (aligned) {
            *reinterpret_cast<float4*>(p + lane * 4) = make_float4(
                in[0] * inv, in[1] * inv, in[2] * inv, in[3] * inv);
        } else {
            const int base = lane * 4;
            p[base] = in[0] * inv; p[base + 1] = in[1] * inv;
            p[base + 2] = in[2] * inv; p[base + 3] = in[3] * inv;
        }
    }
};

// Warp-per-query-row inference kernel for short sequences: zero shared memory,
// zero block barriers, Q and output accumulator held in registers across 32
// lanes with vectorized 64/128-bit loads for D=64/128.
template <int D, bool CAUSAL, int MASK>
__global__ void __launch_bounds__(SHORT_THREADS) forward_short(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows ol) {
    constexpr int DPT = (D + 31) / 32;
    const int bh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= lq) return;

    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> obase(o, ol, bh);
    constexpr int ALIGN_BYTES = (D == 128) ? 16 : ((D == 64) ? 8 : 4);
    constexpr int ALIGN_ELEMS = ALIGN_BYTES / 4;
    const bool q_al = ((reinterpret_cast<size_t>(qb.p) & (ALIGN_BYTES - 1)) == 0)
        && ((qb.stride & (ALIGN_ELEMS - 1)) == 0);
    const bool k_al = ((reinterpret_cast<size_t>(kb.p) & (ALIGN_BYTES - 1)) == 0)
        && ((kb.stride & (ALIGN_ELEMS - 1)) == 0);
    const bool v_al = ((reinterpret_cast<size_t>(vb.p) & (ALIGN_BYTES - 1)) == 0)
        && ((vb.stride & (ALIGN_ELEMS - 1)) == 0);
    const bool o_al = ((reinterpret_cast<size_t>(obase.p) & (ALIGN_BYTES - 1)) == 0)
        && ((obase.stride & (ALIGN_ELEMS - 1)) == 0);

    float qv[DPT], acc[DPT];
    VecRow<D, DPT>::load(qb[row], lane, q_al, qv);
    #pragma unroll
    for (int i = 0; i < DPT; ++i) {
        qv[i] *= scale;
        acc[i] = 0.f;
    }

    const int kend = CAUSAL ? min(lk, row + 1) : lk;
    const long long mask_row = MASK ? (mask.base(bh) + (long long)row * mask.row_stride) : 0;
    float m = -INFINITY, l = 0.f;

    for (int k0 = 0; k0 < kend; k0 += 4) {
        float s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float bias[4] = {0.f, 0.f, 0.f, 0.f};
        bool active[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = k0 + c;
            if (col >= kend) {
                active[c] = false;
            } else if (MASK == 1) {
                active[c] = static_cast<const bool*>(mask.data)[mask_row + col * mask.col_stride];
            } else if (MASK == 2) {
                bias[c] = static_cast<const float*>(mask.data)[mask_row + col * mask.col_stride];
                active[c] = (bias[c] != -INFINITY);
            } else {
                active[c] = true;
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (!active[c]) continue;
            float kv[DPT];
            VecRow<D, DPT>::load(kb[k0 + c], lane, k_al, kv);
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < DPT; ++i) dot = fmaf(qv[i], kv[i], dot);
            float sc = warp_sum(dot);
            if (MASK == 2) sc += bias[c];
            s[c] = sc;
        }
        const float tile_max = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        if (tile_max == -INFINITY) continue;
        const float next = fmaxf(m, tile_max);
        const float keep = (m == -INFINITY) ? 0.f : __expf(m - next);
        float p[4];
        float psum = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            p[c] = (s[c] == -INFINITY) ? 0.f : __expf(s[c] - next);
            psum += p[c];
        }
        l = l * keep + psum;
        m = next;
        if (keep == 0.f) {
            #pragma unroll
            for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
        } else if (keep != 1.f) {
            #pragma unroll
            for (int i = 0; i < DPT; ++i) acc[i] *= keep;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (p[c] > 0.f) {
                float vv[DPT];
                VecRow<D, DPT>::load(vb[k0 + c], lane, v_al, vv);
                #pragma unroll
                for (int i = 0; i < DPT; ++i) acc[i] = fmaf(p[c], vv[i], acc[i]);
            }
        }
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    VecRow<D, DPT>::store(obase[row], lane, o_al, acc, inv);
}

} // namespace mea_fwd

// The backward, register-tiled. A block owns 32 keys and walks the queries 32
// at a time; 128 threads take a different share in each phase so that every
// shared-memory read feeds several multiply-adds:
//   S and dP   2 queries x 4 keys a thread; Q, dO as [D][34], K, V as [D][36]
//              -- a float2 and a float4 per operand and depth
//   dV and dK  4 keys x D/16 columns a thread; P, dS read as float4, dO and Q
//              down a column, whose stride of 34 floats keeps the lanes on
//              distinct banks
//   dQ         4 queries x D/16 columns, added into global memory, as the
//              other key blocks add theirs
// 38.8 ms of the same step's backward before, 25.6 after.
namespace mea_bwd {

constexpr int THREADS = 128;
constexpr int BQ = 32, BK = 32, QP = BQ + 2, KP = BK + 4, PP = BK + 4;

template <int MASK, bool CAUSAL>
__device__ __forceinline__ int tile_visibility(const mea::Mask& mask, long long base, int r0,
                                               int c0, int lq, int lk) {
    bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
    if (MASK == 2 && mask.row_stride == 0 && mask.col_stride == 1) {
        if (threadIdx.x < BK) {
            const int col = c0 + threadIdx.x;
            if (col < lk && (!CAUSAL || col <= min(lq - 1, r0 + BQ - 1))) {
                const float v = static_cast<const float*>(mask.data)[base + col];
                any_non_neginf = (v != -INFINITY);
                any_non_sentinel = !(v <= -1e38f);
                all_zero = (v == 0.f);
            }
        }
    } else if (MASK == 2 && !CAUSAL && mask.col_stride == 1 && (BK % 4 == 0)
               && (c0 + BK <= lk) && (r0 + BQ <= lq)
               && ((reinterpret_cast<size_t>(static_cast<const float*>(mask.data) + base + c0) & 15u) == 0)
               && ((mask.row_stride & 3) == 0)) {
        constexpr int kVecCols = BK / 4;
        constexpr int kVecs = BQ * kVecCols;
        const float* ptr = static_cast<const float*>(mask.data) + base;
        for (int i = threadIdx.x; i < kVecs; i += THREADS) {
            const int row = r0 + i / kVecCols;
            const int col4 = c0 + (i % kVecCols) * 4;
            const float4 v = *reinterpret_cast<const float4*>(ptr + row * mask.row_stride + col4);
            any_non_neginf |= (v.x != -INFINITY) || (v.y != -INFINITY)
                              || (v.z != -INFINITY) || (v.w != -INFINITY);
            any_non_sentinel |= !(v.x <= -1e38f) || !(v.y <= -1e38f)
                                || !(v.z <= -1e38f) || !(v.w <= -1e38f);
            all_zero &= (v.x == 0.f) && (v.y == 0.f) && (v.z == 0.f) && (v.w == 0.f);
        }
    } else {
        for (int i = threadIdx.x; i < BQ * BK; i += THREADS) {
            const int row = r0 + i / BK, col = c0 + i % BK;
            if (row >= lq || col >= lk || (CAUSAL && col > row)) continue;
            const long long at = base + row * mask.row_stride + col * mask.col_stride;
            if (MASK == 1) {
                const bool shown = static_cast<const bool*>(mask.data)[at];
                any_non_neginf |= shown;
                any_non_sentinel |= shown;
                all_zero &= shown;
            } else {
                const float v = static_cast<const float*>(mask.data)[at];
                any_non_neginf |= (v != -INFINITY);
                any_non_sentinel |= !(v <= -1e38f);
                all_zero &= (v == 0.f);
            }
        }
    }
    if (!__syncthreads_or(any_non_neginf)) return 0;
    if (MASK == 2 && !__syncthreads_or(any_non_sentinel)) return -1;
    return __syncthreads_and(all_zero) ? 2 : 1;
}

template <int D, bool CAUSAL, int MASK, bool DROPOUT>
__global__ void __launch_bounds__(THREADS) backward(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ dout,
        const float* __restrict__ normalizer, const double* __restrict__ delta,
        float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows dkl, mea::Rows dvl, mea::Dropout dropout) {
    constexpr int DPT = (D + 15) / 16;
    extern __shared__ float smem[];
    float* sk = smem;               // K^T [D][KP]
    float* sv = sk + D * KP;        // V^T [D][KP]
    float* sq = sv + D * KP;        // Q^T [D][QP]
    float* sdo = sq + D * QP;       // dO^T [D][QP]
    float* sp = sdo + D * QP;       // P  [BQ][PP]
    float* sds = sp + BQ * PP;      // dS [BQ][PP]
    const int bh = blockIdx.y, k0 = blockIdx.x * BK;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh),
        dob(dout, ql, bh);
    // The key and value gradients have layouts of their own: under grouped
    // heads each query head writes its share to a head of its own, and the
    // shares are summed after the kernel.
    const mea::RowPtr<float> dqb(dq, ql, bh), dkb(dk, dkl, bh), dvb(dv, dvl, bh);
    const int tid = threadIdx.x;
    const long long mask_base = MASK ? mask.base(bh) : 0;
    for (int i = tid; i < BK * D; i += THREADS) {
        const int r = i / D, c = i - r * D;
        const bool in = k0 + r < lk;
        sk[c * KP + r] = in ? kb[k0 + r][c] : 0.f;
        sv[c * KP + r] = in ? vb[k0 + r][c] : 0.f;
    }
    // Phase A: rows ay*2 +{0,1}, keys ax*4 +{0..3}.
    const int ay = tid >> 3, ax = tid & 7;
    // Phases B and C: a group of 4 keys (B) or 4 queries (C), and a lane
    // whose columns are lane + 16c.
    const int group = tid >> 4, lane = tid & 15;
    float gk[4][DPT], gv[4][DPT];
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int c = 0; c < DPT; c++) gk[r][c] = gv[r][c] = 0.f;

    // Query tiles wholly above the diagonal see none of these keys.
    const int qstart = CAUSAL ? (k0 / BQ) * BQ : 0;
    for (int q0 = qstart; q0 < lq; q0 += BQ) {
        const int shown = MASK ? tile_visibility<MASK, CAUSAL>(
            mask, mask_base, q0, k0, lq, lk) : 2;
        if (shown == 0) continue;
        if (MASK == 2 && shown < 0) {
            bool any_sentinel_row = false;
            if (tid < BQ && q0 + tid < lq) {
                const size_t idx = ((size_t)bh * lq + (q0 + tid)) * 2;
                if (!(normalizer[idx] > -1e30f)) any_sentinel_row = true;
            }
            if (!__syncthreads_or(any_sentinel_row)) continue;
        }
        __syncthreads();
        for (int i = tid; i < BQ * D; i += THREADS) {
            const int r = i / D, c = i - r * D;
            const bool in = q0 + r < lq;
            sq[c * QP + r] = in ? qb[q0 + r][c] : 0.f;
            sdo[c * QP + r] = in ? dob[q0 + r][c] : 0.f;
        }
        __syncthreads();
        float s[2][4], dp[2][4], bias[2][4];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) s[r][c] = dp[r][c] = 0.f;
            if (MASK == 2 && shown != 2 && q0 + ay * 2 + r < lq)
                mea::bias4(mask, mask_base + (q0 + ay * 2 + r) * mask.row_stride,
                           k0 + ax * 4, lk, bias[r]);
        }
        #pragma unroll 4
        for (int d = 0; d < D; d++) {
            const float2 qv = *reinterpret_cast<const float2*>(sq + d * QP + ay * 2);
            const float2 ov = *reinterpret_cast<const float2*>(sdo + d * QP + ay * 2);
            const float4 kv = *reinterpret_cast<const float4*>(sk + d * KP + ax * 4);
            const float4 vv = *reinterpret_cast<const float4*>(sv + d * KP + ax * 4);
            const float qr[2] = {qv.x, qv.y}, orr[2] = {ov.x, ov.y};
            const float kc[4] = {kv.x, kv.y, kv.z, kv.w}, vc[4] = {vv.x, vv.y, vv.z, vv.w};
            const float qrs[2] = {__fmul_rn(qr[0], scale), __fmul_rn(qr[1], scale)};
            #pragma unroll
            for (int r = 0; r < 2; r++)
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    // Match forward's rounded Q scaling without changing the
                    // unscaled shared Q used by the key-gradient product.
                    s[r][c] = fmaf(qrs[r], kc[c], s[r][c]);
                    dp[r][c] = fmaf(orr[r], vc[c], dp[r][c]);
                }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int row = q0 + ay * 2 + r;
            const size_t index = ((size_t)bh * lq + row) * 2;
            const float row_max = row < lq ? normalizer[index] : -INFINITY;
            const float row_inv_sum = row < lq ? normalizer[index + 1] : 0.f;
            const double row_delta = row < lq ? delta[(size_t)bh * lq + row] : 0.;
            float pr[4], dsr[4], z[4] = {1.f, 1.f, 1.f, 1.f};
            if (DROPOUT && row < lq) dropout.mask(bh, row, (k0 >> 2) + ax, z);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                const int col = k0 + ax * 4 + c;
                const bool dead = row >= lq || col >= lk || (CAUSAL && col > row)
                                  || row_inv_sum == 0.f;
                float score = s[r][c];
                if (MASK == 2 && shown != 2 && !dead) score += bias[r][c];
                if (MASK == 1 && shown == 1 && !dead)
                    score = mea::masked<MASK>(score, mask, mask_base
                        + row * mask.row_stride + col * mask.col_stride);
                const float p = dead || score == -INFINITY ? 0.f
                    : __expf(score - row_max) * row_inv_sum;
                // dV takes the dropped probability; dS the undropped one,
                // against the gradient that reached it through the mask.
                pr[c] = p * z[c];
                dsr[c] = (float)((double)p * ((double)(dp[r][c] * z[c]) - row_delta));
            }
            const int at = (ay * 2 + r) * PP + ax * 4;
            *reinterpret_cast<float4*>(sp + at) = make_float4(pr[0], pr[1], pr[2], pr[3]);
            *reinterpret_cast<float4*>(sds + at) = make_float4(dsr[0], dsr[1], dsr[2], dsr[3]);
        }
        __syncthreads();
        // Phase B: dV += P^T dO and dK += dS^T Q, keys group*4 +{0..3}.
        #pragma unroll 2
        for (int i = 0; i < BQ; i++) {
            const float4 p4 = *reinterpret_cast<const float4*>(sp + i * PP + group * 4);
            const float4 ds4 = *reinterpret_cast<const float4*>(sds + i * PP + group * 4);
            const float pk[4] = {p4.x, p4.y, p4.z, p4.w}, dk4[4] = {ds4.x, ds4.y, ds4.z, ds4.w};
            #pragma unroll
            for (int c = 0; c < DPT; c++) {
                const int col = lane + c * 16;
                const float ov = col < D ? sdo[col * QP + i] : 0.f;
                const float qv = col < D ? sq[col * QP + i] : 0.f;
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gv[r][c] = fmaf(pk[r], ov, gv[r][c]);
                    gk[r][c] = fmaf(dk4[r], qv, gk[r][c]);
                }
            }
        }
        // Phase C: dQ += dS K, queries group*4 +{0..3}.
        float gq[4][DPT];
        #pragma unroll
        for (int r = 0; r < 4; r++)
            #pragma unroll
            for (int c = 0; c < DPT; c++) gq[r][c] = 0.f;
        #pragma unroll 2
        for (int j = 0; j < BK; j++) {
            float dsr[4];
            #pragma unroll
            for (int r = 0; r < 4; r++) dsr[r] = sds[(group * 4 + r) * PP + j];
            #pragma unroll
            for (int c = 0; c < DPT; c++) {
                const int col = lane + c * 16;
                const float kv = col < D ? sk[col * KP + j] : 0.f;
                #pragma unroll
                for (int r = 0; r < 4; r++) gq[r][c] = fmaf(dsr[r], kv, gq[r][c]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = q0 + group * 4 + r;
            if (row >= lq) continue;
            float* qrow = dqb[row];
            #pragma unroll
            for (int c = 0; c < DPT; c++) {
                const int col = lane + c * 16;
                if (col < D) atomicAdd(qrow + col, gq[r][c] * scale);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int key = k0 + group * 4 + r;
        if (key >= lk) continue;
        #pragma unroll
        for (int c = 0; c < DPT; c++) {
            const int col = lane + c * 16;
            if (col < D) {
                dkb[key][col] = gk[r][c] * scale;
                dvb[key][col] = gv[r][c];
            }
        }
    }
}

} // namespace mea_bwd
"""


# Keep the base source for other sizes so their compiled kernels can be reused.
_TILED_SHORT_KERNELS = _KERNELS + r"""
namespace mea_fwd {
template <bool CAUSAL, int MASK>
__global__ void __launch_bounds__(256) forward_short_tile(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows ol) {
    constexpr int D = 64, KeyPad = 64;
    constexpr int Rows = 8;
    constexpr int DPT = (D + 31) / 32;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row = blockIdx.x * Rows + warp;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> ob(o, ol, bh);
    __shared__ float query[Rows][D];
    // Store K transposed so each warp can score 32 keys in parallel.
    // The extra column keeps the cooperative transpose free of bank conflicts.
    __shared__ float keys[D][KeyPad + 1];
    __shared__ __align__(16) float values[KeyPad][D];
    __shared__ float probabilities[Rows][KeyPad];

    for (int i = lane; i < D; i += 32)
        query[warp][i] = row < lq ? qb[row][i] * scale : 0.f;
    const bool vector = ((reinterpret_cast<uintptr_t>(kb.p) | reinterpret_cast<uintptr_t>(vb.p)) & 15u) == 0
        && ((kb.stride | vb.stride) & 3) == 0;
    if (vector) {
        for (int i = tid * 4; i < lk * D; i += Rows * 128) {
            const int key = i / D, dim = i % D;
            float4 raw_k = *reinterpret_cast<const float4*>(kb[key] + dim);
            keys[dim][key] = raw_k.x; keys[dim + 1][key] = raw_k.y;
            keys[dim + 2][key] = raw_k.z; keys[dim + 3][key] = raw_k.w;
            *reinterpret_cast<float4*>(values[key] + dim) =
                *reinterpret_cast<const float4*>(vb[key] + dim);
        }
    } else {
        for (int i = tid; i < lk * D; i += Rows * 32) {
            const int key = i / D, dim = i % D;
            keys[dim][key] = kb[key][dim];
            values[key][dim] = vb[key][dim];
        }
    }
    __syncthreads();
    if (row >= lq) return;

    // One lane owns two keys during QK, then two channels during PV.
    float logits[2] = {-INFINITY, -INFINITY};
    const long long mask_row = MASK ? mask.base(bh) + (long long)row * mask.row_stride : 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = lane + i * 32;
        if (col >= lk || (CAUSAL && col > row)) continue;
        const long long offset = MASK ? mask_row + col * mask.col_stride : 0;
        if (MASK == 1 && !static_cast<const bool*>(mask.data)[offset]) continue;
        const float bias = MASK == 2 ? static_cast<const float*>(mask.data)[offset] : 0.f;
        if (bias == -INFINITY) continue;
        float score = 0.f;
        #pragma unroll 8
        for (int dim = 0; dim < D; ++dim)
            score = fmaf(query[warp][dim], keys[dim][col], score);
        logits[i] = score + bias;
    }
    float top = fmaxf(logits[0], logits[1]);
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, i));
    float denom = 0.f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float p = top == -INFINITY ? 0.f : __expf(logits[i] - top);
        probabilities[warp][lane + i * 32] = p;
        denom += p;
    }
    denom = warp_sum(denom);
    const float inv = denom > 0.f ? 1.f / denom : 0.f;
    __syncwarp();
    float out[DPT] = {};
    for (int key = 0; key < lk; ++key) {
        const float p = probabilities[warp][key];
        if (p > 0.f) {
            #pragma unroll
            for (int i = 0; i < DPT; ++i) {
                const int dim = i * 32 + lane;
                if (dim < D) out[i] = fmaf(p, values[key][dim], out[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < DPT; ++i) {
        const int dim = i * 32 + lane;
        if (dim < D) ob[row][dim] = out[i] * inv;
    }
}
} // namespace mea_fwd
"""


def _launch(kernel, grid, smem, args, threads):
    return f"""
    auto fn = {kernel};
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
    fn<<<dim3({grid}), {threads}, {smem}>>>({args});
    """


def _row_delta_launch(d, call):
    lq, lk = call.lengths()
    heads = f"in0->shape[0] * {call.heads_expr()}"
    kernel = f"mea::row_delta<{d}, {call.template()}"
    args = (f"in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, {lq}, {lk}, "
            f"{float(call.scale)!r}f, {_RECOMPUTE_INV_ABOVE!r}f, {call.args(6)}")
    return f"""
    if ({lk} <= mea::ROW_DELTA_THREADS) {{
        int blocks = ({lq} + mea::ROW_DELTA_WARPS - 1) / mea::ROW_DELTA_WARPS;
        {kernel}, 32><<<dim3(blocks, {heads}), mea::ROW_DELTA_THREADS>>>({args});
    }} else {{
        {kernel}, mea::ROW_DELTA_THREADS>
            <<<dim3({lq}, {heads}), mea::ROW_DELTA_THREADS>>>({args});
    }}
    """


#: The layout `_mask_layout` last gave, with the mask, the Var it held then and
#: the shape it was for. Transformers builds one mask a forward and hands it
#: to every layer; the entry holds the mask, so its id is not reused.
_LAST_MASK = [None, None, None, None]


def _mask_layout(mask, shape):
    """(kind, contiguous mask, strides) for an `attn_mask`, or None to decline.

    kind is the kernel's MASK. The mask broadcasts to `shape` = (batch, heads,
    queries, keys) from the right, as PyTorch broadcasts it; a broadcast
    dimension gets stride 0.
    """
    if mask is None:
        return 0, None, (0, 0, 0, 0)
    last = _LAST_MASK
    if last[0] is not None and last[0]() is mask and last[1] == mask.var_ptr \
            and last[2] == shape and not _output_requires_grad(mask):
        return last[3]
    layout = _new_mask_layout(mask, shape)
    # Only a small mask is kept past its forward: a long sequence's is tens of
    # megabytes. And only for as long as the mask itself lives -- a weak
    # reference, so a mask the caller has let go does not keep its layout
    # (and a Var) alive; a native Var takes none and is not kept.
    if layout is not None and int(mask.numel()) <= (1 << 20):
        try:
            ref = weakref.ref(mask, _forget_mask)
        except TypeError:
            ref = None
        if ref is not None:
            last[:] = [ref, mask.var_ptr, shape, layout]
    return layout


def _forget_mask(ref):
    # A late weakref callback can run after module teardown retired the cache.
    last = _LAST_MASK
    if last is not None and last[0] is ref:
        last[:] = [None, None, None, None]


def _new_mask_layout(mask, shape):
    dtype = _jittor_dtype_name(mask.dtype)
    if dtype == "bool":
        kind = 1
    elif dtype == "float32":
        # A mask that is learned would need its own gradient.
        if _output_requires_grad(mask):
            return None
        kind = 2
    else:
        return None
    dims = tuple(int(size) for size in mask.shape)
    if len(dims) > 4:
        return None
    dims = (1,) * (4 - len(dims)) + dims
    if any(size not in (1, full) for size, full in zip(dims, shape)):
        return None
    strides, step = [], 1
    for size in reversed(dims):
        strides.append(0 if size == 1 else step)
        step *= size
    return kind, mask.reshape(dims).stop_grad(), tuple(reversed(strides))


def _factorized_mask(mask, shape):
    # The two axes of a spatial key can have independent FP32 biases. Read
    # their sum in attention instead of materializing every pair of keys.
    if (mask is None or tuple(mask.shape) != shape
            or _jittor_dtype_name(mask.dtype) != "float32"
            or _output_requires_grad(mask)):
        return None
    root = mask
    for _ in range(4):
        op = root._producer_name()
        if op == "binary":
            break
        if op not in ("reshape", "clone") or not root._storage_is_contiguous():
            return None
        inputs = root._inputs()
        if len(inputs) != 1 or not inputs[0]._storage_is_contiguous():
            return None
        root = inputs[0]
    if root._producer_op() != "binary.add":
        return None
    batch, heads, queries, keys = shape
    dims = tuple(root.shape)
    if len(dims) < 3 or not root._storage_is_contiguous():
        return None
    height, width = dims[-2:]
    if min(height, width) <= 1 or height * width != keys:
        return None
    inputs = root._inputs()
    if len(inputs) != 2 or any(tuple(t.shape) != dims or t.dtype != mask.dtype for t in inputs):
        return None
    vertical, horizontal = inputs
    if vertical._storage_strides()[-1] != 0 or horizontal._storage_strides()[-2] != 0:
        return None
    biases = (vertical[..., 0].reshape(batch * heads, queries, height).contiguous(),
              horizontal[..., 0, :].reshape(batch * heads, queries, width).contiguous())
    return 3, biases, (queries, height, width)


def _mask_args(layout, heads, index):
    kind, _, strides = layout
    if kind == 3:
        queries, height, _ = strides
        return (f"mea::Mask{{in{index}_p, (int)({heads}), ({heads}) * {queries}LL, "
                f"{queries}LL, 0LL, 0LL, in{index + 1}_p, {height}}}")
    sb, sh, sq, sk = strides
    data = f"in{index}_p" if kind else "nullptr"
    return f"mea::Mask{{{data}, (int)({heads}), {sb}LL, {sh}LL, {sq}LL, {sk}LL}}"


def _smem_register_forward(d, rpt):
    bq, bk = 16 * rpt, 64
    return (d * bq + max(d * (bk + 4), bk * d) + bk * bq) * 4


def _choose_rpt(lq, b, h, d):
    return 4 if -(-lq // 64) * b * h >= _SM_BLOCKS else 1


def _smem_register_backward(d):
    return (2 * d * (32 + 4) + 2 * d * (32 + 2) + 2 * 32 * (32 + 4)) * 4


class _Call:
    """What a call is besides its q, k, v: settings and the optional inputs.

    `seq` says, per q, k and v, whether the tensor handed over is laid out
    [b, s, h, d] (see `_physical`). The dims the kernels need are read from
    the inputs at run time, so one compiled operator serves every length.
    `group` is how many query heads share a key/value head (1 without
    grouped-query attention).
    """

    __slots__ = ("scale", "causal", "mask", "seq", "keep", "seed", "group")

    def __init__(self, scale, causal, mask, seq, dropout_p, group=1):
        self.scale, self.causal, self.mask, self.seq = scale, causal, mask, seq
        self.group = group
        self.keep = 1.0 - dropout_p
        # Drawn by the runtime's generator, so a captured step draws anew on
        # every replay; the backward reads the same two numbers.
        self.seed = ((jt.random((2,)) * 2147483647.0).int32().stop_grad()
                     if dropout_p > 0 else None)

    def extras(self):
        if self.mask[0] == 3:
            biases = list(self.mask[1])
        else:
            biases = [self.mask[1]] if self.mask[0] else []
        return biases + ([self.seed] if self.seed is not None else [])

    def args(self, first_extra, grads=False):
        index = first_extra
        mask = _mask_args(self.mask, self.heads_expr(), index) if self.mask[0] \
            else _mask_args(self.mask, self.heads_expr(), 0)
        if self.mask[0]:
            index += 2 if self.mask[0] == 3 else 1
        heads = self.heads_expr()
        rows = [_rows_args(f"in{i}", seq, heads, 1 if i == 0 else self.group)
                for i, seq in enumerate(self.seq)]
        if grads:
            # The key and value gradients: in their tensors' own layouts, or
            # one dense head per query head to be summed afterwards.
            if self.group == 1:
                rows += rows[1:]
            else:
                rows += [_rows_args(f"out{i}", False, heads, 1) for i in (1, 2)]
        if self.seed is not None:
            dropout = f"mea::Dropout{{(const int*)in{index}_p, {self.keep!r}f}}"
        else:
            dropout = "mea::Dropout{nullptr, 1.f}"
        return f"{mask}, {', '.join(rows)}, {dropout}"

    def heads_expr(self):
        return "in0->shape[2]" if self.seq[0] else "in0->shape[1]"

    def lengths(self):
        lq = "in0->shape[1]" if self.seq[0] else "in0->shape[2]"
        lk = "in1->shape[1]" if self.seq[1] else "in1->shape[2]"
        return lq, lk

    def template(self):
        return (f"{str(bool(self.causal)).lower()}, {self.mask[0]}, "
                f"{str(self.seed is not None).lower()}")


    def forward_template(self):
        arguments = self.template()
        return f"{arguments}, {self.mask[2][2]}" if self.mask[0] == 3 else arguments


def _rows_args(t, seq, heads, group):
    """`mea::Rows` of the tensor `t`, a [b, h, s, d] or [b, s, h, d] operand."""
    if seq:
        return (f"mea::Rows{{(int){heads}, (long long){t}->shape[1] * {t}->shape[2] * "
                f"{t}->shape[3], (long long){t}->shape[3], (long long){t}->shape[2] * "
                f"{t}->shape[3], {group}}}")
    return (f"mea::Rows{{(int){heads}, (long long){t}->shape[1] * {t}->shape[2] * "
            f"{t}->shape[3], (long long){t}->shape[2] * {t}->shape[3], "
            f"(long long){t}->shape[3], {group}}}")


#: The forward's launch source by everything it is formatted from: a model
#: calls attention with the same settings in every layer, and formatting it
#: was half of what building the operator cost in Python.
_FORWARD_SOURCES = {}
_SHORT_FORWARD_SOURCES = {}


def _use_short_forward(lq, lk, depth, batch_heads):
    # With enough independent heads to fill the device, the query tile can
    # reuse K and V even at one warp of feature depth. The warp-per-row kernel
    # reloads K and V for each query and is much slower at that occupancy.
    prefer_tiled = batch_heads >= _SM_BLOCKS and depth >= 32 and lq >= 16
    return lk <= 32 or (lq <= 64 and lk <= 128 and not prefer_tiled)


def _short_forward_kernel(d, lq, lk, causal, mask_kind):
    # Short, nontrivial key sequences can share K and V across query rows.
    # For very few keys the original register-only kernel avoids setup.
    flags = f"{str(bool(causal)).lower()}, {mask_kind}"
    if d == 64 and 16 <= lq <= 64 and 24 <= lk <= 64:
        return f"mea_fwd::forward_short_tile<{flags}>", _TILED_SHORT_KERNELS, 8
    return f"mea_fwd::forward_short<{d}, {flags}>", _KERNELS, 4


def _dense_storage_layout(tensor):
    """A dense backing tensor, logical strides and its relative element offset.

    CodeOp requires dense inputs. Passing the backing storage lets the kernel
    read a view through Rows without an intermediate contiguous copy.
    """
    strides = tuple(int(s) for s in tensor._storage_strides())
    if (any(int(n) == 0 for n in tensor.shape)
            or strides[-1] != 1 or any(s < 0 for s in strides)):
        return None
    root = tensor
    seen = set()
    while not root._storage_is_contiguous():
        if id(root) in seen:
            return None
        seen.add(id(root))
        parent = root._view_base_object()
        if not isinstance(parent, jt.Var):
            return None
        root = parent
    if (_jittor_dtype_name(root.dtype) != _jittor_dtype_name(tensor.dtype)
            or int(root.placement_backend) != int(tensor.placement_backend)):
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((int(n) - 1) * s for n, s in zip(tensor.shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    # A detached view can have a trainable backing tensor. Reading that root
    # must not restore the gradient connection the caller detached.
    return root.detach(), strides, offset


def _forward_view(query, key, value, scale, causal, mask):
    """Gradient-free attention over views with a contiguous last dimension."""
    if all(t._storage_is_contiguous() for t in (query, key, value)):
        return None
    layouts = [_dense_storage_layout(t) for t in (query, key, value)]
    if any(layout is None for layout in layouts):
        return None
    b, h, lq, d = (int(size) for size in query.shape)
    lk = int(key.shape[2])
    # When the query packs heads within each token, write the result the
    # same way. Unpacking the head axis then needs only a storage view.
    _, query_strides, _ = layouts[0]
    sequence_major = h > 1 and lq > 1 and query_strides[1] == d and query_strides[2] >= h * d
    output_shape = (b, lq, h, d) if sequence_major else query.shape
    output_rows = _rows_args('out0', sequence_major, str(h), 1)
    call = _Call(scale, causal, mask, (False, False, False), 0.)
    pointers, rows = [], []
    for index, (_, strides, offset) in enumerate(layouts):
        pointers.append(f"(in{index}_p + {offset})")
        rows.append(f"mea::Rows{{{h}, {strides[0]}LL, {strides[1]}LL, {strides[2]}LL, 1}}")
    if _use_short_forward(lq, lk, d, b * h):
        kernel, header, rows_per_block = _short_forward_kernel(d, lq, lk, causal, mask[0])
        src = (
            kernel +
            f"<<<dim3({-(-lq // rows_per_block)}, {b * h}), {rows_per_block * 32}>>>("
            f"{', '.join(pointers)}, out0_p, {lq}, {lk}, {scale!r}f, "
            f"{_mask_args(mask, str(h), 3 if mask[0] else 0)}, {', '.join(rows)}, "
            f"{output_rows});\n"
        )
    else:
        rpt = _choose_rpt(lq, b, h, d)
        header = _KERNELS
        src = _launch(
            f"mea_fwd::forward<{d}, {rpt}, {call.forward_template()}>",
            f"{(lq + 16 * rpt - 1) // (16 * rpt)}, {b * h}",
            _smem_register_forward(d, rpt),
            f"{', '.join(pointers)}, out0_p, nullptr, {lq}, {lk}, {scale!r}f, "
            f"{_mask_args(mask, str(h), 3 if mask[0] else 0)}, {', '.join(rows)}, "
            f"mea::Dropout{{nullptr, 1.f}}, {output_rows}",
            threads="mea_fwd::THREADS")
    output = jt.code(
        output_shape, "float32",
        [layout[0] for layout in layouts] + call.extras(),
        cuda_header=header, cuda_src=src)
    return output._storage_permute((0, 2, 1, 3)) if sequence_major else output


@lru_cache(maxsize=1)
def _native_vjp_factory():
    """Load the backend's native graph builder, with no saved tensor values."""
    import jittor_utils
    source = Path(__file__).with_name("fused_attention_f32_vjp.cc").read_text()
    module = jittor_utils.compile_module(source, jt.compiler.cc_flags)
    # Swapping is a build switch, not a runtime flag. Read the compiled
    # constant once, with the same compiler flags as the native builder.
    module.native_vjp_enabled = module.attention_f32_native_vjp_enabled()
    return module


@lru_cache(maxsize=256)
def _native_vjp_programs(d, rpt, causal, mask_kind, mask_strides, seq, scale,
                         keep, seeded):
    """Immutable launch programs shared by newly constructed attention Ops."""
    call = object.__new__(_Call)
    call.scale, call.causal = scale, causal
    call.mask = (mask_kind, None, mask_strides)
    call.seq, call.group, call.keep = seq, 1, keep
    # Only the presence of dropout enters source generation. The actual seed
    # remains a fresh tensor input of each forward and its backward.
    call.seed = True if seeded else None
    lq, lk = call.lengths()
    bq = 16 * rpt
    forward = _launch(
        f"mea_fwd::forward<{d}, {rpt}, {call.template()}>",
        f"({lq} + {bq} - 1) / {bq}, in0->shape[0] * {call.heads_expr()}",
        _smem_register_forward(d, rpt),
        f"in0_p, in1_p, in2_p, out0_p, out1_p, {lq}, {lk}, "
        f"{scale!r}f, {call.args(3)}, "
        f"{_rows_args('out0', call.seq[0], call.heads_expr(), 1)}", threads="mea_fwd::THREADS")
    row = _row_delta_launch(d, call)
    backward = "cudaMemsetAsync(out0_p, 0, out0->size, 0);\n" + _launch(
        f"mea_bwd::backward<{d}, {call.template()}>",
        f"({lk} + 31) / 32, in0->shape[0] * {call.heads_expr()}",
        _smem_register_backward(d),
        f"in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p, out2_p, "
        f"{lq}, {lk}, {scale!r}f, {call.args(6, grads=True)}",
        threads="mea_bwd::THREADS")
    return forward, row, backward


def _native_forward(query, key, value, call):
    factory = _native_vjp_factory()
    b, h, lq, d = (int(size) for size in query.shape)
    if call.seq[0]:
        h, lq = lq, h
    rpt = _choose_rpt(lq, b, h, d)
    sources = _native_vjp_programs(
        d, rpt, call.causal, call.mask[0], tuple(call.mask[2]), tuple(call.seq),
        float(call.scale), call.keep, call.seed is not None)
    output = factory.attention_f32_with_native_vjp(
        [query, key, value] + call.extras(), [query.shape, (b, h, lq, 2)],
        _KERNELS, *sources, bool(call.seq[0]))
    return output, None  # the native Op owns its saved normalizer


def _forward(query, key, value, call, native_vjp=False, need_normalizer=True):
    if native_vjp:
        return _native_forward(query, key, value, call)
    if call.seq[0]:
        b, lq, h, d = (int(size) for size in query.shape)
    else:
        b, h, lq, d = (int(size) for size in query.shape)
    lk = int(key.shape[1] if call.seq[1] else key.shape[2])
    if not need_normalizer and call.seed is None and _use_short_forward(lq, lk, d, b * h):
        kernel, header, rows_per_block = _short_forward_kernel(d, lq, lk, call.causal, call.mask[0])
        key_ = (kernel, call.mask[2], call.seq, call.group, float(call.scale))
        src = _SHORT_FORWARD_SOURCES.get(key_)
        if src is None:
            heads = call.heads_expr()
            mask_arg = _mask_args(call.mask, heads, 3 if call.mask[0] else 0)
            rows = [_rows_args(f"in{i}", seq, heads, 1 if i == 0 else call.group)
                    for i, seq in enumerate(call.seq)]
            lq_expr, lk_expr = call.lengths()
            src = _SHORT_FORWARD_SOURCES[key_] = (
                kernel +
                f"<<<dim3(({lq_expr} + {rows_per_block - 1}) / {rows_per_block}, "
                f"in0->shape[0] * {heads}), {rows_per_block * 32}>>>("
                f"in0_p, in1_p, in2_p, out0_p, {lq_expr}, {lk_expr}, {float(call.scale)!r}f, "
                f"{mask_arg}, {', '.join(rows)}, "
                f"{_rows_args('out0', call.seq[0], heads, 1)});\n"
            )
        out = jt.code(
            query.shape, "float32", [query, key, value] + call.extras(),
            cuda_header=header, cuda_src=src)
        return out, None
    # Four query rows a thread; one where that leaves the grid smaller than
    # the device, which is what BERT at batch 1 (24 tiles of 64) did.
    rpt = _choose_rpt(lq, b, h, d)
    key_ = (d, rpt, call.causal, call.mask[0], call.mask[2], call.seq, call.group,
            float(call.scale), call.seed is not None, call.keep)
    src = _FORWARD_SOURCES.get(key_)
    if src is None:
        bq = 16 * rpt
        smem = _smem_register_forward(d, rpt)
        kernel = f"mea_fwd::forward<{d}, {rpt}, {call.forward_template()}>"
        lq_expr, lk_expr = call.lengths()
        src = _FORWARD_SOURCES[key_] = _launch(
            kernel, f"({lq_expr} + {bq} - 1) / {bq}, in0->shape[0] * {call.heads_expr()}",
            smem, f"in0_p, in1_p, in2_p, out0_p, out1_p, {lq_expr}, {lk_expr}, "
                  f"{float(call.scale)!r}f, {call.args(3)}, "
                  f"{_rows_args('out0', call.seq[0], call.heads_expr(), 1)}",
            threads="mea_fwd::THREADS")
    return jt.code(
        [query.shape, (b, h, lq, 2)], ["float32", "float32"], [query, key, value] + call.extras(),
        cuda_header=_KERNELS, cuda_src=src)


def _row_delta(query, key, value, grad_out, normalizer, approximate, call):
    b = int(query.shape[0])
    h = int(query.shape[2] if call.seq[0] else query.shape[1])
    lq = int(query.shape[1] if call.seq[0] else query.shape[2])
    d = int(query.shape[3])
    # `approximate` is dO . O, the sixth fixed input ahead of mask and dropout.
    return jt.code(
        (b, h, lq), "float64",
        [query, key, value, grad_out, normalizer, approximate] + call.extras(),
        cuda_header=_KERNELS,
        cuda_src=_row_delta_launch(d, call))


def _backward(query, key, value, grad_out, normalizer, delta, call):
    d = int(query.shape[3])
    smem = _smem_register_backward(d)
    kernel = f"mea_bwd::backward<{d}, {call.template()}>"
    lq_expr, lk_expr = call.lengths()
    grad_shapes = [key.shape, value.shape]
    if call.group > 1:
        # One gradient head per query head, summed over each group by the caller.
        b = int(query.shape[0])
        heads = int(query.shape[2] if call.seq[0] else query.shape[1])
        grad_shapes = [(b, heads, int(t.shape[1] if seq else t.shape[2]), d)
                       for t, seq in ((key, call.seq[1]), (value, call.seq[2]))]
    return jt.code(
        [query.shape] + grad_shapes, ["float32"] * 3,
        [query, key, value, grad_out, normalizer, delta] + call.extras(),
        cuda_header=_KERNELS,
        cuda_src="cudaMemsetAsync(out0_p, 0, out0->size, 0);\n" + _launch(
            kernel, f"({lk_expr} + 31) / 32, in0->shape[0] * {call.heads_expr()}",
            smem, f"in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p, out2_p, "
                  f"{lq_expr}, {lk_expr}, {float(call.scale)!r}f, {call.args(6, grads=True)}",
            threads="mea_bwd::THREADS"))


def _sum_groups(grad, like, seq, group):
    """A per-query-head key/value gradient summed into `like`'s heads and layout."""
    b, heads, length, d = (int(size) for size in grad.shape)
    grad = grad.reshape((b, heads // group, group, length, d)).sum(2)
    return grad.transpose(0, 2, 1, 3) if seq else grad


class _FusedAttentionF32(jt.Function):
    # q, k, v are the tensors handed to the kernels (see `_physical`); every
    # gradient comes back in its tensor's own layout, the output in q's.
    def execute(self, query, key, value, call):
        self.call = call
        out, normalizer = _forward(query, key, value, call)
        self.saved = (query, key, value, out, normalizer)
        return out

    def grad(self, grad_out):
        query, key, value, out, normalizer = self.saved
        grad_out = grad_out.float32()
        # dO . O is exactly the row term the kernel reconstructs; it is right
        # wherever O's float32 rounding is small against the row sum, which
        # `_row_delta` decides per row.
        approximate = (grad_out * out).sum(-1)
        if self.call.seq[0]:
            approximate = approximate.transpose(0, 2, 1)
        delta = _row_delta(query, key, value, grad_out, normalizer,
                           approximate.float64().contiguous(), self.call)
        call = self.call
        grad_query, grad_key, grad_value = _backward(
            query, key, value, grad_out, normalizer, delta, call)
        if call.group > 1:
            grad_key = _sum_groups(grad_key, key, call.seq[1], call.group)
            grad_value = _sum_groups(grad_value, value, call.seq[2], call.group)
        return grad_query, grad_key, grad_value, None


def _physical(t, preserve_gradient_edge=False):
    """(tensor, seq_major): the [b, s, h, d] source of a [b, h, s, d] transpose
    view, which the kernels read in place, or `t` itself."""
    if not isinstance(t, jt.Var):
        return t, False
    if not preserve_gradient_edge and t._is_pending_contiguous():
        view = t._input(0)
        while view._producer_name() == "clone":
            view = view._input(0)
        source, seq_major = _physical(view, False)
        if seq_major and source is not None and source._storage_is_contiguous():
            return source, True
    axes = getattr(t, "_transpose_view_axes", None)
    if axes is None:
        return t, False
    is_view = tuple(axes()) == (0, 2, 1, 3)
    if not is_view and tuple(t._producer_transpose_axes()) != (0, 2, 1, 3):
        return t, False
    if preserve_gradient_edge:
        # Reading the old source bypasses the logical input as an AD target.
        # This inverse storage view keeps that edge and moves no data. A
        # copying transpose instead stays in its own dense logical layout.
        restored = t._storage_permute((0, 2, 1, 3))
        return (restored, True) if restored._storage_is_contiguous() else (t, False)
    if is_view:
        source = t._transpose_view_source()
        if source is not None:
            return source, True
    inputs = t._inputs()
    return (inputs[0], True) if inputs else (t, False)


def _supports(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, allow_reduced_precision=False):
    if not all(_jittor_dtype_name(t.dtype) == "float32" for t in (query, key, value)):
        return False
    from jittor.nn.functional.attention import _capture_prefers_batched_fp32

    if (not dropout_p and _capture_prefers_batched_fp32(query, key)
            and _output_requires_grad(query, key, value)):
        return False
    return True


def _fused_attention_f32(query, key, value, attn_mask=None, dropout_p=0.0,
                         is_causal=False, scale=None, enable_gqa=False):
    """Run float32 attention tile by tile, or return None to decline.

    With `enable_gqa`, `key` and `value` may have fewer heads than `query`,
    each shared by `query heads / key heads` consecutive query heads.
    """
    dropout_p = float(dropout_p or 0.0)
    if not 0.0 <= dropout_p < 1.0:
        return None
    if len(query.shape) != 4 or tuple(key.shape) != tuple(value.shape) \
            or len(key.shape) != 4 or query.shape[0] != key.shape[0] \
            or query.shape[3] != key.shape[3]:
        return None
    query_heads, key_heads = int(query.shape[1]), int(key.shape[1])
    if key_heads != query_heads and not (
            enable_gqa and key_heads > 0 and query_heads % key_heads == 0):
        return None
    group = query_heads // key_heads
    if not 0 < int(query.shape[3]) <= _MAX_HEAD_DIM:
        return None
    # A mask used to decline outright, and Transformers builds an explicit
    # causal one whenever `torch.compiler.is_compiling()` -- so a captured
    # Qwen3 step materialized every [L, L] score matrix instead.
    b, h, lq, _ = (int(size) for size in query.shape)
    lk = int(key.shape[2])
    training = _output_requires_grad(query, key, value)
    shape = (b, h, lq, lk)
    mask = None
    if not training and not dropout_p and not _use_short_forward(lq, lk, query.shape[-1], b * h):
        mask = _factorized_mask(attn_mask, shape)
    if mask is None:
        mask = _mask_layout(attn_mask, shape)
    if mask is None:
        return None
    scale = float(scale) if scale is not None else float(query.shape[3]) ** -0.5
    if not training and not dropout_p and group == 1:
        viewed = _forward_view(query, key, value, scale, bool(is_causal), mask)
        if viewed is not None:
            return viewed
    (query, q_seq), (key, k_seq), (value, v_seq) = (
        _physical(t, preserve_gradient_edge=training) for t in (query, key, value))
    call = _Call(scale, bool(is_causal), mask, (q_seq, k_seq, v_seq), dropout_p, group)
    if training:
        # Ordinary non-grouped training builds the same backward with native
        # graph operations. Kept/captured graphs retain their existing owner.
        from jittor._runtime import step_capture
        native_vjp = (group == 1 and not jt.flags.keep_graph
                      and not step_capture.active() and not step_capture.tracing()
                      and _native_vjp_factory().native_vjp_enabled)
        if native_vjp:
            out = _forward(query, key, value, call, True)[0]
        else:
            out = _FusedAttentionF32.apply(query, key, value, call)
    else:
        out = _forward(query, key, value, call, need_normalizer=False)[0]
    return out.transpose(0, 2, 1, 3) if q_seq else out


register_kernel("nn.fused_attention", "cuda", _fused_attention_f32, supports=_supports)
register_kernel("nn.memory_efficient_attention", "cuda", _fused_attention_f32,
                supports=lambda query, key, value, **kwargs:
                    all(_jittor_dtype_name(t.dtype) == 'float32' for t in (query, key, value)))


def _fused_attention_f32_gqa(query, key, value, **kwargs):
    return _fused_attention_f32(query, key, value, enable_gqa=True, **kwargs)


register_kernel("nn.fused_attention_gqa", "cuda", _fused_attention_f32_gqa, supports=_supports)
