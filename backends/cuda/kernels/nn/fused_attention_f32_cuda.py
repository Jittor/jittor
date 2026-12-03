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
#: For the fused FP32 delta kernel (`row_delta_fused`), `dO . O` stays accurate
#: to FP32 backward precision across sharp real-world transformer attention rows
#: (including causal sinks and padding). Only extreme near-singular rows in
#: `(0.999999, 1.0)` recompute in double precision.
_RECOMPUTE_INV_ABOVE_FUSED = 0.999999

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
    const float* seed;
    float keep;
    __device__ __forceinline__ uint2 load_key() const {
        return make_uint2(
            (unsigned)(int)(seed[0] * 2147483647.0f),
            (unsigned)(int)(seed[1] * 2147483647.0f));
    }
    __device__ __forceinline__ void mask_with_key(uint2 key, int bh, int row, int col4, float (&z)[4]) const {
        uint4 counter = make_uint4((unsigned)col4, (unsigned)row, (unsigned)bh, 0u);
        uint4 bits = curand_Philox4x32_10(counter, key);
        const float threshold = keep * 4294967296.0f;
        const float scale = 1.f / keep;
        z[0] = (float)bits.x < threshold ? scale : 0.f;
        z[1] = (float)bits.y < threshold ? scale : 0.f;
        z[2] = (float)bits.z < threshold ? scale : 0.f;
        z[3] = (float)bits.w < threshold ? scale : 0.f;
    }
    __device__ __forceinline__ void mask(int bh, int row, int col4, float (&z)[4]) const {
        mask_with_key(load_key(), bh, row, col4, z);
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
    if (inv <= 0.f) {
        if (tid == 0) delta[(size_t)bh * lq + row] = 0.;
        return;
    }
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

// Fused row_delta: computes dO . O directly in registers for diffuse rows
// (eliminating separate grad_out * out, .sum(-1), transpose, and float64 cast
// kernels), falling back to exact double recomputation only on near-singular rows.
constexpr int FUSED_DELTA_THREADS = 256;
constexpr int FUSED_DELTA_WARPS = FUSED_DELTA_THREADS / 32;

template <int D, bool CAUSAL, int MASK, bool DROPOUT, int GROUP_LANES>
__device__ __noinline__ float row_delta_recompute_singular(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ dob_row,
        int bh, int row, int lk, int lane, unsigned group_mask,
        float scale, float top, float inv,
        Mask mask, Rows ql, Rows kl, Rows vl, Dropout dropout) {
    const RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const long long mask_base = MASK ? mask.base(bh) : 0;
    const float* qr = qb[row];
    const bool vec_ok = ((D & 3) == 0)
        && (((reinterpret_cast<size_t>(qr) | reinterpret_cast<size_t>(dob_row)
              | reinterpret_cast<size_t>(kb.p) | reinterpret_cast<size_t>(vb.p)) & 15u) == 0)
        && (((kb.stride | vb.stride) & 3) == 0);
    double weighted = 0., total = 0.;
    for (int col = lane; col < lk; col += GROUP_LANES) {
        if (CAUSAL && col > row) continue;
        float score = 0.f, dp = 0.f;
        if constexpr ((D & 3) == 0) {
            if (vec_ok) {
                const float4* q4 = reinterpret_cast<const float4*>(qr);
                const float4* do4 = reinterpret_cast<const float4*>(dob_row);
                const float4* k4 = reinterpret_cast<const float4*>(kb[col]);
                const float4* v4 = reinterpret_cast<const float4*>(vb[col]);
                #pragma unroll 4
                for (int d4 = 0; d4 < D / 4; d4++) {
                    const float4 qv = q4[d4], kv = k4[d4], ov = do4[d4], vv = v4[d4];
                    score = fmaf(__fmul_rn(qv.x, scale), kv.x, score);
                    score = fmaf(__fmul_rn(qv.y, scale), kv.y, score);
                    score = fmaf(__fmul_rn(qv.z, scale), kv.z, score);
                    score = fmaf(__fmul_rn(qv.w, scale), kv.w, score);
                    dp = fmaf(ov.x, vv.x, dp);
                    dp = fmaf(ov.y, vv.y, dp);
                    dp = fmaf(ov.z, vv.z, dp);
                    dp = fmaf(ov.w, vv.w, dp);
                }
            } else {
                #pragma unroll 4
                for (int d = 0; d < D; d++) {
                    score = fmaf(__fmul_rn(qr[d], scale), kb[col][d], score);
                    dp = fmaf(dob_row[d], vb[col][d], dp);
                }
            }
        } else {
            #pragma unroll 4
            for (int d = 0; d < D; d++) {
                score = fmaf(__fmul_rn(qr[d], scale), kb[col][d], score);
                dp = fmaf(dob_row[d], vb[col][d], dp);
            }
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
    #pragma unroll
    for (int offset = GROUP_LANES >> 1; offset > 0; offset >>= 1) {
        weighted += __shfl_down_sync(group_mask, weighted, offset, GROUP_LANES);
        total += __shfl_down_sync(group_mask, total, offset, GROUP_LANES);
    }
    return (float)(total > 0. ? weighted / total : 0.);
}

template <int D, bool CAUSAL, int MASK, bool DROPOUT>
__global__ void __launch_bounds__(FUSED_DELTA_THREADS, 4) row_delta_fused(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ dout,
        const float* __restrict__ out, const float* __restrict__ normalizer,
        float* __restrict__ delta, int lq, int lk, int bh_total, float scale, float recompute_inv,
        Mask mask, Rows ql, Rows kl, Rows vl, Rows ol, Rows dol, Dropout dropout) {
    constexpr bool HALF_WARP = (D <= 64) && ((D & 3) == 0);
    constexpr int GROUP_LANES = HALF_WARP ? 16 : 32;
    constexpr int ROWS_PER_BLOCK = FUSED_DELTA_THREADS / GROUP_LANES;
    const int group = HALF_WARP ? (threadIdx.x >> 4) : (threadIdx.x >> 5);
    const int lane = threadIdx.x & (GROUP_LANES - 1);
    const int64_t total_rows = (int64_t)bh_total * (int64_t)lq;
    const unsigned group_mask = HALF_WARP
        ? ((threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu)
        : 0xffffffffu;
    for (int64_t idx = (int64_t)blockIdx.x * ROWS_PER_BLOCK + group; idx < total_rows;
         idx += (int64_t)gridDim.x * ROWS_PER_BLOCK) {
    int bh, row;
    if (ol.head == D && dol.head == D && ol.heads > 1) {
        const int64_t h = idx % ol.heads;
        const int64_t bl = idx / ol.heads;
        const int64_t b = bl / lq;
        row = (int)(bl - b * lq);
        bh = (int)(b * ol.heads + h);
    } else {
        const int64_t bh64 = idx / lq;
        bh = (int)bh64;
        row = (int)(idx - bh64 * lq);
    }
    const size_t index = ((size_t)bh * lq + row) * 2;
    const float top = normalizer[index], inv = normalizer[index + 1];
    if (inv <= 0.f) {
        if (lane == 0) delta[(size_t)bh * lq + row] = 0.f;
        continue;
    }
    const RowPtr<const float> dob(dout, dol, bh);
    if (!(inv > recompute_inv)) {
        const RowPtr<const float> ob(out, ol, bh);
        const float* dop = dob[row];
        const float* op = ob[row];
        float acc = 0.f;
        if constexpr ((D & 3) == 0) {
            if (((reinterpret_cast<size_t>(dop) | reinterpret_cast<size_t>(op)) & 15u) == 0) {
                #pragma unroll
                for (int d4 = lane; d4 < D / 4; d4 += GROUP_LANES) {
                    const float4 a = reinterpret_cast<const float4*>(dop)[d4];
                    const float4 b = reinterpret_cast<const float4*>(op)[d4];
                    acc = fmaf(a.x, b.x, acc);
                    acc = fmaf(a.y, b.y, acc);
                    acc = fmaf(a.z, b.z, acc);
                    acc = fmaf(a.w, b.w, acc);
                }
            } else {
                for (int d = lane; d < D; d += GROUP_LANES) acc = fmaf(dop[d], op[d], acc);
            }
        } else {
            for (int d = lane; d < D; d += GROUP_LANES) acc = fmaf(dop[d], op[d], acc);
        }
        #pragma unroll
        for (int offset = GROUP_LANES >> 1; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(group_mask, acc, offset, GROUP_LANES);
        if (lane == 0) delta[(size_t)bh * lq + row] = acc;
        continue;
    }
    const float res = row_delta_recompute_singular<D, CAUSAL, MASK, DROPOUT, GROUP_LANES>(
        q, k, v, dob[row], bh, row, lk, lane, group_mask, scale, top, inv,
        mask, ql, kl, vl, dropout);
    if (lane == 0) delta[(size_t)bh * lq + row] = res;
    }
}

__device__ __forceinline__ int swiz64(int row, int col4) {
    return (row << 6) + ((col4 ^ ((row >> 2) & 15)) << 2);
}

__device__ __forceinline__ int swiz32(int row, int col4) {
    return (row << 5) + ((col4 ^ ((row >> 2) & 7)) << 2);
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
    bool q_huge_local = false;
    if constexpr ((D & 3) == 0) {
        if (q_al) {
            constexpr int D4 = D / 4;
            for (int i = threadIdx.x; i < BQ * D4; i += THREADS) {
                const int r = i / D4, c4 = (i - r * D4) * 4;
                if (q0 + r < lq) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb[q0 + r] + c4);
                    const float sx = q4.x * scale, sy = q4.y * scale, sz = q4.z * scale, sw = q4.w * scale;
                    if constexpr (MASK >= 2) {
                        q_huge_local |= !(fabsf(sx) <= 1e14f) || !(fabsf(sy) <= 1e14f)
                                     || !(fabsf(sz) <= 1e14f) || !(fabsf(sw) <= 1e14f);
                    }
                    sq[(c4 + 0) * QP + r] = sx;
                    sq[(c4 + 1) * QP + r] = sy;
                    sq[(c4 + 2) * QP + r] = sz;
                    sq[(c4 + 3) * QP + r] = sw;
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
                const float sv = q0 + r < lq ? qb[q0 + r][c] * scale : 0.f;
                if constexpr (MASK >= 2) q_huge_local |= !(fabsf(sv) <= 1e14f);
                sq[c * QP + r] = sv;
            }
        }
    } else {
        for (int i = threadIdx.x; i < BQ * D; i += THREADS) {
            const int r = i / D, c = i - r * D;
            const float sv = q0 + r < lq ? qb[q0 + r][c] * scale : 0.f;
            if constexpr (MASK >= 2) q_huge_local |= !(fabsf(sv) <= 1e14f);
            sq[c * QP + r] = sv;
        }
    }
    const bool q_safe_for_sentinel = (MASK >= 2) ? !__syncthreads_or(q_huge_local) : true;

    float m[RPT], l[RPT], acc[RPT][DPT];
    unsigned vis_bits = 0u;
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
                else if (!__syncthreads_or(any_non_sentinel)) {
                    bool k_huge = !q_safe_for_sentinel;
                    if (!k_huge) {
                        for (int i = threadIdx.x; i < BK * D; i += THREADS) {
                            const int r = i / D, c = i - r * D;
                            if (k0 + r < lk && !(fabsf(kb[k0 + r][c]) <= 1e14f)) {
                                k_huge = true;
                                break;
                            }
                        }
                    }
                    shown = __syncthreads_or(k_huge) ? 1 : -1;
                }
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
                int c_vis = 0;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int col = k0 + tx * 4 + c;
                    if (col >= lk || (CAUSAL && col > row)) s[r][c] = -INFINITY;
                    else if (MASK >= 2 && shown != 2 && row < lq) s[r][c] += bias[r][c];
                    else if (MASK == 1 && shown == 1 && row < lq)
                        s[r][c] = mea::masked<MASK>(s[r][c], mask, mask_base
                            + row * mask.row_stride + col * mask.col_stride);
                    if (normalizer) c_vis += (s[r][c] > -INFINITY);
                    top = fmaxf(top, s[r][c]);
                }
                if (normalizer) {
                    c_vis += __shfl_xor_sync(0xffffffff, c_vis, 8);
                    c_vis += __shfl_xor_sync(0xffffffff, c_vis, 4);
                    c_vis += __shfl_xor_sync(0xffffffff, c_vis, 2);
                    c_vis += __shfl_xor_sync(0xffffffff, c_vis, 1);
                    int cur_v = (int)((vis_bits >> (2 * r)) & 3u);
                    int nxt_v = cur_v + c_vis;
                    if (nxt_v > 2) nxt_v = 2;
                    vis_bits = (vis_bits & ~(3u << (2 * r))) | ((unsigned)nxt_v << (2 * r));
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
            const unsigned vis_r = (vis_bits >> (2 * r)) & 3u;
            normalizer[index] = m[r];
            normalizer[index + 1] = (vis_r == 1u && inv > 0.f) ? -inv : inv;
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

// High-throughput FP32 forward for 32 <= D <= 64 (D % 4 == 0): 64x64 tiles,
// 128 threads (8x16), 8x4 register tile (2.67 FMAs/float, outer-product FMA
// order for zero RAW stalls, hoisted swiz64 base pointers), row-major
// XOR-swizzled 48 KB SMEM (zero bank conflicts, 2 blocks/SM = 256 threads/SM =
// 2 warps/scheduler on sm_89 with 100% SMEM carveout), 100% float4 loads/stores.
constexpr int FWD64_THREADS = 128;

template <int D, bool CAUSAL, int MASK, bool DROPOUT, int KEY_WIDTH = 0>
__global__ void __launch_bounds__(FWD64_THREADS, 2) forward_d64(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o, float* __restrict__ normalizer,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Dropout dropout, mea::Rows ol) {
    constexpr int BQ = 64, BK = 64;
    constexpr int D4 = D / 4;
    extern __shared__ float smem[];
    float* sq = smem;               // Q*scale [64][64], swizzled
    float* skv = sq + 4096;         // K [64][64] then V [64][64], swizzled
    float* sp = skv + 4096;         // P [64][64], swizzled
    const int bh = blockIdx.y, q0 = blockIdx.x * BQ;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> obase(o, ol, bh);
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const long long mask_base = MASK ? mask.base(bh) : 0;
    const bool q_al = ((reinterpret_cast<size_t>(qb.p) & 15u) == 0) && ((qb.stride & 3) == 0);
    const bool k_al = ((reinterpret_cast<size_t>(kb.p) & 15u) == 0) && ((kb.stride & 3) == 0);
    const bool v_al = ((reinterpret_cast<size_t>(vb.p) & 15u) == 0) && ((vb.stride & 3) == 0);
    const bool o_al = ((reinterpret_cast<size_t>(obase.p) & 15u) == 0) && ((obase.stride & 3) == 0);

    bool q_huge_local = false;
    for (int i = tid; i < 64 * D4; i += FWD64_THREADS) {
        const int r = i / D4, c4 = i - r * D4;
        float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < lq) {
            const float* src = qb[q0 + r] + c4 * 4;
            if (q_al) q4 = *reinterpret_cast<const float4*>(src);
            else q4 = make_float4(src[0], src[1], src[2], src[3]);
            q4.x = __fmul_rn(q4.x, scale);
            q4.y = __fmul_rn(q4.y, scale);
            q4.z = __fmul_rn(q4.z, scale);
            q4.w = __fmul_rn(q4.w, scale);
            if constexpr (MASK >= 2) {
                q_huge_local |= !(fabsf(q4.x) <= 1e14f) || !(fabsf(q4.y) <= 1e14f)
                             || !(fabsf(q4.z) <= 1e14f) || !(fabsf(q4.w) <= 1e14f);
            }
        }
        *reinterpret_cast<float4*>(sq + mea::swiz64(r, c4)) = q4;
    }
    const bool q_safe_for_sentinel = (MASK >= 2) ? !__syncthreads_or(q_huge_local) : true;

    float m[8], l[8], acc[8][4];
    unsigned vis_bits = 0u;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        m[r] = -INFINITY; l[r] = 0.f;
        acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
    }
    const int q_lim = min(BQ, lq - q0);
    const bool warp_has_q = ((ty & ~1) * 8) < q_lim;
    const int kend = CAUSAL ? min(lk, q0 + BQ) : lk;
    bool skipped_sentinel = false;
    for (int pass = 0; pass < 2; ++pass) {
        for (int k0 = 0; k0 < kend; k0 += BK) {
            const int k_lim = min(BK, lk - k0);
            const int k_j4 = (k_lim + 3) >> 2;
            int shown = 2;
            if constexpr (MASK >= 2) {
                bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
                if (MASK == 2 && mask.row_stride == 0) {
                    float b0[4];
                    mea::bias4(mask, mask_base, k0 + tx * 4, lk, b0);
                    const int max_row = min(lq - 1, q0 + BQ - 1);
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int col = k0 + tx * 4 + c;
                        if (col < lk && (!CAUSAL || col <= max_row)) {
                            const float bv = b0[c];
                            any_non_neginf |= (bv != -INFINITY);
                            any_non_sentinel |= !(bv <= -1e38f);
                            all_zero &= (bv == 0.f);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        const int row = q0 + ty * 8 + r;
                        if (row < lq) {
                            float br[4];
                            if constexpr (MASK == 3)
                                mea::factorized_bias4<KEY_WIDTH>(mask, mask_base + row,
                                                                 k0 + tx * 4, lk, br);
                            else
                                mea::bias4(mask, mask_base + row * mask.row_stride,
                                           k0 + tx * 4, lk, br);
                            #pragma unroll
                            for (int c = 0; c < 4; c++) {
                                const int col = k0 + tx * 4 + c;
                                if (col < lk && (!CAUSAL || col <= row)) {
                                    const float bv = br[c];
                                    any_non_neginf |= (bv != -INFINITY);
                                    any_non_sentinel |= !(bv <= -1e38f);
                                    all_zero &= (bv == 0.f);
                                }
                            }
                        }
                    }
                }
                if (!__syncthreads_or(any_non_neginf)) shown = 0;
                else if (!__syncthreads_or(any_non_sentinel)) {
                    bool k_huge = !q_safe_for_sentinel;
                    if (!k_huge) {
                        for (int i = tid; i < k_lim * D4; i += FWD64_THREADS) {
                            const int r = i / D4, c4 = i - r * D4;
                            const float* src = kb[k0 + r] + c4 * 4;
                            const float4 k4 = k_al ? *reinterpret_cast<const float4*>(src)
                                                   : make_float4(src[0], src[1], src[2], src[3]);
                            if (!(fabsf(k4.x) <= 1e14f) || !(fabsf(k4.y) <= 1e14f)
                                    || !(fabsf(k4.z) <= 1e14f) || !(fabsf(k4.w) <= 1e14f)) {
                                k_huge = true;
                                break;
                            }
                        }
                    }
                    shown = __syncthreads_or(k_huge) ? 1 : -1;
                }
                else shown = __syncthreads_and(all_zero) ? 2 : 1;
            } else if constexpr (MASK == 1) {
                bool any_shown = false, all_shown = true;
                const uint8_t* mptr = static_cast<const uint8_t*>(mask.data) + mask_base;
                if (!CAUSAL && mask.col_stride == 1 && (k0 + BK <= lk) && (q0 + BQ <= lq)
                        && ((reinterpret_cast<size_t>(mptr + k0) & 3u) == 0)
                        && ((mask.row_stride & 3) == 0)) {
                    constexpr int kVecCols = BK / 4;
                    constexpr int kVecs = BQ * kVecCols;
                    for (int i = tid; i < kVecs; i += FWD64_THREADS) {
                        const int row = q0 + (i >> 4);
                        const int col4 = k0 + ((i & 15) << 2);
                        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(
                            mptr + row * mask.row_stride + col4);
                        any_shown |= (v4 != 0u);
                        all_shown &= (v4 == 0x01010101u);
                    }
                } else {
                    for (int i = tid; i < BQ * BK; i += FWD64_THREADS) {
                        const int row = q0 + (i >> 6), col = k0 + (i & 63);
                        if (row >= lq || col >= lk || (CAUSAL && col > row)) continue;
                        const bool s_ok = static_cast<const bool*>(mask.data)[
                            mask_base + row * mask.row_stride + col * mask.col_stride];
                        any_shown |= s_ok;
                        all_shown &= s_ok;
                    }
                }
                if (!__syncthreads_or(any_shown)) shown = 0;
                else shown = __syncthreads_and(all_shown) ? 2 : 1;
            }
            if (pass == 0) {
                if (shown == 0) continue;
                if (shown < 0) { skipped_sentinel = true; continue; }
            } else {
                if (shown >= 0) continue;
            }
            __syncthreads();
            const int k_rows = k_j4 * 4;
            for (int i = tid; i < k_rows * D4; i += FWD64_THREADS) {
                const int r = i / D4, c4 = i - r * D4;
                float4 k4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + r < lk) {
                    const float* src = kb[k0 + r] + c4 * 4;
                    if (k_al) k4 = *reinterpret_cast<const float4*>(src);
                    else k4 = make_float4(src[0], src[1], src[2], src[3]);
                }
                *reinterpret_cast<float4*>(skv + mea::swiz64(r, c4)) = k4;
            }
            __syncthreads();
            if (warp_has_q) {
                float s[8][4];
                #pragma unroll
                for (int r = 0; r < 8; r++) s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.f;
                const int qrow0 = ty << 9;
                const int krow0 = tx << 8;
                const int ty2 = ty << 1;
                #pragma unroll 4
                for (int d4 = 0; d4 < D4; d4++) {
                    const float* qb0 = sq + qrow0 + ((d4 ^ ty2) << 2);
                    const float* qb1 = sq + qrow0 + 256 + ((d4 ^ (ty2 + 1)) << 2);
                    const float* kb0 = skv + krow0 + ((d4 ^ tx) << 2);
                    float4 qv[8], kv[4];
                    qv[0] = *reinterpret_cast<const float4*>(qb0);
                    qv[1] = *reinterpret_cast<const float4*>(qb0 + 64);
                    qv[2] = *reinterpret_cast<const float4*>(qb0 + 128);
                    qv[3] = *reinterpret_cast<const float4*>(qb0 + 192);
                    qv[4] = *reinterpret_cast<const float4*>(qb1);
                    qv[5] = *reinterpret_cast<const float4*>(qb1 + 64);
                    qv[6] = *reinterpret_cast<const float4*>(qb1 + 128);
                    qv[7] = *reinterpret_cast<const float4*>(qb1 + 192);
                    kv[0] = *reinterpret_cast<const float4*>(kb0);
                    kv[1] = *reinterpret_cast<const float4*>(kb0 + 64);
                    kv[2] = *reinterpret_cast<const float4*>(kb0 + 128);
                    kv[3] = *reinterpret_cast<const float4*>(kb0 + 192);
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        s[r][0] = fmaf(qv[r].x, kv[0].x, s[r][0]);
                        s[r][1] = fmaf(qv[r].x, kv[1].x, s[r][1]);
                        s[r][2] = fmaf(qv[r].x, kv[2].x, s[r][2]);
                        s[r][3] = fmaf(qv[r].x, kv[3].x, s[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        s[r][0] = fmaf(qv[r].y, kv[0].y, s[r][0]);
                        s[r][1] = fmaf(qv[r].y, kv[1].y, s[r][1]);
                        s[r][2] = fmaf(qv[r].y, kv[2].y, s[r][2]);
                        s[r][3] = fmaf(qv[r].y, kv[3].y, s[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        s[r][0] = fmaf(qv[r].z, kv[0].z, s[r][0]);
                        s[r][1] = fmaf(qv[r].z, kv[1].z, s[r][1]);
                        s[r][2] = fmaf(qv[r].z, kv[2].z, s[r][2]);
                        s[r][3] = fmaf(qv[r].z, kv[3].z, s[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        s[r][0] = fmaf(qv[r].w, kv[0].w, s[r][0]);
                        s[r][1] = fmaf(qv[r].w, kv[1].w, s[r][1]);
                        s[r][2] = fmaf(qv[r].w, kv[2].w, s[r][2]);
                        s[r][3] = fmaf(qv[r].w, kv[3].w, s[r][3]);
                    }
                }
                float b_shared[4];
                if constexpr (MASK == 2) {
                    if (shown != 2 && mask.row_stride == 0)
                        mea::bias4(mask, mask_base, k0 + tx * 4, lk, b_shared);
                }
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    const int row = q0 + ty * 8 + r;
                    float br[4];
                    if constexpr (MASK >= 2) {
                        if (shown != 2 && row < lq) {
                            if constexpr (MASK == 3)
                                mea::factorized_bias4<KEY_WIDTH>(mask, mask_base + row,
                                                                 k0 + tx * 4, lk, br);
                            else if (mask.row_stride == 0) {
                                br[0] = b_shared[0]; br[1] = b_shared[1];
                                br[2] = b_shared[2]; br[3] = b_shared[3];
                            } else {
                                mea::bias4(mask, mask_base + row * mask.row_stride,
                                           k0 + tx * 4, lk, br);
                            }
                        }
                    }
                    float top = -INFINITY;
                    int c_vis = 0;
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int col = k0 + tx * 4 + c;
                        if (col >= lk || (CAUSAL && col > row)) s[r][c] = -INFINITY;
                        else if constexpr (MASK >= 2) {
                            if (shown != 2 && row < lq) s[r][c] += br[c];
                        } else if constexpr (MASK == 1) {
                            if (shown == 1 && row < lq)
                                s[r][c] = mea::masked<MASK>(s[r][c], mask, mask_base
                                    + row * mask.row_stride + col * mask.col_stride);
                        }
                        if (normalizer) c_vis += (s[r][c] > -INFINITY);
                        top = fmaxf(top, s[r][c]);
                    }
                    if (normalizer) {
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 8);
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 4);
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 2);
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 1);
                        int cur_v = (int)((vis_bits >> (2 * r)) & 3u);
                        int nxt_v = cur_v + c_vis;
                        if (nxt_v > 2) nxt_v = 2;
                        vis_bits = (vis_bits & ~(3u << (2 * r))) | ((unsigned)nxt_v << (2 * r));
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
                    acc[r][0] *= keep; acc[r][1] *= keep; acc[r][2] *= keep; acc[r][3] *= keep;
                    if constexpr (DROPOUT) {
                        float z[4];
                        dropout.mask(bh, row, (k0 >> 2) + tx, z);
                        s[r][0] *= z[0]; s[r][1] *= z[1]; s[r][2] *= z[2]; s[r][3] *= z[3];
                    }
                    *reinterpret_cast<float4*>(sp + mea::swiz64(ty * 8 + r, tx)) =
                        make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
                }
            }
            __syncthreads();
            const int v_rows = k_j4 * 4;
            for (int i = tid; i < v_rows * D4; i += FWD64_THREADS) {
                const int r = i / D4, c4 = i - r * D4;
                float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + r < lk) {
                    const float* src = vb[k0 + r] + c4 * 4;
                    if (v_al) v4 = *reinterpret_cast<const float4*>(src);
                    else v4 = make_float4(src[0], src[1], src[2], src[3]);
                }
                *reinterpret_cast<float4*>(skv + mea::swiz64(r, c4)) = v4;
            }
            __syncthreads();
            if (warp_has_q && tx < D4) {
                const int prow0 = ty << 9;
                const int ty2 = ty << 1;
                #pragma unroll 4
                for (int j4 = 0; j4 < k_j4; j4++) {
                    const float* pb0 = sp + prow0 + ((j4 ^ ty2) << 2);
                    const float* pb1 = sp + prow0 + 256 + ((j4 ^ (ty2 + 1)) << 2);
                    const float* vb0 = skv + (j4 << 8) + ((tx ^ j4) << 2);
                    float4 pv[8], vv[4];
                    pv[0] = *reinterpret_cast<const float4*>(pb0);
                    pv[1] = *reinterpret_cast<const float4*>(pb0 + 64);
                    pv[2] = *reinterpret_cast<const float4*>(pb0 + 128);
                    pv[3] = *reinterpret_cast<const float4*>(pb0 + 192);
                    pv[4] = *reinterpret_cast<const float4*>(pb1);
                    pv[5] = *reinterpret_cast<const float4*>(pb1 + 64);
                    pv[6] = *reinterpret_cast<const float4*>(pb1 + 128);
                    pv[7] = *reinterpret_cast<const float4*>(pb1 + 192);
                    vv[0] = *reinterpret_cast<const float4*>(vb0);
                    vv[1] = *reinterpret_cast<const float4*>(vb0 + 64);
                    vv[2] = *reinterpret_cast<const float4*>(vb0 + 128);
                    vv[3] = *reinterpret_cast<const float4*>(vb0 + 192);
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        acc[r][0] = fmaf(pv[r].x, vv[0].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].x, vv[0].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].x, vv[0].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].x, vv[0].w, acc[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        acc[r][0] = fmaf(pv[r].y, vv[1].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].y, vv[1].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].y, vv[1].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].y, vv[1].w, acc[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        acc[r][0] = fmaf(pv[r].z, vv[2].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].z, vv[2].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].z, vv[2].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].z, vv[2].w, acc[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        acc[r][0] = fmaf(pv[r].w, vv[3].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].w, vv[3].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].w, vv[3].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].w, vv[3].w, acc[r][3]);
                    }
                }
            }
        }
        if (pass == 0) {
            if (!skipped_sentinel) break;
            bool any_empty = false;
            #pragma unroll
            for (int r = 0; r < 8; r++)
                if (q0 + ty * 8 + r < lq && !(m[r] > -1e30f)) any_empty = true;
            if (!__syncthreads_or(any_empty)) break;
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const int row = q0 + ty * 8 + r;
        if (row >= lq) continue;
        const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
        if (tx < D4) {
            float* ob = obase[row] + tx * 4;
            if (o_al) {
                *reinterpret_cast<float4*>(ob) = make_float4(
                    acc[r][0] * inv, acc[r][1] * inv, acc[r][2] * inv, acc[r][3] * inv);
            } else {
                ob[0] = acc[r][0] * inv; ob[1] = acc[r][1] * inv;
                ob[2] = acc[r][2] * inv; ob[3] = acc[r][3] * inv;
            }
        }
        if (tx == 0 && normalizer) {
            const size_t index = ((size_t)bh * lq + row) * 2;
            const unsigned vis_r = (vis_bits >> (2 * r)) & 3u;
            normalizer[index] = m[r];
            normalizer[index + 1] = (vis_r == 1u && inv > 0.f) ? -inv : inv;
        }
    }
}

// High-occupancy 4x4 register-tiled FP32 forward for 32 <= D <= 64 (D % 4 == 0)
// on short/medium sequence lengths: BQ=32, BK=64, 128 threads (8x16), 32 KB
// dynamic SMEM (3 blocks/SM = 384 threads/SM on sm_89), balanced q_chunk across
// non-multiple-of-32 lengths, and tail-tile QK skip when tx >= k_j4.
constexpr int FWD32_SMEM = (32 * 64 + 64 * 64 + 32 * 64) * 4;

template <int D, bool CAUSAL, int MASK, bool DROPOUT, int KEY_WIDTH = 0>
__global__ void __launch_bounds__(FWD64_THREADS, 3) forward_d64_r32(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o, float* __restrict__ normalizer,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Dropout dropout, mea::Rows ol) {
    constexpr int BQ = 32, BK = 64;
    constexpr int D4 = D / 4;
    extern __shared__ float smem[];
    float* sq = smem;               // Q*scale [32][64], swizzled
    float* skv = sq + 2048;         // K [64][64] then V [64][64], swizzled
    float* sp = skv + 4096;         // P [32][64], swizzled
    const int bh = blockIdx.y;
    const int q_chunk = (!CAUSAL && gridDim.x > 1 && lq > BQ)
        ? ((((lq + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3) : BQ;
    const int q0 = blockIdx.x * q_chunk;
    const int q_lim = min(q_chunk, max(0, lq - q0));
    if (q_lim <= 0) return;
    const int q_pad4 = ((q_lim + 3) >> 2) * 4;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> obase(o, ol, bh);
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const long long mask_base = MASK ? mask.base(bh) : 0;
    const uint2 drop_key = DROPOUT ? dropout.load_key() : make_uint2(0u, 0u);
    const bool q_al = ((reinterpret_cast<size_t>(qb.p) & 15u) == 0) && ((qb.stride & 3) == 0);
    const bool k_al = ((reinterpret_cast<size_t>(kb.p) & 15u) == 0) && ((kb.stride & 3) == 0);
    const bool v_al = ((reinterpret_cast<size_t>(vb.p) & 15u) == 0) && ((vb.stride & 3) == 0);
    const bool o_al = ((reinterpret_cast<size_t>(obase.p) & 15u) == 0) && ((obase.stride & 3) == 0);

    bool q_huge_local = false;
    for (int i = tid; i < q_pad4 * D4; i += FWD64_THREADS) {
        const int r = i / D4, c4 = i - r * D4;
        float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < q_lim && q0 + r < lq) {
            const float* src = qb[q0 + r] + c4 * 4;
            if (q_al) q4 = *reinterpret_cast<const float4*>(src);
            else q4 = make_float4(src[0], src[1], src[2], src[3]);
            q4.x = __fmul_rn(q4.x, scale);
            q4.y = __fmul_rn(q4.y, scale);
            q4.z = __fmul_rn(q4.z, scale);
            q4.w = __fmul_rn(q4.w, scale);
            if constexpr (MASK >= 2) {
                q_huge_local |= !(fabsf(q4.x) <= 1e14f) || !(fabsf(q4.y) <= 1e14f)
                             || !(fabsf(q4.z) <= 1e14f) || !(fabsf(q4.w) <= 1e14f);
            }
        }
        *reinterpret_cast<float4*>(sq + mea::swiz64(r, c4)) = q4;
    }
    const bool q_safe_for_sentinel = (MASK >= 2) ? !__syncthreads_or(q_huge_local) : true;

    float m[4], l[4], acc[4][4];
    unsigned vis_bits = 0u;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        m[r] = -INFINITY; l[r] = 0.f;
        acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
    }
    const bool warp_has_q = ((ty & ~1) * 4) < q_lim;
    const int kend = CAUSAL ? min(lk, q0 + q_lim) : lk;
    bool skipped_sentinel = false;
    for (int pass = 0; pass < 2; ++pass) {
        for (int k0 = 0; k0 < kend; k0 += BK) {
            const int k_lim = min(BK, lk - k0);
            const int k_j4 = (k_lim + 3) >> 2;
            int shown = 2;
            float b_shared[4] = {0.f, 0.f, 0.f, 0.f};
            if constexpr (MASK >= 2) {
                bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
                if (MASK == 2 && mask.row_stride == 0) {
                    mea::bias4(mask, mask_base, k0 + tx * 4, lk, b_shared);
                    const int max_row = min(lq - 1, q0 + q_lim - 1);
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int col = k0 + tx * 4 + c;
                        if (col < lk && (!CAUSAL || col <= max_row)) {
                            const float bv = b_shared[c];
                            any_non_neginf |= (bv != -INFINITY);
                            any_non_sentinel |= !(bv <= -1e38f);
                            all_zero &= (bv == 0.f);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const int r_loc = ty * 4 + r;
                        const int row = q0 + r_loc;
                        if (r_loc < q_lim && row < lq) {
                            float br[4];
                            if constexpr (MASK == 3)
                                mea::factorized_bias4<KEY_WIDTH>(mask, mask_base + row,
                                                                 k0 + tx * 4, lk, br);
                            else
                                mea::bias4(mask, mask_base + row * mask.row_stride,
                                           k0 + tx * 4, lk, br);
                            #pragma unroll
                            for (int c = 0; c < 4; c++) {
                                const int col = k0 + tx * 4 + c;
                                if (col < lk && (!CAUSAL || col <= row)) {
                                    const float bv = br[c];
                                    any_non_neginf |= (bv != -INFINITY);
                                    any_non_sentinel |= !(bv <= -1e38f);
                                    all_zero &= (bv == 0.f);
                                }
                            }
                        }
                    }
                }
                if (!__syncthreads_or(any_non_neginf)) shown = 0;
                else if (!__syncthreads_or(any_non_sentinel)) {
                    bool k_huge = !q_safe_for_sentinel;
                    if (!k_huge) {
                        for (int i = tid; i < k_lim * D4; i += FWD64_THREADS) {
                            const int r = i / D4, c4 = i - r * D4;
                            const float* src = kb[k0 + r] + c4 * 4;
                            const float4 k4 = k_al ? *reinterpret_cast<const float4*>(src)
                                                   : make_float4(src[0], src[1], src[2], src[3]);
                            if (!(fabsf(k4.x) <= 1e14f) || !(fabsf(k4.y) <= 1e14f)
                                    || !(fabsf(k4.z) <= 1e14f) || !(fabsf(k4.w) <= 1e14f)) {
                                k_huge = true;
                                break;
                            }
                        }
                    }
                    shown = __syncthreads_or(k_huge) ? 1 : -1;
                }
                else shown = __syncthreads_and(all_zero) ? 2 : 1;
            } else if constexpr (MASK == 1) {
                bool any_shown = false, all_shown = true;
                for (int i = tid; i < q_lim * BK; i += FWD64_THREADS) {
                    const int row = q0 + (i >> 6), col = k0 + (i & 63);
                    if (row >= lq || col >= lk || (CAUSAL && col > row)) continue;
                    const bool s_ok = static_cast<const bool*>(mask.data)[
                        mask_base + row * mask.row_stride + col * mask.col_stride];
                    any_shown |= s_ok;
                    all_shown &= s_ok;
                }
                if (!__syncthreads_or(any_shown)) shown = 0;
                else shown = __syncthreads_and(all_shown) ? 2 : 1;
            }
            if (pass == 0) {
                if (shown == 0) continue;
                if (shown < 0) { skipped_sentinel = true; continue; }
            } else {
                if (shown >= 0) continue;
            }
            __syncthreads();
            const int k_rows = k_j4 * 4;
            for (int i = tid; i < k_rows * D4; i += FWD64_THREADS) {
                const int r = i / D4, c4 = i - r * D4;
                float4 k4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + r < lk) {
                    const float* src = kb[k0 + r] + c4 * 4;
                    if (k_al) k4 = *reinterpret_cast<const float4*>(src);
                    else k4 = make_float4(src[0], src[1], src[2], src[3]);
                }
                *reinterpret_cast<float4*>(skv + mea::swiz64(r, c4)) = k4;
            }
            __syncthreads();
            if (warp_has_q) {
                float s[4][4];
                #pragma unroll
                for (int r = 0; r < 4; r++) s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.f;
                if (tx < k_j4) {
                    const int qrow0 = ty << 8;
                    const int krow0 = tx << 8;
                    #pragma unroll 4
                    for (int d4 = 0; d4 < D4; d4++) {
                        const float* qb0 = sq + qrow0 + ((d4 ^ ty) << 2);
                        const float* kb0 = skv + krow0 + ((d4 ^ tx) << 2);
                        float4 qv[4], kv[4];
                        qv[0] = *reinterpret_cast<const float4*>(qb0);
                        qv[1] = *reinterpret_cast<const float4*>(qb0 + 64);
                        qv[2] = *reinterpret_cast<const float4*>(qb0 + 128);
                        qv[3] = *reinterpret_cast<const float4*>(qb0 + 192);
                        kv[0] = *reinterpret_cast<const float4*>(kb0);
                        kv[1] = *reinterpret_cast<const float4*>(kb0 + 64);
                        kv[2] = *reinterpret_cast<const float4*>(kb0 + 128);
                        kv[3] = *reinterpret_cast<const float4*>(kb0 + 192);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            s[r][0] = fmaf(qv[r].x, kv[0].x, s[r][0]);
                            s[r][1] = fmaf(qv[r].x, kv[1].x, s[r][1]);
                            s[r][2] = fmaf(qv[r].x, kv[2].x, s[r][2]);
                            s[r][3] = fmaf(qv[r].x, kv[3].x, s[r][3]);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            s[r][0] = fmaf(qv[r].y, kv[0].y, s[r][0]);
                            s[r][1] = fmaf(qv[r].y, kv[1].y, s[r][1]);
                            s[r][2] = fmaf(qv[r].y, kv[2].y, s[r][2]);
                            s[r][3] = fmaf(qv[r].y, kv[3].y, s[r][3]);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            s[r][0] = fmaf(qv[r].z, kv[0].z, s[r][0]);
                            s[r][1] = fmaf(qv[r].z, kv[1].z, s[r][1]);
                            s[r][2] = fmaf(qv[r].z, kv[2].z, s[r][2]);
                            s[r][3] = fmaf(qv[r].z, kv[3].z, s[r][3]);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            s[r][0] = fmaf(qv[r].w, kv[0].w, s[r][0]);
                            s[r][1] = fmaf(qv[r].w, kv[1].w, s[r][1]);
                            s[r][2] = fmaf(qv[r].w, kv[2].w, s[r][2]);
                            s[r][3] = fmaf(qv[r].w, kv[3].w, s[r][3]);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    const int r_loc = ty * 4 + r;
                    const int row = q0 + r_loc;
                    float br[4];
                    if constexpr (MASK >= 2) {
                        if (shown != 2 && r_loc < q_lim && row < lq) {
                            if constexpr (MASK == 3)
                                mea::factorized_bias4<KEY_WIDTH>(mask, mask_base + row,
                                                                 k0 + tx * 4, lk, br);
                            else if (mask.row_stride == 0) {
                                br[0] = b_shared[0]; br[1] = b_shared[1];
                                br[2] = b_shared[2]; br[3] = b_shared[3];
                            } else {
                                mea::bias4(mask, mask_base + row * mask.row_stride,
                                           k0 + tx * 4, lk, br);
                            }
                        }
                    }
                    float top = -INFINITY;
                    int c_vis = 0;
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const int col = k0 + tx * 4 + c;
                        if (col >= lk || r_loc >= q_lim || (CAUSAL && col > row)) s[r][c] = -INFINITY;
                        else if constexpr (MASK >= 2) {
                            if (shown != 2) s[r][c] += br[c];
                        } else if constexpr (MASK == 1) {
                            if (shown == 1)
                                s[r][c] = mea::masked<MASK>(s[r][c], mask, mask_base
                                    + row * mask.row_stride + col * mask.col_stride);
                        }
                        if (normalizer) c_vis += (s[r][c] > -INFINITY);
                        top = fmaxf(top, s[r][c]);
                    }
                    if (normalizer) {
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 8);
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 4);
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 2);
                        c_vis += __shfl_xor_sync(0xffffffff, c_vis, 1);
                        int cur_v = (int)((vis_bits >> (2 * r)) & 3u);
                        int nxt_v = cur_v + c_vis;
                        if (nxt_v > 2) nxt_v = 2;
                        vis_bits = (vis_bits & ~(3u << (2 * r))) | ((unsigned)nxt_v << (2 * r));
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
                    acc[r][0] *= keep; acc[r][1] *= keep; acc[r][2] *= keep; acc[r][3] *= keep;
                    if constexpr (DROPOUT) {
                        if (tx < k_j4) {
                            float z[4];
                            dropout.mask_with_key(drop_key, bh, row, (k0 >> 2) + tx, z);
                            s[r][0] *= z[0]; s[r][1] *= z[1]; s[r][2] *= z[2]; s[r][3] *= z[3];
                        }
                    }
                    *reinterpret_cast<float4*>(sp + mea::swiz64(r_loc, tx)) =
                        make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
                }
            }
            __syncthreads();
            const int v_rows = k_j4 * 4;
            for (int i = tid; i < v_rows * D4; i += FWD64_THREADS) {
                const int r = i / D4, c4 = i - r * D4;
                float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (k0 + r < lk) {
                    const float* src = vb[k0 + r] + c4 * 4;
                    if (v_al) v4 = *reinterpret_cast<const float4*>(src);
                    else v4 = make_float4(src[0], src[1], src[2], src[3]);
                }
                *reinterpret_cast<float4*>(skv + mea::swiz64(r, c4)) = v4;
            }
            __syncthreads();
            if (warp_has_q && tx < D4) {
                const int prow0 = ty << 8;
                #pragma unroll 4
                for (int j4 = 0; j4 < k_j4; j4++) {
                    const float* pb0 = sp + prow0 + ((j4 ^ ty) << 2);
                    const float* vb0 = skv + (j4 << 8) + ((tx ^ j4) << 2);
                    float4 pv[4], vv[4];
                    pv[0] = *reinterpret_cast<const float4*>(pb0);
                    pv[1] = *reinterpret_cast<const float4*>(pb0 + 64);
                    pv[2] = *reinterpret_cast<const float4*>(pb0 + 128);
                    pv[3] = *reinterpret_cast<const float4*>(pb0 + 192);
                    vv[0] = *reinterpret_cast<const float4*>(vb0);
                    vv[1] = *reinterpret_cast<const float4*>(vb0 + 64);
                    vv[2] = *reinterpret_cast<const float4*>(vb0 + 128);
                    vv[3] = *reinterpret_cast<const float4*>(vb0 + 192);
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        acc[r][0] = fmaf(pv[r].x, vv[0].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].x, vv[0].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].x, vv[0].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].x, vv[0].w, acc[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        acc[r][0] = fmaf(pv[r].y, vv[1].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].y, vv[1].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].y, vv[1].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].y, vv[1].w, acc[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        acc[r][0] = fmaf(pv[r].z, vv[2].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].z, vv[2].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].z, vv[2].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].z, vv[2].w, acc[r][3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        acc[r][0] = fmaf(pv[r].w, vv[3].x, acc[r][0]);
                        acc[r][1] = fmaf(pv[r].w, vv[3].y, acc[r][1]);
                        acc[r][2] = fmaf(pv[r].w, vv[3].z, acc[r][2]);
                        acc[r][3] = fmaf(pv[r].w, vv[3].w, acc[r][3]);
                    }
                }
            }
        }
        if (pass == 0) {
            if (!skipped_sentinel) break;
            bool any_empty = false;
            #pragma unroll
            for (int r = 0; r < 4; r++)
                if (ty * 4 + r < q_lim && q0 + ty * 4 + r < lq && !(m[r] > -1e30f)) any_empty = true;
            if (!__syncthreads_or(any_empty)) break;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int r_loc = ty * 4 + r;
        const int row = q0 + r_loc;
        if (r_loc >= q_lim || row >= lq) continue;
        const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
        if (tx < D4) {
            float* ob = obase[row] + tx * 4;
            if (o_al) {
                *reinterpret_cast<float4*>(ob) = make_float4(
                    acc[r][0] * inv, acc[r][1] * inv, acc[r][2] * inv, acc[r][3] * inv);
            } else {
                ob[0] = acc[r][0] * inv; ob[1] = acc[r][1] * inv;
                ob[2] = acc[r][2] * inv; ob[3] = acc[r][3] * inv;
            }
        }
        if (tx == 0 && normalizer) {
            const size_t index = ((size_t)bh * lq + row) * 2;
            const unsigned vis_r = (vis_bits >> (2 * r)) & 3u;
            normalizer[index] = m[r];
            normalizer[index + 1] = (vis_r == 1u && inv > 0.f) ? -inv : inv;
        }
    }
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

template <int D, bool CAUSAL, int MASK, bool DROPOUT, typename DeltaT = double>
__global__ void __launch_bounds__(THREADS) backward(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ dout,
        const float* __restrict__ normalizer, const DeltaT* __restrict__ delta,
        float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows dkl, mea::Rows dvl, mea::Rows dol, mea::Dropout dropout) {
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
        dob(dout, dol, bh);
    // The key and value gradients have layouts of their own: under grouped
    // heads each query head writes its share to a head of its own, and the
    // shares are summed after the kernel.
    const mea::RowPtr<float> dqb(dq, ql, bh), dkb(dk, dkl, bh), dvb(dv, dvl, bh);
    const int tid = threadIdx.x;
    const long long mask_base = MASK ? mask.base(bh) : 0;
    bool k_huge_local = false;
    for (int i = tid; i < BK * D; i += THREADS) {
        const int r = i / D, c = i - r * D;
        const bool in = k0 + r < lk;
        const float kv = in ? kb[k0 + r][c] : 0.f;
        if constexpr (MASK == 2) k_huge_local |= !(fabsf(kv) <= 1e14f);
        sk[c * KP + r] = kv;
        sv[c * KP + r] = in ? vb[k0 + r][c] : 0.f;
    }
    const bool k_safe_for_sentinel = (MASK == 2) ? !__syncthreads_or(k_huge_local) : true;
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
            bool must_run = !k_safe_for_sentinel;
            if (!must_run && tid < BQ && q0 + tid < lq) {
                const size_t idx = ((size_t)bh * lq + (q0 + tid)) * 2;
                if (!(normalizer[idx] > -1e30f)) must_run = true;
            }
            if (!__syncthreads_or(must_run)) {
                bool q_huge = false;
                for (int i = tid; i < BQ * D; i += THREADS) {
                    const int r = i / D, c = i - r * D;
                    if (q0 + r < lq && !(fabsf(__fmul_rn(qb[q0 + r][c], scale)) <= 1e14f)) {
                        q_huge = true;
                        break;
                    }
                }
                if (!__syncthreads_or(q_huge)) continue;
            }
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
            const float raw_inv_sum = row < lq ? normalizer[index + 1] : 0.f;
            const bool singleton = raw_inv_sum < 0.f;
            const float row_inv_sum = singleton ? -raw_inv_sum : raw_inv_sum;
            const double row_delta = row < lq ? static_cast<double>(delta[(size_t)bh * lq + row]) : 0.;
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
                dsr[c] = singleton ? 0.f
                    : (float)((double)p * ((double)(dp[r][c] * z[c]) - row_delta));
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

// High-throughput FP32 backward for D == 64: 64x64 tiles, 256 threads (16x16),
// 4x4 register tile (~110 regs/thread, 0 spills, 2 warps/scheduler on sm_89)
// across all 5 GEMMs, row-major XOR-swizzled 96 KB SMEM (zero bank conflicts),
// pure FP32 arithmetic, 100% float4 loads/stores, staggered q-tiles for zero
// L2 atomicAdd contention on dQ.
constexpr int BWD64_THREADS = 256;
constexpr int BWD64_BQ = 64, BWD64_BK = 64;
constexpr int BWD64_SMEM = 6 * 64 * 64 * 4;

template <int MASK, bool CAUSAL>
__device__ __forceinline__ int tile_visibility_64(const mea::Mask& mask, long long base,
                                                  int r0, int c0, int lq, int lk) {
    bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
    if (MASK == 2 && mask.row_stride == 0 && mask.col_stride == 1) {
        if (threadIdx.x < BWD64_BK) {
            const int col = c0 + threadIdx.x;
            if (col < lk && (!CAUSAL || col <= min(lq - 1, r0 + BWD64_BQ - 1))) {
                const float v = static_cast<const float*>(mask.data)[base + col];
                any_non_neginf = (v != -INFINITY);
                any_non_sentinel = !(v <= -1e38f);
                all_zero = (v == 0.f);
            }
        }
    } else if (MASK == 2 && !CAUSAL && mask.col_stride == 1
               && (c0 + BWD64_BK <= lk) && (r0 + BWD64_BQ <= lq)
               && ((reinterpret_cast<size_t>(static_cast<const float*>(mask.data) + base + c0) & 15u) == 0)
               && ((mask.row_stride & 3) == 0)) {
        constexpr int kVecCols = BWD64_BK / 4;
        constexpr int kVecs = BWD64_BQ * kVecCols;
        const float* ptr = static_cast<const float*>(mask.data) + base;
        for (int i = threadIdx.x; i < kVecs; i += BWD64_THREADS) {
            const int row = r0 + i / kVecCols;
            const int col4 = c0 + (i % kVecCols) * 4;
            const float4 v = *reinterpret_cast<const float4*>(ptr + row * mask.row_stride + col4);
            any_non_neginf |= (v.x != -INFINITY) || (v.y != -INFINITY)
                              || (v.z != -INFINITY) || (v.w != -INFINITY);
            any_non_sentinel |= !(v.x <= -1e38f) || !(v.y <= -1e38f)
                                || !(v.z <= -1e38f) || !(v.w <= -1e38f);
            all_zero &= (v.x == 0.f) && (v.y == 0.f) && (v.z == 0.f) && (v.w == 0.f);
        }
    } else if (MASK == 1 && !CAUSAL && mask.col_stride == 1
               && (c0 + BWD64_BK <= lk) && (r0 + BWD64_BQ <= lq)
               && ((reinterpret_cast<size_t>(static_cast<const uint8_t*>(mask.data) + base + c0) & 3u) == 0)
               && ((mask.row_stride & 3) == 0)) {
        constexpr int kVecCols = BWD64_BK / 4;
        constexpr int kVecs = BWD64_BQ * kVecCols;
        const uint8_t* ptr = static_cast<const uint8_t*>(mask.data) + base;
        for (int i = threadIdx.x; i < kVecs; i += BWD64_THREADS) {
            const int row = r0 + (i >> 4);
            const int col4 = c0 + ((i & 15) << 2);
            const uint32_t v4 = *reinterpret_cast<const uint32_t*>(ptr + row * mask.row_stride + col4);
            any_non_neginf |= (v4 != 0u);
            any_non_sentinel |= (v4 != 0u);
            all_zero &= (v4 == 0x01010101u);
        }
    } else {
        for (int i = threadIdx.x; i < BWD64_BQ * BWD64_BK; i += BWD64_THREADS) {
            const int row = r0 + (i >> 6), col = c0 + (i & 63);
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

template <int D, bool CAUSAL, int MASK, bool DROPOUT, typename DeltaT = float>
__global__ void __launch_bounds__(BWD64_THREADS, 1) backward_d64(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ dout,
        const float* __restrict__ normalizer, const DeltaT* __restrict__ delta,
        float* dq, float* dk, float* dv,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows dkl, mea::Rows dvl, mea::Rows dol, mea::Dropout dropout) {
    constexpr int D4 = D / 4;
    extern __shared__ float smem[];
    float* sk = smem;                // K  [64][64], swizzled
    float* sv = sk + 4096;           // V  [64][64], swizzled
    float* sq = sv + 4096;           // Q  [64][64], swizzled
    float* sdo = sq + 4096;          // dO [64][64], swizzled
    float* sp = sdo + 4096;          // P  [64][64], swizzled
    float* sds = sp + 4096;          // dS [64][64], swizzled
    const int bh = blockIdx.y;
    // Balance key blocks evenly across non-multiple-of-64 lengths (e.g. L=68 -> 36+32
    // instead of 64+4) rounded up to a multiple of 4 so k0%4==0 for dropout.mask & float4.
    const int k_chunk = (!CAUSAL && gridDim.x > 1 && lk > BWD64_BK)
        ? ((((lk + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3) : BWD64_BK;
    const int k0 = blockIdx.x * k_chunk;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh),
        dob(dout, dol, bh);
    const mea::RowPtr<float> dqb(dq, ql, bh), dkb(dk, dkl, bh), dvb(dv, dvl, bh);
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const long long mask_base = MASK ? mask.base(bh) : 0;

    const bool q_al = ((reinterpret_cast<size_t>(qb.p) & 15u) == 0) && ((qb.stride & 3) == 0);
    const bool k_al = ((reinterpret_cast<size_t>(kb.p) & 15u) == 0) && ((kb.stride & 3) == 0);
    const bool v_al = ((reinterpret_cast<size_t>(vb.p) & 15u) == 0) && ((vb.stride & 3) == 0);
    const bool do_al = ((reinterpret_cast<size_t>(dob.p) & 15u) == 0) && ((dob.stride & 3) == 0);
    const bool dq_al = ((reinterpret_cast<size_t>(dqb.p) & 15u) == 0) && ((dqb.stride & 3) == 0);
    const bool dk_al = ((reinterpret_cast<size_t>(dkb.p) & 15u) == 0) && ((dkb.stride & 3) == 0);
    const bool dv_al = ((reinterpret_cast<size_t>(dvb.p) & 15u) == 0) && ((dvb.stride & 3) == 0);
    const bool single_k_block = (gridDim.x == 1);
    const int split_z = gridDim.z;
    const int z_idx = blockIdx.z;

    const int k_lim = min(k_chunk, max(0, lk - k0));
    if (k_lim <= 0) return;
    const int k_j4 = (k_lim + 3) >> 2;
    const int k_pad4 = k_j4 * 4;
    const bool warp_has_k = ((ty & ~1) * 4) < k_lim;
    const bool lane_has_k = (tx * 4) < k_lim;

    bool k_huge_local = false;
    for (int i = tid; i < k_pad4 * D4; i += BWD64_THREADS) {
        const int r = i / D4, c4 = i - r * D4;
        float4 k4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k0 + r < lk && r < k_lim) {
            const float* ksrc = kb[k0 + r] + c4 * 4;
            const float* vsrc = vb[k0 + r] + c4 * 4;
            if (k_al) k4 = *reinterpret_cast<const float4*>(ksrc);
            else k4 = make_float4(ksrc[0], ksrc[1], ksrc[2], ksrc[3]);
            if (v_al) v4 = *reinterpret_cast<const float4*>(vsrc);
            else v4 = make_float4(vsrc[0], vsrc[1], vsrc[2], vsrc[3]);
            if constexpr (MASK == 2) {
                k_huge_local |= !(fabsf(k4.x) <= 1e14f) || !(fabsf(k4.y) <= 1e14f)
                             || !(fabsf(k4.z) <= 1e14f) || !(fabsf(k4.w) <= 1e14f);
            }
        }
        const int sw = mea::swiz64(r, c4);
        *reinterpret_cast<float4*>(sk + sw) = k4;
        *reinterpret_cast<float4*>(sv + sw) = v4;
    }
    const bool k_safe_for_sentinel = (MASK == 2) ? !__syncthreads_or(k_huge_local) : true;

    float gk[4][4], gv[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        gk[r][0] = gk[r][1] = gk[r][2] = gk[r][3] = 0.f;
        gv[r][0] = gv[r][1] = gv[r][2] = gv[r][3] = 0.f;
    }

    const int q_start_tile = CAUSAL ? (k0 / BWD64_BQ) : 0;
    const int q_end_tile = (lq + BWD64_BQ - 1) / BWD64_BQ;
    const int total_qtiles = q_end_tile - q_start_tile;
    const int q_chunk = (!CAUSAL && total_qtiles > 1 && lq > BWD64_BQ)
        ? ((((lq + total_qtiles - 1) / total_qtiles) + 3) & ~3) : BWD64_BQ;
    const int tiles_per_z = (total_qtiles + split_z - 1) / split_z;
    const int z_begin = z_idx * tiles_per_z;
    const int z_end = min(total_qtiles, z_begin + tiles_per_z);
    const int my_qtiles = max(0, z_end - z_begin);
    for (int qt = 0; qt < my_qtiles; ++qt) {
        const int tile_idx = q_start_tile + z_begin + ((qt + (int)blockIdx.x) % my_qtiles);
        const int q0 = tile_idx * q_chunk;
        const int q_lim = min(q_chunk, max(0, lq - q0));
        if (q_lim <= 0) continue;
        const int q_i4 = (q_lim + 3) >> 2;
        const bool warp_has_q = ((ty & ~1) * 4) < q_lim;
        const int shown = MASK ? tile_visibility_64<MASK, CAUSAL>(
            mask, mask_base, q0, k0, min(lq, q0 + q_lim), min(lk, k0 + k_lim)) : 2;
        if (shown == 0) continue;
        if (MASK == 2 && shown < 0) {
            bool must_run = !k_safe_for_sentinel;
            if (!must_run && tid < q_lim && q0 + tid < lq) {
                const size_t idx = ((size_t)bh * lq + (q0 + tid)) * 2;
                if (!(normalizer[idx] > -1e30f)) must_run = true;
            }
            if (!__syncthreads_or(must_run)) {
                bool q_huge = false;
                for (int i = tid; i < q_lim * D4; i += BWD64_THREADS) {
                    const int r = i / D4, c4 = i - r * D4;
                    if (q0 + r < lq) {
                        const float* qsrc = qb[q0 + r] + c4 * 4;
                        const float4 q4 = q_al ? *reinterpret_cast<const float4*>(qsrc)
                                               : make_float4(qsrc[0], qsrc[1], qsrc[2], qsrc[3]);
                        if (!(fabsf(__fmul_rn(q4.x, scale)) <= 1e14f)
                                || !(fabsf(__fmul_rn(q4.y, scale)) <= 1e14f)
                                || !(fabsf(__fmul_rn(q4.z, scale)) <= 1e14f)
                                || !(fabsf(__fmul_rn(q4.w, scale)) <= 1e14f)) {
                            q_huge = true;
                            break;
                        }
                    }
                }
                if (!__syncthreads_or(q_huge)) continue;
            }
        }
        __syncthreads();
        const int q_pad4 = q_i4 * 4;
        for (int i = tid; i < q_pad4 * D4; i += BWD64_THREADS) {
            const int r = i / D4, c4 = i - r * D4;
            float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + r < lq && r < q_lim) {
                const float* qsrc = qb[q0 + r] + c4 * 4;
                const float* osrc = dob[q0 + r] + c4 * 4;
                q4 = q_al ? *reinterpret_cast<const float4*>(qsrc)
                          : make_float4(qsrc[0], qsrc[1], qsrc[2], qsrc[3]);
                q4.x = __fmul_rn(q4.x, scale);
                q4.y = __fmul_rn(q4.y, scale);
                q4.z = __fmul_rn(q4.z, scale);
                q4.w = __fmul_rn(q4.w, scale);
                o4 = do_al ? *reinterpret_cast<const float4*>(osrc)
                           : make_float4(osrc[0], osrc[1], osrc[2], osrc[3]);
            }
            const int sw = mea::swiz64(r, c4);
            *reinterpret_cast<float4*>(sq + sw) = q4;
            *reinterpret_cast<float4*>(sdo + sw) = o4;
        }
        __syncthreads();

        const int qrow0 = ty << 8;
        const int krow0 = tx << 8;
        if (warp_has_q && lane_has_k) {
            // Phase A1: S = (Q * scale) @ K^T (4x4, outer-product FMA order, hoisted swiz64).
            float s[4][4], dp[4][4];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                s[r][0] = s[r][1] = s[r][2] = s[r][3] = 0.f;
                dp[r][0] = dp[r][1] = dp[r][2] = dp[r][3] = 0.f;
            }
            #pragma unroll 4
            for (int d4 = 0; d4 < D4; d4++) {
                const float* qb0 = sq + qrow0 + ((d4 ^ ty) << 2);
                const float* kb0 = sk + krow0 + ((d4 ^ tx) << 2);
                float4 qv[4], kv[4];
                qv[0] = *reinterpret_cast<const float4*>(qb0);
                qv[1] = *reinterpret_cast<const float4*>(qb0 + 64);
                qv[2] = *reinterpret_cast<const float4*>(qb0 + 128);
                qv[3] = *reinterpret_cast<const float4*>(qb0 + 192);
                kv[0] = *reinterpret_cast<const float4*>(kb0);
                kv[1] = *reinterpret_cast<const float4*>(kb0 + 64);
                kv[2] = *reinterpret_cast<const float4*>(kb0 + 128);
                kv[3] = *reinterpret_cast<const float4*>(kb0 + 192);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    s[r][0] = fmaf(qv[r].x, kv[0].x, s[r][0]);
                    s[r][1] = fmaf(qv[r].x, kv[1].x, s[r][1]);
                    s[r][2] = fmaf(qv[r].x, kv[2].x, s[r][2]);
                    s[r][3] = fmaf(qv[r].x, kv[3].x, s[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    s[r][0] = fmaf(qv[r].y, kv[0].y, s[r][0]);
                    s[r][1] = fmaf(qv[r].y, kv[1].y, s[r][1]);
                    s[r][2] = fmaf(qv[r].y, kv[2].y, s[r][2]);
                    s[r][3] = fmaf(qv[r].y, kv[3].y, s[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    s[r][0] = fmaf(qv[r].z, kv[0].z, s[r][0]);
                    s[r][1] = fmaf(qv[r].z, kv[1].z, s[r][1]);
                    s[r][2] = fmaf(qv[r].z, kv[2].z, s[r][2]);
                    s[r][3] = fmaf(qv[r].z, kv[3].z, s[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    s[r][0] = fmaf(qv[r].w, kv[0].w, s[r][0]);
                    s[r][1] = fmaf(qv[r].w, kv[1].w, s[r][1]);
                    s[r][2] = fmaf(qv[r].w, kv[2].w, s[r][2]);
                    s[r][3] = fmaf(qv[r].w, kv[3].w, s[r][3]);
                }
            }
            // Phase A2: dP = dO @ V^T (4x4, outer-product FMA order, hoisted swiz64).
            #pragma unroll 4
            for (int d4 = 0; d4 < D4; d4++) {
                const float* ob0 = sdo + qrow0 + ((d4 ^ ty) << 2);
                const float* vb0 = sv + krow0 + ((d4 ^ tx) << 2);
                float4 ov[4], vv[4];
                ov[0] = *reinterpret_cast<const float4*>(ob0);
                ov[1] = *reinterpret_cast<const float4*>(ob0 + 64);
                ov[2] = *reinterpret_cast<const float4*>(ob0 + 128);
                ov[3] = *reinterpret_cast<const float4*>(ob0 + 192);
                vv[0] = *reinterpret_cast<const float4*>(vb0);
                vv[1] = *reinterpret_cast<const float4*>(vb0 + 64);
                vv[2] = *reinterpret_cast<const float4*>(vb0 + 128);
                vv[3] = *reinterpret_cast<const float4*>(vb0 + 192);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    dp[r][0] = fmaf(ov[r].x, vv[0].x, dp[r][0]);
                    dp[r][1] = fmaf(ov[r].x, vv[1].x, dp[r][1]);
                    dp[r][2] = fmaf(ov[r].x, vv[2].x, dp[r][2]);
                    dp[r][3] = fmaf(ov[r].x, vv[3].x, dp[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    dp[r][0] = fmaf(ov[r].y, vv[0].y, dp[r][0]);
                    dp[r][1] = fmaf(ov[r].y, vv[1].y, dp[r][1]);
                    dp[r][2] = fmaf(ov[r].y, vv[2].y, dp[r][2]);
                    dp[r][3] = fmaf(ov[r].y, vv[3].y, dp[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    dp[r][0] = fmaf(ov[r].z, vv[0].z, dp[r][0]);
                    dp[r][1] = fmaf(ov[r].z, vv[1].z, dp[r][1]);
                    dp[r][2] = fmaf(ov[r].z, vv[2].z, dp[r][2]);
                    dp[r][3] = fmaf(ov[r].z, vv[3].z, dp[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    dp[r][0] = fmaf(ov[r].w, vv[0].w, dp[r][0]);
                    dp[r][1] = fmaf(ov[r].w, vv[1].w, dp[r][1]);
                    dp[r][2] = fmaf(ov[r].w, vv[2].w, dp[r][2]);
                    dp[r][3] = fmaf(ov[r].w, vv[3].w, dp[r][3]);
                }
            }
            float b_shared[4];
            if constexpr (MASK == 2) {
                if (shown != 2 && mask.row_stride == 0)
                    mea::bias4(mask, mask_base, k0 + tx * 4, lk, b_shared);
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int row = q0 + ty * 4 + r;
                float br[4];
                if constexpr (MASK == 2) {
                    if (shown != 2 && row < lq) {
                        if (mask.row_stride == 0) {
                            br[0] = b_shared[0]; br[1] = b_shared[1];
                            br[2] = b_shared[2]; br[3] = b_shared[3];
                        } else {
                            mea::bias4(mask, mask_base + row * mask.row_stride,
                                       k0 + tx * 4, lk, br);
                        }
                    }
                }
                const size_t index = ((size_t)bh * lq + row) * 2;
                const float row_max = row < lq ? normalizer[index] : -INFINITY;
                const float raw_inv_sum = row < lq ? normalizer[index + 1] : 0.f;
                const bool singleton = raw_inv_sum < 0.f;
                const float row_inv_sum = singleton ? -raw_inv_sum : raw_inv_sum;
                const DeltaT row_delta = row < lq ? delta[(size_t)bh * lq + row] : static_cast<DeltaT>(0);
                float pr[4], dsr[4], z[4] = {1.f, 1.f, 1.f, 1.f};
                if constexpr (DROPOUT) {
                    if (row < lq) dropout.mask(bh, row, (k0 >> 2) + tx, z);
                }
                const int q_bound = q0 + q_lim;
                const int k_bound = k0 + k_lim;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int col = k0 + tx * 4 + c;
                    const bool dead = row >= q_bound || col >= k_bound || (CAUSAL && col > row)
                                      || row_inv_sum == 0.f;
                    float score = s[r][c];
                    if constexpr (MASK == 2) {
                        if (shown != 2 && !dead) score += br[c];
                    } else if constexpr (MASK == 1) {
                        if (shown == 1 && !dead)
                            score = mea::masked<MASK>(score, mask, mask_base
                                + row * mask.row_stride + col * mask.col_stride);
                    }
                    const float p = dead || score == -INFINITY ? 0.f
                        : __expf(score - row_max) * row_inv_sum;
                    pr[c] = p * z[c];
                    dsr[c] = singleton ? 0.f
                        : static_cast<float>(static_cast<DeltaT>(p) * (static_cast<DeltaT>(dp[r][c] * z[c]) - row_delta));
                }
                const int sw = mea::swiz64(ty * 4 + r, tx);
                *reinterpret_cast<float4*>(sp + sw) = make_float4(pr[0], pr[1], pr[2], pr[3]);
                *reinterpret_cast<float4*>(sds + sw) = make_float4(dsr[0], dsr[1], dsr[2], dsr[3]);
            }
        }
        __syncthreads();

        // Phase B: dV += P^T @ dO and dK += dS^T @ (Q*scale) (4 keys x 4 dims, hoisted swiz64).
        if (warp_has_k && tx < D4) {
            #pragma unroll 4
            for (int i4 = 0; i4 < q_i4; i4++) {
                const int sw_p0 = (i4 << 8) + ((ty ^ i4) << 2);
                const int sw_d0 = (i4 << 8) + ((tx ^ i4) << 2);
                #pragma unroll
                for (int sub = 0; sub < 4; sub++) {
                    const int off = sub << 6;
                    const float4 p4 = *reinterpret_cast<const float4*>(sp + sw_p0 + off);
                    const float4 ds4 = *reinterpret_cast<const float4*>(sds + sw_p0 + off);
                    const float4 ov = *reinterpret_cast<const float4*>(sdo + sw_d0 + off);
                    const float4 qv = *reinterpret_cast<const float4*>(sq + sw_d0 + off);
                    gv[0][0] = fmaf(p4.x, ov.x, gv[0][0]); gv[0][1] = fmaf(p4.x, ov.y, gv[0][1]);
                    gv[0][2] = fmaf(p4.x, ov.z, gv[0][2]); gv[0][3] = fmaf(p4.x, ov.w, gv[0][3]);
                    gv[1][0] = fmaf(p4.y, ov.x, gv[1][0]); gv[1][1] = fmaf(p4.y, ov.y, gv[1][1]);
                    gv[1][2] = fmaf(p4.y, ov.z, gv[1][2]); gv[1][3] = fmaf(p4.y, ov.w, gv[1][3]);
                    gv[2][0] = fmaf(p4.z, ov.x, gv[2][0]); gv[2][1] = fmaf(p4.z, ov.y, gv[2][1]);
                    gv[2][2] = fmaf(p4.z, ov.z, gv[2][2]); gv[2][3] = fmaf(p4.z, ov.w, gv[2][3]);
                    gv[3][0] = fmaf(p4.w, ov.x, gv[3][0]); gv[3][1] = fmaf(p4.w, ov.y, gv[3][1]);
                    gv[3][2] = fmaf(p4.w, ov.z, gv[3][2]); gv[3][3] = fmaf(p4.w, ov.w, gv[3][3]);
                    gk[0][0] = fmaf(ds4.x, qv.x, gk[0][0]); gk[0][1] = fmaf(ds4.x, qv.y, gk[0][1]);
                    gk[0][2] = fmaf(ds4.x, qv.z, gk[0][2]); gk[0][3] = fmaf(ds4.x, qv.w, gk[0][3]);
                    gk[1][0] = fmaf(ds4.y, qv.x, gk[1][0]); gk[1][1] = fmaf(ds4.y, qv.y, gk[1][1]);
                    gk[1][2] = fmaf(ds4.y, qv.z, gk[1][2]); gk[1][3] = fmaf(ds4.y, qv.w, gk[1][3]);
                    gk[2][0] = fmaf(ds4.z, qv.x, gk[2][0]); gk[2][1] = fmaf(ds4.z, qv.y, gk[2][1]);
                    gk[2][2] = fmaf(ds4.z, qv.z, gk[2][2]); gk[2][3] = fmaf(ds4.z, qv.w, gk[2][3]);
                    gk[3][0] = fmaf(ds4.w, qv.x, gk[3][0]); gk[3][1] = fmaf(ds4.w, qv.y, gk[3][1]);
                    gk[3][2] = fmaf(ds4.w, qv.z, gk[3][2]); gk[3][3] = fmaf(ds4.w, qv.w, gk[3][3]);
                }
            }
        }

        // Phase C: dQ += (dS * scale) @ K (4x4, outer-product FMA order, hoisted swiz64).
        if (warp_has_q && tx < D4) {
            float gq[4][4];
            #pragma unroll
            for (int r = 0; r < 4; r++) gq[r][0] = gq[r][1] = gq[r][2] = gq[r][3] = 0.f;
            #pragma unroll 4
            for (int j4 = 0; j4 < k_j4; j4++) {
                const float* dsb0 = sds + qrow0 + ((j4 ^ ty) << 2);
                const float* kb0 = sk + (j4 << 8) + ((tx ^ j4) << 2);
                float4 dsv[4], kv[4];
                dsv[0] = *reinterpret_cast<const float4*>(dsb0);
                dsv[1] = *reinterpret_cast<const float4*>(dsb0 + 64);
                dsv[2] = *reinterpret_cast<const float4*>(dsb0 + 128);
                dsv[3] = *reinterpret_cast<const float4*>(dsb0 + 192);
                kv[0] = *reinterpret_cast<const float4*>(kb0);
                kv[1] = *reinterpret_cast<const float4*>(kb0 + 64);
                kv[2] = *reinterpret_cast<const float4*>(kb0 + 128);
                kv[3] = *reinterpret_cast<const float4*>(kb0 + 192);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].x, kv[0].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].x, kv[0].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].x, kv[0].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].x, kv[0].w, gq[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].y, kv[1].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].y, kv[1].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].y, kv[1].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].y, kv[1].w, gq[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].z, kv[2].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].z, kv[2].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].z, kv[2].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].z, kv[2].w, gq[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].w, kv[3].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].w, kv[3].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].w, kv[3].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].w, kv[3].w, gq[r][3]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int row = q0 + ty * 4 + r;
                if (ty * 4 + r >= q_lim) continue;
                float* qrow = dqb[row] + tx * 4;
                if (single_k_block) {
                    if (dq_al) {
                        *reinterpret_cast<float4*>(qrow) = make_float4(
                            gq[r][0] * scale, gq[r][1] * scale, gq[r][2] * scale, gq[r][3] * scale);
                    } else {
                        qrow[0] = gq[r][0] * scale; qrow[1] = gq[r][1] * scale;
                        qrow[2] = gq[r][2] * scale; qrow[3] = gq[r][3] * scale;
                    }
                } else {
                    atomicAdd(qrow + 0, gq[r][0] * scale);
                    atomicAdd(qrow + 1, gq[r][1] * scale);
                    atomicAdd(qrow + 2, gq[r][2] * scale);
                    atomicAdd(qrow + 3, gq[r][3] * scale);
                }
            }
        }
    }
    if (tx < D4 && (split_z == 1 || my_qtiles > 0)) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int key = k0 + ty * 4 + r;
            if (ty * 4 + r >= k_lim) continue;
            float* krow = dkb[key] + tx * 4;
            float* vrow = dvb[key] + tx * 4;
            if (split_z == 1) {
                if (dk_al) {
                    *reinterpret_cast<float4*>(krow) = make_float4(
                        gk[r][0], gk[r][1], gk[r][2], gk[r][3]);
                } else {
                    krow[0] = gk[r][0]; krow[1] = gk[r][1];
                    krow[2] = gk[r][2]; krow[3] = gk[r][3];
                }
                if (dv_al) {
                    *reinterpret_cast<float4*>(vrow) = make_float4(
                        gv[r][0], gv[r][1], gv[r][2], gv[r][3]);
                } else {
                    vrow[0] = gv[r][0]; vrow[1] = gv[r][1];
                    vrow[2] = gv[r][2]; vrow[3] = gv[r][3];
                }
            } else {
                atomicAdd(krow + 0, gk[r][0]); atomicAdd(krow + 1, gk[r][1]);
                atomicAdd(krow + 2, gk[r][2]); atomicAdd(krow + 3, gk[r][3]);
                atomicAdd(vrow + 0, gv[r][0]); atomicAdd(vrow + 1, gv[r][1]);
                atomicAdd(vrow + 2, gv[r][2]); atomicAdd(vrow + 3, gv[r][3]);
            }
        }
    }
}

// High-occupancy 4x4 register-tiled FP32 backward for 32 <= D <= 64 (D % 4 == 0)
// on short/medium sequences: BQ=32, BK=32, 128 threads, 40 KB dynamic SMEM
// (2 blocks/SM = 256 threads/SM = 2 warps/scheduler on sm_89 vs backward_d64's
// 96 KB 1 block/SM). Parallel warp-groups compute S=QK^T and dP=dOV^T concurrently
// in 4x4 register tiles (halving peak register pressure), followed by coalesced
// 2x4 softmax/dropout/dS and 4x4 outer-product tiles for dV, dK, and dQ.
constexpr int BWD32_THREADS = 128;
constexpr int BWD32_BQ = 32, BWD32_BK = 32;
constexpr int BWD32_SMEM = (4 * 32 * 64 + 2 * 32 * 32) * 4;

template <int MASK, bool CAUSAL>
__device__ __forceinline__ int tile_visibility_32(const mea::Mask& mask, long long base,
                                                  int r0, int c0, int lq, int lk) {
    bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
    if (MASK == 2 && mask.row_stride == 0 && mask.col_stride == 1) {
        if (threadIdx.x < BWD32_BK) {
            const int col = c0 + threadIdx.x;
            if (col < lk && (!CAUSAL || col <= min(lq - 1, r0 + BWD32_BQ - 1))) {
                const float v = static_cast<const float*>(mask.data)[base + col];
                any_non_neginf = (v != -INFINITY);
                any_non_sentinel = !(v <= -1e38f);
                all_zero = (v == 0.f);
            }
        }
    } else {
        for (int i = threadIdx.x; i < BWD32_BQ * BWD32_BK; i += BWD32_THREADS) {
            const int row = r0 + (i >> 5), col = c0 + (i & 31);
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

template <int D, bool CAUSAL, int MASK, bool DROPOUT, typename DeltaT = float>
__global__ void __launch_bounds__(BWD32_THREADS, 2) backward_d64_r32(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, const float* __restrict__ dout,
        const float* __restrict__ normalizer, const DeltaT* __restrict__ delta,
        float* dq, float* dk, float* dv,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows dkl, mea::Rows dvl, mea::Rows dol, mea::Dropout dropout) {
    constexpr int D4 = D / 4;
    extern __shared__ float smem[];
    float* sk = smem;                // K  [32][64], swiz64
    float* sv = sk + 2048;           // V  [32][64], swiz64
    float* sq = sv + 2048;           // Q  [32][64], swiz64
    float* sdo = sq + 2048;          // dO [32][64], swiz64
    float* sp = sdo + 2048;          // S -> P  [32][32], swiz32
    float* sds = sp + 1024;          // dP -> dS [32][32], swiz32
    const int bh = blockIdx.y;
    const int k_chunk = (!CAUSAL && gridDim.x > 1 && lk > BWD32_BK)
        ? ((((lk + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3) : BWD32_BK;
    const int k0 = blockIdx.x * k_chunk;
    const int k_lim = min(k_chunk, max(0, lk - k0));
    if (k_lim <= 0) return;
    const int k_j4 = (k_lim + 3) >> 2;
    const int k_pad4 = k_j4 * 4;

    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh),
        dob(dout, dol, bh);
    const mea::RowPtr<float> dqb(dq, ql, bh), dkb(dk, dkl, bh), dvb(dv, dvl, bh);
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int wg = tid >> 6;
    const int ltid = tid & 63;
    const int ay = ltid >> 3, ax = ltid & 7;
    const int erow_grp = tid >> 3, ecol4 = tid & 7;
    const long long mask_base = MASK ? mask.base(bh) : 0;
    const uint2 drop_key = DROPOUT ? dropout.load_key() : make_uint2(0u, 0u);

    const bool q_al = ((reinterpret_cast<size_t>(qb.p) & 15u) == 0) && ((qb.stride & 3) == 0);
    const bool k_al = ((reinterpret_cast<size_t>(kb.p) & 15u) == 0) && ((kb.stride & 3) == 0);
    const bool v_al = ((reinterpret_cast<size_t>(vb.p) & 15u) == 0) && ((vb.stride & 3) == 0);
    const bool do_al = ((reinterpret_cast<size_t>(dob.p) & 15u) == 0) && ((dob.stride & 3) == 0);
    const bool dq_al = ((reinterpret_cast<size_t>(dqb.p) & 15u) == 0) && ((dqb.stride & 3) == 0);
    const bool dk_al = ((reinterpret_cast<size_t>(dkb.p) & 15u) == 0) && ((dkb.stride & 3) == 0);
    const bool dv_al = ((reinterpret_cast<size_t>(dvb.p) & 15u) == 0) && ((dvb.stride & 3) == 0);
    const bool single_k_block = (gridDim.x == 1);
    const bool warp_has_k = ((ty & ~1) * 4) < k_lim;

    bool k_huge_local = false;
    for (int i = tid; i < k_pad4 * D4; i += BWD32_THREADS) {
        const int r = i / D4, c4 = i - r * D4;
        float4 k4 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k0 + r < lk && r < k_lim) {
            const float* ksrc = kb[k0 + r] + c4 * 4;
            const float* vsrc = vb[k0 + r] + c4 * 4;
            k4 = k_al ? *reinterpret_cast<const float4*>(ksrc)
                      : make_float4(ksrc[0], ksrc[1], ksrc[2], ksrc[3]);
            v4 = v_al ? *reinterpret_cast<const float4*>(vsrc)
                      : make_float4(vsrc[0], vsrc[1], vsrc[2], vsrc[3]);
            if constexpr (MASK == 2) {
                k_huge_local |= !(fabsf(k4.x) <= 1e14f) || !(fabsf(k4.y) <= 1e14f)
                             || !(fabsf(k4.z) <= 1e14f) || !(fabsf(k4.w) <= 1e14f);
            }
        }
        const int sw = mea::swiz64(r, c4);
        *reinterpret_cast<float4*>(sk + sw) = k4;
        *reinterpret_cast<float4*>(sv + sw) = v4;
    }
    const bool k_safe_for_sentinel = (MASK == 2) ? !__syncthreads_or(k_huge_local) : true;

    float gk[4][4], gv[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        gk[r][0] = gk[r][1] = gk[r][2] = gk[r][3] = 0.f;
        gv[r][0] = gv[r][1] = gv[r][2] = gv[r][3] = 0.f;
    }

    // Hoist row-independent additive mask (e.g. [B, 1, 1, L] padding mask) out of the qt loop.
    const bool key_only_mask2 = (MASK == 2 && !CAUSAL && mask.row_stride == 0 && mask.col_stride == 1);
    float b_key_shared[4] = {0.f, 0.f, 0.f, 0.f};
    int key_only_shown = 2;
    if constexpr (MASK == 2 && !CAUSAL) {
        if (key_only_mask2) {
            mea::bias4(mask, mask_base, k0 + ecol4 * 4, lk, b_key_shared);
            bool any_non_neginf = false, any_non_sentinel = false, all_zero = true;
            if (tid < k_lim && k0 + tid < lk) {
                const float v = static_cast<const float*>(mask.data)[mask_base + k0 + tid];
                any_non_neginf = (v != -INFINITY);
                any_non_sentinel = !(v <= -1e38f);
                all_zero = (v == 0.f);
            }
            if (!__syncthreads_or(any_non_neginf)) key_only_shown = 0;
            else if (!__syncthreads_or(any_non_sentinel)) key_only_shown = -1;
            else key_only_shown = __syncthreads_and(all_zero) ? 2 : 1;
        }
    }

    const int q_start_tile = CAUSAL ? (k0 / BWD32_BQ) : 0;
    const int q_end_tile = (lq + BWD32_BQ - 1) / BWD32_BQ;
    const int total_qtiles = q_end_tile - q_start_tile;
    const int q_chunk = (!CAUSAL && total_qtiles > 1 && lq > BWD32_BQ)
        ? ((((lq + total_qtiles - 1) / total_qtiles) + 3) & ~3) : BWD32_BQ;
    for (int qt = 0; qt < total_qtiles; ++qt) {
        if (key_only_mask2 && key_only_shown == 0) break;
        const int tile_idx = q_start_tile + ((qt + (int)blockIdx.x) % total_qtiles);
        const int q0 = tile_idx * q_chunk;
        const int q_lim = min(q_chunk, max(0, lq - q0));
        if (q_lim <= 0) continue;
        const int q_i4 = (q_lim + 3) >> 2;
        const int q_pad4 = q_i4 * 4;
        const bool warp_has_q = ((ty & ~1) * 4) < q_lim;
        const int shown = key_only_mask2
            ? key_only_shown
            : (MASK ? tile_visibility_32<MASK, CAUSAL>(
                mask, mask_base, q0, k0, min(lq, q0 + q_lim), min(lk, k0 + k_lim)) : 2);
        if (shown == 0) continue;
        if (MASK == 2 && shown < 0) {
            bool must_run = !k_safe_for_sentinel;
            if (!must_run && tid < q_lim && q0 + tid < lq) {
                const size_t idx = ((size_t)bh * lq + (q0 + tid)) * 2;
                if (!(normalizer[idx] > -1e30f)) must_run = true;
            }
            if (!__syncthreads_or(must_run)) {
                bool q_huge = false;
                for (int i = tid; i < q_lim * D4; i += BWD32_THREADS) {
                    const int r = i / D4, c4 = i - r * D4;
                    if (q0 + r < lq) {
                        const float* qsrc = qb[q0 + r] + c4 * 4;
                        const float4 q4 = q_al ? *reinterpret_cast<const float4*>(qsrc)
                                               : make_float4(qsrc[0], qsrc[1], qsrc[2], qsrc[3]);
                        if (!(fabsf(__fmul_rn(q4.x, scale)) <= 1e14f)
                                || !(fabsf(__fmul_rn(q4.y, scale)) <= 1e14f)
                                || !(fabsf(__fmul_rn(q4.z, scale)) <= 1e14f)
                                || !(fabsf(__fmul_rn(q4.w, scale)) <= 1e14f)) {
                            q_huge = true;
                            break;
                        }
                    }
                }
                if (!__syncthreads_or(q_huge)) continue;
            }
        }
        __syncthreads();
        for (int i = tid; i < q_pad4 * D4; i += BWD32_THREADS) {
            const int r = i / D4, c4 = i - r * D4;
            float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + r < lq && r < q_lim) {
                const float* qsrc = qb[q0 + r] + c4 * 4;
                const float* osrc = dob[q0 + r] + c4 * 4;
                q4 = q_al ? *reinterpret_cast<const float4*>(qsrc)
                          : make_float4(qsrc[0], qsrc[1], qsrc[2], qsrc[3]);
                q4.x = __fmul_rn(q4.x, scale);
                q4.y = __fmul_rn(q4.y, scale);
                q4.z = __fmul_rn(q4.z, scale);
                q4.w = __fmul_rn(q4.w, scale);
                o4 = do_al ? *reinterpret_cast<const float4*>(osrc)
                           : make_float4(osrc[0], osrc[1], osrc[2], osrc[3]);
            }
            const int sw = mea::swiz64(r, c4);
            *reinterpret_cast<float4*>(sq + sw) = q4;
            *reinterpret_cast<float4*>(sdo + sw) = o4;
        }
        __syncthreads();

        // Phase A1+A2 in parallel: wg==0 computes S = (Q*scale) @ K^T -> sp;
        // wg==1 computes dP = dO @ V^T -> sds, each with 4x4 outer-product tiles.
        if ((ay * 4) < q_lim && (ax * 4) < k_lim) {
            const float* sa = (wg == 0) ? sq : sdo;
            const float* sb = (wg == 0) ? sk : sv;
            float* sout = (wg == 0) ? sp : sds;
            float acc_a[4][4];
            #pragma unroll
            for (int r = 0; r < 4; r++) acc_a[r][0] = acc_a[r][1] = acc_a[r][2] = acc_a[r][3] = 0.f;
            const int arow0 = ay << 8;
            const int brow0 = ax << 8;
            #pragma unroll 4
            for (int d4 = 0; d4 < D4; d4++) {
                const float* ab0 = sa + arow0 + ((d4 ^ ay) << 2);
                const float* bb0 = sb + brow0 + ((d4 ^ ax) << 2);
                float4 av[4], bv[4];
                av[0] = *reinterpret_cast<const float4*>(ab0);
                av[1] = *reinterpret_cast<const float4*>(ab0 + 64);
                av[2] = *reinterpret_cast<const float4*>(ab0 + 128);
                av[3] = *reinterpret_cast<const float4*>(ab0 + 192);
                bv[0] = *reinterpret_cast<const float4*>(bb0);
                bv[1] = *reinterpret_cast<const float4*>(bb0 + 64);
                bv[2] = *reinterpret_cast<const float4*>(bb0 + 128);
                bv[3] = *reinterpret_cast<const float4*>(bb0 + 192);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    acc_a[r][0] = fmaf(av[r].x, bv[0].x, acc_a[r][0]);
                    acc_a[r][1] = fmaf(av[r].x, bv[1].x, acc_a[r][1]);
                    acc_a[r][2] = fmaf(av[r].x, bv[2].x, acc_a[r][2]);
                    acc_a[r][3] = fmaf(av[r].x, bv[3].x, acc_a[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    acc_a[r][0] = fmaf(av[r].y, bv[0].y, acc_a[r][0]);
                    acc_a[r][1] = fmaf(av[r].y, bv[1].y, acc_a[r][1]);
                    acc_a[r][2] = fmaf(av[r].y, bv[2].y, acc_a[r][2]);
                    acc_a[r][3] = fmaf(av[r].y, bv[3].y, acc_a[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    acc_a[r][0] = fmaf(av[r].z, bv[0].z, acc_a[r][0]);
                    acc_a[r][1] = fmaf(av[r].z, bv[1].z, acc_a[r][1]);
                    acc_a[r][2] = fmaf(av[r].z, bv[2].z, acc_a[r][2]);
                    acc_a[r][3] = fmaf(av[r].z, bv[3].z, acc_a[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    acc_a[r][0] = fmaf(av[r].w, bv[0].w, acc_a[r][0]);
                    acc_a[r][1] = fmaf(av[r].w, bv[1].w, acc_a[r][1]);
                    acc_a[r][2] = fmaf(av[r].w, bv[2].w, acc_a[r][2]);
                    acc_a[r][3] = fmaf(av[r].w, bv[3].w, acc_a[r][3]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                *reinterpret_cast<float4*>(sout + mea::swiz32(ay * 4 + r, ax)) =
                    make_float4(acc_a[r][0], acc_a[r][1], acc_a[r][2], acc_a[r][3]);
            }
        }
        __syncthreads();

        // Phase A3: All 128 threads transform (S, dP) -> (P, dS) in place (2 rows x 4 keys/thread).
        {
            float b_shared[4];
            if constexpr (MASK == 2) {
                if (shown != 2 && mask.row_stride == 0) {
                    if (key_only_mask2) {
                        b_shared[0] = b_key_shared[0]; b_shared[1] = b_key_shared[1];
                        b_shared[2] = b_key_shared[2]; b_shared[3] = b_key_shared[3];
                    } else {
                        mea::bias4(mask, mask_base, k0 + ecol4 * 4, lk, b_shared);
                    }
                }
            }
            const int q_bound = q0 + q_lim;
            const int k_bound = k0 + k_lim;
            #pragma unroll
            for (int sub_r = 0; sub_r < 2; sub_r++) {
                const int r_loc = erow_grp * 2 + sub_r;
                const int sw = mea::swiz32(r_loc, ecol4);
                const int row = q0 + r_loc;
                if (r_loc >= q_lim || ecol4 * 4 >= k_lim) {
                    *reinterpret_cast<float4*>(sp + sw) = make_float4(0.f, 0.f, 0.f, 0.f);
                    *reinterpret_cast<float4*>(sds + sw) = make_float4(0.f, 0.f, 0.f, 0.f);
                    continue;
                }
                const float4 sv4 = *reinterpret_cast<const float4*>(sp + sw);
                const float4 dpv4 = *reinterpret_cast<const float4*>(sds + sw);
                const float s_arr[4] = {sv4.x, sv4.y, sv4.z, sv4.w};
                const float dp_arr[4] = {dpv4.x, dpv4.y, dpv4.z, dpv4.w};
                float br[4];
                if constexpr (MASK == 2) {
                    if (shown != 2) {
                        if (mask.row_stride == 0) {
                            br[0] = b_shared[0]; br[1] = b_shared[1];
                            br[2] = b_shared[2]; br[3] = b_shared[3];
                        } else {
                            mea::bias4(mask, mask_base + row * mask.row_stride,
                                       k0 + ecol4 * 4, lk, br);
                        }
                    }
                }
                const size_t index = ((size_t)bh * lq + row) * 2;
                const float row_max = normalizer[index];
                const float raw_inv_sum = normalizer[index + 1];
                const bool singleton = raw_inv_sum < 0.f;
                const float row_inv_sum = singleton ? -raw_inv_sum : raw_inv_sum;
                const DeltaT row_delta = delta[(size_t)bh * lq + row];
                float z[4] = {1.f, 1.f, 1.f, 1.f};
                if constexpr (DROPOUT) {
                    dropout.mask_with_key(drop_key, bh, row, (k0 >> 2) + ecol4, z);
                }
                float pr[4], dsr[4];
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int col = k0 + ecol4 * 4 + c;
                    const bool dead = row >= q_bound || col >= k_bound || (CAUSAL && col > row)
                                      || row_inv_sum == 0.f;
                    float score = s_arr[c];
                    if constexpr (MASK == 2) {
                        if (shown != 2 && !dead) score += br[c];
                    } else if constexpr (MASK == 1) {
                        if (shown == 1 && !dead)
                            score = mea::masked<MASK>(score, mask, mask_base
                                + row * mask.row_stride + col * mask.col_stride);
                    }
                    const float p = dead || score == -INFINITY ? 0.f
                        : __expf(score - row_max) * row_inv_sum;
                    pr[c] = p * z[c];
                    dsr[c] = singleton ? 0.f
                        : static_cast<float>(static_cast<DeltaT>(p) * (static_cast<DeltaT>(dp_arr[c] * z[c]) - row_delta));
                }
                *reinterpret_cast<float4*>(sp + sw) = make_float4(pr[0], pr[1], pr[2], pr[3]);
                *reinterpret_cast<float4*>(sds + sw) = make_float4(dsr[0], dsr[1], dsr[2], dsr[3]);
            }
        }
        __syncthreads();

        // Phase B: dV += P^T @ dO and dK += dS^T @ (Q*scale) (4 keys x 4 dims).
        if (warp_has_k && tx < D4) {
            #pragma unroll 4
            for (int i4 = 0; i4 < q_i4; i4++) {
                const int sw_p0 = (i4 << 7) + ((ty ^ i4) << 2);
                const int sw_d0 = (i4 << 8) + ((tx ^ i4) << 2);
                #pragma unroll
                for (int sub = 0; sub < 4; sub++) {
                    const float4 p4 = *reinterpret_cast<const float4*>(sp + sw_p0 + (sub << 5));
                    const float4 ds4 = *reinterpret_cast<const float4*>(sds + sw_p0 + (sub << 5));
                    const float4 ov = *reinterpret_cast<const float4*>(sdo + sw_d0 + (sub << 6));
                    const float4 qv = *reinterpret_cast<const float4*>(sq + sw_d0 + (sub << 6));
                    gv[0][0] = fmaf(p4.x, ov.x, gv[0][0]); gv[0][1] = fmaf(p4.x, ov.y, gv[0][1]);
                    gv[0][2] = fmaf(p4.x, ov.z, gv[0][2]); gv[0][3] = fmaf(p4.x, ov.w, gv[0][3]);
                    gv[1][0] = fmaf(p4.y, ov.x, gv[1][0]); gv[1][1] = fmaf(p4.y, ov.y, gv[1][1]);
                    gv[1][2] = fmaf(p4.y, ov.z, gv[1][2]); gv[1][3] = fmaf(p4.y, ov.w, gv[1][3]);
                    gv[2][0] = fmaf(p4.z, ov.x, gv[2][0]); gv[2][1] = fmaf(p4.z, ov.y, gv[2][1]);
                    gv[2][2] = fmaf(p4.z, ov.z, gv[2][2]); gv[2][3] = fmaf(p4.z, ov.w, gv[2][3]);
                    gv[3][0] = fmaf(p4.w, ov.x, gv[3][0]); gv[3][1] = fmaf(p4.w, ov.y, gv[3][1]);
                    gv[3][2] = fmaf(p4.w, ov.z, gv[3][2]); gv[3][3] = fmaf(p4.w, ov.w, gv[3][3]);
                    gk[0][0] = fmaf(ds4.x, qv.x, gk[0][0]); gk[0][1] = fmaf(ds4.x, qv.y, gk[0][1]);
                    gk[0][2] = fmaf(ds4.x, qv.z, gk[0][2]); gk[0][3] = fmaf(ds4.x, qv.w, gk[0][3]);
                    gk[1][0] = fmaf(ds4.y, qv.x, gk[1][0]); gk[1][1] = fmaf(ds4.y, qv.y, gk[1][1]);
                    gk[1][2] = fmaf(ds4.y, qv.z, gk[1][2]); gk[1][3] = fmaf(ds4.y, qv.w, gk[1][3]);
                    gk[2][0] = fmaf(ds4.z, qv.x, gk[2][0]); gk[2][1] = fmaf(ds4.z, qv.y, gk[2][1]);
                    gk[2][2] = fmaf(ds4.z, qv.z, gk[2][2]); gk[2][3] = fmaf(ds4.z, qv.w, gk[2][3]);
                    gk[3][0] = fmaf(ds4.w, qv.x, gk[3][0]); gk[3][1] = fmaf(ds4.w, qv.y, gk[3][1]);
                    gk[3][2] = fmaf(ds4.w, qv.z, gk[3][2]); gk[3][3] = fmaf(ds4.w, qv.w, gk[3][3]);
                }
            }
        }

        // Phase C: dQ += (dS * scale) @ K (4 query rows x 4 dims).
        if (warp_has_q && tx < D4) {
            float gq[4][4];
            #pragma unroll
            for (int r = 0; r < 4; r++) gq[r][0] = gq[r][1] = gq[r][2] = gq[r][3] = 0.f;
            const int dsrow0 = ty << 7;
            #pragma unroll 4
            for (int j4 = 0; j4 < k_j4; j4++) {
                const float* dsb0 = sds + dsrow0 + ((j4 ^ ty) << 2);
                const float* kb0 = sk + (j4 << 8) + ((tx ^ j4) << 2);
                float4 dsv[4], kv[4];
                dsv[0] = *reinterpret_cast<const float4*>(dsb0);
                dsv[1] = *reinterpret_cast<const float4*>(dsb0 + 32);
                dsv[2] = *reinterpret_cast<const float4*>(dsb0 + 64);
                dsv[3] = *reinterpret_cast<const float4*>(dsb0 + 96);
                kv[0] = *reinterpret_cast<const float4*>(kb0);
                kv[1] = *reinterpret_cast<const float4*>(kb0 + 64);
                kv[2] = *reinterpret_cast<const float4*>(kb0 + 128);
                kv[3] = *reinterpret_cast<const float4*>(kb0 + 192);
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].x, kv[0].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].x, kv[0].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].x, kv[0].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].x, kv[0].w, gq[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].y, kv[1].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].y, kv[1].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].y, kv[1].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].y, kv[1].w, gq[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].z, kv[2].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].z, kv[2].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].z, kv[2].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].z, kv[2].w, gq[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    gq[r][0] = fmaf(dsv[r].w, kv[3].x, gq[r][0]);
                    gq[r][1] = fmaf(dsv[r].w, kv[3].y, gq[r][1]);
                    gq[r][2] = fmaf(dsv[r].w, kv[3].z, gq[r][2]);
                    gq[r][3] = fmaf(dsv[r].w, kv[3].w, gq[r][3]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int row = q0 + ty * 4 + r;
                if (ty * 4 + r >= q_lim) continue;
                float* qrow = dqb[row] + tx * 4;
                if (single_k_block) {
                    if (dq_al) {
                        *reinterpret_cast<float4*>(qrow) = make_float4(
                            gq[r][0] * scale, gq[r][1] * scale, gq[r][2] * scale, gq[r][3] * scale);
                    } else {
                        qrow[0] = gq[r][0] * scale; qrow[1] = gq[r][1] * scale;
                        qrow[2] = gq[r][2] * scale; qrow[3] = gq[r][3] * scale;
                    }
                } else {
                    atomicAdd(qrow + 0, gq[r][0] * scale);
                    atomicAdd(qrow + 1, gq[r][1] * scale);
                    atomicAdd(qrow + 2, gq[r][2] * scale);
                    atomicAdd(qrow + 3, gq[r][3] * scale);
                }
            }
        }
    }
    if (tx < D4) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int key = k0 + ty * 4 + r;
            if (ty * 4 + r >= k_lim) continue;
            float* krow = dkb[key] + tx * 4;
            float* vrow = dvb[key] + tx * 4;
            if (dk_al) {
                *reinterpret_cast<float4*>(krow) = make_float4(
                    gk[r][0], gk[r][1], gk[r][2], gk[r][3]);
            } else {
                krow[0] = gk[r][0]; krow[1] = gk[r][1];
                krow[2] = gk[r][2]; krow[3] = gk[r][3];
            }
            if (dv_al) {
                *reinterpret_cast<float4*>(vrow) = make_float4(
                    gv[r][0], gv[r][1], gv[r][2], gv[r][3]);
            } else {
                vrow[0] = gv[r][0]; vrow[1] = gv[r][1];
                vrow[2] = gv[r][2]; vrow[3] = gv[r][3];
            }
        }
    }
}

} // namespace mea_bwd
"""


# Keep the base source for other sizes so their compiled kernels can be reused.
_TILED_SHORT_KERNELS = _KERNELS + r"""
namespace mea_fwd {
__device__ __forceinline__ float short_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool CAUSAL, int MASK>
__global__ void __launch_bounds__(256, 2) forward_short_tile(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows ol) {
    constexpr int D = 64, KeyPad = 64;
    constexpr int Rows = 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const int bh = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * Rows + warp;
    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> ob(o, ol, bh);
    __shared__ float query[Rows][D];
    // Store K transposed so each warp can score 32 keys in parallel.
    // The extra column keeps the cooperative transpose free of bank conflicts.
    __shared__ float keys[D][KeyPad + 1];
    __shared__ __align__(16) float values[KeyPad][D];
    __shared__ float probabilities[Rows][KeyPad];

    if (row < lq) {
        query[warp][lane] = qb[row][lane] * scale;
        query[warp][lane + 32] = qb[row][lane + 32] * scale;
    }
    const bool vector = ((reinterpret_cast<uintptr_t>(kb.p) | reinterpret_cast<uintptr_t>(vb.p)) & 15u) == 0
        && ((kb.stride | vb.stride) & 3) == 0;
    if (vector) {
        for (int i = tid * 4; i < lk * D; i += Rows * 128) {
            const int key = i >> 6, dim = i & 63;
            float4 raw_k = *reinterpret_cast<const float4*>(kb[key] + dim);
            keys[dim][key] = raw_k.x; keys[dim + 1][key] = raw_k.y;
            keys[dim + 2][key] = raw_k.z; keys[dim + 3][key] = raw_k.w;
            *reinterpret_cast<float4*>(values[key] + dim) =
                *reinterpret_cast<const float4*>(vb[key] + dim);
        }
    } else {
        for (int i = tid; i < lk * D; i += Rows * 32) {
            const int key = i >> 6, dim = i & 63;
            keys[dim][key] = kb[key][dim];
            values[key][dim] = vb[key][dim];
        }
    }
    __syncthreads();
    if (row >= lq) return;

    // Fused 2-column QK loop: read query[warp][dim] once for both lane and lane + 32.
    const int c0 = lane, c1 = lane + 32;
    const bool ok0 = c0 < lk && (!CAUSAL || c0 <= row);
    const bool ok1 = c1 < lk && (!CAUSAL || c1 <= row);
    const long long mask_row = MASK ? mask.base(bh) + (long long)row * mask.row_stride : 0;
    float bias0 = 0.f, bias1 = 0.f;
    bool en0 = ok0, en1 = ok1;
    if (MASK == 1) {
        if (en0) en0 = static_cast<const bool*>(mask.data)[mask_row + c0 * mask.col_stride];
        if (en1) en1 = static_cast<const bool*>(mask.data)[mask_row + c1 * mask.col_stride];
    } else if (MASK == 2) {
        if (en0) {
            bias0 = static_cast<const float*>(mask.data)[mask_row + c0 * mask.col_stride];
            en0 = (bias0 != -INFINITY);
        }
        if (en1) {
            bias1 = static_cast<const float*>(mask.data)[mask_row + c1 * mask.col_stride];
            en1 = (bias1 != -INFINITY);
        }
    }
    float s0 = 0.f, s1 = 0.f;
    #pragma unroll 8
    for (int dim = 0; dim < D; ++dim) {
        const float qv = query[warp][dim];
        s0 = fmaf(qv, keys[dim][c0], s0);
        s1 = fmaf(qv, keys[dim][c1], s1);
    }
    const float l0 = en0 ? (MASK == 2 ? s0 + bias0 : s0) : -INFINITY;
    const float l1 = en1 ? (MASK == 2 ? s1 + bias1 : s1) : -INFINITY;

    float top = fmaxf(l0, l1);
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, i));
    const float p0 = (top != -INFINITY && l0 != -INFINITY) ? short_exp2f((l0 - top) * LOG2E) : 0.f;
    const float p1 = (top != -INFINITY && l1 != -INFINITY) ? short_exp2f((l1 - top) * LOG2E) : 0.f;
    probabilities[warp][c0] = p0;
    probabilities[warp][c1] = p1;
    float denom = warp_sum(p0 + p1);
    const float inv = denom > 0.f ? 1.f / denom : 0.f;
    __syncwarp();

    float out0 = 0.f, out1 = 0.f;
    int key = 0;
    for (; key + 3 < lk; key += 4) {
        const float w0 = probabilities[warp][key + 0], w1 = probabilities[warp][key + 1];
        const float w2 = probabilities[warp][key + 2], w3 = probabilities[warp][key + 3];
        out0 = fmaf(w0, values[key + 0][lane], out0);
        out1 = fmaf(w0, values[key + 0][lane + 32], out1);
        out0 = fmaf(w1, values[key + 1][lane], out0);
        out1 = fmaf(w1, values[key + 1][lane + 32], out1);
        out0 = fmaf(w2, values[key + 2][lane], out0);
        out1 = fmaf(w2, values[key + 2][lane + 32], out1);
        out0 = fmaf(w3, values[key + 3][lane], out0);
        out1 = fmaf(w3, values[key + 3][lane + 32], out1);
    }
    for (; key < lk; ++key) {
        const float w = probabilities[warp][key];
        out0 = fmaf(w, values[key][lane], out0);
        out1 = fmaf(w, values[key][lane + 32], out1);
    }
    ob[row][lane] = out0 * inv;
    ob[row][lane + 32] = out1 * inv;
}

// Specialized zero-barrier, full-ILP kernel for D=64 and tiny key lengths (1 <= lk <= 4):
// issues all K and V loads concurrently before warp reductions and uses fast ex2.approx.
template <bool CAUSAL, int MASK>
__global__ void __launch_bounds__(SHORT_THREADS) forward_short_ilp4(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ o,
        int lq, int lk, float scale, mea::Mask mask, mea::Rows ql, mea::Rows kl,
        mea::Rows vl, mea::Rows ol) {
    constexpr float LOG2E = 1.4426950408889634f;
    const int bh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= lq) return;

    const mea::RowPtr<const float> qb(q, ql, bh), kb(k, kl, bh), vb(v, vl, bh);
    const mea::RowPtr<float> obase(o, ol, bh);
    const bool q_al = ((reinterpret_cast<size_t>(qb.p) & 7u) == 0) && ((qb.stride & 1) == 0);
    const bool k_al = ((reinterpret_cast<size_t>(kb.p) & 7u) == 0) && ((kb.stride & 1) == 0);
    const bool v_al = ((reinterpret_cast<size_t>(vb.p) & 7u) == 0) && ((vb.stride & 1) == 0);
    const bool o_al = ((reinterpret_cast<size_t>(obase.p) & 7u) == 0) && ((obase.stride & 1) == 0);

    float qv[2];
    VecRow<64, 2>::load(qb[row], lane, q_al, qv);
    qv[0] *= scale;
    qv[1] *= scale;

    const int kend = CAUSAL ? min(lk, row + 1) : lk;
    float kv0[2] = {0.f, 0.f}, kv1[2] = {0.f, 0.f}, kv2[2] = {0.f, 0.f}, kv3[2] = {0.f, 0.f};
    if (0 < kend) VecRow<64, 2>::load(kb[0], lane, k_al, kv0);
    if (1 < kend) VecRow<64, 2>::load(kb[1], lane, k_al, kv1);
    if (2 < kend) VecRow<64, 2>::load(kb[2], lane, k_al, kv2);
    if (3 < kend) VecRow<64, 2>::load(kb[3], lane, k_al, kv3);

    float d0 = fmaf(qv[0], kv0[0], qv[1] * kv0[1]);
    float d1 = fmaf(qv[0], kv1[0], qv[1] * kv1[1]);
    float d2 = fmaf(qv[0], kv2[0], qv[1] * kv2[1]);
    float d3 = fmaf(qv[0], kv3[0], qv[1] * kv3[1]);

    float vv0[2] = {0.f, 0.f}, vv1[2] = {0.f, 0.f}, vv2[2] = {0.f, 0.f}, vv3[2] = {0.f, 0.f};
    if (0 < kend) VecRow<64, 2>::load(vb[0], lane, v_al, vv0);
    if (1 < kend) VecRow<64, 2>::load(vb[1], lane, v_al, vv1);
    if (2 < kend) VecRow<64, 2>::load(vb[2], lane, v_al, vv2);
    if (3 < kend) VecRow<64, 2>::load(vb[3], lane, v_al, vv3);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        d3 += __shfl_xor_sync(0xffffffffu, d3, off);
    }

    const long long mask_row = MASK ? (mask.base(bh) + (long long)row * mask.row_stride) : 0;
    float s[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= kend) {
            s[c] = -INFINITY;
        } else if (MASK == 1) {
            if (!static_cast<const bool*>(mask.data)[mask_row + c * mask.col_stride]) s[c] = -INFINITY;
        } else if (MASK == 2) {
            const float mv = static_cast<const float*>(mask.data)[mask_row + c * mask.col_stride];
            s[c] = (mv == -INFINITY) ? -INFINITY : (s[c] + mv);
        }
    }

    const float rmax = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
    float acc[2] = {0.f, 0.f};
    float inv = 0.f;
    if (rmax > -INFINITY) {
        const float p0 = (s[0] == -INFINITY) ? 0.f : short_exp2f((s[0] - rmax) * LOG2E);
        const float p1 = (s[1] == -INFINITY) ? 0.f : short_exp2f((s[1] - rmax) * LOG2E);
        const float p2 = (s[2] == -INFINITY) ? 0.f : short_exp2f((s[2] - rmax) * LOG2E);
        const float p3 = (s[3] == -INFINITY) ? 0.f : short_exp2f((s[3] - rmax) * LOG2E);
        const float psum = (p0 + p1) + (p2 + p3);
        if (psum > 0.f) {
            inv = 1.f / psum;
            acc[0] = fmaf(p0, vv0[0], fmaf(p1, vv1[0], fmaf(p2, vv2[0], p3 * vv3[0])));
            acc[1] = fmaf(p0, vv0[1], fmaf(p1, vv1[1], fmaf(p2, vv2[1], p3 * vv3[1])));
        }
    }
    VecRow<64, 2>::store(obase[row], lane, o_al, acc, inv);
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


def _row_delta_fused_launch(d, call, dout_seq=None):
    lq, lk = call.lengths()
    heads = f"in0->shape[0] * {call.heads_expr()}"
    kernel = f"mea::row_delta_fused<{d}, {call.template()}>"
    rows_per_block = 16 if (d <= 64 and d % 4 == 0) else 8
    if call.packed_qkv:
        q_off = f"((long long)({call.heads_expr()}) * {d})"
        d_seq = call.seq[0] if dout_seq is None else dout_seq
        ol_arg = _rows_args("in2", True, call.heads_expr(), 1)
        dol_arg = _rows_args("in1", d_seq, call.heads_expr(), 1)
        args = (f"in0_p, in0_p + {q_off}, in0_p + 2 * {q_off}, in1_p, in2_p, in3_p, out0_p, "
                f"{lq}, {lk}, (int)({heads}), {float(call.scale)!r}f, {_RECOMPUTE_INV_ABOVE_FUSED!r}f, "
                f"{call.args(4, extra_rows=[ol_arg, dol_arg])}")
    else:
        d_seq = call.seq[0] if dout_seq is None else dout_seq
        ol_arg = _rows_args("in4", call.seq[0], call.heads_expr(), 1)
        dol_arg = _rows_args("in3", d_seq, call.heads_expr(), 1)
        args = (f"in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, {lq}, {lk}, (int)({heads}), "
                f"{float(call.scale)!r}f, {_RECOMPUTE_INV_ABOVE_FUSED!r}f, "
                f"{call.args(6, extra_rows=[ol_arg, dol_arg])}")
    return f"""
    {{
        const int64_t total_rows = (int64_t)({heads}) * (int64_t)({lq});
        const int64_t blocks64 = (total_rows + {rows_per_block - 1}) / {rows_per_block};
        const unsigned int blocks = (unsigned int)(blocks64 > 2147483647LL ? 2147483647LL : blocks64);
        if (blocks > 0u) {kernel}<<<blocks, mea::FUSED_DELTA_THREADS>>>({args});
    }}
    """


def _backward_launch(d, call, delta_type="double", dout_seq=None):
    lq_expr, lk_expr = call.lengths()
    heads = f"in0->shape[0] * {call.heads_expr()}"
    d_seq = call.seq[0] if dout_seq is None else dout_seq
    if call.packed_qkv:
        q_off = f"((long long)({call.heads_expr()}) * {d})"
        dol_arg = _rows_args("in1", d_seq, call.heads_expr(), 1)
        args = (f"in0_p, in0_p + {q_off}, in0_p + 2 * {q_off}, in1_p, in2_p, in3_p, "
                f"out0_p, out0_p + {q_off}, out0_p + 2 * {q_off}, "
                f"{lq_expr}, {lk_expr}, {float(call.scale)!r}f, "
                f"{call.args(4, grads=True, extra_rows=[dol_arg])}")
        smem32 = _smem_register_backward(d)
        fallback = _launch(
            f"mea_bwd::backward<{d}, {call.template()}, {delta_type}>",
            f"({lk_expr} + 31) / 32, {heads}",
            smem32, args, threads="mea_bwd::THREADS")
        return f"""
    {{
        const int n_heads = {heads};
        const int k_blocks64 = ({lk_expr} + 63) / 64;
        if (({lq_expr}) <= 128 && ({lk_expr}) <= 128 && k_blocks64 * n_heads < 192) {{
            auto fn32 = mea_bwd::backward_d64_r32<{d}, {call.template()}, {delta_type}>;
            cudaFuncSetAttribute(fn32, cudaFuncAttributeMaxDynamicSharedMemorySize, mea_bwd::BWD32_SMEM);
            if (cudaFuncSetAttribute(fn32, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                cudaGetLastError();
            const int k_blocks32 = ({lk_expr} + 31) / 32;
            if (k_blocks32 > 1 || {call.mask[0]} != 0 || {str(bool(call.causal)).lower()})
                cudaMemsetAsync(out0_p, 0, out0->size, 0);
            fn32<<<dim3(k_blocks32, n_heads), mea_bwd::BWD32_THREADS, mea_bwd::BWD32_SMEM>>>({args});
        }} else {{
            auto fn64 = mea_bwd::backward_d64<{d}, {call.template()}, {delta_type}>;
            if (cudaFuncSetAttribute(fn64, cudaFuncAttributeMaxDynamicSharedMemorySize, mea_bwd::BWD64_SMEM) == cudaSuccess) {{
                const int q_tiles = ({lq_expr} + 63) / 64;
                int split_z = 1;
                if (k_blocks64 * n_heads < 64 && q_tiles >= 8) {{
                    split_z = 128 / (k_blocks64 * n_heads);
                    if (split_z > q_tiles / 4) split_z = q_tiles / 4;
                    if (split_z > 8) split_z = 8;
                    if (split_z < 1) split_z = 1;
                }}
                if (split_z > 1 || {lk_expr} > 64 || {call.mask[0]} != 0 || {str(bool(call.causal)).lower()})
                    cudaMemsetAsync(out0_p, 0, out0->size, 0);
                fn64<<<dim3(k_blocks64, n_heads, split_z), mea_bwd::BWD64_THREADS, mea_bwd::BWD64_SMEM>>>({args});
            }} else {{
                cudaGetLastError();
                cudaMemsetAsync(out0_p, 0, out0->size, 0);
                {fallback}
            }}
        }}
    }}
    """
    dol_arg = _rows_args("in3", d_seq, call.heads_expr(), 1)
    args = (f"in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p, out2_p, "
            f"{lq_expr}, {lk_expr}, {float(call.scale)!r}f, "
            f"{call.args(6, grads=True, extra_rows=[dol_arg])}")
    smem32 = _smem_register_backward(d)
    fallback = _launch(
        f"mea_bwd::backward<{d}, {call.template()}, {delta_type}>",
        f"({lk_expr} + 31) / 32, {heads}",
        smem32, args, threads="mea_bwd::THREADS")
    if not (32 <= d <= 64 and d % 4 == 0):
        return "cudaMemsetAsync(out0_p, 0, out0->size, 0);\n" + fallback
    return f"""
    {{
        const int n_heads = {heads};
        const int k_blocks64 = ({lk_expr} + 63) / 64;
        if (({lq_expr}) <= 128 && ({lk_expr}) <= 128 && k_blocks64 * n_heads < 192) {{
            auto fn32 = mea_bwd::backward_d64_r32<{d}, {call.template()}, {delta_type}>;
            cudaFuncSetAttribute(fn32, cudaFuncAttributeMaxDynamicSharedMemorySize, mea_bwd::BWD32_SMEM);
            if (cudaFuncSetAttribute(fn32, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                cudaGetLastError();
            const int k_blocks32 = ({lk_expr} + 31) / 32;
            if (k_blocks32 > 1 || {call.mask[0]} != 0 || {str(bool(call.causal)).lower()})
                cudaMemsetAsync(out0_p, 0, out0->size, 0);
            fn32<<<dim3(k_blocks32, n_heads), mea_bwd::BWD32_THREADS, mea_bwd::BWD32_SMEM>>>({args});
        }} else {{
            if ({lk_expr} > 64 || {call.mask[0]} != 0 || {str(bool(call.causal)).lower()})
                cudaMemsetAsync(out0_p, 0, out0->size, 0);
            auto fn64 = mea_bwd::backward_d64<{d}, {call.template()}, {delta_type}>;
            if (cudaFuncSetAttribute(fn64, cudaFuncAttributeMaxDynamicSharedMemorySize, mea_bwd::BWD64_SMEM) == cudaSuccess) {{
                const int q_tiles = ({lq_expr} + 63) / 64;
                int split_z = 1;
                if (k_blocks64 * n_heads < 64 && q_tiles >= 8) {{
                    split_z = 128 / (k_blocks64 * n_heads);
                    if (split_z > q_tiles / 4) split_z = q_tiles / 4;
                    if (split_z > 8) split_z = 8;
                    if (split_z < 1) split_z = 1;
                }}
                if (split_z > 1) {{
                    cudaMemsetAsync(out1_p, 0, out1->size, 0);
                    cudaMemsetAsync(out2_p, 0, out2->size, 0);
                }}
                fn64<<<dim3(k_blocks64, n_heads, split_z), mea_bwd::BWD64_THREADS, mea_bwd::BWD64_SMEM>>>({args});
            }} else {{
                cudaGetLastError();
                if ({lk_expr} <= 64 && {call.mask[0]} == 0 && !{str(bool(call.causal)).lower()})
                    cudaMemsetAsync(out0_p, 0, out0->size, 0);
                {fallback}
            }}
        }}
    }}
    """


def _forward_launch(d, rpt, call, out_normalizer="out1_p"):
    lq_expr, lk_expr = call.lengths()
    heads = f"in0->shape[0] * {call.heads_expr()}"
    if call.packed_qkv:
        q_off = f"((long long)({call.heads_expr()}) * {d})"
        args = (f"in0_p, in0_p + {q_off}, in0_p + 2 * {q_off}, out0_p, {out_normalizer}, "
                f"{lq_expr}, {lk_expr}, {float(call.scale)!r}f, {call.args(1)}, "
                f"{_rows_args('out0', True, call.heads_expr(), 1)}")
    else:
        args = (f"in0_p, in1_p, in2_p, out0_p, {out_normalizer}, {lq_expr}, {lk_expr}, "
                f"{float(call.scale)!r}f, {call.args(3)}, "
                f"{_rows_args('out0', call.seq[0], call.heads_expr(), 1)}")
    if 32 <= d <= 64 and d % 4 == 0:
        return f"""
        {{
            const int n_heads = {heads};
            const int q_blocks64 = ({lq_expr} + 63) / 64;
            if (({lq_expr}) <= 128 && q_blocks64 * n_heads < 192) {{
                auto fn32 = mea_fwd::forward_d64_r32<{d}, {call.forward_template()}>;
                cudaFuncSetAttribute(fn32, cudaFuncAttributeMaxDynamicSharedMemorySize, mea_fwd::FWD32_SMEM);
                if (cudaFuncSetAttribute(fn32, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                    cudaGetLastError();
                fn32<<<dim3(({lq_expr} + 31) / 32, n_heads), mea_fwd::FWD64_THREADS, mea_fwd::FWD32_SMEM>>>({args});
            }} else {{
                auto fn = mea_fwd::forward_d64<{d}, {call.forward_template()}>;
                cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 64 * 64 * 4);
                if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                    cudaGetLastError();
                fn<<<dim3(q_blocks64, n_heads), mea_fwd::FWD64_THREADS, 3 * 64 * 64 * 4>>>({args});
            }}
        }}
        """
    bq = 16 * rpt
    smem = _smem_register_forward(d, rpt)
    return _launch(
        f"mea_fwd::forward<{d}, {rpt}, {call.forward_template()}>",
        f"({lq_expr} + {bq} - 1) / {bq}, {heads}",
        smem, args, threads="mea_fwd::THREADS")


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
    # Require enough effective 64-row work to saturate the GPU before picking
    # 64-row tiles; short tail overhangs like L=68 at B*H=64 otherwise launch
    # 64 full + 64 tiny 4-row blocks at 1 block/SM instead of 2+ blocks/SM.
    return 4 if lq * b * h >= _SM_BLOCKS * 64 else 1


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

    __slots__ = ("scale", "causal", "mask", "seq", "keep", "seed", "group", "packed_qkv", "packed_qkv_var")

    def __init__(self, scale, causal, mask, seq, dropout_p, group=1, packed_qkv=False, packed_qkv_var=None):
        self.scale, self.causal, self.mask, self.seq = scale, causal, mask, seq
        self.group = group
        self.packed_qkv = packed_qkv
        self.packed_qkv_var = packed_qkv_var
        self.keep = 1.0 - dropout_p
        # Drawn by the runtime's generator, so a captured step draws anew on
        # every replay; the backward reads the same two floats directly (no
        # extra multiply+cast kernel per layer).
        self.seed = jt.random((2,)).stop_grad() if dropout_p > 0 else None

    def extras(self):
        if self.mask[0] == 3:
            biases = list(self.mask[1])
        else:
            biases = [self.mask[1]] if self.mask[0] else []
        return biases + ([self.seed] if self.seed is not None else [])

    def args(self, first_extra, grads=False, extra_rows=()):
        index = first_extra
        mask = _mask_args(self.mask, self.heads_expr(), index) if self.mask[0] \
            else _mask_args(self.mask, self.heads_expr(), 0)
        if self.mask[0]:
            index += 2 if self.mask[0] == 3 else 1
        heads = self.heads_expr()
        if self.packed_qkv:
            packed = _packed_qkv_rows_args("in0", heads)
            rows = [packed, packed, packed]
            if grads:
                rows += [packed, packed]
        else:
            rows = [_rows_args(f"in{i}", seq, heads, 1 if i == 0 else self.group)
                    for i, seq in enumerate(self.seq)]
            if grads:
                # The key and value gradients: in their tensors' own layouts, or
                # one dense head per query head to be summed afterwards.
                if self.group == 1:
                    rows += rows[1:]
                else:
                    rows += [_rows_args(f"out{i}", False, heads, 1) for i in (1, 2)]
        if extra_rows:
            rows = rows + list(extra_rows)
        if self.seed is not None:
            dropout = f"mea::Dropout{{(const float*)in{index}_p, {self.keep!r}f}}"
        else:
            dropout = "mea::Dropout{nullptr, 1.f}"
        return f"{mask}, {', '.join(rows)}, {dropout}"

    def heads_expr(self):
        if self.packed_qkv:
            return "in0->shape[3]"
        return "in0->shape[2]" if self.seq[0] else "in0->shape[1]"

    def lengths(self):
        if self.packed_qkv:
            return "in0->shape[1]", "in0->shape[1]"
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


def _packed_qkv_rows_args(t, heads):
    """`mea::Rows` of one slice inside a dense `[b, s, 3, h, d]` packed QKV tensor."""
    return (f"mea::Rows{{(int){heads}, (long long){t}->shape[1] * 3LL * {t}->shape[3] * "
            f"{t}->shape[4], (long long){t}->shape[4], "
            f"(long long)3LL * {t}->shape[3] * {t}->shape[4], 1}}")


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
    # Tiny key counts (1..4) issue all K and V loads concurrently with zero barriers.
    flags = f"{str(bool(causal)).lower()}, {mask_kind}"
    if d == 64 and 1 <= lk <= 4:
        return f"mea_fwd::forward_short_ilp4<{flags}>", _TILED_SHORT_KERNELS, 4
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
    # When the query (or self-attention value, e.g. after RoPE materializes Q/K)
    # packs heads within each token, write the result the same way so unpacking
    # the head axis back to [b, lq, h * d] needs only a zero-copy storage view.
    _, query_strides, _ = layouts[0]
    _, value_strides, _ = layouts[2]
    sequence_major = (
        h > 1 and lq > 1
        and ((query_strides[1] == d and query_strides[2] >= h * d)
             or (lq == lk and value_strides[1] == d and value_strides[2] >= h * d))
    )
    output_shape = (b, lq, h, d) if sequence_major else query.shape
    output_rows = _rows_args('out0', sequence_major, str(h), 1)
    call = _Call(scale, causal, mask, (False, False, False), 0.)
    pointers, rows = [], []
    for index, (_, strides, offset) in enumerate(layouts):
        pointers.append(f"(in{index}_p + {offset})")
        rows.append(f"mea::Rows{{{h}, {strides[0]}LL, {strides[1]}LL, {strides[2]}LL, 1}}")
    if _use_short_forward(lq, lk, d, b * h):
        kernel, header, rows_per_block = _short_forward_kernel(d, lq, lk, causal, mask[0])
        carveout = (
            f"cudaFuncSetAttribute({kernel}, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
            if "forward_short_tile" in kernel else ""
        )
        src = (
            carveout +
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
    call.packed_qkv = False
    # Only the presence of dropout enters source generation. The actual seed
    # remains a fresh tensor input of each forward and its backward.
    call.seed = True if seeded else None
    forward = _forward_launch(d, rpt, call, "out1_p")
    row = _row_delta_launch(d, call)
    backward = _backward_launch(d, call, "double")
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
    if call.packed_qkv:
        b, lq, _, h, d = (int(size) for size in query.shape)
        rpt = _choose_rpt(lq, b, h, d)
        key_ = ("packed", d, rpt, call.causal, call.mask[0], call.mask[2],
                float(call.scale), call.seed is not None, call.keep)
        src = _FORWARD_SOURCES.get(key_)
        if src is None:
            src = _FORWARD_SOURCES[key_] = _forward_launch(d, rpt, call, "out1_p")
        return jt.code(
            [(b, lq, h, d), (b, h, lq, 2)], ["float32", "float32"],
            [query] + call.extras(),
            cuda_header=_KERNELS, cuda_src=src)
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
            carveout = (
                f"cudaFuncSetAttribute({kernel}, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
                if "forward_short_tile" in kernel else ""
            )
            src = _SHORT_FORWARD_SOURCES[key_] = (
                carveout +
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
        src = _FORWARD_SOURCES[key_] = _forward_launch(d, rpt, call, "out1_p")
    return jt.code(
        [query.shape, (b, h, lq, 2)], ["float32", "float32"], [query, key, value] + call.extras(),
        cuda_header=_KERNELS, cuda_src=src)


def _row_delta_fused(query, key, value, grad_out, out, normalizer, call, dout_seq=None):
    if call.packed_qkv:
        b, lq, _, h, d = (int(size) for size in query.shape)
        return jt.code(
            (b, h, lq), "float32",
            [query, grad_out, out, normalizer] + call.extras(),
            cuda_header=_KERNELS,
            cuda_src=_row_delta_fused_launch(d, call, dout_seq=dout_seq))
    b = int(query.shape[0])
    h = int(query.shape[2] if call.seq[0] else query.shape[1])
    lq = int(query.shape[1] if call.seq[0] else query.shape[2])
    d = int(query.shape[3])
    return jt.code(
        (b, h, lq), "float32",
        [query, key, value, grad_out, out, normalizer] + call.extras(),
        cuda_header=_KERNELS,
        cuda_src=_row_delta_fused_launch(d, call, dout_seq=dout_seq))


def _backward(query, key, value, grad_out, normalizer, delta, call, dout_seq=None):
    delta_type = "float" if _jittor_dtype_name(delta.dtype) == "float32" else "double"
    if call.packed_qkv:
        d = int(query.shape[4])
        return jt.code(
            query.shape, "float32",
            [query, grad_out, normalizer, delta] + call.extras(),
            cuda_header=_KERNELS,
            cuda_src=_backward_launch(d, call, delta_type, dout_seq=dout_seq))
    d = int(query.shape[3])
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
        cuda_src=_backward_launch(d, call, delta_type, dout_seq=dout_seq))


def _sum_groups(grad, like, seq, group):
    """A per-query-head key/value gradient summed into `like`'s heads and layout."""
    b, heads, length, d = (int(size) for size in grad.shape)
    grad = grad.reshape((b, heads // group, group, length, d)).sum(2)
    return grad.transpose(0, 2, 1, 3) if seq else grad


class _FusedAttentionF32(jt.Function):
    # q, k, v are the tensors handed to the kernels (see `_physical`), or
    # When `call.packed_qkv` is True, `query`, `key`, `value` remain the three
    # differentiable logical inputs so gradients requested for any individual
    # view are preserved, while `call.packed_qkv_var` supplies the dense
    # `[b, s, 3, h, d]` backing storage for the packed forward/backward kernels.
    def execute(self, query, key, value, call):
        self.call = call
        if call.packed_qkv:
            packed_qkv = call.packed_qkv_var
            out, normalizer = _forward(packed_qkv, None, None, call)
            self.saved = (packed_qkv, None, None, out, normalizer)
        else:
            out, normalizer = _forward(query, key, value, call)
            self.saved = (query, key, value, out, normalizer)
        return out

    def grad(self, grad_out):
        query, key, value, out, normalizer = self.saved
        call = self.call
        grad_out = grad_out.float32()
        dout_seq = call.seq[0]
        if not grad_out._storage_is_contiguous():
            # Unwrap a `(0, 2, 1, 3)` transpose view without copying, or
            # materialize once so `_row_delta_fused` and `_backward` share it.
            unwrapped, is_perm = _physical(grad_out, preserve_gradient_edge=False)
            if is_perm and unwrapped._storage_is_contiguous():
                grad_out = unwrapped
                dout_seq = not call.seq[0]
            else:
                grad_out = grad_out.contiguous()
        delta = _row_delta_fused(
            query, key, value, grad_out, out, normalizer, call, dout_seq=dout_seq)
        if call.packed_qkv:
            dqkv = _backward(
                query, None, None, grad_out, normalizer, delta, call, dout_seq=dout_seq)
            dq = dqkv[:, :, 0, :, :].transpose(0, 2, 1, 3)
            dk = dqkv[:, :, 1, :, :].transpose(0, 2, 1, 3)
            dv = dqkv[:, :, 2, :, :].transpose(0, 2, 1, 3)
            return dq, dk, dv, None
        grad_query, grad_key, grad_value = _backward(
            query, key, value, grad_out, normalizer, delta, call, dout_seq=dout_seq)
        if call.group > 1:
            grad_key = _sum_groups(grad_key, key, call.seq[1], call.group)
            grad_value = _sum_groups(grad_value, value, call.seq[2], call.group)
        return grad_query, grad_key, grad_value, None


def _packed_qkv_root_for_training(query, key, value):
    """Return differentiable dense ``(b, s, 3, h, d)`` root if ``q, k, v`` are
    hook-free view slices (or capture-time pending `.contiguous()` copies of
    view slices) of one contiguous packed QKV tensor, else None."""
    if tuple(query.shape) != tuple(key.shape) or tuple(query.shape) != tuple(value.shape):
        return None
    b, h, s, d = (int(size) for size in query.shape)
    if b <= 0 or h <= 0 or s <= 0 or d <= 0:
        return None
    unwrapped = []
    allow_unwrap = None
    for t in (query, key, value):
        cur = t
        if cur._is_pending_contiguous():
            if allow_unwrap is None:
                from jittor._runtime import step_capture
                allow_unwrap = step_capture.tracing() or step_capture.active()
            if (allow_unwrap
                    and not getattr(cur, "_retains_grad", False)
                    and not getattr(cur, "retains_grad", False)
                    and not getattr(cur, "_backward_hooks", None)
                    and not getattr(cur, "_jittor_gradient_hooks", None)):
                cur = cur._input(0)
        unwrapped.append(cur)
    query, key, value = unwrapped
    if all(t._storage_is_contiguous() for t in (query, key, value)):
        return None
    expected = (3 * s * h * d, d, 3 * h * d, 1)
    for t in (query, key, value):
        if not _output_requires_grad(t):
            return None
        st = tuple(int(v) for v in t._storage_strides())
        if len(st) != 4 or st[-1] != 1 or any(v < 0 for v in st):
            return None
        for dim_size, actual_s, exp_s in zip((b, h, s, d), st, expected):
            if dim_size > 1 and actual_s != exp_s:
                return None
    # Walk the differentiable view chain (using Python view records when present,
    # or pure-view pending graph producers when intermediate holders were
    # dropped, as in `qkv.split(c, dim=2)`).
    _VIEW_PRODUCERS = ("getitem", "reshape", "transpose", "fuse_transpose")
    roots_diff = []
    for t in (query, key, value):
        cur = t
        seen = set()
        while not cur._storage_is_contiguous():
            if id(cur) in seen:
                return None
            seen.add(id(cur))
            if (cur.is_stop_grad()
                    or getattr(cur, "_jittor_gradient_hooks", None)
                    or getattr(cur, "_backward_hooks", None)
                    or getattr(cur, "_retains_grad", False)
                    or getattr(cur, "retains_grad", False)):
                return None
            nxt = cur._view_base_object()
            if not isinstance(nxt, jt.Var):
                if cur._producer_name() not in _VIEW_PRODUCERS:
                    return None
                inputs = cur._inputs()
                if not inputs or not isinstance(inputs[0], jt.Var):
                    return None
                nxt = inputs[0]
            cur = nxt
        if not _output_requires_grad(cur):
            return None
        if (_jittor_dtype_name(cur.dtype) != _jittor_dtype_name(t.dtype)
                or int(cur.placement_backend) != int(t.placement_backend)):
            return None
        if cur.device_id >= 0 and t.device_id >= 0 and cur.device_id != t.device_id:
            return None
        roots_diff.append(cur)
    root = roots_diff[0]
    if roots_diff[1].var_ptr != root.var_ptr or roots_diff[2].var_ptr != root.var_ptr:
        return None
    if int(root.numel()) != b * s * 3 * h * d:
        return None
    root_off = int(root._storage_offset())
    offsets = [int(t._storage_offset()) - root_off for t in (query, key, value)]
    if offsets != [0, h * d, 2 * h * d]:
        return None
    return root.reshape((b, s, 3, h, d))


def _physical(t, preserve_gradient_edge=False):
    """(tensor, seq_major): the [b, s, h, d] source of a [b, h, s, d] transpose
    view, which the kernels read in place, or `t` itself."""
    if not isinstance(t, jt.Var):
        return t, False
    if t._is_pending_contiguous():
        allow_unwrap = not preserve_gradient_edge
        if not allow_unwrap and not getattr(t, "_retains_grad", False):
            from jittor._runtime import step_capture
            allow_unwrap = step_capture.tracing() or step_capture.active()
        if allow_unwrap:
            view = t._input(0)
            while view._producer_name() == "clone":
                view = view._input(0)
            source, seq_major = _physical(view, preserve_gradient_edge=preserve_gradient_edge)
            if seq_major and source is not None and source._storage_is_contiguous():
                return source, True
    axes = getattr(t, "_transpose_view_axes", None)
    if axes is None:
        return t, False
    is_view = tuple(axes()) == (0, 2, 1, 3)
    if not is_view and tuple(t._producer_transpose_axes()) != (0, 2, 1, 3):
        if (not preserve_gradient_edge and len(t.shape) == 4
                and not t._storage_is_contiguous() and not t._storage_offset()):
            b, h, s, d = (int(size) for size in t.shape)
            if min(b, h, s, d) > 0:
                expected = (s * h * d, d, h * d, 1)
                if not any(size > 1 and stride != exp
                           for size, stride, exp in zip(t.shape, t._storage_strides(), expected)):
                    restored = t._storage_permute((0, 2, 1, 3))
                    if restored._storage_is_contiguous():
                        return restored, True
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
    # Specialized 64x64 FP32 FlashAttention-2 forward/backward for 32 <= D <= 64 (D % 4 == 0)
    # outperforms materialized batched scores even during CUDA-graph capture.
    if len(query.shape) == 4 and 32 <= int(query.shape[3]) <= 64 and int(query.shape[3]) % 4 == 0:
        return True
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
    if training and jt.core.backend_deterministic_algorithms_enabled():
        return None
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
    if training and group == 1 and 32 <= int(query.shape[3]) <= 64 and int(query.shape[3]) % 4 == 0:
        packed_qkv = _packed_qkv_root_for_training(query, key, value)
        if packed_qkv is not None:
            call = _Call(scale, bool(is_causal), mask, (True, True, True),
                         dropout_p, 1, packed_qkv=True, packed_qkv_var=packed_qkv)
            out = _FusedAttentionF32.apply(query, key, value, call)
            return out.transpose(0, 2, 1, 3)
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
    kwargs["enable_gqa"] = True
    return _fused_attention_f32(query, key, value, **kwargs)


register_kernel("nn.fused_attention_gqa", "cuda", _fused_attention_f32_gqa, supports=_supports)
