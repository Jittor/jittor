"""cuBLASLt for `nn.Linear`: the bias folded into the GEMM, and the algorithm
chosen by measurement rather than by the first heuristic.

Two separate things, both measured on this machine:

**The bias.** The portable path is a matmul and then a broadcast add, so every
linear layer is two kernels and two operators. Folding the add into the GEMM's
epilogue removes one of each. For a decode step of an 8-layer transformer that
is 32 of the step's operators, and dropping the add entirely (wrong answers,
just to see the ceiling) measured 7.3% of the step.

**The algorithm.** cuBLAS picks by heuristic and its first answer is not always
good. `fc2` of the same model -- [2048,2048] x [2048,512]^T -- measured 509 us
through `cublasGemmEx`, which is exactly what PyTorch's `x @ W.t()` measures
too; but PyTorch's `Linear` goes through cuBLASLt and measures 424.6. Timing
cuBLASLt's own heuristic candidates one by one: the first is 509.4 us and the
sixth is 422.3. So the difference is which kernel gets picked, not arithmetic.
This picks by timing them, once per problem shape, and remembers the winner.

Determinism is kept: the algorithm is chosen once and then fixed, and this
cuBLASLt exposes only deterministic reduction schemes (NONE, INPLACE,
COMPUTE_TYPE, OUTPUT_TYPE -- there is no atomic one to pick by accident), so
the answer does not move from run to run. A split-k candidate can still sum in
a different order than the non-split kernel, which is also true of whatever
cuBLAS's own heuristic picks.

**float16 is the same op, not a second one.** The compute dtype is not a
parameter of this module: it is `dtype_infer(x, weight)`'s answer, the same
inference `CublasMatmulOp` uses, so an autocast scope falls out of it rather
than needing a branch here. That matters beyond style -- deciding it any other
way is how `nn.Linear` came to return float32 out of a float16 graph, one
linear layer at a time. The operands are cast to that dtype exactly as the
portable path casts them, and the accumulate stays float32, which is what
`cublas_gemm_mode` picks for float16.

The one attribute that must *not* follow the operands is the scale type: it
belongs to the compute type, and cuBLASLt answers every fp16 query with
`CUBLAS_STATUS_INVALID_VALUE` if it is handed `CUDA_R_16F` there. That failure
is silent -- the fallback below is correct, so the only symptom is speed -- and
it cost a 2.4x regression before it was traced.

**Training: the weight gradient timed, the bias gradient folded where it is
cheap.** `lt_linear_train_cuda` takes the backward's dW through cuBLASLt with
the algorithm picked by timing, as the
forward route does: ViT-B/16's 72 weight-gradient GEMMs went 28.6 -> 27.5 ms.
The portable backward sums the output gradient over every row for `db`, and
jittor fuses that sum into whatever produced the gradient -- BERT's GELU
backward became a column reduction, 123 us a call where the elementwise kernel
alone is 96. cuBLASLt's BGRADB epilogue answers the same sums, but on this
cuBLASLt as a kernel of its own that reads the gradient again: 5-16 us while
the gradient is still in L2, 270 us for ViT's 148 MB one, against ~60 us for
the sum fused into its producer. So the fold is taken only for a gradient
that fits the L2 cache (`_FOLD_L2_FRACTION`); a larger one keeps the fused
sum.

Captured FP32 training also folds the forward bias into the GEMM, keeping its
backward in the custom Function. Dense addmm weights use their [cin, cout]
layout directly; its weight-gradient epilogue is BGRADA rather than BGRADB.
Neither the weight nor its gradient needs a layout conversion for that path.

Kept out on purpose:

  - **A forward that needs a gradient.** `lt_linear_cuda` has no backward
    source, so a training step takes `lt_linear_train_cuda` or the portable
    way. Silently losing a gradient would be the worst possible outcome of a
    speedup.
  - Anything whose compute dtype is not float16, bfloat16 or float32, or not
    dense, or that leaves a non-contiguous operand; those fall back to the
    portable path.
"""

import functools
import os

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name, var_dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import register_kernel


#: Heuristic candidates to time. Beyond this the returns are gone and the
#: one-off cost is not.
_CANDIDATES = 8

#: Per-problem workspace. cuBLASLt reports what each candidate wants; the
#: fast ones for these shapes asked for 8 MB. It is borrowed from the tensor
#: pool on every call, so asking for more than the winners use only leaves a
#: larger hole in that pool between calls.
_WORKSPACE = 8 << 20

#: `dsize_` as `src/type/nano_string.h` defines it: 2**code is the byte width.
_DSIZE = {"float16": 1, "bfloat16": 1, "float32": 2, "float64": 3}

_HEADER = r"""
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include "cublas_row_product.h"
#include <vector>
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "runtime/float32_precision.h"

namespace jittor {
cublasHandle_t cublas_bind_stream();
}

static cublasLtHandle_t jt_lt_handle() {
    jittor::cuda_assert_primary_context(jittor::current_device());
    static cublasLtHandle_t handle = nullptr;
    if (!handle) cublasLtCreate(&handle);
    return handle;
}

// The workspace of one call, from the executor's temporary pool, as cuDNN's
// are (see `CudnnWorkspace`). It was a function-local static -- and every
// problem shape compiles its own kernel, so that was one 32 MB cudaMalloc per
// shape, held for the life of the process and outside every pool: 512 MB of
// an SD1.5 UNet's device memory, for sixteen shapes.
struct JtLtWorkspace {
    void* ptr = nullptr;
    size_t size = 0, allocation = 0;
    jittor::Allocator* allocator = nullptr;
    explicit JtLtWorkspace(size_t bytes) : size(bytes) {
        if (!bytes) return;
        allocator = jittor::runtime_executor().temp_allocator;
        ptr = allocator->alloc(size, allocation);
    }
    ~JtLtWorkspace() { if (ptr) allocator->free(ptr, size, allocation); }
    JtLtWorkspace(const JtLtWorkspace&) = delete;
    JtLtWorkspace& operator=(const JtLtWorkspace&) = delete;
};

// Templated on the element type: the epilogue bias must be the same type as
// the output matrix, so the float16 route has a half version of this.
template <typename T>
__global__ static void jt_lt_add_bias(T* out, const T* bias,
                                      int total, int cout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = out[i] + bias[i % cout];
}

__device__ __forceinline__ float jt_lt_gelu_tanh(float v) {
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(c));
}

template <typename T>
__global__ static void jt_lt_add_bias_gelu(T* out, const T* bias,
                                           int64_t total, int cout) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        float v = float(out[i]) + float(bias[i % cout]);
        out[i] = T(jt_lt_gelu_tanh(v));
    }
}

template <typename T>
__global__ static void jt_lt_add_bias_relu(T* out, const T* bias,
                                           int64_t total, int cout) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        float v = float(out[i]) + float(bias[i % cout]);
        out[i] = T(v > 0.0f ? v : 0.0f);
    }
}

template <typename T>
__global__ static void jt_lt_act_gelu(T* out, int64_t total) {
    constexpr int V = 16 / (int)sizeof(T);
    if (V > 1 && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
        const int64_t vec_n = total / V;
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int64_t vi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             vi < vec_n; vi += (int64_t)gridDim.x * blockDim.x) {
            uint4 u = out_v[vi];
            T* e = reinterpret_cast<T*>(&u);
            #pragma unroll
            for (int k = 0; k < V; ++k) e[k] = T(jt_lt_gelu_tanh(float(e[k])));
            out_v[vi] = u;
        }
        for (int64_t tail = vec_n * V + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             tail < total; tail += (int64_t)gridDim.x * blockDim.x)
            out[tail] = T(jt_lt_gelu_tanh(float(out[tail])));
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = T(jt_lt_gelu_tanh(float(out[i])));
}

template <typename T>
__global__ static void jt_lt_act_relu(T* out, int64_t total) {
    constexpr int V = 16 / (int)sizeof(T);
    if (V > 1 && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
        const int64_t vec_n = total / V;
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int64_t vi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             vi < vec_n; vi += (int64_t)gridDim.x * blockDim.x) {
            uint4 u = out_v[vi];
            T* e = reinterpret_cast<T*>(&u);
            #pragma unroll
            for (int k = 0; k < V; ++k) {
                float v = float(e[k]);
                e[k] = T(v > 0.0f ? v : 0.0f);
            }
            out_v[vi] = u;
        }
        for (int64_t tail = vec_n * V + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             tail < total; tail += (int64_t)gridDim.x * blockDim.x) {
            float v = float(out[tail]);
            out[tail] = T(v > 0.0f ? v : 0.0f);
        }
        return;
    }
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        float v = float(out[i]);
        out[i] = T(v > 0.0f ? v : 0.0f);
    }
}

template <typename T>
__global__ static void jt_lt_round_bias(
        const float* product, const T* bias, T* out, int64_t total, int cout) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x)
        out[i] = T(product[i] + float(bias[i % cout]));
}

template <typename T>
__global__ static void jt_lt_round_bias_gelu(
        const float* product, const T* bias, T* out, int64_t total, int cout) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        float v = product[i] + float(bias[i % cout]);
        out[i] = T(jt_lt_gelu_tanh(v));
    }
}

template <typename T>
__global__ static void jt_lt_round_bias_relu(
        const float* product, const T* bias, T* out, int64_t total, int cout) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        float v = product[i] + float(bias[i % cout]);
        out[i] = T(v > 0.0f ? v : 0.0f);
    }
}

template <int CIN, bool RELU>
__global__ static void jt_lt_tiny_k_f32(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ bias, float* __restrict__ out,
        int64_t rows, int cout) {
    __shared__ float sw[512 * 8];
    __shared__ float sb[512];
    const int wn = cout * CIN;
    for (int i = threadIdx.x; i < wn; i += blockDim.x) sw[i] = w[i];
    for (int i = threadIdx.x; i < cout; i += blockDim.x) sb[i] = bias[i];
    __syncthreads();
    const int64_t total = rows * cout;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = idx / cout;
        const int c = (int)(idx - r * cout);
        const float* xr = x + r * CIN;
        const float* wc = sw + c * CIN;
        float acc = sb[c];
        #pragma unroll
        for (int k = 0; k < CIN; ++k)
            acc = __fmaf_rn(xr[k], wc[k], acc);
        out[idx] = RELU ? (acc > 0.0f ? acc : 0.0f) : acc;
    }
}

template <int CIN, int COUT4, bool RELU>
__global__ static void jt_lt_tiny_k_vec4_f32(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ bias, float* __restrict__ out,
        int64_t rows) {
    constexpr int COUT = COUT4 * 4;
    __shared__ float sw_t[CIN * COUT];
    __shared__ float sb[COUT];
    const int wn = COUT * CIN;
    for (int i = threadIdx.x; i < wn; i += blockDim.x) {
        int c = i / CIN;
        int k = i - c * CIN;
        sw_t[k * COUT + c] = w[i];
    }
    for (int i = threadIdx.x; i < COUT; i += blockDim.x) sb[i] = bias[i];
    __syncthreads();
    const int64_t total4 = rows * COUT4;
    float4* out4 = reinterpret_cast<float4*>(out);
    const float4* sb4 = reinterpret_cast<const float4*>(sb);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total4; idx += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = idx / COUT4;
        const int c4 = (int)(idx - r * COUT4);
        const float* xr = x + r * CIN;
        float4 acc = sb4[c4];
        #pragma unroll
        for (int k = 0; k < CIN; ++k) {
            const float xv = xr[k];
            const float4 wk = reinterpret_cast<const float4*>(sw_t + k * COUT)[c4];
            acc.x = __fmaf_rn(xv, wk.x, acc.x);
            acc.y = __fmaf_rn(xv, wk.y, acc.y);
            acc.z = __fmaf_rn(xv, wk.z, acc.z);
            acc.w = __fmaf_rn(xv, wk.w, acc.w);
        }
        if (RELU) {
            acc.x = acc.x > 0.0f ? acc.x : 0.0f;
            acc.y = acc.y > 0.0f ? acc.y : 0.0f;
            acc.z = acc.z > 0.0f ? acc.z : 0.0f;
            acc.w = acc.w > 0.0f ? acc.w : 0.0f;
        }
        out4[idx] = acc;
    }
}

template <int CIN, int COUT, bool RELU>
__global__ static void jt_lt_small_f32(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ bias, float* __restrict__ out,
        int64_t rows) {
    constexpr int NT = COUT / 4;
    constexpr int W_TOTAL = COUT * CIN;
    __shared__ float sw[CIN * COUT];
    __shared__ float sb[COUT];
    __shared__ float sx[32 * 20];
    const int tid = threadIdx.x;
    for (int i = tid; i < W_TOTAL; i += blockDim.x) {
        int c = i / CIN;
        int k = i - c * CIN;
        sw[k * COUT + c] = w[i];
    }
    for (int c = tid; c < COUT; c += blockDim.x) sb[c] = bias[c];
    __syncthreads();
    const int tn = tid % NT;
    const int tm = tid / NT;
    const float4 b4 = reinterpret_cast<const float4*>(sb)[tn];
    for (int64_t row_base = (int64_t)blockIdx.x * 32;
         row_base < rows; row_base += (int64_t)gridDim.x * 32) {
        float acc00 = b4.x, acc01 = b4.y, acc02 = b4.z, acc03 = b4.w;
        float acc10 = b4.x, acc11 = b4.y, acc12 = b4.z, acc13 = b4.w;
        float acc20 = b4.x, acc21 = b4.y, acc22 = b4.z, acc23 = b4.w;
        float acc30 = b4.x, acc31 = b4.y, acc32 = b4.z, acc33 = b4.w;
        for (int k0 = 0; k0 < CIN; k0 += 16) {
            const int k_len = (k0 + 16 <= CIN) ? 16 : (CIN - k0);
            const int k_vec = k_len >> 2;
            const int n_loads = 32 * k_vec;
            for (int li = tid; li < n_loads; li += blockDim.x) {
                const int lr = li / k_vec;
                const int lk4 = li - lr * k_vec;
                const int64_t gr = row_base + lr;
                float4 xv = (gr < rows)
                    ? reinterpret_cast<const float4*>(x + gr * CIN + k0)[lk4]
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float* dst = sx + lr * 20 + (lk4 << 2);
                dst[0] = xv.x; dst[1] = xv.y; dst[2] = xv.z; dst[3] = xv.w;
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                if (kk >= k_len) break;
                const float4 w4 = reinterpret_cast<const float4*>(sw + (k0 + kk) * COUT)[tn];
                const float a0 = sx[(tm * 4 + 0) * 20 + kk];
                const float a1 = sx[(tm * 4 + 1) * 20 + kk];
                const float a2 = sx[(tm * 4 + 2) * 20 + kk];
                const float a3 = sx[(tm * 4 + 3) * 20 + kk];
                acc00 = __fmaf_rn(a0, w4.x, acc00);
                acc01 = __fmaf_rn(a0, w4.y, acc01);
                acc02 = __fmaf_rn(a0, w4.z, acc02);
                acc03 = __fmaf_rn(a0, w4.w, acc03);
                acc10 = __fmaf_rn(a1, w4.x, acc10);
                acc11 = __fmaf_rn(a1, w4.y, acc11);
                acc12 = __fmaf_rn(a1, w4.z, acc12);
                acc13 = __fmaf_rn(a1, w4.w, acc13);
                acc20 = __fmaf_rn(a2, w4.x, acc20);
                acc21 = __fmaf_rn(a2, w4.y, acc21);
                acc22 = __fmaf_rn(a2, w4.z, acc22);
                acc23 = __fmaf_rn(a2, w4.w, acc23);
                acc30 = __fmaf_rn(a3, w4.x, acc30);
                acc31 = __fmaf_rn(a3, w4.y, acc31);
                acc32 = __fmaf_rn(a3, w4.z, acc32);
                acc33 = __fmaf_rn(a3, w4.w, acc33);
            }
            __syncthreads();
        }
        float* o_base = out + (row_base + tm * 4) * COUT;
        auto store_row = [&](int m, float v0, float v1, float v2, float v3) {
            if (row_base + tm * 4 + m < rows) {
                float4 o4;
                o4.x = RELU ? (v0 > 0.0f ? v0 : 0.0f) : v0;
                o4.y = RELU ? (v1 > 0.0f ? v1 : 0.0f) : v1;
                o4.z = RELU ? (v2 > 0.0f ? v2 : 0.0f) : v2;
                o4.w = RELU ? (v3 > 0.0f ? v3 : 0.0f) : v3;
                reinterpret_cast<float4*>(o_base + (int64_t)m * COUT)[tn] = o4;
            }
        };
        store_row(0, acc00, acc01, acc02, acc03);
        store_row(1, acc10, acc11, acc12, acc13);
        store_row(2, acc20, acc21, acc22, acc23);
        store_row(3, acc30, acc31, acc32, acc33);
    }
}

template <int COUT, bool RELU>
__global__ static void jt_lt_thin_cout_f32(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ bias, float* __restrict__ out,
        int64_t rows, int cin4) {
    // 16 threads per row (16 rows per 256-thread block): coalesced float4 loads
    // across K, conflict-free SMEM weight cache (<= 16 KB), half-warp shuffle
    // reduction, and coalesced output store across lanes 0..COUT-1.
    __shared__ float4 sw[COUT * 64];
    __shared__ float sb[COUT];
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const int wn4 = COUT * cin4;
    for (int i = threadIdx.x; i < wn4; i += blockDim.x) sw[i] = w4[i];
    if (threadIdx.x < COUT) sb[threadIdx.x] = bias[threadIdx.x];
    __syncthreads();

    const int lane16 = threadIdx.x & 15;
    const int row_in_blk = threadIdx.x >> 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int64_t r_base = (int64_t)blockIdx.x * 16;
         r_base < rows;
         r_base += (int64_t)gridDim.x * 16) {
        const int64_t r = r_base + row_in_blk;
        const bool active = (r < rows);
        float acc[COUT];
        #pragma unroll
        for (int c = 0; c < COUT; ++c) acc[c] = 0.0f;
        if (active) {
            const float4* xr = x4 + r * cin4;
            for (int k = lane16; k < cin4; k += 16) {
                const float4 xv = xr[k];
                #pragma unroll
                for (int c = 0; c < COUT; ++c) {
                    const float4 wv = sw[c * cin4 + k];
                    acc[c] = __fmaf_rn(xv.x, wv.x, acc[c]);
                    acc[c] = __fmaf_rn(xv.y, wv.y, acc[c]);
                    acc[c] = __fmaf_rn(xv.z, wv.z, acc[c]);
                    acc[c] = __fmaf_rn(xv.w, wv.w, acc[c]);
                }
            }
        }
        float my_out = 0.0f;
        #pragma unroll
        for (int c = 0; c < COUT; ++c) {
            float v = acc[c];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane16 == c) my_out = v;
        }
        if (active && lane16 < COUT) {
            my_out += sb[lane16];
            out[r * COUT + lane16] = RELU ? (my_out > 0.0f ? my_out : 0.0f) : my_out;
        }
    }
}

__global__ static void jt_lt_transpose_f32(
        const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (x < cols && y + j < rows)
            tile[threadIdx.y + j][threadIdx.x] = src[(size_t)(y + j) * cols + x];
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (ox < rows && oy + j < cols)
            dst[(size_t)(oy + j) * rows + ox] = tile[threadIdx.x][threadIdx.y + j];
    }
}

struct JtLtChoice {
    bool ready = false;
    bool usable = false;
    bool bias_as_c = false;
    bool transpose_w = false;
    bool post_act = false;
    cublasLtMatmulAlgo_t algo;
    // What the chosen algorithm asks for; most ask for none.
    size_t workspace = 0;
};

struct JtLtCandidate {
    cublasLtMatmulHeuristicResult_t result;
    bool bias_as_c;
    bool transpose_w;
    bool post_act;
};

static void jt_lt_add_candidate(std::vector<JtLtCandidate>& candidates,
        const cublasLtMatmulHeuristicResult_t& result, bool bias_as_c, size_t limit,
        bool transpose_w = false, bool post_act = false) {
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > limit)
        return;
    for (const auto& previous : candidates)
        if (bias_as_c == previous.bias_as_c && transpose_w == previous.transpose_w
                && post_act == previous.post_act
                && !std::memcmp(&result.algo, &previous.result.algo, sizeof(result.algo)))
            return;
    candidates.push_back({result, bias_as_c, transpose_w, post_act});
}

// An uncached shape can run during a device recording. Only time it when
// the stream can execute and synchronize the trials.
static bool jt_lt_can_tune() {
    cudaStreamCaptureStatus capture;
    checkCudaErrors(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    return capture == cudaStreamCaptureStatusNone;
}

struct JtLtTimer {
    cudaEvent_t start = nullptr, stop = nullptr;

    JtLtTimer() {
        checkCudaErrors(cudaEventCreate(&start));
        auto status = cudaEventCreate(&stop);
        if (status != cudaSuccess) {
            cudaEventDestroy(start);
            checkCudaErrors(status);
        }
    }
    JtLtTimer(const JtLtTimer&) = delete;
    JtLtTimer& operator=(const JtLtTimer&) = delete;
    ~JtLtTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void begin() const {
        checkCudaErrors(cudaEventRecord(start, cudaStreamPerThread));
    }
    float elapsed() const {
        checkCudaErrors(cudaEventRecord(stop, cudaStreamPerThread));
        checkCudaErrors(cudaEventSynchronize(stop));
        float ms = 0.0f;
        checkCudaErrors(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

struct JtLtTrial {
    size_t index;
    float screen_ms;
    float replay_ms = std::numeric_limits<float>::infinity();
};

struct JtLtGraph {
    cudaGraphExec_t executable = nullptr;
    ~JtLtGraph() {
        if (executable) cudaGraphExecDestroy(executable);
    }
};

template <typename Launch>
static size_t jt_lt_tune(size_t count, Launch launch) {
    if (!count) return count;
    constexpr size_t max_finalists = 10;
    constexpr size_t default_finalists = 6;
    constexpr int screening_repeats = 2;
    constexpr int fast_screening_repeats = 6;
    constexpr int passes = 2;

    JtLtTimer timer;
    std::vector<JtLtTrial> trials;
    trials.reserve(count);
    bool large_gemm = false;
    // Warm the first usable kernel and stabilize GPU boost/power state for
    // large compute-bound GEMMs so early candidates do not get a cold-clock
    // advantage over later candidates during screening.
    for (size_t index = 0; index < count; ++index) {
        if (launch(index) != CUBLAS_STATUS_SUCCESS) continue;
        if (trials.empty()) {
            timer.begin();
            for (int i = 0; i < screening_repeats; ++i)
                if (launch(index) != CUBLAS_STATUS_SUCCESS) break;
            const float warm_ms = timer.elapsed();
            if (count > default_finalists && warm_ms >= 0.5f) {
                large_gemm = true;
                const int extra = std::min(8, std::max(2, (int)(20.0f / (warm_ms / screening_repeats))));
                for (int i = 0; i < extra; ++i)
                    if (launch(index) != CUBLAS_STATUS_SUCCESS) break;
            }
        }
        timer.begin();
        bool valid = true;
        for (int i = 0; i < screening_repeats; ++i) {
            if (launch(index) != CUBLAS_STATUS_SUCCESS) {
                valid = false;
                break;
            }
        }
        float ms = timer.elapsed();
        float per_call = ms / screening_repeats;
        if (valid && ms > 0.0f && ms < 0.5f) {
            // Re-time fast kernels over more repeats to suppress launch jitter
            // before truncating to finalists.
            timer.begin();
            for (int i = 0; i < fast_screening_repeats; ++i) {
                if (launch(index) != CUBLAS_STATUS_SUCCESS) {
                    valid = false;
                    break;
                }
            }
            const float fine_ms = timer.elapsed();
            if (valid && fine_ms > 0.0f) per_call = fine_ms / fast_screening_repeats;
        }
        if (valid && per_call > 0.0f) trials.push_back({index, per_call});
    }
    if (trials.empty()) return count;
    if (trials.size() == 1) return trials.front().index;

    const size_t finalists = large_gemm ? max_finalists : default_finalists;
    const size_t keep = std::min(finalists, trials.size());
    std::partial_sort(trials.begin(), trials.begin() + keep, trials.end(),
        [](const JtLtTrial& a, const JtLtTrial& b) {
            return a.screen_ms < b.screen_ms
                || (a.screen_ms == b.screen_ms && a.index < b.index);
        });

    // Use fewer graph replays for large (>=0.5 ms) GEMMs so tuning stays brief
    // and does not thermally throttle boost clocks before steady-state calls.
    const int replay_repeats = (trials[0].screen_ms >= 0.5f) ? 5 : 10;

    // Time a batch of identical launches in each graph. This measures kernel
    // time even when a small GEMM runs faster than the host can enqueue it.
    JtLtGraph graphs[max_finalists];
    for (size_t i = 0; i < keep; ++i) {
        const auto& trial = trials[i];
        checkCudaErrors(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        bool valid = true;
        for (int r = 0; r < replay_repeats; ++r) {
            if (launch(trial.index) != CUBLAS_STATUS_SUCCESS) {
                valid = false;
                break;
            }
        }
        cudaGraph_t graph = nullptr;
        auto status = cudaStreamEndCapture(cudaStreamPerThread, &graph);
        if (status == cudaErrorStreamCaptureInvalidated) {
            cudaGetLastError();
            continue;
        }
        checkCudaErrors(status);
        if (valid && graph)
            status = cudaGraphInstantiate(&graphs[i].executable, graph, nullptr, nullptr, 0);
        if (graph) checkCudaErrors(cudaGraphDestroy(graph));
        checkCudaErrors(status);
    }

    // Try each finalist at different positions in the sweep. The minimum
    // discards slow samples from transient scheduling or clock changes.
    for (int pass = 0; pass < passes; ++pass) {
        for (size_t i = 0; i < keep; ++i) {
            const size_t index = (i + pass) % keep;
            auto executable = graphs[index].executable;
            if (!executable) continue;
            auto& trial = trials[index];
            checkCudaErrors(cudaGraphLaunch(executable, cudaStreamPerThread));
            timer.begin();
            checkCudaErrors(cudaGraphLaunch(executable, cudaStreamPerThread));
            float ms = timer.elapsed();
            if (ms > 0.0f) trial.replay_ms = std::min(trial.replay_ms, ms);
        }
    }
    const auto winner = std::min_element(trials.begin(), trials.begin() + keep,
        [](const JtLtTrial& a, const JtLtTrial& b) { return a.replay_ms < b.replay_ms; });
    return winner->index;
}

static bool jt_lt_is_fast_stage(uint32_t st, bool allow_3stage = false, bool allow_small_rank = false) {
    // Keep only >=4-stage software-pipelined schedules for small/memory-bound
    // GEMMs so DRAM-cold multi-layer LLMs do not pick shallow 3-stage kernels
    // (e.g. 64x3) that look fast only while L2-resident during autotuning.
    // Large compute-bound GEMMs (rows >= 1024, min(cin, cout) >= 1024) benefit
    // from high-throughput 64x3 / 32x3 Tensor Core schedules.
    switch (st) {
        case CUBLASLT_MATMUL_STAGES_32x4:
        case CUBLASLT_MATMUL_STAGES_32x5:
        case CUBLASLT_MATMUL_STAGES_32x6:
        case CUBLASLT_MATMUL_STAGES_64x4:
        case CUBLASLT_MATMUL_STAGES_64x5:
            return true;
        case CUBLASLT_MATMUL_STAGES_32x3:
        case CUBLASLT_MATMUL_STAGES_64x3:
            return allow_3stage;
        case CUBLASLT_MATMUL_STAGES_32x1:
        case CUBLASLT_MATMUL_STAGES_32x10:
            return allow_small_rank;
        default:
            return false;
    }
}

// The heuristic shortlist can miss faster Tensor Core tiles, pipeline stages,
// or fixed-stage SASS algorithms (which report zero STAGES_IDS bytes). Probe
// the core Tensor Core tiles and high-throughput pipeline stages for BF16/FP16
// while keeping FP32 partials and a compact candidate budget.
static void jt_lt_check_algo_plans(cublasLtHandle_t lt, cublasLtMatmulDesc_t op,
        cudaDataType_t dtype, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
        cublasLtMatrixLayout_t d, std::vector<JtLtCandidate>& candidates,
        size_t workspace, uint32_t max_splits, bool allow_3stage = false,
        bool allow_small_rank = false) {
    int ids[64], count = 0;
    if (cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
            dtype, dtype, dtype, dtype, 64, ids, &count) != CUBLAS_STATUS_SUCCESS)
        return;
    static constexpr uint32_t kTiles[] = {
        CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_TILE_128x128,
        CUBLASLT_MATMUL_TILE_64x128, CUBLASLT_MATMUL_TILE_64x64,
        CUBLASLT_MATMUL_TILE_256x64, CUBLASLT_MATMUL_TILE_64x256,
        CUBLASLT_MATMUL_TILE_256x128, CUBLASLT_MATMUL_TILE_128x256,
    };
    static constexpr uint32_t kSmallTiles[] = {
        CUBLASLT_MATMUL_TILE_32x32, CUBLASLT_MATMUL_TILE_32x64,
        CUBLASLT_MATMUL_TILE_64x32, CUBLASLT_MATMUL_TILE_64x64,
        CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_TILE_64x128,
    };
    const uint32_t* probe_tiles = allow_small_rank ? kSmallTiles : kTiles;
    const size_t n_probe_tiles = allow_small_rank ? 6 : (allow_3stage ? 8 : 4);
    static constexpr uint32_t kSplits[] = {2, 4, 8};
    for (int i = 0; i < count; ++i) {
        cublasLtMatmulAlgo_t base_algo;
        if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                dtype, dtype, dtype, dtype, ids[i], &base_algo) != CUBLAS_STATUS_SUCCESS)
            continue;
        uint32_t cap_tiles[64], stages[64];
        size_t tiles_bytes = 0, stages_bytes = 0;
        if (cublasLtMatmulAlgoCapGetAttribute(&base_algo, CUBLASLT_ALGO_CAP_TILE_IDS,
                cap_tiles, sizeof(cap_tiles), &tiles_bytes) != CUBLAS_STATUS_SUCCESS
                || tiles_bytes < sizeof(cap_tiles[0]))
            continue;
        const size_t n_cap_tiles = tiles_bytes / sizeof(cap_tiles[0]);
        const bool has_stages = (cublasLtMatmulAlgoCapGetAttribute(&base_algo,
                CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &stages_bytes)
                == CUBLAS_STATUS_SUCCESS) && (stages_bytes >= sizeof(stages[0]));
        const size_t n_stages = has_stages ? (stages_bytes / sizeof(stages[0])) : 1;
        uint32_t swizzle_cap = 0;
        size_t swizzle_bytes = 0;
        const bool can_swizzle = (cublasLtMatmulAlgoCapGetAttribute(&base_algo,
                CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swizzle_cap,
                sizeof(swizzle_cap), &swizzle_bytes) == CUBLAS_STATUS_SUCCESS) && (swizzle_cap != 0);
        for (size_t kti = 0; kti < n_probe_tiles; ++kti) {
            const uint32_t tile = probe_tiles[kti];
            bool tile_supported = false;
            for (size_t ti = 0; ti < n_cap_tiles; ++ti) {
                if (cap_tiles[ti] == tile) { tile_supported = true; break; }
            }
            if (!tile_supported) continue;
            cublasLtMatmulAlgo_t tile_algo = base_algo;
            if (cublasLtMatmulAlgoConfigSetAttribute(&tile_algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                    &tile, sizeof(tile)) != CUBLAS_STATUS_SUCCESS)
                continue;
            const bool swizzle_staged = allow_3stage
                && (tile == CUBLASLT_MATMUL_TILE_128x64 || tile == CUBLASLT_MATMUL_TILE_128x128);
            const uint32_t max_sw = (can_swizzle && (!has_stages || swizzle_staged)) ? 1u : 0u;
            for (uint32_t sw = 0; sw <= max_sw; ++sw) {
                cublasLtMatmulAlgo_t sw_algo = tile_algo;
                if (can_swizzle) {
                    cublasLtMatmulAlgoConfigSetAttribute(&sw_algo,
                        CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
                }
                for (size_t stage = 0; stage < n_stages; ++stage) {
                    if (has_stages && !jt_lt_is_fast_stage(stages[stage], allow_3stage, allow_small_rank)) continue;
                    cublasLtMatmulAlgo_t algo = sw_algo;
                    if (has_stages && cublasLtMatmulAlgoConfigSetAttribute(&algo,
                            CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages[stage],
                            sizeof(stages[stage])) != CUBLAS_STATUS_SUCCESS)
                        continue;
                    const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
                    const int sk_one = 1;
                    cublasLtMatmulAlgoConfigSetAttribute(&algo,
                        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_none, sizeof(red_none));
                    cublasLtMatmulAlgoConfigSetAttribute(&algo,
                        CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk_one, sizeof(sk_one));
                    cublasLtMatmulHeuristicResult_t result;
                    if (cublasLtMatmulAlgoCheck(lt, op, a, b, d, d, &algo, &result)
                            == CUBLAS_STATUS_SUCCESS) {
                        jt_lt_add_candidate(candidates, result, false, workspace);
                    }
                    if (max_splits < 2) continue;
                    cublasLtMatmulAlgo_t split_algo = algo;
                    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                    if (cublasLtMatmulAlgoConfigSetAttribute(&split_algo,
                            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof(reduction))
                            != CUBLAS_STATUS_SUCCESS)
                        continue;
                    for (uint32_t chunks : kSplits) {
                        if (chunks > max_splits) break;
                        const int sk = (int)chunks;
                        if (cublasLtMatmulAlgoConfigSetAttribute(&split_algo,
                                CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk))
                                == CUBLAS_STATUS_SUCCESS
                                && cublasLtMatmulAlgoCheck(lt, op, a, b, d, d, &split_algo, &result)
                                   == CUBLAS_STATUS_SUCCESS) {
                            jt_lt_add_candidate(candidates, result, false, workspace);
                        }
                    }
                }
            }
        }
    }
}
"""

_WGRAD_HEADER = _HEADER + r"""
#include <cuda_bf16.h>
// The bias gradient when cuBLASLt offers no algorithm: g's column sums.
template <typename T>
__global__ static void jt_lt_column_sum(const T* g, T* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.f;
    for (int r = 0; r < rows; r++) s += (float)g[(size_t)r * cols + c];
    out[c] = (T)s;
}
__global__ static void jt_lt_set_ptr2(void** buf, const void* a0, const void* a1,
                                      const void* b0, const void* b1,
                                      void* c0, void* c1) {
    buf[0] = const_cast<void*>(a0);
    buf[1] = const_cast<void*>(a1);
    buf[2] = const_cast<void*>(b0);
    buf[3] = const_cast<void*>(b1);
    buf[4] = c0;
    buf[5] = c1;
}
"""

# `_HEADER` already declares `jittor::cublas_bind_stream()`; keep
# `_BIASLESS_HEADER` as an alias of `_WGRAD_HEADER` for callers importing it.
_BIASLESS_HEADER = _WGRAD_HEADER

#: cuBLASLt's name and the kernel's for each element type the training route
#: serves. bfloat16 is here though the forward route leaves it out: BGRADB
#: takes it with the same float32 accumulate.
_LT_TYPES = {"float32": ("CUDA_R_32F", "float"), "float16": ("CUDA_R_16F", "half"),
             "bfloat16": ("CUDA_R_16BF", "__nv_bfloat16")}


def compute_dtype_name(x, weight):
    """`dtype_infer(x, weight)` -- jittor's own answer, from Python.

    Mirrors `float_dtype` in `src/type/nano_string.h`, which is the rule
    `dtype_infer` applies to two non-scalar floating operands: an explicit
    `prefer32` wins, then `prefer16`, and only with neither set does the
    operands' own width decide. Reimplemented rather than reached for because
    the binding exposes `binary_dtype_infer` but not `dtype_infer`.

    Both operands here are always tensors, never scalars, so the `has_scalar`
    branch of `float_dtype` is not reachable and is not reproduced.
    """
    amp = jt.flags.amp_reg
    if amp & jt.amp_flags.prefer32:
        return "float32"
    if amp & jt.amp_flags.prefer_bfloat16:
        return "bfloat16"
    if amp & jt.amp_flags.prefer16:
        return _bfloat16_or(x, weight, "float16")
    dsize = max(_DSIZE[_jittor_dtype_name(x.dtype)],
                _DSIZE[_jittor_dtype_name(weight.dtype)])
    if dsize == 3:
        return "float64"
    if dsize == 2:
        return "float32"
    return _bfloat16_or(x, weight, "float16")


def _bfloat16_or(x, weight, fallback):
    if ("bfloat16" in (_jittor_dtype_name(x.dtype), _jittor_dtype_name(weight.dtype))):
        return "bfloat16"
    return fallback


def _supports_bias_accumulator(x, weight, bias):
    return (bias is not None and compute_dtype_name(x, weight) == "bfloat16"
            and (_jittor_dtype_name(bias.dtype) == "bfloat16" or jt.flags.amp_reg)
            and get_library_ops("cublas") is not None)


# The benefit scales with the eliminated FP32 output. On shorter batches
# a tape can cost more than the add, and retained AMP operands can dominate
# the training peak. Keep narrow and deep contractions on native matmul.
_BF16_BIAS_MIN_INPUT = 1 << 21


@functools.lru_cache(maxsize=128)
def _bf16_bias_kernel(cin, cout):
    # All row counts use the same zero-workspace policy. Runtime rows still
    # key the bounded per-device plan cache inside the compiled handle.
    # Use the untuned regime to omit broadcast, split-K and wide probes.
    regime = _cublaslt_regime(0, cin, cout, "bfloat16")
    source = _compiled_cublaslt(regime, cin, cout, "bfloat16", bf16_training=True)
    return jt.compile_code(cuda_header=_HEADER, cuda_src=source)


def _bf16_product_grad(other, transpose, check_version):
    # Save the original graph edge for higher derivatives. The other operand
    # is deliberately not an input to this Tapes node, so the native saved
    # storage checks cannot see it (even when it is trainable).
    if check_version:
        other._resolve_dynamic_layout_if_needed()
    saved = other._alias()
    version = saved._saved_storage_version() if check_version else None

    def backward(grad):
        if grad is None:
            return (None,)
        if version is not None and saved._saved_storage_version() != version:
            raise RuntimeError("one of the variables needed for gradient computation "
                               "has been modified by an inplace operation")
        # cuBLAS flattens leading axes implicitly for both products.
        mm = get_library_ops("cublas").cublas_matmul
        return (mm(grad.cast("bfloat16"), saved, transpose, False),)

    return backward


def _bf16_bias_grad(grad):
    if grad is None:
        return (None,)
    # Reduce at the FP32 add boundary before rounding back to the bias dtype.
    return (grad.float32().sum(tuple(range(grad.ndim - 1))).cast("bfloat16"),)


def _bf16_bias_training(x, weight, bias, cin, cout):
    # Give each derivative its own node on the same zero-copy output tape.
    # A grouped callback cannot tell which inputs jt.grad actually requested.
    dx, dw, db = x.requires_grad, weight.requires_grad, bias.requires_grad
    inputs = [x.tape() if dx else x, weight.tape() if dw else weight,
              bias.tape() if db else bias]
    kernel = _bf16_bias_kernel(cin, cout)
    result = kernel(x.shape[:-1] + (cout,), "bfloat16", inputs).tape()
    # The compiled kernel selects the result frontend across all three
    # operands. Bit 1 is preserve_requires_grad_on_assignment (Op::init).
    policy = getattr(type(result), "_frontend_autograd_policy", None)
    check_version = (jt.autograd.get_policy().preserve_requires_grad_on_assignment
                     if policy is None else bool(policy & 2))
    # The first registration releases the output tape's pending guard.
    # Create all saved aliases before it so auto-flush cannot split the wiring.
    grad_x = _bf16_product_grad(weight, False, check_version) if dx else None
    grad_w = _bf16_product_grad(x, True, check_version) if dw else None
    if dx:
        jt.tape_together([inputs[0]], [result], grad_x)
    if dw:
        jt.tape_together([inputs[1]], [result], grad_w)
    if db:
        jt.tape_together([inputs[2]], [result], _bf16_bias_grad)
    return result


def _linear_bias_accumulator_body(x, weight, bias):
    if var_dtype_name(x) != "bfloat16":
        x = x.bfloat16()
    if var_dtype_name(weight) != "bfloat16":
        weight = weight.bfloat16()
    if var_dtype_name(bias) != "bfloat16":
        bias = bias.bfloat16()
    # The frontend already checked the contraction and bias dimensions.
    # Leave views with unsupported layouts to the ordinary accumulator.
    # Require at least twice as many outputs as elements of either operand.
    # This keeps the saved BF16 casts small relative to the eliminated FP32
    # product, including when casting the gradients back to FP32 under AMP.
    size = x.numel()
    if size >= _BF16_BIAS_MIN_INPUT and x.ndim >= 2:
        cout, cin = weight.shape
        rows = size // cin if cin else 0
        if (_MIN_ROWS <= rows < (1 << 31) and cout < (1 << 31)
                and 128 <= cin and 2 * cin <= min(rows, cout)
                and (cin | cout) & 7 == 0
                and _CUDA_BUILD and jt.flags.use_cuda
                and not jt.core.backend_deterministic_algorithms_enabled()
                and _on_the_device(x, weight, bias) and _output_requires_grad(x, weight, bias)
                and all(v._storage_is_contiguous() and not (v._storage_offset() & 7)
                        for v in (x, weight, bias))):
            return _bf16_bias_training(x, weight, bias, cin, cout)
    # Native cuBLAS preserves the leading dimensions of any rank >= 2.
    # Only a vector needs an explicit matrix view and an output reshape.
    matrix = x if x._storage_is_contiguous() else x.contiguous()
    vector = x.ndim == 1
    if vector:
        matrix = matrix.reshape((1, x.shape[0]))
    w_contig = weight if weight._storage_is_contiguous() else weight.contiguous()
    product = get_library_ops("cublas").cublas_matmul(matrix, w_contig, False, True, True)
    if vector:
        product = product.reshape((weight.shape[0],))
    return (product + bias.float32()).bfloat16()


def _linear_bias_accumulator(x, weight, bias):
    # Preserve BF16 operands and the native GEMM's differentiable backward;
    # only the output accumulator is FP32 until the bias has been added.
    if jt.flags.amp_reg:
        with jt.flag_scope(amp_reg=0):
            return _linear_bias_accumulator_body(x, weight, bias)
    return _linear_bias_accumulator_body(x, weight, bias)


register_kernel("linear_bias_accumulator", "cuda", _linear_bias_accumulator,
                dtypes={"float16", "bfloat16", "float32", "float64"},
                supports=_supports_bias_accumulator)


#: cuBLASLt is CUDA's own. `use_cuda` is also set on ACL and ROCm builds, whose
#: accelerator cannot compile this source: there `nn.Linear` raised (or, with
#: fallbacks allowed, ran the code op on the host).
_CUDA_BUILD = bool(getattr(jt.compiler, "is_cuda", False))


def _on_the_device(*values):
    """Whether every operand is placed on the CUDA device.

    `jt.flags.use_cuda` says where a *new* tensor would go, not where these
    live. The Torch frontend keeps a `torch.tensor(...)` on the host -- with an
    explicit placement of its own -- until the caller moves it, while the flag
    the shim sets for the process says CUDA. This op carries no `cpu_src`, so
    built for such an operand it failed in codegen ("code requires source for
    the selected backend") instead of declining: ConvNeXt's channel-last
    linears, under `test_torch_hf_models`.

    The placement is read the way `ops/concatenation.py` reads it: 1 is
    `BackendId::Cuda` and -1 means "no explicit placement", where the ambient
    one -- CUDA, since `use_cuda` is on -- decides. Reading it costs 0.04 us an
    operand; asking `dispatch_context` instead materialized a tuple and three
    backend names, 3 us a layer.
    """
    for value in values:
        placement = int(value.placement_backend)
        if placement >= 0 and placement != 1:
            return False
    return True


def _supports(x, weight, bias, *args, **kwargs):
    # Only cuda_src is provided, so this op is CUDA-only; under use_cuda=0 the
    # portable path is the only correct one.
    if not jt.flags.use_cuda or not _CUDA_BUILD:
        return False
    if jt.core.backend_deterministic_algorithms_enabled():
        return False
    # Forward only: this op has no backward source, so anything that needs a
    # gradient has to go the portable way. Silently losing the gradient would
    # be the worst possible outcome of a speedup.
    if _output_requires_grad(x, weight, bias):
        return False
    if not isinstance(x, jt.Var) or not isinstance(weight, jt.Var):
        return False
    if not isinstance(bias, jt.Var):
        return False
    if not _on_the_device(x, weight, bias):
        return False
    for v in (x, weight, bias):
        if _jittor_dtype_name(v.dtype) not in ("float16", "float32", "bfloat16"):
            return False
        if not v._storage_is_contiguous():
            return False
    # float64 would need its own accumulate rule; the portable path has it.
    # bfloat16 shares the float32 accumulator with half (CUBLAS_COMPUTE_32F),
    # which is exactly the one-rounding order `linear_bias_accumulator` exists
    # to preserve for a bias added after a bf16 product.
    if compute_dtype_name(x, weight) not in ("float16", "float32", "bfloat16"):
        return False
    if len(weight.shape) != 2 or len(bias.shape) != 1:
        return False
    if len(x.shape) < 2 or int(x.shape[-1]) != int(weight.shape[1]):
        return False
    if int(bias.shape[0]) != int(weight.shape[0]):
        return False
    rows = 1
    for d in x.shape[:-1]:
        rows *= int(d)
    # A tiny problem is all overhead: the autotune costs more than it can ever
    # return, and cuBLAS's heuristic is fine at that size.
    return rows * int(weight.shape[0]) * int(weight.shape[1]) >= (1 << 18)


def _cublaslt_regime(rows, cin, cout, dtype, capture=False, act=""):
    product = rows * cin * cout
    tuned_half = bool(capture and dtype == "float16" and rows >= 16
                      and min(cin, cout) >= 128 and product >= (1 << 23))
    tune_large = bool(dtype == "bfloat16" and rows >= 16 and min(cin, cout) >= 128
                      and product >= (1 << 27))
    fp32_tune = bool(dtype == "float32" and rows >= 128 and min(cin, cout) >= 8
                     and product >= (1 << 22))
    large_fp32 = bool(dtype == "float32" and min(rows, cin, cout) >= 128
                      and product >= (1 << 31))
    wt_bytes = ((cin * cout * 4) + 255) & ~255
    fp32_nn = bool(dtype == "float32" and act in ("", "relu") and rows >= 512
                   and min(cin, cout) >= 16 and product >= (1 << 22)
                   and wt_bytes <= (32 << 20))
    split_deep_dot = bool((tune_large or tuned_half) and cin >= max(rows, cout)
                          and rows * cout <= (1 << 22))
    split_max_chunks = (4 if (split_deep_dot and rows * cout <= (1 << 21))
                        else (2 if split_deep_dot else 0))
    compute_bound_large = bool((tune_large or tuned_half) and rows >= 1024
                               and min(cin, cout) >= 1024)
    probe_wide_flag = bool(dtype == "bfloat16"
                           and (split_deep_dot or (tune_large and rows < 128)))
    return (tuned_half, tune_large, fp32_tune, large_fp32, fp32_nn,
            split_deep_dot, split_max_chunks, compute_bound_large, probe_wide_flag)


def _special_regime(rows, cin, cout, dtype, act=""):
    if not act and cout >= 64 and cin >= 64:
        if 1 <= rows <= 4 and dtype == "float32" and (cin % 4) == 0:
            return "gemv_f32"
        if dtype in ("float16", "bfloat16") and (cin % 8) == 0:
            if 1 <= rows <= 16:
                return "gemv_16f"
            if 17 <= rows <= 32 and cin <= 4096 and cout >= 2048:
                return "gemv_16f_m32"
    if (dtype == "float32" and act in ("", "relu")
            and 1 <= cin <= 8 and 16 <= cout <= 512 and rows >= 1024):
        return "tiny_k_vec4" if (cout % 4) == 0 else "tiny_k"
    if (dtype == "float32" and act in ("", "relu")
            and 1 <= cout <= 16 and 16 <= cin <= 256 and (cin % 4) == 0
            and rows >= 1024):
        return "thin_cout"
    if (dtype == "float32" and act in ("", "relu")
            and 16 <= cin <= 128 and 16 <= cout <= 128
            and (cin % 4) == 0 and (cout % 4) == 0 and cin * cout <= 8192
            and rows >= 512 and rows * cin * cout <= (1 << 28)):
        return "small"
    return ""


@functools.lru_cache(maxsize=256)
def _compiled_source(special, lt_regime, cin, cout, dtype, act=""):
    body = _compiled_cublaslt(lt_regime, cin, cout, dtype, act=act)
    # Precompiled vectorized warp-reduction GEMV+bias for small-batch decode
    # (rows = 1..4). Bypasses cuBLASLt GEMM tiles (34-168 GB/s at M=1) and
    # achieves ~850 GB/s with exact FP32 accumulation and CUDA graph support.
    if special == "gemv_f32":
        return f"""
    if (((reinterpret_cast<uintptr_t>(in0_p) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(in1_p) & 15u) == 0)) {{
        const int nrows = in0->num / {cin};
        if (nrows >= 1 && nrows <= 4) {{
            jittor::cuda_fast_gemv_f32(
                reinterpret_cast<const float*>(in0_p),
                reinterpret_cast<const float*>(in1_p),
                reinterpret_cast<const float*>(in2_p),
                reinterpret_cast<float*>(out0_p),
                nrows, {cout}, {cin}, (void*)cudaStreamPerThread);
            return;
        }}
    }}
    """ + body
    if special == "gemv_16f":
        is_bf16 = 1 if dtype == "bfloat16" else 0
        return f"""
    if (((reinterpret_cast<uintptr_t>(in0_p) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(in1_p) & 15u) == 0)) {{
        const int nrows = in0->num / {cin};
        if (nrows >= 1 && nrows <= 16) {{
            jittor::cuda_fast_gemv_16f_bias(
                in0_p, in1_p, in2_p, out0_p,
                nrows, {cout}, {cin}, {is_bf16}, 0, (void*)cudaStreamPerThread);
            return;
        }}
    }}
    """ + body
    if special == "gemv_16f_m32":
        is_bf16 = 1 if dtype == "bfloat16" else 0
        return f"""
    if (((reinterpret_cast<uintptr_t>(in0_p) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(in1_p) & 15u) == 0)) {{
        const int nrows = in0->num / {cin};
        if (nrows >= 1 && nrows <= 32) {{
            bool _jt_ok = (nrows <= 16);
            if (!_jt_ok) {{
                static int _jt_sm_maj[64] = {{}};
                int _jt_dev = 0;
                if (cudaGetDevice(&_jt_dev) == cudaSuccess && _jt_dev >= 0 && _jt_dev < 64) {{
                    int _jt_maj = _jt_sm_maj[_jt_dev];
                    if (_jt_maj == 0) {{
                        int _attr = 0;
                        if (cudaDeviceGetAttribute(&_attr, cudaDevAttrComputeCapabilityMajor, _jt_dev) == cudaSuccess) {{
                            _jt_maj = _attr > 0 ? _attr : -1;
                            _jt_sm_maj[_jt_dev] = _jt_maj;
                        }} else {{
                            cudaGetLastError();
                        }}
                    }}
                    _jt_ok = (_jt_maj >= 8);
                }}
            }}
            if (_jt_ok) {{
                jittor::cuda_fast_gemv_16f_bias(
                    in0_p, in1_p, in2_p, out0_p,
                    nrows, {cout}, {cin}, {is_bf16}, 0, (void*)cudaStreamPerThread);
                return;
            }}
        }}
    }}
    """ + body
    relu_flag = "true" if act == "relu" else "false"
    if special == "tiny_k_vec4":
        cout4 = cout // 4
        return f"""
    if (jittor::float32_matmul_tier() == jittor::F32_HIGHEST
        && ((reinterpret_cast<uintptr_t>(out0_p) & 15u) == 0)) {{
        const int nrows = in0->num / {cin};
        int64_t total4 = (int64_t)nrows * {cout4};
        int blocks = (int)std::min<int64_t>((total4 + 255) / 256, 65535);
        jt_lt_tiny_k_vec4_f32<{cin}, {cout4}, {relu_flag}><<<blocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float*>(in0_p),
            reinterpret_cast<const float*>(in1_p),
            reinterpret_cast<const float*>(in2_p),
            reinterpret_cast<float*>(out0_p),
            nrows);
        return;
    }}
    """ + body
    if special == "tiny_k":
        return f"""
    if (jittor::float32_matmul_tier() == jittor::F32_HIGHEST) {{
        const int nrows = in0->num / {cin};
        int64_t total = (int64_t)nrows * {cout};
        int blocks = (int)std::min<int64_t>((total + 255) / 256, 65535);
        jt_lt_tiny_k_f32<{cin}, {relu_flag}><<<blocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float*>(in0_p),
            reinterpret_cast<const float*>(in1_p),
            reinterpret_cast<const float*>(in2_p),
            reinterpret_cast<float*>(out0_p),
            nrows, {cout});
        return;
    }}
    """ + body
    if special == "thin_cout":
        cin4 = cin // 4
        return f"""
    if (((reinterpret_cast<uintptr_t>(in0_p) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(in1_p) & 15u) == 0)) {{
        const int nrows = in0->num / {cin};
        int blocks = (int)std::min<int64_t>(((int64_t)nrows + 15) / 16, 65535);
        jt_lt_thin_cout_f32<{cout}, {relu_flag}><<<blocks, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float*>(in0_p),
            reinterpret_cast<const float*>(in1_p),
            reinterpret_cast<const float*>(in2_p),
            reinterpret_cast<float*>(out0_p),
            nrows, {cin4});
        return;
    }}
    """ + body
    if special == "small":
        threads = 8 * (cout // 4)
        return f"""
    if (jittor::float32_matmul_tier() == jittor::F32_HIGHEST
        && ((reinterpret_cast<uintptr_t>(in0_p) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(out0_p) & 15u) == 0)) {{
        const int nrows = in0->num / {cin};
        int blocks = (int)std::min<int64_t>(((int64_t)nrows + 31) / 32, 65535);
        jt_lt_small_f32<{cin}, {cout}, {relu_flag}><<<blocks, {threads}, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float*>(in0_p),
            reinterpret_cast<const float*>(in1_p),
            reinterpret_cast<const float*>(in2_p),
            reinterpret_cast<float*>(out0_p),
            nrows);
        return;
    }}
    """ + body
    return body


def _source(rows, cin, cout, dtype, capture=False, act=""):
    return _compiled_source(
        _special_regime(rows, cin, cout, dtype, act=act),
        _cublaslt_regime(rows, cin, cout, dtype, capture=capture, act=act),
        cin, cout, dtype, act=act,
    )


def _source_cublaslt(rows, cin, cout, dtype, capture=False, act=""):
    return _compiled_cublaslt(
        _cublaslt_regime(rows, cin, cout, dtype, capture=capture, act=act),
        cin, cout, dtype, act=act,
    )


@functools.lru_cache(maxsize=256)
def _compiled_cublaslt(lt_regime, cin, cout, dtype, act="", *, bf16_training=False):
    (tuned_half, tune_large, fp32_tune, large_fp32, fp32_nn,
     split_deep_dot, split_max_chunks, compute_bound_large, probe_wide_flag) = lt_regime
    # The one place the element type enters the kernel. The accumulate is
    # float32 for both -- `cublas_gemm_mode`'s choice for float16 -- so alpha
    # and beta stay floats either way.
    ct, kt = _LT_TYPES[dtype]
    wt_bytes = ((cin * cout * 4) + 255) & ~255
    use_broadcast = bool(tune_large or tuned_half or fp32_tune)
    shortlist = 24 if (tune_large or tuned_half or fp32_tune) else _CANDIDATES
    workspace = (32 << 20) if (tuned_half or tune_large or split_deep_dot) else _WORKSPACE
    if fp32_nn:
        workspace = max(workspace, wt_bytes + (8 << 20))
    if bf16_training:
        workspace = 0
        shortlist = 24
    workspace_tiers = """
        if (wsize > (8 << 20)) add_candidates(op, la, lc, 8 << 20, false, false);
        add_candidates(op, la, lc, 1 << 20, false, false);
        add_candidates(op, la, lc, 0, false, false);
        if (bias_layout && broadcast_op) {
            add_candidates(broadcast_op, la, bias_layout, wsize, true, false);
            if (wsize > (8 << 20)) add_candidates(broadcast_op, la, bias_layout, 8 << 20, true, false);
        }
""" if use_broadcast else ("""
        if (wsize > (8 << 20)) add_candidates(op, la, lc, 8 << 20, false, false);
        add_candidates(op, la, lc, 1 << 20, false, false);
        add_candidates(op, la, lc, 0, false, false);
""" if large_fp32 else "")
    restore_mask = ("CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE"
                    if dtype == "bfloat16" else "CUBLASLT_REDUCTION_SCHEME_MASK")
    unsplit_query = f"""
        if (rows > 1) {{
            const uint32_t unsplit = CUBLASLT_REDUCTION_SCHEME_NONE;
            if (cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &unsplit,
                    sizeof(unsplit)) == CUBLAS_STATUS_SUCCESS) {{
                add_candidates(op, la, lc, wsize, false, false);
                if ({int(use_broadcast)} && bias_layout && broadcast_op)
                    add_candidates(broadcast_op, la, bias_layout, wsize, true, false);
            }}
            const uint32_t restore = {restore_mask};
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &restore,
                sizeof(restore));
        }}
""" if (dtype == "bfloat16" or tuned_half) and not bf16_training else ""
    nn_candidates = f"""
        if (tier == jittor::F32_HIGHEST && la_nn && wsize > {wt_bytes}ULL) {{
            size_t nn_ws = wsize - {wt_bytes}ULL;
            if (op_nn) add_candidates(op_nn, la_nn, lc, nn_ws, false, true);
            if (bias_layout && broadcast_op_nn)
                add_candidates(broadcast_op_nn, la_nn, bias_layout, nn_ws, true, true);
        }}
""" if fp32_nn else ""
    # cuBLASLt's GELU epilogue uses a fast low-precision approximation (~5e-6 /
    # ~700 ULP error in float32 vs IEEE tanhf). Keep it for 16-bit dtypes where
    # it is far below 1 ULP, and run exact tanhf post-activation for float32.
    force_post_act = (dtype == "float32" and act == "gelu_tanh")
    nn_post_act = f"""
            if (status == CUBLAS_STATUS_SUCCESS) {{
                const int64_t act_total = (int64_t)rows * cout;
                constexpr int64_t act_v = 16 / (int64_t)sizeof({kt});
                int act_blocks = (int)std::min<int64_t>(
                    std::max<int64_t>(1, ((act_total + act_v - 1) / act_v + 255) / 256), 65535);
                jt_lt_act_gelu<{kt}><<<act_blocks, 256, 0, cudaStreamPerThread>>>(out0_p, act_total);
            }}""" if force_post_act else ""
    nn_launch = f"""if (transpose_w) {{
            if (!ws || size < {wt_bytes}ULL) return CUBLAS_STATUS_ALLOC_FAILED;
            dim3 grid((cin + 31) / 32, (cout + 31) / 32);
            dim3 block(32, 8);
            jt_lt_transpose_f32<<<grid, block, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const float*>(in1_p), reinterpret_cast<float*>(ws), cout, cin);
            void* gemm_ws = reinterpret_cast<char*>(ws) + {wt_bytes}ULL;
            size_t gemm_sz = size - {wt_bytes}ULL;
            auto status = cublasLtMatmul(lt, bias_as_c ? broadcast_op_nn : op_nn, &alpha,
                                         ws, la_nn, in0_p, lb, bias_as_c ? &alpha : &beta,
                                         bias_as_c ? in2_p : out0_p, bias_as_c ? bias_layout : lc,
                                         out0_p, lc, &algo, gemm_ws, gemm_sz, cudaStreamPerThread);{nn_post_act}
            return status;
        }}""" if fp32_nn else "(void)transpose_w;"
    deep_dot_plans = f"""
        jt_lt_check_algo_plans(lt, op, {ct}, la, lb, lc, candidates, wsize, {split_max_chunks}, {int(compute_bound_large)});
""" if (tune_large or tuned_half) else ""
    # In-place and output-type Split-K both round to BF16 before the full
    # dot product is available. Some GEMV plans also round before the bias
    # with compute-type Split-K, so use the unsplit kernels for single rows.
    # For rows > 1, keep COMPUTE_TYPE in the primary heuristic query so
    # split-K candidates are not displaced on memory-bound LLMs, while
    # unsplit_query separately probes CUBLASLT_REDUCTION_SCHEME_NONE.
    align_elems = 16 // (1 << _DSIZE[dtype])
    align_hint = ("""
        if (((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
              | reinterpret_cast<uintptr_t>(in2_p) | reinterpret_cast<uintptr_t>(out0_p)) & 15u) == 0) {
            const uint32_t min_align = 16;
            for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
                cublasLtMatmulPreferenceSetAttribute(pref, attr, &min_align, sizeof(min_align));
            }
        }
""" if (bf16_training or (compute_bound_large and cin % align_elems == 0
                         and cout % align_elems == 0)) else "")
    # Imported buffers can have an unaligned base even at storage offset
    # zero. Recheck every launch, including hits on a previously tuned plan.
    alignment_check = """
    const bool aligned = ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
        | reinterpret_cast<uintptr_t>(in2_p) | reinterpret_cast<uintptr_t>(out0_p)) & 15u) == 0;
""" if bf16_training else ""
    alignment_guard = "if (!aligned) return CUBLAS_STATUS_NOT_SUPPORTED;" if bf16_training else ""
    unsplit = "true" if bf16_training else "rows == 1"
    reduction_policy = (f"""
        const uint32_t reduction = ({unsplit})
            ? CUBLASLT_REDUCTION_SCHEME_NONE
            : CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
            sizeof(reduction)) == CUBLAS_STATUS_SUCCESS);
""" if dtype == "bfloat16" else "") + align_hint
    wide_product = ""
    use_wide = "false"
    probe_wide = ""
    round_bias_kernel = {
        "gelu_tanh": "jt_lt_round_bias_gelu",
        "relu": "jt_lt_round_bias_relu",
    }.get(act, "jt_lt_round_bias")
    add_bias_kernel = {
        "gelu_tanh": "jt_lt_add_bias_gelu",
        "relu": "jt_lt_add_bias_relu",
    }.get(act, "jt_lt_add_bias")
    epilogue_enum = {
        "gelu_tanh": "CUBLASLT_EPILOGUE_BIAS" if force_post_act else "CUBLASLT_EPILOGUE_GELU_BIAS",
        "relu": "CUBLASLT_EPILOGUE_RELU_BIAS",
    }.get(act, "CUBLASLT_EPILOGUE_BIAS")
    bep_enum = {
        "gelu_tanh": None if force_post_act else "CUBLASLT_EPILOGUE_GELU",
        "relu": "CUBLASLT_EPILOGUE_RELU",
    }.get(act)
    post_act_kernel = {
        "gelu_tanh": "jt_lt_act_gelu",
        "relu": "jt_lt_act_relu",
    }.get(act)
    has_post_act = bool(post_act_kernel) and not force_post_act
    broadcast_epilogue_set = f"""
            cublasLtEpilogue_t bep = {bep_enum};
            CHECK(cublasLtMatmulDescSetAttribute(broadcast_op, CUBLASLT_MATMUL_DESC_EPILOGUE,
                  &bep, sizeof(bep)) == CUBLAS_STATUS_SUCCESS);
""" if bep_enum else ""
    post_act_init = f"""
    static cublasLtMatmulDesc_t plain_ops[3] = {{}};
    static cublasLtMatmulDesc_t plain_broadcast_ops[3] = {{}};
    if (!plain_ops[slot]) {{
        cublasLtMatmulDescCreate(&plain_ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plain_ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(plain_ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtEpilogue_t pep = CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(plain_ops[slot], CUBLASLT_MATMUL_DESC_EPILOGUE, &pep, sizeof(pep));
    }}
    cublasLtMatmulDesc_t plain_op = plain_ops[slot];
    cublasLtMatmulDescSetAttribute(plain_op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));
    if ({int(use_broadcast)} && bias_layout && !plain_broadcast_ops[slot]) {{
        CHECK(cublasLtMatmulDescCreate(&plain_broadcast_ops[slot], compute, CUDA_R_32F)
              == CUBLAS_STATUS_SUCCESS);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        CHECK(cublasLtMatmulDescSetAttribute(plain_broadcast_ops[slot], CUBLASLT_MATMUL_DESC_TRANSA,
              &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS);
        CHECK(cublasLtMatmulDescSetAttribute(plain_broadcast_ops[slot], CUBLASLT_MATMUL_DESC_TRANSB,
              &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS);
    }}
    cublasLtMatmulDesc_t plain_broadcast_op = plain_broadcast_ops[slot];
""" if has_post_act else ""
    post_act_desc = "post_act ? (bias_as_c ? plain_broadcast_op : plain_op) : (bias_as_c ? broadcast_op : op)" if has_post_act else "(bias_as_c ? broadcast_op : op)"
    if force_post_act:
        post_act_run = f"""
        (void)post_act;
        if (status == CUBLAS_STATUS_SUCCESS) {{
            const int64_t act_total = (int64_t)rows * cout;
            constexpr int64_t act_v = 16 / (int64_t)sizeof({kt});
            int act_blocks = (int)std::min<int64_t>(
                std::max<int64_t>(1, ((act_total + act_v - 1) / act_v + 255) / 256), 65535);
            {post_act_kernel}<{kt}><<<act_blocks, 256, 0, cudaStreamPerThread>>>(out0_p, act_total);
        }}"""
    elif has_post_act:
        post_act_run = f"""
        if (status == CUBLAS_STATUS_SUCCESS && post_act) {{
            const int64_t act_total = (int64_t)rows * cout;
            constexpr int64_t act_v = 16 / (int64_t)sizeof({kt});
            int act_blocks = (int)std::min<int64_t>(
                std::max<int64_t>(1, ((act_total + act_v - 1) / act_v + 255) / 256), 65535);
            {post_act_kernel}<{kt}><<<act_blocks, 256, 0, cudaStreamPerThread>>>(out0_p, act_total);
        }}"""
    else:
        post_act_run = "(void)post_act;"
    post_act_candidates = """
        add_candidates(plain_op, la, lc, wsize, false, false, true);
        if (wsize > (8 << 20)) add_candidates(plain_op, la, lc, 8 << 20, false, false, true);
        if (wsize > (1 << 20)) add_candidates(plain_op, la, lc, 1 << 20, false, false, true);
        if (bias_layout && plain_broadcast_op) {
            add_candidates(plain_broadcast_op, la, bias_layout, wsize, true, false, true);
            if (wsize > (8 << 20)) add_candidates(plain_broadcast_op, la, bias_layout, 8 << 20, true, false, true);
        }
""" if has_post_act else ""
    if dtype == "bfloat16":
        # The wide product is also a candidate when a deep or narrow
        # reduction gives the FP32-output GEMM a better decomposition.
        wide_product = f"""
    const int64_t total = (int64_t)rows * cout;
    auto launch_wide = [&](cublasHandle_t h, void* product) {{
        cublasMath_t prev_math = CUBLAS_DEFAULT_MATH;
        auto mstatus = cublasGetMathMode(h, &prev_math);
        if (mstatus != CUBLAS_STATUS_SUCCESS) return mstatus;
        const auto math = static_cast<cublasMath_t>(
            CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
        mstatus = cublasSetMathMode(h, math);
        if (mstatus != CUBLAS_STATUS_SUCCESS) return mstatus;
        auto status = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, cout, rows, cin, &alpha,
                                   in1_p, {ct}, cin, in0_p, {ct}, cin, &beta, product,
                                   CUDA_R_32F, cout, compute, CUBLAS_GEMM_DEFAULT);
        auto rstatus = cublasSetMathMode(h, prev_math);
        if (status == CUBLAS_STATUS_SUCCESS && rstatus != CUBLAS_STATUS_SUCCESS)
            return rstatus;
        if (status == CUBLAS_STATUS_SUCCESS) {{
            int blocks = std::min<int64_t>((total + 255) / 256, 65535);
            {round_bias_kernel}<<<blocks, 256>>>(static_cast<const float*>(product),
                                              in2_p, out0_p, total, cout);
        }}
        return status;
    }};
"""
        if probe_wide_flag:
            use_wide = "total * sizeof(float) <= wsize"
            probe_wide = """
            if (index == candidates.size()) return launch_wide(wide_h, ws);
"""
        fallback = """
        JtLtWorkspace product(total * sizeof(float));
        CHECK(launch_wide(jittor::cublas_bind_stream(), product.ptr) == CUBLAS_STATUS_SUCCESS);
"""
    else:
        fallback = f"""
        cublasHandle_t h = jittor::cublas_bind_stream();
        CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, cout, rows, cin, &alpha,
                          in1_p, {ct}, cin, in0_p, {ct}, cin, &beta, out0_p,
                          {ct}, cout, compute, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        int64_t total = (int64_t)rows * cout;
        int blocks = std::min<int64_t>((total + 255) / 256, 65535);
        {add_bias_kernel}<{kt}><<<blocks, 256>>>(out0_p, in2_p, total, cout);
"""
    row_product = ""
    if not act and dtype == "float32":
        row_product = """
    if (rows == 1 && tier == jittor::F32_HIGHEST &&
        jittor::row_product::launch<float, true>(in0_p, in1_p, in2_p, out0_p, cin, cout))
        return;
        """
    elif not act and dtype == "bfloat16":
        row_product = """
    if (rows == 1 &&
        jittor::row_product::launch<__nv_bfloat16, true>(in0_p, in1_p, in2_p, out0_p, cin, cout))
        return;
        """
    return f"""
    const int cin = {cin}, cout = {cout};
    const int rows = in0->num / cin;
    const float alpha = 1.0f, beta = 0.0f;

    // float32 follows the float32 matmul policy (`allow_tf32`,
    // `set_float32_matmul_precision`), as `cublas_gemm_mode` does for the
    // portable path: this route used to compute every float32 linear layer in
    // full float32 on the SIMT kernels while the policy asked for TF32 -- BERT
    // inference ran its GEMMs 24% slower than PyTorch's for no difference the
    // caller asked for. The tier is read when the op runs, so each tier keeps
    // its own measured algorithm.
    int tier = {"jittor::float32_matmul_tier()" if dtype == "float32" else "0"};
    {row_product}
    cublasLtHandle_t lt = jt_lt_handle();
    cublasComputeType_t compute = tier == jittor::F32_HIGH ? CUBLAS_COMPUTE_32F_FAST_TF32
        : tier == jittor::F32_MEDIUM ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F;
    int slot = tier < 0 || tier > 2 ? 0 : tier;
    // The operation descriptors depend on the tier and epilogue. The bias
    // pointer changes between calls and the layouts below track runtime rows.
    // Creating, filling and destroying the descriptors on every
    // launch was about 1 us of host time per linear layer.
    //
    // The scale type follows the *compute* type and the float alpha/beta, not
    // the operand type. Handing it the operand type is rejected outright --
    // cuBLASLt answers `CUBLAS_STATUS_INVALID_VALUE` to
    // `cublasLtMatmulAlgoGetHeuristic` for every algorithm, and the only trace
    // of it is the fallback running underneath (which is how the whole fused
    // route came to be 2.4x slower than not using it at all while still
    // producing correct numbers).
    static cublasLtMatmulDesc_t ops[3] = {{}};
    if (!ops[slot]) {{
        cublasLtMatmulDescCreate(&ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtEpilogue_t ep = {epilogue_enum};
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    }}
    cublasLtMatmulDesc_t op = ops[slot];
    void* biasp = (void*)in2_p;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));

    // Column-major, which is what cuBLAS speaks: the row-major product
    // A[rows,cin] * B[cout,cin]^T is computed as B^T * A with the operands
    // swapped, so `la` describes the weight and `lb` the activations.
    static cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    static cublasLtMatrixLayout_t la_nn = nullptr;
    static cublasLtMatrixLayout_t bias_layout = nullptr;
    static cublasLtMatmulDesc_t broadcast_ops[3] = {{}};
    static cublasLtMatmulDesc_t ops_nn[3] = {{}};
    static cublasLtMatmulDesc_t broadcast_ops_nn[3] = {{}};
    static int layout_rows = 0;
    if (!la) {{
        cublasLtMatrixLayoutCreate(&la, {ct}, cin, cout, cin);
        cublasLtMatrixLayoutCreate(&lb, {ct}, cin, rows, cin);
        cublasLtMatrixLayoutCreate(&lc, {ct}, cout, rows, cout);
        if ({int(use_broadcast)})
            cublasLtMatrixLayoutCreate(&bias_layout, {ct}, cout, rows, 0);
        if ({int(fp32_nn)})
            cublasLtMatrixLayoutCreate(&la_nn, {ct}, cout, cin, cout);
        layout_rows = rows;
    }} else if (layout_rows != rows) {{
        const uint64_t cols = rows;
        for (auto layout : {{lb, lc, bias_layout}}) {{
            if (layout)
                CHECK(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_COLS,
                      &cols, sizeof(cols)) == CUBLAS_STATUS_SUCCESS);
        }}
        layout_rows = rows;
    }}
    if ({int(use_broadcast)} && bias_layout && !broadcast_ops[slot]) {{
        CHECK(cublasLtMatmulDescCreate(&broadcast_ops[slot], compute, CUDA_R_32F)
              == CUBLAS_STATUS_SUCCESS);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        CHECK(cublasLtMatmulDescSetAttribute(broadcast_ops[slot], CUBLASLT_MATMUL_DESC_TRANSA,
              &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS);
        CHECK(cublasLtMatmulDescSetAttribute(broadcast_ops[slot], CUBLASLT_MATMUL_DESC_TRANSB,
              &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS);{broadcast_epilogue_set.replace("broadcast_op", "broadcast_ops[slot]")}
    }}
    cublasLtMatmulDesc_t broadcast_op = broadcast_ops[slot];
    if ({int(fp32_nn)} && la_nn && !ops_nn[slot]) {{
        cublasLtMatmulDescCreate(&ops_nn[slot], compute, CUDA_R_32F);
        cublasOperation_t ta_n = CUBLAS_OP_N, tb_n = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta_n, sizeof(ta_n));
        cublasLtMatmulDescSetAttribute(ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb_n, sizeof(tb_n));
        cublasLtEpilogue_t ep = {epilogue_enum};
        cublasLtMatmulDescSetAttribute(ops_nn[slot], CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        if (bias_layout) {{
            cublasLtMatmulDescCreate(&broadcast_ops_nn[slot], compute, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(broadcast_ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta_n, sizeof(ta_n));
            cublasLtMatmulDescSetAttribute(broadcast_ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb_n, sizeof(tb_n));{broadcast_epilogue_set.replace("broadcast_op", "broadcast_ops_nn[slot]")}
        }}
    }}
    cublasLtMatmulDesc_t op_nn = ops_nn[slot];
    cublasLtMatmulDesc_t broadcast_op_nn = broadcast_ops_nn[slot];
    if (op_nn)
        cublasLtMatmulDescSetAttribute(op_nn, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));
    {post_act_init}{alignment_check}
    auto launch = [&](const cublasLtMatmulAlgo_t& algo, bool bias_as_c, bool transpose_w,
                      bool post_act, void* ws, size_t size) {{
        {alignment_guard}{nn_launch}
        auto status = cublasLtMatmul(lt, {post_act_desc}, &alpha,
                                     in1_p, la, in0_p, lb, bias_as_c ? &alpha : &beta,
                                     bias_as_c ? in2_p : out0_p, bias_as_c ? bias_layout : lc,
                                     out0_p, lc, &algo, ws, size, cudaStreamPerThread);
        {post_act_run}
        return status;
    }};
    {wide_product}
    {"if (!aligned) {" + fallback + " return; }" if bf16_training else ""}

    // A source can now serve different sequence lengths. Retain a bounded LRU
    // set of exact problem sizes so algorithms never cross shapes or devices,
    // and switch to direct cuBLASLt heuristics once the tuning budget is spent
    // so unbucketed dynamic workloads never thrash online graph benchmarking.
    constexpr unsigned kPlanCapacity = 128;
    constexpr unsigned kMaxTunedPlans = 32;
    struct Plan {{
        int rows = 0, device = -1, tier = -1;
        uint64_t stamp = 0;
        JtLtChoice choice{{}};
    }};
    static Plan plans[kPlanCapacity];
    static uint64_t plan_clock = 0;
    static unsigned tuned_plans = 0;
    Plan* plan = nullptr;
    for (auto& entry : plans) {{
        if (entry.rows == rows && entry.device == in0->device_id && entry.tier == slot) {{
            plan = &entry;
            plan->stamp = ++plan_clock;
            break;
        }}
    }}
    if (!plan) {{
        Plan* victim = &plans[0];
        for (auto& entry : plans) {{
            if (entry.stamp < victim->stamp) victim = &entry;
        }}
        plan = victim;
        *plan = Plan{{rows, in0->device_id, slot, ++plan_clock, {{}}}};
    }}
    JtLtChoice& choice = plan->choice;
    if (!choice.ready && jt_lt_can_tune()) {{
        cublasLtMatmulPreference_t pref = nullptr;
        CHECK(cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
        {reduction_policy}
        if (tuned_plans >= kMaxTunedPlans) {{
            const size_t limit = (size_t){workspace};
            cublasLtMatmulHeuristicResult_t heur;
            int count = 0;
            if (cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit))
                    == CUBLAS_STATUS_SUCCESS
                    && cublasLtMatmulAlgoGetHeuristic(
                        lt, op, la, lb, lc, lc, pref, 1, &heur, &count)
                    == CUBLAS_STATUS_SUCCESS
                    && count > 0 && heur.state == CUBLAS_STATUS_SUCCESS
                    && heur.workspaceSize <= limit) {{
                choice.algo = heur.algo;
                choice.workspace = heur.workspaceSize;
                choice.usable = true;
            }}
            choice.ready = true;
        }} else {{
            ++tuned_plans;
            JtLtWorkspace probe({workspace});
            void* ws = probe.ptr;
            size_t wsize = ws ? (size_t){workspace} : 0;
            std::vector<JtLtCandidate> candidates;
            auto add_candidates = [&](cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a_lay,
                                      cublasLtMatrixLayout_t c, size_t limit,
                                      bool bias_as_c, bool transpose_w, bool post_act = false) {{
                if (limit > wsize || cublasLtMatmulPreferenceSetAttribute(
                        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit))
                        != CUBLAS_STATUS_SUCCESS)
                    return;
                cublasLtMatmulHeuristicResult_t results[{shortlist}];
                int count = 0;
                if (cublasLtMatmulAlgoGetHeuristic(lt, desc, a_lay, lb, c, lc, pref,
                                                  {shortlist}, results, &count)
                        != CUBLAS_STATUS_SUCCESS)
                    return;
                for (int i = 0; i < count; ++i)
                    jt_lt_add_candidate(candidates, results[i], bias_as_c, limit, transpose_w, post_act);
            }};
            add_candidates(op, la, lc, wsize, false, false);
            {workspace_tiers}
            {unsplit_query}
            {nn_candidates}
            {post_act_candidates}
            {deep_dot_plans}
            cublasHandle_t wide_h = ({use_wide}) ? jittor::cublas_bind_stream() : nullptr;
            (void)wide_h;
            size_t selected = jt_lt_tune(candidates.size() + ({use_wide}), [&](size_t index) {{
                {probe_wide}
                const auto& candidate = candidates[index];
                const auto& result = candidate.result;
                size_t trial_ws = candidate.transpose_w ? ({wt_bytes}ULL + result.workspaceSize) : result.workspaceSize;
                return launch(result.algo, candidate.bias_as_c, candidate.transpose_w,
                              candidate.post_act, ws, trial_ws);
            }});
            if (selected < candidates.size()) {{
                const auto& winner = candidates[selected];
                choice.algo = winner.result.algo;
                choice.workspace = winner.transpose_w ? ({wt_bytes}ULL + winner.result.workspaceSize) : winner.result.workspaceSize;
                choice.bias_as_c = winner.bias_as_c;
                choice.transpose_w = winner.transpose_w;
                choice.post_act = winner.post_act;
                choice.usable = true;
            }}
            choice.ready = true;
        }}
        cublasLtMatmulPreferenceDestroy(pref);
    }}

    bool launched = false;
    if (choice.usable) {{
        JtLtWorkspace workspace(choice.workspace);
        launched = launch(choice.algo, choice.bias_as_c, choice.transpose_w, choice.post_act,
                          workspace.ptr, workspace.ptr ? choice.workspace : 0) == CUBLAS_STATUS_SUCCESS;
    }}
    if (!launched) {{
        // cuBLASLt may have no eligible plan for the operands' alignment.
        // The handle is hoisted: creating and destroying one per call here
        // turned a 17 s decode into a 48 s one, so a route that has fallen
        // back must at least not pay for that on every layer.
        {fallback}
    }}
    """


#: The share of the L2 cache an output gradient may fill and still have its
#: bias gradient folded into the weight gradient's GEMM; see the module notes.
_FOLD_L2_FRACTION = 0.75

#: The L2 cache of each CUDA device, by ordinal, as the driver reports it.
_L2_BYTES = {}


def _l2_bytes():
    """The current CUDA device's L2 cache in bytes, or 0 if the driver cannot say."""
    index = int(jt.core.current_device())
    if index in _L2_BYTES:
        return _L2_BYTES[index]
    import ctypes
    size = 0
    try:
        driver = ctypes.CDLL("nvcuda" if os.name == "nt" else "libcuda.so.1")
    except OSError:
        driver = None
    if driver is not None:
        dev, value = ctypes.c_int(0), ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
        if (driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(dev), index) == 0
                and driver.cuDeviceGetAttribute(ctypes.byref(value), 38, dev) == 0):
            size = int(value.value)
    _L2_BYTES[index] = size
    return size


#: The three products of a linear layer in cuBLAS's column-major terms, the
#: row-major operands being `x` [rows, cin], `W` [cout, cin], `g` [rows, cout]:
#:   fwd  y  = x W^T   inputs (x, W)
#:   dx   dx = g W     inputs (g, W)
#:   dw   dW = g^T x   inputs (x, g) -- computed as dW^T = x^T g, so the bias
#:                     gradient, B summed over k, is BGRADB
#: Each is (m, n, k, A, op(A), A's stored rows and columns, B, op(B), B's
#: stored rows and columns); a stored matrix's leading dimension is its rows,
#: and C's is m.
_GEMMS = {
    "fwd": ("cout", "rows", "cin", "in1_p", "CUBLAS_OP_T", "cin", "cout",
            "in0_p", "CUBLAS_OP_N", "cin", "rows"),
    "dx": ("cin", "rows", "cout", "in1_p", "CUBLAS_OP_N", "cin", "cout",
           "in0_p", "CUBLAS_OP_N", "cout", "rows"),
    "dw": ("cin", "cout", "rows", "in0_p", "CUBLAS_OP_N", "cin", "rows",
           "in1_p", "CUBLAS_OP_T", "cout", "rows"),
}

# Dense [cin, cout] weights, as used by addmm. The weight gradient is written
# in that layout directly, without transposing either the weight or its grad.
_GEMMS_IO = {
    "fwd": ("cout", "rows", "cin", "in1_p", "CUBLAS_OP_N", "cout", "cin",
            "in0_p", "CUBLAS_OP_N", "cin", "rows"),
    "dx": ("cin", "rows", "cout", "in1_p", "CUBLAS_OP_T", "cout", "cin",
           "in0_p", "CUBLAS_OP_N", "cout", "rows"),
    "dw": ("cout", "cin", "rows", "in1_p", "CUBLAS_OP_N", "cout", "rows",
           "in0_p", "CUBLAS_OP_T", "cin", "rows"),
}


@functools.lru_cache(maxsize=256)
def _gemm_source(kind, rows, cin, cout, dtype, fold_bias=False, capture_tuning=False,
                 transposed_weight=False, forward_bias=False, bf16_inference=False,
                 act=""):
    half_training_plans = bool(
        capture_tuning and not bf16_inference
        and dtype in ("bfloat16", "float16")
        and not fold_bias and not forward_bias and not act
    )
    compute_bound_gemm = (bf16_inference or half_training_plans) and rows >= 1024 and min(cin, cout) >= 1024
    candidates = 32 if capture_tuning else _CANDIDATES
    unsplit_candidates = 8 if (capture_tuning or compute_bound_gemm) else 0
    small_workspace_candidates = 8 if capture_tuning else 0
    workspace = (32 << 20) if capture_tuning else _WORKSPACE
    ct, kt = _LT_TYPES[dtype]
    products = _GEMMS_IO if transposed_weight else _GEMMS
    m, n, k, a, ta, a_rows, a_cols, b, tb, b_rows, b_cols = products[kind]
    lda, ldb, ldc = a_rows, b_rows, m
    fold_bias = fold_bias and kind == "dw"
    forward_bias = forward_bias and kind == "fwd"
    act = act if (kind == "fwd" and not forward_bias) else ""
    wt_bytes = ((cin * cout * 4) + 255) & ~255
    use_broadcast = bool(kind == "fwd" and forward_bias and dtype == "float32" and capture_tuning)
    fp32_nn = bool(kind in ("fwd", "dx") and not transposed_weight and dtype == "float32"
                   and capture_tuning and rows >= 512 and min(cin, cout) >= 16
                   and rows * cin * cout >= (1 << 24) and wt_bytes <= (32 << 20))
    if fp32_nn:
        workspace = max(workspace, wt_bytes + (8 << 20))
    compare_blas = int(capture_tuning and not fold_bias and not forward_bias and not act)
    half_safe = bool(bf16_inference or dtype in ("bfloat16", "float16"))
    align_elems = 16 // (1 << _DSIZE[dtype])
    gemm_align_hint = ("""
        if (((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
              | reinterpret_cast<uintptr_t>(out0_p)) & 15u) == 0) {
            const uint32_t min_align = 16;
            for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
                cublasLtMatmulPreferenceSetAttribute(pref, attr, &min_align, sizeof(min_align));
            }
        }
""" if (compute_bound_gemm and (cin % align_elems) == 0 and (cout % align_elems) == 0) else "")
    reduction_policy = ("""
        const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                   &reduction, sizeof(reduction)) == CUBLAS_STATUS_SUCCESS);
""" if half_safe else "") + gemm_align_hint
    split_deep_gemm = bf16_inference and cin >= max(rows, cout) and rows * cout <= (1 << 22)
    small_rank_train = bool(half_training_plans and min(cin, cout) <= 64 and rows >= 512)
    if half_training_plans:
        # Small-rank or deep-K training GEMMs (e.g. LoRA dw/dx) benefit from split-K;
        # large square/wide compute-bound GEMMs benefit from 3-stage/wide-tile plans.
        deep_train = (kind == "dw" and rows >= max(cin, cout) and cin * cout <= (1 << 20))
        split_gemm_chunks = 8 if small_rank_train else (4 if deep_train else (2 if compute_bound_gemm else 0))
    else:
        split_gemm_chunks = 4 if (split_deep_gemm and rows * cout <= (1 << 21)) else (2 if split_deep_gemm else 0)
    # Only training plans select the optional small-rank tile set.
    plan_options = f"{split_gemm_chunks}, {int(compute_bound_gemm)}"
    if half_training_plans:
        plan_options += f", {int(small_rank_train)}"
    deep_dot_plans = f"""
        jt_lt_check_algo_plans(lt, op, {ct}, la, lb, lc, candidates, wsize, {plan_options});
""" if (bf16_inference or half_training_plans) else ""
    gemm_force_post_act = (dtype == "float32" and act == "gelu_tanh"
                           and not forward_bias and not fold_bias)
    if forward_bias:
        epilogue = "CUBLASLT_EPILOGUE_BIAS"
    elif fold_bias:
        epilogue = "CUBLASLT_EPILOGUE_BGRADA" if transposed_weight else "CUBLASLT_EPILOGUE_BGRADB"
    elif act == "gelu_tanh" and not gemm_force_post_act:
        epilogue = "CUBLASLT_EPILOGUE_GELU"
    elif act == "relu":
        epilogue = "CUBLASLT_EPILOGUE_RELU"
    else:
        epilogue = "CUBLASLT_EPILOGUE_DEFAULT"
    column_sum = (f"jt_lt_column_sum<{kt}><<<(cout + 255) / 256, 256>>>(\n"
                  f"            ({kt}*)in1_p, ({kt}*)out1_p, rows, cout);") if fold_bias else ""
    bias_value = "in2_p" if forward_bias else "out1_p"
    bias_pointer = (f"void* biasp = (void*){bias_value};\n    cublasLtMatmulDescSetAttribute(op, "
                    "CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));") if fold_bias or forward_bias else ""
    if forward_bias:
        fallback_bias = (f"jt_lt_add_bias<{kt}><<<std::min<int64_t>(((int64_t)rows * cout + 255) / 256, 65535), 256>>>(\n"
                         f"            out0_p, (const {kt}*)in2_p, (int64_t)rows * cout, cout);")
    elif act == "gelu_tanh":
        fallback_bias = (f"jt_lt_act_gelu<{kt}><<<std::min<int64_t>(((int64_t)rows * cout + 255) / 256, 65535), 256>>>(\n"
                         f"            out0_p, (int64_t)rows * cout);")
    elif act == "relu":
        fallback_bias = (f"jt_lt_act_relu<{kt}><<<std::min<int64_t>(((int64_t)rows * cout + 255) / 256, 65535), 256>>>(\n"
                         f"            out0_p, (int64_t)rows * cout);")
    else:
        fallback_bias = ""
    nn_bias_ptr = "if (op_nn) cublasLtMatmulDescSetAttribute(op_nn, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &biasp, sizeof(biasp));" if (fp32_nn and forward_bias) else ""
    c_ptr_expr = "bias_as_c ? (const void*)in2_p : (const void*)out0_p" if use_broadcast else "(const void*)out0_p"
    c_lay_expr = "bias_as_c ? bias_layout : lc" if use_broadcast else "lc"
    beta_expr = "bias_as_c ? &alpha : &beta" if use_broadcast else "&beta"
    tn_desc_expr = "bias_as_c ? broadcast_op : op" if use_broadcast else "op"
    nn_desc_expr = "bias_as_c ? broadcast_op_nn : op_nn" if use_broadcast else "op_nn"
    gemm_nn_post_act = f"""
            if (status == CUBLAS_STATUS_SUCCESS) {{
                const int64_t act_total = (int64_t)rows * cout;
                constexpr int64_t act_v = 16 / (int64_t)sizeof({kt});
                int act_blocks = (int)std::min<int64_t>(
                    std::max<int64_t>(1, ((act_total + act_v - 1) / act_v + 255) / 256), 65535);
                jt_lt_act_gelu<{kt}><<<act_blocks, 256, 0, cudaStreamPerThread>>>(out0_p, act_total);
            }}""" if gemm_force_post_act else ""
    gemm_nn_launch = f"""if (transpose_w) {{
            if (!ws || size < {wt_bytes}ULL) return CUBLAS_STATUS_ALLOC_FAILED;
            dim3 grid((cin + 31) / 32, (cout + 31) / 32);
            dim3 block(32, 8);
            jt_lt_transpose_f32<<<grid, block, 0, cudaStreamPerThread>>>(
                reinterpret_cast<const float*>(in1_p), reinterpret_cast<float*>(ws), cout, cin);
            void* gemm_ws = reinterpret_cast<char*>(ws) + {wt_bytes}ULL;
            size_t gemm_sz = size - {wt_bytes}ULL;
            auto status = cublasLtMatmul(lt, {nn_desc_expr}, &alpha, ws, la_nn, {b}, lb,
                                         {beta_expr}, {c_ptr_expr}, {c_lay_expr},
                                         out0_p, lc, &algo, gemm_ws, gemm_sz, cudaStreamPerThread);{gemm_nn_post_act}
            return status;
        }}""" if fp32_nn else "(void)transpose_w;"
    gemm_nn_candidates = f"""if (tier == jittor::F32_HIGHEST && la_nn && wsize > {wt_bytes}ULL) {{
            size_t nn_ws = wsize - {wt_bytes}ULL;
            add_group(op_nn, la_nn, lc, nn_ws, false, true);
            if ({int(use_broadcast)} && broadcast_op_nn && bias_layout)
                add_group(broadcast_op_nn, la_nn, bias_layout, nn_ws, true, true);
        }}""" if fp32_nn else ""
    gemm_post_act_kernel = {
        "gelu_tanh": "jt_lt_act_gelu",
        "relu": "jt_lt_act_relu",
    }.get(act)
    gemm_has_post_act = bool(gemm_post_act_kernel) and not gemm_force_post_act
    gemm_post_act_init = f"""
    static cublasLtMatmulDesc_t plain_ops[3] = {{}};
    if (!plain_ops[slot]) {{
        cublasLtMatmulDescCreate(&plain_ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta = {ta}, tb = {tb};
        cublasLtMatmulDescSetAttribute(plain_ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(plain_ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    }}
    cublasLtMatmulDesc_t plain_op = plain_ops[slot];
""" if gemm_has_post_act else ""
    gemm_tn_desc = f"(post_act ? plain_op : ({tn_desc_expr}))" if gemm_has_post_act else tn_desc_expr
    if gemm_force_post_act:
        gemm_post_act_run = f"""
        (void)post_act;
        if (status == CUBLAS_STATUS_SUCCESS) {{
            const int64_t act_total = (int64_t)rows * cout;
            constexpr int64_t act_v = 16 / (int64_t)sizeof({kt});
            int act_blocks = (int)std::min<int64_t>(
                std::max<int64_t>(1, ((act_total + act_v - 1) / act_v + 255) / 256), 65535);
            {gemm_post_act_kernel}<{kt}><<<act_blocks, 256, 0, cudaStreamPerThread>>>(out0_p, act_total);
        }}"""
    elif gemm_has_post_act:
        gemm_post_act_run = f"""
        if (status == CUBLAS_STATUS_SUCCESS && post_act) {{
            const int64_t act_total = (int64_t)rows * cout;
            constexpr int64_t act_v = 16 / (int64_t)sizeof({kt});
            int act_blocks = (int)std::min<int64_t>(
                std::max<int64_t>(1, ((act_total + act_v - 1) / act_v + 255) / 256), 65535);
            {gemm_post_act_kernel}<{kt}><<<act_blocks, 256, 0, cudaStreamPerThread>>>(out0_p, act_total);
        }}"""
    else:
        gemm_post_act_run = "(void)post_act;"
    gemm_post_act_candidates = """
        add_group(plain_op, la, lc, wsize, false, false, true);
        if (small_workspace < wsize) add_group(plain_op, la, lc, small_workspace, false, false, true);
""" if gemm_has_post_act else ""
    restore_scheme = ("CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE"
                      if half_safe else "CUBLASLT_REDUCTION_SCHEME_MASK")

    return f"""
    const int rows = {rows}, cin = {cin}, cout = {cout};
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtHandle_t lt = jt_lt_handle();
    int tier = {"jittor::float32_matmul_tier()" if dtype == "float32" else "0"};
    cublasComputeType_t compute = tier == jittor::F32_HIGH ? CUBLAS_COMPUTE_32F_FAST_TF32
        : tier == jittor::F32_MEDIUM ? CUBLAS_COMPUTE_32F_FAST_16BF : CUBLAS_COMPUTE_32F;
    int slot = tier < 0 || tier > 2 ? 0 : tier;
    static cublasLtMatmulDesc_t ops[3] = {{}};
    static cublasLtMatmulDesc_t broadcast_ops[3] = {{}};
    static cublasLtMatmulDesc_t ops_nn[3] = {{}};
    static cublasLtMatmulDesc_t broadcast_ops_nn[3] = {{}};
    if (!ops[slot]) {{
        cublasLtMatmulDescCreate(&ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta = {ta}, tb = {tb};
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtEpilogue_t ep = {epilogue};
        cublasLtMatmulDescSetAttribute(ops[slot], CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    }}
    cublasLtMatmulDesc_t op = ops[slot];
    {bias_pointer}
    static cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    static cublasLtMatrixLayout_t la_nn = nullptr, bias_layout = nullptr;
    if (!la) {{
        cublasLtMatrixLayoutCreate(&la, {ct}, {a_rows}, {a_cols}, {lda});
        cublasLtMatrixLayoutCreate(&lb, {ct}, {b_rows}, {b_cols}, {ldb});
        cublasLtMatrixLayoutCreate(&lc, {ct}, {m}, {n}, {ldc});
        if ({int(use_broadcast)})
            cublasLtMatrixLayoutCreate(&bias_layout, {ct}, {m}, {n}, 0);
        if ({int(fp32_nn)})
            cublasLtMatrixLayoutCreate(&la_nn, {ct}, cout, cin, cout);
    }}
    if ({int(use_broadcast)} && bias_layout && !broadcast_ops[slot]) {{
        cublasLtMatmulDescCreate(&broadcast_ops[slot], compute, CUDA_R_32F);
        cublasOperation_t ta = {ta}, tb = {tb};
        cublasLtMatmulDescSetAttribute(broadcast_ops[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(broadcast_ops[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    }}
    cublasLtMatmulDesc_t broadcast_op = broadcast_ops[slot];
    if ({int(fp32_nn)} && la_nn && !ops_nn[slot]) {{
        cublasLtMatmulDescCreate(&ops_nn[slot], compute, CUDA_R_32F);
        cublasOperation_t ta_n = {"CUBLAS_OP_T" if kind == "dx" else "CUBLAS_OP_N"}, tb_n = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta_n, sizeof(ta_n));
        cublasLtMatmulDescSetAttribute(ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb_n, sizeof(tb_n));
        cublasLtEpilogue_t ep = {epilogue};
        cublasLtMatmulDescSetAttribute(ops_nn[slot], CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        if ({int(use_broadcast)} && bias_layout) {{
            cublasLtMatmulDescCreate(&broadcast_ops_nn[slot], compute, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(broadcast_ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSA, &ta_n, sizeof(ta_n));
            cublasLtMatmulDescSetAttribute(broadcast_ops_nn[slot], CUBLASLT_MATMUL_DESC_TRANSB, &tb_n, sizeof(tb_n));
        }}
    }}
    cublasLtMatmulDesc_t op_nn = ops_nn[slot];
    cublasLtMatmulDesc_t broadcast_op_nn = broadcast_ops_nn[slot];
    {nn_bias_ptr}
    {gemm_post_act_init}

    auto launch = [&](const cublasLtMatmulAlgo_t& algo, bool bias_as_c, bool transpose_w,
                      bool post_act, void* ws, size_t size) {{
        {gemm_nn_launch}
        (void)bias_as_c;
        auto status = cublasLtMatmul(lt, {gemm_tn_desc}, &alpha, {a}, la, {b}, lb,
                                     {beta_expr}, {c_ptr_expr}, {c_lay_expr},
                                     out0_p, lc, &algo, ws, size, cudaStreamPerThread);
        {gemm_post_act_run}
        return status;
    }};

    static JtLtChoice choices[3];
    JtLtChoice& choice = choices[slot];
    if (!choice.ready && jt_lt_can_tune()) {{
        JtLtWorkspace probe({workspace});
        void* ws = probe.ptr;
        size_t wsize = ws ? (size_t){workspace} : 0;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsize, sizeof(wsize));
        {reduction_policy}
        std::vector<JtLtCandidate> candidates;
        auto add_group = [&](cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a_lay,
                             cublasLtMatrixLayout_t c_lay, size_t limit,
                             bool bias_as_c, bool transpose_w, bool post_act = false) {{
            if (!desc || !a_lay || !c_lay || limit > wsize) return;
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit));
            cublasLtMatmulHeuristicResult_t tmp[{candidates}];
            int nfound = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, desc, a_lay, lb, c_lay, lc, pref,
                                               {candidates}, tmp, &nfound) == CUBLAS_STATUS_SUCCESS) {{
                for (int i = 0; i < nfound; ++i)
                    jt_lt_add_candidate(candidates, tmp[i], bias_as_c, limit, transpose_w, post_act);
            }}
        }};
        add_group(op, la, lc, wsize, false, false);
        const size_t small_workspace = 1 << 20;
        if ({small_workspace_candidates} && small_workspace < wsize) {{
            add_group(op, la, lc, small_workspace, false, false);
        }}
        if ({unsplit_candidates}) {{
            const uint32_t scheme = CUBLASLT_REDUCTION_SCHEME_NONE;
            if (cublasLtMatmulPreferenceSetAttribute(pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &scheme, sizeof(scheme))
                    == CUBLAS_STATUS_SUCCESS) {{
                add_group(op, la, lc, wsize, false, false);
                {"add_group(plain_op, la, lc, wsize, false, false, true);" if gemm_has_post_act else ""}
            }}
            const uint32_t all_schemes = {restore_scheme};
            cublasLtMatmulPreferenceSetAttribute(pref,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &all_schemes, sizeof(all_schemes));
        }}
        if ({int(use_broadcast)} && broadcast_op && bias_layout) {{
            add_group(broadcast_op, la, bias_layout, wsize, true, false);
        }}
        {gemm_nn_candidates}
        {gemm_post_act_candidates}
        {deep_dot_plans}
        cublasHandle_t h = {compare_blas} ? jittor::cublas_bind_stream() : nullptr;
        size_t selected = jt_lt_tune(candidates.size() + {compare_blas}, [&](size_t index) {{
            if ({compare_blas} && index == candidates.size())
                return cublasGemmEx(h, {ta}, {tb}, {m}, {n}, {k}, &alpha,
                    {a}, {ct}, {lda}, {b}, {ct}, {ldb}, &beta, out0_p, {ct}, {ldc},
                    compute, CUBLAS_GEMM_DEFAULT);
            const auto& cand = candidates[index];
            size_t trial_ws = cand.transpose_w ? ({wt_bytes}ULL + cand.result.workspaceSize) : cand.result.workspaceSize;
            return launch(cand.result.algo, cand.bias_as_c, cand.transpose_w,
                          cand.post_act, ws, trial_ws);
        }});
        if (selected < candidates.size()) {{
            const auto& winner = candidates[selected];
            choice.algo = winner.result.algo;
            choice.workspace = winner.transpose_w ? ({wt_bytes}ULL + winner.result.workspaceSize) : winner.result.workspaceSize;
            choice.bias_as_c = winner.bias_as_c;
            choice.transpose_w = winner.transpose_w;
            choice.post_act = winner.post_act;
            choice.usable = true;
        }}
        choice.ready = true;
        cublasLtMatmulPreferenceDestroy(pref);
    }}

    if (choice.usable) {{
        JtLtWorkspace workspace(choice.workspace);
        CHECK(launch(choice.algo, choice.bias_as_c, choice.transpose_w, choice.post_act,
                     workspace.ptr, workspace.ptr ? choice.workspace : 0) == CUBLAS_STATUS_SUCCESS);
    }} else {{
        cublasHandle_t h = jittor::cublas_bind_stream();
        CHECK(cublasGemmEx(h, {ta}, {tb}, {m}, {n}, {k}, &alpha,
                          {a}, {ct}, {lda}, {b}, {ct}, {ldb}, &beta, out0_p, {ct}, {ldc},
                          compute, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        {column_sum}
        {fallback_bias}
    }}
    """


_STEP_CAPTURE = None


def _capture_active():
    global _STEP_CAPTURE
    sc = _STEP_CAPTURE
    if sc is None:
        from jittor._runtime import step_capture as sc
        _STEP_CAPTURE = sc
    return sc.active()


def _rows_of(t):
    shape = t.shape
    ndim = len(shape)
    if ndim == 2:
        return int(shape[0])
    if ndim == 3:
        return int(shape[0]) * int(shape[1])
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    return rows


def _capture_tuning(dtype):
    return dtype in ("float32", "bfloat16", "float16") and _capture_active()


@functools.lru_cache(maxsize=256)
def _training_gemm(source):
    # Cache the compiled program, never its tensors, stream or workspace.
    # _gemm_source already distinguishes capture, layout and epilogue policy.
    return jt.compile_code(cuda_header=_WGRAD_HEADER, cuda_src=source)


def lt_linear_gemm_cuda(kind, a, b, rows, cin, cout, *, transposed_weight=False, bias=None):
    """One product of a linear layer through cuBLASLt, the algorithm picked by
    timing once per shape; see `_GEMMS` for `kind` and its operands. Returns
    [rows, cout] for fwd, [rows, cin] for dx, [cout, cin] for dw."""
    # Ensure the cuBLAS library exporting `jittor::cublas_bind_stream` is loaded.
    get_library_ops("cublas")
    dtype = _jittor_dtype_name(a.dtype)
    if kind == "fwd":
        shape = [*a.shape[:-1], cout]
    elif kind == "dx":
        shape = [*a.shape[:-1], cin]
    elif kind == "dw":
        shape = [cin, cout] if transposed_weight else [cout, cin]
    else:
        raise KeyError(kind)
    inputs = [a, b] if bias is None else [a, b, bias]
    source = _gemm_source(kind, rows, cin, cout, dtype,
                          capture_tuning=_capture_tuning(dtype),
                          transposed_weight=transposed_weight,
                          forward_bias=bias is not None)
    return _training_gemm(source)(shape, dtype, inputs)


def lt_linear_wgrad_cuda(x, grad, fold_bias=True, *, transposed_weight=False):
    """dW of `x @ W.T + b` for the output gradient `grad` -- and db with it,
    from the same cuBLASLt call, when `fold_bias`.

    `x` and `grad` are dense, of one dtype, with the rows in their leading
    dimensions; dW is [cout, cin] and db [cout], in that dtype. Returns
    (dW, db), or dW alone without `fold_bias`.
    """
    cin, cout = int(x.shape[-1]), int(grad.shape[-1])
    rows = _rows_of(x)
    if not fold_bias:
        return lt_linear_gemm_cuda("dw", x, grad, rows, cin, cout,
                                   transposed_weight=transposed_weight)
    get_library_ops("cublas")
    dtype = _jittor_dtype_name(x.dtype)
    shape = (cin, cout) if transposed_weight else (cout, cin)
    source = _gemm_source("dw", rows, cin, cout, dtype, True,
                          capture_tuning=_capture_tuning(dtype),
                          transposed_weight=transposed_weight)
    return _training_gemm(source)([shape, (cout,)], [dtype, dtype], [x, grad])


class _LtLinearProduct(jt.Function):
    """`x @ W.T` -- each of its three products a cuBLASLt GEMM picked by
    timing -- whose backward also answers for the bias added after it.

    The bias, when there is one, is an input so that its gradient comes from
    here -- folded into the weight gradient's GEMM, or summed where that is
    cheaper. Captured FP32 calls can include it in the forward GEMM's
    epilogue. Other calls add a detached bias outside the Function, allowing
    that elementwise add to fuse with its consumer.
    """

    def __init__(self, *, transposed_weight=False, fuse_bias=False):
        self.transposed_weight = transposed_weight
        self.fuse_bias = fuse_bias

    def execute(self, x, weight, *bias):
        self.x, self.weight, self.has_bias = x, weight, bool(bias)
        self.wants_dx = bool(x.requires_grad)
        self.wants_dw = bool(weight.requires_grad)
        self.wants_db = bool(bias) and bool(bias[0].requires_grad)
        self.rows = _rows_of(x)
        w_shape = weight.shape
        self.cin, self.cout = ((int(w_shape[0]), int(w_shape[1])) if self.transposed_weight
                              else (int(w_shape[1]), int(w_shape[0])))
        return lt_linear_gemm_cuda("fwd", x, weight, self.rows, self.cin, self.cout,
                                   transposed_weight=self.transposed_weight,
                                   bias=bias[0] if self.fuse_bias and bias else None)

    def grad(self, grad):
        if grad is None or not (self.wants_dx or self.wants_dw or self.wants_db):
            return (None, None) + (None,) * self.has_bias
        x, rows, cin, cout = self.x, self.rows, self.cin, self.cout
        dense = ((grad.dtype is x.dtype or _jittor_dtype_name(grad.dtype) == _jittor_dtype_name(x.dtype))
                 and grad._storage_is_contiguous()
                 and (not self.wants_dw or x._storage_is_contiguous()))
        dw = None
        db = None
        if not dense:
            rows_g = None
            if self.wants_dw:
                rows_x = x.reshape((-1, cin))
                rows_g = grad.reshape((-1, cout))
                dw = (jt.nn.matmul(rows_x.transpose(), rows_g) if self.transposed_weight else
                      jt.nn.matmul(rows_g.transpose(), rows_x))
            if self.wants_db:
                if rows_g is None:
                    rows_g = grad.reshape((-1, cout))
                db = rows_g.sum(0)
            dx = ((jt.nn.matmul_transpose(grad, self.weight) if self.transposed_weight else
                   jt.nn.matmul(grad, self.weight)) if self.wants_dx else None)
        else:
            if self.wants_dw and self.wants_db and grad.nbytes <= _l2_bytes() * _FOLD_L2_FRACTION:
                dw, db = lt_linear_wgrad_cuda(x, grad, transposed_weight=self.transposed_weight)
            else:
                if self.wants_db:
                    from jittor.backends.cuda.kernels.nn.gelu_training_cuda import _gelu_backward_bias_cuda

                    folded = _gelu_backward_bias_cuda(grad)
                    if folded is not None:
                        grad, db = folded
                    else:
                        db = grad.sum(tuple(range(grad.ndim - 1)))
                if self.wants_dw:
                    dw = lt_linear_gemm_cuda("dw", x, grad, rows, cin, cout,
                                             transposed_weight=self.transposed_weight)
            dx = (lt_linear_gemm_cuda("dx", grad, self.weight, rows, cin, cout,
                                      transposed_weight=self.transposed_weight)
                  if self.wants_dx else None)
        return (dx, dw) + ((db,) if self.has_bias else ())


def _supports_training(x, weight, bias, *, transposed_weight=False):
    if not jt.flags.use_cuda or jt.flags.no_grad or not _CUDA_BUILD:
        return False
    if jt.core.backend_deterministic_algorithms_enabled():
        return False
    if not (isinstance(x, jt.Var) and isinstance(weight, jt.Var)):
        return False
    if bias is not None and not isinstance(bias, jt.Var):
        return False
    # A frozen weight (whether via stop_grad() or Torch requires_grad_(False))
    # leaves only the input/bias gradient, which the portable path serves as
    # well without per-layer Function/tape overhead; an autocast register casts
    # inside the portable path, which this does not reproduce.
    if not weight.requires_grad or jt.flags.amp_reg:
        return False
    w_shape = weight.shape
    x_shape = x.shape
    if len(w_shape) != 2 or len(x_shape) < 2:
        return False
    cin, cout = ((int(w_shape[0]), int(w_shape[1])) if transposed_weight else
                 (int(w_shape[1]), int(w_shape[0])))
    if int(x_shape[-1]) != cin:
        return False
    rows = _rows_of(x)
    product = rows * cin * cout
    # Fast floor rejection before device/dtype/contiguity queries:
    # eager accepts (rows >= _MIN_ROWS and product >= _MIN_PRODUCT),
    # step_capture FP32 accepts (rows >= 64 and product >= 2^26),
    # step_capture BF16/FP16 also accepts small-rank adapters (rows >= 64, min(cin,cout) >= 8, product >= 2^23).
    if rows < _MIN_ROWS or product < _MIN_PRODUCT:
        if rows < 64 or product < (1 << 23) or min(cin, cout) < 8:
            return False
        if not _capture_active():
            return False
    if not _on_the_device(*(x, weight) if bias is None else (x, weight, bias)):
        return False
    x_dt = x.dtype
    dtype = _jittor_dtype_name(x_dt)
    if dtype not in _LT_TYPES or (weight.dtype is not x_dt and _jittor_dtype_name(weight.dtype) != dtype):
        return False
    if bias is not None and ((bias.dtype is not x_dt and _jittor_dtype_name(bias.dtype) != dtype)
                             or len(bias.shape) != 1 or int(bias.shape[0]) != cout):
        return False
    if not x._storage_is_contiguous() or not weight._storage_is_contiguous():
        return False
    # The route costs a Function call -- tapes, a context, a second operator
    # in the backward -- about 70 us of host time a layer, forward and
    # backward together. A product too small for a better GEMM or for its
    # bias sum to matter pays that for nothing: a DDPM UNet's forty-odd
    # 16-row time-embedding projections made its eager step 64.0 -> 68.3 ms
    # at an unchanged device time.
    minimum_product = max(_MIN_PRODUCT, _MIN_PRODUCT_FP32) if dtype == "float32" else _MIN_PRODUCT
    if rows >= _MIN_ROWS and product >= minimum_product:
        # Eager bias-free BF16 products have no fused bias to offset
        # tape construction. Capture amortizes that cost and keeps the
        # ordinary floor even when K is too small for the adapter route.
        if (dtype == "bfloat16" and bias is None and not transposed_weight
                and product < _MIN_PRODUCT_BF16_NO_BIAS and not _capture_active()):
            return False
        return True
    if dtype == "float32" and rows >= 64 and product >= (1 << 26):
        return _capture_active()
    if dtype in ("bfloat16", "float16") and rows >= 64 and min(cin, cout) >= 8 and product >= (1 << 23):
        # A whole-step capture pays Function/tape construction only once.
        # Short sequence batches and low-rank adapters (e.g. LoRA r=16:
        # 2048 x 1024 x 16 = 2^25) gain 1.3-1.9x on dx/dw from cuBLASLt
        # split-K tuning once replay amortizes the host cost.
        return _capture_active()
    return False


#: The smallest problem the training route takes: rows, and rows x cin x cout.
_MIN_ROWS = 1024
_MIN_PRODUCT = 1 << 28
# Medium FP32 contractions already use vendor GEMMs through ordinary matmul.
# Their device savings do not repay a Python Function and tape on each forward
# and backward. Keep the dedicated route for larger products; the low-precision
# and whole-step capture policies are independent.
_MIN_PRODUCT_FP32 = 1 << 32
_MIN_PRODUCT_BF16_NO_BIAS = 1 << 33



def lt_linear_train_cuda(x, weight, bias=None):
    """`x @ weight.T (+ bias)` for a call that records gradients, its three
    GEMMs picked by timing and its bias gradient folded into the weight
    gradient's where that pays, or None if this cannot serve it.

    cuBLAS's heuristic pick is not the fastest for every shape: Qwen3's MLP
    weight gradients, [1024, 3072] over 2048 rows, ran 219 us against the
    172 of the best of cuBLASLt's candidates, and its 151936-wide output
    projection 8.23 ms against 7.50."""
    if not _supports_training(x, weight, bias):
        return None
    if bias is None:
        out = _LtLinearProduct.apply(x, weight)
        if _capture_active() and _jittor_dtype_name(x.dtype) in ("bfloat16", "float16"):
            out._jt_lt_linear_origin = (
                x, weight, out.var_ptr, tuple(out._saved_storage_version()),
                tuple(x._saved_storage_version()), tuple(weight._saved_storage_version()),
            )
        return out
    cdtype = compute_dtype_name(x, weight)
    if cdtype in ("float32", "bfloat16", "float16") and _capture_tuning(cdtype):
        return _LtLinearProduct(fuse_bias=True)(x, weight, bias)
    return _LtLinearProduct.apply(x, weight, bias) + bias.detach()


@functools.lru_cache(maxsize=64)
def _gate_up_fwd_batched_source(rows, hidden, inter, dtype):
    ct, kt = _LT_TYPES[dtype]
    return f"""
    const float alpha = 1.0f, beta = 0.0f;
    JtLtWorkspace ptr_ws(64);
    void** ptr_buf = reinterpret_cast<void**>(ptr_ws.ptr);
    jt_lt_set_ptr2<<<1, 1, 0, cudaStreamPerThread>>>(
        ptr_buf, in1_p, in2_p, in0_p, in0_p,
        out0_p, reinterpret_cast<{kt}*>(out0_p) + {inter});
    cublasHandle_t h = jittor::cublas_bind_stream();
    CHECK(cublasGemmBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        {inter}, {rows}, {hidden}, &alpha,
        reinterpret_cast<const void* const*>(ptr_buf + 0), {ct}, {hidden},
        reinterpret_cast<const void* const*>(ptr_buf + 2), {ct}, {hidden},
        &beta,
        reinterpret_cast<void* const*>(ptr_buf + 4), {ct}, {2 * inter},
        2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    """


@functools.lru_cache(maxsize=64)
def _gate_up_dx_interleaved_source(rows, hidden, inter, dtype):
    ct, kt = _LT_TYPES[dtype]
    workspace = 32 << 20
    compute_bound = int(rows >= 1024 and min(hidden, inter) >= 1024)
    return f"""
    const int rows = {rows}, cin = {hidden}, cout = {inter};
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    cublasLtHandle_t lt = jt_lt_handle();
    static cublasLtMatmulDesc_t op = nullptr;
    static cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    if (!op) {{
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t ta = CUBLAS_OP_N, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtMatrixLayoutCreate(&la, {ct}, cin, cout, cin);
        cublasLtMatrixLayoutCreate(&lb, {ct}, cout, rows, {2 * inter});
        cublasLtMatrixLayoutCreate(&lc, {ct}, cin, rows, cin);
    }}
    const {kt}* dg_p = reinterpret_cast<const {kt}*>(in0_p);
    const {kt}* du_p = dg_p + cout;
    const void* wg_p = in1_p;
    const void* wu_p = in2_p;

    auto tune_pair = [&](JtLtChoice& choice, const void* w_ptr, const void* g_ptr, float beta_val) {{
        JtLtWorkspace probe({workspace});
        void* ws = probe.ptr;
        size_t wsize = ws ? (size_t){workspace} : 0;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsize, sizeof(wsize));
        const uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red, sizeof(red));
        if (((reinterpret_cast<uintptr_t>(g_ptr) | reinterpret_cast<uintptr_t>(w_ptr)
              | reinterpret_cast<uintptr_t>(out0_p)) & 15u) == 0) {{
            const uint32_t align16 = 16;
            for (auto attr : {{CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                               CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                               CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                               CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}}) {{
                cublasLtMatmulPreferenceSetAttribute(pref, attr, &align16, sizeof(align16));
            }}
        }}
        std::vector<JtLtCandidate> candidates;
        auto add_grp = [&](size_t limit) {{
            if (limit > wsize) return;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit));
            cublasLtMatmulHeuristicResult_t tmp[32];
            int nfound = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 32, tmp, &nfound) == CUBLAS_STATUS_SUCCESS) {{
                for (int i = 0; i < nfound; ++i)
                    jt_lt_add_candidate(candidates, tmp[i], false, limit);
            }}
        }};
        add_grp(wsize);
        add_grp(1 << 20);
        const uint32_t unsplit = CUBLASLT_REDUCTION_SCHEME_NONE;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                &unsplit, sizeof(unsplit)) == CUBLAS_STATUS_SUCCESS) {{
            add_grp(wsize);
        }}
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red, sizeof(red));
        jt_lt_check_algo_plans(lt, op, {ct}, la, lb, lc, candidates, wsize, {2 if compute_bound else 0}, {compute_bound}, false);
        cublasHandle_t h = jittor::cublas_bind_stream();
        size_t selected = jt_lt_tune(candidates.size() + 1, [&](size_t idx) {{
            if (idx == candidates.size())
                return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, cin, rows, cout, &alpha,
                                    w_ptr, {ct}, cin, g_ptr, {ct}, {2 * inter},
                                    &beta_val, out0_p, {ct}, cin, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            const auto& cand = candidates[idx];
            return cublasLtMatmul(lt, op, &alpha, w_ptr, la, g_ptr, lb, &beta_val,
                                  out0_p, lc, out0_p, lc, &cand.result.algo, ws,
                                  cand.result.workspaceSize, cudaStreamPerThread);
        }});
        if (selected < candidates.size()) {{
            choice.algo = candidates[selected].result.algo;
            choice.workspace = candidates[selected].result.workspaceSize;
            choice.usable = true;
        }}
        choice.ready = true;
        cublasLtMatmulPreferenceDestroy(pref);
    }};

    static JtLtChoice c0, c1;
    if (!c0.ready && jt_lt_can_tune()) tune_pair(c0, wg_p, dg_p, beta0);
    if (!c1.ready && jt_lt_can_tune()) tune_pair(c1, wu_p, du_p, beta1);

    if (c0.usable) {{
        JtLtWorkspace ws(c0.workspace);
        CHECK(cublasLtMatmul(lt, op, &alpha, wg_p, la, dg_p, lb, &beta0,
                             out0_p, lc, out0_p, lc, &c0.algo,
                             ws.ptr, ws.ptr ? c0.workspace : 0, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    }} else {{
        cublasHandle_t h = jittor::cublas_bind_stream();
        CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, cin, rows, cout, &alpha,
                           wg_p, {ct}, cin, dg_p, {ct}, {2 * inter},
                           &beta0, out0_p, {ct}, cin, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    }}
    if (c1.usable) {{
        JtLtWorkspace ws(c1.workspace);
        CHECK(cublasLtMatmul(lt, op, &alpha, wu_p, la, du_p, lb, &beta1,
                             out0_p, lc, out0_p, lc, &c1.algo,
                             ws.ptr, ws.ptr ? c1.workspace : 0, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    }} else {{
        cublasHandle_t h = jittor::cublas_bind_stream();
        CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, cin, rows, cout, &alpha,
                           wu_p, {ct}, cin, du_p, {ct}, {2 * inter},
                           &beta1, out0_p, {ct}, cin, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
    }}
    """


def _lt_gate_up_fwd_batched_cuda(x, w_gate, w_up, rows, hidden, inter, dtype):
    get_library_ops("cublas")
    return jt.code(
        [rows, 2 * inter], dtype, [x, w_gate, w_up],
        cuda_header=_WGRAD_HEADER,
        cuda_src=_gate_up_fwd_batched_source(rows, hidden, inter, dtype),
    )


def _lt_gate_up_dx_interleaved_cuda(dgu, w_gate, w_up, out_shape, rows, hidden, inter, dtype):
    get_library_ops("cublas")
    return jt.code(
        list(out_shape), dtype, [dgu, w_gate, w_up],
        cuda_header=_WGRAD_HEADER,
        cuda_src=_gate_up_dx_interleaved_source(rows, hidden, inter, dtype),
    )


def _supports_addmm_training(x, weight, bias):
    return (_capture_active() and isinstance(x, jt.Var) and isinstance(weight, jt.Var)
            and isinstance(bias, jt.Var)
            and len(x.shape) == 2
            and compute_dtype_name(x, weight) in ("float32", "bfloat16", "float16")
            and _supports_training(x, weight, bias, transposed_weight=True))


def lt_addmm_train_cuda(x, weight, bias):
    """Captured addmm with dense [cin, cout] weights and a vector bias."""
    return _LtLinearProduct(transposed_weight=True, fuse_bias=True)(x, weight, bias)


register_kernel("addmm_training", "cuda", lt_addmm_train_cuda,
                dtypes={"float32", "bfloat16", "float16"}, supports=_supports_addmm_training)


def lt_linear_cuda(x, weight, bias):
    """`x @ weight.T + bias` in one kernel, or None if this cannot serve it.

    No reshape on either side. A dense rank-3 activation is already the
    [rows, cin] matrix the GEMM wants, and the output shape is declared
    directly -- flattening and unflattening instead added two operators per
    layer, which on a 128-token prefill cost more than the kernel saved
    (2.90 -> 3.03 ms).
    """
    if not _supports(x, weight, bias):
        return None
    get_library_ops("cublas")
    shape = [int(d) for d in x.shape]
    cout = int(weight.shape[0])
    cin = int(weight.shape[1])
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    # The truth of this op is `linear()`'s answer, so the operands are cast to
    # exactly what the portable path would cast them to and nothing here
    # second-guesses the dtype. Under an autocast scope that is float16 for all
    # three; with no scope it is float32 and the casts are no-ops.
    dtype = compute_dtype_name(x, weight)
    if _jittor_dtype_name(x.dtype) != dtype:
        x = x.cast(dtype)
    if _jittor_dtype_name(weight.dtype) != dtype:
        weight = weight.cast(dtype)
    if _jittor_dtype_name(bias.dtype) != dtype:
        bias = bias.cast(dtype)
    capture = dtype == "float16" and jt.flags.keep_graph == 2
    result = jt.code(shape[:-1] + [cout], dtype, [x, weight, bias],
                     cuda_header=_HEADER, cuda_src=_source(rows, cin, cout, dtype, capture))
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        result = _remember_pure_code(result)
    if jt.flags.no_grad and not jt.flags.amp_reg and rows >= 16:
        from jittor.nn.functional.activation import offer_activation
        def _build_act(act, _x=x, _w=weight, _b=bias, _shape=shape, _rows=rows,
                       _cin=cin, _cout=cout, _dtype=dtype, _cap=capture):
            if act not in ("gelu_tanh", "relu"):
                return None
            out = jt.code(_shape[:-1] + [_cout], _dtype, [_x, _w, _b],
                          cuda_header=_HEADER,
                          cuda_src=_source(_rows, _cin, _cout, _dtype, _cap, act))
            if jt.flags.keep_graph == 2:
                from jittor._runtime.step_capture import _remember_pure_code
                return _remember_pure_code(out)
            return out
        offer_activation(result, _build_act)
    return result


@functools.lru_cache(maxsize=64)
def _strided_row_mul_source(shape, strides):
    cols = int(shape[-1])
    vec_n = cols // 8
    row_size = 1
    indices = ["offset"]
    for dim, stride in reversed(tuple(zip(shape[:-1], strides[:-1]))):
        if dim > 1 and stride:
            indices.append(f"(row / {row_size}LL % {int(dim)}LL) * {int(stride)}LL")
        row_size *= int(dim)
    row_offset_expr = " + ".join(indices)
    return f"""
    __global__ static void jt_mul_strided_row_vec16(
            const in0_type* __restrict__ dense,
            const in1_type* __restrict__ base,
            out0_type* __restrict__ out,
            long long total_vec,
            long long offset) {{
        constexpr int kVecN = {vec_n};
        const uint4* __restrict__ dv = reinterpret_cast<const uint4*>(dense);
        uint4* __restrict__ ov = reinterpret_cast<uint4*>(out);
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < total_vec; idx += (long long)gridDim.x * blockDim.x) {{
            const long long row = idx / kVecN;
            const int col = (int)(idx - row * kVecN);
            const in1_type* __restrict__ sp = base + ({row_offset_expr}) + (long long)col * 8LL;
            uint4 a_raw = dv[idx];
            uint4 b_raw = *reinterpret_cast<const uint4*>(sp);
            uint4 o_raw;
            const in0_type* ap = reinterpret_cast<const in0_type*>(&a_raw);
            const in1_type* bp = reinterpret_cast<const in1_type*>(&b_raw);
            out0_type* op = reinterpret_cast<out0_type*>(&o_raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {{
                op[k] = out0_type(static_cast<float>(ap[k]) * static_cast<float>(bp[k]));
            }}
            ov[idx] = o_raw;
        }}
    }}
    long long total_vec = out0->num / 8;
    long long offset = static_cast<long long>(data["offset"]);
    if (total_vec > 0) {{
        int blocks = (int)std::min<long long>((total_vec + 255) / 256, 65535LL);
        jt_mul_strided_row_vec16<<<blocks, 256, 0, cudaStreamPerThread>>>(
            in0_p, in1_p, out0_p, total_vec, offset);
    }}
    CHECK(0 == cudaGetLastError());
"""


def _attach_strided_row_mul(act_out, shape, dtype):
    cols = int(shape[-1])
    if dtype not in ("bfloat16", "float16") or (cols % 8) != 0:
        return act_out
    shape_t = tuple(int(d) for d in shape)

    def _mul_strided(other, _act=act_out, _shape=shape_t):
        if (jt.flags.keep_graph != 2 or not jt.flags.no_grad or jt.flags.amp_reg
                or not isinstance(other, jt.Var) or other.dtype != _act.dtype
                or tuple(int(d) for d in other.shape) != _shape
                or other._storage_is_contiguous()):
            return None
        from jittor.backends.cuda.kernels.nn.fused_attention_f32_cuda import _dense_storage_layout
        layout = _dense_storage_layout(other)
        if layout is None:
            return None
        base, strides, offset = layout
        if not _on_the_device(_act, base) or not _act._storage_is_contiguous():
            return None
        if (_act._storage_offset() % 8) != 0 or (base._storage_offset() % 8) != 0:
            return None
        if strides[-1] != 1 or (offset % 8) != 0:
            return None
        for dim, stride in zip(_shape[:-1], strides[:-1]):
            if dim > 1 and (stride % 8) != 0:
                return None
        from jittor._runtime.step_capture import _remember_pure_code
        src = _strided_row_mul_source(_shape, strides)
        return _remember_pure_code(
            jt.code(list(_shape), _act.dtype, [_act, base], cuda_src=src,
                    data={"offset": int(offset)}).stop_grad()
        )

    act_out._jt_pointwise_sigmoid_mul = (act_out._saved_storage_version(), _mul_strided)
    return act_out


def lt_linear_capture_cuda(x, weight):
    """Tune bias-free BF16/FP16 projections during CUDA graph capture and offer fused act."""
    if (jt.flags.keep_graph != 2 or not jt.flags.no_grad or jt.flags.amp_reg
            or not jt.flags.use_cuda or not _CUDA_BUILD
            or not isinstance(x, jt.Var) or not isinstance(weight, jt.Var)):
        return None
    from jittor._runtime.step_capture import capture_already_refused
    if capture_already_refused():
        return None
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16") or weight.dtype != x.dtype:
        return None
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        return None
    rows = _rows_of(x)
    cout, cin = map(int, weight.shape)
    # A narrow BF16 projection keeps the 16-row capture threshold. Smaller
    # batches still reach the precompiled GEMV via matmul_transpose.
    if dtype == "bfloat16":
        shared_matmul = 8 <= rows <= 16384 and cout >= 1024
    else:
        # The C++ launcher checks device capability for the 17-32 row tile.
        shared_matmul = _special_regime(rows, cin, cout, dtype) in ("gemv_16f", "gemv_16f_m32")
    product = rows * cin * cout
    min_rows = 8 if shared_matmul else 16
    if rows < min_rows or min(cin, cout) < 128 or product < (1 << 25):
        return None
    if not _on_the_device(x, weight) or any(
            not value._storage_is_contiguous() or value._storage_offset() % 8
            for value in (x, weight)):
        return None
    if get_library_ops("cublas") is None:
        return None

    from jittor._runtime.step_capture import _remember_pure_code
    from jittor.nn.functional.activation import offer_activation

    shape = list(x.shape[:-1]) + [cout]
    mm = _get_cublas_matmul()
    if shared_matmul and mm is not None:
        result = mm(x, weight, False, True, False)
    else:
        source = _gemm_source("fwd", rows, cin, cout, dtype, capture_tuning=True,
                              bf16_inference=True)
        result = _remember_pure_code(
            jt.code(shape, x.dtype, [x, weight], cuda_header=_BIASLESS_HEADER, cuda_src=source))

    def _build_act(act, _x=x, _w=weight, _shape=shape, _rows=rows,
                   _cin=cin, _cout=cout, _dtype=dtype):
        if act not in ("gelu_tanh", "relu"):
            return None
        act_src = _gemm_source("fwd", _rows, _cin, _cout, _dtype, capture_tuning=True,
                               bf16_inference=True, act=act)
        out = _remember_pure_code(
            jt.code(_shape, _x.dtype, [_x, _w], cuda_header=_BIASLESS_HEADER, cuda_src=act_src))
        return _attach_strided_row_mul(out, _shape, _dtype)

    offer_activation(result, _build_act)
    return result


_GATED_ACT_PACKED_SRC = r"""
__device__ __forceinline__ float jt_gated_act_fn(float v) {
    if (%(is_silu)d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        if constexpr (sizeof(in0_type) == 2) return v / (1.0f + __expf(-v));
#endif
        return v / (1.0f + expf(-v));
    }
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (sizeof(in0_type) == 2) {
        float t;
        asm("tanh.approx.f32 %%0, %%1;" : "=f"(t) : "f"(c));
        return 0.5f * v * (1.0f + t);
    }
#endif
    return 0.5f * v * (1.0f + tanhf(c));
}
__global__ static void jt_gated_act_packed_vec16(
        const in0_type* __restrict__ gate_up,
        out0_type* __restrict__ out,
        long long rows) {
    constexpr int kHidden = %(hidden)d;
    constexpr int kVecN = kHidden / 8;
    constexpr int kStrideVec = (2 * kHidden) / 8;
    const long long total_vec = rows * (long long)kVecN;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(gate_up);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(out);
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec; idx += (long long)gridDim.x * blockDim.x) {
        const long long row = idx / kVecN;
        const int col = (int)(idx - row * kVecN);
        const long long base = row * (long long)kStrideVec + col;
        uint4 g_raw = src_v[base];
        uint4 u_raw = src_v[base + kVecN];
        uint4 o_raw;
        const in0_type* gp = reinterpret_cast<const in0_type*>(&g_raw);
        const in0_type* up = reinterpret_cast<const in0_type*>(&u_raw);
        out0_type* op = reinterpret_cast<out0_type*>(&o_raw);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out0_type act_g = out0_type(jt_gated_act_fn(static_cast<float>(gp[k])));
            op[k] = out0_type(static_cast<float>(act_g) * static_cast<float>(up[k]));
        }
        dst_v[idx] = o_raw;
    }
}
__global__ static void jt_gated_act_packed_scalar(
        const in0_type* __restrict__ gate_up,
        out0_type* __restrict__ out,
        long long rows) {
    constexpr int kHidden = %(hidden)d;
    const long long total = rows * (long long)kHidden;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        const long long row = idx / kHidden;
        const int col = (int)(idx - row * kHidden);
        const long long base = row * (long long)(2 * kHidden) + col;
        out0_type act_g = out0_type(jt_gated_act_fn(static_cast<float>(gate_up[base])));
        out[idx] = out0_type(static_cast<float>(act_g) * static_cast<float>(gate_up[base + kHidden]));
    }
}
long long rows = out0->num / %(hidden)d;
if (rows > 0) {
    if (sizeof(in0_type) == 2 && sizeof(out0_type) == 2 && (%(hidden)d %% 8 == 0)
            && ((((size_t)in0_p | (size_t)out0_p) & 15u) == 0)) {
        long long total_vec = rows * (%(hidden)dLL / 8);
        int blocks = (int)std::min<long long>((total_vec + 255) / 256, 65535LL);
        jt_gated_act_packed_vec16<<<blocks, 256, 0, cudaStreamPerThread>>>(in0_p, out0_p, rows);
    } else {
        long long total = out0->num;
        int blocks = (int)std::min<long long>((total + 255) / 256, 65535LL);
        jt_gated_act_packed_scalar<<<blocks, 256, 0, cudaStreamPerThread>>>(in0_p, out0_p, rows);
    }
}
CHECK(0 == cudaGetLastError());
"""

_GATED_ACT_PAIR_SRC = r"""
__device__ __forceinline__ float jt_gated_pair_act_fn(float v) {
    if (%(is_silu)d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        if constexpr (sizeof(in0_type) == 2) return v / (1.0f + __expf(-v));
#endif
        return v / (1.0f + expf(-v));
    }
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if constexpr (sizeof(in0_type) == 2) {
        float t;
        asm("tanh.approx.f32 %%0, %%1;" : "=f"(t) : "f"(c));
        return 0.5f * v * (1.0f + t);
    }
#endif
    return 0.5f * v * (1.0f + tanhf(c));
}
__global__ static void jt_gated_act_pair_vec16(
        const in0_type* __restrict__ gate,
        const in1_type* __restrict__ up,
        out0_type* __restrict__ out,
        long long n) {
    constexpr int VEC = 16 / (int)sizeof(in0_type);
    const long long nvec = n / VEC;
    const uint4* __restrict__ gv = reinterpret_cast<const uint4*>(gate);
    const uint4* __restrict__ uv = reinterpret_cast<const uint4*>(up);
    uint4* __restrict__ ov = reinterpret_cast<uint4*>(out);
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < nvec; idx += (long long)gridDim.x * blockDim.x) {
        uint4 g_raw = gv[idx];
        uint4 u_raw = uv[idx];
        uint4 o_raw;
        const in0_type* gp = reinterpret_cast<const in0_type*>(&g_raw);
        const in1_type* up_e = reinterpret_cast<const in1_type*>(&u_raw);
        out0_type* op = reinterpret_cast<out0_type*>(&o_raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
            out0_type act_g = out0_type(jt_gated_pair_act_fn(static_cast<float>(gp[k])));
            op[k] = out0_type(static_cast<float>(act_g) * static_cast<float>(up_e[k]));
        }
        ov[idx] = o_raw;
    }
    const long long tail = nvec * VEC;
    for (long long i = tail + (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        out0_type act_g = out0_type(jt_gated_pair_act_fn(static_cast<float>(gate[i])));
        out[i] = out0_type(static_cast<float>(act_g) * static_cast<float>(up[i]));
    }
}
__global__ static void jt_gated_act_pair_scalar(
        const in0_type* __restrict__ gate,
        const in1_type* __restrict__ up,
        out0_type* __restrict__ out,
        long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (long long)gridDim.x * blockDim.x) {
        out0_type act_g = out0_type(jt_gated_pair_act_fn(static_cast<float>(gate[i])));
        out[i] = out0_type(static_cast<float>(act_g) * static_cast<float>(up[i]));
    }
}
long long n = out0->num;
if (n > 0) {
    constexpr int VEC = 16 / (int)sizeof(in0_type);
    if (VEC > 1 && n >= VEC
            && ((((size_t)in0_p | (size_t)in1_p | (size_t)out0_p) & 15u) == 0)) {
        int blocks = (int)std::min<long long>(((n / VEC) + 255) / 256, 65535LL);
        jt_gated_act_pair_vec16<<<blocks, 256, 0, cudaStreamPerThread>>>(in0_p, in1_p, out0_p, n);
    } else {
        int blocks = (int)std::min<long long>((n + 255) / 256, 65535LL);
        jt_gated_act_pair_scalar<<<blocks, 256, 0, cudaStreamPerThread>>>(in0_p, in1_p, out0_p, n);
    }
}
CHECK(0 == cudaGetLastError());
"""


@functools.lru_cache(maxsize=64)
def _gated_act_packed_source(hidden, is_silu):
    return _GATED_ACT_PACKED_SRC % {"hidden": int(hidden), "is_silu": int(bool(is_silu))}


@functools.lru_cache(maxsize=8)
def _gated_act_pair_source(is_silu):
    return _GATED_ACT_PAIR_SRC % {"is_silu": int(bool(is_silu))}


# Weak-keyed cache of horizontally packed [W_gate; W_up] weights for no-grad
# CUDA graph capture. Entries are invalidated automatically when either weight
# tensor is garbage-collected, replaced, or mutated (checked via var_ptr and
# _saved_storage_version + StepCapture folded_leaves guards).
import weakref as _weakref
from contextvars import ContextVar as _ContextVar
_GATED_WEIGHT_CACHE = {}
_GATED_PACKED_BYTES = 0
_GATED_MAX_PACK_BYTES = 3 << 30
_GATED_MIN_FREE_BYTES = 2 << 30
_GATED_DISCOVERY = _ContextVar("jittor_gated_mlp_discovery", default=None)
_CUBLAS_MATMUL_FN = None
_EAGER_PACK_CHECK_COUNT = 0
_EAGER_CACHED_FREE_BYTES = 0
_CUDA_INF_CODE = getattr(jt.core, "_cuda_inference_code", None)


def _get_cublas_matmul():
    global _CUBLAS_MATMUL_FN
    fn = _CUBLAS_MATMUL_FN
    if fn is not None:
        return fn
    cublas = get_library_ops("cublas")
    if cublas is None:
        return None
    fn = cublas.cublas_matmul
    _CUBLAS_MATMUL_FN = fn
    return fn


def clear_gated_weight_cache():
    """Release redundant projections at explicit allocator trim boundaries."""
    global _GATED_PACKED_BYTES, _EAGER_PACK_CHECK_COUNT, _EAGER_CACHED_FREE_BYTES
    _GATED_WEIGHT_CACHE.clear()
    _GATED_PACKED_BYTES = 0
    _EAGER_PACK_CHECK_COUNT = 0
    _EAGER_CACHED_FREE_BYTES = 0


def _lookup_or_pack_gate_up_eager(w_gate, w_up):
    """Lookup packed ``[w_gate; w_up]`` or pack lazily once in eager inference."""
    global _GATED_PACKED_BYTES, _EAGER_PACK_CHECK_COUNT, _EAGER_CACHED_FREE_BYTES
    g_ver = w_gate._step_guarded_storage_version()
    u_ver = w_up._step_guarded_storage_version()
    if not (g_ver and u_ver):
        return None
    g_ptr, u_ptr = w_gate.var_ptr, w_up.var_ptr
    cache_key = (id(w_gate), id(w_up))
    cached = _GATED_WEIGHT_CACHE.get(cache_key)
    if cached is not None:
        packed, cg_ptr, cg_ver, cu_ptr, cu_ver, c_bytes = cached
        if cg_ptr == g_ptr and cg_ver == g_ver and cu_ptr == u_ptr and cu_ver == u_ver:
            return packed
        _evict_gated_pack(cache_key, c_bytes)
    need_bytes = (int(w_gate.numel()) + int(w_up.numel())) * 2
    if _GATED_PACKED_BYTES + need_bytes > _GATED_MAX_PACK_BYTES:
        return None
    if _EAGER_PACK_CHECK_COUNT == 0 or _EAGER_CACHED_FREE_BYTES < need_bytes * 2 + _GATED_MIN_FREE_BYTES:
        _EAGER_CACHED_FREE_BYTES = _cuda_free_bytes()
    _EAGER_PACK_CHECK_COUNT = (_EAGER_PACK_CHECK_COUNT + 1) & 31
    # A speculative pack duplicates two live matrices. Leave most of the
    # available headroom for activations and other processes on this device.
    if _EAGER_CACHED_FREE_BYTES < need_bytes * 2 + _GATED_MIN_FREE_BYTES:
        return None
    if (_GATED_PACKED_BYTES + need_bytes) * 8 > _EAGER_CACHED_FREE_BYTES + _GATED_PACKED_BYTES:
        return None
    with jt.no_grad():
        packed = jt.concat([w_gate, w_up], dim=0).stop_grad()
    jt.sync([packed])
    _EAGER_CACHED_FREE_BYTES = max(0, _EAGER_CACHED_FREE_BYTES - need_bytes)
    _GATED_PACKED_BYTES += need_bytes
    _GATED_WEIGHT_CACHE[cache_key] = (packed, g_ptr, g_ver, u_ptr, u_ver, need_bytes)
    try:
        _weakref.finalize(w_gate, _evict_gated_pack, cache_key, need_bytes)
        _weakref.finalize(w_up, _evict_gated_pack, cache_key, need_bytes)
    except TypeError:
        pass
    return packed


def _cuda_free_bytes():
    driver_free = 0
    try:
        import ctypes as _ct
        free_b = _ct.c_size_t(0)
        total_b = _ct.c_size_t(0)
        for name in (None, "libcudart.so.12", "libcudart.so", "libcudart.so.11.0"):
            try:
                lib = _ct.CDLL(name)
                fn = lib.cudaMemGetInfo
            except (OSError, AttributeError):
                continue
            fn.argtypes = [_ct.POINTER(_ct.c_size_t), _ct.POINTER(_ct.c_size_t)]
            fn.restype = _ct.c_int
            if fn(_ct.byref(free_b), _ct.byref(total_b)) == 0 and free_b.value > 0:
                driver_free = int(free_b.value)
                break
    except Exception:
        pass
    pool_unused = 0
    try:
        dev = int(jt.core.current_device())
        reserved = int(jt.core.device_memory_reserved(dev))
        used = int(jt.core.device_memory_used(dev))
        if reserved > used:
            pool_unused = reserved - used
    except Exception:
        pass
    return driver_free + pool_unused


def _evict_gated_pack(cache_key, size_bytes):
    global _GATED_PACKED_BYTES
    entry = _GATED_WEIGHT_CACHE.pop(cache_key, None)
    if entry is not None:
        _GATED_PACKED_BYTES = max(0, _GATED_PACKED_BYTES - size_bytes)


def _lookup_packed_gate_up(w_gate, w_up):
    """Pure lookup during capture (NEVER syncs or mutates the pending graph)."""
    g_ver = w_gate._step_guarded_storage_version()
    u_ver = w_up._step_guarded_storage_version()
    if not (g_ver and u_ver):
        return None
    g_ptr, u_ptr = w_gate.var_ptr, w_up.var_ptr
    cache_key = (id(w_gate), id(w_up))
    cached = _GATED_WEIGHT_CACHE.get(cache_key)
    if cached is not None:
        packed, cg_ptr, cg_ver, cu_ptr, cu_ver, c_bytes = cached
        if cg_ptr == g_ptr and cg_ver == g_ver and cu_ptr == u_ptr and cu_ver == u_ver:
            return packed
        _evict_gated_pack(cache_key, c_bytes)
    return None


def record_gated_mlp_discovery(x, w_gate, w_up, w_down):
    """Record a standard gated MLP's ``(w_gate, w_up)`` pair during warmup discovery.

    Called from C++ module dispatch when an unpublished gated MLP executes its
    very first eager warmup call inside ``parallel_linear_scope`` (before
    ``shortcut()`` activates ``gated_mlp_inference``).
    """
    discovery = _GATED_DISCOVERY.get()
    if discovery is None or jt.flags.keep_graph == 2:
        return
    if not (isinstance(x, jt.Var) and isinstance(w_gate, jt.Var)
            and isinstance(w_up, jt.Var) and isinstance(w_down, jt.Var)):
        return
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("bfloat16", "float16"):
        return
    if any(_jittor_dtype_name(w.dtype) != dtype for w in (w_gate, w_up, w_down)):
        return
    if x.ndim < 2 or w_gate.ndim != 2 or w_up.ndim != 2 or w_down.ndim != 2:
        return
    inter, hidden = int(w_gate.shape[0]), int(w_gate.shape[1])
    if (int(x.shape[-1]) != hidden or int(w_up.shape[0]) != inter or int(w_up.shape[1]) != hidden
            or int(w_down.shape[0]) != hidden or int(w_down.shape[1]) != inter):
        return
    if inter <= 0 or hidden <= 0 or (inter % 8) != 0 or (hidden % 8) != 0:
        return
    if _rows_of(x) < 16:
        return
    if not _on_the_device(x, w_gate, w_up, w_down):
        return
    if any(not v._storage_is_contiguous() or (v._storage_offset() % 8) != 0
           for v in (x, w_gate, w_up, w_down)):
        return
    discovery.append((w_gate, w_up))


def prepack_gated_mlp_weights(pairs):
    """Horizontally pack discovered ``(w_gate, w_up)`` weight pairs BEFORE capture.

    Must only be called outside ``keep_graph == 2`` (e.g. right after warmup
    discovery and ``jt.sync_all()``) so ``jt.sync`` never flushes a live
    capture graph.
    """
    global _GATED_PACKED_BYTES
    if not pairs or jt.flags.keep_graph == 2 or not jt.flags.use_cuda or not _CUDA_BUILD:
        return
    to_sync = []
    pending = []
    seen = set()
    free_bytes = _cuda_free_bytes()
    reserved = 0
    for w_gate, w_up in pairs:
        if not (isinstance(w_gate, jt.Var) and isinstance(w_up, jt.Var)):
            continue
        cache_key = (id(w_gate), id(w_up))
        if cache_key in seen:
            continue
        seen.add(cache_key)
        g_ver = w_gate._step_guarded_storage_version()
        u_ver = w_up._step_guarded_storage_version()
        if not (g_ver and u_ver):
            continue
        g_ptr, u_ptr = w_gate.var_ptr, w_up.var_ptr
        cached = _GATED_WEIGHT_CACHE.get(cache_key)
        if cached is not None:
            packed, cg_ptr, cg_ver, cu_ptr, cu_ver, c_bytes = cached
            if cg_ptr == g_ptr and cg_ver == g_ver and cu_ptr == u_ptr and cu_ver == u_ver:
                continue
            _evict_gated_pack(cache_key, c_bytes)
        need_bytes = (int(w_gate.numel()) + int(w_up.numel())) * (
            2 if _jittor_dtype_name(w_gate.dtype) in ("bfloat16", "float16") else 4
        )
        if _GATED_PACKED_BYTES + reserved + need_bytes > _GATED_MAX_PACK_BYTES:
            continue
        if free_bytes < reserved + need_bytes * 2 + _GATED_MIN_FREE_BYTES:
            continue
        with jt.no_grad():
            packed = jt.concat([w_gate, w_up], dim=0).stop_grad()
        to_sync.append(packed)
        pending.append((cache_key, w_gate, w_up, packed, g_ptr, g_ver, u_ptr, u_ver, need_bytes))
        reserved += need_bytes
    if not to_sync:
        return
    jt.sync(to_sync)
    for cache_key, w_gate, w_up, packed, g_ptr, g_ver, u_ptr, u_ver, need_bytes in pending:
        _GATED_PACKED_BYTES += need_bytes
        _GATED_WEIGHT_CACHE[cache_key] = (packed, g_ptr, g_ver, u_ptr, u_ver, need_bytes)
        try:
            _weakref.finalize(w_gate, _evict_gated_pack, cache_key, need_bytes)
            _weakref.finalize(w_up, _evict_gated_pack, cache_key, need_bytes)
        except TypeError:
            pass


def _dense_matmul_inference(x, weight, *, capture_tune):
    if capture_tune:
        fast = lt_linear_capture_cuda(x, weight)
        if fast is not None:
            return fast
    mm = _get_cublas_matmul()
    if mm is None:
        return None
    return mm(x, weight, False, True, False)


def lt_gated_mlp_cuda(x, w_gate, w_up, w_down, act):
    """Fused no-grad gated MLP: ``down_proj(act(gate_proj(x)) * up_proj(x))``.

    Horizontally packs ``[w_gate; w_up]`` when VRAM headroom permits so gate and
    up execute as a single GEMM followed by a 128-bit vectorized GeGLU/SwiGLU
    kernel, in both CUDA graph capture and eager inference (e.g. dynamic MoE
    experts). Falls back to two biasless GEMMs plus the vectorized pair kernel
    when VRAM is tight.
    """
    if (not jt.flags.no_grad or jt.flags.amp_reg or not jt.flags.use_cuda or not _CUDA_BUILD
            or (act != "silu" and act != "gelu_tanh")):
        return None
    dt_name = _jittor_dtype_name(x.dtype)
    if dt_name != "bfloat16" and dt_name != "float16":
        return None
    if (_jittor_dtype_name(w_gate.dtype) != dt_name
            or _jittor_dtype_name(w_up.dtype) != dt_name
            or _jittor_dtype_name(w_down.dtype) != dt_name):
        return None
    dt = jt.bfloat16 if dt_name == "bfloat16" else jt.float16
    x_shape = x.shape
    wg_shape = w_gate.shape
    wu_shape = w_up.shape
    wd_shape = w_down.shape
    if len(x_shape) < 2 or len(wg_shape) != 2 or len(wu_shape) != 2 or len(wd_shape) != 2:
        return None
    inter = int(wg_shape[0])
    hidden = int(wg_shape[1])
    if (int(x_shape[-1]) != hidden or int(wu_shape[0]) != inter or int(wu_shape[1]) != hidden
            or int(wd_shape[0]) != hidden or int(wd_shape[1]) != inter):
        return None
    if inter <= 0 or hidden <= 0 or (inter & 7) != 0 or (hidden & 7) != 0:
        return None
    if (x.placement_backend != 1 or w_gate.placement_backend != 1
            or w_up.placement_backend != 1 or w_down.placement_backend != 1):
        return None
    dev = x.device_id
    if w_gate.device_id != dev or w_up.device_id != dev or w_down.device_id != dev:
        return None
    if (not x._storage_is_contiguous() or not w_gate._storage_is_contiguous()
            or not w_up._storage_is_contiguous() or not w_down._storage_is_contiguous()):
        return None
    if ((x._storage_offset() | w_gate._storage_offset()
         | w_up._storage_offset() | w_down._storage_offset()) & 7) != 0:
        return None
    mm = _get_cublas_matmul()
    if mm is None:
        return None

    in_capture = jt.flags.keep_graph == 2
    if in_capture:
        from jittor._runtime.step_capture import capture_already_refused
        if capture_already_refused():
            in_capture = False
    is_silu = act == "silu"
    mid_shape = list(x_shape[:-1])
    rows = 1
    for d in mid_shape:
        rows *= int(d)
    if rows <= 0:
        return None
    mid_shape.append(inter)

    if not in_capture and rows >= 16:
        discovery = _GATED_DISCOVERY.get()
        if discovery is not None:
            discovery.append((w_gate, w_up))

    if in_capture:
        w_gate_up = _lookup_packed_gate_up(w_gate, w_up) if rows >= 16 else None
    else:
        w_gate_up = _lookup_or_pack_gate_up_eager(w_gate, w_up)

    if w_gate_up is not None:
        if in_capture:
            from jittor._runtime.step_capture import _remember_folded_leaves, _remember_pure_code
            _remember_folded_leaves([
                (w_gate, w_gate.var_ptr, w_gate._step_guarded_storage_version()),
                (w_up, w_up.var_ptr, w_up._step_guarded_storage_version()),
            ])
            gate_up = _dense_matmul_inference(x, w_gate_up, capture_tune=True)
            if gate_up is not None:
                gated = _remember_pure_code(
                    jt.code(mid_shape, dt, [gate_up],
                            cuda_src=_gated_act_packed_source(inter, is_silu)).stop_grad()
                )
                return _dense_matmul_inference(gated, w_down, capture_tune=True)
        else:
            gate_up = mm(x, w_gate_up, False, True, False)
            src = _gated_act_packed_source(inter, is_silu)
            if _CUDA_INF_CODE is not None:
                gated = _CUDA_INF_CODE(mid_shape, dt, [gate_up], src, "")
            else:
                gated = jt.code(mid_shape, dt, [gate_up], cuda_src=src).stop_grad()
            return mm(gated, w_down, False, True, False)

    if in_capture:
        gate = _dense_matmul_inference(x, w_gate, capture_tune=True)
        up = _dense_matmul_inference(x, w_up, capture_tune=True)
        if gate is None or up is None:
            return None
        from jittor._runtime.step_capture import _remember_pure_code
        gated = _remember_pure_code(
            jt.code(mid_shape, dt, [gate, up],
                    cuda_src=_gated_act_pair_source(is_silu)).stop_grad()
        )
        return _dense_matmul_inference(gated, w_down, capture_tune=True)

    gate = mm(x, w_gate, False, True, False)
    up = mm(x, w_up, False, True, False)
    src = _gated_act_pair_source(is_silu)
    if _CUDA_INF_CODE is not None:
        gated = _CUDA_INF_CODE(mid_shape, dt, [gate, up], src, "")
    else:
        gated = jt.code(mid_shape, dt, [gate, up], cuda_src=src).stop_grad()
    return mm(gated, w_down, False, True, False)


_GATED_MLP_CLASS_CACHE = {}


def is_standard_gated_mlp_class(cls):
    """Return True iff ``cls.forward`` is structurally equivalent to
    ``self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))``."""
    cached = _GATED_MLP_CLASS_CACHE.get(cls)
    if cached is not None:
        return cached
    result = False
    try:
        import ast
        import inspect
        import textwrap
        fn = cls.__dict__.get("forward") or getattr(cls, "forward", None)
        if fn is None or not inspect.isfunction(fn):
            _GATED_MLP_CLASS_CACHE[cls] = False
            return False
        src = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(src)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            _GATED_MLP_CLASS_CACHE[cls] = False
            return False
        fdef = tree.body[0]
        args = fdef.args
        if (args.vararg or args.kwarg or args.kwonlyargs or args.defaults
                or len(args.posonlyargs) + len(args.args) != 2):
            _GATED_MLP_CLASS_CACHE[cls] = False
            return False
        all_args = args.posonlyargs + args.args
        self_name, x_name = all_args[0].arg, all_args[1].arg
        body = fdef.body
        # Strip optional docstring
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        expr = None
        if len(body) == 1 and isinstance(body[0], ast.Return):
            expr = body[0].value
        elif (len(body) == 2 and isinstance(body[0], ast.Assign)
              and len(body[0].targets) == 1
              and isinstance(body[0].targets[0], ast.Name)
              and isinstance(body[1], ast.Return)
              and isinstance(body[1].value, ast.Name)
              and body[1].value.id == body[0].targets[0].id):
            expr = body[0].value

        def _is_self_attr_call(node, attr):
            return (isinstance(node, ast.Call) and not node.keywords
                    and len(node.args) == 1
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == attr
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == self_name)

        def _is_x(node):
            return isinstance(node, ast.Name) and node.id == x_name

        if expr is not None and _is_self_attr_call(expr, "down_proj"):
            inner = expr.args[0]
            if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Mult):
                for a, b in ((inner.left, inner.right), (inner.right, inner.left)):
                    if (_is_self_attr_call(a, "act_fn")
                            and _is_self_attr_call(a.args[0], "gate_proj")
                            and _is_x(a.args[0].args[0])
                            and _is_self_attr_call(b, "up_proj")
                            and _is_x(b.args[0])):
                        result = True
                        break
    except Exception:
        result = False
    _GATED_MLP_CLASS_CACHE[cls] = result
    return result


__all__ = ["lt_linear_cuda", "lt_linear_train_cuda", "lt_linear_wgrad_cuda", "lt_addmm_train_cuda",
           "lt_gated_mlp_cuda", "is_standard_gated_mlp_class", "compute_dtype_name"]
