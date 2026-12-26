"""Broadcast-aware CUDA gather and fused relative-bias masked softmax kernels."""

from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import backend_op, optional_kernel

_BACKEND_CROSS_ENTROPY = backend_op("cross_entropy")
_BACKEND_GATHER = backend_op("gather")
_BACKEND_SOFTMAX = backend_op("softmax")

_CUDA_BACKENDS = ("cuda",)
_GATHER_DTYPES = {"float32", "float16", "bfloat16", "int64", "int32"}

# Lightweight registry of pending last-dim gather outputs so downstream
# masked-softmax kernels can fuse gather + scale + add + masked_fill + softmax
# without materializing intermediate score tensors.
# Keyed by C++ var_ptr (since op._inputs() wraps the same Var* in a fresh
# Python VarHolder) and validated by _saved_storage_version() + pending state.
_PENDING_LAST_DIM_GATHER = {}
_PENDING_LAST_DIM_GATHER_MAX = 16


def _record_pending_gather(out, x, base_idx, meta, out_shape):
    if len(_PENDING_LAST_DIM_GATHER) >= _PENDING_LAST_DIM_GATHER_MAX:
        _PENDING_LAST_DIM_GATHER.pop(next(iter(_PENDING_LAST_DIM_GATHER)))
    # The pending CUDA op already owns both operands. Retaining another
    # holder here pins every score matrix through execution. Autograd's
    # getitem may instead read an expanded view of the index.
    _PENDING_LAST_DIM_GATHER[out.var_ptr] = (
        out.id, out._saved_storage_version(),
        x._saved_storage_version(), base_idx._saved_storage_version(),
        None if out._producer_op() == "code" else (x, base_idx),
        meta,
        out_shape,
    )


def lookup_pending_last_dim_gather(var):
    """Return ``(x, base_idx, idx_outer_stride, out_shape)`` if ``var`` is a live pending gather."""
    if not _PENDING_LAST_DIM_GATHER or var.is_finished:
        return None
    entry = _PENDING_LAST_DIM_GATHER.get(var.var_ptr)
    if entry is None:
        return None
    node_id, ver, x_ver, idx_ver, operands, idx_outer_stride, out_shape = entry
    if var.id != node_id:
        return None
    if operands is None:
        operands = var._inputs()
        if len(operands) != 2:
            return None
    x, base_idx = operands
    if (var._saved_storage_version() != ver
            or x._saved_storage_version() != x_ver
            or base_idx._saved_storage_version() != idx_ver
            or var._producer_op() not in ("code", "getitem", "reindex", "tape")):
        return None
    return x, base_idx, idx_outer_stride, out_shape


def _unwrap_last_dim_index(index):
    """Unwrap broadcast/expand views on ``index`` without materializing them.

    Returns ``(base_idx, idx_outer_stride, idx_row_stride, idx_col_stride)`` where
    ``index`` has logical shape ``(outer, rows, cols)`` (or ``(outer, cols)`` when
    flattened into ``(outer_flat, cols)``). Returns ``None`` if unsupported.

    Specifically optimizes the common broadcast case where leading dims of ``index``
    are broadcast (stride 0), e.g., ``(1, L, L).expand(B*H, L, L)`` or
    ``(B, 1, L, L).expand(B, H, L, L)``.
    """
    out_shape = tuple(int(d) for d in index.shape)
    ndim = len(out_shape)
    if ndim < 2:
        return None
    cols = out_shape[-1]
    if cols <= 0:
        return None

    # Walk single-input broadcast_to / reshape / clone wrappers to find a compact base.
    cur = index
    for _ in range(6):
        if cur._storage_is_contiguous() and tuple(int(d) for d in cur.shape) == out_shape:
            # Fully dense matching shape.
            return cur, cols, 1, 0, 1
        if cur._is_view():
            strides = tuple(int(s) for s in cur._storage_strides())
            if len(strides) == ndim and strides[-1] == 1:
                # Check if trailing dims (ndim-2, ndim-1) are contiguous with row stride == cols
                # and leading dims are either broadcast (stride 0) or contiguous.
                if ndim == 3 and strides[0] == 0 and strides[1] == cols:
                    # (1, R, C) broadcast across dim 0 -> slice [0] is contiguous (R, C)!
                    # Check if underlying base has exact contiguous (R, C) at offset 0.
                    row_slice = cur[0]
                    if row_slice._storage_is_contiguous():
                        # Each outer index o = b * R + r maps to (o % R) * cols + c.
                        return row_slice, cols, 0, out_shape[1], 1
                if ndim == 2 and strides[0] == 0:
                    row_slice = cur[0]
                    if row_slice._storage_is_contiguous():
                        return row_slice, 0, 0, 1, 1
        if not cur.is_finished and cur._producer_op() == "broadcast_to":
            ins = cur._inputs()
            if len(ins) == 1:
                src = ins[0]
                src_shape = tuple(int(d) for d in src.shape)
                if len(src_shape) == ndim and src._storage_is_contiguous():
                    padded = src_shape
                    if padded[-1] == cols:
                        # Common case: leading dim(s) are 1, trailing 2 dims match (R, C).
                        if ndim >= 3 and padded[-2] == out_shape[-2] and all(d == 1 for d in padded[:-2]):
                            return src, cols, 0, out_shape[-2], 1
                        # Case: only last dim matches (1, ..., 1, C).
                        if all(d == 1 for d in padded[:-1]):
                            return src, 0, 0, 1, 1
                        # Case: (B, 1, R, C) -> (B, H, R, C)
                        if (ndim == 4 and padded[0] == out_shape[0] and padded[1] == 1
                                and padded[2] == out_shape[2]):
                            return src, cols, out_shape[1], out_shape[2], 2
        break

    # Fall back to dense contiguous index if non-broadcast strided.
    if index._storage_is_contiguous():
        return index, cols, 1, 0, 1
    return None


_GATHER_FAULT_HEADER = r"""
#include <stdint.h>
#include <stdio.h>
#include <type/fp16_compute.h>
#include "ops/composite/index_bounds.h"
#include <helper_cuda.h>

__device__ __noinline__ static void jt_gather_trap_oob(
        int64_t k, int64_t src_cols, int orig_dim, jittor::IndexFault* fault) {
    if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
        fault->index = k;
        fault->size = src_cols;
        __threadfence_system();
        fault->dim = orig_dim;
        __threadfence_system();
    } else {
        // Another thread may trap before the winning writer publishes dim.
        printf("[jittor] index %lld is out of bounds for dimension %d "
               "with size %lld\n", (long long)k, orig_dim, (long long)src_cols);
    }
    __trap();
}

"""

_GATHER_LAST_DIM_HEADER = _GATHER_FAULT_HEADER + r"""
// Mode 0: dense index (outer, out_cols), idx_off = o * out_cols + c
// Mode 1: broadcast outer over rows_per_group: idx_off = (o % rows_per_group) * row_stride + c
// Mode 2: 4D (B, 1, R, C) -> (B, H, R, C): b = o / (H * R), r = o % R, idx_off = (b * R + r) * out_cols + c
template <typename T, typename IdxT, int MODE, int STRICT_BOUNDS>
__global__ __launch_bounds__(256) static void jt_gather_last_dim_k(
        const T* __restrict__ src,
        const IdxT* __restrict__ idx,
        T* __restrict__ out,
        int64_t outer,
        int64_t src_cols,
        int64_t out_cols,
        int64_t param1,
        int64_t param2,
        int orig_dim,
        jittor::IndexFault* fault) {
    const int64_t total = outer * out_cols;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         tid < total;
         tid += stride) {
        const int64_t o = tid / out_cols;
        const int64_t c = tid - o * out_cols;
        int64_t idx_off;
        if constexpr (MODE == 0) {
            idx_off = tid;
        } else if constexpr (MODE == 1) {
            // param1 = row_stride (out_cols or 0), param2 = rows_per_group (>= 1)
            const int64_t r = (param2 == 1) ? 0 : (o % param2);
            idx_off = r * param1 + c;
        } else {
            // MODE == 2: param1 = H, param2 = R
            const int64_t hr = param1 * param2;
            const int64_t b = o / hr;
            const int64_t r = o % param2;
            idx_off = (b * param2 + r) * out_cols + c;
        }
        int64_t k = static_cast<int64_t>(idx[idx_off]);
        if constexpr (STRICT_BOUNDS) {
            if (k < 0 || k >= src_cols) {
                jt_gather_trap_oob(k, src_cols, orig_dim, fault);
            }
            out[tid] = src[o * src_cols + k];
        } else {
            if (k < 0) k += src_cols;
            out[tid] = (k >= 0 && k < src_cols) ? src[o * src_cols + k] : static_cast<T>(0.0f);
        }
    }
}

template <typename IdxT, int MODE, int STRICT_BOUNDS>
__global__ __launch_bounds__(256) static void jt_gather_last_dim_f32_vec4_k(
        const float* __restrict__ src,
        const IdxT* __restrict__ idx,
        float* __restrict__ out,
        int64_t outer,
        int64_t src_cols,
        int64_t out_cols4,
        int64_t param1,
        int64_t param2,
        int orig_dim,
        jittor::IndexFault* fault) {
    const int64_t total4 = outer * out_cols4;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t out_cols = out_cols4 << 2;
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out);
    for (int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         tid < total4;
         tid += stride) {
        const int64_t o = tid / out_cols4;
        const int64_t c4 = tid - o * out_cols4;
        const int64_t c = c4 << 2;
        int64_t idx_base;
        if constexpr (MODE == 0) {
            idx_base = o * out_cols + c;
        } else if constexpr (MODE == 1) {
            const int64_t r = (param2 == 1) ? 0 : (o % param2);
            idx_base = r * param1 + c;
        } else {
            const int64_t hr = param1 * param2;
            const int64_t b = o / hr;
            const int64_t r = o % param2;
            idx_base = (b * param2 + r) * out_cols + c;
        }
        const float* __restrict__ row_src = src + o * src_cols;
        int64_t k0 = static_cast<int64_t>(idx[idx_base]);
        int64_t k1 = static_cast<int64_t>(idx[idx_base + 1]);
        int64_t k2 = static_cast<int64_t>(idx[idx_base + 2]);
        int64_t k3 = static_cast<int64_t>(idx[idx_base + 3]);
        float4 v;
        if constexpr (STRICT_BOUNDS) {
            if (k0 < 0 || k0 >= src_cols) jt_gather_trap_oob(k0, src_cols, orig_dim, fault);
            if (k1 < 0 || k1 >= src_cols) jt_gather_trap_oob(k1, src_cols, orig_dim, fault);
            if (k2 < 0 || k2 >= src_cols) jt_gather_trap_oob(k2, src_cols, orig_dim, fault);
            if (k3 < 0 || k3 >= src_cols) jt_gather_trap_oob(k3, src_cols, orig_dim, fault);
            v.x = __ldg(row_src + k0);
            v.y = __ldg(row_src + k1);
            v.z = __ldg(row_src + k2);
            v.w = __ldg(row_src + k3);
        } else {
            if (k0 < 0) k0 += src_cols;
            if (k1 < 0) k1 += src_cols;
            if (k2 < 0) k2 += src_cols;
            if (k3 < 0) k3 += src_cols;
            v.x = (k0 >= 0 && k0 < src_cols) ? __ldg(row_src + k0) : 0.0f;
            v.y = (k1 >= 0 && k1 < src_cols) ? __ldg(row_src + k1) : 0.0f;
            v.z = (k2 >= 0 && k2 < src_cols) ? __ldg(row_src + k2) : 0.0f;
            v.w = (k3 >= 0 && k3 < src_cols) ? __ldg(row_src + k3) : 0.0f;
        }
        out4[tid] = v;
    }
}
"""


@lru_cache(maxsize=32)
def _gather_last_dim_src(mode, is_f32, strict_bounds=0):
    sb = 1 if strict_bounds else 0
    vec_branch = f"""
    if ((out_cols & 3) == 0 && (reinterpret_cast<uintptr_t>(out0_p) & 15u) == 0) {{
        const int64_t out_cols4 = out_cols >> 2;
        const int64_t total4 = outer * out_cols4;
        const int blocks = (int)std::min<int64_t>((total4 + 255) / 256, 65535);
        jt_gather_last_dim_f32_vec4_k<in1_type, {mode}, {sb}><<<blocks, 256>>>(
            reinterpret_cast<const float*>(in0_p), in1_p,
            reinterpret_cast<float*>(out0_p),
            outer, src_cols, out_cols4, param1, param2, orig_dim, fault);
        checkCudaErrors(cudaGetLastError());
        return;
    }}
    """ if is_f32 else ""
    fault_expr = "jittor::device_index_fault()" if sb else "nullptr"
    return f"""
    const int64_t outer = (int64_t)data.at("outer");
    const int64_t src_cols = (int64_t)data.at("src_cols");
    const int64_t out_cols = (int64_t)data.at("out_cols");
    const int64_t param1 = (int64_t)data.at("param1");
    const int64_t param2 = (int64_t)data.at("param2");
    const int orig_dim = (int)data.at("dim");
    if (outer <= 0 || out_cols <= 0) return;
    jittor::IndexFault* fault = {fault_expr};
    {vec_branch}
    const int64_t total = outer * out_cols;
    const int blocks = (int)std::min<int64_t>((total + 255) / 256, 65535);
    jt_gather_last_dim_k<in0_type, in1_type, {mode}, {sb}><<<blocks, 256>>>(
        in0_p, in1_p, out0_p, outer, src_cols, out_cols, param1, param2, orig_dim, fault);
    checkCudaErrors(cudaGetLastError());
    """


_SELECTIVE_LOG_SOFTMAX_K_HEADER = _GATHER_FAULT_HEADER + r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>

template <int DTYPE>
__device__ __forceinline__ float jt_sls_load_f32(const void* p, int64_t idx) {
    if constexpr (DTYPE == 0) return static_cast<const float*>(p)[idx];
    else if constexpr (DTYPE == 1) return __half2float(static_cast<const __half*>(p)[idx]);
    else return __bfloat162float(static_cast<const __nv_bfloat16*>(p)[idx]);
}

template <int DTYPE>
__device__ __forceinline__ void jt_sls_store_f32(void* p, int64_t idx, float v) {
    if constexpr (DTYPE == 0) static_cast<float*>(p)[idx] = v;
    else if constexpr (DTYPE == 1) static_cast<__half*>(p)[idx] = __float2half_rn(v);
    else static_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(v);
}

template <bool IS_BF16>
__device__ __forceinline__ void jt_sls_unpack2(uint32_t packed, float& a, float& b) {
    if constexpr (IS_BF16) {
        __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&packed);
        float2 f = __bfloat1622float2(h);
        a = f.x; b = f.y;
    } else {
        __half2 h = *reinterpret_cast<const __half2*>(&packed);
        float2 f = __half22float2(h);
        a = f.x; b = f.y;
    }
}

__device__ __forceinline__ void jt_sls_add1(float& m, float& s, float v) {
    if (isnan(v) || isnan(m) || v == INFINITY) { m = NAN; s = NAN; return; }
    if (v == -INFINITY) return;
    if (s == 0.0f) { m = v; s = 1.0f; }
    else if (v > m) { s = s * ::expf(m - v) + 1.0f; m = v; }
    else { s += ::expf(v - m); }
}

__device__ __forceinline__ void jt_sls_add4(float& m, float& s, float v0, float v1, float v2, float v3) {
    if (isnan(m) || isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) { m = NAN; s = NAN; return; }
    float lm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    if (lm == INFINITY) { m = NAN; s = NAN; return; }
    if (lm > -INFINITY) {
        if (lm > m) { s = (s == 0.0f) ? 0.0f : (s * ::expf(m - lm)); m = lm; }
        s += ::expf(v0 - m) + ::expf(v1 - m) + ::expf(v2 - m) + ::expf(v3 - m);
    }
}

__device__ __forceinline__ void jt_sls_add8(
    float& m, float& s,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if (isnan(m) || isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)
            || isnan(v4) || isnan(v5) || isnan(v6) || isnan(v7)) { m = NAN; s = NAN; return; }
    float lm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                     fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    if (lm == INFINITY) { m = NAN; s = NAN; return; }
    if (lm > -INFINITY) {
        if (lm > m) { s = (s == 0.0f) ? 0.0f : (s * ::expf(m - lm)); m = lm; }
        s += ::expf(v0 - m) + ::expf(v1 - m) + ::expf(v2 - m) + ::expf(v3 - m)
           + ::expf(v4 - m) + ::expf(v5 - m) + ::expf(v6 - m) + ::expf(v7 - m);
    }
}

__device__ __forceinline__ void jt_sls_merge(float& m, float& s, float om, float os) {
    if (isnan(m) || isnan(om)) { m = NAN; s = NAN; return; }
    if (os == 0.0f) return;
    if (s == 0.0f) { m = om; s = os; return; }
    if (m >= om) s += os * ::expf(om - m);
    else { s = os + s * ::expf(m - om); m = om; }
}

template <int DTYPE, typename IdxT, int THREADS, int SAVE_STATS>
__global__ __launch_bounds__(THREADS) static void jt_sls_k_fwd_k(
    const void* __restrict__ xp, const IdxT* __restrict__ idxp,
    void* __restrict__ outp, float* __restrict__ stats_p,
    int64_t N, int64_t C, int64_t K, int orig_dim, jittor::IndexFault* fault
) {
    constexpr int NWARPS = THREADS >> 5;
    __shared__ float sm_m[NWARPS];
    __shared__ float sm_s[NWARPS];
    __shared__ float s_row_m;
    __shared__ float s_row_ls;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t base = row * C;
        float m = -INFINITY, s = 0.0f;
        if constexpr (DTYPE == 0) {
            const float* rx = static_cast<const float*>(xp) + base;
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                int64_t c4 = C >> 2;
                const float4* rx4 = reinterpret_cast<const float4*>(rx);
                for (int64_t i = tid; i < c4; i += THREADS) {
                    float4 v = rx4[i];
                    jt_sls_add4(m, s, v.x, v.y, v.z, v.w);
                }
                for (int64_t c = (c4 << 2) + tid; c < C; c += THREADS) jt_sls_add1(m, s, rx[c]);
            } else {
                for (int64_t c = tid; c < C; c += THREADS) jt_sls_add1(m, s, rx[c]);
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint16_t* rx = static_cast<const uint16_t*>(xp) + base;
            if ((reinterpret_cast<uintptr_t>(rx) & 15u) == 0u) {
                int64_t c8 = C >> 3;
                const uint4* rx8 = reinterpret_cast<const uint4*>(rx);
                for (int64_t i = tid; i < c8; i += THREADS) {
                    uint4 v = rx8[i];
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    jt_sls_unpack2<IS_BF16>(v.x, f0, f1);
                    jt_sls_unpack2<IS_BF16>(v.y, f2, f3);
                    jt_sls_unpack2<IS_BF16>(v.z, f4, f5);
                    jt_sls_unpack2<IS_BF16>(v.w, f6, f7);
                    jt_sls_add8(m, s, f0, f1, f2, f3, f4, f5, f6, f7);
                }
                for (int64_t c = (c8 << 3) + tid; c < C; c += THREADS) {
                    jt_sls_add1(m, s, jt_sls_load_f32<DTYPE>(xp, base + c));
                }
            } else {
                for (int64_t c = tid; c < C; c += THREADS) {
                    jt_sls_add1(m, s, jt_sls_load_f32<DTYPE>(xp, base + c));
                }
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, d);
            float os = __shfl_down_sync(0xffffffffu, s, d);
            jt_sls_merge(m, s, om, os);
        }
        if (lane == 0) { sm_m[wid] = m; sm_s[wid] = s; }
        __syncthreads();
        if (wid == 0) {
            m = (lane < NWARPS) ? sm_m[lane] : -INFINITY;
            s = (lane < NWARPS) ? sm_s[lane] : 0.0f;
            #pragma unroll
            for (int d = NWARPS >> 1; d > 0; d >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, m, d);
                float os = __shfl_down_sync(0xffffffffu, s, d);
                jt_sls_merge(m, s, om, os);
            }
            if (lane == 0) {
                float log_s = (s == 0.0f || isnan(m) || !isfinite(m)) ? NAN : ::logf(s);
                if (isnan(log_s)) m = NAN;
                s_row_m = m;
                s_row_ls = log_s;
                if constexpr (SAVE_STATS) {
                    stats_p[row] = m;
                    stats_p[N + row] = log_s;
                }
            }
        }
        __syncthreads();
        const float rm = s_row_m;
        const float rls = s_row_ls;
        for (int64_t k = tid; k < K; k += THREADS) {
            int64_t t = static_cast<int64_t>(idxp[row * K + k]);
            if (t < 0 || t >= C) {
                jt_gather_trap_oob(t, C, orig_dim, fault);
            }
            float xv = jt_sls_load_f32<DTYPE>(xp, base + t);
            jt_sls_store_f32<DTYPE>(outp, row * K + k, (xv - rm) - rls);
        }
        __syncthreads();
    }
}

"""

_SLS_DTYPE_IDS = {"float32": 0, "float16": 1, "bfloat16": 2}


@lru_cache(maxsize=16)
def _sls_k_fwd_src(dtype_id, save_stats, threads):
    stats_arg = "reinterpret_cast<float*>(out1_p)" if save_stats else "nullptr"
    return f"""
    const int64_t N = (int64_t)data.at("N");
    const int64_t C = (int64_t)data.at("C");
    const int64_t K = (int64_t)data.at("K");
    const int orig_dim = (int)data.at("dim");
    if (N <= 0 || C <= 0 || K <= 0) return;
    const int blocks = (int)std::min<int64_t>(N, 65535);
    jittor::IndexFault* fault = jittor::device_index_fault();
    jt_sls_k_fwd_k<{dtype_id}, in1_type, {threads}, {save_stats}><<<blocks, {threads}>>>(
        in0_p, in1_p, out0_p, {stats_arg}, N, C, K, orig_dim, fault);
    checkCudaErrors(cudaGetLastError());
    """


_ACTIVE_RETAINED_PTRS = None


def _has_grad_observer(v):
    if _ACTIVE_RETAINED_PTRS is not None and v.var_ptr in _ACTIVE_RETAINED_PTRS:
        return True
    if jt.core._any_active_grad_target([v]):
        return True
    if (getattr(v, "_torch_retains_grad", False)
            or getattr(v, "_retains_grad", False)
            or getattr(v, "retains_grad", False)):
        return True
    from jittor._core import hooks as _hooks_mod
    check_fn = getattr(_hooks_mod, "has_registered_grad_hook", None)
    if check_fn is not None and check_fn(v):
        return True
    st = getattr(v, "_jittor_gradient_hooks", None)
    if st is not None:
        hooks_map = getattr(st, "hooks", None)
        if hooks_map is None or bool(hooks_map):
            return True
    return bool(
        getattr(v, "_grad_hooks", None)
        or getattr(v, "_backward_hooks", None)
    )


def _is_lp_grad_observed(lp_ref, lp_id, lp_ptr=0):
    if lp_ptr and jt.core._any_active_grad_target_ptrs([lp_ptr]):
        return True
    if lp_ptr:
        retained = _get_retained_var_ptrs()
        if retained is not None and lp_ptr in retained:
            return True
    from jittor._core import hooks as _hooks_mod
    hooked_ids = getattr(_hooks_mod, "_HOOKED_VAR_IDS", None)
    if hooked_ids is not None and lp_id in hooked_ids:
        return True
    import sys
    ag_mod = sys.modules.get("jittor.compat.torch.autograd")
    if ag_mod is not None:
        is_target = getattr(ag_mod, "is_active_grad_target", None)
        if is_target is not None and is_target(lp_id):
            return True
    lp = lp_ref() if lp_ref is not None else None
    if lp is not None and _has_grad_observer(lp):
        return True
    return False


def _snapshot_storage_ver(v):
    if not isinstance(v, jt.Var):
        return None
    v._resolve_dynamic_layout_if_needed()
    return tuple(v._saved_storage_version())


def _collect_saved_version_checks(*tensors):
    checks = []
    seen = set()
    for t in tensors:
        if not isinstance(t, jt.Var):
            continue
        for cand in (t, t._view_base_object() if t._is_view() else None):
            if isinstance(cand, jt.Var) and cand.id not in seen:
                seen.add(cand.id)
                checks.append((cand, _snapshot_storage_ver(cand)))
    return tuple(checks)


def _assert_saved_versions_intact(checks):
    for t, ver in checks:
        if ver is not None and tuple(t._saved_storage_version()) != ver:
            raise RuntimeError(
                "one of the variables needed for gradient computation "
                "has been modified by an inplace operation"
            )


def _collect_weak_saved_version_checks(*tensors):
    import weakref
    checks = []
    seen = set()
    for t in tensors:
        if not isinstance(t, jt.Var):
            continue
        for cand in (t, t._view_base_object() if t._is_view() else None):
            if isinstance(cand, jt.Var) and cand.id not in seen:
                seen.add(cand.id)
                try:
                    ref = weakref.ref(cand)
                except TypeError:
                    continue
                checks.append((ref, _snapshot_storage_ver(cand)))
    return tuple(checks)


def _assert_weak_saved_versions_intact(checks):
    for ref, ver in checks:
        t = ref()
        if t is not None and ver is not None and tuple(t._saved_storage_version()) != ver:
            raise RuntimeError(
                "one of the variables needed for gradient computation "
                "has been modified by an inplace operation"
            )


class _FusedLogSoftmaxGather(jt.Function):
    """Fused K=1 ``log_softmax(src, -1).gather(-1, idx)`` preserving ``lp`` and ``src`` autograd semantics."""

    def __init__(self, orig_lp, src_orig, out_shape, lp_shape, lp_dtype, idx_orig, idx_flat_orig, src_shape, n, c):
        import weakref
        try:
            self.orig_lp_ref = weakref.ref(orig_lp)
        except TypeError:
            self.orig_lp_ref = None
        self.lp_id = orig_lp.id
        self.lp_ptr = orig_lp.var_ptr
        self.out_shape = tuple(int(d) for d in out_shape)
        self.lp_shape = tuple(int(d) for d in lp_shape)
        self.lp_dtype = lp_dtype
        self.idx_orig = idx_orig
        self.src_shape = tuple(int(d) for d in src_shape)
        self.n = int(n)
        self.c = int(c)
        # PyTorch LogSoftmaxBackward saves lp (not src) and GatherBackward saves idx.
        # Track orig_lp and idx as fatal version checks, and snapshot src_orig separately:
        # when src_orig is mutated in-place after forward, Jittor saved_storage_readers
        # auto-materializes pending lp from pre-mutation src before the overwrite, so
        # grad() can fall back to lp_taped cleanly with zero extra VRAM on the hot path.
        self._saved_ver_checks = _collect_saved_version_checks(
            orig_lp, idx_orig, idx_flat_orig
        )
        self._src_ver_snap = _collect_saved_version_checks(src_orig)

    def execute(self, lp_taped, src_taped, idx_flat):
        self._saved_src = src_taped
        self._idx_flat = idx_flat
        src_leaf = src_taped.detach()
        src_leaf.start_grad()
        ce = _BACKEND_CROSS_ENTROPY(
            src_leaf.reshape((self.n, self.c)),
            idx_flat,
            False, 0, 0, False,
        )
        if ce is None:
            raise RuntimeError("fused cross_entropy kernel unavailable")
        self._ce_out = ce
        self._ce_src_leaf = src_leaf
        return (-ce).reshape(self.out_shape)

    def grad(self, grad_out):
        if grad_out is None:
            return None, None, None
        _assert_saved_versions_intact(self._saved_ver_checks)
        src_mutated = any(
            ver is not None and tuple(t._saved_storage_version()) != ver
            for t, ver in self._src_ver_snap
        )
        if src_mutated or _is_lp_grad_observed(self.orig_lp_ref, self.lp_id, self.lp_ptr):
            g = grad_out if grad_out.dtype == self.lp_dtype else grad_out.cast(self.lp_dtype)
            base_zeros = jt.zeros(self.lp_shape, dtype=self.lp_dtype)
            grad_lp = base_zeros.scatter(-1, self.idx_orig, g)
            return grad_lp, None, None
        import sys
        ag_mod = sys.modules.get("jittor.compat.torch.autograd")
        cg = ag_mod._backward_create_graph.get() if ag_mod is not None else None
        need_graph = (cg is True) or (cg is None and (not jt.flags.no_grad) and grad_out.requires_grad)
        if need_graph:
            # Analytic K=1 VJP ``scatter(0, idx, g) - softmax(src) * g`` keeps full
            # differentiability w.r.t. both ``src`` and ``grad_out`` (even when
            # ``grad_out`` is a constant ones seed under ``create_graph=True``)
            # without calling nested ``jt.grad`` on ``self._saved_src`` (so any
            # tensor hook on ``self._saved_src`` fires exactly once).
            with jt.enable_grad():
                p = _BACKEND_SOFTMAX(self._saved_src, -1, False)
                if p is None:
                    p = jt.nn.softmax(self._saved_src, dim=-1)
                g = grad_out if grad_out.dtype == self._saved_src.dtype else grad_out.cast(self._saved_src.dtype)
                grad_lp = jt.zeros_like(self._saved_src).scatter(-1, self.idx_orig, g)
                g_src = grad_lp - p * g
            return None, g_src, None
        g_flat = -grad_out.reshape((self.n,))
        with jt.enable_grad():
            g_src = jt.grad((self._ce_out * g_flat).sum(), self._ce_src_leaf, retain_graph=True)
        g_src.stop_grad()
        return None, g_src.reshape(self.src_shape), None


def _match_pending_log_softmax_gather(x, dim, index):
    if jt.flags.amp_reg:
        return None
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var)):
        return None
    if x.ndim < 2 or index.ndim != x.ndim or dim != x.ndim - 1:
        return None
    if _dtype_name(x.dtype) not in _SLS_DTYPE_IDS:
        return None
    if _dtype_name(index.dtype) not in ("int64", "int32"):
        return None
    if int(index.numel()) <= 0:
        return None
    k = int(index.shape[-1])
    if k <= 0 or k > 64:
        return None
    for d in range(x.ndim - 1):
        if int(index.shape[d]) != int(x.shape[d]):
            return None
    from jittor.backends.cuda.kernels.nn.softmax_cuda import lookup_pending_log_softmax_with_grad
    src, lp_req_grad = lookup_pending_log_softmax_with_grad(x)
    if src is None:
        return None
    if (src.placement_backend != 1 or index.placement_backend != 1
            or src.device_id != index.device_id or not src._storage_is_contiguous()):
        return None
    need_grad = (not jt.flags.no_grad) and lp_req_grad and (not x.is_stop_grad()) and (not src.is_stop_grad())
    if need_grad:
        import sys
        ag_mod = sys.modules.get("jittor.compat.torch.autograd")
        if ag_mod is not None and ag_mod._backward_create_graph.get() is True:
            return None
    if k > 1 and need_grad:
        return None
    if need_grad and _has_grad_observer(x):
        return None
    return (src, need_grad)


_GATHER_BOUNDS_CHECK_HEADER = _GATHER_FAULT_HEADER + r"""

template <typename IdxT>
__global__ __launch_bounds__(256) static void jt_validate_gather_idx_k(
    const IdxT* __restrict__ inp,
    IdxT* __restrict__ outp,
    int64_t numel,
    int64_t C,
    int orig_dim,
    jittor::IndexFault* fault
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        const IdxT raw = inp[i];
        const int64_t t = static_cast<int64_t>(raw);
        if (t < 0 || t >= C) {
            jt_gather_trap_oob(t, C, orig_dim, fault);
        }
        outp[i] = raw;
    }
}
"""

_GATHER_BOUNDS_CHECK_SRC = """
const int64_t numel = (int64_t)data.at("numel");
const int64_t C = (int64_t)data.at("C");
const int orig_dim = (int)data.at("dim");
if (numel <= 0) return;
const int threads = 256;
const int blocks = (int)std::min<int64_t>((numel + threads - 1) / threads, 65535);
jittor::IndexFault* fault = jittor::device_index_fault();
jt_validate_gather_idx_k<in0_type><<<blocks, threads>>>(
    in0_p, out0_p, numel, C, orig_dim, fault);
checkCudaErrors(cudaGetLastError());
"""


class _AssertIndexVersionOnGrad(jt.Function):
    """Preserve original gather-index storage-version checks when bounds validation copies indices."""

    def __init__(self, idx_orig):
        self._idx_ver_checks = _collect_saved_version_checks(idx_orig)

    def execute(self, y):
        return y

    def grad(self, grad_out):
        _assert_saved_versions_intact(self._idx_ver_checks)
        return grad_out


def _is_torch_tensor(v):
    return isinstance(v, jt.Var) and type(v) is not jt.Var


def _validate_torch_gather_idx(index, c, dim):
    ic = index if index._storage_is_contiguous() else index.contiguous()
    out = jt.code(
        ic.shape,
        ic.dtype,
        [ic],
        data={"numel": int(ic.numel()), "C": int(c), "dim": int(dim)},
        cuda_header=_GATHER_BOUNDS_CHECK_HEADER,
        cuda_src=_GATHER_BOUNDS_CHECK_SRC,
        backend="cuda",
    ).stop_grad()
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
    return out


def _is_pending_log_softmax_gather_cuda(x, dim, index):
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var)):
        return False
    if x.ndim < 2 or index.ndim != x.ndim or dim != x.ndim - 1:
        return False
    if _dtype_name(index.dtype) not in ("int64", "int32"):
        return False
    if int(index.numel()) <= 0:
        return False
    if (x.placement_backend != 1 or index.placement_backend != 1
            or x.device_id != index.device_id):
        return False
    from jittor.backends.cuda.kernels.nn.softmax_cuda import lookup_pending_log_softmax_with_grad
    src, _ = lookup_pending_log_softmax_with_grad(x)
    return src is not None


def _is_torch_cuda_gather_bounds_target(x, dim, index):
    if not (_is_torch_tensor(x) and isinstance(index, jt.Var)):
        return False
    if x.ndim < 1 or index.ndim != x.ndim or dim < 0 or dim >= x.ndim:
        return False
    if _dtype_name(index.dtype) not in ("int64", "int32"):
        return False
    if int(index.numel()) <= 0:
        return False
    if (x.placement_backend != 1 or index.placement_backend != 1
            or x.device_id != index.device_id):
        return False
    return True


def _supports_last_dim_broadcast_gather(x, dim, index):
    if jt.flags.amp_reg:
        return False
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var)):
        return False
    if x.placement_backend != 1 or index.placement_backend != 1 or x.device_id != index.device_id:
        return False
    dname = _dtype_name(x.dtype)
    if _output_requires_grad(x):
        if dname != "float32" or x.ndim != 3 or x.is_finished:
            return False
    elif dname not in _GATHER_DTYPES:
        return False
    if _dtype_name(index.dtype) not in ("int64", "int32"):
        return False
    if x.ndim < 2 or index.ndim != x.ndim or dim != x.ndim - 1:
        return False
    if int(index.numel()) <= 0 or not x._storage_is_contiguous():
        return False
    # Leading dims of index must match x.shape[:-1]
    for d in range(x.ndim - 1):
        if int(index.shape[d]) != int(x.shape[d]):
            return False
    unwrapped = _unwrap_last_dim_index(index)
    if unwrapped is None:
        return False
    _, _, _, rows_per_group, mode_tag = unwrapped
    # Plain contiguous last-dim gathers belong to zero-JIT precompiled fast_gather,
    # except 3D FP32 gathers with out_cols >= 16 which feed downstream DeBERTa
    # relative-bias masked-softmax fusion.
    if mode_tag == 1 and rows_per_group == 0:
        return x.ndim == 3 and _dtype_name(x.dtype) == "float32" and int(index.shape[-1]) >= 16
    return True


def _supports_gather_cuda(x, dim, index):
    if not isinstance(x, jt.Var):
        return False
    if dim < 0:
        dim += x.ndim
    if _is_pending_log_softmax_gather_cuda(x, dim, index):
        return True
    if _is_torch_cuda_gather_bounds_target(x, dim, index):
        return True
    return _supports_last_dim_broadcast_gather(x, dim, index)


@optional_kernel("tensor.gather", _CUDA_BACKENDS, supports=_supports_gather_cuda)
def _gather_last_dim_cuda(x, dim, index):
    # Direct backend calls can bypass the public gather normalizer. Never
    # publish a negative axis to IndexFault (dim == -1 means no fault).
    dim = int(dim)
    if dim < 0:
        dim += x.ndim
    matched = _match_pending_log_softmax_gather(x, dim, index)
    if matched is not None:
        src, need_grad = matched
        k = int(index.shape[-1])
        c = int(src.shape[-1])
        n = int(src.numel()) // c
        if k == 1:
            idx_flat = (index if index._storage_is_contiguous() else index.contiguous()).reshape((n,))
            if not need_grad:
                with jt.no_grad():
                    ce = _BACKEND_CROSS_ENTROPY(
                        src.reshape((n, c)),
                        idx_flat,
                        False, 0, 0, False,
                    )
                if ce is not None:
                    res = (-ce).reshape(index.shape)
                    res.stop_grad()
                    return res
            else:
                fn = _FusedLogSoftmaxGather(
                    orig_lp=x,
                    src_orig=src,
                    out_shape=index.shape,
                    lp_shape=x.shape,
                    lp_dtype=x.dtype,
                    idx_orig=index,
                    idx_flat_orig=idx_flat,
                    src_shape=src.shape,
                    n=n,
                    c=c,
                )
                return fn(x, src, idx_flat)
        if not need_grad:
            xc = src if src._storage_is_contiguous() else src.contiguous()
            ic = index if index._storage_is_contiguous() else index.contiguous()
            dtype_id = _SLS_DTYPE_IDS[_dtype_name(xc.dtype)]
            threads = 512 if c >= 4096 else 256
            return jt.code(
                ic.shape,
                xc.dtype,
                [xc, ic],
                data={"N": int(n), "C": int(c), "K": int(k), "dim": int(dim)},
                cuda_header=_SELECTIVE_LOG_SOFTMAX_K_HEADER,
                cuda_src=_sls_k_fwd_src(dtype_id, 0, threads),
                backend="cuda",
            ).stop_grad()
        return None
    is_pending_ls = _is_pending_log_softmax_gather_cuda(x, dim, index)
    if not is_pending_ls and _supports_last_dim_broadcast_gather(x, dim, index):
        unwrapped = _unwrap_last_dim_index(index)
        if unwrapped is not None:
            base_idx, row_stride, param_h, rows_per_group, mode_tag = unwrapped
            out_shape = tuple(int(d) for d in index.shape)
            src_cols = int(x.shape[-1])
            out_cols = out_shape[-1]
            outer = 1
            for d in out_shape[:-1]:
                outer *= d

            if mode_tag == 1 and rows_per_group == 0:
                mode = 0
                param1 = out_cols
                param2 = 0
            elif mode_tag == 1:
                mode = 1
                param1 = row_stride
                param2 = rows_per_group
            else:
                mode = 2
                param1 = param_h
                param2 = rows_per_group

            is_f32 = _dtype_name(x.dtype) == "float32"
            is_torch = _is_torch_tensor(x)
            if _output_requires_grad(x):
                idx_eff = _validate_torch_gather_idx(index, src_cols, dim) if is_torch else index
                out = x.getitem(('i0', 'i1', idx_eff))
                if is_torch:
                    # The getitem saves the checked copy. Keep the original index
                    # version on the public edge, including expanded index views.
                    out = _AssertIndexVersionOnGrad(index)(out)
                if is_f32 and len(out_shape) == 3 and mode in (0, 1):
                    _record_pending_gather(out, x, base_idx, (mode, param1, param2), out_shape)
                return out
            out = jt.code(
                out_shape,
                x.dtype,
                [x, base_idx],
                data={
                    "outer": int(outer),
                    "src_cols": int(src_cols),
                    "out_cols": int(out_cols),
                    "param1": int(param1),
                    "param2": int(param2),
                    "dim": int(dim),
                },
                cuda_header=_GATHER_LAST_DIM_HEADER,
                cuda_src=_gather_last_dim_src(mode, is_f32, 1 if is_torch else 0),
            ).stop_grad()
            if jt.flags.keep_graph == 2:
                from jittor._runtime.step_capture import _remember_pure_code
                out = _remember_pure_code(out)
            # Record 3D float32 last-dim gathers for downstream relative-bias masked softmax fusion.
            if is_f32 and len(out_shape) == 3 and mode in (0, 1):
                _record_pending_gather(out, x, base_idx, (mode, param1, param2), out_shape)
            return out
    if is_pending_ls or _is_torch_cuda_gather_bounds_target(x, dim, index):
        # Enforce Torch [0, C) gather bounds independently of pending-expression
        # recognition, materialization, dim, index count, dtype, and grad mode.
        idx_checked = _validate_torch_gather_idx(index, int(x.shape[dim]), int(dim))
        same_non_dim = all(
            int(index.shape[a]) == int(x.shape[a]) for a in range(x.ndim) if a != dim
        )
        res = None
        if same_non_dim:
            res = _BACKEND_GATHER(x, idx_checked, dim, 0)
        if res is None:
            indexes = [f"i{i}" for i in range(index.ndim)]
            indexes[dim] = idx_checked
            res = x.getitem(tuple(indexes))
        if (not jt.flags.no_grad) and (not x.is_stop_grad()) and (not res.is_stop_grad()):
            res = _AssertIndexVersionOnGrad(index)(res)
        return res
    return None


# ---------------------------------------------------------------------------
# Fused Relative-Bias Gather + Scale + Add + Masked-Fill + Softmax (FP32 CUDA)
# ---------------------------------------------------------------------------

_FUSED_MASKED_SOFTMAX_HEADER = _GATHER_FAULT_HEADER + r"""
#include <math.h>
#include <stdint.h>

template <int THREADS>
__device__ __forceinline__ float jt_block_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ float smem[NUM_WARPS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < NUM_WARPS) ? smem[lane] : -INFINITY;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, offset));
        }
        smem[0] = wv;
    }
    __syncthreads();
    return smem[0];
}

template <int THREADS>
__device__ __forceinline__ float jt_block_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ float smem[NUM_WARPS];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv += __shfl_xor_sync(0xffffffffu, wv, offset);
        }
        smem[0] = wv;
    }
    __syncthreads();
    return smem[0];
}

template <typename MaskT>
__device__ __forceinline__ bool jt_eval_mask(
        const MaskT* __restrict__ mask,
        int64_t b, int64_t h, int64_t i, int64_t j,
        int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
        bool invert_mask) {
    const bool m = (mask[b * ms0 + h * ms1 + i * ms2 + j * ms3] != MaskT(0));
    return invert_mask ? (!m) : m;
}

template <int THREADS, int MAX_ITEMS, typename MaskT>
__global__ __launch_bounds__(THREADS) static void jt_fused_masked_softmax_f32_k(
        const float* __restrict__ base,
        const MaskT* __restrict__ mask,
        float* __restrict__ out,
        int64_t H, int64_t L,
        int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
        float fill_val,
        bool invert_mask) {
    const int64_t row_id = (int64_t)blockIdx.x;
    const int64_t bh = row_id / L;
    const int64_t i = row_id - bh * L;
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;
    const float* __restrict__ row_in = base + row_id * L;
    float* __restrict__ row_out = out + row_id * L;

    float vals[MAX_ITEMS];
    float local_max = -INFINITY;
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int64_t j = (int64_t)it * THREADS + threadIdx.x;
        if (j < L) {
            const bool is_masked = jt_eval_mask(mask, b, h, i, j, ms0, ms1, ms2, ms3, invert_mask);
            const float v = is_masked ? fill_val : row_in[j];
            vals[it] = v;
            local_max = fmaxf(local_max, v);
        }
    }
    const float row_max = jt_block_max<THREADS>(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int64_t j = (int64_t)it * THREADS + threadIdx.x;
        if (j < L) {
            const float e = expf(vals[it] - row_max);
            vals[it] = e;
            local_sum += e;
        }
    }
    const float inv_sum = 1.0f / jt_block_sum<THREADS>(local_sum);
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int64_t j = (int64_t)it * THREADS + threadIdx.x;
        if (j < L) {
            row_out[j] = vals[it] * inv_sum;
        }
    }
}

// Fused 2-term relative-position gather (c2p + p2c) + scale + base add + masked_fill + softmax.
// Each term can independently be transposed on last 2 dims (T1, T2) and broadcast across BH (B1, B2).
// Scale mode per term: 0 = host float mul, 1 = device ptr mul (*s_p), 2 = device ptr div (/ *s_p).
template <int THREADS, int MAX_ITEMS, typename Idx1T, typename Idx2T, typename MaskT,
          int B1, int T1, int B2, int T2>
__global__ __launch_bounds__(THREADS) static void jt_fused_2gather_masked_softmax_f32_k(
        const float* __restrict__ base,
        const float* __restrict__ raw1,
        const Idx1T* __restrict__ idx1,
        const float* __restrict__ raw2,
        const Idx2T* __restrict__ idx2,
        const MaskT* __restrict__ mask,
        const float* __restrict__ s1_p,
        const float* __restrict__ s2_p,
        float* __restrict__ out,
        int64_t H, int64_t L, int64_t S1, int64_t S2,
        float scale1_host, float scale2_host,
        int s1_mode, int s2_mode,
        int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
        float fill_val,
        bool invert_mask, bool torch_bounds, jittor::IndexFault* fault) {
    const int64_t row_id = (int64_t)blockIdx.x;
    const int64_t bh = row_id / L;
    const int64_t i = row_id - bh * L;
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;
    const float* __restrict__ row_base = base + row_id * L;
    const float* __restrict__ raw1_bh = raw1 + bh * L * S1;
    const float* __restrict__ raw2_bh = raw2 + bh * L * S2;
    const Idx1T* __restrict__ idx1_base = B1 ? idx1 : (idx1 + bh * L * L);
    const Idx2T* __restrict__ idx2_base = B2 ? idx2 : (idx2 + bh * L * L);
    float* __restrict__ row_out = out + row_id * L;
    const float sc1 = (s1_mode == 0) ? scale1_host : __ldg(s1_p);
    const float sc2 = (s2_mode == 0) ? scale2_host : __ldg(s2_p);
    const bool div1 = (s1_mode == 2);
    const bool div2 = (s2_mode == 2);

    float vals[MAX_ITEMS];
    float local_max = -INFINITY;
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int64_t j = (int64_t)it * THREADS + threadIdx.x;
        if (j < L) {
            const bool is_masked = jt_eval_mask(mask, b, h, i, j, ms0, ms1, ms2, ms3, invert_mask);
            const int64_t r1 = T1 ? j : i;
            const int64_t c1 = T1 ? i : j;
            int64_t k1 = static_cast<int64_t>(idx1_base[r1 * L + c1]);
            if (torch_bounds && (k1 < 0 || k1 >= S1)) jt_gather_trap_oob(k1, S1, 2, fault);
            const int64_t r2 = T2 ? j : i;
            const int64_t c2 = T2 ? i : j;
            int64_t k2 = static_cast<int64_t>(idx2_base[r2 * L + c2]);
            if (torch_bounds && (k2 < 0 || k2 >= S2)) jt_gather_trap_oob(k2, S2, 2, fault);
            float v;
            if (is_masked) {
                v = fill_val;
            } else {
                v = row_base[j];
                // Term 1
                if (k1 < 0) k1 += S1;
                const float g1 = (k1 >= 0 && k1 < S1) ? __ldg(raw1_bh + r1 * S1 + k1) : 0.0f;
                const float t1 = div1 ? (g1 / sc1) : (g1 * sc1);
                // Term 2
                if (k2 < 0) k2 += S2;
                const float g2 = (k2 >= 0 && k2 < S2) ? __ldg(raw2_bh + r2 * S2 + k2) : 0.0f;
                const float t2 = div2 ? (g2 / sc2) : (g2 * sc2);
                v = v + (t1 + t2);
            }
            vals[it] = v;
            local_max = fmaxf(local_max, v);
        }
    }
    const float row_max = jt_block_max<THREADS>(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int64_t j = (int64_t)it * THREADS + threadIdx.x;
        if (j < L) {
            const float e = expf(vals[it] - row_max);
            vals[it] = e;
            local_sum += e;
        }
    }
    const float inv_sum = 1.0f / jt_block_sum<THREADS>(local_sum);
    #pragma unroll
    for (int it = 0; it < MAX_ITEMS; ++it) {
        const int64_t j = (int64_t)it * THREADS + threadIdx.x;
        if (j < L) {
            row_out[j] = vals[it] * inv_sum;
        }
    }
}

// Coalesced 16-row tiled variant when Term 1 is row-major (T1=0) and Term 2 is
// transposed (T2=1). Loads 16 adjacent query rows i0..i0+15 simultaneously so
// idx2[j*L + i] and raw2[(bh*L + j)*S2 + pos] are 100% coalesced across threads,
// then performs warp-per-row softmax with zero extra __syncthreads().
template <int MAX_W, typename Idx1T, typename Idx2T, typename MaskT, int B1, int B2>
__global__ __launch_bounds__(256) static void jt_fused_2gather_masked_softmax_tiled_f32_k(
        const float* __restrict__ base,
        const float* __restrict__ raw1,
        const Idx1T* __restrict__ idx1,
        const float* __restrict__ raw2,
        const Idx2T* __restrict__ idx2,
        const MaskT* __restrict__ mask,
        const float* __restrict__ s1_dev,
        const float* __restrict__ s2_dev,
        float* __restrict__ out,
        int64_t H, int64_t L, int64_t S1, int64_t S2,
        float scale1_host, float scale2_host,
        int s1_mode, int s2_mode,
        int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
        float fill_val,
        bool invert_mask, bool torch_bounds, jittor::IndexFault* fault) {
    extern __shared__ float smem[];
    const int64_t n_tiles = (L + 15) >> 4;
    const int64_t bh = (int64_t)blockIdx.x / n_tiles;
    const int64_t tile_id = (int64_t)blockIdx.x - bh * n_tiles;
    const int64_t i0 = tile_id << 4;
    const int64_t rows_in_tile = (i0 + 16 <= L) ? 16 : (L - i0);
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;

    // Phase 1: coalesced transposed Term 2 gather into smem[16][L]
    const int i_off = threadIdx.x & 15;
    const int j_lane = threadIdx.x >> 4;
    const float sc2 = (s2_mode == 0) ? scale2_host : __ldg(s2_dev);
    const bool div2 = (s2_mode == 2);
    const Idx2T* __restrict__ idx2_base = B2 ? idx2 : (idx2 + bh * L * L);
    const float* __restrict__ raw2_bh = raw2 + bh * L * S2;
    if (i_off < rows_in_tile) {
        const int64_t i = i0 + i_off;
        float* __restrict__ smem_row = smem + i_off * L;
        for (int64_t j = j_lane; j < L; j += 16) {
            int64_t k2 = static_cast<int64_t>(idx2_base[j * L + i]);
            if (torch_bounds && (k2 < 0 || k2 >= S2)) jt_gather_trap_oob(k2, S2, 2, fault);
            if (k2 < 0) k2 += S2;
            const float g2 = (k2 >= 0 && k2 < S2) ? __ldg(raw2_bh + j * S2 + k2) : 0.0f;
            smem_row[j] = div2 ? (g2 / sc2) : (g2 * sc2);
        }
    }
    __syncthreads();

    // Phase 2: warp-per-row base + Term 1 + smem_row + masked softmax
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float sc1 = (s1_mode == 0) ? scale1_host : __ldg(s1_dev);
    const bool div1 = (s1_mode == 2);
    const Idx1T* __restrict__ idx1_base = B1 ? idx1 : (idx1 + bh * L * L);
    const float* __restrict__ raw1_bh = raw1 + bh * L * S1;

    for (int64_t r = warp; r < rows_in_tile; r += 8) {
        const int64_t i = i0 + r;
        const int64_t row_id = bh * L + i;
        const float* __restrict__ row_base = base + row_id * L;
        const Idx1T* __restrict__ idx1_row = idx1_base + i * L;
        const float* __restrict__ raw1_row = raw1_bh + i * S1;
        const float* __restrict__ smem_row = smem + r * L;
        float* __restrict__ row_out = out + row_id * L;

        float vals[MAX_W];
        float local_max = -INFINITY;
        #pragma unroll
        for (int it = 0; it < MAX_W; ++it) {
            const int64_t j = (int64_t)it * 32 + lane;
            if (j < L) {
                const bool is_masked = jt_eval_mask(mask, b, h, i, j, ms0, ms1, ms2, ms3, invert_mask);
                int64_t k1 = static_cast<int64_t>(idx1_row[j]);
                if (torch_bounds && (k1 < 0 || k1 >= S1)) jt_gather_trap_oob(k1, S1, 2, fault);
                float v;
                if (is_masked) {
                    v = fill_val;
                } else {
                    if (k1 < 0) k1 += S1;
                    const float g1 = (k1 >= 0 && k1 < S1) ? __ldg(raw1_row + k1) : 0.0f;
                    const float t1 = div1 ? (g1 / sc1) : (g1 * sc1);
                    v = row_base[j] + (t1 + smem_row[j]);
                }
                vals[it] = v;
                local_max = fmaxf(local_max, v);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        }
        float local_sum = 0.0f;
        #pragma unroll
        for (int it = 0; it < MAX_W; ++it) {
            const int64_t j = (int64_t)it * 32 + lane;
            if (j < L) {
                const float e = expf(vals[it] - local_max);
                vals[it] = e;
                local_sum += e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
        }
        const float inv_sum = 1.0f / local_sum;
        #pragma unroll
        for (int it = 0; it < MAX_W; ++it) {
            const int64_t j = (int64_t)it * 32 + lane;
            if (j < L) {
                row_out[j] = vals[it] * inv_sum;
            }
        }
    }
}
"""


def _apply_scalar_cast(val, dst_dt):
    import math
    import numpy as np
    if dst_dt == "float64":
        out = float(val)
    elif dst_dt == "float32":
        out = float(np.float32(val))
    elif dst_dt == "bool":
        out = 1.0 if val != 0.0 else 0.0
    elif dst_dt == "int32":
        if not (-2147483648.0 <= val <= 2147483647.0):
            return None
        out = float(int(val))
    elif dst_dt == "int64":
        if not (-9007199254740992.0 <= val <= 9007199254740992.0):
            return None
        out = float(int(val))
    elif dst_dt == "int16":
        if not (-32768.0 <= val <= 32767.0):
            return None
        out = float(int(val))
    elif dst_dt == "int8":
        if not (-128.0 <= val <= 127.0):
            return None
        out = float(int(val))
    elif dst_dt == "uint8":
        if not (0.0 <= val <= 255.0):
            return None
        out = float(int(val))
    else:
        return None
    return out if math.isfinite(out) else None


def _try_eval_const_scalar(v, depth=0):
    """Evaluate a pure input-independent host scalar expression without GPU sync."""
    if depth > 6 or not isinstance(v, jt.Var):
        return None
    val = jt.core._pending_host_scalar(v)
    if val is not None:
        return float(val)
    if v.is_finished:
        # Never freeze a finished mutable tensor into a host literal.
        return None
    op = v._producer_op()
    ins = v._inputs()
    if op in ("broadcast_to", "clone", "reshape") and len(ins) == 1:
        return _try_eval_const_scalar(ins[0], depth + 1)
    if op == "unary.cast" and len(ins) == 1:
        inner = _try_eval_const_scalar(ins[0], depth + 1)
        if inner is None:
            return None
        return _apply_scalar_cast(inner, _dtype_name(v.dtype))
    if v.numel() != 1:
        return None
    if op == "unary.sqrt" and len(ins) == 1:
        x = _try_eval_const_scalar(ins[0], depth + 1)
        if x is not None and x > 0.0:
            import math
            return math.sqrt(x)
        return None
    if op in ("binary.multiply", "binary.divide", "binary.add", "binary.subtract") and len(ins) == 2:
        a = _try_eval_const_scalar(ins[0], depth + 1)
        b = _try_eval_const_scalar(ins[1], depth + 1)
        if a is None or b is None:
            return None
        if op == "binary.multiply":
            return a * b
        if op == "binary.divide":
            return (a / b) if b != 0.0 else None
        if op == "binary.add":
            return a + b
        if op == "binary.subtract":
            return a - b
    return None


def _unwrap_single_op(v, ops=("broadcast_to", "reshape", "clone")):
    cur = v
    for _ in range(6):
        if cur.is_finished:
            break
        if cur._producer_op() in ops:
            ins = cur._inputs()
            if len(ins) == 1:
                cur = ins[0]
                continue
        break
    return cur


def _unwrap_mask_source(cond, target_shape, device_id):
    """Unwrap broadcast / logical_not / cast on a 4D attention mask."""
    cur = _unwrap_single_op(cond, ("broadcast_to", "clone"))
    invert = False
    for _ in range(4):
        if cur.is_finished:
            break
        op = cur._producer_op()
        ins = cur._inputs()
        if op == "unary.logical_not" and len(ins) == 1:
            invert = not invert
            cur = _unwrap_single_op(ins[0], ("broadcast_to", "clone"))
            continue
        if op == "unary.cast" and len(ins) == 1:
            src_dt = _dtype_name(ins[0].dtype)
            dst_dt = _dtype_name(cur.dtype)
            # Only peel casts that preserve zero vs non-zero truthiness
            # (never peel narrowing int64 -> int32).
            if (src_dt in ("bool", "int32", "int64")
                    and (dst_dt == "bool" or src_dt == "bool"
                         or src_dt == dst_dt
                         or (src_dt == "int32" and dst_dt == "int64"))):
                cur = _unwrap_single_op(ins[0], ("broadcast_to", "clone"))
                continue
        break
    if (cur.placement_backend != 1 or cur.device_id != device_id
            or _dtype_name(cur.dtype) not in ("bool", "int32", "int64")
            or not cur._storage_is_contiguous()):
        return None
    mshape = tuple(int(d) for d in cur.shape)
    if len(mshape) > 4:
        return None
    padded = (1,) * (4 - len(mshape)) + mshape
    for d_m, d_t in zip(padded, target_shape):
        if d_m != 1 and d_m != d_t:
            return None
    # Compute dense element strides for padded 4D shape, with 0 for broadcast dims.
    raw_strides = [0, 0, 0, 0]
    acc = 1
    for axis in range(3, -1, -1):
        raw_strides[axis] = 0 if padded[axis] == 1 else acc
        acc *= padded[axis]
    return cur, tuple(raw_strides), invert


def _unwrap_device_f32_scalar(v, device_id):
    """Unwrap broadcast/reshape/clone to a 1-element dense FP32 CUDA Var if possible."""
    cur = _unwrap_single_op(v, ("broadcast_to", "reshape", "clone"))
    if (isinstance(cur, jt.Var) and cur.numel() == 1
            and cur.placement_backend == 1 and cur.device_id == device_id
            and _dtype_name(cur.dtype) == "float32"
            and cur._storage_is_contiguous()):
        return cur
    return None


def _extract_scaled_gather_term(term, expected_3d_shape, device_id):
    """Match ``gather(raw, -1, idx)[.transpose(-1, -2)] / scale`` (or ``* scale``)."""
    cur = term
    s_mode = 0
    scale_host = 1.0
    scale_var = None
    if not cur.is_finished and cur._producer_op() in ("binary.divide", "binary.multiply"):
        op = cur._producer_op()
        ins = cur._inputs()
        if len(ins) == 2:
            s_r = _try_eval_const_scalar(ins[1])
            s_l = None if s_r is not None else _try_eval_const_scalar(ins[0])
            if s_r is not None:
                if op == "binary.divide":
                    if s_r == 0.0:
                        return None
                    scale_host = 1.0 / s_r
                else:
                    scale_host = s_r
                cur = ins[0]
            elif s_l is not None and op == "binary.multiply":
                scale_host = s_l
                cur = ins[1]
            else:
                dv_r = _unwrap_device_f32_scalar(ins[1], device_id)
                dv_l = None if dv_r is not None else _unwrap_device_f32_scalar(ins[0], device_id)
                if dv_r is not None:
                    s_mode = 2 if op == "binary.divide" else 1
                    scale_var = dv_r
                    cur = ins[0]
                elif dv_l is not None and op == "binary.multiply":
                    s_mode = 1
                    scale_var = dv_l
                    cur = ins[1]
                else:
                    return None

    transposed = False
    cur = _unwrap_single_op(cur, ("clone",))
    # Check physical last-2 transpose view or pending transpose op.
    is_t_fn = getattr(cur, "_is_last2_transpose_view", None)
    if is_t_fn is not None and is_t_fn():
        base_g = cur._transpose_view_base()
        if base_g is not None:
            cur = base_g
            transposed = True
    elif (not cur.is_finished and cur._producer_op() == "transpose"
            and tuple(int(a) for a in cur._producer_transpose_axes()) == (0, 2, 1)):
        ins = cur._inputs()
        if len(ins) == 1 and tuple(int(d) for d in ins[0].shape) == expected_3d_shape:
            # Verify last-2 transpose only when square (L == L) and lookup succeeds.
            if lookup_pending_last_dim_gather(ins[0]) is not None:
                cur = ins[0]
                transposed = True

    info = lookup_pending_last_dim_gather(cur)
    if info is None:
        return None
    raw, base_idx, (mode, param1, param2), g_shape = info
    if g_shape != expected_3d_shape:
        return None
    if raw.placement_backend != 1 or raw.device_id != device_id or not raw._storage_is_contiguous():
        return None
    if base_idx.placement_backend != 1 or base_idx.device_id != device_id or not base_idx._storage_is_contiguous():
        return None
    L = expected_3d_shape[1]
    if expected_3d_shape[2] != L:
        return None
    if mode == 0:
        bcast = 0
    elif mode == 1 and param1 == L and param2 == L:
        bcast = 1
    else:
        return None
    return raw, base_idx, bcast, int(transposed), s_mode, float(scale_host), scale_var


def _collect_add_leaves(v, leaves, depth=0):
    if depth <= 6 and not v.is_finished:
        op = v._producer_op()
        ins = v._inputs()
        if op == "binary.add" and len(ins) == 2:
            _collect_add_leaves(ins[0], leaves, depth + 1)
            _collect_add_leaves(ins[1], leaves, depth + 1)
            return
        if op == "write_back" and len(ins) == 2:
            _collect_add_leaves(ins[1], leaves, depth + 1)
            return
        if op in ("clone", "reshape") and len(ins) == 1:
            _collect_add_leaves(ins[0], leaves, depth + 1)
            return
    leaves.append(v)


def _choose_softmax_launch(L):
    if L <= 128:
        threads = 128
    elif L <= 512:
        threads = 128
    else:
        threads = 256
    max_items = (L + threads - 1) // threads
    return threads, max_items


@lru_cache(maxsize=64)
def _fused_masked_softmax_src(threads, max_items):
    return f"""
    const int64_t H = (int64_t)data.at("H");
    const int64_t L = (int64_t)data.at("L");
    const int64_t rows = (int64_t)data.at("rows");
    const int64_t ms0 = (int64_t)data.at("ms0");
    const int64_t ms1 = (int64_t)data.at("ms1");
    const int64_t ms2 = (int64_t)data.at("ms2");
    const int64_t ms3 = (int64_t)data.at("ms3");
    const float fill_val = (float)data.at("fill_val");
    const bool invert_mask = ((int64_t)data.at("invert_mask")) != 0;
    if (rows <= 0 || L <= 0) return;
    jt_fused_masked_softmax_f32_k<{threads}, {max_items}, in1_type><<<(int)rows, {threads}, 0, cudaStreamPerThread>>>(
        in0_p, in1_p, out0_p, H, L, ms0, ms1, ms2, ms3, fill_val, invert_mask);
    checkCudaErrors(cudaGetLastError());
    """


@lru_cache(maxsize=64)
def _fused_2gather_masked_softmax_tiled_src(max_w, b1, b2):
    return f"""
    const int64_t H = (int64_t)data.at("H");
    const int64_t L = (int64_t)data.at("L");
    const int64_t S1 = (int64_t)data.at("S1");
    const int64_t S2 = (int64_t)data.at("S2");
    const int64_t bh_total = (int64_t)data.at("rows") / L;
    const float scale1_host = (float)data.at("scale1_host");
    const float scale2_host = (float)data.at("scale2_host");
    const int s1_mode = (int)data.at("s1_mode");
    const int s2_mode = (int)data.at("s2_mode");
    const int64_t ms0 = (int64_t)data.at("ms0");
    const int64_t ms1 = (int64_t)data.at("ms1");
    const int64_t ms2 = (int64_t)data.at("ms2");
    const int64_t ms3 = (int64_t)data.at("ms3");
    const float fill_val = (float)data.at("fill_val");
    const bool invert_mask = ((int64_t)data.at("invert_mask")) != 0;
    if (bh_total <= 0 || L <= 0) return;
    const int64_t n_tiles = (L + 15) >> 4;
    const int blocks = (int)(bh_total * n_tiles);
    const size_t smem_bytes = (size_t)(16 * L) * sizeof(float);
    jt_fused_2gather_masked_softmax_tiled_f32_k<{max_w}, in2_type, in4_type, in5_type, {b1}, {b2}><<<blocks, 256, smem_bytes, cudaStreamPerThread>>>(
        in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, out0_p,
        H, L, S1, S2, scale1_host, scale2_host, s1_mode, s2_mode, ms0, ms1, ms2, ms3, fill_val, invert_mask,
        data.at("torch_bounds") != 0, data.at("torch_bounds") ? jittor::device_index_fault() : nullptr);
    checkCudaErrors(cudaGetLastError());
    """


@lru_cache(maxsize=64)
def _fused_2gather_masked_softmax_src(threads, max_items, b1, t1, b2, t2):
    return f"""
    const int64_t H = (int64_t)data.at("H");
    const int64_t L = (int64_t)data.at("L");
    const int64_t S1 = (int64_t)data.at("S1");
    const int64_t S2 = (int64_t)data.at("S2");
    const int64_t rows = (int64_t)data.at("rows");
    const float scale1_host = (float)data.at("scale1_host");
    const float scale2_host = (float)data.at("scale2_host");
    const int s1_mode = (int)data.at("s1_mode");
    const int s2_mode = (int)data.at("s2_mode");
    const int64_t ms0 = (int64_t)data.at("ms0");
    const int64_t ms1 = (int64_t)data.at("ms1");
    const int64_t ms2 = (int64_t)data.at("ms2");
    const int64_t ms3 = (int64_t)data.at("ms3");
    const float fill_val = (float)data.at("fill_val");
    const bool invert_mask = ((int64_t)data.at("invert_mask")) != 0;
    if (rows <= 0 || L <= 0) return;
    jt_fused_2gather_masked_softmax_f32_k<{threads}, {max_items}, in2_type, in4_type, in5_type, {b1}, {t1}, {b2}, {t2}><<<(int)rows, {threads}, 0, cudaStreamPerThread>>>(
        in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p, out0_p,
        H, L, S1, S2, scale1_host, scale2_host, s1_mode, s2_mode, ms0, ms1, ms2, ms3, fill_val, invert_mask,
        data.at("torch_bounds") != 0, data.at("torch_bounds") ? jittor::device_index_fault() : nullptr);
    checkCudaErrors(cudaGetLastError());
    """


def try_fused_masked_gather_softmax(a):
    """Fuse ``softmax(masked_fill(scores [+ gather_bias_terms], mask, fill), dim=-1)`` on FP32 CUDA."""
    if (not jt.flags.no_grad or jt.flags.amp_reg or a.is_finished
            or a.placement_backend != 1 or _dtype_name(a.dtype) != "float32"
            or a.ndim != 4):
        return None
    if a._producer_op() != "ternary":
        return None
    shape = tuple(int(d) for d in a.shape)
    B, H, L, L2 = shape
    if B <= 0 or H <= 0 or L <= 0 or L2 != L or L < 16 or L > 2048:
        return None
    rows = B * H * L
    if rows > 65535:
        return None
    ins = a._inputs()
    if len(ins) != 3:
        return None
    cond, true_val, false_val = ins
    fill_val = _try_eval_const_scalar(true_val)
    if fill_val is None:
        return None
    device_id = a.device_id
    mask_info = _unwrap_mask_source(cond, shape, device_id)
    if mask_info is None:
        return None
    mask_var, (ms0, ms1, ms2, ms3), invert_mask = mask_info
    threads, max_items = _choose_softmax_launch(L)

    # Unwrap clone / reshape / view from (B*H, L, L) -> (B, H, L, L) on scores.
    scores = _unwrap_single_op(false_val, ("clone", "reshape"))
    if scores._is_view() and scores._storage_is_contiguous() and int(scores._storage_offset()) == 0:
        vbase = scores._view_base_object()
        if vbase is not None and tuple(int(d) for d in vbase.shape) == (B * H, L, L):
            scores = vbase
    scores = _unwrap_single_op(scores, ("clone", "reshape"))

    # Try matching 2-term gather relative-position bias tree: base + g1*s1 + g2*s2.
    if (_PENDING_LAST_DIM_GATHER and tuple(int(d) for d in scores.shape) == (B * H, L, L)
            and not scores.is_finished and scores._producer_op() == "binary.add"):
        leaves = []
        _collect_add_leaves(scores, leaves)
        gather_terms = []
        base_terms = []
        ok = True
        for leaf in leaves:
            s_const = _try_eval_const_scalar(leaf)
            if s_const is not None and s_const == 0.0:
                continue
            g = _extract_scaled_gather_term(leaf, (B * H, L, L), device_id)
            if g is not None:
                gather_terms.append(g)
            else:
                base_terms.append(leaf)
        if ok and len(base_terms) == 1 and len(gather_terms) == 2:
            base = base_terms[0]
            if (base.placement_backend == 1 and base.device_id == device_id
                    and _dtype_name(base.dtype) == "float32"
                    and tuple(int(d) for d in base.shape) == (B * H, L, L)
                    and base._storage_is_contiguous()):
                (raw1, idx1, b1, t1, s1_mode, s1_host, s1_var), (raw2, idx2, b2, t2, s2_mode, s2_host, s2_var) = gather_terms
                if t1 == 1 and t2 == 0:
                    (raw1, idx1, b1, t1, s1_mode, s1_host, s1_var), (raw2, idx2, b2, t2, s2_mode, s2_host, s2_var) = (
                        (raw2, idx2, b2, t2, s2_mode, s2_host, s2_var),
                        (raw1, idx1, b1, t1, s1_mode, s1_host, s1_var),
                    )
                s1_in = s1_var if s1_var is not None else base
                s2_in = s2_var if s2_var is not None else base
                if t1 == 0 and t2 == 1 and L <= 512:
                    max_w = (L + 31) // 32
                    kernel_src = _fused_2gather_masked_softmax_tiled_src(max_w, b1, b2)
                else:
                    kernel_src = _fused_2gather_masked_softmax_src(threads, max_items, b1, t1, b2, t2)
                out = jt.code(
                    shape,
                    "float32",
                    [base, raw1, idx1, raw2, idx2, mask_var, s1_in, s2_in],
                    data={
                        "H": int(H), "L": int(L),
                        "S1": int(raw1.shape[-1]), "S2": int(raw2.shape[-1]),
                        "torch_bounds": int(_is_torch_tensor(a)),
                        "rows": int(rows),
                        "scale1_host": float(s1_host), "scale2_host": float(s2_host),
                        "s1_mode": int(s1_mode), "s2_mode": int(s2_mode),
                        "ms0": int(ms0), "ms1": int(ms1), "ms2": int(ms2), "ms3": int(ms3),
                        "fill_val": float(fill_val),
                        "invert_mask": int(bool(invert_mask)),
                    },
                    cuda_header=_FUSED_MASKED_SOFTMAX_HEADER,
                    cuda_src=kernel_src,
                ).stop_grad()
                if jt.flags.keep_graph == 2:
                    from jittor._runtime.step_capture import _remember_pure_code
                    out = _remember_pure_code(out)
                return out

    # General fallback: fuse masked_fill + softmax into 1 kernel whenever false_val is dense FP32.
    if (false_val.placement_backend == 1 and false_val.device_id == device_id
            and _dtype_name(false_val.dtype) == "float32"
            and false_val._storage_is_contiguous()):
        out = jt.code(
            shape,
            "float32",
            [false_val, mask_var],
            data={
                "H": int(H), "L": int(L), "rows": int(rows),
                "ms0": int(ms0), "ms1": int(ms1), "ms2": int(ms2), "ms3": int(ms3),
                "fill_val": float(fill_val),
                "invert_mask": int(bool(invert_mask)),
            },
            cuda_header=_FUSED_MASKED_SOFTMAX_HEADER,
            cuda_src=_fused_masked_softmax_src(threads, max_items),
        ).stop_grad()
        if jt.flags.keep_graph == 2:
            from jittor._runtime.step_capture import _remember_pure_code
            out = _remember_pure_code(out)
        return out
    return None


# ---------------------------------------------------------------------------
# Fused Training 2-BMM Relative-Bias Gather + Optional C2C BMM + Masked Softmax
# Eliminates materializing (BH, L, S) relative-position score tables, batch
# repeat copies/reduces, and uncoalesced gather backward scatters.
# ---------------------------------------------------------------------------

_FUSED_2BMM_TRAIN_HEADER = '#include "core/executor.h"\n' + _FUSED_MASKED_SOFTMAX_HEADER + r"""
template <int SUB, int FUSE_C2C, int B1_SH, int B2_SH, int IB1, int IB2,
          typename Idx1T, typename Idx2T, typename MaskT>
__global__ __launch_bounds__(128, 4) static void jt_fused_2bmm_gather_masked_softmax_fwd_k(
        const float* __restrict__ A1,
        const float* __restrict__ B1,
        const Idx1T* __restrict__ idx1,
        const float* __restrict__ A2,
        const float* __restrict__ B2,
        const Idx2T* __restrict__ idx2,
        const MaskT* __restrict__ mask,
        const float* __restrict__ base,
        const float* __restrict__ s0_p,
        const float* __restrict__ s1_p,
        const float* __restrict__ s2_p,
        float* __restrict__ out,
        int H, int L, int D4, int S1, int S2,
        float s0_host, float s1_host, float s2_host,
        int s0_mode, int s1_mode, int s2_mode,
        int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
        float fill_val,
        bool invert_mask, bool torch_bounds, jittor::IndexFault* fault) {
    constexpr int COLS_PER_BLK = 128 / SUB;
    const int tid = threadIdx.x;
    const int lane = tid & (SUB - 1);
    const int col_grp = tid / SUB;

    const int64_t row_id = (int64_t)blockIdx.x;
    const int64_t bh = row_id / L;
    const int i = (int)(row_id - bh * L);
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;
    const int64_t bh_b1 = B1_SH ? h : bh;
    const int64_t bh_b2 = B2_SH ? h : bh;

    const float4* __restrict__ A1_4 = reinterpret_cast<const float4*>(A1);
    const float4* __restrict__ B1_4 = reinterpret_cast<const float4*>(B1) + bh_b1 * S1 * D4;
    const float4* __restrict__ A2_4 = reinterpret_cast<const float4*>(A2) + bh * L * D4;
    const float4* __restrict__ B2_4 = reinterpret_cast<const float4*>(B2) + bh_b2 * S2 * D4;
    const Idx1T* __restrict__ idx1_row = (IB1 ? idx1 : (idx1 + bh * L * L)) + (int64_t)i * L;
    const Idx2T* __restrict__ idx2_base = IB2 ? idx2 : (idx2 + bh * L * L);
    const float* __restrict__ base_row = FUSE_C2C ? nullptr : (base + row_id * L);

    const float sc0 = (s0_mode == 0) ? s0_host : __ldg(s0_p);
    const float sc1 = (s1_mode == 0) ? s1_host : __ldg(s1_p);
    const float sc2 = (s2_mode == 0) ? s2_host : __ldg(s2_p);
    const bool div0 = (s0_mode == 2);
    const bool div1 = (s1_mode == 2);
    const bool div2 = (s2_mode == 2);

    float4 a1_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < D4) {
        a1_v = __ldg(A1_4 + row_id * D4 + lane);
    }

    __shared__ float s_scores[512];

    for (int j0 = 0; j0 < L; j0 += COLS_PER_BLK) {
        const int j = j0 + col_grp;
        const bool valid_j = (j < L);
        const bool is_masked = valid_j
            ? jt_eval_mask(mask, b, h, i, j, ms0, ms1, ms2, ms3, invert_mask)
            : true;
        float p0 = 0.0f;
        float p1 = 0.0f;
        float p2 = 0.0f;
        // Validate even masked positions. This relative-attention kernel
        // treats positive out-of-table positions as zero padding.
        int64_t k1 = valid_j ? static_cast<int64_t>(idx1_row[j]) : 0;
        int64_t k2 = valid_j ? static_cast<int64_t>(idx2_base[(int64_t)j * L + i]) : 0;
        if (torch_bounds) {
            if (k1 < 0) jt_gather_trap_oob(k1, S1, 2, fault);
            if (k2 < 0) jt_gather_trap_oob(k2, S2, 2, fault);
        }
        if (valid_j && !is_masked && lane < D4) {
            if (k1 < 0) k1 += S1;
            if (k2 < 0) k2 += S2;
            const float4 a2_v = __ldg(A2_4 + (int64_t)j * D4 + lane);
            if constexpr (FUSE_C2C != 0) {
                p0 = a1_v.x * a2_v.x + a1_v.y * a2_v.y + a1_v.z * a2_v.z + a1_v.w * a2_v.w;
            }
            if (k1 >= 0 && k1 < S1) {
                const float4 b1_v = __ldg(B1_4 + k1 * D4 + lane);
                p1 = a1_v.x * b1_v.x + a1_v.y * b1_v.y + a1_v.z * b1_v.z + a1_v.w * b1_v.w;
            }
            if (k2 >= 0 && k2 < S2) {
                const float4 b2_v = __ldg(B2_4 + k2 * D4 + lane);
                p2 = a2_v.x * b2_v.x + a2_v.y * b2_v.y + a2_v.z * b2_v.z + a2_v.w * b2_v.w;
            }
        }
        #pragma unroll
        for (int off = SUB >> 1; off > 0; off >>= 1) {
            p1 += __shfl_xor_sync(0xffffffffu, p1, off);
            p2 += __shfl_xor_sync(0xffffffffu, p2, off);
            if constexpr (FUSE_C2C != 0) {
                p0 += __shfl_xor_sync(0xffffffffu, p0, off);
            }
        }
        if (valid_j && lane == 0) {
            if (is_masked) {
                s_scores[j] = fill_val;
            } else {
                const float c2c = (FUSE_C2C != 0)
                    ? (div0 ? (p0 / sc0) : (p0 * sc0))
                    : base_row[j];
                const float t1 = div1 ? (p1 / sc1) : (p1 * sc1);
                const float t2 = div2 ? (p2 / sc2) : (p2 * sc2);
                s_scores[j] = c2c + t1 + t2;
            }
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int j = tid; j < L; j += 128) {
        local_max = fmaxf(local_max, s_scores[j]);
    }
    const float row_max = jt_block_max<128>(local_max);

    float local_sum = 0.0f;
    for (int j = tid; j < L; j += 128) {
        const float e = expf(s_scores[j] - row_max);
        s_scores[j] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / jt_block_sum<128>(local_sum);
    float* __restrict__ row_out = out + row_id * L;
    for (int j = tid; j < L; j += 128) {
        row_out[j] = s_scores[j] * inv_sum;
    }
}

template <int SUB, int FUSE_C2C, int B1_SH, int IB1, typename Idx1T, typename MaskT>
__global__ __launch_bounds__(128, 4) static void jt_fused_2bmm_bwd_ds_da1_k(
        const float* __restrict__ out,
        const float* __restrict__ gy,
        const float* __restrict__ B1,
        const Idx1T* __restrict__ idx1,
        const float* __restrict__ A2,
        const MaskT* __restrict__ mask,
        const float* __restrict__ s0_p,
        const float* __restrict__ s1_p,
        float* __restrict__ ds_out,
        float* __restrict__ dA1,
        int H, int L, int D4, int S1,
        float s0_host, float s1_host,
        int s0_mode, int s1_mode,
        int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3,
        bool invert_mask) {
    constexpr int COLS_PER_BLK = 128 / SUB;
    const int tid = threadIdx.x;
    const int64_t row_id = (int64_t)blockIdx.x;
    const int64_t bh = row_id / L;
    const int i = (int)(row_id - bh * L);
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;
    const int64_t bh_b1 = B1_SH ? h : bh;

    const float* __restrict__ y_row = out + row_id * L;
    const float* __restrict__ g_row = gy + row_id * L;
    float* __restrict__ ds_row = ds_out + row_id * L;

    float ldot = 0.0f;
    for (int j = tid; j < L; j += 128) {
        ldot = fmaf(y_row[j], g_row[j], ldot);
    }
    const float rdot = jt_block_sum<128>(ldot);

    __shared__ float s_ds[512];
    for (int j = tid; j < L; j += 128) {
        const bool is_masked = jt_eval_mask(mask, b, h, i, j, ms0, ms1, ms2, ms3, invert_mask);
        const float d = is_masked ? 0.0f : y_row[j] * (g_row[j] - rdot);
        s_ds[j] = d;
        ds_row[j] = d;
    }
    __syncthreads();

    const float eff_s0 = (s0_mode == 2) ? (1.0f / __ldg(s0_p)) : ((s0_mode == 1) ? __ldg(s0_p) : s0_host);
    const float eff_s1 = (s1_mode == 2) ? (1.0f / __ldg(s1_p)) : ((s1_mode == 1) ? __ldg(s1_p) : s1_host);

    const int lane = tid & (SUB - 1);
    const int col_grp = tid / SUB;
    const float4* __restrict__ B1_4 = reinterpret_cast<const float4*>(B1) + bh_b1 * S1 * D4;
    const float4* __restrict__ A2_4 = reinterpret_cast<const float4*>(A2) + bh * L * D4;
    const Idx1T* __restrict__ idx1_row = (IB1 ? idx1 : (idx1 + bh * L * L)) + (int64_t)i * L;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < D4) {
        for (int j = col_grp; j < L; j += COLS_PER_BLK) {
            const float w = s_ds[j];
            if (w != 0.0f) {
                int64_t k1 = static_cast<int64_t>(idx1_row[j]);
                if (k1 < 0) k1 += S1;
                if (k1 >= 0 && k1 < S1) {
                    const float w1 = w * eff_s1;
                    const float4 b1_v = __ldg(B1_4 + k1 * D4 + lane);
                    acc.x = fmaf(w1, b1_v.x, acc.x);
                    acc.y = fmaf(w1, b1_v.y, acc.y);
                    acc.z = fmaf(w1, b1_v.z, acc.z);
                    acc.w = fmaf(w1, b1_v.w, acc.w);
                }
                if constexpr (FUSE_C2C != 0) {
                    const float w0 = w * eff_s0;
                    const float4 a2_v = __ldg(A2_4 + (int64_t)j * D4 + lane);
                    acc.x = fmaf(w0, a2_v.x, acc.x);
                    acc.y = fmaf(w0, a2_v.y, acc.y);
                    acc.z = fmaf(w0, a2_v.z, acc.z);
                    acc.w = fmaf(w0, a2_v.w, acc.w);
                }
            }
        }
    }

    __shared__ float4 s_acc[128];
    s_acc[tid] = acc;
    __syncthreads();
    if (tid < D4) {
        float4 sum = s_acc[tid];
        #pragma unroll
        for (int g = 1; g < COLS_PER_BLK; ++g) {
            const float4 v = s_acc[g * SUB + tid];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        reinterpret_cast<float4*>(dA1)[row_id * D4 + tid] = sum;
    }
}

template <int SUB, int FUSE_C2C, int B2_SH, int IB2, typename Idx2T>
__global__ __launch_bounds__(128, 4) static void jt_fused_2bmm_bwd_da2_k(
        const float* __restrict__ ds_in,
        const float* __restrict__ A1,
        const float* __restrict__ B2,
        const Idx2T* __restrict__ idx2,
        const float* __restrict__ s0_p,
        const float* __restrict__ s2_p,
        float* __restrict__ dA2,
        int H, int L, int D4, int S2,
        float s0_host, float s2_host,
        int s0_mode, int s2_mode) {
    constexpr int COLS_PER_BLK = 128 / SUB;
    const int tid = threadIdx.x;
    const int64_t col_id = (int64_t)blockIdx.x;
    const int64_t bh = col_id / L;
    const int j = (int)(col_id - bh * L);
    const int64_t h = bh % H;
    const int64_t bh_b2 = B2_SH ? h : bh;

    const float eff_s0 = (s0_mode == 2) ? (1.0f / __ldg(s0_p)) : ((s0_mode == 1) ? __ldg(s0_p) : s0_host);
    const float eff_s2 = (s2_mode == 2) ? (1.0f / __ldg(s2_p)) : ((s2_mode == 1) ? __ldg(s2_p) : s2_host);

    const int lane = tid & (SUB - 1);
    const int row_grp = tid / SUB;
    const float* __restrict__ ds_bh = ds_in + bh * L * L;
    const float4* __restrict__ A1_4 = reinterpret_cast<const float4*>(A1) + bh * L * D4;
    const float4* __restrict__ B2_4 = reinterpret_cast<const float4*>(B2) + bh_b2 * S2 * D4;
    const Idx2T* __restrict__ idx2_row = (IB2 ? idx2 : (idx2 + bh * L * L)) + (int64_t)j * L;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < D4) {
        for (int i = row_grp; i < L; i += COLS_PER_BLK) {
            const float w = ds_bh[(int64_t)i * L + j];
            if (w != 0.0f) {
                int64_t k2 = static_cast<int64_t>(idx2_row[i]);
                if (k2 < 0) k2 += S2;
                if (k2 >= 0 && k2 < S2) {
                    const float w2 = w * eff_s2;
                    const float4 b2_v = __ldg(B2_4 + k2 * D4 + lane);
                    acc.x = fmaf(w2, b2_v.x, acc.x);
                    acc.y = fmaf(w2, b2_v.y, acc.y);
                    acc.z = fmaf(w2, b2_v.z, acc.z);
                    acc.w = fmaf(w2, b2_v.w, acc.w);
                }
                if constexpr (FUSE_C2C != 0) {
                    const float w0 = w * eff_s0;
                    const float4 a1_v = __ldg(A1_4 + (int64_t)i * D4 + lane);
                    acc.x = fmaf(w0, a1_v.x, acc.x);
                    acc.y = fmaf(w0, a1_v.y, acc.y);
                    acc.z = fmaf(w0, a1_v.z, acc.z);
                    acc.w = fmaf(w0, a1_v.w, acc.w);
                }
            }
        }
    }

    __shared__ float4 s_acc[128];
    s_acc[tid] = acc;
    __syncthreads();
    if (tid < D4) {
        float4 sum = s_acc[tid];
        #pragma unroll
        for (int g = 1; g < COLS_PER_BLK; ++g) {
            const float4 v = s_acc[g * SUB + tid];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        reinterpret_cast<float4*>(dA2)[col_id * D4 + tid] = sum;
    }
}

template <typename IdxT1, typename IdxT2>
__global__ __launch_bounds__(256) static void jt_build_idx_csr_pair_k(
        const IdxT1* __restrict__ idx1, int* __restrict__ off1, uint32_t* __restrict__ pairs1, int S1,
        const IdxT2* __restrict__ idx2, int* __restrict__ off2, uint32_t* __restrict__ pairs2, int S2,
        int L) {
    __shared__ int s_cnt[2048];
    __shared__ int s_warp[8];
    const int tid = threadIdx.x;
    const int is_second = blockIdx.x;
    const int S = is_second ? S2 : S1;
    int* offsets = is_second ? off2 : off1;
    uint32_t* pairs = is_second ? pairs2 : pairs1;
    for (int k = tid; k < 2048; k += 256) s_cnt[k] = 0;
    __syncthreads();
    const int total = L * L;
    for (int p = tid; p < total; p += 256) {
        int64_t k = is_second ? static_cast<int64_t>(idx2[p]) : static_cast<int64_t>(idx1[p]);
        if (k < 0) k += S;
        if (k >= 0 && k < S) atomicAdd(&s_cnt[(int)k], 1);
    }
    __syncthreads();
    const int base_k = tid * 8;
    int local_sum = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) local_sum += s_cnt[base_k + u];
    int warp_incl = local_sum;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, warp_incl, off);
        if (lane >= off) warp_incl += v;
    }
    if (lane == 31) s_warp[warp] = warp_incl;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += v;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    int run = ((warp > 0) ? s_warp[warp - 1] : 0) + (warp_incl - local_sum);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int k = base_k + u;
        if (k < S) {
            const int c = s_cnt[k];
            s_cnt[k] = run;
            offsets[k] = run;
            run += c;
        }
    }
    if (tid == 0) offsets[S] = s_warp[7];
    __syncthreads();
    for (int p = tid; p < total; p += 256) {
        int64_t k = is_second ? static_cast<int64_t>(idx2[p]) : static_cast<int64_t>(idx1[p]);
        if (k < 0) k += S;
        if (k >= 0 && k < S) {
            const int pos = atomicAdd(&s_cnt[(int)k], 1);
            const int i = p / L;
            const int j = p - i * L;
            pairs[pos] = ((uint32_t)i << 16) | (uint32_t)j;
        }
    }
}

template <typename IdxT>
__global__ __launch_bounds__(256) static void jt_build_idx_csr_k(
        const IdxT* __restrict__ idx,
        int* __restrict__ offsets,
        uint32_t* __restrict__ pairs,
        int L, int S) {
    __shared__ int s_cnt[2048];
    __shared__ int s_warp[8];
    const int tid = threadIdx.x;
    for (int k = tid; k < 2048; k += 256) {
        s_cnt[k] = 0;
    }
    __syncthreads();

    const int total = L * L;
    for (int p = tid; p < total; p += 256) {
        int64_t k = static_cast<int64_t>(idx[p]);
        if (k < 0) k += S;
        if (k >= 0 && k < S) {
            atomicAdd(&s_cnt[(int)k], 1);
        }
    }
    __syncthreads();

    const int base_k = tid * 8;
    int local_sum = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        local_sum += s_cnt[base_k + u];
    }
    int warp_incl = local_sum;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, warp_incl, off);
        if (lane >= off) warp_incl += v;
    }
    if (lane == 31) s_warp[warp] = warp_incl;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += v;
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    int run = ((warp > 0) ? s_warp[warp - 1] : 0) + (warp_incl - local_sum);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int k = base_k + u;
        if (k < S) {
            const int c = s_cnt[k];
            s_cnt[k] = run;
            offsets[k] = run;
            run += c;
        }
    }
    if (tid == 0) offsets[S] = s_warp[7];
    __syncthreads();

    for (int p = tid; p < total; p += 256) {
        int64_t k = static_cast<int64_t>(idx[p]);
        if (k < 0) k += S;
        if (k >= 0 && k < S) {
            const int r = p / L;
            const int c = p - r * L;
            const int pos = atomicAdd(&s_cnt[(int)k], 1);
            pairs[pos] = ((uint32_t)r << 16) | (uint32_t)c;
        }
    }
}

template <int SUB, int TRANSPOSED, int B_SH>
__global__ __launch_bounds__(128, 4) static void jt_fused_2bmm_bwd_db_csr_k(
        const float* __restrict__ ds,
        const float* __restrict__ A,
        const int* __restrict__ offsets,
        const uint32_t* __restrict__ pairs,
        const float* __restrict__ s_p,
        float* __restrict__ dB,
        int BH, int H, int L, int D4, int S,
        float s_host, int s_mode) {
    constexpr int GROUPS_PER_BLK = 128 / SUB;
    const int gid = blockIdx.x * GROUPS_PER_BLK + (threadIdx.x / SUB);
    const int out_batches = B_SH ? H : BH;
    if (gid >= out_batches * S) return;
    const int lane = threadIdx.x & (SUB - 1);
    if (lane >= D4) return;

    const int out_b = gid / S;
    const int k = gid - out_b * S;
    const int start = offsets[k];
    const int end = offsets[k + 1];

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (start < end) {
        const float eff_s = (s_mode == 2) ? (1.0f / __ldg(s_p)) : ((s_mode == 1) ? __ldg(s_p) : s_host);
        const float4* __restrict__ A_4 = reinterpret_cast<const float4*>(A);
        const int bh_end = B_SH ? BH : (out_b + 1);
        const int bh_step = B_SH ? H : 1;
        for (int bh = out_b; bh < bh_end; bh += bh_step) {
            const float* __restrict__ ds_bh = ds + (int64_t)bh * L * L;
            const float4* __restrict__ A_bh = A_4 + (int64_t)bh * L * D4 + lane;
            for (int p = start; p < end; ++p) {
                const uint32_t rc = pairs[p];
                const int r = (int)(rc >> 16);
                const int c = (int)(rc & 0xffffu);
                const float w = (TRANSPOSED ? ds_bh[(int64_t)c * L + r] : ds_bh[(int64_t)r * L + c]) * eff_s;
                if (w != 0.0f) {
                    const float4 av = __ldg(A_bh + (int64_t)r * D4);
                    acc.x = fmaf(w, av.x, acc.x);
                    acc.y = fmaf(w, av.y, acc.y);
                    acc.z = fmaf(w, av.z, acc.z);
                    acc.w = fmaf(w, av.w, acc.w);
                }
            }
        }
    }
    reinterpret_cast<float4*>(dB)[((int64_t)out_b * S + k) * D4 + lane] = acc;
}

template <int TRANSPOSED, int B_SH, typename IdxT>
__global__ __launch_bounds__(128) static void jt_fused_2bmm_bwd_db_dense_idx_k(
        const float* __restrict__ ds,
        const float* __restrict__ A,
        const IdxT* __restrict__ idx,
        const float* __restrict__ s_p,
        float* __restrict__ dB,
        int H, int L, int D, int S,
        float s_host, int s_mode) {
    const int64_t row_id = (int64_t)blockIdx.x;
    const int64_t bh = row_id / L;
    const int r = (int)(row_id - bh * L);
    const int64_t out_b = B_SH ? (bh % H) : bh;
    const int d = threadIdx.x;
    if (d >= D) return;

    const float eff_s = (s_mode == 2) ? (1.0f / __ldg(s_p)) : ((s_mode == 1) ? __ldg(s_p) : s_host);
    const float a_val = __ldg(A + row_id * D + d);
    const float* __restrict__ ds_bh = ds + bh * L * L;
    const IdxT* __restrict__ idx_row = idx + row_id * L;
    float* __restrict__ dB_b = dB + out_b * S * D;

    for (int c = 0; c < L; ++c) {
        const float w = (TRANSPOSED ? ds_bh[(int64_t)c * L + r] : ds_bh[(int64_t)r * L + c]) * eff_s;
        if (w != 0.0f) {
            int64_t k = static_cast<int64_t>(idx_row[c]);
            if (k < 0) k += S;
            if (k >= 0 && k < S) {
                atomicAdd(dB_b + k * D + d, w * a_val);
            }
        }
    }
}
"""


def _get_retained_var_ptrs():
    """Return set of C++ var_ptrs for tensors with retain_grad(), or None if none exist."""
    import sys
    mod = sys.modules.get("jittor.compat.torch.tensor_state")
    if mod is None:
        return None
    try:
        state = mod.get_tensor_state(jt)
    except Exception:
        return None
    retained = getattr(state, "retained", None)
    if not retained:
        return None
    return {t.var_ptr for t in retained.values()}


def _is_bypassable_intermediate(v):
    return (not v.is_finished) and (not _has_grad_observer(v)) and (not v.is_backward_leaf)


def _unwrap_single_op_train(v, ops=("clone", "reshape")):
    cur = v
    for _ in range(6):
        if not _is_bypassable_intermediate(cur):
            break
        if cur._producer_op() in ops:
            ins = cur._inputs()
            if len(ins) == 1:
                cur = ins[0]
                continue
        break
    return cur


def _extract_scale_op_train(var, device_id):
    """Peel an optional outer ``* s`` or ``/ s`` (non-grad scalar) in training."""
    if not _is_bypassable_intermediate(var):
        return var, 0, 1.0, None
    op = var._producer_op()
    if op not in ("binary.divide", "binary.multiply"):
        return var, 0, 1.0, None
    ins = var._inputs()
    if len(ins) != 2:
        return var, 0, 1.0, None
    s_r = _try_eval_const_scalar(ins[1])
    s_l = None if s_r is not None else _try_eval_const_scalar(ins[0])
    if s_r is not None:
        base_r = _unwrap_single_op(ins[1], ("broadcast_to", "reshape", "clone", "unary.cast"))
        if ins[1].is_stop_grad() or base_r.is_stop_grad():
            if op == "binary.divide":
                if s_r == 0.0:
                    return None
                return ins[0], 0, 1.0 / s_r, None
            return ins[0], 0, s_r, None
    if s_l is not None and op == "binary.multiply":
        base_l = _unwrap_single_op(ins[0], ("broadcast_to", "reshape", "clone", "unary.cast"))
        if ins[0].is_stop_grad() or base_l.is_stop_grad():
            return ins[1], 0, s_l, None
    dv_r = _unwrap_device_f32_scalar(ins[1], device_id)
    if dv_r is not None and dv_r.is_stop_grad():
        return ins[0], (2 if op == "binary.divide" else 1), 1.0, dv_r
    dv_l = _unwrap_device_f32_scalar(ins[0], device_id)
    if dv_l is not None and op == "binary.multiply" and dv_l.is_stop_grad():
        return ins[1], 1, 1.0, dv_l
    return var, 0, 1.0, None


def _unwrap_repeat_batch_b_train(b_var, B, H, S, D, device_id, bypassed=None):
    """Unwrap ``pos_proj.repeat(B, 1, 1)`` from ``(B*H, S, D)`` back to ``(H, S, D)``."""
    if B == 1:
        cur = b_var
        if _is_bypassable_intermediate(cur) and cur._producer_op() == "clone":
            ins = cur._inputs()
            if (len(ins) == 1 and tuple(int(d) for d in ins[0].shape) == (H, S, D)
                    and ins[0].placement_backend == 1 and ins[0].device_id == device_id
                    and _dtype_name(ins[0].dtype) == "float32"
                    and ins[0]._storage_is_contiguous()
                    and (int(ins[0]._storage_offset()) & 3) == 0):
                if bypassed is not None:
                    bypassed.append(cur)
                cur = ins[0]
        return cur, 1

    # B > 1: handles both:
    #   clone/contiguous -> reshape(B*H,S,D) -> broadcast_to(B,H,S,D) -> reshape(1,H,S,D)
    #   reshape(B*H,S,D) -> contiguous(B,H,S,D) -> broadcast_to(B,H,S,D) -> reshape(1,H,S,D)
    cur = b_var
    trail = []
    for _ in range(3):
        if not _is_bypassable_intermediate(cur):
            break
        op = cur._producer_op()
        if op in ("clone", "contiguous", "reshape"):
            ins = cur._inputs()
            if len(ins) == 1:
                if op == "reshape" and tuple(int(d) for d in ins[0].shape) not in ((B, H, S, D), (B * H, S, D)):
                    break
                trail.append(cur)
                cur = ins[0]
                if tuple(int(d) for d in cur.shape) == (B, H, S, D) and cur._producer_op() == "broadcast_to":
                    break
                continue
        break
    if (_is_bypassable_intermediate(cur) and cur._producer_op() == "broadcast_to"
            and tuple(int(d) for d in cur.shape) == (B, H, S, D)):
        b_ins = cur._inputs()
        if len(b_ins) == 1:
            src = b_ins[0]
            trail.append(cur)
            if tuple(int(d) for d in src.shape) == (1, H, S, D):
                if _is_bypassable_intermediate(src) and src._producer_op() == "reshape":
                    r_ins = src._inputs()
                    if len(r_ins) == 1 and tuple(int(d) for d in r_ins[0].shape) == (H, S, D):
                        trail.append(src)
                        src = r_ins[0]
            if (tuple(int(d) for d in src.shape) in ((H, S, D), (1, H, S, D))
                    and src.placement_backend == 1 and src.device_id == device_id
                    and _dtype_name(src.dtype) == "float32"
                    and src._storage_is_contiguous()
                    and (int(src._storage_offset()) & 3) == 0):
                if bypassed is not None:
                    bypassed.extend(trail)
                return src, 1
    return b_var, 0


def _is_last2_transpose_producer(var):
    axes_fn = getattr(var, "_producer_transpose_axes", None)
    if axes_fn is None:
        return False
    axes = tuple(int(d) for d in axes_fn())
    ndim = var.ndim
    if len(axes) != ndim or ndim < 2:
        return False
    expected = tuple(range(ndim - 2)) + (ndim - 1, ndim - 2)
    return axes == expected


def _unwrap_transpose_last2_train(var, expected_shape, bypassed=None):
    """Unwrap a last-2 transpose view or op back to its contiguous ``expected_shape`` source."""
    is_t_fn = getattr(var, "_is_last2_transpose_view", None)
    if is_t_fn is not None and is_t_fn():
        if _has_grad_observer(var) or var.is_backward_leaf:
            return None
        base = var._transpose_view_base()
        if base is not None and tuple(int(d) for d in base.shape) == expected_shape:
            if bypassed is not None:
                bypassed.append(var)
            return base
        return None
    if _is_bypassable_intermediate(var) and var._producer_op() == "transpose":
        ins = var._inputs()
        if (len(ins) == 1 and tuple(int(d) for d in ins[0].shape) == expected_shape
                and _is_last2_transpose_producer(var)):
            if bypassed is not None:
                bypassed.append(var)
            return ins[0]
    return None


def _try_match_c2c_base_train(base, A1, A2, device_id, bypassed=None):
    """Match ``base = bmm(A1, A2.T / s0)`` or ``bmm(A1, A2.T) / s0`` in training."""
    from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
        lookup_pending_bmm_nn,
        lookup_pending_bmm_nt,
    )
    if not _is_bypassable_intermediate(base):
        return None
    scaled = _extract_scale_op_train(base, device_id)
    if scaled is None:
        return None
    b_core, s0_mode, s0_host, s0_var = scaled
    if not _is_bypassable_intermediate(b_core):
        return None
    a1_shape = tuple(int(d) for d in A1.shape)

    # Case 1: b_core = bmm_nt(A1, A2) (possibly with inner scale on A2)
    nt = lookup_pending_bmm_nt(b_core)
    if nt is not None:
        q_c, k_c = nt
        if q_c.var_ptr == A1.var_ptr and k_c.var_ptr == A2.var_ptr:
            if bypassed is not None:
                bypassed.extend((base, b_core))
            return s0_mode, float(s0_host), s0_var
        if s0_mode == 0 and s0_host == 1.0 and q_c.var_ptr == A1.var_ptr:
            k_scaled = _extract_scale_op_train(k_c, device_id)
            if k_scaled is not None and k_scaled[0].var_ptr == A2.var_ptr:
                if bypassed is not None:
                    bypassed.extend((base, b_core, k_c))
                return k_scaled[1], float(k_scaled[2]), k_scaled[3]

    # Case 2: b_core = bmm_nn(A1, A2.transpose(-1, -2) / s0) (exact DeBERTa-v3 pattern)
    nn_bmm = lookup_pending_bmm_nn(b_core)
    if nn_bmm is not None:
        q_c, kt_c = nn_bmm
        if q_c.var_ptr == A1.var_ptr:
            if s0_mode == 0 and s0_host == 1.0:
                kt_scaled = _extract_scale_op_train(kt_c, device_id)
                if kt_scaled is not None:
                    kt_inner, is0_mode, is0_host, is0_var = kt_scaled
                    local_bp = []
                    k_orig = _unwrap_transpose_last2_train(kt_inner, a1_shape, local_bp)
                    if k_orig is not None and k_orig.var_ptr == A2.var_ptr:
                        if bypassed is not None:
                            bypassed.extend((base, b_core, kt_c))
                            bypassed.extend(local_bp)
                        return is0_mode, float(is0_host), is0_var
            else:
                local_bp = []
                k_orig = _unwrap_transpose_last2_train(kt_c, a1_shape, local_bp)
                if k_orig is not None and k_orig.var_ptr == A2.var_ptr:
                    if bypassed is not None:
                        bypassed.extend((base, b_core))
                        bypassed.extend(local_bp)
                    return s0_mode, float(s0_host), s0_var
    return None


def _collect_add_tree_train(v, bypassed, depth=0):
    if depth <= 6 and _is_bypassable_intermediate(v):
        op = v._producer_op()
        ins = v._inputs()
        if op == "binary.add" and len(ins) == 2:
            bypassed.append(v)
            left = _collect_add_tree_train(ins[0], bypassed, depth + 1)
            right = _collect_add_tree_train(ins[1], bypassed, depth + 1)
            return ("add", left, right)
        if op == "write_back" and len(ins) == 2:
            bypassed.append(v)
            return _collect_add_tree_train(ins[1], bypassed, depth + 1)
        if op in ("clone", "reshape") and len(ins) == 1:
            bypassed.append(v)
            return _collect_add_tree_train(ins[0], bypassed, depth + 1)
    return ("leaf", v)


def _prune_zero_leaves(node):
    if node[0] == "leaf":
        v = node[1]
        s_const = _try_eval_const_scalar(v)
        if s_const is not None and s_const == 0.0 and v.is_stop_grad():
            return None
        return node
    l = _prune_zero_leaves(node[1])
    r = _prune_zero_leaves(node[2])
    if l is None:
        return r
    if r is None:
        return l
    return ("add", l, r)


def match_fused_2bmm_gather_masked_softmax_train(a):
    """Match DeBERTa-style 2-BMM relative-position gather + masked softmax for training.

    Returns ``(spec, diff_args)`` or ``None``.
    """
    global _ACTIVE_RETAINED_PTRS
    _ACTIVE_RETAINED_PTRS = _get_retained_var_ptrs()
    try:
        return _match_fused_2bmm_gather_masked_softmax_train_impl(a)
    finally:
        _ACTIVE_RETAINED_PTRS = None


def _match_fused_2bmm_gather_masked_softmax_train_impl(a):
    if (jt.flags.no_grad or jt.flags.amp_reg or not _is_bypassable_intermediate(a)
            or a.placement_backend != 1 or _dtype_name(a.dtype) != "float32"
            or a.ndim != 4 or a._producer_op() != "ternary"):
        return None
    if jt.core.backend_deterministic_algorithms_enabled():
        return None
    if jt.core.float32_precision_state()[0] != "highest":
        return None
    shape = tuple(int(d) for d in a.shape)
    B, H, L, L2 = shape
    if B <= 0 or H <= 0 or L2 != L or L < 16 or L > 512:
        return None
    BH = B * H
    rows = BH * L
    if rows > 65535:
        return None
    ins = a._inputs()
    if len(ins) != 3:
        return None
    cond, true_val, false_val = ins
    if not cond.is_stop_grad() or not true_val.is_stop_grad():
        return None
    fill_val = _try_eval_const_scalar(true_val)
    if fill_val is None:
        return None
    device_id = a.device_id
    mask_info = _unwrap_mask_source(cond, shape, device_id)
    if mask_info is None:
        return None
    mask_var, (ms0, ms1, ms2, ms3), invert_mask = mask_info
    if not mask_var.is_stop_grad():
        return None

    # Unwrap clone / reshape / view from (BH, L, L) -> (B, H, L, L)
    if _has_grad_observer(false_val) or false_val.is_backward_leaf:
        return None
    bypassed = [a, false_val]
    scores = _unwrap_single_op_train(false_val, ("clone", "reshape"))
    if scores.var_ptr != false_val.var_ptr:
        bypassed.append(scores)
    if (scores._is_view() and scores._storage_is_contiguous()
            and int(scores._storage_offset()) == 0
            and not _has_grad_observer(scores) and not scores.is_backward_leaf):
        vbase = scores._view_base_object()
        if vbase is not None and tuple(int(d) for d in vbase.shape) == (BH, L, L):
            scores = vbase
            bypassed.append(scores)
    scores_u = _unwrap_single_op_train(scores, ("clone", "reshape"))
    if scores_u.var_ptr != scores.var_ptr:
        scores = scores_u
        bypassed.append(scores)

    if (not _PENDING_LAST_DIM_GATHER or tuple(int(d) for d in scores.shape) != (BH, L, L)
            or not _is_bypassable_intermediate(scores) or scores._producer_op() != "binary.add"):
        return None

    pruned_tree = _prune_zero_leaves(_collect_add_tree_train(scores, bypassed))
    if pruned_tree is None or pruned_tree[0] != "add":
        return None
    if pruned_tree[1][0] == "add" and pruned_tree[2][0] == "leaf":
        inner_l, inner_r = pruned_tree[1][1], pruned_tree[1][2]
        if inner_l[0] != "leaf" or inner_r[0] != "leaf":
            return None
        leaves = [inner_l[1], inner_r[1], pruned_tree[2][1]]
    elif pruned_tree[1][0] == "leaf" and pruned_tree[2][0] == "add":
        inner_l, inner_r = pruned_tree[2][1], pruned_tree[2][2]
        if inner_l[0] != "leaf" or inner_r[0] != "leaf":
            return None
        leaves = [pruned_tree[1][1], inner_l[1], inner_r[1]]
    else:
        return None

    gather_terms = []
    base_terms = []
    for leaf in leaves:
        # Validate no bypassed node inside scaled gather has grad observers.
        if not _is_bypassable_intermediate(leaf):
            base_terms.append(leaf)
            continue
        scaled = _extract_scale_op_train(leaf, device_id)
        if scaled is None:
            return None
        g_cur, s_mode, s_host, s_var = scaled
        transposed = False
        g_trail = [leaf]
        if g_cur.var_ptr != leaf.var_ptr:
            g_trail.append(g_cur)
        g_u = _unwrap_single_op_train(g_cur, ("clone",))
        if g_u.var_ptr != g_cur.var_ptr:
            g_cur = g_u
            g_trail.append(g_cur)
        is_t_fn = getattr(g_cur, "_is_last2_transpose_view", None)
        if is_t_fn is not None and is_t_fn():
            if _has_grad_observer(g_cur) or g_cur.is_backward_leaf:
                return None
            base_g = g_cur._transpose_view_base()
            if base_g is not None:
                g_cur = base_g
                g_trail.append(g_cur)
                transposed = True
        elif (_is_bypassable_intermediate(g_cur) and g_cur._producer_op() == "transpose"
              and _is_last2_transpose_producer(g_cur)):
            t_ins = g_cur._inputs()
            if len(t_ins) == 1 and lookup_pending_last_dim_gather(t_ins[0]) is not None:
                g_cur = t_ins[0]
                g_trail.append(g_cur)
                transposed = True

        info = lookup_pending_last_dim_gather(g_cur) if _is_bypassable_intermediate(g_cur) else None
        if info is None:
            base_terms.append(leaf)
            continue
        raw, base_idx, (mode, param1, param2), g_shape = info
        if (g_shape != (BH, L, L) or not _is_bypassable_intermediate(raw)
                or not base_idx.is_stop_grad()
                or raw.placement_backend != 1 or raw.device_id != device_id
                or not raw._storage_is_contiguous()
                or base_idx.placement_backend != 1 or base_idx.device_id != device_id
                or not base_idx._storage_is_contiguous()):
            return None
        if mode == 0:
            ib = 1 if BH == 1 else 0
        elif mode == 1 and param1 == L and param2 == L:
            ib = 1
        else:
            return None
        g_trail.append(raw)
        gather_terms.append((leaf, g_cur, raw, base_idx, ib, int(transposed), s_mode, float(s_host), s_var, g_trail))

    if len(base_terms) != 1 or len(gather_terms) != 2:
        return None

    (leaf1, g1, raw1, idx1, ib1, t1, s1_mode, s1_host, s1_var, gt1), (leaf2, g2, raw2, idx2, ib2, t2, s2_mode, s2_host, s2_var, gt2) = gather_terms
    if t1 == 1 and t2 == 0:
        (leaf1, g1, raw1, idx1, ib1, t1, s1_mode, s1_host, s1_var, gt1), (leaf2, g2, raw2, idx2, ib2, t2, s2_mode, s2_host, s2_var, gt2) = (
            (leaf2, g2, raw2, idx2, ib2, t2, s2_mode, s2_host, s2_var, gt2),
            (leaf1, g1, raw1, idx1, ib1, t1, s1_mode, s1_host, s1_var, gt1),
        )
    if not (t1 == 0 and t2 == 1):
        return None
    bypassed.extend(gt1)
    bypassed.extend(gt2)

    from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import (
        _PENDING_BMM_NT,
        lookup_pending_bmm_nt,
    )
    bmm1 = lookup_pending_bmm_nt(raw1)
    bmm2 = lookup_pending_bmm_nt(raw2)
    if bmm1 is None or bmm2 is None:
        return None
    A1, B1_raw = bmm1
    A2, B2_raw = bmm2

    for t in (A1, B1_raw, A2, B2_raw):
        if (t.placement_backend != 1 or t.device_id != device_id
                or _dtype_name(t.dtype) != "float32"
                or not t._storage_is_contiguous()
                or (int(t._storage_offset()) & 3) != 0):
            return None

    D = int(A1.shape[2])
    S1 = int(B1_raw.shape[1])
    S2 = int(B2_raw.shape[1])
    if (tuple(int(d) for d in A1.shape) != (BH, L, D)
            or tuple(int(d) for d in A2.shape) != (BH, L, D)
            or tuple(int(d) for d in B1_raw.shape) != (BH, S1, D)
            or tuple(int(d) for d in B2_raw.shape) != (BH, S2, D)):
        return None
    if not (16 <= D <= 128 and (D & 3) == 0 and 1 <= S1 <= 2048 and 1 <= S2 <= 2048):
        return None

    B1, b1_sh = _unwrap_repeat_batch_b_train(B1_raw, B, H, S1, D, device_id, bypassed)
    B2, b2_sh = _unwrap_repeat_batch_b_train(B2_raw, B, H, S2, D, device_id, bypassed)

    base = base_terms[0]
    c2c_match = _try_match_c2c_base_train(base, A1, A2, device_id, bypassed)
    if c2c_match is not None:
        fuse_c2c = True
        s0_mode, s0_host, s0_var = c2c_match
    else:
        if (base.placement_backend != 1 or base.device_id != device_id
                or _dtype_name(base.dtype) != "float32"
                or tuple(int(d) for d in base.shape) != (BH, L, L)
                or not base._storage_is_contiguous()):
            return None
        fuse_c2c = False
        s0_mode, s0_host, s0_var = 0, 1.0, None

    D4 = D // 4
    sub = 8 if D4 <= 8 else (16 if D4 <= 16 else 32)
    # Release consumed provenance entries so matched intermediates do not pin graph vars.
    _PENDING_LAST_DIM_GATHER.pop(int(g1.var_ptr), None)
    _PENDING_LAST_DIM_GATHER.pop(int(g2.var_ptr), None)
    _PENDING_BMM_NT.pop(int(raw1.var_ptr), None)
    _PENDING_BMM_NT.pop(int(raw2.var_ptr), None)
    # Deduplicate bypassed intermediate pointers (raw ints only — never pin VarHolders
    # so weak_sync does not materialize the bypassed unfused graph).
    seen_bp = set()
    uniq_bp_ptrs = []
    for bv in bypassed:
        p = int(bv.var_ptr)
        if p not in seen_bp:
            seen_bp.add(p)
            uniq_bp_ptrs.append(p)
    spec = {
        "shape": shape,
        "B": B, "H": H, "BH": BH, "L": L, "D": D, "D4": D4, "sub": sub,
        "S1": S1, "S2": S2,
        "b1_sh": b1_sh, "b2_sh": b2_sh, "ib1": ib1, "ib2": ib2,
        "fuse_c2c": fuse_c2c,
        "s0_mode": s0_mode, "s0_host": s0_host,
        "s1_mode": s1_mode, "s1_host": s1_host,
        "s2_mode": s2_mode, "s2_host": s2_host,
        "ms0": ms0, "ms1": ms1, "ms2": ms2, "ms3": ms3,
        "fill_val": float(fill_val),
        "invert_mask": int(bool(invert_mask)),
        "b1_shape": tuple(int(d) for d in B1.shape),
        "b2_shape": tuple(int(d) for d in B2.shape),
        "same_idx": int(ib1 == 1 and ib2 == 1 and S1 == S2 and idx1.var_ptr == idx2.var_ptr),
        "bypassed_ptrs": tuple(uniq_bp_ptrs),
        # Fused backward reads the compact indices directly, bypassing gather's version checks.
        "index_versions": _collect_saved_version_checks(idx1, idx2) if _is_torch_tensor(a) else (),
    }
    # Positional args to CodeSoftmax: logical masked_logits input `a` first
    # (lazy via Tapes _no_input_storage, never materialized in forward, only
    # receives gradient if an intermediate is observed/targeted), followed by
    # differentiable operands and non-diff inputs.
    if fuse_c2c:
        args = (a, A1, A2, B1, B2, idx1, idx2, mask_var)
    else:
        args = (a, base, A1, A2, B1, B2, idx1, idx2, mask_var)
    spec["s0_var"] = s0_var
    spec["s1_var"] = s1_var
    spec["s2_var"] = s2_var
    return spec, args


@lru_cache(maxsize=64)
def _fused_2bmm_train_fwd_src(sub, fuse_c2c, b1_sh, b2_sh, ib1, ib2):
    return f"""
    const int H = (int)data.at("H");
    const int L = (int)data.at("L");
    const int D4 = (int)data.at("D4");
    const int S1 = (int)data.at("S1");
    const int S2 = (int)data.at("S2");
    const int rows = (int)data.at("rows");
    const float s0_host = (float)data.at("s0_host");
    const float s1_host = (float)data.at("s1_host");
    const float s2_host = (float)data.at("s2_host");
    const int s0_mode = (int)data.at("s0_mode");
    const int s1_mode = (int)data.at("s1_mode");
    const int s2_mode = (int)data.at("s2_mode");
    const int64_t ms0 = (int64_t)data.at("ms0");
    const int64_t ms1 = (int64_t)data.at("ms1");
    const int64_t ms2 = (int64_t)data.at("ms2");
    const int64_t ms3 = (int64_t)data.at("ms3");
    const float fill_val = (float)data.at("fill_val");
    const bool invert_mask = ((int64_t)data.at("invert_mask")) != 0;
    if (rows <= 0 || L <= 0) return;
    jt_fused_2bmm_gather_masked_softmax_fwd_k<{sub}, {fuse_c2c}, {b1_sh}, {b2_sh}, {ib1}, {ib2}, in2_type, in5_type, in6_type>
        <<<rows, 128>>>(
            in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, in7_p,
            in8_p, in9_p, in10_p, out0_p,
            H, L, D4, S1, S2,
            s0_host, s1_host, s2_host, s0_mode, s1_mode, s2_mode,
            ms0, ms1, ms2, ms3, fill_val, invert_mask,
            data.at("torch_bounds") != 0, data.at("torch_bounds") ? jittor::device_index_fault() : nullptr);
    checkCudaErrors(cudaGetLastError());
    """


@lru_cache(maxsize=64)
def _fused_2bmm_train_bwd_src(sub, fuse_c2c, b1_sh, b2_sh, ib1, ib2, same_idx):
    da1_out = "out0_p" if fuse_c2c else "out1_p"
    da2_out = "out1_p" if fuse_c2c else "out2_p"
    db1_out = "out2_p" if fuse_c2c else "out3_p"
    db2_out = "out3_p" if fuse_c2c else "out4_p"
    ds_ptr_expr = "ds_tmp" if fuse_c2c else "out0_p"
    if ib1 and ib2 and not same_idx:
        db1_block = f"""
        jt_build_idx_csr_pair_k<in4_type, in7_type><<<2, 256>>>(
            in4_p, csr1_off, csr1_pairs, S1,
            in7_p, csr2_off, csr2_pairs, S2, L);
        {{
            const int out_b1 = {b1_sh} ? H : BH;
            const int groups = 128 / {sub};
            const int blocks = (out_b1 * S1 + groups - 1) / groups;
            jt_fused_2bmm_bwd_db_csr_k<{sub}, 0, {b1_sh}><<<blocks, 128>>>(
                ds_ptr, in2_p, csr1_off, csr1_pairs, in10_p, {db1_out},
                BH, H, L, D4, S1, s1_host, s1_mode);
        }}
        """
        db2_block = f"""
        {{
            const int out_b2 = {b2_sh} ? H : BH;
            const int groups = 128 / {sub};
            const int blocks = (out_b2 * S2 + groups - 1) / groups;
            jt_fused_2bmm_bwd_db_csr_k<{sub}, 1, {b2_sh}><<<blocks, 128>>>(
                ds_ptr, in5_p, csr2_off, csr2_pairs, in11_p, {db2_out},
                BH, H, L, D4, S2, s2_host, s2_mode);
        }}
        """
    else:
        db1_block = (
            f"""
            jt_build_idx_csr_k<in4_type><<<1, 256>>>(in4_p, csr1_off, csr1_pairs, L, S1);
            {{
                const int out_b1 = {b1_sh} ? H : BH;
                const int groups = 128 / {sub};
                const int blocks = (out_b1 * S1 + groups - 1) / groups;
                jt_fused_2bmm_bwd_db_csr_k<{sub}, 0, {b1_sh}><<<blocks, 128>>>(
                    ds_ptr, in2_p, csr1_off, csr1_pairs, in10_p, {db1_out},
                    BH, H, L, D4, S1, s1_host, s1_mode);
            }}
            """
            if ib1 else
            f"""
            CHECK(cudaMemsetAsync({db1_out}, 0, (size_t)({b1_sh} ? H : BH) * S1 * D * sizeof(float)) == cudaSuccess);
            jt_fused_2bmm_bwd_db_dense_idx_k<0, {b1_sh}, in4_type><<<rows, 128>>>(
                ds_ptr, in2_p, in4_p, in10_p, {db1_out}, H, L, D, S1, s1_host, s1_mode);
            """
        )
        if ib2 and same_idx:
            db2_block = f"""
            {{
                const int out_b2 = {b2_sh} ? H : BH;
                const int groups = 128 / {sub};
                const int blocks = (out_b2 * S2 + groups - 1) / groups;
                jt_fused_2bmm_bwd_db_csr_k<{sub}, 1, {b2_sh}><<<blocks, 128>>>(
                    ds_ptr, in5_p, csr1_off, csr1_pairs, in11_p, {db2_out},
                    BH, H, L, D4, S2, s2_host, s2_mode);
            }}
            """
        elif ib2:
            db2_block = f"""
            jt_build_idx_csr_k<in7_type><<<1, 256>>>(in7_p, csr2_off, csr2_pairs, L, S2);
            {{
                const int out_b2 = {b2_sh} ? H : BH;
                const int groups = 128 / {sub};
                const int blocks = (out_b2 * S2 + groups - 1) / groups;
                jt_fused_2bmm_bwd_db_csr_k<{sub}, 1, {b2_sh}><<<blocks, 128>>>(
                    ds_ptr, in5_p, csr2_off, csr2_pairs, in11_p, {db2_out},
                    BH, H, L, D4, S2, s2_host, s2_mode);
            }}
            """
        else:
            db2_block = f"""
            CHECK(cudaMemsetAsync({db2_out}, 0, (size_t)({b2_sh} ? H : BH) * S2 * D * sizeof(float)) == cudaSuccess);
            jt_fused_2bmm_bwd_db_dense_idx_k<1, {b2_sh}, in7_type><<<rows, 128>>>(
                ds_ptr, in5_p, in7_p, in11_p, {db2_out}, H, L, D, S2, s2_host, s2_mode);
            """
    return f"""
    const int BH = (int)data.at("BH");
    const int H = (int)data.at("H");
    const int L = (int)data.at("L");
    const int D = (int)data.at("D");
    const int D4 = (int)data.at("D4");
    const int S1 = (int)data.at("S1");
    const int S2 = (int)data.at("S2");
    const int rows = (int)data.at("rows");
    const float s0_host = (float)data.at("s0_host");
    const float s1_host = (float)data.at("s1_host");
    const float s2_host = (float)data.at("s2_host");
    const int s0_mode = (int)data.at("s0_mode");
    const int s1_mode = (int)data.at("s1_mode");
    const int s2_mode = (int)data.at("s2_mode");
    const int64_t ms0 = (int64_t)data.at("ms0");
    const int64_t ms1 = (int64_t)data.at("ms1");
    const int64_t ms2 = (int64_t)data.at("ms2");
    const int64_t ms3 = (int64_t)data.at("ms3");
    const bool invert_mask = ((int64_t)data.at("invert_mask")) != 0;
    if (rows <= 0 || L <= 0) return;

    auto align256 = [](size_t n) -> size_t {{ return (n + 255u) & ~size_t(255u); }};
    const size_t ds_bytes = {fuse_c2c} ? align256((size_t)BH * L * L * sizeof(float)) : 0u;
    const size_t csr1_off_bytes = {ib1} ? align256((size_t)(S1 + 1) * sizeof(int)) : 0u;
    const size_t csr1_pairs_bytes = {ib1} ? align256((size_t)L * L * sizeof(uint32_t)) : 0u;
    const size_t csr2_off_bytes = ({ib2} && !{same_idx}) ? align256((size_t)(S2 + 1) * sizeof(int)) : 0u;
    const size_t csr2_pairs_bytes = ({ib2} && !{same_idx}) ? align256((size_t)L * L * sizeof(uint32_t)) : 0u;
    const size_t total_tmp = ds_bytes + csr1_off_bytes + csr1_pairs_bytes + csr2_off_bytes + csr2_pairs_bytes;
    auto scratch = runtime_executor().alloc_temp(total_tmp > 0u ? total_tmp : 256u);
    char* cur = static_cast<char*>(scratch.ptr);
    float* ds_tmp = reinterpret_cast<float*>(cur); cur += ds_bytes;
    int* csr1_off = reinterpret_cast<int*>(cur); cur += csr1_off_bytes;
    uint32_t* csr1_pairs = reinterpret_cast<uint32_t*>(cur); cur += csr1_pairs_bytes;
    int* csr2_off = reinterpret_cast<int*>(cur); cur += csr2_off_bytes;
    uint32_t* csr2_pairs = reinterpret_cast<uint32_t*>(cur);
    (void)ds_tmp; (void)csr1_off; (void)csr1_pairs; (void)csr2_off; (void)csr2_pairs;

    float* ds_ptr = {ds_ptr_expr};
    jt_fused_2bmm_bwd_ds_da1_k<{sub}, {fuse_c2c}, {b1_sh}, {ib1}, in4_type, in8_type><<<rows, 128>>>(
        in0_p, in1_p, in3_p, in4_p, in5_p, in8_p, in9_p, in10_p,
        ds_ptr, {da1_out},
        H, L, D4, S1, s0_host, s1_host, s0_mode, s1_mode,
        ms0, ms1, ms2, ms3, invert_mask);
    jt_fused_2bmm_bwd_da2_k<{sub}, {fuse_c2c}, {b2_sh}, {ib2}, in7_type><<<rows, 128>>>(
        ds_ptr, in2_p, in6_p, in7_p, in9_p, in11_p,
        {da2_out},
        H, L, D4, S2, s0_host, s2_host, s0_mode, s2_mode);
    {db1_block}
    {db2_block}
    checkCudaErrors(cudaGetLastError());
    """


def run_fused_2bmm_gather_masked_softmax_fwd(spec, args):
    fuse_c2c = spec["fuse_c2c"]
    if fuse_c2c:
        _logical_a, A1, A2, B1, B2, idx1, idx2, mask_var = args
        base_in = A1
    else:
        _logical_a, base_in, A1, A2, B1, B2, idx1, idx2, mask_var = args
    s0_in = spec["s0_var"] if spec["s0_var"] is not None else A1
    s1_in = spec["s1_var"] if spec["s1_var"] is not None else A1
    s2_in = spec["s2_var"] if spec["s2_var"] is not None else A1
    return jt.code(
        spec["shape"],
        "float32",
        [A1, B1, idx1, A2, B2, idx2, mask_var, base_in, s0_in, s1_in, s2_in],
        data={
            "H": int(spec["H"]), "L": int(spec["L"]), "D4": int(spec["D4"]),
            "S1": int(spec["S1"]), "S2": int(spec["S2"]),
            "rows": int(spec["BH"] * spec["L"]),
            "torch_bounds": int(bool(spec["index_versions"])),
            "s0_host": float(spec["s0_host"]),
            "s1_host": float(spec["s1_host"]),
            "s2_host": float(spec["s2_host"]),
            "s0_mode": int(spec["s0_mode"]),
            "s1_mode": int(spec["s1_mode"]),
            "s2_mode": int(spec["s2_mode"]),
            "ms0": int(spec["ms0"]), "ms1": int(spec["ms1"]),
            "ms2": int(spec["ms2"]), "ms3": int(spec["ms3"]),
            "fill_val": float(spec["fill_val"]),
            "invert_mask": int(spec["invert_mask"]),
        },
        cuda_header=_FUSED_2BMM_TRAIN_HEADER,
        cuda_src=_fused_2bmm_train_fwd_src(
            spec["sub"], int(fuse_c2c), spec["b1_sh"], spec["b2_sh"],
            spec["ib1"], spec["ib2"],
        ),
        backend="cuda",
    )


def run_fused_2bmm_gather_masked_softmax_bwd(spec, out, grad_out, saved_args):
    # saved_args holds args[1:] (all fused inputs excluding logical masked_logits args[0]).
    if grad_out is None:
        return (None,) * (len(saved_args) + 1)
    _assert_saved_versions_intact(spec["index_versions"])
    bypassed_ptrs = spec.get("bypassed_ptrs", ())
    if bypassed_ptrs:
        retained_ptrs = _get_retained_var_ptrs()
        observed = jt.core._any_active_grad_target_ptrs(list(bypassed_ptrs))
        if not observed and retained_ptrs:
            observed = any(p in retained_ptrs for p in bypassed_ptrs)
        if observed:
            g = grad_out if _dtype_name(grad_out.dtype) == "float32" else grad_out.cast("float32")
            d_a = out * (g - (out * g).sum(-1, keepdims=True))
            return (d_a,) + (None,) * len(saved_args)
    fuse_c2c = spec["fuse_c2c"]
    if fuse_c2c:
        A1, A2, B1, B2, idx1, idx2, mask_var = saved_args
    else:
        _base, A1, A2, B1, B2, idx1, idx2, mask_var = saved_args
    if _dtype_name(grad_out.dtype) != "float32":
        grad_out = grad_out.cast("float32")
    if not grad_out._storage_is_contiguous():
        grad_out = grad_out.contiguous()
    s0_in = spec["s0_var"] if spec["s0_var"] is not None else A1
    s1_in = spec["s1_var"] if spec["s1_var"] is not None else A1
    s2_in = spec["s2_var"] if spec["s2_var"] is not None else A1
    BH, L, D = spec["BH"], spec["L"], spec["D"]
    if fuse_c2c:
        out_shapes = [(BH, L, D), (BH, L, D), spec["b1_shape"], spec["b2_shape"]]
        out_dtypes = ["float32", "float32", "float32", "float32"]
    else:
        out_shapes = [(BH, L, L), (BH, L, D), (BH, L, D), spec["b1_shape"], spec["b2_shape"]]
        out_dtypes = ["float32", "float32", "float32", "float32", "float32"]
    grads = jt.code(
        out_shapes,
        out_dtypes,
        [out, grad_out, A1, B1, idx1, A2, B2, idx2, mask_var, s0_in, s1_in, s2_in],
        data={
            "BH": int(BH), "H": int(spec["H"]), "L": int(L),
            "D": int(D), "D4": int(spec["D4"]),
            "S1": int(spec["S1"]), "S2": int(spec["S2"]),
            "rows": int(BH * L),
            "s0_host": float(spec["s0_host"]),
            "s1_host": float(spec["s1_host"]),
            "s2_host": float(spec["s2_host"]),
            "s0_mode": int(spec["s0_mode"]),
            "s1_mode": int(spec["s1_mode"]),
            "s2_mode": int(spec["s2_mode"]),
            "ms0": int(spec["ms0"]), "ms1": int(spec["ms1"]),
            "ms2": int(spec["ms2"]), "ms3": int(spec["ms3"]),
            "invert_mask": int(spec["invert_mask"]),
        },
        cuda_header=_FUSED_2BMM_TRAIN_HEADER,
        cuda_src=_fused_2bmm_train_bwd_src(
            spec["sub"], int(fuse_c2c), spec["b1_sh"], spec["b2_sh"],
            spec["ib1"], spec["ib2"], spec["same_idx"],
        ),
        backend="cuda",
    )
    if fuse_c2c:
        dA1, dA2, dB1, dB2 = grads
        return (None, dA1, dA2, dB1, dB2, None, None, None)
    dbase, dA1, dA2, dB1, dB2 = grads
    return (None, dbase, dA1, dA2, dB1, dB2, None, None, None)
