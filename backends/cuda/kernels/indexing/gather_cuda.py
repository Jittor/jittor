"""Broadcast-aware CUDA gather and fused relative-bias masked softmax kernels."""

from functools import lru_cache
import weakref

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import optional_kernel

_CUDA_BACKENDS = ("cuda",)
_GATHER_DTYPES = {"float32", "float16", "bfloat16", "int64", "int32"}

# Lightweight registry of pending last-dim gather outputs so downstream
# masked-softmax kernels can fuse gather + scale + add + masked_fill + softmax
# without materializing intermediate score tensors.
# Keyed by C++ var_ptr (since op._inputs() wraps the same Var* in a fresh
# Python VarHolder) and validated by _saved_storage_version() + pending state.
_PENDING_LAST_DIM_GATHER = {}
_PENDING_LAST_DIM_GATHER_MAX = 256


def lookup_pending_last_dim_gather(var):
    """Return ``(x, base_idx, idx_outer_stride, out_shape)`` if ``var`` is a live pending gather."""
    if not _PENDING_LAST_DIM_GATHER or var.is_finished:
        return None
    entry = _PENDING_LAST_DIM_GATHER.get(var.var_ptr)
    if entry is None:
        return None
    ver, x, base_idx, idx_outer_stride, out_shape = entry
    if var._saved_storage_version() != ver or var._producer_op() != "code":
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
                if src._storage_is_contiguous():
                    # Pad leading 1s to compare shapes.
                    padded = (1,) * (ndim - len(src_shape)) + src_shape
                    if len(padded) == ndim and padded[-1] == cols:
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


_GATHER_LAST_DIM_HEADER = r"""
#include <stdint.h>
#include <type/fp16_compute.h>

// Mode 0: dense index (outer, out_cols), idx_off = o * out_cols + c
// Mode 1: broadcast outer over rows_per_group: idx_off = (o % rows_per_group) * row_stride + c
// Mode 2: 4D (B, 1, R, C) -> (B, H, R, C): b = o / (H * R), r = o % R, idx_off = (b * R + r) * out_cols + c
template <typename T, typename IdxT, int MODE>
__global__ __launch_bounds__(256) static void jt_gather_last_dim_k(
        const T* __restrict__ src,
        const IdxT* __restrict__ idx,
        T* __restrict__ out,
        int64_t outer,
        int64_t src_cols,
        int64_t out_cols,
        int64_t param1,
        int64_t param2) {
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
        if (k < 0) k += src_cols;
        out[tid] = (k >= 0 && k < src_cols) ? src[o * src_cols + k] : static_cast<T>(0.0f);
    }
}

template <typename IdxT, int MODE>
__global__ __launch_bounds__(256) static void jt_gather_last_dim_f32_vec4_k(
        const float* __restrict__ src,
        const IdxT* __restrict__ idx,
        float* __restrict__ out,
        int64_t outer,
        int64_t src_cols,
        int64_t out_cols4,
        int64_t param1,
        int64_t param2) {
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
        if (k0 < 0) k0 += src_cols;
        if (k1 < 0) k1 += src_cols;
        if (k2 < 0) k2 += src_cols;
        if (k3 < 0) k3 += src_cols;
        float4 v;
        v.x = (k0 >= 0 && k0 < src_cols) ? __ldg(row_src + k0) : 0.0f;
        v.y = (k1 >= 0 && k1 < src_cols) ? __ldg(row_src + k1) : 0.0f;
        v.z = (k2 >= 0 && k2 < src_cols) ? __ldg(row_src + k2) : 0.0f;
        v.w = (k3 >= 0 && k3 < src_cols) ? __ldg(row_src + k3) : 0.0f;
        out4[tid] = v;
    }
}
"""


@lru_cache(maxsize=16)
def _gather_last_dim_src(mode, is_f32):
    vec_branch = f"""
    if ((out_cols & 3) == 0 && (reinterpret_cast<uintptr_t>(out0_p) & 15u) == 0) {{
        const int64_t out_cols4 = out_cols >> 2;
        const int64_t total4 = outer * out_cols4;
        const int blocks = (int)std::min<int64_t>((total4 + 255) / 256, 65535);
        jt_gather_last_dim_f32_vec4_k<in1_type, {mode}><<<blocks, 256>>>(
            reinterpret_cast<const float*>(in0_p), in1_p,
            reinterpret_cast<float*>(out0_p),
            outer, src_cols, out_cols4, param1, param2);
        CHECK(0 == cudaGetLastError());
        return;
    }}
    """ if is_f32 else ""
    return f"""
    const int64_t outer = (int64_t)data.at("outer");
    const int64_t src_cols = (int64_t)data.at("src_cols");
    const int64_t out_cols = (int64_t)data.at("out_cols");
    const int64_t param1 = (int64_t)data.at("param1");
    const int64_t param2 = (int64_t)data.at("param2");
    if (outer <= 0 || out_cols <= 0) return;
    {vec_branch}
    const int64_t total = outer * out_cols;
    const int blocks = (int)std::min<int64_t>((total + 255) / 256, 65535);
    jt_gather_last_dim_k<in0_type, in1_type, {mode}><<<blocks, 256>>>(
        in0_p, in1_p, out0_p, outer, src_cols, out_cols, param1, param2);
    CHECK(0 == cudaGetLastError());
    """


def _supports_gather_cuda(x, dim, index):
    if jt.flags.amp_reg or _output_requires_grad(x):
        return False
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var)):
        return False
    if x.placement_backend != 1 or index.placement_backend != 1 or x.device_id != index.device_id:
        return False
    if _dtype_name(x.dtype) not in _GATHER_DTYPES:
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
    # except 3D FP32 gathers which feed downstream DeBERTa relative-bias masked-softmax fusion.
    if mode_tag == 1 and rows_per_group == 0:
        return x.ndim == 3 and _dtype_name(x.dtype) == "float32"
    return True


@optional_kernel("tensor.gather", _CUDA_BACKENDS, supports=_supports_gather_cuda)
def _gather_last_dim_cuda(x, dim, index):
    unwrapped = _unwrap_last_dim_index(index)
    if unwrapped is None:
        return None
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
        },
        cuda_header=_GATHER_LAST_DIM_HEADER,
        cuda_src=_gather_last_dim_src(mode, is_f32),
    ).stop_grad()
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
    # Record 3D float32 last-dim gathers for downstream relative-bias masked softmax fusion.
    if is_f32 and len(out_shape) == 3 and mode in (0, 1):
        if len(_PENDING_LAST_DIM_GATHER) >= _PENDING_LAST_DIM_GATHER_MAX:
            _PENDING_LAST_DIM_GATHER.pop(next(iter(_PENDING_LAST_DIM_GATHER)))
        _PENDING_LAST_DIM_GATHER[out.var_ptr] = (
            out._saved_storage_version(),
            x,
            base_idx,
            (mode, param1, param2),
            out_shape,
        )
    return out


# ---------------------------------------------------------------------------
# Fused Relative-Bias Gather + Scale + Add + Masked-Fill + Softmax (FP32 CUDA)
# ---------------------------------------------------------------------------

_FUSED_MASKED_SOFTMAX_HEADER = r"""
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
        bool invert_mask) {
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
            float v;
            if (is_masked) {
                v = fill_val;
            } else {
                v = row_base[j];
                // Term 1
                const int64_t r1 = T1 ? j : i;
                const int64_t c1 = T1 ? i : j;
                int64_t k1 = static_cast<int64_t>(idx1_base[r1 * L + c1]);
                if (k1 < 0) k1 += S1;
                const float g1 = (k1 >= 0 && k1 < S1) ? __ldg(raw1_bh + r1 * S1 + k1) : 0.0f;
                const float t1 = div1 ? (g1 / sc1) : (g1 * sc1);
                // Term 2
                const int64_t r2 = T2 ? j : i;
                const int64_t c2 = T2 ? i : j;
                int64_t k2 = static_cast<int64_t>(idx2_base[r2 * L + c2]);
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
        bool invert_mask) {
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
                float v;
                if (is_masked) {
                    v = fill_val;
                } else {
                    int64_t k1 = static_cast<int64_t>(idx1_row[j]);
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


def _try_eval_const_scalar(v, depth=0):
    """Evaluate a pure input-independent host scalar expression without GPU sync."""
    if depth > 6 or not isinstance(v, jt.Var):
        return None
    val = jt.core._pending_host_scalar(v)
    if val is not None:
        return float(val)
    if v.is_finished:
        # Never trigger a GPU sync; only read finished CPU scalar if needed.
        if v.placement_backend == 0 and v.numel() == 1:
            try:
                out = float(v._item_without_migration())
                return out if (out == out and abs(out) != float("inf")) else None
            except Exception:
                return None
        return None
    op = v._producer_op()
    ins = v._inputs()
    if op in ("broadcast_to", "clone", "reshape", "unary.cast") and len(ins) == 1:
        return _try_eval_const_scalar(ins[0], depth + 1)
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
        if op == "unary.cast" and len(ins) == 1 and _dtype_name(ins[0].dtype) in ("bool", "int32", "int64"):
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
    elif not cur.is_finished and cur._producer_op() == "transpose":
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
    CHECK(0 == cudaGetLastError());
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
        H, L, S1, S2, scale1_host, scale2_host, s1_mode, s2_mode, ms0, ms1, ms2, ms3, fill_val, invert_mask);
    CHECK(0 == cudaGetLastError());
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
        H, L, S1, S2, scale1_host, scale2_host, s1_mode, s2_mode, ms0, ms1, ms2, ms3, fill_val, invert_mask);
    CHECK(0 == cudaGetLastError());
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
