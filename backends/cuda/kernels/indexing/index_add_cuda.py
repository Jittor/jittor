"""Fast CUDA index_add and 2D advanced-indexing gather kernels."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _dtype_name
from jittor._runtime.core_api import _output_requires_grad
from jittor._runtime.dispatch import optional_kernel

_CUDA_BACKENDS = ("cuda",)
_CUDA_INF_CODE = getattr(jt.core, "_cuda_inference_code", None)
_CUDA_EAGER_GATHER_ROWS_2D = getattr(jt.core, "_cuda_eager_gather_rows_2d", None)
_CUDA_EAGER_GATHER_PAIRS_2D = getattr(jt.core, "_cuda_eager_gather_pairs_2d", None)
_CUDA_EAGER_INDEX_ADD_INPLACE = getattr(jt.core, "_cuda_eager_index_add_inplace", None)
_INDEX_ADD_DTYPES = {"float32", "float16", "bfloat16"}
_FAST_DTYPE_MAP = {
    "float32": "float32", "torch.float32": "float32",
    "float16": "float16", "torch.float16": "float16",
    "bfloat16": "bfloat16", "torch.bfloat16": "bfloat16",
    "int64": "int64", "torch.int64": "int64",
    "int32": "int32", "torch.int32": "int32",
}
_IDX_INT_MAP = {
    "int64": "int64", "torch.int64": "int64",
    "int32": "int32", "torch.int32": "int32",
}
_FULL_SLICE = slice(None)

_INDEX_ADD_HEADER = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type/fp16_compute.h>
#include "ops/composite/index_bounds.h"

template <typename T>
__device__ __forceinline__ void jt_atomic_add_elem(T* addr, T val) {
    atomicAdd(addr, val);
}

template <>
__device__ __forceinline__ void jt_atomic_add_elem<float>(float* addr, float val) {
    atomicAdd(addr, val);
}

template <>
__device__ __forceinline__ void jt_atomic_add_elem<jittor::float16>(jittor::float16* addr, jittor::float16 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    atomicAdd(reinterpret_cast<__half*>(addr), *reinterpret_cast<const __half*>(&val));
#else
    unsigned int* base = reinterpret_cast<unsigned int*>(reinterpret_cast<uintptr_t>(addr) & ~uintptr_t(3));
    bool hi = (reinterpret_cast<uintptr_t>(addr) & 2u) != 0;
    unsigned int old_u = *base, assumed;
    do {
        assumed = old_u;
        uint16_t bits = hi ? uint16_t(assumed >> 16) : uint16_t(assumed & 0xffffu);
        __half h = *reinterpret_cast<__half*>(&bits);
        __half sum = __float2half(__half2float(h) + float(val));
        uint16_t new_bits = *reinterpret_cast<uint16_t*>(&sum);
        unsigned int new_u = hi ? ((assumed & 0x0000ffffu) | (static_cast<unsigned int>(new_bits) << 16))
                                : ((assumed & 0xffff0000u) | static_cast<unsigned int>(new_bits));
        old_u = atomicCAS(base, assumed, new_u);
    } while (assumed != old_u);
#endif
}

template <>
__device__ __forceinline__ void jt_atomic_add_elem<jittor::bfloat16>(jittor::bfloat16* addr, jittor::bfloat16 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    atomicAdd(reinterpret_cast<__nv_bfloat16*>(addr), *reinterpret_cast<const __nv_bfloat16*>(&val));
#else
    unsigned int* base = reinterpret_cast<unsigned int*>(reinterpret_cast<uintptr_t>(addr) & ~uintptr_t(3));
    bool hi = (reinterpret_cast<uintptr_t>(addr) & 2u) != 0;
    unsigned int old_u = *base, assumed;
    do {
        assumed = old_u;
        uint16_t bits = hi ? uint16_t(assumed >> 16) : uint16_t(assumed & 0xffffu);
        __nv_bfloat16 h = *reinterpret_cast<__nv_bfloat16*>(&bits);
        __nv_bfloat16 sum = __float2bfloat16(__bfloat162float(h) + float(val));
        uint16_t new_bits = *reinterpret_cast<uint16_t*>(&sum);
        unsigned int new_u = hi ? ((assumed & 0x0000ffffu) | (static_cast<unsigned int>(new_bits) << 16))
                                : ((assumed & 0xffff0000u) | static_cast<unsigned int>(new_bits));
        old_u = atomicCAS(base, assumed, new_u);
    } while (assumed != old_u);
#endif
}

// Fast dim=0 scatter-add: 1 block (or multiple blocks) per source row so idx[e] is loaded once per block.
template <typename T, typename IdxT>
__global__ __launch_bounds__(256) static void jt_index_add_dim0_rows_k(
        T* __restrict__ out,
        const IdxT* __restrict__ idx,
        const T* __restrict__ src,
        int64_t E,
        int64_t N,
        int64_t C,
        int64_t blocks_per_row,
        float alpha,
        bool has_alpha,
        jittor::IndexFault* fault) {
    const int64_t row = (int64_t)blockIdx.x / blocks_per_row;
    if (row >= E) return;
    const int64_t dst = jittor::bounded_index(static_cast<int64_t>(idx[row]), N, 0, fault);
    const int64_t tile = (int64_t)blockIdx.x - row * blocks_per_row;
    const int64_t col_start = tile * blockDim.x + threadIdx.x;
    const int64_t col_step = blocks_per_row * blockDim.x;
    T* __restrict__ dst_row = out + dst * C;
    const T* __restrict__ src_row = src + row * C;
    if (!has_alpha) {
        for (int64_t c = col_start; c < C; c += col_step) {
            jt_atomic_add_elem(dst_row + c, src_row[c]);
        }
    } else {
        for (int64_t c = col_start; c < C; c += col_step) {
            jt_atomic_add_elem(dst_row + c, static_cast<T>(static_cast<float>(src_row[c]) * alpha));
        }
    }
}

// Fused dim=0 row-scaled scatter-add: out[idx[e], c] += (val[e, c] * scale[e]) * alpha.
template <typename T, typename IdxT>
__global__ __launch_bounds__(256) static void jt_index_add_dim0_scaled_rows_k(
        T* __restrict__ out,
        const IdxT* __restrict__ idx,
        const T* __restrict__ val,
        const T* __restrict__ scale,
        int64_t E,
        int64_t N,
        int64_t C,
        int64_t blocks_per_row,
        float alpha,
        bool has_alpha,
        jittor::IndexFault* fault) {
    const int64_t row = (int64_t)blockIdx.x / blocks_per_row;
    if (row >= E) return;
    const int64_t dst = jittor::bounded_index(static_cast<int64_t>(idx[row]), N, 0, fault);
    const float sf = static_cast<float>(scale[row]);
    const int64_t tile = (int64_t)blockIdx.x - row * blocks_per_row;
    const int64_t col_start = tile * blockDim.x + threadIdx.x;
    const int64_t col_step = blocks_per_row * blockDim.x;
    T* __restrict__ dst_row = out + dst * C;
    const T* __restrict__ val_row = val + row * C;
    if (!has_alpha) {
        for (int64_t c = col_start; c < C; c += col_step) {
            T v = static_cast<T>(static_cast<float>(val_row[c]) * sf);
            jt_atomic_add_elem(dst_row + c, v);
        }
    } else {
        for (int64_t c = col_start; c < C; c += col_step) {
            T v = static_cast<T>(static_cast<float>(val_row[c]) * sf);
            jt_atomic_add_elem(dst_row + c, static_cast<T>(static_cast<float>(v) * alpha));
        }
    }
}

template <typename T, typename IdxT>
__global__ __launch_bounds__(256) static void jt_index_add_general_k(
        T* __restrict__ out,
        const IdxT* __restrict__ idx,
        const T* __restrict__ src,
        int64_t outer,
        int64_t N,
        int64_t E,
        int64_t inner,
        float alpha,
        bool has_alpha,
        int dim,
        jittor::IndexFault* fault) {
    const int64_t total = outer * E * inner;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t e_inner = E * inner;
    const int64_t n_inner = N * inner;
    for (int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         tid < total;
         tid += stride) {
        const int64_t o = tid / e_inner;
        const int64_t rem = tid - o * e_inner;
        const int64_t e = rem / inner;
        const int64_t c = rem - e * inner;
        const int64_t dst = jittor::bounded_index(static_cast<int64_t>(idx[e]), N, dim, fault);
        T v = has_alpha ? static_cast<T>(static_cast<float>(src[tid]) * alpha) : src[tid];
        jt_atomic_add_elem(out + o * n_inner + dst * inner + c, v);
    }
}
"""

_INDEX_ADD_SRC = r"""
const int64_t outer = (int64_t)data.at("outer");
const int64_t N = (int64_t)data.at("N");
const int64_t E = (int64_t)data.at("E");
const int64_t inner = (int64_t)data.at("inner");
const int dim = (int)data.at("dim");
const float alpha = (float)data.at("alpha");
const bool has_alpha = (alpha != 1.0f);
const int64_t n_out = out0->num;
if (n_out > 0 && out0_p != in0_p) {
    CHECK(cudaMemcpyAsync(out0_p, in0_p, (size_t)n_out * sizeof(out0_type),
                          cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess);
}
if (outer <= 0 || E <= 0 || inner <= 0 || N <= 0) return;
if (outer == 1 && inner >= 32 && dim == 0) {
    const int64_t blocks_per_row = std::max<int64_t>(1, std::min<int64_t>((inner + 255) / 256, 32));
    const int64_t total_blocks = E * blocks_per_row;
    if (total_blocks <= 65535) {
        jt_index_add_dim0_rows_k<out0_type, in1_type><<<(int)total_blocks, 256, 0, cudaStreamPerThread>>>(
            out0_p, in1_p, in2_p, E, N, inner, blocks_per_row, alpha, has_alpha,
            jittor::device_index_fault());
        CHECK(0 == cudaGetLastError());
        return;
    }
}
const int64_t total = outer * E * inner;
const int blocks = (int)std::min<int64_t>((total + 255) / 256, 65535);
jt_index_add_general_k<out0_type, in1_type><<<blocks, 256, 0, cudaStreamPerThread>>>(
    out0_p, in1_p, in2_p, outer, N, E, inner, alpha, has_alpha, dim,
    jittor::device_index_fault());
CHECK(0 == cudaGetLastError());
"""


_INDEX_ADD_SCALED_SRC = r"""
const int64_t N = (int64_t)data.at("N");
const int64_t E = (int64_t)data.at("E");
const int64_t inner = (int64_t)data.at("inner");
const float alpha = (float)data.at("alpha");
const bool has_alpha = (alpha != 1.0f);
const int64_t n_out = out0->num;
if (n_out > 0 && out0_p != in0_p) {
    CHECK(cudaMemcpyAsync(out0_p, in0_p, (size_t)n_out * sizeof(out0_type),
                          cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess);
}
if (E <= 0 || inner <= 0 || N <= 0) return;
const int64_t blocks_per_row = std::max<int64_t>(1, std::min<int64_t>((inner + 255) / 256, 32));
const int64_t total_blocks = E * blocks_per_row;
jt_index_add_dim0_scaled_rows_k<out0_type, in1_type><<<(int)total_blocks, 256, 0, cudaStreamPerThread>>>(
    out0_p, in1_p, in2_p, in3_p, E, N, inner, blocks_per_row, alpha, has_alpha,
    jittor::device_index_fault());
CHECK(0 == cudaGetLastError());
"""

_GATHER_ROWS_2D_HEADER = r"""
#include <stdint.h>
#include "ops/composite/index_bounds.h"

template <typename T, typename IdxT>
__global__ __launch_bounds__(256) static void jt_gather_rows_2d_k(
        T* __restrict__ out,
        const T* __restrict__ x,
        const IdxT* __restrict__ idx,
        int64_t N,
        int64_t E,
        int64_t C,
        int64_t blocks_per_row,
        jittor::IndexFault* fault) {
    const int64_t total_blocks = E * blocks_per_row;
    const bool vec16 = ((C * (int64_t)sizeof(T)) & 15LL) == 0;
    const int64_t n_vec = (C * (int64_t)sizeof(T)) >> 4;
    for (int64_t blk = (int64_t)blockIdx.x; blk < total_blocks; blk += (int64_t)gridDim.x) {
        const int64_t row = blk / blocks_per_row;
        const int64_t tile = blk - row * blocks_per_row;
        const int64_t src_idx = jittor::bounded_index(static_cast<int64_t>(idx[row]), N, 0, fault);
        T* __restrict__ dst_row = out + row * C;
        const T* __restrict__ src_row = x + src_idx * C;
        if (vec16 && ((((uintptr_t)dst_row | (uintptr_t)src_row) & 15u) == 0)) {
            uint4* __restrict__ dv = reinterpret_cast<uint4*>(dst_row);
            const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(src_row);
            const int64_t start = tile * blockDim.x + threadIdx.x;
            const int64_t step = blocks_per_row * blockDim.x;
            for (int64_t i = start; i < n_vec; i += step) {
                dv[i] = sv[i];
            }
        } else {
            const int64_t start = tile * blockDim.x + threadIdx.x;
            const int64_t step = blocks_per_row * blockDim.x;
            for (int64_t c = start; c < C; c += step) {
                dst_row[c] = src_row[c];
            }
        }
    }
}
"""

_GATHER_ROWS_2D_SRC = r"""
const int64_t N = (int64_t)in0_shape0;
const int64_t C = (int64_t)in0_shape1;
const int64_t E = (int64_t)in1_shape0;
if (E <= 0 || C <= 0 || N <= 0) return;
const bool vec16 = ((C * (int64_t)sizeof(out0_type)) & 15LL) == 0;
const int64_t work_per_row = vec16 ? ((C * (int64_t)sizeof(out0_type)) >> 4) : C;
const int64_t blocks_per_row = std::max<int64_t>(1, std::min<int64_t>((work_per_row + 255) / 256, 16));
const int blocks = (int)std::min<int64_t>(E * blocks_per_row, 65535);
jt_gather_rows_2d_k<out0_type, in1_type><<<blocks, 256, 0, cudaStreamPerThread>>>(
    out0_p, in0_p, in1_p, N, E, C, blocks_per_row, jittor::device_index_fault());
CHECK(0 == cudaGetLastError());
"""

_GATHER_PAIRS_2D_HEADER = r"""
#include <stdint.h>
#include "ops/composite/index_bounds.h"

template <typename T, typename Idx0T, typename Idx1T>
__global__ __launch_bounds__(256) static void jt_gather_pairs_2d_k(
        T* __restrict__ out,
        const T* __restrict__ x,
        const Idx0T* __restrict__ idx0,
        const Idx1T* __restrict__ idx1,
        int64_t N,
        int64_t K,
        int64_t E,
        jittor::IndexFault* fault) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; e < E; e += stride) {
        const int64_t r = jittor::bounded_index(static_cast<int64_t>(idx0[e]), N, 0, fault);
        const int64_t c = jittor::bounded_index(static_cast<int64_t>(idx1[e]), K, 1, fault);
        out[e] = x[r * K + c];
    }
}
"""

_GATHER_PAIRS_2D_SRC = r"""
const int64_t N = (int64_t)in0_shape0;
const int64_t K = (int64_t)in0_shape1;
const int64_t E = (int64_t)in1_shape0;
if (E <= 0 || N <= 0 || K <= 0) return;
const int blocks = (int)std::min<int64_t>((E + 255) / 256, 65535);
jt_gather_pairs_2d_k<out0_type, in1_type, in2_type><<<blocks, 256, 0, cudaStreamPerThread>>>(
    out0_p, in0_p, in1_p, in2_p, N, K, E, jittor::device_index_fault());
CHECK(0 == cudaGetLastError());
"""


def _unwrap_row_scale_1d(t, e_dim, c_dim, dtype, dev):
    if (t.ndim != 2 or int(t.shape[0]) != e_dim or int(t.shape[1]) != c_dim
            or t.placement_backend != 1 or t.device_id != dev
            or _FAST_DTYPE_MAP.get(str(t.dtype)) != dtype):
        return None
    cur = t
    for _ in range(2):
        if cur.is_finished:
            break
        op = cur._producer_op()
        if op == "broadcast_to":
            break
        if op not in ("clone", "reshape"):
            return None
        ins = cur._inputs()
        if len(ins) != 1:
            return None
        nxt = ins[0]
        if (nxt.ndim != 2 or int(nxt.shape[0]) != e_dim or int(nxt.shape[1]) != c_dim
                or nxt.placement_backend != 1 or nxt.device_id != dev
                or _FAST_DTYPE_MAP.get(str(nxt.dtype)) != dtype):
            return None
        cur = nxt
    if c_dim == 1 and cur._storage_is_contiguous():
        return cur
    if cur.is_finished or cur._producer_op() != "broadcast_to":
        return None
    ins = cur._inputs()
    if len(ins) != 1:
        return None
    if e_dim > 1:
        # For non-singleton sources, BroadcastToOp sets storage_strides with
        # stride 0 on broadcast axes and non-zero stride on kept axes. Require
        # axis 0 to vary contiguously (row scale) and axis 1 to be broadcast.
        st = tuple(int(s) for s in cur._storage_strides())
        if len(st) != 2 or st[0] != 1 or (c_dim > 1 and st[1] != 0):
            return None
    src = ins[0]
    for _ in range(3):
        if (src.placement_backend != 1 or src.device_id != dev
                or _FAST_DTYPE_MAP.get(str(src.dtype)) != dtype):
            return None
        nd = src.ndim
        if nd == 1 and int(src.shape[0]) == e_dim and src._storage_is_contiguous():
            return src
        if nd == 2 and int(src.shape[0]) == e_dim and int(src.shape[1]) == 1 and src._storage_is_contiguous():
            return src
        if src.is_finished or src._producer_op() not in ("clone", "reshape"):
            return None
        s_ins = src._inputs()
        if len(s_ins) != 1:
            return None
        src = s_ins[0]
    return None


def _extract_row_scaled_source(source, e_dim, c_dim, dtype, dev, *, materialize=True):
    """Detect pending ``val * scale_col`` where ``val`` is ``(E, C)`` and ``scale`` is ``(E, 1)``/``(E,)``."""
    cur = source
    if not cur.is_finished and cur._producer_op() == "clone":
        ins = cur._inputs()
        if len(ins) == 1:
            cur = ins[0]
    if cur.is_finished or cur._producer_op() != "binary.multiply":
        return None
    ins = cur._inputs()
    if len(ins) != 2:
        return None
    lhs, rhs = ins[0], ins[1]
    sc = _unwrap_row_scale_1d(rhs, e_dim, c_dim, dtype, dev)
    if sc is not None:
        val = lhs
    else:
        sc = _unwrap_row_scale_1d(lhs, e_dim, c_dim, dtype, dev)
        if sc is None:
            return None
        val = rhs
    if (val.ndim != 2 or int(val.shape[0]) != e_dim or int(val.shape[1]) != c_dim
            or val.placement_backend != 1 or val.device_id != dev
            or _FAST_DTYPE_MAP.get(str(val.dtype)) != dtype):
        return None
    if not materialize:
        return val, sc
    val_c = val if val._storage_is_contiguous() else val.contiguous()
    return val_c, sc


def _supports_index_add_cuda(x, dim, index, source, alpha=1):
    if jt.flags.amp_reg or _output_requires_grad(x, source):
        return False
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var) and isinstance(source, jt.Var)):
        return False
    if x.placement_backend != 1 or index.placement_backend != 1 or source.placement_backend != 1:
        return False
    if x.device_id != index.device_id or x.device_id != source.device_id:
        return False
    dtype = _FAST_DTYPE_MAP.get(str(x.dtype))
    if dtype not in _INDEX_ADD_DTYPES or _FAST_DTYPE_MAP.get(str(source.dtype)) != dtype:
        return False
    if _IDX_INT_MAP.get(str(index.dtype)) is None:
        return False
    if x.ndim < 1 or source.ndim != x.ndim or index.ndim != 1:
        return False
    d = int(dim) if int(dim) >= 0 else int(dim) + x.ndim
    if d < 0 or d >= x.ndim:
        return False
    if int(source.shape[d]) != int(index.shape[0]):
        return False
    for axis in range(x.ndim):
        if axis != d and int(source.shape[axis]) != int(x.shape[axis]):
            return False
    if int(index.shape[0]) > 0 and any(int(s) <= 0 for s in x.shape):
        return False
    # Plain functional index_add belongs to zero-JIT precompiled fast_scatter;
    # keep this specialized kernel exclusively for fused pending row-scaled MoE sources.
    if d != 0 or x.ndim != 2:
        return False
    e_dim = int(index.shape[0])
    inner = int(x.shape[1])
    if e_dim <= 0 or inner < 32:
        return False
    blocks_per_row = max(1, min((inner + 255) // 256, 32))
    if e_dim * blocks_per_row > 65535:
        return False
    return _extract_row_scaled_source(
        source, e_dim, inner, dtype, x.device_id, materialize=False
    ) is not None


def _launch_index_add_cuda(x_c, d, idx_c, source, alpha, inplace_bound):
    outer = 1
    for a in range(d):
        outer *= int(x_c.shape[a])
    n_dim = int(x_c.shape[d])
    e_dim = int(idx_c.shape[0])
    inner = 1
    for a in range(d + 1, x_c.ndim):
        inner *= int(x_c.shape[a])
    dtype = _FAST_DTYPE_MAP.get(str(x_c.dtype)) or _dtype_name(x_c.dtype)
    scaled = None
    if d == 0 and x_c.ndim == 2 and e_dim > 0 and inner >= 32:
        blocks_per_row = max(1, min((inner + 255) // 256, 32))
        if e_dim * blocks_per_row <= 65535:
            scaled = _extract_row_scaled_source(source, e_dim, inner, dtype, x_c.device_id)
    if scaled is not None:
        val_c, scale_c = scaled
        data = {"N": n_dim, "E": e_dim, "inner": inner, "alpha": float(alpha)}
        if inplace_bound:
            data["_order_prepared_storage_writes"] = 1
            out, = jt.code(
                [x_c, idx_c, val_c, scale_c],
                [x_c],
                data=data,
                cuda_header=_INDEX_ADD_HEADER,
                cuda_src=_INDEX_ADD_SCALED_SRC,
                backend="cuda",
            )
            return out.stop_grad()
        return jt.code(
            x_c.shape,
            dtype,
            [x_c, idx_c, val_c, scale_c],
            data=data,
            cuda_header=_INDEX_ADD_HEADER,
            cuda_src=_INDEX_ADD_SCALED_SRC,
            backend="cuda",
        ).stop_grad()

    src_c = source if source._storage_is_contiguous() else source.contiguous()
    data = {
        "outer": outer,
        "N": n_dim,
        "E": e_dim,
        "inner": inner,
        "dim": d,
        "alpha": float(alpha),
    }
    if inplace_bound:
        data["_order_prepared_storage_writes"] = 1
        out, = jt.code(
            [x_c, idx_c, src_c],
            [x_c],
            data=data,
            cuda_header=_INDEX_ADD_HEADER,
            cuda_src=_INDEX_ADD_SRC,
            backend="cuda",
        )
        return out.stop_grad()
    return jt.code(
        x_c.shape,
        dtype,
        [x_c, idx_c, src_c],
        data=data,
        cuda_header=_INDEX_ADD_HEADER,
        cuda_src=_INDEX_ADD_SRC,
        backend="cuda",
    ).stop_grad()


@optional_kernel("tensor.index_add", _CUDA_BACKENDS, supports=_supports_index_add_cuda)
def _index_add_cuda(x, dim, index, source, alpha=1):
    d = int(dim) if int(dim) >= 0 else int(dim) + x.ndim
    x_c = x if x._storage_is_contiguous() else x.contiguous()
    idx_c = index if index._storage_is_contiguous() else index.contiguous()
    out = _launch_index_add_cuda(x_c, d, idx_c, source, alpha, inplace_bound=False)
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
    return out


def try_index_add_inplace_cuda(x, dim, index, source, alpha=1):
    """Zero-copy in-place CUDA ``index_add_`` using direct C++ eager or bound output aliasing."""
    from jittor._runtime.graph_replay import _capture_state as _gr_state
    if not jt.flags.no_grad or jt.flags.amp_reg or jt.flags.keep_graph or getattr(_gr_state, "stack", ()):
        return None
    if _CUDA_EAGER_INDEX_ADD_INPLACE is not None and dim == 0:
        eager = _CUDA_EAGER_INDEX_ADD_INPLACE(x, 0, index, source, float(alpha))
        if eager is not None:
            return eager
    if not (isinstance(x, jt.Var) and isinstance(index, jt.Var) and isinstance(source, jt.Var)):
        return None
    if x.placement_backend != 1 or index.placement_backend != 1 or source.placement_backend != 1:
        return None
    if x.device_id != index.device_id or x.device_id != source.device_id:
        return None
    if x._is_view() or not x._storage_is_contiguous():
        return None
    if source is x or index is x:
        return None
    if getattr(source, "_base", None) is x or getattr(index, "_base", None) is x:
        return None
    if x.is_finished:
        x_ptr = x._mem_ptr_now
        if x_ptr and ((source.is_finished and source._mem_ptr_now == x_ptr)
                      or (index.is_finished and index._mem_ptr_now == x_ptr)):
            return None
    if x.__dict__ and (len(x.__dict__) > 1 or "_jittor_torch_ext_mutable" not in x.__dict__):
        return None
    if x.requires_grad or source.requires_grad:
        return None
    dtype = _FAST_DTYPE_MAP.get(str(x.dtype))
    if dtype not in _INDEX_ADD_DTYPES or _FAST_DTYPE_MAP.get(str(source.dtype)) != dtype:
        return None
    if _IDX_INT_MAP.get(str(index.dtype)) is None:
        return None
    ndim = x.ndim
    if ndim < 1 or source.ndim != ndim or index.ndim != 1:
        return None
    d = int(dim) if int(dim) >= 0 else int(dim) + ndim
    if d < 0 or d >= ndim:
        return None
    e_dim = int(index.shape[0])
    if int(source.shape[d]) != e_dim:
        return None
    for axis in range(ndim):
        if axis != d and int(source.shape[axis]) != int(x.shape[axis]):
            return None
    if e_dim == 0:
        return x
    if any(int(s) <= 0 for s in x.shape):
        return None
    idx_c = index if index._storage_is_contiguous() else index.contiguous()
    out = _launch_index_add_cuda(x, d, idx_c, source, alpha, inplace_bound=True)
    x.assign(out)
    return x


def try_fast_advanced_getitem_cuda(x, slices):
    """Fast vectorized CUDA gather for 2D row/pair advanced indexing under ``no_grad``."""
    if _CUDA_INF_CODE is None or not x._storage_is_contiguous():
        return None
    if int(x.shape[0]) <= 0 or int(x.shape[1]) <= 0:
        return None
    dt = _FAST_DTYPE_MAP.get(str(x.dtype))
    if dt is None:
        return None
    dev = x.device_id
    # Pattern A: 2D row gather: x[idx], x[None, idx], x[idx, :], x[None, idx, :]
    idx = None
    leading_none = False
    if isinstance(slices, jt.Var):
        idx = slices
    elif isinstance(slices, tuple):
        n_s = len(slices)
        if n_s == 2:
            s0, s1 = slices
            if s0 is None and isinstance(s1, jt.Var):
                idx = s1
                leading_none = True
            elif isinstance(s0, jt.Var) and s1 == _FULL_SLICE:
                idx = s0
            elif isinstance(s0, jt.Var) and isinstance(s1, jt.Var):
                # Pattern B: x[idx0, idx1]
                if (s0.ndim == 1 and s1.ndim == 1
                        and s0.placement_backend == 1 and s1.placement_backend == 1
                        and s0.device_id == dev and s1.device_id == dev
                        and _IDX_INT_MAP.get(str(s0.dtype)) is not None
                        and _IDX_INT_MAP.get(str(s1.dtype)) is not None
                        and int(s0.shape[0]) == int(s1.shape[0])):
                    i0 = s0 if s0._storage_is_contiguous() else s0.contiguous()
                    i1 = s1 if s1._storage_is_contiguous() else s1.contiguous()
                    if (_CUDA_EAGER_GATHER_PAIRS_2D is not None and not jt.flags.keep_graph
                            and not jt.core.graph_capture_active()
                            and not jt.core._state_capture_active()):
                        if not x.is_finished and int(x.numel()) <= 65536:
                            x.sync(False, False)
                        eager = _CUDA_EAGER_GATHER_PAIRS_2D(x, i0, i1, False)
                        if eager is not None:
                            return eager
                    out = _CUDA_INF_CODE((int(i0.shape[0]),), dt, [x, i0, i1],
                                         _GATHER_PAIRS_2D_SRC, _GATHER_PAIRS_2D_HEADER)
                    if jt.flags.keep_graph == 2:
                        from jittor._runtime.step_capture import _remember_pure_code
                        out = _remember_pure_code(out)
                    return out
                return None
        elif n_s == 3:
            s0, s1, s2 = slices
            if s0 is None and isinstance(s1, jt.Var) and s2 == _FULL_SLICE:
                idx = s1
                leading_none = True
            elif isinstance(s0, jt.Var) and isinstance(s1, jt.Var) and s2 is None:
                # Pattern B: x[idx0, idx1, None]
                if (s0.ndim == 1 and s1.ndim == 1
                        and s0.placement_backend == 1 and s1.placement_backend == 1
                        and s0.device_id == dev and s1.device_id == dev
                        and _IDX_INT_MAP.get(str(s0.dtype)) is not None
                        and _IDX_INT_MAP.get(str(s1.dtype)) is not None
                        and int(s0.shape[0]) == int(s1.shape[0])):
                    i0 = s0 if s0._storage_is_contiguous() else s0.contiguous()
                    i1 = s1 if s1._storage_is_contiguous() else s1.contiguous()
                    if (_CUDA_EAGER_GATHER_PAIRS_2D is not None and not jt.flags.keep_graph
                            and not jt.core.graph_capture_active()
                            and not jt.core._state_capture_active()):
                        if not x.is_finished and int(x.numel()) <= 65536:
                            x.sync(False, False)
                        eager = _CUDA_EAGER_GATHER_PAIRS_2D(x, i0, i1, True)
                        if eager is not None:
                            return eager
                    out = _CUDA_INF_CODE((int(i0.shape[0]), 1), dt, [x, i0, i1],
                                         _GATHER_PAIRS_2D_SRC, _GATHER_PAIRS_2D_HEADER)
                    if jt.flags.keep_graph == 2:
                        from jittor._runtime.step_capture import _remember_pure_code
                        out = _remember_pure_code(out)
                    return out
                return None
    if idx is None:
        return None
    if (idx.ndim != 1 or idx.placement_backend != 1 or idx.device_id != dev
            or _IDX_INT_MAP.get(str(idx.dtype)) is None):
        return None
    idx_c = idx if idx._storage_is_contiguous() else idx.contiguous()
    if (_CUDA_EAGER_GATHER_ROWS_2D is not None and not jt.flags.keep_graph
            and not jt.core.graph_capture_active()
            and not jt.core._state_capture_active()):
        if not x.is_finished and int(x.numel()) <= 1048576:
            x.sync(False, False)
        eager = _CUDA_EAGER_GATHER_ROWS_2D(x, idx_c, leading_none)
        if eager is not None:
            return eager
    e_dim = int(idx_c.shape[0])
    c_dim = int(x.shape[1])
    out_shape = (1, e_dim, c_dim) if leading_none else (e_dim, c_dim)
    out = _CUDA_INF_CODE(out_shape, dt, [x, idx_c],
                         _GATHER_ROWS_2D_SRC, _GATHER_ROWS_2D_HEADER)
    if jt.flags.keep_graph == 2:
        from jittor._runtime.step_capture import _remember_pure_code
        out = _remember_pure_code(out)
    return out
