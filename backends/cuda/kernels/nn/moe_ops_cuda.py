"""Private CUDA inference kernels for MoE reduction, permutation, and block alignment."""
from functools import lru_cache

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from .fused_attention_f32_cuda import _view_root


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = stride
        stride *= int(shape[i])
    return tuple(strides)


def _strided_storage_layout(tensor):
    """Return ``(backing_var, strides, offset)`` for any non-negative strided view."""
    strides = tuple(int(s) for s in tensor._storage_strides())
    shape = tuple(int(s) for s in tensor.shape)
    if 0 in shape or len(strides) != len(shape) or min(strides) < 0:
        return None
    root = _view_root(tensor, training=False)
    if root is None:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((n - 1) * s for n, s in zip(shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    return root.detach(), strides, offset


def _resolve_input_layout(tensor):
    layout = _strided_storage_layout(tensor)
    if layout is not None:
        return layout
    contig = tensor.detach().contiguous()
    return contig, _contiguous_strides(contig.shape), 0


def _same_cuda_device(tensors):
    if any(int(t.placement_backend) not in (-1, 1) for t in tensors):
        return False
    known_devs = {int(t.device_id) for t in tensors if int(t.device_id) >= 0}
    return len(known_devs) <= 1


_MOE_OPS_HEADER = r"""
#include <math.h>
#include <stdint.h>

namespace jt_moe_ops {

template <typename T, typename RouteT, typename MapT, bool HAS_ROUTES, bool HAS_MAP>
__global__ void moe_sum_kernel(
    const T* __restrict__ x,
    const RouteT* __restrict__ routes,
    const MapT* __restrict__ expert_map,
    T* __restrict__ out,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden,
    int64_t map_len,
    int64_t x_s0, int64_t x_s1, int64_t x_s2,
    int64_t r_s0, int64_t r_s1) {
    const int64_t total = num_tokens * hidden;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t t = idx / hidden;
        const int64_t h = idx % hidden;
        const int64_t x_base = t * x_s0 + h * x_s2;
        float acc = 0.0f;
        for (int64_t k = 0; k < topk; ++k) {
            bool valid = true;
            if (HAS_ROUTES) {
                const int64_t expert = static_cast<int64_t>(routes[t * r_s0 + k * r_s1]);
                valid = (expert >= 0);
                if (HAS_MAP && valid) {
                    if (expert < map_len) {
                        valid = (static_cast<int64_t>(expert_map[expert]) >= 0);
                    } else {
                        valid = false;
                    }
                }
            }
            if (valid) {
                acc += static_cast<float>(x[x_base + k * x_s1]);
            }
        }
        out[idx] = T(acc);
    }
}

template <typename BitsT, typename IdxT>
__global__ void moe_shuffle_rows_kernel(
    const BitsT* __restrict__ src,
    const IdxT* __restrict__ row_map,
    BitsT* __restrict__ dst,
    int64_t src_rows,
    int64_t dst_rows,
    int64_t width,
    int64_t src_s0, int64_t src_s1,
    int64_t map_s0) {
    const int64_t total = dst_rows * width;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t row = idx / width;
        const int64_t col = idx % width;
        const int64_t src_row = static_cast<int64_t>(row_map[row * map_s0]);
        if (src_row >= 0 && src_row < src_rows) {
            dst[idx] = src[src_row * src_s0 + col * src_s1];
        } else {
            dst[idx] = BitsT(0);
        }
    }
}

template <typename T, typename IdxT>
__global__ void moe_unpermute_kernel(
    const T* __restrict__ src,
    const float* __restrict__ weights,
    const IdxT* __restrict__ inv_idx,
    T* __restrict__ out,
    int64_t num_tokens,
    int64_t topk,
    int64_t width,
    int64_t expanded_rows,
    int64_t src_s0, int64_t src_s1,
    int64_t w_s0, int64_t w_s1,
    int64_t inv_s0, int64_t inv_s1) {
    const int64_t total = num_tokens * width;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t t = idx / width;
        const int64_t d = idx % width;
        float acc = 0.0f;
        for (int64_t k = 0; k < topk; ++k) {
            const int64_t src_row = static_cast<int64_t>(inv_idx[t * inv_s0 + k * inv_s1]);
            if (src_row >= 0 && src_row < expanded_rows) {
                const float w = weights[t * w_s0 + k * w_s1];
                const float val = static_cast<float>(src[src_row * src_s0 + d * src_s1]);
                acc = fmaf(w, val, acc);
            }
        }
        out[idx] = T(acc);
    }
}

template <typename RouteT, typename MapT, bool HAS_MAP>
__device__ __forceinline__ int64_t read_mapped_expert(
    const RouteT* __restrict__ routes,
    const MapT* __restrict__ expert_map,
    int64_t i,
    int64_t n,
    int64_t num_experts,
    int64_t map_len) {
    if (i >= n) return -1;
    int64_t e = static_cast<int64_t>(routes[i]);
    if (e < 0 || e >= num_experts) return -1;
    if (HAS_MAP) {
        if (e >= map_len) return -1;
        e = static_cast<int64_t>(expert_map[e]);
        if (e < 0 || e >= num_experts) return -1;
    }
    return e;
}

template <typename RouteT, typename MapT, typename OffsetT, bool HAS_MAP>
__global__ void moe_align_count_kernel(
    const RouteT* __restrict__ routes,
    const MapT* __restrict__ expert_map,
    OffsetT* __restrict__ offsets,
    int64_t n,
    int64_t num_experts,
    int64_t block_size,
    int64_t map_len) {
    __shared__ int64_t smem[256];
    const int tid = threadIdx.x;
    for (int64_t e = static_cast<int64_t>(blockIdx.x);
         e < num_experts;
         e += static_cast<int64_t>(gridDim.x)) {
        int64_t count = 0;
        for (int64_t i = tid; i < n; i += blockDim.x) {
            if (read_mapped_expert<RouteT, MapT, HAS_MAP>(
                    routes, expert_map, i, n, num_experts, map_len) == e) {
                ++count;
            }
        }
        smem[tid] = count;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] += smem[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            const int64_t c = smem[0];
            offsets[e] = static_cast<OffsetT>(((c + block_size - 1) / block_size) * block_size);
        }
        __syncthreads();
    }
}

template <typename OffsetT>
__global__ void moe_align_prefix_kernel(
    OffsetT* __restrict__ offsets,
    int32_t* __restrict__ total_post_pad,
    int64_t num_experts) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int64_t running = 0;
        for (int64_t e = 0; e < num_experts; ++e) {
            const int64_t padded = static_cast<int64_t>(offsets[e]);
            offsets[e] = static_cast<OffsetT>(running);
            running += padded;
        }
        total_post_pad[0] = static_cast<int32_t>(running);
    }
}

__global__ void moe_align_init_kernel(
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int64_t n,
    int64_t capacity,
    int64_t num_blocks) {
    const int32_t pad_val = static_cast<int32_t>(n);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < capacity;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        sorted_ids[i] = pad_val;
    }
    for (int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         b < num_blocks;
         b += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        expert_ids[b] = -1;
    }
}

template <typename RouteT, typename MapT, typename OffsetT, bool HAS_MAP>
__global__ void moe_align_group_kernel(
    const RouteT* __restrict__ routes,
    const MapT* __restrict__ expert_map,
    const OffsetT* __restrict__ offsets,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int64_t n,
    int64_t num_experts,
    int64_t block_size,
    int64_t capacity,
    int64_t num_blocks,
    int64_t map_len) {
    __shared__ int32_t scan[256];
    const int tid = threadIdx.x;
    for (int64_t e = static_cast<int64_t>(blockIdx.x);
         e < num_experts;
         e += static_cast<int64_t>(gridDim.x)) {
        const int64_t base = static_cast<int64_t>(offsets[e]);
        int64_t used = 0;
        for (int64_t start = 0; start < n; start += 256) {
            const int64_t i = start + tid;
            const int32_t match = (read_mapped_expert<RouteT, MapT, HAS_MAP>(
                routes, expert_map, i, n, num_experts, map_len) == e) ? 1 : 0;
            scan[tid] = match;
            __syncthreads();
            for (int offset = 1; offset < 256; offset <<= 1) {
                const int32_t add = (tid >= offset) ? scan[tid - offset] : 0;
                __syncthreads();
                if (tid >= offset) scan[tid] += add;
                __syncthreads();
            }
            if (match) {
                const int64_t rank = used + static_cast<int64_t>(scan[tid]) - 1;
                const int64_t dest = base + rank;
                if (dest < capacity) {
                    sorted_ids[dest] = static_cast<int32_t>(i);
                }
                if ((rank % block_size) == 0) {
                    const int64_t blk = dest / block_size;
                    if (blk < num_blocks) {
                        expert_ids[blk] = static_cast<int32_t>(e);
                    }
                }
            }
            used += static_cast<int64_t>(scan[255]);
            __syncthreads();
        }
    }
}

}  // namespace jt_moe_ops
"""


@lru_cache(maxsize=8)
def _moe_sum_source(has_routes, has_map):
    route_t = "in1_type" if has_routes else "int32_t"
    map_t = "in2_type" if has_map else "int32_t"
    route_ptr = 'in1_p + static_cast<int64_t>(data["r_off"])' if has_routes else "nullptr"
    map_ptr = 'in2_p + static_cast<int64_t>(data["m_off"])' if has_map else "nullptr"
    hr = "true" if has_routes else "false"
    hm = "true" if has_map else "false"
    return (
        r"""
        const int64_t num_tokens = static_cast<int64_t>(data["num_tokens"]);
        const int64_t topk = static_cast<int64_t>(data["topk"]);
        const int64_t hidden = static_cast<int64_t>(data["hidden"]);
        const int64_t map_len = static_cast<int64_t>(data["map_len"]);
        const int64_t total = num_tokens * hidden;
        if (total > 0) {
            const int threads = 256;
            const int64_t raw_blocks = (total + threads - 1) / threads;
            const int blocks = (raw_blocks > 65535) ? 65535 : static_cast<int>(raw_blocks);
            jt_moe_ops::moe_sum_kernel<in0_type, __ROUTE_T__, __MAP_T__, __HR__, __HM__>
                <<<blocks, threads>>>(
                    in0_p + static_cast<int64_t>(data["x_off"]),
                    __ROUTE_PTR__,
                    __MAP_PTR__,
                    out0_p,
                    num_tokens,
                    topk,
                    hidden,
                    map_len,
                    static_cast<int64_t>(data["x_s0"]),
                    static_cast<int64_t>(data["x_s1"]),
                    static_cast<int64_t>(data["x_s2"]),
                    static_cast<int64_t>(data["r_s0"]),
                    static_cast<int64_t>(data["r_s1"]));
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__ROUTE_T__", route_t)
        .replace("__MAP_T__", map_t)
        .replace("__HR__", hr)
        .replace("__HM__", hm)
        .replace("__ROUTE_PTR__", route_ptr)
        .replace("__MAP_PTR__", map_ptr)
    )


@optional_kernel(
    "nn.moe_sum.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "int32", "int64"},
)
def _moe_sum_cuda(x, *, topk_ids=None, expert_map=None):
    """Sum routed expert outputs sequentially in FP32 on CUDA."""
    tensors = [x]
    if topk_ids is not None:
        tensors.append(topk_ids)
        if expert_map is not None:
            tensors.append(expert_map)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    try:
        x_shape = tuple(int(d) for d in x.shape)
    except Exception:
        return None
    if len(x_shape) != 3:
        return None
    tokens, topk, hidden = x_shape
    if tokens <= 0 or topk <= 0 or hidden <= 0:
        return None
    out_dtype = _jittor_dtype_name(x.dtype)
    if out_dtype not in ("float16", "bfloat16", "float32"):
        return None
    has_routes = topk_ids is not None
    has_map = has_routes and expert_map is not None
    if has_routes:
        if (tuple(int(d) for d in topk_ids.shape) != (tokens, topk)
                or _jittor_dtype_name(topk_ids.dtype) not in ("int32", "int64")):
            return None
        if has_map:
            if (expert_map.ndim != 1
                    or _jittor_dtype_name(expert_map.dtype) not in ("int32", "int64")):
                return None

    x_root, x_st, x_off = _resolve_input_layout(x)
    inputs = [x_root]
    data = {
        "num_tokens": tokens,
        "topk": topk,
        "hidden": hidden,
        "map_len": 0,
        "x_off": x_off,
        "x_s0": x_st[0],
        "x_s1": x_st[1],
        "x_s2": x_st[2],
        "r_off": 0,
        "r_s0": 0,
        "r_s1": 0,
        "m_off": 0,
    }
    if has_routes:
        r_root, r_st, r_off = _resolve_input_layout(topk_ids)
        inputs.append(r_root)
        data["r_off"] = r_off
        data["r_s0"] = r_st[0]
        data["r_s1"] = r_st[1]
        if has_map:
            m_len = int(expert_map.shape[0])
            if m_len == 0:
                return None
            m_root = expert_map.detach().contiguous()
            inputs.append(m_root)
            data["map_len"] = m_len
            data["m_off"] = 0

    out = jt.code(
        (tokens, hidden),
        out_dtype,
        inputs,
        cuda_header=_MOE_OPS_HEADER,
        cuda_src=_moe_sum_source(has_routes, has_map),
        data=data,
    )
    return _stop_grad_outputs(out)


@lru_cache(maxsize=4)
def _moe_shuffle_rows_source(elem_bytes):
    bits_t = "uint32_t" if elem_bytes == 4 else "uint16_t"
    return r"""
    const int64_t src_rows = static_cast<int64_t>(data["src_rows"]);
    const int64_t dst_rows = static_cast<int64_t>(data["dst_rows"]);
    const int64_t width = static_cast<int64_t>(data["width"]);
    const int64_t total = dst_rows * width;
    if (total > 0) {
        const int threads = 256;
        const int64_t raw_blocks = (total + threads - 1) / threads;
        const int blocks = (raw_blocks > 65535) ? 65535 : static_cast<int>(raw_blocks);
        jt_moe_ops::moe_shuffle_rows_kernel<__BITS_T__, in1_type><<<blocks, threads>>>(
            reinterpret_cast<const __BITS_T__*>(in0_p + static_cast<int64_t>(data["src_off"])),
            in1_p + static_cast<int64_t>(data["map_off"]),
            reinterpret_cast<__BITS_T__*>(out0_p),
            src_rows,
            dst_rows,
            width,
            static_cast<int64_t>(data["src_s0"]),
            static_cast<int64_t>(data["src_s1"]),
            static_cast<int64_t>(data["map_s0"]));
        CHECK(cudaGetLastError() == cudaSuccess);
    }
    """.replace("__BITS_T__", bits_t)


@optional_kernel(
    "nn.moe_shuffle_rows.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "int32", "int64"},
)
def _moe_shuffle_rows_cuda(source, dst2src_map):
    """Gather rows by index map on CUDA, zero-filling out-of-range sentinel rows."""
    tensors = (source, dst2src_map)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    try:
        src_shape = tuple(int(d) for d in source.shape)
        map_shape = tuple(int(d) for d in dst2src_map.shape)
    except Exception:
        return None
    if len(src_shape) != 2 or len(map_shape) != 1:
        return None
    src_rows, width = src_shape
    dst_rows = map_shape[0]
    if src_rows <= 0 or dst_rows <= 0 or width <= 0:
        return None
    out_dtype = _jittor_dtype_name(source.dtype)
    if out_dtype not in ("float16", "bfloat16", "float32"):
        return None
    if _jittor_dtype_name(dst2src_map.dtype) not in ("int32", "int64"):
        return None

    src_root, src_st, src_off = _resolve_input_layout(source)
    map_root, map_st, map_off = _resolve_input_layout(dst2src_map)
    elem_bytes = 4 if out_dtype == "float32" else 2
    data = {
        "src_rows": src_rows,
        "dst_rows": dst_rows,
        "width": width,
        "src_off": src_off,
        "src_s0": src_st[0],
        "src_s1": src_st[1],
        "map_off": map_off,
        "map_s0": map_st[0],
    }
    out = jt.code(
        (dst_rows, width),
        out_dtype,
        [src_root, map_root],
        cuda_header=_MOE_OPS_HEADER,
        cuda_src=_moe_shuffle_rows_source(elem_bytes),
        data=data,
    )
    return _stop_grad_outputs(out)


@lru_cache(maxsize=2)
def _moe_unpermute_source():
    return r"""
    const int64_t num_tokens = static_cast<int64_t>(data["num_tokens"]);
    const int64_t topk = static_cast<int64_t>(data["topk"]);
    const int64_t width = static_cast<int64_t>(data["width"]);
    const int64_t expanded_rows = static_cast<int64_t>(data["expanded_rows"]);
    const int64_t total = num_tokens * width;
    if (total > 0) {
        const int threads = 256;
        const int64_t raw_blocks = (total + threads - 1) / threads;
        const int blocks = (raw_blocks > 65535) ? 65535 : static_cast<int>(raw_blocks);
        jt_moe_ops::moe_unpermute_kernel<in0_type, in2_type><<<blocks, threads>>>(
            in0_p + static_cast<int64_t>(data["src_off"]),
            in1_p + static_cast<int64_t>(data["w_off"]),
            in2_p + static_cast<int64_t>(data["inv_off"]),
            out0_p,
            num_tokens,
            topk,
            width,
            expanded_rows,
            static_cast<int64_t>(data["src_s0"]),
            static_cast<int64_t>(data["src_s1"]),
            static_cast<int64_t>(data["w_s0"]),
            static_cast<int64_t>(data["w_s1"]),
            static_cast<int64_t>(data["inv_s0"]),
            static_cast<int64_t>(data["inv_s1"]));
        CHECK(cudaGetLastError() == cudaSuccess);
    }
    """


@optional_kernel(
    "nn.moe_unpermute.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "int32", "int64"},
)
def _moe_unpermute_cuda(permuted_hidden_states, topk_weights, inv_permuted_idx):
    """Weighted FP32 FMA unpermute reduction on CUDA."""
    tensors = (permuted_hidden_states, topk_weights, inv_permuted_idx)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    try:
        src_shape = tuple(int(d) for d in permuted_hidden_states.shape)
        w_shape = tuple(int(d) for d in topk_weights.shape)
        inv_shape = tuple(int(d) for d in inv_permuted_idx.shape)
    except Exception:
        return None
    if len(src_shape) != 2 or len(w_shape) != 2:
        return None
    expanded_rows, width = src_shape
    tokens, topk = w_shape
    if tokens <= 0 or topk <= 0 or width <= 0 or expanded_rows <= 0:
        return None
    if inv_shape not in ((tokens, topk), (tokens * topk,)):
        return None
    out_dtype = _jittor_dtype_name(permuted_hidden_states.dtype)
    if out_dtype not in ("float16", "bfloat16", "float32"):
        return None
    if _jittor_dtype_name(topk_weights.dtype) != "float32":
        return None
    if _jittor_dtype_name(inv_permuted_idx.dtype) not in ("int32", "int64"):
        return None

    src_root, src_st, src_off = _resolve_input_layout(permuted_hidden_states)
    w_root, w_st, w_off = _resolve_input_layout(topk_weights)
    if len(inv_shape) == 1:
        inv_root, inv_st1, inv_off = _resolve_input_layout(inv_permuted_idx)
        inv_s0, inv_s1 = topk * inv_st1[0], inv_st1[0]
    else:
        inv_root, inv_st2, inv_off = _resolve_input_layout(inv_permuted_idx)
        inv_s0, inv_s1 = inv_st2[0], inv_st2[1]

    data = {
        "num_tokens": tokens,
        "topk": topk,
        "width": width,
        "expanded_rows": expanded_rows,
        "src_off": src_off,
        "src_s0": src_st[0],
        "src_s1": src_st[1],
        "w_off": w_off,
        "w_s0": w_st[0],
        "w_s1": w_st[1],
        "inv_off": inv_off,
        "inv_s0": inv_s0,
        "inv_s1": inv_s1,
    }
    out = jt.code(
        (tokens, width),
        out_dtype,
        [src_root, w_root, inv_root],
        cuda_header=_MOE_OPS_HEADER,
        cuda_src=_moe_unpermute_source(),
        data=data,
    )
    return _stop_grad_outputs(out)


@lru_cache(maxsize=4)
def _moe_align_source(has_map):
    map_t = "in1_type" if has_map else "int32_t"
    map_ptr = "in1_p" if has_map else "nullptr"
    hm = "true" if has_map else "false"
    return (
        r"""
        const int64_t n = static_cast<int64_t>(data["n"]);
        const int64_t num_experts = static_cast<int64_t>(data["num_experts"]);
        const int64_t block_size = static_cast<int64_t>(data["block_size"]);
        const int64_t capacity = static_cast<int64_t>(data["capacity"]);
        const int64_t num_blocks = static_cast<int64_t>(data["num_blocks"]);
        const int64_t map_len = static_cast<int64_t>(data["map_len"]);
        const int expert_blocks = (num_experts > 65535) ? 65535 : static_cast<int>(num_experts);
        if (expert_blocks > 0) {
            jt_moe_ops::moe_align_count_kernel<in0_type, __MAP_T__, out3_type, __HM__>
                <<<expert_blocks, 256>>>(
                    in0_p, __MAP_PTR__, out3_p, n, num_experts, block_size, map_len);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        jt_moe_ops::moe_align_prefix_kernel<out3_type><<<1, 1>>>(out3_p, out2_p, num_experts);
        CHECK(cudaGetLastError() == cudaSuccess);
        const int64_t max_init = (capacity > num_blocks) ? capacity : num_blocks;
        if (max_init > 0) {
            const int64_t raw_init = (max_init + 255) / 256;
            const int init_blocks = (raw_init > 65535) ? 65535 : static_cast<int>(raw_init);
            jt_moe_ops::moe_align_init_kernel<<<init_blocks, 256>>>(
                out0_p, out1_p, n, capacity, num_blocks);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        if (n > 0 && expert_blocks > 0) {
            jt_moe_ops::moe_align_group_kernel<in0_type, __MAP_T__, out3_type, __HM__>
                <<<expert_blocks, 256>>>(
                    in0_p, __MAP_PTR__, out3_p, out0_p, out1_p,
                    n, num_experts, block_size, capacity, num_blocks, map_len);
            CHECK(cudaGetLastError() == cudaSuccess);
        }
        """
        .replace("__MAP_T__", map_t)
        .replace("__MAP_PTR__", map_ptr)
        .replace("__HM__", hm)
    )


@optional_kernel(
    "nn.moe_align_block_size.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"int32", "int64"},
)
def _moe_align_block_size_cuda(topk_ids, num_experts, block_size, *, expert_map=None):
    """Deterministic CUDA block-aligned expert grouping returning ``(sorted_ids, expert_ids, total)``."""
    tensors = (topk_ids,) if expert_map is None else (topk_ids, expert_map)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not _same_cuda_device(tensors):
        return None
    if topk_ids.ndim != 2 or _jittor_dtype_name(topk_ids.dtype) not in ("int32", "int64"):
        return None
    if (isinstance(num_experts, bool) or not isinstance(num_experts, int)
            or not 1 <= num_experts <= 1048576):
        return None
    if (isinstance(block_size, bool) or not isinstance(block_size, int)
            or not 1 <= block_size <= 2147483647):
        return None
    n = int(topk_ids.shape[0]) * int(topk_ids.shape[1])
    if n <= 0 or n > 2147483647:
        return None
    capacity = n + num_experts * (block_size - 1)
    if n < num_experts:
        capacity = min(capacity, n * block_size)
    if capacity > 2147483647:
        return None
    num_blocks = (capacity + block_size - 1) // block_size
    has_map = expert_map is not None
    if has_map:
        if (expert_map.ndim != 1
                or _jittor_dtype_name(expert_map.dtype) not in ("int32", "int64")):
            return None
        map_len = int(expert_map.shape[0])
        if map_len == 0:
            return None
    else:
        map_len = 0

    flat_routes = topk_ids.detach().reshape((-1,)).contiguous()
    inputs = [flat_routes]
    if has_map:
        inputs.append(expert_map.detach().contiguous())
    data = {
        "n": n,
        "num_experts": num_experts,
        "block_size": block_size,
        "capacity": capacity,
        "num_blocks": num_blocks,
        "map_len": map_len,
    }
    sorted_ids, expert_ids, total_post_pad, _ = jt.code(
        [(capacity,), (num_blocks,), (1,), (num_experts,)],
        ["int32", "int32", "int32", "int64"],
        inputs,
        cuda_header=_MOE_OPS_HEADER,
        cuda_src=_moe_align_source(has_map),
        data=data,
    )
    return _stop_grad_outputs((sorted_ids, expert_ids, total_post_pad))
