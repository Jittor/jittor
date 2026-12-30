"""Private CUDA inference kernel for merging split-KV attention states."""
from functools import lru_cache

from jittor._core.dtypes import dtype_name as _jittor_dtype_name

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from jittor_core import NanoString

_VIEW_PRODUCERS = frozenset(("getitem", "reshape", "transpose", "fuse_transpose"))


_MERGE_ATTN_STATES_HEADER = r"""
#include <math.h>
#include <stdint.h>

namespace jt_merge_attn {

template <typename T, bool WRITE_LSE>
__global__ void merge_attn_states_kernel(
    const T* __restrict__ p_out,
    const float* __restrict__ p_lse,
    const T* __restrict__ s_out,
    const float* __restrict__ s_lse,
    T* __restrict__ out,
    float* __restrict__ out_lse,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_size,
    int64_t cutoff,
    int64_t po_s0, int64_t po_s1, int64_t po_s2,
    int64_t pl_s0, int64_t pl_s1,
    int64_t so_s0, int64_t so_s1, int64_t so_s2,
    int64_t sl_s0, int64_t sl_s1) {
    const int64_t total_pairs = num_tokens * num_heads;
    for (int64_t pair = static_cast<int64_t>(blockIdx.x);
         pair < total_pairs;
         pair += static_cast<int64_t>(gridDim.x)) {
        const int64_t t = pair / num_heads;
        const int64_t h = pair % num_heads;
        const int64_t out_base = pair * head_size;
        const int64_t so_base = t * so_s0 + h * so_s1;
        const float sv_lse = s_lse[h * sl_s0 + t * sl_s1];
        if (t >= cutoff) {
            if (WRITE_LSE && threadIdx.x == 0) {
                out_lse[h * num_tokens + t] = sv_lse;
            }
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < head_size;
                 d += static_cast<int64_t>(blockDim.x)) {
                out[out_base + d] = s_out[so_base + d * so_s2];
            }
            continue;
        }
        const int64_t po_base = t * po_s0 + h * po_s1;
        float pl = p_lse[h * pl_s0 + t * pl_s1];
        float sl = sv_lse;
        const float pos_inf = INFINITY;
        const float neg_inf = -INFINITY;
        if (pl == pos_inf) pl = neg_inf;
        if (sl == pos_inf) sl = neg_inf;
        const bool has_nan = isnan(pl) || isnan(sl);
        const float max_lse = has_nan ? NAN : (pl > sl ? pl : sl);
        const bool both_empty = (!has_nan) && (max_lse == neg_inf);
        if (both_empty) {
            if (WRITE_LSE && threadIdx.x == 0) {
                out_lse[h * num_tokens + t] = neg_inf;
            }
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < head_size;
                 d += static_cast<int64_t>(blockDim.x)) {
                out[out_base + d] = p_out[po_base + d * po_s2];
            }
            continue;
        }
        if (!has_nan && pl == neg_inf) {
            if (WRITE_LSE && threadIdx.x == 0) {
                out_lse[h * num_tokens + t] = sl;
            }
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < head_size;
                 d += static_cast<int64_t>(blockDim.x)) {
                out[out_base + d] = s_out[so_base + d * so_s2];
            }
            continue;
        }
        if (!has_nan && sl == neg_inf) {
            if (WRITE_LSE && threadIdx.x == 0) {
                out_lse[h * num_tokens + t] = pl;
            }
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < head_size;
                 d += static_cast<int64_t>(blockDim.x)) {
                out[out_base + d] = p_out[po_base + d * po_s2];
            }
            continue;
        }
        const float p_se = expf(pl - max_lse);
        const float s_se = expf(sl - max_lse);
        const float out_se = p_se + s_se;
        if (WRITE_LSE && threadIdx.x == 0) {
            out_lse[h * num_tokens + t] = logf(out_se) + max_lse;
        }
        const float p_scale = p_se / out_se;
        const float s_scale = s_se / out_se;
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < head_size;
             d += static_cast<int64_t>(blockDim.x)) {
            const float pv = static_cast<float>(p_out[po_base + d * po_s2]);
            const float sv = static_cast<float>(s_out[so_base + d * so_s2]);
            out[out_base + d] = T(pv * p_scale + sv * s_scale);
        }
    }
}

}  // namespace jt_merge_attn
"""


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = stride
        stride *= int(shape[i])
    return tuple(strides)


def _dtype_itemsize(dtype):
    dsize = getattr(dtype, "dsize", None)
    if callable(dsize):
        return int(dsize())
    itemsize = getattr(dtype, "itemsize", None)
    if itemsize is not None:
        return int(itemsize)
    return int(NanoString(_jittor_dtype_name(dtype)).dsize())


def _storage_view_root(tensor):
    """Resolve the true inference storage carrier (immune to .data rebinding)."""
    root = tensor
    depth = 0
    seen = None
    while not root._storage_is_contiguous():
        if depth >= 4:
            if seen is None:
                seen = set()
            ptr = root.var_ptr
            if ptr in seen:
                return None
            seen.add(ptr)
        depth += 1
        parent = root._storage_view_base_object()
        if not isinstance(parent, jt.Var):
            if root.is_finished or root._producer_name() not in _VIEW_PRODUCERS:
                return None
            inputs = root._inputs()
            if not inputs or not isinstance(inputs[0], jt.Var):
                return None
            parent = inputs[0]
        root = parent
    a, b = root.dtype, tensor.dtype
    if a != b and _jittor_dtype_name(a) != _jittor_dtype_name(b):
        return None
    if root.placement_backend != tensor.placement_backend:
        return None
    if root.device_id >= 0 and tensor.device_id >= 0 and root.device_id != tensor.device_id:
        return None
    return root


def _strided_storage_layout(tensor):
    """Return ``(backing_var, strides, offset)`` for any non-negative strided view."""
    strides = tuple(int(s) for s in tensor._storage_strides())
    shape = tuple(int(s) for s in tensor.shape)
    if 0 in shape or len(strides) != len(shape) or min(strides) < 0:
        return None
    root = _storage_view_root(tensor)
    if root is None:
        return None
    offset = int(tensor._storage_offset()) - int(root._storage_offset())
    end = offset + sum((n - 1) * s for n, s in zip(shape, strides))
    if offset < 0 or end >= int(root.numel()):
        return None
    if tensor.is_finished:
        if not root.is_finished:
            return None
        root_addr = int(root._mem_ptr_now)
        t_addr = int(tensor._mem_ptr_now)
        elem_bytes = _dtype_itemsize(root.dtype)
        if not root_addr or not t_addr or t_addr != root_addr + offset * elem_bytes:
            return None
    elif root.is_finished and tensor._storage_view_base_object() is None and tensor is not root:
        return None
    return root.detach(), strides, offset


def _resolve_input_layout(tensor):
    layout = _strided_storage_layout(tensor)
    if layout is not None:
        return layout
    contig = tensor.detach().contiguous()
    return contig, _contiguous_strides(contig.shape), 0


@lru_cache(maxsize=4)
def _merge_attn_states_source(return_lse):
    write_lse = "true" if return_lse else "false"
    out_lse_arg = "out1_p" if return_lse else "nullptr"
    return r"""
    const int64_t num_tokens = static_cast<int64_t>(data["num_tokens"]);
    const int64_t num_heads = static_cast<int64_t>(data["num_heads"]);
    const int64_t head_size = static_cast<int64_t>(data["head_size"]);
    const int64_t cutoff = static_cast<int64_t>(data["cutoff"]);
    const int64_t total_pairs = num_tokens * num_heads;
    if (total_pairs > 0) {
        const int threads = (head_size <= 32) ? 32 : ((head_size <= 64) ? 64 : ((head_size <= 128) ? 128 : 256));
        const int blocks = (total_pairs > 65535) ? 65535 : static_cast<int>(total_pairs);
        jt_merge_attn::merge_attn_states_kernel<in0_type, __WRITE_LSE__><<<blocks, threads>>>(
            in0_p + static_cast<int64_t>(data["po_off"]),
            in1_p + static_cast<int64_t>(data["pl_off"]),
            in2_p + static_cast<int64_t>(data["so_off"]),
            in3_p + static_cast<int64_t>(data["sl_off"]),
            out0_p,
            __OUT_LSE_ARG__,
            num_tokens,
            num_heads,
            head_size,
            cutoff,
            static_cast<int64_t>(data["po_s0"]),
            static_cast<int64_t>(data["po_s1"]),
            static_cast<int64_t>(data["po_s2"]),
            static_cast<int64_t>(data["pl_s0"]),
            static_cast<int64_t>(data["pl_s1"]),
            static_cast<int64_t>(data["so_s0"]),
            static_cast<int64_t>(data["so_s1"]),
            static_cast<int64_t>(data["so_s2"]),
            static_cast<int64_t>(data["sl_s0"]),
            static_cast<int64_t>(data["sl_s1"]));
        CHECK(cudaGetLastError() == cudaSuccess);
    }
    """.replace("__WRITE_LSE__", write_lse).replace("__OUT_LSE_ARG__", out_lse_arg)


@optional_kernel(
    "nn.merge_attn_states.inference",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32"},
)
def _merge_attn_states_cuda(
    prefix_output,
    prefix_lse,
    suffix_output,
    suffix_lse,
    *,
    return_lse=False,
    prefill_tokens_with_context=None,
):
    """Merge prefix and suffix attention states on CUDA in a single fused launch."""
    tensors = (prefix_output, prefix_lse, suffix_output, suffix_lse)
    if not all(isinstance(t, jt.Var) for t in tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if any(int(t.placement_backend) not in (-1, 1) for t in tensors):
        return None
    try:
        po_shape = tuple(int(d) for d in prefix_output.shape)
        so_shape = tuple(int(d) for d in suffix_output.shape)
        pl_shape = tuple(int(d) for d in prefix_lse.shape)
        sl_shape = tuple(int(d) for d in suffix_lse.shape)
    except Exception:
        return None
    if len(po_shape) != 3 or so_shape != po_shape:
        return None
    tokens, heads, head_size = po_shape
    if pl_shape != (heads, tokens) or sl_shape != (heads, tokens):
        return None
    if tokens <= 0 or heads <= 0 or head_size <= 0:
        return None
    out_dtype = _jittor_dtype_name(prefix_output.dtype)
    if out_dtype not in ("float16", "bfloat16", "float32"):
        return None
    if _jittor_dtype_name(suffix_output.dtype) != out_dtype:
        return None
    if (_jittor_dtype_name(prefix_lse.dtype) != "float32"
            or _jittor_dtype_name(suffix_lse.dtype) != "float32"):
        return None
    if prefill_tokens_with_context is None:
        cutoff = tokens
    elif isinstance(prefill_tokens_with_context, bool) or not isinstance(prefill_tokens_with_context, int):
        return None
    else:
        cutoff = max(0, min(tokens, prefill_tokens_with_context))

    known_devs = {int(t.device_id) for t in tensors if int(t.device_id) >= 0}
    if len(known_devs) > 1:
        return None

    po_root, po_st, po_off = _resolve_input_layout(prefix_output)
    pl_root, pl_st, pl_off = _resolve_input_layout(prefix_lse)
    so_root, so_st, so_off = _resolve_input_layout(suffix_output)
    sl_root, sl_st, sl_off = _resolve_input_layout(suffix_lse)

    data = {
        "num_tokens": tokens,
        "num_heads": heads,
        "head_size": head_size,
        "cutoff": cutoff,
        "po_off": po_off,
        "po_s0": po_st[0],
        "po_s1": po_st[1],
        "po_s2": po_st[2],
        "pl_off": pl_off,
        "pl_s0": pl_st[0],
        "pl_s1": pl_st[1],
        "so_off": so_off,
        "so_s0": so_st[0],
        "so_s1": so_st[1],
        "so_s2": so_st[2],
        "sl_off": sl_off,
        "sl_s0": sl_st[0],
        "sl_s1": sl_st[1],
    }
    cuda_src = _merge_attn_states_source(bool(return_lse))
    inputs = [po_root, pl_root, so_root, sl_root]
    if return_lse:
        out, out_lse = jt.code(
            [po_shape, (heads, tokens)],
            [out_dtype, "float32"],
            inputs,
            cuda_header=_MERGE_ATTN_STATES_HEADER,
            cuda_src=cuda_src,
            data=data,
        )
        return _stop_grad_outputs((out, out_lse))
    out = jt.code(
        po_shape,
        out_dtype,
        inputs,
        cuda_header=_MERGE_ATTN_STATES_HEADER,
        cuda_src=cuda_src,
        data=data,
    )
    return _stop_grad_outputs(out)
