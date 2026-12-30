"""Private CUDA kernel for ordered in-place flat-indexed storage writes."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source

_INDEX_DTYPES = ("int32", "int64")
_VALUE_DTYPES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
)
_PROVABLY_FRESH_PRODUCERS = frozenset((
    "array",
    "empty",
    "copy",
    "contiguous",
    "device_copy",
    "concat",
    "matmul",
    "reduce",
    "random",
    "index",
    "reindex",
    "reindex_reduce",
    "where",
))

_INDEXED_WRITE_HEADER = r"""
#include <stdint.h>

namespace jt_indexed_write {

template <typename IdxT>
__global__ void mark_write_winners_kernel(
        const IdxT* __restrict__ indices,
        unsigned long long* __restrict__ winners,
        int64_t n,
        int64_t dst_numel,
        int64_t bucket_len) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         i < n; i += stride) {
        const int64_t pos = static_cast<int64_t>(indices[i]);
        if (pos >= 0 && pos < dst_numel) {
            atomicMax(
                winners + (pos % bucket_len),
                static_cast<unsigned long long>(i + 1));
        }
    }
}

template <typename IdxT>
__device__ __forceinline__ bool is_last_writer(
        const IdxT* __restrict__ indices,
        const unsigned long long* __restrict__ winners,
        int64_t i,
        int64_t pos,
        int64_t bucket_len) {
    const int64_t hi_p1 = static_cast<int64_t>(winners[pos % bucket_len]);
    if (hi_p1 == i + 1) return true;
    if (hi_p1 < i + 1) return false;
    // Fast reject when the bucket winner itself targets the same destination pos.
    if (static_cast<int64_t>(indices[hi_p1 - 1]) == pos) return false;
    // Hash collision: verify no later index in (i, hi_p1 - 1) targets pos.
    for (int64_t j = hi_p1 - 2; j > i; --j) {
        if (static_cast<int64_t>(indices[j]) == pos) return false;
    }
    return true;
}

template <typename IdxT, typename ValT>
__global__ void indexed_write_kernel(
        const IdxT* __restrict__ indices,
        const ValT* __restrict__ values,
        const unsigned long long* __restrict__ winners,
        ValT* __restrict__ dst,
        int64_t n,
        int64_t dst_numel,
        int64_t bucket_len) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         i < n; i += stride) {
        const int64_t pos = static_cast<int64_t>(indices[i]);
        if (pos >= 0 && pos < dst_numel) {
            if (is_last_writer(indices, winners, i, pos, bucket_len)) {
                dst[pos] = values[i];
            }
        }
    }
}

}  // namespace jt_indexed_write
"""


def _cuda_placement_ok(*tensors):
    dev_id = None
    for tensor in tensors:
        if not isinstance(tensor, jt.Var):
            return False
        placement = getattr(tensor, "placement_backend", -1)
        if placement not in (-1, 1):
            return False
        did = getattr(tensor, "device_id", -1)
        if did >= 0:
            if dev_id is None:
                dev_id = did
            elif dev_id != did:
                return False
    return True


def _storage_token_identity(tensor):
    try:
        info = tensor._saved_storage_version()
        if len(info) >= 2:
            return int(info[1])
    except Exception:
        pass
    return None


def _is_pending_shared_storage(tensor):
    if bool(getattr(tensor, "is_finished", False)):
        return False
    if int(getattr(tensor, "_mem_ptr_now", 0) or 0) != 0:
        return False
    try:
        prod = tensor._producer_name()
    except Exception:
        return True
    if prod in _PROVABLY_FRESH_PRODUCERS:
        return False
    if prod == "broadcast_to":
        try:
            return bool(tensor._producer_is_view())
        except Exception:
            return True
    return True


def _var_identity_key(tensor):
    vid = getattr(tensor, "id", None)
    vptr = getattr(tensor, "var_ptr", None)
    if vid is not None or vptr is not None:
        return (int(vid) if vid is not None else -1, int(vptr) if vptr is not None else -1)
    return ("py", id(tensor))


def _physical_byte_span(tensor):
    ptr = int(getattr(tensor, "_mem_ptr_now", 0) or 0)
    if ptr <= 0:
        return None, False
    try:
        numel = int(tensor.numel())
        nbytes = int(tensor.nbytes)
    except Exception:
        return None, True
    if numel <= 0 or nbytes <= 0:
        return None, False
    dsize = nbytes // numel
    if dsize <= 0:
        return None, True
    try:
        shape = tuple(int(s) for s in tensor.shape)
        strides = tuple(int(s) for s in tensor._storage_strides())
    except Exception:
        return None, True
    if len(shape) != len(strides):
        return (ptr, ptr + nbytes), not bool(tensor._storage_is_contiguous())
    lo_d = 0
    hi_d = 0
    for dim, st in zip(shape, strides):
        if dim > 1:
            delta = (dim - 1) * st * dsize
            if delta < 0:
                lo_d += delta
            else:
                hi_d += delta
    return (ptr + lo_d, ptr + hi_d + dsize), False


def _is_owned_contiguous_output(tensor):
    if not tensor._storage_is_contiguous():
        return False
    if tensor._is_view():
        return False
    if not bool(getattr(tensor, "is_finished", False)) and tensor._producer_is_view():
        return False
    try:
        if int(tensor._storage_offset()) != 0:
            return False
    except Exception:
        pass
    if getattr(tensor, "_base", None) is not None:
        return False
    return True


def _collect_storage_info(tensor):
    tokens = set()
    var_keys = set()
    spans = []
    pending_shared = False
    queue = [tensor]
    seen = set()
    while queue:
        cur = queue.pop()
        if cur is None:
            continue
        vkey = _var_identity_key(cur)
        if vkey in seen:
            continue
        seen.add(vkey)
        var_keys.add(vkey)
        tok = _storage_token_identity(cur)
        if tok is not None:
            tokens.add(tok)
        ptr = int(getattr(cur, "_mem_ptr_now", 0) or 0)
        if ptr > 0:
            span, unknown_span = _physical_byte_span(cur)
            if span is not None:
                spans.append(span)
            if unknown_span:
                pending_shared = True
        else:
            is_view_prod = False
            if not bool(getattr(cur, "is_finished", False)):
                try:
                    is_view_prod = bool(cur._producer_is_view())
                except Exception:
                    is_view_prod = False
            if not is_view_prod and _is_pending_shared_storage(cur):
                pending_shared = True

        base = getattr(cur, "_base", None)
        if base is not None:
            queue.append(base)
        for meth in ("_storage_view_base_object", "_view_base_object"):
            fn = getattr(cur, meth, None)
            if fn is not None:
                try:
                    cand = fn()
                except Exception:
                    cand = None
                if cand is not None:
                    queue.append(cand)
        if not bool(getattr(cur, "is_finished", False)):
            try:
                if cur._producer_is_view():
                    inp0 = cur._input(0)
                    if inp0 is not None:
                        queue.append(inp0)
            except Exception:
                pass
    return tokens, var_keys, spans, pending_shared


def _spans_overlap(spans_a, spans_b):
    for a0, a1 in spans_a:
        for b0, b1 in spans_b:
            if a0 < b1 and b0 < a1:
                return True
    return False


def _isolate_overlapping_inputs(inputs, target):
    t_tokens, t_keys, t_spans, t_pending = _collect_storage_info(target)
    isolated = []
    for inp in inputs:
        if not inp._storage_is_contiguous():
            isolated.append(inp.contiguous())
            continue
        i_tokens, i_keys, i_spans, i_pending = _collect_storage_info(inp)
        shares = (
            bool(i_keys & t_keys)
            or bool(i_tokens & t_tokens)
            or _spans_overlap(i_spans, t_spans)
            or (t_pending and (bool(i_spans) or i_pending))
            or (i_pending and bool(t_spans))
        )
        isolated.append(inp.clone() if shares else inp)
    return tuple(isolated)


@optional_kernel(
    "kernels.indexed_write_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes=set(_VALUE_DTYPES),
)
def _indexed_write_cuda(dst, indices, values):
    if not _cuda_placement_ok(dst, indices, values):
        return None
    dst_dtype = _jittor_dtype_name(dst.dtype)
    if (
        dst_dtype not in _VALUE_DTYPES
        or _jittor_dtype_name(values.dtype) != dst_dtype
        or _jittor_dtype_name(indices.dtype) not in _INDEX_DTYPES
    ):
        return None
    if not jt.flags.no_grad and bool(dst.requires_grad):
        return None
    if not _is_owned_contiguous_output(dst):
        return None
    n = int(indices.numel())
    dst_numel = int(dst.numel())
    if n <= 0 or dst_numel <= 0:
        return dst

    indices, values = _isolate_overlapping_inputs((indices, values), dst)
    bucket_len = min(dst_numel, 65536)
    with jt.no_grad(), jt.flag_scope(amp_reg=0), _device_scope_like(dst, prefer_reference=True):
        winners = jt.empty((bucket_len,), dtype="int64")
    cuda_src = cached_source(
        r"""
        const int64_t n = static_cast<int64_t>(in0->num);
        const int64_t dst_numel = static_cast<int64_t>(out0->num);
        const int64_t bucket_len = static_cast<int64_t>(out1->num);
        constexpr int THREADS = 256;
        int64_t blocks = (n + THREADS - 1) / THREADS;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0 && dst_numel > 0 && bucket_len > 0) {
            auto* winners_p = reinterpret_cast<unsigned long long*>(out1_p);
            CHECK(cudaMemsetAsync(
                winners_p, 0, static_cast<size_t>(bucket_len) * sizeof(unsigned long long)) == cudaSuccess);
            jt_indexed_write::mark_write_winners_kernel<in0_type>
                <<<static_cast<int>(blocks), THREADS>>>(
                    in0_p, winners_p, n, dst_numel, bucket_len);
            CHECK(0 == cudaGetLastError());
            jt_indexed_write::indexed_write_kernel<in0_type, in1_type>
                <<<static_cast<int>(blocks), THREADS>>>(
                    in0_p, in1_p, winners_p, out0_p, n, dst_numel, bucket_len);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {},
    )
    dst_trainable = bool(dst.requires_grad)
    with jt.no_grad(), jt.flag_scope(amp_reg=0):
        jt.code(
            [indices, values],
            [dst, winners],
            cuda_header=_INDEXED_WRITE_HEADER,
            cuda_src=cuda_src,
            data={"_order_prepared_storage_writes": 1},
        )
    if dst_trainable and not dst.requires_grad:
        dst.start_grad()
    return dst
