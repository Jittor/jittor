"""Private CUDA inference kernels for paged KV caches (5D, 4D BHSD, 4D BSHD)."""
from functools import lru_cache

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like as _device_scope_like

import jittor as jt
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source


_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INDEX_DTYPES = ("int32", "int64")
_VALID_LAYOUTS = ("auto", "5d", "bhsd", "bshd")
_INSPECT_ERRORS = (AttributeError, RuntimeError, TypeError, ValueError)
_PROVABLY_FRESH_PRODUCERS = frozenset((
    "array", "empty", "copy", "contiguous", "device_copy", "concat",
    "matmul", "reduce", "random", "index", "reindex", "reindex_reduce", "where",
))

_KV_SCATTER_AND_CHECK_HEADER = r"""
#include <stdint.h>

namespace jt_kv_cache {

template <typename SlotT>
__global__ void mark_slot_winners_kernel(
        const SlotT* __restrict__ slots,
        unsigned long long* __restrict__ bucket_max_tok_p1,
        int64_t num_tokens,
        int64_t slot_capacity,
        int64_t bucket_len) {
    for (int64_t tok = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         tok < num_tokens;
         tok += static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x)) {
        const int64_t slot = static_cast<int64_t>(slots[tok]);
        if (slot >= 0 && slot < slot_capacity) {
            const int64_t b = slot % bucket_len;
            atomicMax(&bucket_max_tok_p1[b], static_cast<unsigned long long>(tok + 1));
        }
    }
}

template <typename SlotT>
__device__ __forceinline__ bool thread_is_slot_winner(
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        int64_t tok,
        int64_t slot,
        int64_t bucket_len) {
    const unsigned long long hi_p1 = bucket_max_tok_p1[slot % bucket_len];
    if (hi_p1 == static_cast<unsigned long long>(tok + 1)) return true;
    if (hi_p1 < static_cast<unsigned long long>(tok + 1)) return false;
    const int64_t hi_tok = static_cast<int64_t>(hi_p1 - 1ULL);
    for (int64_t j = tok + 1; j <= hi_tok; ++j) {
        if (static_cast<int64_t>(slots[j]) == slot) return false;
    }
    return true;
}

template <typename SlotT>
__device__ __forceinline__ bool block_is_slot_winner(
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        int64_t tok,
        int64_t slot,
        int64_t bucket_len) {
    const unsigned long long hi_p1 = bucket_max_tok_p1[slot % bucket_len];
    if (hi_p1 == static_cast<unsigned long long>(tok + 1)) return true;
    if (hi_p1 < static_cast<unsigned long long>(tok + 1)) return false;
    const int64_t hi_tok = static_cast<int64_t>(hi_p1 - 1ULL);
    int found = 0;
    for (int64_t j = tok + 1 + static_cast<int64_t>(threadIdx.x);
         j <= hi_tok; j += static_cast<int64_t>(blockDim.x)) {
        if (static_cast<int64_t>(slots[j]) == slot) {
            found = 1;
            break;
        }
    }
    return __syncthreads_or(found) == 0;
}

template <typename CuT>
__global__ void check_cu_seqlens_q_kernel(
        const CuT* __restrict__ cu_seqlens_q,
        int32_t* __restrict__ err_flag,
        int64_t num_requests,
        int64_t total_tokens) {
    if (threadIdx.x == 0) {
        if (static_cast<int64_t>(cu_seqlens_q[0]) != 0
                || static_cast<int64_t>(cu_seqlens_q[num_requests]) != total_tokens) {
            atomicOr(err_flag, 1);
        }
    }
    for (int64_t r = static_cast<int64_t>(threadIdx.x);
         r < num_requests; r += static_cast<int64_t>(blockDim.x)) {
        if (static_cast<int64_t>(cu_seqlens_q[r + 1]) < static_cast<int64_t>(cu_seqlens_q[r])) {
            atomicOr(err_flag, 1);
        }
    }
}

}  // namespace jt_kv_cache
"""


def _cuda_placement_ok(*tensors):
    """Return True when all tensors are jt.Vars compatible with one CUDA device."""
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


def _ensure_contiguous(tensor):
    return tensor if tensor._storage_is_contiguous() else tensor.contiguous()


def _storage_token_identity(tensor):
    try:
        info = tensor._saved_storage_version()
        if len(info) >= 2:
            return int(info[1])
    except _INSPECT_ERRORS:
        pass
    return None


def _is_pending_shared_storage(tensor):
    if bool(getattr(tensor, "is_finished", False)):
        return False
    if int(getattr(tensor, "_mem_ptr_now", 0) or 0) != 0:
        return False
    try:
        prod = tensor._producer_name()
    except _INSPECT_ERRORS:
        return True
    if prod in _PROVABLY_FRESH_PRODUCERS:
        return False
    if prod == "broadcast_to":
        try:
            return bool(tensor._producer_is_view())
        except _INSPECT_ERRORS:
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
    except _INSPECT_ERRORS:
        return None, True
    if numel <= 0 or nbytes <= 0:
        return None, False
    dsize = nbytes // numel
    if dsize <= 0:
        return None, True
    try:
        shape = tuple(int(s) for s in tensor.shape)
        strides = tuple(int(s) for s in tensor._storage_strides())
    except _INSPECT_ERRORS:
        return None, True
    if len(shape) != len(strides):
        return (ptr, ptr + nbytes), not bool(tensor._storage_is_contiguous())
    lo_d = sum((d - 1) * s * dsize for d, s in zip(shape, strides) if d > 1 and s < 0)
    hi_d = sum((d - 1) * s * dsize for d, s in zip(shape, strides) if d > 1 and s > 0)
    return (ptr + lo_d, ptr + hi_d + dsize), False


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
            span, unknown = _physical_byte_span(cur)
            if span is not None:
                spans.append(span)
            if unknown:
                pending_shared = True
        else:
            is_view_prod = False
            if not bool(getattr(cur, "is_finished", False)):
                try:
                    is_view_prod = bool(cur._producer_is_view())
                except _INSPECT_ERRORS:
                    pending_shared = True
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
                except _INSPECT_ERRORS:
                    cand = None
                    pending_shared = True
                if cand is not None:
                    queue.append(cand)
        if not bool(getattr(cur, "is_finished", False)):
            try:
                if cur._producer_is_view():
                    inp0 = cur._input(0)
                    if inp0 is not None:
                        queue.append(inp0)
            except _INSPECT_ERRORS:
                pending_shared = True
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


def _resolve_cache_layout(cache_shape, layout, *, num_kv_heads=None,
                          num_heads=None, head_dim=None):
    """Resolve and validate ``('5d' | 'bhsd' | 'bshd', num_blocks, block_size, kv_heads, head_dim)``.

    Matches ``jittor.nn.paged_attention._resolve_kv_layout`` identically: when
    ``layout == 'auto'`` on a 4D cache and both middle axes satisfy the
    inference predicate, returns ``None`` so the caller rejects the ambiguity.
    """
    if layout not in _VALID_LAYOUTS:
        return None
    ndim = len(cache_shape)
    if ndim == 5:
        if layout not in ("auto", "5d"):
            return None
        num_blocks, kv_pair, block_size, kv_heads, dim = cache_shape
        if kv_pair != 2 or num_blocks < 0 or block_size <= 0 or kv_heads <= 0 or dim <= 0:
            return None
        if num_kv_heads is not None and kv_heads != num_kv_heads:
            return None
        if head_dim is not None and dim != head_dim:
            return None
        if num_heads is not None and (num_heads <= 0 or num_heads % kv_heads != 0):
            return None
        return ("5d", num_blocks, block_size, kv_heads, dim)
    if ndim == 4:
        if layout == "5d":
            return None
        num_blocks, d1, d2, width = cache_shape
        if num_blocks < 0 or d1 <= 0 or d2 <= 0 or width <= 0 or (width % 2) != 0:
            return None
        dim = width // 2
        if head_dim is not None and dim != head_dim:
            return None
        if layout == "auto":
            if num_kv_heads is not None:
                can_bhsd = (d1 == num_kv_heads)
                can_bshd = (d2 == num_kv_heads)
            elif num_heads is not None:
                if num_heads <= 0:
                    return None
                can_bhsd = (num_heads % d1 == 0)
                can_bshd = (num_heads % d2 == 0)
            else:
                return None
            if can_bhsd and can_bshd:
                return None
            if can_bhsd:
                resolved = "bhsd"
            elif can_bshd:
                resolved = "bshd"
            else:
                return None
        else:
            resolved = layout
        if resolved == "bhsd":
            kv_heads, block_size = d1, d2
        else:
            block_size, kv_heads = d1, d2
        if num_kv_heads is not None and kv_heads != num_kv_heads:
            return None
        if num_heads is not None and (num_heads <= 0 or num_heads % kv_heads != 0):
            return None
        return (resolved, num_blocks, block_size, kv_heads, dim)
    return None


@optional_kernel("nn.reshape_and_cache_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"float16", "bfloat16", "float32", "int32", "int64"})
def _reshape_and_cache_cuda(key, value, kv_cache, slot_mapping, layout="auto"):
    """Scatter ``key`` and ``value`` into a 5D, 4D BHSD, or 4D BSHD paged KV cache."""
    if not _cuda_placement_ok(key, value, kv_cache, slot_mapping):
        return None
    if _output_requires_grad(key, value, kv_cache, slot_mapping):
        return None
    if not kv_cache._storage_is_contiguous():
        return None
    try:
        key_shape = tuple(int(size) for size in key.shape)
        value_shape = tuple(int(size) for size in value.shape)
        cache_shape = tuple(int(size) for size in kv_cache.shape)
    except Exception:
        return None
    if len(key_shape) != 3 or value_shape != key_shape:
        return None
    num_tokens, kv_heads, head_dim = key_shape
    if kv_heads <= 0 or head_dim <= 0:
        return None
    resolved_info = _resolve_cache_layout(
        cache_shape, layout, num_kv_heads=kv_heads, head_dim=head_dim
    )
    if resolved_info is None:
        return None
    resolved, num_blocks, block_size, _kh, _dim = resolved_info
    if slot_mapping.ndim != 1 or int(slot_mapping.shape[0]) != num_tokens:
        return None
    value_dtypes = {_jittor_dtype_name(tensor.dtype) for tensor in (key, value, kv_cache)}
    if len(value_dtypes) != 1:
        return None
    dtype = value_dtypes.pop()
    if dtype not in _FLOAT_DTYPES:
        return None
    if _jittor_dtype_name(slot_mapping.dtype) not in _INDEX_DTYPES:
        return None
    if num_tokens == 0 or num_blocks == 0:
        return kv_cache

    key, value, slot_mapping = _isolate_overlapping_inputs(
        (key, value, slot_mapping), kv_cache
    )
    slot_mapping = slot_mapping.reshape((-1,))
    slot_capacity = num_blocks * block_size
    bucket_len = min(slot_capacity, 65536)
    with _device_scope_like(kv_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        bucket_buf = jt.zeros((bucket_len,), dtype="uint64").stop_grad()

    if resolved == "5d":
        cuda_src = cached_source(r"""
        __global__ static void reshape_and_cache_5d(
                const in0_type* __restrict__ key,
                const in1_type* __restrict__ value,
                const in2_type* __restrict__ slots,
                const unsigned long long* __restrict__ bucket_max_tok_p1,
                out0_type* __restrict__ cache,
                int64_t total,
                int64_t slot_capacity,
                int64_t bucket_len) {
            constexpr int64_t BLOCK_SIZE = %(block_size)d;
            constexpr int64_t TOKEN_STRIDE = %(token_stride)d;
            int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            int64_t stride = (int64_t)blockDim.x * gridDim.x;
            for (; index < total; index += stride) {
                int64_t token = index / TOKEN_STRIDE;
                int64_t slot = static_cast<int64_t>(slots[token]);
                if (slot < 0 || slot >= slot_capacity) continue;
                if (!jt_kv_cache::thread_is_slot_winner(slots, bucket_max_tok_p1, token, slot, bucket_len)) {
                    continue;
                }
                int64_t block = slot / BLOCK_SIZE;
                int64_t offset = slot %% BLOCK_SIZE;
                int64_t within_token = index - token * TOKEN_STRIDE;
                int64_t key_index =
                    ((block * 2 * BLOCK_SIZE + offset) * TOKEN_STRIDE) + within_token;
                int64_t value_index = key_index + BLOCK_SIZE * TOKEN_STRIDE;
                cache[key_index] = out0_type(key[index]);
                cache[value_index] = out0_type(value[index]);
            }
        }
        int64_t num_tokens = in0_shape0;
        int64_t total = in0->num;
        int64_t slot_capacity = (int64_t)out0_shape0 * %(block_size)d;
        int64_t bucket_len = (int64_t)out1_shape0;
        auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
        int threads = 256;
        if (total > 0 && slot_capacity > 0 && bucket_len > 0) {
            CHECK(cudaMemsetAsync(b_ptr, 0, (size_t)bucket_len * sizeof(unsigned long long)) == cudaSuccess);
            int64_t m_blocks = (num_tokens + threads - 1) / threads;
            if (m_blocks > 65535) m_blocks = 65535;
            jt_kv_cache::mark_slot_winners_kernel<<<(int)m_blocks, threads>>>(
                in2_p, b_ptr, num_tokens, slot_capacity, bucket_len);
            CHECK(0 == cudaGetLastError());
            int blocks = (int)((total + threads - 1) / threads);
            if (blocks > 4096) blocks = 4096;
            reshape_and_cache_5d<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, b_ptr, out0_p, total, slot_capacity, bucket_len);
        }
        CHECK(0 == cudaGetLastError());
        """, {
            "block_size": block_size,
            "token_stride": kv_heads * head_dim,
        })
    else:
        cuda_src = _scatter_4d_source(resolved, kv_heads, head_dim, block_size, dtype)

    cache_trainable = bool(kv_cache.requires_grad)
    jt.code(
        [key, value, slot_mapping],
        [kv_cache, bucket_buf],
        cuda_header=_KV_SCATTER_AND_CHECK_HEADER,
        cuda_src=cuda_src,
        data={"_order_prepared_storage_writes": 1},
    )
    if cache_trainable and not kv_cache.requires_grad:
        kv_cache.start_grad()
    return kv_cache


@lru_cache(maxsize=128)
def _scatter_4d_source(layout, kv_heads, head_dim, block_size, dtype):
    """4D interleaved KV scatter (BHSD or BSHD) with runtime-guarded 128-bit vector copies."""
    elem_bytes = 4 if dtype == "float32" else 2
    vec_elems = 16 // elem_bytes
    can_vec = (head_dim % vec_elems == 0)
    dst_offset_expr = (
        "((block * KV_HEADS + kh) * BLOCK_SIZE + offset) * (2 * HEAD_DIM)"
        if layout == "bhsd"
        else "((block * BLOCK_SIZE + offset) * KV_HEADS + kh) * (2 * HEAD_DIM)"
    )
    if can_vec:
        vec_chunks = head_dim // vec_elems
        return r"""
        __global__ static void reshape_and_cache_4d_vec_%(layout)s(
                const in0_type* __restrict__ key,
                const in1_type* __restrict__ value,
                const in2_type* __restrict__ slots,
                const unsigned long long* __restrict__ bucket_max_tok_p1,
                out0_type* __restrict__ cache,
                int64_t num_tokens,
                int64_t slot_capacity,
                int64_t bucket_len) {
            constexpr int64_t KV_HEADS = %(kv_heads)d;
            constexpr int64_t HEAD_DIM = %(head_dim)d;
            constexpr int64_t BLOCK_SIZE = %(block_size)d;
            constexpr int VEC = %(vec_chunks)d;
            const int64_t total_heads = num_tokens * KV_HEADS;
            for (int64_t h_idx = (int64_t)blockIdx.x; h_idx < total_heads; h_idx += (int64_t)gridDim.x) {
                const int64_t token = h_idx / KV_HEADS;
                const int64_t kh = h_idx - token * KV_HEADS;
                const int64_t slot = static_cast<int64_t>(slots[token]);
                if (slot < 0 || slot >= slot_capacity) continue;
                if (!jt_kv_cache::block_is_slot_winner(
                        slots, bucket_max_tok_p1, token, slot, bucket_len)) {
                    continue;
                }
                const int64_t block = slot / BLOCK_SIZE;
                const int64_t offset = slot %% BLOCK_SIZE;
                const in0_type* k_src = key + h_idx * HEAD_DIM;
                const in1_type* v_src = value + h_idx * HEAD_DIM;
                out0_type* dst = cache + %(dst_offset_expr)s;
                const bool aligned =
                    ((reinterpret_cast<uintptr_t>(k_src) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(v_src) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(dst) & 15) == 0);
                if (aligned) {
                    const uint4* k4 = reinterpret_cast<const uint4*>(k_src);
                    const uint4* v4 = reinterpret_cast<const uint4*>(v_src);
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    for (int lane = threadIdx.x; lane < VEC; lane += blockDim.x) {
                        d4[lane] = k4[lane];
                        d4[lane + VEC] = v4[lane];
                    }
                } else {
                    for (int d = threadIdx.x; d < (int)HEAD_DIM; d += blockDim.x) {
                        dst[d] = out0_type(k_src[d]);
                        dst[d + HEAD_DIM] = out0_type(v_src[d]);
                    }
                }
            }
        }
        int64_t num_tokens = in0_shape0;
        int64_t slot_capacity = (int64_t)out0_shape0 * %(block_size)d;
        int64_t bucket_len = (int64_t)out1_shape0;
        auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
        int64_t total_heads = num_tokens * %(kv_heads)d;
        int threads = %(vec_chunks)d < 32 ? 32 : (%(vec_chunks)d > 256 ? 256 : %(vec_chunks)d);
        int blocks = total_heads > 4096 ? 4096 : (int)total_heads;
        if (blocks > 0 && slot_capacity > 0 && bucket_len > 0) {
            CHECK(cudaMemsetAsync(b_ptr, 0, (size_t)bucket_len * sizeof(unsigned long long)) == cudaSuccess);
            int64_t m_blocks = (num_tokens + 255) / 256;
            if (m_blocks > 65535) m_blocks = 65535;
            jt_kv_cache::mark_slot_winners_kernel<<<(int)m_blocks, 256>>>(
                in2_p, b_ptr, num_tokens, slot_capacity, bucket_len);
            CHECK(0 == cudaGetLastError());
            reshape_and_cache_4d_vec_%(layout)s<<<blocks, threads>>>(
                in0_p, in1_p, in2_p, b_ptr, out0_p, num_tokens, slot_capacity, bucket_len);
        }
        CHECK(0 == cudaGetLastError());
        """ % {
            "layout": layout,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "block_size": block_size,
            "vec_chunks": vec_chunks,
            "dst_offset_expr": dst_offset_expr,
        }
    return r"""
    __global__ static void reshape_and_cache_4d_scalar_%(layout)s(
            const in0_type* __restrict__ key,
            const in1_type* __restrict__ value,
            const in2_type* __restrict__ slots,
            const unsigned long long* __restrict__ bucket_max_tok_p1,
            out0_type* __restrict__ cache,
            int64_t total,
            int64_t slot_capacity,
            int64_t bucket_len) {
        constexpr int64_t KV_HEADS = %(kv_heads)d;
        constexpr int64_t HEAD_DIM = %(head_dim)d;
        constexpr int64_t BLOCK_SIZE = %(block_size)d;
        constexpr int64_t TOKEN_STRIDE = KV_HEADS * HEAD_DIM;
        int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        int64_t stride = (int64_t)blockDim.x * gridDim.x;
        for (; index < total; index += stride) {
            int64_t token = index / TOKEN_STRIDE;
            int64_t slot = static_cast<int64_t>(slots[token]);
            if (slot < 0 || slot >= slot_capacity) continue;
            if (!jt_kv_cache::thread_is_slot_winner(slots, bucket_max_tok_p1, token, slot, bucket_len)) {
                continue;
            }
            int64_t rem = index - token * TOKEN_STRIDE;
            int64_t kh = rem / HEAD_DIM;
            int64_t d = rem - kh * HEAD_DIM;
            int64_t block = slot / BLOCK_SIZE;
            int64_t offset = slot %% BLOCK_SIZE;
            out0_type* dst = cache + %(dst_offset_expr)s;
            dst[d] = out0_type(key[index]);
            dst[d + HEAD_DIM] = out0_type(value[index]);
        }
    }
    int64_t num_tokens = in0_shape0;
    int64_t total = in0->num;
    int64_t slot_capacity = (int64_t)out0_shape0 * %(block_size)d;
    int64_t bucket_len = (int64_t)out1_shape0;
    auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
    int threads = 256;
    if (total > 0 && slot_capacity > 0 && bucket_len > 0) {
        CHECK(cudaMemsetAsync(b_ptr, 0, (size_t)bucket_len * sizeof(unsigned long long)) == cudaSuccess);
        int64_t m_blocks = (num_tokens + threads - 1) / threads;
        if (m_blocks > 65535) m_blocks = 65535;
        jt_kv_cache::mark_slot_winners_kernel<<<(int)m_blocks, threads>>>(
            in2_p, b_ptr, num_tokens, slot_capacity, bucket_len);
        CHECK(0 == cudaGetLastError());
        int blocks = (int)((total + threads - 1) / threads);
        if (blocks > 4096) blocks = 4096;
        reshape_and_cache_4d_scalar_%(layout)s<<<blocks, threads>>>(
            in0_p, in1_p, in2_p, b_ptr, out0_p, total, slot_capacity, bucket_len);
    }
    CHECK(0 == cudaGetLastError());
    """ % {
        "layout": layout,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "block_size": block_size,
        "dst_offset_expr": dst_offset_expr,
    }


def _kv_ptr_exprs(layout):
    """Return ``(key_ptr_expr, val_ptr_expr)`` C++ snippets for ``block, offset, kv_head``."""
    if layout == "5d":
        return (
            "cache + ((block * 2 * BLOCK_SIZE + offset) * KV_HEADS + kv_head) * HEAD_DIM",
            "key + (int64_t)BLOCK_SIZE * KV_HEADS * HEAD_DIM",
        )
    if layout == "bhsd":
        return (
            "cache + ((block * KV_HEADS + kv_head) * BLOCK_SIZE + offset) * (2 * HEAD_DIM)",
            "key + HEAD_DIM",
        )
    return (
        "cache + ((block * BLOCK_SIZE + offset) * KV_HEADS + kv_head) * (2 * HEAD_DIM)",
        "key + HEAD_DIM",
    )


def _decode_load_helpers(head_dim, dtype):
    """Shared vectorized+alignment-safe register loader for 1 <= head_dim <= 256."""
    pack = "float4" if dtype == "float32" else "uint2"
    return r"""
    __device__ __forceinline__ int decode_dim(int lane, int i) {
        constexpr int FULL = (%(head_dim)d / 128) * 4;
        return i < FULL ? (i / 4) * 128 + lane * 4 + i %% 4 : i * 32 + lane;
    }

    __device__ __forceinline__ void decode_load(const in0_type* src, float* dst, int lane) {
        constexpr int D = %(head_dim)d;
        constexpr int FULL = (D / 128) * 4;
        using Pack = %(pack)s;
        #pragma unroll
        for (int i = 0; i < FULL; i += 4) {
            const in0_type* p = src + decode_dim(lane, i);
            in0_type values[4];
            if (D %% 4 == 0 && (reinterpret_cast<uintptr_t>(p) & (sizeof(Pack) - 1)) == 0) {
                Pack packed = *reinterpret_cast<const Pack*>(p);
                memcpy(values, &packed, sizeof(packed));
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) values[j] = p[j];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst[i + j] = static_cast<float>(values[j]);
        }
        #pragma unroll
        for (int i = FULL; i < (D + 31) / 32; ++i) {
            int d = decode_dim(lane, i);
            dst[i] = d < D ? static_cast<float>(src[d]) : 0.0f;
        }
    }
    """ % {"head_dim": head_dim, "pack": pack}


@optional_kernel("nn.paged_attention_decode_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"float16", "bfloat16", "float32", "int32", "int64"})
def _paged_attention_decode_cuda(
    query,
    kv_cache,
    seq_lens,
    block_table,
    softmax_scale,
    layout="auto",
    cu_seqlens_q=None,
    num_segments=8,
):
    """Decode one token per request from a 5D, 4D BHSD, or 4D BSHD paged KV cache.

    When ``cu_seqlens_q`` is supplied (a device ``jt.Var``), runs the 8-warp
    device-indexed causal kernel directly against ``cu_seqlens_q`` so ragged
    batches with empty requests (e.g. ``[0, 0, 2]``) are never misrouted.
    Eager execution checks ``err_flag`` via a 4-byte host readback; graph
    capture (``keep_graph=2``) skips the host readback and relies on in-kernel
    bounds guards.
    """
    tensors = (query, kv_cache, seq_lens, block_table)
    if cu_seqlens_q is not None:
        tensors = tensors + (cu_seqlens_q,)
    if not _cuda_placement_ok(*tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not kv_cache._storage_is_contiguous():
        return None
    try:
        query_shape = tuple(int(s) for s in query.shape)
        cache_shape = tuple(int(s) for s in kv_cache.shape)
        table_shape = tuple(int(s) for s in block_table.shape)
        scale = float(softmax_scale)
        segs = int(num_segments)
    except Exception:
        return None
    if len(query_shape) != 3 or len(table_shape) != 2:
        return None
    requests, query_heads, head_dim = query_shape
    if requests <= 0 or query_heads <= 0 or head_dim <= 0 or head_dim > 256:
        return None
    resolved_info = _resolve_cache_layout(
        cache_shape, layout, num_heads=query_heads, head_dim=head_dim
    )
    if resolved_info is None:
        return None
    resolved, _num_blocks, block_size, kv_heads, _dim = resolved_info
    if table_shape[0] != requests or int(seq_lens.numel()) < requests:
        return None
    dtype = _jittor_dtype_name(query.dtype)
    if dtype != _jittor_dtype_name(kv_cache.dtype) or dtype not in _FLOAT_DTYPES:
        return None
    if _jittor_dtype_name(seq_lens.dtype) not in _INDEX_DTYPES:
        return None
    if _jittor_dtype_name(block_table.dtype) not in _INDEX_DTYPES:
        return None
    if not (scale > 0 and scale < float("inf")):
        return None

    query = _ensure_contiguous(query)
    seq_lens = _ensure_contiguous(seq_lens).reshape((-1,))
    block_table = _ensure_contiguous(block_table)

    if cu_seqlens_q is not None:
        if (_jittor_dtype_name(cu_seqlens_q.dtype) not in _INDEX_DTYPES
                or int(cu_seqlens_q.numel()) != requests + 1):
            return None
        cu_seqlens_q = _ensure_contiguous(cu_seqlens_q).reshape((-1,))
        cuda_src = _prefill_source(
            resolved, query_heads, kv_heads, head_dim, block_size, dtype, scale
        )
        out_res, err_flag = jt.code(
            [query_shape, (1,)],
            [query.dtype, "int32"],
            (query, kv_cache, cu_seqlens_q, seq_lens, block_table),
            cuda_header=_KV_SCATTER_AND_CHECK_HEADER,
            cuda_src=cuda_src,
        )
        if int(getattr(jt.flags, "keep_graph", 0)) != 2 and int(err_flag.numpy()[0]) != 0:
            raise ValueError(
                "malformed cu_seqlens_q: must start at 0, be non-decreasing, and end at total_tokens"
            )
        return _stop_grad_outputs(out_res)

    group = query_heads // kv_heads
    if segs < 1 or segs > 16:
        segs = 8
    if (resolved in ("bhsd", "bshd") and head_dim == 128
            and dtype in ("bfloat16", "float16") and 1 <= group <= 8):
        partial_src = _gqa_decode_splitk_source(
            resolved, kv_heads, group, block_size, segs, scale
        )
        partial = jt.code(
            (requests, query_heads, segs, head_dim + 2),
            jt.float32,
            (query, kv_cache, block_table, seq_lens),
            cuda_src=partial_src,
        )
        merge_src = _merge_segments_source(head_dim)
        return _stop_grad_outputs(
            jt.code(query_shape, query.dtype, (partial, seq_lens), cuda_src=merge_src)
        )

    cuda_src = _decode_source(resolved, query_heads, kv_heads, head_dim, block_size, dtype, scale)
    return _stop_grad_outputs(
        jt.code(query_shape, query.dtype, (query, kv_cache, seq_lens, block_table), cuda_src=cuda_src)
    )


@lru_cache(maxsize=128)
def _decode_source(layout, query_heads, kv_heads, head_dim, block_size, dtype, scale):
    """Cache by layer parameters only. Batch, table, and pool extents are runtime inputs."""
    key_expr, val_expr = _kv_ptr_exprs(layout)
    helpers = _decode_load_helpers(head_dim, dtype)
    return helpers + r"""
    __global__ static void paged_attention_decode_%(layout)s(
            const in0_type* __restrict__ query, const in1_type* __restrict__ cache,
            const in2_type* __restrict__ seq_lens, const in3_type* __restrict__ block_table,
            out0_type* __restrict__ output, int64_t requests, int64_t max_blocks, int64_t num_blocks) {
        constexpr int HEAD_DIM = %(head_dim)d;
        constexpr int ELEMS = (HEAD_DIM + 31) / 32;
        constexpr int NUM_WARPS = 8;
        constexpr int64_t BLOCK_SIZE = %(block_size)d;
        constexpr int64_t KV_HEADS = %(kv_heads)d;
        constexpr int64_t QUERY_HEADS = %(query_heads)d;
        __shared__ float maxima[NUM_WARPS];
        __shared__ double den[NUM_WARPS];
        __shared__ int valid[NUM_WARPS];
        __shared__ float acc[NUM_WARPS][HEAD_DIM];
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int64_t total_tasks = requests * QUERY_HEADS;
        for (int64_t task = static_cast<int64_t>(blockIdx.x);
             task < total_tasks; task += static_cast<int64_t>(gridDim.x)) {
            const int64_t request = task / QUERY_HEADS;
            const int64_t kv_head = (task %% QUERY_HEADS) / %(head_repeat)d;
            const int64_t raw_len = static_cast<int64_t>(seq_lens[request]);
            const int64_t max_cap = max_blocks * BLOCK_SIZE;
            const int64_t seq_len = raw_len < max_cap ? raw_len : max_cap;
            const int64_t query_base = task * HEAD_DIM;
            const in3_type* row = block_table + request * max_blocks;
            if (seq_len <= 0) {
                if (tid < HEAD_DIM) output[query_base + tid] = out0_type(0.0f);
                continue;
            }
            if (seq_len == 1) {
                if (tid < HEAD_DIM) {
                    int64_t block = static_cast<int64_t>(row[0]);
                    if (block >= 0 && block < num_blocks) {
                        int64_t offset = 0;
                        const in1_type* key = %(key_expr)s;
                        const in1_type* val = %(val_expr)s;
                        (void)key;
                        output[query_base + tid] = out0_type(val[tid]);
                    } else {
                        output[query_base + tid] = out0_type(0.0f);
                    }
                }
                continue;
            }

            float w_max = 0.0f;
            double w_den = 0.0;
            bool w_valid = false;
            double w_acc[ELEMS] = {};
            float q_reg[ELEMS];
            decode_load(query + query_base, q_reg, lane);

            for (int64_t pos = warp; pos < seq_len; pos += NUM_WARPS) {
                int64_t block = static_cast<int64_t>(row[pos / BLOCK_SIZE]);
                if (block < 0 || block >= num_blocks) continue;
                int64_t offset = pos %% BLOCK_SIZE;
                const in1_type* key = %(key_expr)s;
                const in1_type* val = %(val_expr)s;
                float k[ELEMS], v[ELEMS];
                decode_load(key, k, lane);
                decode_load(val, v, lane);
                float score = 0.0f;
                #pragma unroll
                for (int i = 0; i < ELEMS; ++i) score += q_reg[i] * k[i];
                #pragma unroll
                for (int shift = 16; shift > 0; shift >>= 1)
                    score += __shfl_down_sync(0xffffffffu, score, shift);
                score = __shfl_sync(0xffffffffu, score, 0) * %(scale).9ef;

                if (!w_valid) {
                    w_max = score;
                    w_den = 1.0;
                    w_valid = true;
                    #pragma unroll
                    for (int i = 0; i < ELEMS; ++i) w_acc[i] = static_cast<double>(v[i]);
                } else {
                    const float next_max = fmaxf(w_max, score);
                    const double alpha = exp(static_cast<double>(w_max - next_max));
                    const double beta = exp(static_cast<double>(score - next_max));
                    const double next_den = w_den * alpha + beta;
                    const double scale_old = (w_den * alpha) / next_den;
                    const double scale_new = beta / next_den;
                    w_den = next_den;
                    w_max = next_max;
                    #pragma unroll
                    for (int i = 0; i < ELEMS; ++i)
                        w_acc[i] = fma(scale_new, static_cast<double>(v[i]), scale_old * w_acc[i]);
                }
            }

            if (lane == 0) {
                maxima[warp] = w_max;
                den[warp] = w_den;
                valid[warp] = w_valid ? 1 : 0;
            }
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                int d = decode_dim(lane, i);
                if (d < HEAD_DIM) acc[warp][d] = static_cast<float>(w_acc[i]);
            }
            __syncthreads();
            if (tid < HEAD_DIM) {
                bool any_valid = false;
                float global_max = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    if (valid[w]) {
                        global_max = any_valid ? fmaxf(global_max, maxima[w]) : maxima[w];
                        any_valid = true;
                    }
                }
                if (!any_valid) {
                    output[query_base + tid] = out0_type(0.0f);
                } else {
                    double total = 0.0;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        if (valid[w]) {
                            total += den[w] * exp(static_cast<double>(maxima[w] - global_max));
                        }
                    }
                    if (total > 0.0) {
                        double weighted = 0.0;
                        #pragma unroll
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            if (valid[w]) {
                                const double w_rel = (den[w] * exp(static_cast<double>(maxima[w] - global_max))) / total;
                                weighted = fma(w_rel, static_cast<double>(acc[w][tid]), weighted);
                            }
                        }
                        output[query_base + tid] = out0_type(static_cast<float>(weighted));
                    } else {
                        output[query_base + tid] = out0_type(0.0f);
                    }
                }
            }
            __syncthreads();
        }
    }
    int64_t requests = (int64_t)in0_shape0;
    int64_t total_tasks = requests * (int64_t)%(query_heads)d;
    if (total_tasks > 0) {
        int blocks = (int)(total_tasks < 65535LL ? total_tasks : 65535LL);
        paged_attention_decode_%(layout)s<<<blocks, 256>>>(
            in0_p, in1_p, in2_p, in3_p, out0_p, requests, (int64_t)in3_shape1, (int64_t)in1_shape0);
    }
    CHECK(0 == cudaGetLastError());
    """ % {
        "layout": layout,
        "block_size": block_size,
        "head_dim": head_dim,
        "head_repeat": query_heads // kv_heads,
        "kv_heads": kv_heads,
        "query_heads": query_heads,
        "scale": scale,
        "key_expr": key_expr,
        "val_expr": val_expr,
    }


@optional_kernel("nn.paged_attention_prefill_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"float16", "bfloat16", "float32", "int32", "int64"})
def _paged_attention_prefill_cuda(
    query,
    kv_cache,
    cu_seqlens_q,
    seq_lens,
    block_table,
    softmax_scale,
    layout="auto",
):
    """Causal paged prefill / chunked-prefill / ragged-batch attention across 5D, BHSD, and BSHD."""
    if not _cuda_placement_ok(query, kv_cache, cu_seqlens_q, seq_lens, block_table):
        return None
    if _output_requires_grad((query, kv_cache, cu_seqlens_q, seq_lens, block_table)):
        return None
    if not kv_cache._storage_is_contiguous():
        return None
    try:
        query_shape = tuple(int(s) for s in query.shape)
        cache_shape = tuple(int(s) for s in kv_cache.shape)
        table_shape = tuple(int(s) for s in block_table.shape)
        cu_len = int(cu_seqlens_q.numel())
        seq_count = int(seq_lens.numel())
        scale = float(softmax_scale)
    except Exception:
        return None
    if len(query_shape) != 3 or len(table_shape) != 2:
        return None
    total_tokens, query_heads, head_dim = query_shape
    if query_heads <= 0 or head_dim <= 0 or head_dim > 256:
        return None
    resolved_info = _resolve_cache_layout(
        cache_shape, layout, num_heads=query_heads, head_dim=head_dim
    )
    if resolved_info is None:
        return None
    resolved, _num_blocks, block_size, kv_heads, _dim = resolved_info
    if cu_len < 2 or seq_count < cu_len - 1 or table_shape[0] < cu_len - 1:
        return None
    dtype = _jittor_dtype_name(query.dtype)
    if dtype != _jittor_dtype_name(kv_cache.dtype) or dtype not in _FLOAT_DTYPES:
        return None
    if _jittor_dtype_name(cu_seqlens_q.dtype) not in _INDEX_DTYPES:
        return None
    if _jittor_dtype_name(seq_lens.dtype) not in _INDEX_DTYPES:
        return None
    if _jittor_dtype_name(block_table.dtype) not in _INDEX_DTYPES:
        return None
    if not (scale > 0 and scale < float("inf")):
        return None
    if total_tokens == 0:
        return _stop_grad_outputs(jt.zeros(query_shape, dtype=query.dtype))

    query = _ensure_contiguous(query)
    cu_seqlens_q = _ensure_contiguous(cu_seqlens_q).reshape((-1,))
    seq_lens = _ensure_contiguous(seq_lens).reshape((-1,))
    block_table = _ensure_contiguous(block_table)
    cuda_src = _prefill_source(resolved, query_heads, kv_heads, head_dim, block_size, dtype, scale)
    out_res, err_flag = jt.code(
        [query_shape, (1,)],
        [query.dtype, "int32"],
        (query, kv_cache, cu_seqlens_q, seq_lens, block_table),
        cuda_header=_KV_SCATTER_AND_CHECK_HEADER,
        cuda_src=cuda_src,
    )
    if int(getattr(jt.flags, "keep_graph", 0)) != 2 and int(err_flag.numpy()[0]) != 0:
        raise ValueError(
            "malformed cu_seqlens_q: must start at 0, be non-decreasing, and end at total_tokens"
        )
    return _stop_grad_outputs(out_res)


@lru_cache(maxsize=128)
def _prefill_source(layout, query_heads, kv_heads, head_dim, block_size, dtype, scale):
    """8-warp causal paged prefill kernel with O(log R) cu_seqlens_q binary search."""
    key_expr, val_expr = _kv_ptr_exprs(layout)
    helpers = _decode_load_helpers(head_dim, dtype)
    return helpers + r"""
    __global__ static void paged_attention_prefill_%(layout)s(
            const in0_type* __restrict__ query,
            const in1_type* __restrict__ cache,
            const in2_type* __restrict__ cu_seqlens_q,
            const in3_type* __restrict__ seq_lens,
            const in4_type* __restrict__ block_table,
            const int32_t* __restrict__ err_flag,
            out0_type* __restrict__ output,
            int64_t total_tokens,
            int64_t num_requests,
            int64_t max_blocks,
            int64_t num_blocks) {
        constexpr int HEAD_DIM = %(head_dim)d;
        constexpr int ELEMS = (HEAD_DIM + 31) / 32;
        constexpr int NUM_WARPS = 8;
        constexpr int64_t BLOCK_SIZE = %(block_size)d;
        constexpr int64_t KV_HEADS = %(kv_heads)d;
        constexpr int64_t QUERY_HEADS = %(query_heads)d;
        __shared__ float maxima[NUM_WARPS];
        __shared__ double den[NUM_WARPS];
        __shared__ int valid[NUM_WARPS];
        __shared__ float acc[NUM_WARPS][HEAD_DIM];
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const bool bad_offsets = (err_flag[0] != 0);
        const int64_t total_tasks = total_tokens * QUERY_HEADS;
        for (int64_t task = static_cast<int64_t>(blockIdx.x);
             task < total_tasks; task += static_cast<int64_t>(gridDim.x)) {
            const int64_t tok = task / QUERY_HEADS;
            const int64_t kv_head = (task %% QUERY_HEADS) / %(head_repeat)d;
            const int64_t query_base = task * HEAD_DIM;
            if (bad_offsets) {
                if (tid < HEAD_DIM) output[query_base + tid] = out0_type(0.0f);
                continue;
            }

            // Binary search the unique request r with cu[r] <= tok < cu[r + 1].
            int64_t lo = 0, hi = num_requests - 1;
            while (lo < hi) {
                int64_t mid = lo + ((hi - lo) >> 1);
                if (tok < static_cast<int64_t>(cu_seqlens_q[mid + 1])) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            const int64_t req = lo;
            const int64_t q_start = static_cast<int64_t>(cu_seqlens_q[req]);
            const int64_t q_end = static_cast<int64_t>(cu_seqlens_q[req + 1]);
            if (tok < q_start || tok >= q_end) {
                if (tid < HEAD_DIM) output[query_base + tid] = out0_type(0.0f);
                continue;
            }
            const int64_t qlen = q_end - q_start;
            const int64_t raw_len = static_cast<int64_t>(seq_lens[req]);
            if (raw_len <= 0 || max_blocks <= 0) {
                if (tid < HEAD_DIM) output[query_base + tid] = out0_type(0.0f);
                continue;
            }
            const int64_t max_cap = max_blocks * BLOCK_SIZE;
            const int64_t seq_len = raw_len < max_cap ? raw_len : max_cap;
            const int64_t qpos = raw_len - qlen + (tok - q_start);
            const int64_t key_end = (qpos + 1) < seq_len ? (qpos + 1) : seq_len;
            if (seq_len <= 0 || key_end <= 0) {
                if (tid < HEAD_DIM) output[query_base + tid] = out0_type(0.0f);
                continue;
            }
            const in4_type* row = block_table + req * max_blocks;
            if (key_end == 1) {
                if (tid < HEAD_DIM) {
                    int64_t block = static_cast<int64_t>(row[0]);
                    if (block >= 0 && block < num_blocks) {
                        int64_t offset = 0;
                        const in1_type* key = %(key_expr)s;
                        const in1_type* val = %(val_expr)s;
                        (void)key;
                        output[query_base + tid] = out0_type(val[tid]);
                    } else {
                        output[query_base + tid] = out0_type(0.0f);
                    }
                }
                continue;
            }

            float w_max = 0.0f;
            double w_den = 0.0;
            bool w_valid = false;
            double w_acc[ELEMS] = {};
            float q_reg[ELEMS];
            decode_load(query + query_base, q_reg, lane);

            for (int64_t pos = warp; pos < key_end; pos += NUM_WARPS) {
                int64_t block = static_cast<int64_t>(row[pos / BLOCK_SIZE]);
                if (block < 0 || block >= num_blocks) continue;
                int64_t offset = pos %% BLOCK_SIZE;
                const in1_type* key = %(key_expr)s;
                const in1_type* val = %(val_expr)s;
                float k[ELEMS], v[ELEMS];
                decode_load(key, k, lane);
                decode_load(val, v, lane);
                float score = 0.0f;
                #pragma unroll
                for (int i = 0; i < ELEMS; ++i) score += q_reg[i] * k[i];
                #pragma unroll
                for (int shift = 16; shift > 0; shift >>= 1)
                    score += __shfl_down_sync(0xffffffffu, score, shift);
                score = __shfl_sync(0xffffffffu, score, 0) * %(scale).9ef;

                if (!w_valid) {
                    w_max = score;
                    w_den = 1.0;
                    w_valid = true;
                    #pragma unroll
                    for (int i = 0; i < ELEMS; ++i) w_acc[i] = static_cast<double>(v[i]);
                } else {
                    const float next_max = fmaxf(w_max, score);
                    const double alpha = exp(static_cast<double>(w_max - next_max));
                    const double beta = exp(static_cast<double>(score - next_max));
                    const double next_den = w_den * alpha + beta;
                    const double scale_old = (w_den * alpha) / next_den;
                    const double scale_new = beta / next_den;
                    w_den = next_den;
                    w_max = next_max;
                    #pragma unroll
                    for (int i = 0; i < ELEMS; ++i)
                        w_acc[i] = fma(scale_new, static_cast<double>(v[i]), scale_old * w_acc[i]);
                }
            }

            if (lane == 0) {
                maxima[warp] = w_max;
                den[warp] = w_den;
                valid[warp] = w_valid ? 1 : 0;
            }
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                int d = decode_dim(lane, i);
                if (d < HEAD_DIM) acc[warp][d] = static_cast<float>(w_acc[i]);
            }
            __syncthreads();
            if (tid < HEAD_DIM) {
                bool any_valid = false;
                float global_max = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    if (valid[w]) {
                        global_max = any_valid ? fmaxf(global_max, maxima[w]) : maxima[w];
                        any_valid = true;
                    }
                }
                if (!any_valid) {
                    output[query_base + tid] = out0_type(0.0f);
                } else {
                    double total = 0.0;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        if (valid[w]) {
                            total += den[w] * exp(static_cast<double>(maxima[w] - global_max));
                        }
                    }
                    if (total > 0.0) {
                        double weighted = 0.0;
                        #pragma unroll
                        for (int w = 0; w < NUM_WARPS; ++w) {
                            if (valid[w]) {
                                const double w_rel = (den[w] * exp(static_cast<double>(maxima[w] - global_max))) / total;
                                weighted = fma(w_rel, static_cast<double>(acc[w][tid]), weighted);
                            }
                        }
                        output[query_base + tid] = out0_type(static_cast<float>(weighted));
                    } else {
                        output[query_base + tid] = out0_type(0.0f);
                    }
                }
            }
            __syncthreads();
        }
    }
    int64_t total_tokens = (int64_t)in0_shape0;
    int64_t num_requests = (int64_t)in2_shape0 - 1;
    CHECK(cudaMemsetAsync(out1_p, 0, sizeof(int32_t), cudaStreamPerThread) == cudaSuccess);
    if (num_requests >= 0) {
        jt_kv_cache::check_cu_seqlens_q_kernel<<<1, 256>>>(
            in2_p, out1_p, num_requests, total_tokens);
        CHECK(0 == cudaGetLastError());
    }
    int64_t total_tasks = total_tokens * (int64_t)%(query_heads)d;
    if (total_tasks > 0 && num_requests > 0) {
        int blocks = (int)(total_tasks < 65535LL ? total_tasks : 65535LL);
        paged_attention_prefill_%(layout)s<<<blocks, 256>>>(
            in0_p, in1_p, in2_p, in3_p, in4_p, out1_p, out0_p,
            total_tokens, num_requests, (int64_t)in4_shape1, (int64_t)in1_shape0);
    }
    CHECK(0 == cudaGetLastError());
    """ % {
        "layout": layout,
        "block_size": block_size,
        "head_dim": head_dim,
        "head_repeat": query_heads // kv_heads,
        "kv_heads": kv_heads,
        "query_heads": query_heads,
        "scale": scale,
        "key_expr": key_expr,
        "val_expr": val_expr,
    }


@optional_kernel("nn.paged_attention_with_kv_update_cuda", ("cuda", "rocm_legacy", "corex_legacy"),
                 dtypes={"float16", "bfloat16", "float32", "int32", "int64"})
def _paged_attention_with_kv_update_cuda(
    query,
    key,
    value,
    kv_cache,
    block_table,
    seq_lens,
    slot_mapping,
    softmax_scale,
    layout="auto",
    num_segments=8,
):
    """Stream-ordered KV cache append + causal paged decode attention with zero host sync.

    Enqueues the vectorized cache scatter strictly ahead of the GQA split-K or
    8-warp decode read on the same CUDA stream, preserving exact sequential
    write-then-read semantics even when requests share physical blocks.
    """
    tensors = (query, key, value, kv_cache, block_table, seq_lens, slot_mapping)
    if not _cuda_placement_ok(*tensors):
        return None
    if _output_requires_grad(tensors):
        return None
    if not kv_cache._storage_is_contiguous():
        return None
    try:
        query_shape = tuple(int(s) for s in query.shape)
        key_shape = tuple(int(s) for s in key.shape)
        value_shape = tuple(int(s) for s in value.shape)
        cache_shape = tuple(int(s) for s in kv_cache.shape)
        table_shape = tuple(int(s) for s in block_table.shape)
        scale = float(softmax_scale)
        segs = int(num_segments)
    except Exception:
        return None
    if len(query_shape) != 3 or len(key_shape) != 3 or value_shape != key_shape or len(table_shape) != 2:
        return None
    requests, query_heads, head_dim = query_shape
    if (key_shape[0] != requests or key_shape[2] != head_dim
            or query_heads <= 0 or head_dim <= 0 or head_dim > 256):
        return None
    kv_heads = key_shape[1]
    resolved_info = _resolve_cache_layout(
        cache_shape, layout, num_kv_heads=kv_heads, num_heads=query_heads, head_dim=head_dim
    )
    if resolved_info is None:
        return None
    resolved, _num_blocks, _block_size, _kh, _dim = resolved_info
    if (table_shape[0] != requests
            or int(seq_lens.numel()) < requests
            or int(slot_mapping.numel()) < requests):
        return None
    dtype = _jittor_dtype_name(query.dtype)
    if (dtype not in _FLOAT_DTYPES
            or _jittor_dtype_name(key.dtype) != dtype
            or _jittor_dtype_name(value.dtype) != dtype
            or _jittor_dtype_name(kv_cache.dtype) != dtype):
        return None
    if (_jittor_dtype_name(block_table.dtype) not in _INDEX_DTYPES
            or _jittor_dtype_name(seq_lens.dtype) not in _INDEX_DTYPES
            or _jittor_dtype_name(slot_mapping.dtype) not in _INDEX_DTYPES):
        return None
    if not (scale > 0 and scale < float("inf")):
        return None
    if requests == 0:
        return _stop_grad_outputs(jt.zeros(query_shape, dtype=query.dtype))

    updated = _reshape_and_cache_cuda(key, value, kv_cache, slot_mapping, resolved)
    if updated is None:
        return None
    return _paged_attention_decode_cuda(
        query, kv_cache, seq_lens, block_table, scale, resolved, None, segs
    )


@lru_cache(maxsize=128)
def _gqa_decode_splitk_source(layout, kv_heads, group, block_size, segs, scale):
    """Split-K GQA vectorized D=128 BF16/FP16 paged decode (BHSD or BSHD)."""
    kv_offset_expr = (
        "((block * KV_HEADS + kv_head) * BLOCK_SIZE + offset) * (2 * D)"
        if layout == "bhsd"
        else "((block * BLOCK_SIZE + offset) * KV_HEADS + kv_head) * (2 * D)"
    )
    return r"""
    __device__ __forceinline__ void load8_fp16_bf16(const in0_type* base, int lane16, float out8[8]) {
        const in0_type* p = base + lane16 * 8;
        in0_type vals[8];
        if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
            uint4 raw = *reinterpret_cast<const uint4*>(p);
            memcpy(vals, &raw, sizeof(raw));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) vals[j] = p[j];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = static_cast<float>(vals[j]);
    }

    __global__ static void paged_decode_gqa_splitk_%(layout)s(
            const in0_type* __restrict__ query,
            const in1_type* __restrict__ cache,
            const in2_type* __restrict__ block_table,
            const in3_type* __restrict__ seq_lens,
            out0_type* __restrict__ partial,
            int64_t requests,
            int64_t max_blocks,
            int64_t num_blocks) {
        constexpr int D = 128;
        constexpr int G = %(group)d;
        constexpr int64_t KV_HEADS = %(kv_heads)d;
        constexpr int64_t BLOCK_SIZE = %(block_size)d;
        constexpr int SEGMENTS = %(segs)d;
        const int tid = threadIdx.x;
        const int hw = tid >> 4;
        const int lane16 = tid & 15;
        const int64_t heads = KV_HEADS * G;
        const int64_t total_tasks = static_cast<int64_t>(requests) * KV_HEADS * SEGMENTS;
        __shared__ float sh_m[8];
        __shared__ double sh_l[8];
        __shared__ int sh_v[8];
        __shared__ float sh_acc[8][D];

        for (int64_t task = static_cast<int64_t>(blockIdx.x);
             task < total_tasks; task += static_cast<int64_t>(gridDim.x)) {
            const int64_t segment = task %% SEGMENTS;
            const int64_t tmp = task / SEGMENTS;
            const int64_t kv_head = tmp %% KV_HEADS;
            const int64_t request = tmp / KV_HEADS;
            const int64_t raw_len = static_cast<int64_t>(seq_lens[request]);
            const int64_t max_cap = static_cast<int64_t>(max_blocks) * BLOCK_SIZE;
            const int64_t length = raw_len < max_cap ? raw_len : max_cap;
            const int active_segs = (length <= 128) ? 1 : ((length <= 512) ? (SEGMENTS < 4 ? SEGMENTS : 4) : SEGMENTS);
            if (length <= 0 || segment >= active_segs) {
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const int64_t head = kv_head * G + g;
                    const int64_t p_base = ((request * heads + head) * SEGMENTS + segment) * (D + 2);
                    partial[p_base + tid] = 0.0f;
                    if (tid == 0) {
                        partial[p_base + D] = 0.0f;
                        partial[p_base + D + 1] = 0.0f;
                    }
                }
                continue;
            }

            const int64_t chunk = (length + active_segs - 1) / active_segs;
            const int64_t begin = segment * chunk;
            const int64_t end = (begin + chunk) < length ? (begin + chunk) : length;
            const in2_type* row = block_table + request * max_blocks;

            float qv[G][8];
            double acc[G][8];
            float m[G];
            double l[G];
            bool has_v[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const int64_t head = kv_head * G + g;
                const in0_type* q_ptr = query + (request * heads + head) * D;
                load8_fp16_bf16(q_ptr, lane16, qv[g]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[g][j] = 0.0;
                }
                m[g] = 0.0f;
                l[g] = 0.0;
                has_v[g] = false;
            }

            for (int64_t pos = begin + hw; pos < end; pos += 8) {
                const int64_t block = static_cast<int64_t>(row[pos / BLOCK_SIZE]);
                if (block < 0 || block >= num_blocks) continue;
                const int64_t offset = pos %% BLOCK_SIZE;
                const in1_type* kv_ptr = cache + %(kv_offset_expr)s;
                float kf[8], vf[8];
                load8_fp16_bf16(kv_ptr, lane16, kf);
                load8_fp16_bf16(kv_ptr + D, lane16, vf);
                const unsigned mask16 = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float dot = qv[g][0] * kf[0];
                    #pragma unroll
                    for (int j = 1; j < 8; ++j) dot = fmaf(qv[g][j], kf[j], dot);
                    dot += __shfl_xor_sync(mask16, dot, 8, 16);
                    dot += __shfl_xor_sync(mask16, dot, 4, 16);
                    dot += __shfl_xor_sync(mask16, dot, 2, 16);
                    dot += __shfl_xor_sync(mask16, dot, 1, 16);
                    dot *= %(scale).9ef;
                    if (!has_v[g]) {
                        m[g] = dot;
                        l[g] = 1.0;
                        has_v[g] = true;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc[g][k] = static_cast<double>(vf[k]);
                    } else {
                        const float nm = fmaxf(m[g], dot);
                        const double alpha = exp(static_cast<double>(m[g] - nm));
                        const double weight = exp(static_cast<double>(dot - nm));
                        const double next_l = l[g] * alpha + weight;
                        const double s_old = (l[g] * alpha) / next_l;
                        const double s_new = weight / next_l;
                        l[g] = next_l;
                        m[g] = nm;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k)
                            acc[g][k] = fma(s_new, static_cast<double>(vf[k]), s_old * acc[g][k]);
                    }
                }
            }

            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if (lane16 == 0) {
                    sh_m[hw] = m[g];
                    sh_l[hw] = l[g];
                    sh_v[hw] = has_v[g] ? 1 : 0;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) sh_acc[hw][lane16 * 8 + k] = static_cast<float>(acc[g][k]);
                __syncthreads();
                bool any_v = false;
                float mx = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (sh_v[w]) {
                        mx = any_v ? fmaxf(mx, sh_m[w]) : sh_m[w];
                        any_v = true;
                    }
                }
                double den = 0.0, num = 0.0;
                if (any_v) {
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (sh_v[w]) {
                            den += sh_l[w] * exp(static_cast<double>(sh_m[w] - mx));
                        }
                    }
                    if (den > 0.0) {
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            if (sh_v[w]) {
                                const double w_rel = (sh_l[w] * exp(static_cast<double>(sh_m[w] - mx))) / den;
                                num = fma(w_rel, static_cast<double>(sh_acc[w][tid]), num);
                            }
                        }
                    }
                }
                const int64_t head = kv_head * G + g;
                const int64_t p_base = ((request * heads + head) * SEGMENTS + segment) * (D + 2);
                partial[p_base + tid] = static_cast<float>(num);
                if (tid == 0) {
                    partial[p_base + D] = mx;
                    partial[p_base + D + 1] = any_v ? static_cast<float>(den) : 0.0f;
                }
                __syncthreads();
            }
        }
    }
    int64_t requests = (int64_t)in0_shape0;
    int64_t total_tasks = requests * (int64_t)%(kv_heads)d * (int64_t)%(segs)d;
    if (total_tasks > 0) {
        int blocks = (int)(total_tasks < 65535LL ? total_tasks : 65535LL);
        paged_decode_gqa_splitk_%(layout)s<<<blocks, 128>>>(
            in0_p, in1_p, in2_p, in3_p, out0_p, requests, (int64_t)in2_shape1, (int64_t)in1_shape0);
        CHECK(0 == cudaGetLastError());
    }
    """ % {
        "layout": layout,
        "kv_heads": kv_heads,
        "group": group,
        "block_size": block_size,
        "segs": segs,
        "scale": scale,
        "kv_offset_expr": kv_offset_expr,
    }


@lru_cache(maxsize=16)
def _merge_segments_source(head_dim):
    return r"""
    __global__ static void merge_paged_decode_segments(
            const in0_type* __restrict__ partial,
            const in1_type* __restrict__ seq_lens,
            out0_type* __restrict__ output,
            int64_t requests,
            int64_t heads,
            int max_segs) {
        constexpr int D = %(head_dim)d;
        const int d = threadIdx.x;
        if (d >= D) return;
        __shared__ double norm_w[16];
        __shared__ double denominator;
        const int64_t total_tasks = requests * heads;
        for (int64_t task = static_cast<int64_t>(blockIdx.x);
             task < total_tasks; task += static_cast<int64_t>(gridDim.x)) {
            const int64_t r = task / heads;
            const int64_t h = task %% heads;
            const int64_t length = static_cast<int64_t>(seq_lens[r]);
            const int active_segs = (length <= 128) ? 1 : ((length <= 512) ? (max_segs < 4 ? max_segs : 4) : max_segs);
            const int64_t p_head_base = (r * heads + h) * max_segs * (D + 2);
            const int64_t out_base = (r * heads + h) * D;
            if (length <= 0) {
                output[out_base + d] = out0_type(0.0f);
                continue;
            }
            if (active_segs == 1) {
                const float den = partial[p_head_base + D + 1];
                output[out_base + d] = den > 0.0f ? out0_type(partial[p_head_base + d]) : out0_type(0.0f);
                continue;
            }
            if (d == 0) {
                bool any_v = false;
                float mx = 0.0f;
                for (int s = 0; s < active_segs; ++s) {
                    const float l_s = partial[p_head_base + (int64_t)s * (D + 2) + D + 1];
                    if (l_s > 0.0f) {
                        const float m_s = partial[p_head_base + (int64_t)s * (D + 2) + D];
                        mx = any_v ? fmaxf(mx, m_s) : m_s;
                        any_v = true;
                    }
                }
                double den = 0.0;
                for (int s = 0; s < active_segs; ++s) {
                    const float l_s = partial[p_head_base + (int64_t)s * (D + 2) + D + 1];
                    if (l_s > 0.0f) {
                        const double w_s = static_cast<double>(l_s)
                            * exp(static_cast<double>(partial[p_head_base + (int64_t)s * (D + 2) + D] - mx));
                        norm_w[s] = w_s;
                        den += w_s;
                    } else {
                        norm_w[s] = 0.0;
                    }
                }
                if (den > 0.0) {
                    for (int s = 0; s < active_segs; ++s) norm_w[s] /= den;
                }
                denominator = den;
            }
            __syncthreads();
            if (denominator <= 0.0) {
                output[out_base + d] = out0_type(0.0f);
            } else {
                double num = 0.0;
                for (int s = 0; s < active_segs; ++s) {
                    num = fma(norm_w[s], static_cast<double>(partial[p_head_base + (int64_t)s * (D + 2) + d]), num);
                }
                output[out_base + d] = out0_type(static_cast<float>(num));
            }
            __syncthreads();
        }
    }
    int64_t requests = (int64_t)in0_shape0;
    int64_t heads = (int64_t)in0_shape1;
    int max_segs = in0_shape2;
    int64_t total_tasks = requests * heads;
    if (total_tasks > 0) {
        int blocks = (int)(total_tasks < 65535LL ? total_tasks : 65535LL);
        merge_paged_decode_segments<<<blocks, %(head_dim)d>>>(
            in0_p, in1_p, out0_p, requests, heads, max_segs);
        CHECK(0 == cudaGetLastError());
    }
    """ % {"head_dim": head_dim}


__all__ = []
