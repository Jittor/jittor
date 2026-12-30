"""Private CUDA inference kernels for separate 4D KV cache scatter and paged LSE attention."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.var import device_scope_like as _device_scope_like
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source

_CACHE_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_ATTN_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INT_DTYPES = ("int32", "int64")
_MASK_DTYPES = ("bool", "uint8", "int8", "int32", "int64")
_INT64_MAX = (1 << 63) - 1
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

_PAGED_LSE_HEADER = r"""
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace jt_paged_lse {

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
__device__ __forceinline__ bool block_is_slot_winner(
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        int64_t tok,
        int64_t slot,
        int64_t bucket_len,
        int* s_superseded) {
    const unsigned long long hi_p1 = bucket_max_tok_p1[slot % bucket_len];
    if (hi_p1 == static_cast<unsigned long long>(tok + 1)) {
        return true;
    }
    if (hi_p1 < static_cast<unsigned long long>(tok + 1)) {
        return false;
    }
    const int64_t hi_tok = static_cast<int64_t>(hi_p1 - 1ULL);
    (void)s_superseded;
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

template <typename ValT, typename SlotT, bool IS_HND>
__global__ void reshape_and_cache_separate_kernel(
        const ValT* __restrict__ key,
        const ValT* __restrict__ value,
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        ValT* __restrict__ key_cache,
        ValT* __restrict__ value_cache,
        int64_t num_tokens,
        int64_t kv_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t slot_capacity,
        int64_t bucket_len) {
    __shared__ int s_superseded;
    const int64_t total_heads = num_tokens * kv_heads;
    const int64_t elem_bytes = static_cast<int64_t>(sizeof(ValT));
    const bool can_vec = ((head_dim * elem_bytes) % 16) == 0;
    const int64_t vec_chunks = (head_dim * elem_bytes) / 16;

    for (int64_t h_idx = static_cast<int64_t>(blockIdx.x);
         h_idx < total_heads; h_idx += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok = h_idx / kv_heads;
        const int64_t kh = h_idx - tok * kv_heads;
        const int64_t slot = static_cast<int64_t>(slots[tok]);
        if (slot < 0 || slot >= slot_capacity) continue;
        if (!block_is_slot_winner(slots, bucket_max_tok_p1, tok, slot, bucket_len, &s_superseded)) {
            continue;
        }
        const int64_t block = slot / block_size;
        const int64_t offset = slot % block_size;

        const ValT* k_src = key + h_idx * head_dim;
        const ValT* v_src = value + h_idx * head_dim;
        const int64_t dst_off = IS_HND
            ? (((block * kv_heads + kh) * block_size + offset) * head_dim)
            : (((block * block_size + offset) * kv_heads + kh) * head_dim);
        ValT* k_dst = key_cache + dst_off;
        ValT* v_dst = value_cache + dst_off;

        const bool aligned = can_vec
            && ((reinterpret_cast<uintptr_t>(k_src) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(v_src) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(k_dst) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(v_dst) & 15) == 0);
        if (aligned) {
            const uint4* ks4 = reinterpret_cast<const uint4*>(k_src);
            const uint4* vs4 = reinterpret_cast<const uint4*>(v_src);
            uint4* kd4 = reinterpret_cast<uint4*>(k_dst);
            uint4* vd4 = reinterpret_cast<uint4*>(v_dst);
            for (int64_t lane = static_cast<int64_t>(threadIdx.x);
                 lane < vec_chunks; lane += static_cast<int64_t>(blockDim.x)) {
                kd4[lane] = ks4[lane];
                vd4[lane] = vs4[lane];
            }
        } else {
            for (int64_t d = static_cast<int64_t>(threadIdx.x);
                 d < head_dim; d += static_cast<int64_t>(blockDim.x)) {
                k_dst[d] = k_src[d];
                v_dst[d] = v_src[d];
            }
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename CuT>
__device__ __forceinline__ int64_t locate_request(
        const CuT* __restrict__ cu_seqlens_q,
        int64_t num_reqs,
        int64_t tok) {
    int64_t lo = 0;
    int64_t hi = num_reqs;
    while (lo < hi) {
        const int64_t mid = lo + ((hi - lo) >> 1);
        const int64_t end_v = static_cast<int64_t>(cu_seqlens_q[mid + 1]);
        if (end_v <= tok) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename ValT, typename CuT, typename SlT, typename BtT, typename DcT,
          bool IS_HND, bool HAS_DYN_CAUSAL, bool RETURN_LSE>
__global__ void paged_attention_lse_kernel(
        const ValT* __restrict__ query,
        const ValT* __restrict__ key_cache,
        const ValT* __restrict__ value_cache,
        const CuT* __restrict__ cu_seqlens_q,
        const SlT* __restrict__ seq_lens,
        const BtT* __restrict__ block_table,
        const DcT* __restrict__ dynamic_causal,
        ValT* __restrict__ out,
        float* __restrict__ lse,
        int64_t total_tokens,
        int64_t num_heads,
        int64_t kv_heads,
        int64_t head_dim,
        int64_t num_reqs,
        int64_t num_blocks,
        int64_t block_size,
        int64_t max_blocks,
        float scale,
        float softcap,
        bool default_causal,
        int64_t win_left,
        int64_t win_right) {
    const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int64_t total_tasks = total_tokens * num_heads;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(warps_per_block);
    const int64_t group_size = num_heads / kv_heads;
    const bool use_softcap = (softcap > 0.0f);

    for (int64_t task = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
         task < total_tasks; task += stride) {
        const int64_t tok = task / num_heads;
        const int64_t head = task - tok * num_heads;
        const int64_t kv_head = head / group_size;

        const ValT* q_ptr = query + task * head_dim;
        ValT* o_ptr = out + task * head_dim;

        int64_t k_lo = 0;
        int64_t k_hi = 0;
        int64_t req = (num_reqs > 0) ? locate_request(cu_seqlens_q, num_reqs, tok) : num_reqs;
        if (req < num_reqs) {
            const int64_t q_start = static_cast<int64_t>(cu_seqlens_q[req]);
            const int64_t q_end = static_cast<int64_t>(cu_seqlens_q[req + 1]);
            const int64_t k_len = static_cast<int64_t>(seq_lens[req]);
            if (q_start <= tok && tok < q_end && k_len > 0 && max_blocks > 0 && num_blocks > 0) {
                // q_abs = (k_len - (q_end - q_start)) + (tok - q_start) = k_len - (q_end - tok).
                // Using uint64_t eliminates signed int64_t overflow for all int64_t metadata.
                const uint64_t rem_q = static_cast<uint64_t>(q_end) - static_cast<uint64_t>(tok);
                const uint64_t u_klen = static_cast<uint64_t>(k_len);
                const int64_t q_abs = (u_klen >= rem_q)
                    ? static_cast<int64_t>(u_klen - rem_q)
                    : -static_cast<int64_t>(rem_q - u_klen);
                const bool req_causal = HAS_DYN_CAUSAL
                    ? (static_cast<int64_t>(dynamic_causal[req]) != 0)
                    : default_causal;
                const int64_t max_table_k = (max_blocks <= (INT64_MAX / block_size))
                    ? (max_blocks * block_size)
                    : INT64_MAX;
                k_lo = 0;
                k_hi = k_len < max_table_k ? k_len : max_table_k;
                if (req_causal) {
                    if (q_abs < 0) {
                        k_hi = 0;
                    } else if (q_abs < k_hi) {
                        k_hi = q_abs + 1;
                    }
                }
                if (win_left >= 0 && q_abs > 0) {
                    const int64_t w_lo = q_abs - win_left;
                    if (w_lo > k_lo) k_lo = w_lo;
                }
                if (win_right >= 0 && q_abs < k_hi) {
                    if (q_abs >= 0) {
                        const int64_t gap = k_hi - q_abs;
                        if (win_right < gap - 1) {
                            k_hi = q_abs + win_right + 1;
                        }
                    } else {
                        const uint64_t neg_q = static_cast<uint64_t>(-(q_abs + 1)) + 1ull;
                        const uint64_t wr_p1 = static_cast<uint64_t>(win_right) + 1ull;
                        if (wr_p1 <= neg_q) {
                            k_hi = 0;
                        } else {
                            const uint64_t pos_hi = wr_p1 - neg_q;
                            if (pos_hi < static_cast<uint64_t>(k_hi)) {
                                k_hi = static_cast<int64_t>(pos_hi);
                            }
                        }
                    }
                }
            }
        }

        if (k_lo >= k_hi) {
            for (int64_t d = lane; d < head_dim; d += 32) {
                o_ptr[d] = static_cast<ValT>(0.0f);
            }
            if (RETURN_LSE && lane == 0) {
                lse[head * total_tokens + tok] = INFINITY;
            }
            continue;
        }

        const BtT* bt_row = block_table + req * max_blocks;

        if (head_dim <= 256) {
            float q_reg[8];
            double acc_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t d = static_cast<int64_t>(lane) + static_cast<int64_t>(i) * 32;
                q_reg[i] = (d < head_dim) ? static_cast<float>(q_ptr[d]) : 0.0f;
                acc_reg[i] = 0.0;
            }

            float m = -INFINITY;
            double l = 0.0;
            bool saw_valid = false;
            bool has_nan = false;
            bool has_posinf = false;

            for (int64_t kp = k_lo; kp < k_hi; ++kp) {
                const int64_t blk_idx = kp / block_size;
                const int64_t blk_off = kp % block_size;
                const int64_t blk_id = static_cast<int64_t>(bt_row[blk_idx]);
                if (blk_id < 0 || blk_id >= num_blocks) continue;
                saw_valid = true;

                const int64_t kv_base = IS_HND
                    ? (((blk_id * kv_heads + kv_head) * block_size + blk_off) * head_dim)
                    : (((blk_id * block_size + blk_off) * kv_heads + kv_head) * head_dim);
                const ValT* k_ptr = key_cache + kv_base;
                const ValT* v_ptr = value_cache + kv_base;

                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t d = static_cast<int64_t>(lane) + static_cast<int64_t>(i) * 32;
                    if (d < head_dim) {
                        dot += q_reg[i] * static_cast<float>(k_ptr[d]);
                    }
                }
                dot = warp_reduce_sum(dot);
                float s = dot * scale;
                if (use_softcap) {
                    s = softcap * tanhf(s / softcap);
                }

                if (isnan(s)) {
                    has_nan = true;
                } else if (isinf(s) && s > 0.0f) {
                    has_posinf = true;
                } else if (isfinite(s)) {
                    double alpha_d, p_d;
                    if (s > m) {
                        alpha_d = (l > 0.0) ? exp(static_cast<double>(m) - static_cast<double>(s)) : 0.0;
                        p_d = 1.0;
                        m = s;
                    } else {
                        alpha_d = 1.0;
                        p_d = exp(static_cast<double>(s) - static_cast<double>(m));
                    }
                    const double l_old_d = l * alpha_d;
                    const double l_new_d = l_old_d + p_d;
                    const double w_old = l_old_d / l_new_d;
                    const double w_new = p_d / l_new_d;
                    l = l_new_d;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int64_t d = static_cast<int64_t>(lane) + static_cast<int64_t>(i) * 32;
                        if (d < head_dim) {
                            acc_reg[i] = fma(
                                w_new, static_cast<double>(static_cast<float>(v_ptr[d])),
                                w_old * acc_reg[i]);
                        }
                    }
                }
            }

            if (!saw_valid) {
                for (int64_t d = lane; d < head_dim; d += 32) {
                    o_ptr[d] = static_cast<ValT>(0.0f);
                }
                if (RETURN_LSE && lane == 0) {
                    lse[head * total_tokens + tok] = INFINITY;
                }
            } else if (has_nan || has_posinf || !(l > 0.0)) {
                for (int64_t d = lane; d < head_dim; d += 32) {
                    o_ptr[d] = static_cast<ValT>(NAN);
                }
                if (RETURN_LSE && lane == 0) {
                    lse[head * total_tokens + tok] = has_nan ? NAN : (has_posinf ? INFINITY : -INFINITY);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t d = static_cast<int64_t>(lane) + static_cast<int64_t>(i) * 32;
                    if (d < head_dim) {
                        o_ptr[d] = static_cast<ValT>(static_cast<float>(acc_reg[i]));
                    }
                }
                if (RETURN_LSE && lane == 0) {
                    lse[head * total_tokens + tok] = static_cast<float>(static_cast<double>(m) + log(l));
                }
            }
        } else {
            // General head_dim > 256 two-pass FP64-accumulated online softmax (zero register spill)
            float m = -INFINITY;
            double l = 0.0;
            bool saw_valid = false;
            bool has_nan = false;
            bool has_posinf = false;
            for (int64_t kp = k_lo; kp < k_hi; ++kp) {
                const int64_t blk_idx = kp / block_size;
                const int64_t blk_off = kp % block_size;
                const int64_t blk_id = static_cast<int64_t>(bt_row[blk_idx]);
                if (blk_id < 0 || blk_id >= num_blocks) continue;
                saw_valid = true;
                const int64_t kv_base = IS_HND
                    ? (((blk_id * kv_heads + kv_head) * block_size + blk_off) * head_dim)
                    : (((blk_id * block_size + blk_off) * kv_heads + kv_head) * head_dim);
                const ValT* k_ptr = key_cache + kv_base;
                float dot = 0.0f;
                for (int64_t d = lane; d < head_dim; d += 32) {
                    dot += static_cast<float>(q_ptr[d]) * static_cast<float>(k_ptr[d]);
                }
                dot = warp_reduce_sum(dot);
                float s = dot * scale;
                if (use_softcap) {
                    s = softcap * tanhf(s / softcap);
                }
                if (isnan(s)) {
                    has_nan = true;
                } else if (isinf(s) && s > 0.0f) {
                    has_posinf = true;
                } else if (isfinite(s)) {
                    if (s > m) {
                        const double alpha = (l > 0.0) ? exp(static_cast<double>(m) - static_cast<double>(s)) : 0.0;
                        m = s;
                        l = l * alpha + 1.0;
                    } else {
                        l += exp(static_cast<double>(s) - static_cast<double>(m));
                    }
                }
            }
            if (!saw_valid) {
                for (int64_t d = lane; d < head_dim; d += 32) {
                    o_ptr[d] = static_cast<ValT>(0.0f);
                }
                if (RETURN_LSE && lane == 0) {
                    lse[head * total_tokens + tok] = INFINITY;
                }
                continue;
            }
            if (has_nan || has_posinf || !(l > 0.0)) {
                for (int64_t d = lane; d < head_dim; d += 32) {
                    o_ptr[d] = static_cast<ValT>(NAN);
                }
                if (RETURN_LSE && lane == 0) {
                    lse[head * total_tokens + tok] = has_nan ? NAN : (has_posinf ? INFINITY : -INFINITY);
                }
                continue;
            }
            for (int64_t d_base = 0; d_base < head_dim; d_base += 32) {
                const int64_t d = d_base + lane;
                double acc = 0.0;
                double w_sum = 0.0;
                for (int64_t kp = k_lo; kp < k_hi; ++kp) {
                    const int64_t blk_idx = kp / block_size;
                    const int64_t blk_off = kp % block_size;
                    const int64_t blk_id = static_cast<int64_t>(bt_row[blk_idx]);
                    if (blk_id < 0 || blk_id >= num_blocks) continue;
                    const int64_t kv_base = IS_HND
                        ? (((blk_id * kv_heads + kv_head) * block_size + blk_off) * head_dim)
                        : (((blk_id * block_size + blk_off) * kv_heads + kv_head) * head_dim);
                    const ValT* k_ptr = key_cache + kv_base;
                    const ValT* v_ptr = value_cache + kv_base;
                    float dot = 0.0f;
                    for (int64_t dd = lane; dd < head_dim; dd += 32) {
                        dot += static_cast<float>(q_ptr[dd]) * static_cast<float>(k_ptr[dd]);
                    }
                    dot = warp_reduce_sum(dot);
                    float s = dot * scale;
                    if (use_softcap) {
                        s = softcap * tanhf(s / softcap);
                    }
                    if (isfinite(s) && d < head_dim) {
                        const double p = exp(static_cast<double>(s) - static_cast<double>(m));
                        if (p > 0.0) {
                            const double next_sum = w_sum + p;
                            const double w_old = w_sum / next_sum;
                            const double w_new = p / next_sum;
                            w_sum = next_sum;
                            acc = fma(w_new, static_cast<double>(static_cast<float>(v_ptr[d])), w_old * acc);
                        }
                    }
                }
                if (d < head_dim) {
                    o_ptr[d] = static_cast<ValT>(static_cast<float>(acc));
                }
            }
            if (RETURN_LSE && lane == 0) {
                lse[head * total_tokens + tok] = static_cast<float>(static_cast<double>(m) + log(l));
            }
        }
    }
}

}  // namespace jt_paged_lse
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


def _ensure_contiguous(tensor):
    return tensor if tensor._storage_is_contiguous() else tensor.contiguous()


def _storage_token_identity(tensor):
    try:
        info = tensor._saved_storage_version()
        if len(info) >= 2:
            return int(info[1])
    except Exception:
        pass
    return None


def _is_pending_shared_storage(tensor):
    """Return True when an unmaterialized tensor may alias existing storage via share_with."""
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


def _prepare_cuda_io(inputs, outputs):
    """Validate disjoint non-view outputs and isolate any potentially overlapping inputs on GPU."""
    for o in outputs:
        if not _is_owned_contiguous_output(o):
            return None

    infos = [_collect_storage_info(o) for o in outputs]
    if len(outputs) > 1:
        pending_idxs = [i for i, info in enumerate(infos) if info[3]]
        has_other_addr = any(bool(info[2]) for info in infos)
        if pending_idxs and (len(pending_idxs) > 1 or has_other_addr):
            if int(getattr(jt.flags, "keep_graph", 0)) != 2:
                for i in pending_idxs:
                    outputs[i].sync(False, False)
                    infos[i] = _collect_storage_info(outputs[i])

    out_tokens = set()
    out_keys = set()
    out_spans = []
    out_has_pending_shared = False
    for toks, vkeys, spans, pshared in infos:
        if (
            (toks & out_tokens)
            or (vkeys & out_keys)
            or _spans_overlap(spans, out_spans)
            or (pshared and (bool(out_spans) or out_has_pending_shared))
            or (out_has_pending_shared and bool(spans))
        ):
            return None
        out_tokens.update(toks)
        out_keys.update(vkeys)
        out_spans.extend(spans)
        out_has_pending_shared = out_has_pending_shared or pshared

    isolated = []
    for inp in inputs:
        if not inp._storage_is_contiguous():
            isolated.append(inp.contiguous())
            continue
        toks, vkeys, spans, pshared = _collect_storage_info(inp)
        shares = (
            bool(toks & out_tokens)
            or bool(vkeys & out_keys)
            or _spans_overlap(spans, out_spans)
            or (out_has_pending_shared and (bool(spans) or pshared))
            or (pshared and bool(out_spans))
        )
        isolated.append(inp.clone() if shares else inp)
    return tuple(isolated)


def _split_i64_u32_pair(value):
    u = int(value) & 0xFFFFFFFFFFFFFFFF
    return float(u & 0xFFFFFFFF), float((u >> 32) & 0xFFFFFFFF)


def _write_storage_preserving(target, source):
    with jt.no_grad():
        if not target._copy_view_into(source):
            target._copy_into(source)


@optional_kernel(
    "nn.reshape_and_cache_separate_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "float64", "int32", "int64"},
)
def _reshape_and_cache_separate_cuda(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    *,
    layout="nhd",
):
    if layout not in ("nhd", "hnd"):
        return None
    if not _cuda_placement_ok(key, value, key_cache, value_cache, slot_mapping):
        return None
    if _output_requires_grad(key, value, key_cache, value_cache, slot_mapping):
        return None

    dtype = _jittor_dtype_name(key.dtype)
    if (
        dtype not in _CACHE_FLOAT_DTYPES
        or _jittor_dtype_name(value.dtype) != dtype
        or _jittor_dtype_name(key_cache.dtype) != dtype
        or _jittor_dtype_name(value_cache.dtype) != dtype
        or _jittor_dtype_name(slot_mapping.dtype) not in _INT_DTYPES
    ):
        return None

    k_shape = tuple(int(s) for s in key.shape)
    kc_shape = tuple(int(s) for s in key_cache.shape)
    if len(k_shape) != 3 or tuple(int(s) for s in value.shape) != k_shape:
        return None
    if len(kc_shape) != 4 or tuple(int(s) for s in value_cache.shape) != kc_shape:
        return None
    num_tokens, kv_heads, head_dim = k_shape
    if layout == "nhd":
        num_blocks, block_size, c_kh, c_dim = kc_shape
    else:
        num_blocks, c_kh, block_size, c_dim = kc_shape
    if c_kh != kv_heads or c_dim != head_dim or block_size <= 0 or head_dim <= 0:
        return None
    if int(slot_mapping.numel()) < num_tokens:
        return None
    if num_tokens <= 0 or num_blocks <= 0:
        return key_cache, value_cache

    prepared = _prepare_cuda_io((key, value, slot_mapping), (key_cache, value_cache))
    if prepared is None:
        return None
    key, value, slot_mapping = prepared

    slot_capacity = num_blocks * block_size
    bucket_len = min(slot_capacity, 65536)
    with _device_scope_like(key_cache, prefer_reference=True), jt.flag_scope(amp_reg=0):
        bucket_buf = jt.zeros((bucket_len,), dtype="uint64").stop_grad()

    is_hnd = "true" if layout == "hnd" else "false"
    cuda_src = cached_source(
        r"""
        const int64_t num_tokens = static_cast<int64_t>(in0_shape0);
        const int64_t kv_heads = static_cast<int64_t>(in0_shape1);
        const int64_t head_dim = static_cast<int64_t>(in0_shape2);
        const int64_t block_size = static_cast<int64_t>(data["block_size"]);
        const int64_t slot_capacity = static_cast<int64_t>(out0_shape0) * block_size;
        const int64_t bucket_len = static_cast<int64_t>(out2_shape0);
        auto* b_ptr = reinterpret_cast<unsigned long long*>(out2_p);
        const int64_t total_heads = num_tokens * kv_heads;
        if (total_heads > 0 && slot_capacity > 0 && bucket_len > 0) {
            CHECK(cudaMemsetAsync(b_ptr, 0, static_cast<size_t>(bucket_len) * sizeof(unsigned long long)) == cudaSuccess);
            int64_t m_blocks = (num_tokens + 255) / 256;
            if (m_blocks > 65535) m_blocks = 65535;
            jt_paged_lse::mark_slot_winners_kernel<<<static_cast<int>(m_blocks), 256>>>(
                in2_p, b_ptr, num_tokens, slot_capacity, bucket_len);
            CHECK(0 == cudaGetLastError());
            int64_t blocks = total_heads;
            if (blocks > 65535) blocks = 65535;
            jt_paged_lse::reshape_and_cache_separate_kernel<in0_type, in2_type, %(is_hnd)s>
                <<<static_cast<int>(blocks), 128>>>(
                    in0_p, in1_p, in2_p, b_ptr, out0_p, out1_p,
                    num_tokens, kv_heads, head_dim, block_size, slot_capacity, bucket_len);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {"is_hnd": is_hnd},
    )
    kc_trainable = bool(key_cache.requires_grad)
    vc_trainable = bool(value_cache.requires_grad)
    jt.code(
        [key, value, slot_mapping],
        [key_cache, value_cache, bucket_buf],
        cuda_header=_PAGED_LSE_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "block_size": block_size,
        },
    )
    if kc_trainable and not key_cache.requires_grad:
        key_cache.start_grad()
    if vc_trainable and not value_cache.requires_grad:
        value_cache.start_grad()
    return key_cache, value_cache


@optional_kernel(
    "nn.paged_attention_lse_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "bool", "uint8", "int8", "int32", "int64"},
)
def _paged_attention_lse_cuda(
    query,
    key_cache,
    value_cache,
    cu_seqlens_q,
    seq_lens,
    block_table,
    *,
    scale,
    causal=True,
    window_left=-1,
    window_right=-1,
    softcap=0.0,
    return_lse=False,
    layout="nhd",
    dynamic_causal=None,
    out=None,
):
    if layout not in ("nhd", "hnd"):
        return None
    has_dc = dynamic_causal is not None
    base_inputs = (query, key_cache, value_cache, cu_seqlens_q, seq_lens, block_table)
    all_inputs = base_inputs + ((dynamic_causal,) if has_dc else ())
    all_tensors = all_inputs + ((out,) if out is not None else ())
    if not _cuda_placement_ok(*all_tensors):
        return None
    if _output_requires_grad(query, key_cache, value_cache):
        return None

    dtype = _jittor_dtype_name(query.dtype)
    if (
        dtype not in _ATTN_FLOAT_DTYPES
        or _jittor_dtype_name(key_cache.dtype) != dtype
        or _jittor_dtype_name(value_cache.dtype) != dtype
        or _jittor_dtype_name(cu_seqlens_q.dtype) not in _INT_DTYPES
        or _jittor_dtype_name(seq_lens.dtype) not in _INT_DTYPES
        or _jittor_dtype_name(block_table.dtype) not in _INT_DTYPES
    ):
        return None
    if has_dc and _jittor_dtype_name(dynamic_causal.dtype) not in _MASK_DTYPES:
        return None

    q_shape = tuple(int(s) for s in query.shape)
    kc_shape = tuple(int(s) for s in key_cache.shape)
    if len(q_shape) != 3 or len(kc_shape) != 4 or tuple(int(s) for s in value_cache.shape) != kc_shape:
        return None
    total_tokens, num_heads, head_dim = q_shape
    if layout == "nhd":
        num_blocks, block_size, kv_heads, c_dim = kc_shape
    else:
        num_blocks, kv_heads, block_size, c_dim = kc_shape
    if (
        total_tokens <= 0
        or num_heads <= 0
        or kv_heads <= 0
        or head_dim <= 0
        or c_dim != head_dim
        or (num_heads % kv_heads) != 0
        or block_size <= 0
    ):
        return None

    num_reqs = int(seq_lens.shape[0])
    max_blocks = int(block_table.shape[1])

    # window_left > INT64_MAX can never raise k_lo above 0 for any int64 q_abs;
    # window_right > INT64_MAX falls back to arbitrary-precision portable path.
    wl_i64 = -1 if int(window_left) > _INT64_MAX else int(window_left)
    if int(window_right) > _INT64_MAX:
        return None
    wr_i64 = int(window_right)
    wl_lo, wl_hi = _split_i64_u32_pair(wl_i64)
    wr_lo, wr_hi = _split_i64_u32_pair(wr_i64)

    use_bound_out = out is not None and _is_owned_contiguous_output(out)
    if out is not None and not use_bound_out:
        # Caller supplied a view or non-contiguous out; compute into fresh contiguous
        # buffer and copy back via assign/slice after launch.
        pass

    with jt.flag_scope(amp_reg=0):
        if use_bound_out:
            prepared = _prepare_cuda_io(all_inputs, (out,))
            if prepared is None:
                return None
            all_inputs = prepared
        else:
            all_inputs = tuple(_ensure_contiguous(t) for t in all_inputs)

    is_hnd = "true" if layout == "hnd" else "false"
    has_dc_s = "true" if has_dc else "false"
    ret_lse_s = "true" if return_lse else "false"
    dc_t = "in6_type" if has_dc else "int8_t"
    dc_p = "in6_p" if has_dc else "static_cast<const int8_t*>(nullptr)"
    lse_p = "out1_p" if return_lse else "static_cast<float*>(nullptr)"

    cuda_src = cached_source(
        r"""
        const int64_t total_tokens = static_cast<int64_t>(data["total_tokens"]);
        const int64_t num_heads = static_cast<int64_t>(data["num_heads"]);
        const int64_t kv_heads = static_cast<int64_t>(data["kv_heads"]);
        const int64_t head_dim = static_cast<int64_t>(data["head_dim"]);
        const int64_t num_reqs = static_cast<int64_t>(data["num_reqs"]);
        const int64_t num_blocks = static_cast<int64_t>(data["num_blocks"]);
        const int64_t block_size = static_cast<int64_t>(data["block_size"]);
        const int64_t max_blocks = static_cast<int64_t>(data["max_blocks"]);
        const float scale = static_cast<float>(data["scale"]);
        const float softcap = static_cast<float>(data["softcap"]);
        const bool default_causal = (static_cast<int>(data["default_causal"]) != 0);
        const uint64_t wl_u = static_cast<uint64_t>(static_cast<uint32_t>(data["win_left_lo"]))
            | (static_cast<uint64_t>(static_cast<uint32_t>(data["win_left_hi"])) << 32);
        const uint64_t wr_u = static_cast<uint64_t>(static_cast<uint32_t>(data["win_right_lo"]))
            | (static_cast<uint64_t>(static_cast<uint32_t>(data["win_right_hi"])) << 32);
        const int64_t win_left = static_cast<int64_t>(wl_u);
        const int64_t win_right = static_cast<int64_t>(wr_u);
        const int64_t total_tasks = total_tokens * num_heads;
        constexpr int WARPS_PER_BLOCK = 4;
        int64_t blocks = (total_tasks + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_paged_lse::paged_attention_lse_kernel<
                in0_type, in3_type, in4_type, in5_type, %(dc_t)s,
                %(is_hnd)s, %(has_dc)s, %(ret_lse)s>
                <<<static_cast<int>(blocks), WARPS_PER_BLOCK * 32>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, %(dc_p)s,
                    out0_p, %(lse_p)s,
                    total_tokens, num_heads, kv_heads, head_dim,
                    num_reqs, num_blocks, block_size, max_blocks,
                    scale, softcap, default_causal, win_left, win_right);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {
            "dc_t": dc_t,
            "dc_p": dc_p,
            "lse_p": lse_p,
            "is_hnd": is_hnd,
            "has_dc": has_dc_s,
            "ret_lse": ret_lse_s,
        },
    )

    data = {
        "total_tokens": total_tokens,
        "num_heads": num_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "num_reqs": num_reqs,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "max_blocks": max_blocks,
        "scale": float(scale),
        "softcap": float(softcap),
        "default_causal": 1 if causal else 0,
        "win_left_lo": wl_lo,
        "win_left_hi": wl_hi,
        "win_right_lo": wr_lo,
        "win_right_hi": wr_hi,
    }

    with _device_scope_like(query, prefer_reference=True), jt.flag_scope(amp_reg=0):
        if use_bound_out:
            out_trainable = bool(out.requires_grad)
            data["_order_prepared_storage_writes"] = 1
            if return_lse:
                lse_buf = jt.empty((num_heads, total_tokens), dtype="float32")
                jt.code(
                    list(all_inputs),
                    [out, lse_buf],
                    cuda_header=_PAGED_LSE_HEADER,
                    cuda_src=cuda_src,
                    data=data,
                )
                if out_trainable and not out.requires_grad:
                    out.start_grad()
                return out, _stop_grad_outputs(lse_buf)
            jt.code(
                list(all_inputs),
                [out],
                cuda_header=_PAGED_LSE_HEADER,
                cuda_src=cuda_src,
                data=data,
            )
            if out_trainable and not out.requires_grad:
                out.start_grad()
            return out

        if return_lse:
            out_res, lse_res = jt.code(
                [q_shape, (num_heads, total_tokens)],
                [query.dtype, "float32"],
                list(all_inputs),
                cuda_header=_PAGED_LSE_HEADER,
                cuda_src=cuda_src,
                data=data,
            )
            if out is not None:
                _write_storage_preserving(out, out_res)
                return out, _stop_grad_outputs(lse_res)
            return _stop_grad_outputs(out_res), _stop_grad_outputs(lse_res)

        out_res = jt.code(
            q_shape,
            query.dtype,
            list(all_inputs),
            cuda_header=_PAGED_LSE_HEADER,
            cuda_src=cuda_src,
            data=data,
        )
        if out is not None:
            _write_storage_preserving(out, out_res)
            return out
        return _stop_grad_outputs(out_res)
