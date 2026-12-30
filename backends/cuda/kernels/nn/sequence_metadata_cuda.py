"""Private CUDA kernels for ragged sequence and paged block-table metadata."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source

_INT_DTYPES = ("int32", "int64")
_EXACT_DOUBLE_INT_LIMIT = 1 << 53
_MAX_CUDA_GROUPS = 8

_SEQUENCE_METADATA_HEADER = r"""
#include <limits.h>
#include <stdint.h>

namespace jt_seq_meta {

__device__ __forceinline__ bool fits_i32_sum(int64_t a, uint64_t b) {
    // Check whether mathematical (a + b) lies in [INT32_MIN, INT32_MAX] without signed UB.
    if (b > static_cast<uint64_t>(INT32_MAX) - static_cast<uint64_t>(INT32_MIN)) {
        // b > 4294967295; only possible if a is deeply negative, handle via exact distance
        if (a >= 0) return false;
        uint64_t neg_a = static_cast<uint64_t>(-(a + 1)) + 1ULL;
        if (b >= neg_a) {
            return (b - neg_a) <= static_cast<uint64_t>(INT32_MAX);
        }
        return (neg_a - b) <= (static_cast<uint64_t>(INT32_MAX) + 1ULL);
    }
    int64_t b_i64 = static_cast<int64_t>(b);
    if (a > static_cast<int64_t>(INT32_MAX) - b_i64) return false;
    if (a + b_i64 < static_cast<int64_t>(INT32_MIN)) return false;
    return true;
}

template <typename CuT>
__global__ void check_cu_monotonic_kernel(
        const CuT* __restrict__ cu_query_lens,
        int32_t* __restrict__ flags,
        int64_t num_reqs) {
    for (int64_t r = static_cast<int64_t>(threadIdx.x);
         r < num_reqs; r += static_cast<int64_t>(blockDim.x)) {
        if (static_cast<int64_t>(cu_query_lens[r]) > static_cast<int64_t>(cu_query_lens[r + 1])) {
            atomicOr(&flags[0], 1);
            return;
        }
    }
}

template <typename ReqT, typename CuT, typename BaseT, bool CHECK_POS_I32, bool CHECK_SEQ_I32>
__global__ void check_ragged_positions_kernel(
        const ReqT* __restrict__ req_indices,
        const CuT* __restrict__ cu_query_lens,
        const BaseT* __restrict__ base_offsets,
        int32_t* __restrict__ flags,
        int64_t num_reqs,
        int64_t num_states,
        int64_t pos_cap) {
    for (int64_t r = static_cast<int64_t>(threadIdx.x);
         r < num_reqs; r += static_cast<int64_t>(blockDim.x)) {
        const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
        if (start > end) {
            atomicOr(&flags[0], 1);
        }
        if (CHECK_POS_I32 || CHECK_SEQ_I32) {
            const int64_t state = static_cast<int64_t>(req_indices[r]);
            const int64_t base = (state >= 0 && state < num_states)
                ? static_cast<int64_t>(base_offsets[state]) : 0;
            const uint64_t q_len_u = end > start
                ? (static_cast<uint64_t>(end) - static_cast<uint64_t>(start)) : 0ULL;
            if (CHECK_SEQ_I32 && !fits_i32_sum(base, q_len_u)) {
                atomicOr(&flags[1], 1);
            }
            if (CHECK_POS_I32 && end > start) {
                const int64_t lo = start > 0 ? start : 0;
                const int64_t hi = end < pos_cap ? end : pos_cap;
                if (lo < hi) {
                    const uint64_t lo_off = static_cast<uint64_t>(lo) - static_cast<uint64_t>(start);
                    const uint64_t hi_off = static_cast<uint64_t>(hi - 1) - static_cast<uint64_t>(start);
                    if (!fits_i32_sum(base, lo_off) || !fits_i32_sum(base, hi_off)) {
                        atomicOr(&flags[1], 1);
                    }
                }
            }
        }
    }
}

template <typename ReqT, typename CuT, typename BaseT, typename PosT, typename SeqT>
__global__ void ragged_positions_kernel(
        const ReqT* __restrict__ req_indices,
        const CuT* __restrict__ cu_query_lens,
        const BaseT* __restrict__ base_offsets,
        const int32_t* __restrict__ flags,
        PosT* __restrict__ positions,
        SeqT* __restrict__ seq_lens,
        int64_t num_reqs,
        int64_t num_states,
        int64_t pos_cap,
        int64_t seq_cap) {
    if (flags[1] != 0) return;
    const bool seq_mode = (flags[0] != 0);
    if (seq_mode && blockIdx.x != 0) return;

    if (blockIdx.x == 0) {
        for (int64_t r = num_reqs + static_cast<int64_t>(threadIdx.x);
             r < seq_cap; r += static_cast<int64_t>(blockDim.x)) {
            seq_lens[r] = static_cast<SeqT>(0);
        }
    }
    const int64_t r_start = seq_mode ? 0 : static_cast<int64_t>(blockIdx.x);
    const int64_t r_step = seq_mode ? 1 : static_cast<int64_t>(gridDim.x);
    for (int64_t r = r_start; r < num_reqs; r += r_step) {
        const int64_t state = static_cast<int64_t>(req_indices[r]);
        const int64_t base = (state >= 0 && state < num_states)
            ? static_cast<int64_t>(base_offsets[state]) : 0;
        const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
        const uint64_t q_len_u = end > start
            ? (static_cast<uint64_t>(end) - static_cast<uint64_t>(start)) : 0ULL;
        if (threadIdx.x == 0) {
            const int64_t seq_val = static_cast<int64_t>(
                static_cast<uint64_t>(base) + q_len_u);
            seq_lens[r] = static_cast<SeqT>(seq_val);
        }
        if (end > start) {
            const int64_t lo = start > 0 ? start : 0;
            const int64_t hi = end < pos_cap ? end : pos_cap;
            if (lo < hi) {
                for (int64_t idx = lo + static_cast<int64_t>(threadIdx.x);
                     idx < hi; idx += static_cast<int64_t>(blockDim.x)) {
                    const uint64_t off_u =
                        static_cast<uint64_t>(idx) - static_cast<uint64_t>(start);
                    const int64_t pos_val = static_cast<int64_t>(
                        static_cast<uint64_t>(base) + off_u);
                    positions[idx] = static_cast<PosT>(pos_val);
                }
            }
        }
        if (seq_mode) __syncthreads();
    }
}

template <typename ReqT, typename CuT, typename LimT, typename BaseT, bool HAS_LA>
__global__ void check_ragged_gather_kernel(
        const ReqT* __restrict__ req_indices,
        const CuT* __restrict__ cu_query_lens,
        const LimT* __restrict__ row_limits,
        const BaseT* __restrict__ base_offsets,
        int32_t* __restrict__ flags,
        unsigned long long* __restrict__ la_owner,
        int64_t num_reqs,
        int64_t num_states) {
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         r < num_reqs;
         r += static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x)) {
        if (static_cast<int64_t>(cu_query_lens[r]) > static_cast<int64_t>(cu_query_lens[r + 1])) {
            atomicOr(&flags[0], 1);
        }
        if (HAS_LA) {
            const int64_t state = static_cast<int64_t>(req_indices[r]);
            if (state >= 0 && state < num_states) {
                const int64_t limit = static_cast<int64_t>(row_limits[state]);
                const int64_t base = static_cast<int64_t>(base_offsets[state]);
                if (base >= 0 && base < limit) {
                    atomicMax(&la_owner[state], static_cast<unsigned long long>(r + 1));
                }
            }
        }
    }
}

template <typename ReqT, typename CuT, typename SrcT, typename LimT, typename BaseT,
          typename TokT, typename LaT, bool HAS_LA>
__global__ void ragged_gather_rows_kernel(
        const ReqT* __restrict__ req_indices,
        const CuT* __restrict__ cu_query_lens,
        const SrcT* __restrict__ source_table,
        const LimT* __restrict__ row_limits,
        const BaseT* __restrict__ base_offsets,
        const int32_t* __restrict__ flags,
        const unsigned long long* __restrict__ la_owner,
        TokT* __restrict__ out_tokens,
        LaT* __restrict__ out_lookahead,
        int64_t num_reqs,
        int64_t num_states,
        int64_t max_seq_len,
        int64_t tok_cap,
        int64_t la_count) {
    const bool seq_mode = (flags[0] != 0);
    if (seq_mode && blockIdx.x != 0) return;

    const int64_t r_start = seq_mode ? 0 : static_cast<int64_t>(blockIdx.x);
    const int64_t r_step = seq_mode ? 1 : static_cast<int64_t>(gridDim.x);
    for (int64_t r = r_start; r < num_reqs; r += r_step) {
        const int64_t state = static_cast<int64_t>(req_indices[r]);
        if (state >= 0 && state < num_states) {
            const int64_t limit = static_cast<int64_t>(row_limits[state]);
            const int64_t base = static_cast<int64_t>(base_offsets[state]);
            if (base >= 0 && base < limit) {
                const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
                const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
                const uint64_t q_len_u = end > start
                    ? (static_cast<uint64_t>(end) - static_cast<uint64_t>(start)) : 0ULL;
                const SrcT* req_ptr = source_table + state * max_seq_len;
                const int64_t eff_limit = limit < max_seq_len ? limit : max_seq_len;
                if (end > start && base < eff_limit) {
                    const int64_t lo = start > 0 ? start : 0;
                    const int64_t hi = end < tok_cap ? end : tok_cap;
                    if (lo < hi) {
                        const uint64_t avail_u = static_cast<uint64_t>(eff_limit - base);
                        const uint64_t lo_off_u =
                            static_cast<uint64_t>(lo) - static_cast<uint64_t>(start);
                        if (lo_off_u < avail_u) {
                            const uint64_t rem_u = avail_u - lo_off_u;
                            const uint64_t span_u = static_cast<uint64_t>(hi - lo);
                            const int64_t eff_hi = lo + static_cast<int64_t>(
                                span_u < rem_u ? span_u : rem_u);
                            for (int64_t dst_idx = lo + static_cast<int64_t>(threadIdx.x);
                                 dst_idx < eff_hi; dst_idx += static_cast<int64_t>(blockDim.x)) {
                                const uint64_t off_u =
                                    static_cast<uint64_t>(dst_idx) - static_cast<uint64_t>(start);
                                const int64_t src_col = base + static_cast<int64_t>(off_u);
                                out_tokens[dst_idx] = static_cast<TokT>(req_ptr[src_col]);
                            }
                        }
                    }
                }
                if (HAS_LA && la_owner[state] == static_cast<unsigned long long>(r + 1)) {
                    const uint64_t eff_lim_u = eff_limit > 0 ? static_cast<uint64_t>(eff_limit) : 0ULL;
                    const uint64_t base_u = static_cast<uint64_t>(base);
                    for (int64_t la = static_cast<int64_t>(threadIdx.x);
                         la < la_count; la += static_cast<int64_t>(blockDim.x)) {
                        LaT val = static_cast<LaT>(0);
                        if (q_len_u <= eff_lim_u && base_u <= eff_lim_u - q_len_u) {
                            const uint64_t rem_u = eff_lim_u - q_len_u - base_u;
                            if (static_cast<uint64_t>(la) < rem_u) {
                                const int64_t pos = static_cast<int64_t>(
                                    base_u + q_len_u + static_cast<uint64_t>(la));
                                val = static_cast<LaT>(req_ptr[pos]);
                            }
                        }
                        out_lookahead[la * num_states + state] = val;
                    }
                }
            }
        }
        if (seq_mode) __syncthreads();
    }
}

template <typename CuQT, typename CuST, bool CHECK_SUF_I32>
__global__ void check_ragged_scatter_suffix_kernel(
        const CuQT* __restrict__ cu_query_lens,
        const CuST* __restrict__ cu_suffix_lens,
        int32_t* __restrict__ flags,
        int64_t num_reqs,
        int64_t suf_cap) {
    for (int64_t r = static_cast<int64_t>(threadIdx.x);
         r < num_reqs; r += static_cast<int64_t>(blockDim.x)) {
        const int64_t q_start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t q_end = static_cast<int64_t>(cu_query_lens[r + 1]);
        const int64_t l_start = static_cast<int64_t>(cu_suffix_lens[r]);
        const int64_t l_end = static_cast<int64_t>(cu_suffix_lens[r + 1]);
        if (q_start > q_end || l_start > l_end) {
            atomicOr(&flags[0], 1);
        } else {
            const uint64_t q_span = static_cast<uint64_t>(q_end) - static_cast<uint64_t>(q_start);
            const uint64_t s_span = static_cast<uint64_t>(l_end) - static_cast<uint64_t>(l_start);
            if (s_span > q_span) {
                atomicOr(&flags[0], 1);
            }
        }
        if (CHECK_SUF_I32 && l_end > l_start) {
            const int64_t s_lo = l_start > 0 ? l_start : 0;
            const int64_t s_hi = l_end < suf_cap ? l_end : suf_cap;
            if (s_lo < s_hi) {
                const uint64_t count_u = static_cast<uint64_t>(l_end) - static_cast<uint64_t>(l_start);
                // Check endpoints q_end - count + (s_lo - l_start) and q_end - count + (s_hi - 1 - l_start)
                // i.e. q_end - (l_end - s_lo) and q_end - (l_end - (s_hi - 1))
                const uint64_t back_lo = static_cast<uint64_t>(l_end) - static_cast<uint64_t>(s_lo);
                const uint64_t back_hi = static_cast<uint64_t>(l_end) - static_cast<uint64_t>(s_hi - 1);
                (void)count_u;
                // q_end - back fits in i32 iff (-q_end) + back fits in [-INT32_MAX, INT32_MAX+1]
                auto check_sub = [](int64_t a, uint64_t b) -> bool {
                    if (a >= 0) {
                        uint64_t ua = static_cast<uint64_t>(a);
                        if (ua >= b) return (ua - b) <= static_cast<uint64_t>(INT32_MAX);
                        return (b - ua) <= (static_cast<uint64_t>(INT32_MAX) + 1ULL);
                    }
                    uint64_t neg_a = static_cast<uint64_t>(-(a + 1)) + 1ULL;
                    if (b > (static_cast<uint64_t>(INT32_MAX) + 1ULL)) return false;
                    return neg_a <= (static_cast<uint64_t>(INT32_MAX) + 1ULL) - b;
                };
                if (!check_sub(q_end, back_lo) || !check_sub(q_end, back_hi)) {
                    atomicOr(&flags[1], 1);
                }
            }
        }
    }
}

template <typename ReqT, typename CuQT, typename CuST, typename SlT, typename ThT,
          typename FvT, typename StT, typename TokT, typename SufT>
__global__ void ragged_scatter_suffix_kernel(
        const ReqT* __restrict__ req_indices,
        const CuQT* __restrict__ cu_query_lens,
        const CuST* __restrict__ cu_suffix_lens,
        const SlT* __restrict__ seq_lens,
        const ThT* __restrict__ threshold_lens,
        const FvT* __restrict__ first_values,
        const StT* __restrict__ suffix_table,
        const int32_t* __restrict__ flags,
        TokT* __restrict__ out_tokens,
        SufT* __restrict__ out_suffix_indices,
        int64_t num_reqs,
        int64_t num_states,
        int64_t first_stride,
        int64_t max_draft,
        int64_t tok_cap,
        int64_t suf_cap,
        int64_t num_first) {
    if (flags[1] != 0) return;
    const bool seq_mode = (flags[0] != 0);
    if (seq_mode && blockIdx.x != 0) return;

    const int64_t r_start = seq_mode ? 0 : static_cast<int64_t>(blockIdx.x);
    const int64_t r_step = seq_mode ? 1 : static_cast<int64_t>(gridDim.x);
    for (int64_t r = r_start; r < num_reqs; r += r_step) {
        const int64_t l_start = static_cast<int64_t>(cu_suffix_lens[r]);
        const int64_t l_end = static_cast<int64_t>(cu_suffix_lens[r + 1]);
        const uint64_t count_u = l_end > l_start
            ? (static_cast<uint64_t>(l_end) - static_cast<uint64_t>(l_start)) : 0ULL;
        const int64_t q_end = static_cast<int64_t>(cu_query_lens[r + 1]);
        if (l_end > l_start) {
            const int64_t s_lo = l_start > 0 ? l_start : 0;
            const int64_t s_hi = l_end < suf_cap ? l_end : suf_cap;
            if (s_lo < s_hi) {
                const uint64_t beg_u = static_cast<uint64_t>(q_end) - count_u;
                for (int64_t idx_pos = s_lo + static_cast<int64_t>(threadIdx.x);
                     idx_pos < s_hi; idx_pos += static_cast<int64_t>(blockDim.x)) {
                    const uint64_t i_u =
                        static_cast<uint64_t>(idx_pos) - static_cast<uint64_t>(l_start);
                    out_suffix_indices[idx_pos] = static_cast<SufT>(
                        static_cast<int64_t>(beg_u + i_u));
                }
            }
        }
        const int64_t state = static_cast<int64_t>(req_indices[r]);
        if (state >= 0 && state < num_states && count_u != 0ULL
                && static_cast<int64_t>(seq_lens[r]) > static_cast<int64_t>(threshold_lens[state])) {
            if (num_first && threadIdx.x == 0 && q_end >= 0
                    && count_u <= static_cast<uint64_t>(q_end)) {
                const int64_t beg = static_cast<int64_t>(
                    static_cast<uint64_t>(q_end) - count_u);
                if (beg < tok_cap) {
                    out_tokens[beg] = static_cast<TokT>(first_values[state * first_stride]);
                }
            }
            const uint64_t num_first_u = static_cast<uint64_t>(num_first);
            if (count_u > num_first_u && max_draft > 0) {
                const uint64_t draft_u = count_u - num_first_u;
                const int64_t i_hi = (draft_u < static_cast<uint64_t>(max_draft))
                    ? static_cast<int64_t>(draft_u) : max_draft;
                for (int64_t i = static_cast<int64_t>(threadIdx.x);
                     i < i_hi; i += static_cast<int64_t>(blockDim.x)) {
                    const uint64_t back_u = draft_u - static_cast<uint64_t>(i);
                    if (q_end >= 0 && back_u <= static_cast<uint64_t>(q_end)) {
                        const int64_t dst_idx = static_cast<int64_t>(
                            static_cast<uint64_t>(q_end) - back_u);
                        if (dst_idx < tok_cap) {
                            out_tokens[dst_idx] = static_cast<TokT>(
                                suffix_table[state * max_draft + i]);
                        }
                    }
                }
            }
        }
        if (seq_mode) __syncthreads();
    }
}

template <typename CuT, typename PosT, typename BtT, typename ReqT, bool HAS_REQ, bool CHECK_I32>
__global__ void check_paged_slot_mapping_kernel(
        const CuT* __restrict__ cu_query_lens,
        const PosT* __restrict__ positions,
        const BtT* __restrict__ block_table,
        const ReqT* __restrict__ req_indices,
        int32_t* __restrict__ flags,
        int64_t num_reqs,
        int64_t pos_len,
        int64_t bt_rows,
        int64_t max_blocks,
        int64_t block_size,
        int64_t slot_cap) {
    int64_t actual = static_cast<int64_t>(cu_query_lens[num_reqs]);
    if (actual < 0) actual = 0;
    if (actual > slot_cap) actual = slot_cap;

    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_reqs; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
        if (threadIdx.x == 0 && start > end) {
            atomicOr(&flags[0], 1);
        }
        if (!CHECK_I32 || end <= start) continue;
        const int64_t src_row = HAS_REQ ? static_cast<int64_t>(req_indices[r]) : r;
        if (src_row < 0 || src_row >= bt_rows) continue;
        const int64_t lo = start > 0 ? start : 0;
        const int64_t hi = end < actual ? end : actual;
        if (lo < hi) {
            for (int64_t tok = lo + static_cast<int64_t>(threadIdx.x);
                 tok < hi; tok += static_cast<int64_t>(blockDim.x)) {
                if (tok < pos_len) {
                const int64_t pos = static_cast<int64_t>(positions[tok]);
                if (pos >= 0) {
                    const int64_t blk_idx = pos / block_size;
                    const int64_t blk_off = pos % block_size;
                    if (blk_idx < max_blocks) {
                        const int64_t blk_id = static_cast<int64_t>(
                            block_table[src_row * max_blocks + blk_idx]);
                        if (blk_id >= 0 && blk_id <= (INT64_MAX - blk_off) / block_size) {
                            const int64_t val = blk_id * block_size + blk_off;
                            if (val > static_cast<int64_t>(INT32_MAX)) {
                                atomicOr(&flags[1], 1);
                            }
                        }
                    }
                }
                }
            }
        }
    }
}

template <typename CuT, typename PosT, typename BtT, typename ReqT, typename OutT, bool HAS_REQ>
__global__ void paged_slot_mapping_kernel(
        const CuT* __restrict__ cu_query_lens,
        const PosT* __restrict__ positions,
        const BtT* __restrict__ block_table,
        const ReqT* __restrict__ req_indices,
        const int32_t* __restrict__ flags,
        OutT* __restrict__ out_slots,
        int64_t num_reqs,
        int64_t pos_len,
        int64_t bt_rows,
        int64_t max_blocks,
        int64_t block_size,
        int64_t slot_cap,
        int64_t pad_value) {
    if (flags[1] != 0) return;
    const bool seq_mode = (flags[0] != 0);
    if (seq_mode && blockIdx.x != 0) return;

    int64_t actual = static_cast<int64_t>(cu_query_lens[num_reqs]);
    if (actual < 0) actual = 0;
    if (actual > slot_cap) actual = slot_cap;

    if (blockIdx.x == 0 && actual < slot_cap) {
        for (int64_t tok = actual + static_cast<int64_t>(threadIdx.x);
             tok < slot_cap; tok += static_cast<int64_t>(blockDim.x)) {
            out_slots[tok] = static_cast<OutT>(pad_value);
        }
    }
    const int64_t r_start = seq_mode ? 0 : static_cast<int64_t>(blockIdx.x);
    const int64_t r_step = seq_mode ? 1 : static_cast<int64_t>(gridDim.x);
    for (int64_t r = r_start; r < num_reqs; r += r_step) {
        const int64_t src_row = HAS_REQ ? static_cast<int64_t>(req_indices[r]) : r;
        const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
        if (end > start) {
            const int64_t lo = start > 0 ? start : 0;
            const int64_t hi = end < actual ? end : actual;
            if (lo < hi) {
                for (int64_t tok = lo + static_cast<int64_t>(threadIdx.x);
                     tok < hi; tok += static_cast<int64_t>(blockDim.x)) {
                int64_t val = pad_value;
                if (tok < pos_len && src_row >= 0 && src_row < bt_rows) {
                    const int64_t pos = static_cast<int64_t>(positions[tok]);
                    if (pos >= 0) {
                        const int64_t blk_idx = pos / block_size;
                        const int64_t blk_off = pos % block_size;
                        if (blk_idx < max_blocks) {
                            const int64_t blk_id = static_cast<int64_t>(
                                block_table[src_row * max_blocks + blk_idx]);
                            if (blk_id >= 0 && blk_id <= (INT64_MAX - blk_off) / block_size) {
                                val = blk_id * block_size + blk_off;
                            }
                        }
                    }
                }
                    out_slots[tok] = static_cast<OutT>(val);
                }
            }
        }
        if (seq_mode) __syncthreads();
    }
}

template <typename SrcT, typename DstT>
struct PagedMetaGroup {
    const SrcT* src;
    DstT* dst;
    int64_t src_cols;
    int64_t dst_cols;
    int64_t block_size;
    bool slot_enabled;
};

template <int G, typename SrcT, typename DstT>
struct PagedMetaGroups {
    PagedMetaGroup<SrcT, DstT> entries[G];
};

template <int G, typename ReqT, typename CuT, typename PosT, typename NbT,
          typename SrcT, typename DstT, bool CHECK_SLOT_I32, bool CHECK_DST_I32>
__global__ void check_paged_block_metadata_kernel(
        PagedMetaGroups<G, SrcT, DstT> groups,
        const ReqT* __restrict__ req_indices,
        const CuT* __restrict__ cu_query_lens,
        const PosT* __restrict__ positions,
        const NbT* __restrict__ num_blocks,
        int32_t* __restrict__ flags,
        int64_t num_reqs,
        int64_t num_states,
        int64_t pos_len,
        int64_t slot_cap,
        bool reuse_rows) {
    const int g = blockIdx.y;
    const auto entry = groups.entries[g];
    int64_t actual = static_cast<int64_t>(cu_query_lens[num_reqs]);
    if (actual < 0) actual = 0;
    if (actual > slot_cap) actual = slot_cap;

    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_reqs; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
        if (g == 0 && threadIdx.x == 0 && start > end) {
            atomicOr(&flags[0], 1);
        }
        if (!CHECK_SLOT_I32 && !CHECK_DST_I32) continue;
        const int64_t state = static_cast<int64_t>(req_indices[r]);
        if (state < 0 || state >= num_states) continue;
        int64_t active_blocks = static_cast<int64_t>(
            num_blocks[static_cast<int64_t>(g) * num_states + state]);
        if (active_blocks < 0) active_blocks = 0;
        if (active_blocks > entry.src_cols) active_blocks = entry.src_cols;
        const SrcT* src_row = entry.src + state * entry.src_cols;
        if (CHECK_DST_I32 && !reuse_rows && active_blocks > 0) {
            const int64_t cols = active_blocks < entry.dst_cols ? active_blocks : entry.dst_cols;
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < cols; c += static_cast<int64_t>(blockDim.x)) {
                const int64_t v = static_cast<int64_t>(src_row[c]);
                if (v < static_cast<int64_t>(INT32_MIN) || v > static_cast<int64_t>(INT32_MAX)) {
                    atomicOr(&flags[1], 1);
                }
            }
        }
        if (CHECK_SLOT_I32 && entry.slot_enabled && end > start && active_blocks > 0) {
            const int64_t lo = start > 0 ? start : 0;
            const int64_t hi = end < actual ? end : actual;
            if (lo < hi) {
                for (int64_t tok = lo + static_cast<int64_t>(threadIdx.x);
                     tok < hi; tok += static_cast<int64_t>(blockDim.x)) {
                if (tok < pos_len) {
                    const int64_t pos = static_cast<int64_t>(positions[tok]);
                    if (pos >= 0) {
                        const int64_t blk_idx = pos / entry.block_size;
                        const int64_t blk_off = pos % entry.block_size;
                        if (blk_idx < active_blocks) {
                            const int64_t blk_id = static_cast<int64_t>(src_row[blk_idx]);
                            if (blk_id >= 0 && blk_id <= (INT64_MAX - blk_off) / entry.block_size) {
                                const int64_t val = blk_id * entry.block_size + blk_off;
                                if (val > static_cast<int64_t>(INT32_MAX)) {
                                    atomicOr(&flags[1], 1);
                                }
                            }
                        }
                    }
                    }
                }
            }
        }
    }
}

template <int G, typename ReqT, typename CuT, typename PosT, typename NbT,
          typename SrcT, typename DstT, typename SlotT>
__global__ void paged_block_metadata_kernel(
        PagedMetaGroups<G, SrcT, DstT> groups,
        const ReqT* __restrict__ req_indices,
        const CuT* __restrict__ cu_query_lens,
        const PosT* __restrict__ positions,
        const NbT* __restrict__ num_blocks,
        const int32_t* __restrict__ flags,
        SlotT* __restrict__ out_slots,
        int64_t num_reqs,
        int64_t num_states,
        int64_t pos_len,
        int64_t slot_stride,
        int64_t slot_cap,
        int64_t pad_value,
        bool reuse_rows) {
    if (flags[1] != 0) return;
    const bool seq_mode = (flags[0] != 0);
    if (seq_mode && blockIdx.x != 0) return;

    const int g = blockIdx.y;
    const auto entry = groups.entries[g];
    SlotT* slots_row = out_slots + static_cast<int64_t>(g) * slot_stride;

    int64_t actual = static_cast<int64_t>(cu_query_lens[num_reqs]);
    if (actual < 0) actual = 0;
    if (actual > slot_cap) actual = slot_cap;

    if (blockIdx.x == 0 && actual < slot_cap) {
        for (int64_t tok = actual + static_cast<int64_t>(threadIdx.x);
             tok < slot_cap; tok += static_cast<int64_t>(blockDim.x)) {
            slots_row[tok] = static_cast<SlotT>(pad_value);
        }
    }

    const int64_t r_start = seq_mode ? 0 : static_cast<int64_t>(blockIdx.x);
    const int64_t r_step = seq_mode ? 1 : static_cast<int64_t>(gridDim.x);
    for (int64_t r = r_start; r < num_reqs; r += r_step) {
        const int64_t state = static_cast<int64_t>(req_indices[r]);
        const bool valid_state = (state >= 0 && state < num_states);
        int64_t active_blocks = valid_state
            ? static_cast<int64_t>(num_blocks[static_cast<int64_t>(g) * num_states + state])
            : 0;
        if (active_blocks < 0) active_blocks = 0;
        if (active_blocks > entry.src_cols) active_blocks = entry.src_cols;

        if (!reuse_rows && active_blocks > 0) {
            const int64_t cols = active_blocks < entry.dst_cols ? active_blocks : entry.dst_cols;
            if (cols > 0) {
                const SrcT* src_row = entry.src + state * entry.src_cols;
                DstT* dst_row = entry.dst + r * entry.dst_cols;
                for (int64_t c = static_cast<int64_t>(threadIdx.x);
                     c < cols; c += static_cast<int64_t>(blockDim.x)) {
                    dst_row[c] = static_cast<DstT>(src_row[c]);
                }
            }
        }
        const int64_t start = static_cast<int64_t>(cu_query_lens[r]);
        const int64_t end = static_cast<int64_t>(cu_query_lens[r + 1]);
        if (end > start) {
            const int64_t lo = start > 0 ? start : 0;
            const int64_t hi = end < actual ? end : actual;
            const SrcT* src_row = valid_state ? (entry.src + state * entry.src_cols) : nullptr;
            if (lo < hi) {
                for (int64_t tok = lo + static_cast<int64_t>(threadIdx.x);
                     tok < hi; tok += static_cast<int64_t>(blockDim.x)) {
                int64_t val = pad_value;
                if (entry.slot_enabled && valid_state && tok < pos_len) {
                    const int64_t pos = static_cast<int64_t>(positions[tok]);
                    if (pos >= 0) {
                        const int64_t blk_idx = pos / entry.block_size;
                        const int64_t blk_off = pos % entry.block_size;
                        if (blk_idx < active_blocks) {
                            const int64_t blk_id = static_cast<int64_t>(src_row[blk_idx]);
                            if (blk_id >= 0 && blk_id <= (INT64_MAX - blk_off) / entry.block_size) {
                                val = blk_id * entry.block_size + blk_off;
                            }
                        }
                    }
                }
                    slots_row[tok] = static_cast<SlotT>(val);
                }
            }
        }
        if (seq_mode) __syncthreads();
    }
}

}  // namespace jt_seq_meta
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


_INSPECT_ERRORS = (AttributeError, RuntimeError, TypeError, ValueError)


def _storage_token_identity(tensor):
    try:
        info = tensor._saved_storage_version()
        if len(info) >= 2:
            return int(info[1])
    except _INSPECT_ERRORS:
        pass
    return None


def _is_pending_shared_storage(tensor):
    """Return True when an unmaterialized tensor may inherit existing storage via share_with."""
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
    except _INSPECT_ERRORS:
        return False
    if getattr(tensor, "_base", None) is not None:
        return False
    return True


def _var_identity_key(tensor):
    vid = getattr(tensor, "id", None)
    vptr = getattr(tensor, "var_ptr", None)
    if vid is not None or vptr is not None:
        return (int(vid) if vid is not None else -1, int(vptr) if vptr is not None else -1)
    return ("py", id(tensor))


def _collect_storage_info(tensor):
    """Collect native storage identity tokens, var keys, materialized spans, and pending-shared flag."""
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
            try:
                nbytes = int(cur.nbytes)
            except _INSPECT_ERRORS:
                nbytes = -1
            if nbytes > 0:
                spans.append((ptr, ptr + nbytes))
            elif nbytes < 0:
                pending_shared = True
        else:
            is_view_prod = False
            if not bool(getattr(cur, "is_finished", False)):
                try:
                    is_view_prod = bool(cur._producer_is_view())
                except _INSPECT_ERRORS:
                    is_view_prod = False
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


def _prepare_cuda_io(inputs, outputs):
    """Validate disjoint non-view outputs and isolate any potentially overlapping inputs on GPU."""
    # First check all outputs are owned, contiguous, non-view root buffers.
    for o in outputs:
        if not _is_owned_contiguous_output(o):
            return None

    infos = [_collect_storage_info(o) for o in outputs]
    # If multiple outputs have a pending shared-storage output alongside another
    # materialized/pending-shared output and we are not recording a graph,
    # non-blockingly publish the pending output so exact addresses can be compared.
    if len(outputs) > 1:
        pending_idxs = [i for i, info in enumerate(infos) if info[3]]
        has_other_addr = any(bool(info[2]) for info in infos)
        if pending_idxs and (len(pending_idxs) > 1 or has_other_addr):
            if int(getattr(jt.flags, "keep_graph", 0)) != 2:
                for i in pending_idxs:
                    outputs[i].sync(False, False)
                    infos[i] = _collect_storage_info(outputs[i])

    out_tokens = set()
    out_var_keys = set()
    out_spans = []
    out_has_pending_shared = False
    for toks, vkeys, spans, pshared in infos:
        if (
            (toks & out_tokens)
            or (vkeys & out_var_keys)
            or _spans_overlap(spans, out_spans)
            or (pshared and (bool(out_spans) or out_has_pending_shared))
            or (out_has_pending_shared and bool(spans))
        ):
            return None
        out_tokens.update(toks)
        out_var_keys.update(vkeys)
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
            or bool(vkeys & out_var_keys)
            or _spans_overlap(spans, out_spans)
            or (out_has_pending_shared and (bool(spans) or pshared))
            or (pshared and bool(out_spans))
        )
        isolated.append(inp.clone() if shares else inp)
    return tuple(isolated)


@optional_kernel(
    "nn.ragged_positions_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"int32", "int64"},
)
def _ragged_positions_cuda(
    request_indices,
    cu_query_lens,
    base_offsets,
    out_positions,
    out_seq_lens,
    *,
    pos_cap,
    seq_cap,
):
    inputs = (request_indices, cu_query_lens, base_offsets)
    outputs = (out_positions, out_seq_lens)
    tensors = inputs + outputs
    if not _cuda_placement_ok(*tensors):
        return None
    if not all(_jittor_dtype_name(t.dtype) in _INT_DTYPES for t in tensors):
        return None
    prepared = _prepare_cuda_io(inputs, outputs)
    if prepared is None:
        return None
    num_reqs = int(request_indices.shape[0])
    num_states = int(base_offsets.shape[0])
    if num_reqs == 0 and seq_cap == 0:
        return _stop_grad_outputs(out_positions), _stop_grad_outputs(out_seq_lens)

    request_indices, cu_query_lens, base_offsets = prepared
    check_pos_i32 = _jittor_dtype_name(out_positions.dtype) == "int32"
    check_seq_i32 = _jittor_dtype_name(out_seq_lens.dtype) == "int32"
    if (check_pos_i32 or check_seq_i32) and int(getattr(jt.flags, "keep_graph", 0)) == 2:
        return None
    flags_buf = jt.zeros((2,), dtype="int32").stop_grad()

    cuda_src = cached_source(
        r"""
        const int64_t num_reqs = static_cast<int64_t>(data["num_reqs"]);
        const int64_t num_states = static_cast<int64_t>(data["num_states"]);
        const int64_t pos_cap = static_cast<int64_t>(data["pos_cap"]);
        const int64_t seq_cap = static_cast<int64_t>(data["seq_cap"]);
        CHECK(cudaMemsetAsync(out2_p, 0, 2 * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess);
        if (num_reqs > 0) {
            jt_seq_meta::check_ragged_positions_kernel<
                in0_type, in1_type, in2_type, %(chk_p)s, %(chk_s)s><<<1, 256>>>(
                in0_p, in1_p, in2_p, out2_p, num_reqs, num_states, pos_cap);
            CHECK(0 == cudaGetLastError());
        }
        int64_t blocks = num_reqs > 0 ? num_reqs : 1;
        if (blocks > 65535) blocks = 65535;
        jt_seq_meta::ragged_positions_kernel<<<static_cast<int>(blocks), 256>>>(
            in0_p, in1_p, in2_p, out2_p, out0_p, out1_p,
            num_reqs, num_states, pos_cap, seq_cap);
        CHECK(0 == cudaGetLastError());
        """,
        {
            "chk_p": "true" if check_pos_i32 else "false",
            "chk_s": "true" if check_seq_i32 else "false",
        },
    )
    jt.code(
        [request_indices, cu_query_lens, base_offsets],
        [out_positions, out_seq_lens, flags_buf],
        cuda_header=_SEQUENCE_METADATA_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "num_reqs": num_reqs,
            "num_states": num_states,
            "pos_cap": pos_cap,
            "seq_cap": seq_cap,
        },
    )
    if (check_pos_i32 or check_seq_i32) and int(getattr(jt.flags, "keep_graph", 0)) != 2:
        if int(flags_buf.numpy()[1]) != 0:
            raise OverflowError("ragged_positions value overflows int32 destination")
    return _stop_grad_outputs(out_positions), _stop_grad_outputs(out_seq_lens)


@optional_kernel(
    "nn.ragged_gather_rows_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"int32", "int64"},
)
def _ragged_gather_rows_cuda(
    request_indices,
    cu_query_lens,
    source_table,
    row_limits,
    base_offsets,
    out_tokens,
    out_lookahead,
    *,
    tok_cap,
):
    has_la = out_lookahead is not None
    inputs = (request_indices, cu_query_lens, source_table, row_limits, base_offsets)
    outputs = (out_tokens, out_lookahead) if has_la else (out_tokens,)
    tensors = inputs + outputs
    if not _cuda_placement_ok(*tensors):
        return None
    if not all(_jittor_dtype_name(t.dtype) in _INT_DTYPES for t in tensors):
        return None
    if _jittor_dtype_name(source_table.dtype) == "int64" and (
        _jittor_dtype_name(out_tokens.dtype) == "int32"
        or (has_la and _jittor_dtype_name(out_lookahead.dtype) == "int32")
    ):
        return None
    prepared = _prepare_cuda_io(inputs, outputs)
    if prepared is None:
        return None

    num_reqs = int(request_indices.shape[0])
    num_states, max_seq_len = int(source_table.shape[0]), int(source_table.shape[1])
    la_count = int(out_lookahead.shape[0]) if has_la else 0
    if num_reqs == 0:
        return tuple(_stop_grad_outputs(o) for o in outputs)

    request_indices, cu_query_lens, source_table, row_limits, base_offsets = prepared

    flags_buf = jt.zeros((2,), dtype="int32").stop_grad()
    owner_len = max(num_states, 1) if has_la else 1
    owner_buf = jt.zeros((owner_len,), dtype="uint64").stop_grad()
    code_outputs = list(outputs) + [flags_buf, owner_buf]
    flags_p = "out%d_p" % len(outputs)
    owner_p = "reinterpret_cast<unsigned long long*>(out%d_p)" % (len(outputs) + 1)
    la_t = "out1_type" if has_la else "int32_t"
    la_p = "out1_p" if has_la else "static_cast<int32_t*>(nullptr)"

    cuda_src = cached_source(
        r"""
        const int64_t num_reqs = static_cast<int64_t>(data["num_reqs"]);
        const int64_t num_states = static_cast<int64_t>(data["num_states"]);
        const int64_t max_seq_len = static_cast<int64_t>(data["max_seq_len"]);
        const int64_t tok_cap = static_cast<int64_t>(data["tok_cap"]);
        const int64_t la_count = static_cast<int64_t>(data["la_count"]);
        CHECK(cudaMemsetAsync(%(flags_p)s, 0, 2 * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess);
        if (%(has_la)s && num_states > 0) {
            CHECK(cudaMemsetAsync(%(owner_p)s, 0, static_cast<size_t>(num_states) * sizeof(unsigned long long), cudaStreamPerThread) == cudaSuccess);
        }
        int64_t chk_blocks = (num_reqs + 255) / 256;
        if (chk_blocks < 1) chk_blocks = 1;
        if (chk_blocks > 65535) chk_blocks = 65535;
        jt_seq_meta::check_ragged_gather_kernel<
            in0_type, in1_type, in3_type, in4_type, %(has_la)s>
            <<<static_cast<int>(chk_blocks), 256>>>(
                in0_p, in1_p, in3_p, in4_p, %(flags_p)s, %(owner_p)s, num_reqs, num_states);
        CHECK(0 == cudaGetLastError());
        int64_t blocks = num_reqs;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_seq_meta::ragged_gather_rows_kernel<
                in0_type, in1_type, in2_type, in3_type, in4_type,
                out0_type, %(la_t)s, %(has_la)s>
                <<<static_cast<int>(blocks), 256>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, %(flags_p)s, %(owner_p)s,
                    out0_p, %(la_p)s,
                    num_reqs, num_states, max_seq_len, tok_cap, la_count);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {
            "la_t": la_t,
            "la_p": la_p,
            "has_la": "true" if has_la else "false",
            "flags_p": flags_p,
            "owner_p": owner_p,
        },
    )
    jt.code(
        [request_indices, cu_query_lens, source_table, row_limits, base_offsets],
        code_outputs,
        cuda_header=_SEQUENCE_METADATA_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "num_reqs": num_reqs,
            "num_states": num_states,
            "max_seq_len": max_seq_len,
            "tok_cap": tok_cap,
            "la_count": la_count,
        },
    )
    return tuple(_stop_grad_outputs(o) for o in outputs)


@optional_kernel(
    "nn.ragged_scatter_suffix_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"int32", "int64"},
)
def _ragged_scatter_suffix_cuda(
    request_indices,
    cu_query_lens,
    cu_suffix_lens,
    seq_lens,
    threshold_lens,
    first_values,
    suffix_table,
    out_tokens,
    out_suffix_indices,
    *,
    tok_cap,
    suf_cap,
    first_stride,
    include_first,
):
    inputs = (
        request_indices,
        cu_query_lens,
        cu_suffix_lens,
        seq_lens,
        threshold_lens,
        first_values,
        suffix_table,
    )
    outputs = (out_tokens, out_suffix_indices)
    tensors = inputs + outputs
    if not _cuda_placement_ok(*tensors):
        return None
    if not all(_jittor_dtype_name(t.dtype) in _INT_DTYPES for t in tensors):
        return None
    prepared = _prepare_cuda_io(inputs, outputs)
    if prepared is None:
        return None

    num_reqs = int(request_indices.shape[0])
    num_states = int(threshold_lens.shape[0])
    max_draft = int(suffix_table.shape[1])
    if num_reqs == 0:
        return _stop_grad_outputs(out_tokens), _stop_grad_outputs(out_suffix_indices)

    inputs = prepared
    tok_narrow = (
        _jittor_dtype_name(out_tokens.dtype) == "int32"
        and (
            _jittor_dtype_name(first_values.dtype) == "int64"
            or _jittor_dtype_name(suffix_table.dtype) == "int64"
        )
    )
    if tok_narrow:
        return None
    check_suf_i32 = _jittor_dtype_name(out_suffix_indices.dtype) == "int32"
    if check_suf_i32 and int(getattr(jt.flags, "keep_graph", 0)) == 2:
        return None
    flags_buf = jt.zeros((2,), dtype="int32").stop_grad()

    cuda_src = cached_source(
        r"""
        const int64_t num_reqs = static_cast<int64_t>(data["num_reqs"]);
        const int64_t num_states = static_cast<int64_t>(data["num_states"]);
        const int64_t first_stride = static_cast<int64_t>(data["first_stride"]);
        const int64_t max_draft = static_cast<int64_t>(data["max_draft"]);
        const int64_t tok_cap = static_cast<int64_t>(data["tok_cap"]);
        const int64_t suf_cap = static_cast<int64_t>(data["suf_cap"]);
        const int64_t num_first = static_cast<int64_t>(data["num_first"]);
        CHECK(cudaMemsetAsync(out2_p, 0, 2 * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess);
        jt_seq_meta::check_ragged_scatter_suffix_kernel<in1_type, in2_type, %(chk_s)s><<<1, 256>>>(
            in1_p, in2_p, out2_p, num_reqs, suf_cap);
        CHECK(0 == cudaGetLastError());
        int64_t blocks = num_reqs;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_seq_meta::ragged_scatter_suffix_kernel<<<static_cast<int>(blocks), 256>>>(
                in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, out2_p, out0_p, out1_p,
                num_reqs, num_states, first_stride, max_draft, tok_cap, suf_cap, num_first);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {"chk_s": "true" if check_suf_i32 else "false"},
    )
    jt.code(
        list(inputs),
        [out_tokens, out_suffix_indices, flags_buf],
        cuda_header=_SEQUENCE_METADATA_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "num_reqs": num_reqs,
            "num_states": num_states,
            "first_stride": first_stride,
            "max_draft": max_draft,
            "tok_cap": tok_cap,
            "suf_cap": suf_cap,
            "num_first": 1 if include_first else 0,
        },
    )
    if check_suf_i32 and int(getattr(jt.flags, "keep_graph", 0)) != 2:
        if int(flags_buf.numpy()[1]) != 0:
            raise OverflowError("out_suffix_indices value overflows int32 destination")
    return _stop_grad_outputs(out_tokens), _stop_grad_outputs(out_suffix_indices)


@optional_kernel(
    "nn.paged_slot_mapping_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"int32", "int64"},
)
def _paged_slot_mapping_cuda(
    cu_query_lens,
    positions,
    block_table,
    out_slots,
    *,
    block_size,
    request_indices=None,
    pad_value=-1,
    slot_cap,
):
    if abs(pad_value) > _EXACT_DOUBLE_INT_LIMIT or block_size > _EXACT_DOUBLE_INT_LIMIT:
        return None
    has_req = request_indices is not None
    inputs = (
        (cu_query_lens, positions, block_table, request_indices)
        if has_req
        else (cu_query_lens, positions, block_table)
    )
    tensors = inputs + (out_slots,)
    if not _cuda_placement_ok(*tensors):
        return None
    if not all(_jittor_dtype_name(t.dtype) in _INT_DTYPES for t in tensors):
        return None
    prepared = _prepare_cuda_io(inputs, (out_slots,))
    if prepared is None:
        return None

    num_reqs = int(cu_query_lens.shape[0]) - 1
    pos_len = int(positions.shape[0])
    bt_rows, max_blocks = int(block_table.shape[0]), int(block_table.shape[1])
    if slot_cap <= 0:
        return _stop_grad_outputs(out_slots)

    inputs = prepared
    check_i32 = _jittor_dtype_name(out_slots.dtype) == "int32"
    if check_i32 and int(getattr(jt.flags, "keep_graph", 0)) == 2:
        return None
    flags_buf = jt.zeros((2,), dtype="int32").stop_grad()

    req_t = "in3_type" if has_req else "int32_t"
    req_p = "in3_p" if has_req else "static_cast<const int32_t*>(nullptr)"

    cuda_src = cached_source(
        r"""
        const int64_t num_reqs = static_cast<int64_t>(data["num_reqs"]);
        const int64_t pos_len = static_cast<int64_t>(data["pos_len"]);
        const int64_t bt_rows = static_cast<int64_t>(data["bt_rows"]);
        const int64_t max_blocks = static_cast<int64_t>(data["max_blocks"]);
        const int64_t block_size = static_cast<int64_t>(data["block_size"]);
        const int64_t slot_cap = static_cast<int64_t>(data["slot_cap"]);
        const int64_t pad_value = static_cast<int64_t>(data["pad_value"]);
        CHECK(cudaMemsetAsync(out1_p, 0, 2 * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess);
        int64_t blocks = num_reqs > 0 ? num_reqs : 1;
        if (blocks > 65535) blocks = 65535;
        if (num_reqs > 0) {
            jt_seq_meta::check_paged_slot_mapping_kernel<
                in0_type, in1_type, in2_type, %(req_t)s, %(has_req)s, %(chk_i32)s>
                <<<static_cast<int>(blocks), 256>>>(
                    in0_p, in1_p, in2_p, %(req_p)s, out1_p,
                    num_reqs, pos_len, bt_rows, max_blocks, block_size, slot_cap);
            CHECK(0 == cudaGetLastError());
        }
        jt_seq_meta::paged_slot_mapping_kernel<
            in0_type, in1_type, in2_type, %(req_t)s, out0_type, %(has_req)s>
            <<<static_cast<int>(blocks), 256>>>(
                in0_p, in1_p, in2_p, %(req_p)s, out1_p, out0_p,
                num_reqs, pos_len, bt_rows, max_blocks, block_size, slot_cap, pad_value);
        CHECK(0 == cudaGetLastError());
        """,
        {
            "req_t": req_t,
            "req_p": req_p,
            "has_req": "true" if has_req else "false",
            "chk_i32": "true" if check_i32 else "false",
        },
    )
    jt.code(
        list(inputs),
        [out_slots, flags_buf],
        cuda_header=_SEQUENCE_METADATA_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "num_reqs": num_reqs,
            "pos_len": pos_len,
            "bt_rows": bt_rows,
            "max_blocks": max_blocks,
            "block_size": block_size,
            "slot_cap": slot_cap,
            "pad_value": pad_value,
        },
    )
    if check_i32 and int(getattr(jt.flags, "keep_graph", 0)) != 2:
        if int(flags_buf.numpy()[1]) != 0:
            raise OverflowError("slot_id value overflows int32 destination")
    return _stop_grad_outputs(out_slots)


@optional_kernel(
    "nn.paged_block_metadata_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"int32", "int64"},
)
def _paged_block_metadata_cuda(
    request_indices,
    cu_query_lens,
    positions,
    src_block_tables,
    num_blocks_2d,
    dst_block_tables,
    out_slot_mappings,
    *,
    block_sizes,
    slot_enabled,
    reuse_rows=False,
    pad_value=-1,
    slot_cap,
):
    num_groups = len(src_block_tables)
    if num_groups < 1 or num_groups > _MAX_CUDA_GROUPS:
        return None
    if abs(pad_value) > _EXACT_DOUBLE_INT_LIMIT or any(
        bs > _EXACT_DOUBLE_INT_LIMIT for bs in block_sizes
    ):
        return None

    src_dtypes = {_jittor_dtype_name(t.dtype) for t in src_block_tables}
    if len(src_dtypes) != 1:
        return None
    if not reuse_rows:
        dst_dtypes = {_jittor_dtype_name(t.dtype) for t in dst_block_tables}
        if len(dst_dtypes) != 1:
            return None

    inputs = (request_indices, cu_query_lens, positions, num_blocks_2d) + tuple(src_block_tables)
    outputs = (out_slot_mappings,) if reuse_rows else (tuple(dst_block_tables) + (out_slot_mappings,))
    tensors = inputs + outputs
    if not _cuda_placement_ok(*tensors):
        return None
    if not all(_jittor_dtype_name(t.dtype) in _INT_DTYPES for t in tensors):
        return None
    prepared = _prepare_cuda_io(inputs, outputs)
    if prepared is None:
        return None

    num_reqs = int(request_indices.shape[0])
    num_states = int(num_blocks_2d.shape[1])
    pos_len = int(positions.shape[0])
    slot_stride = int(out_slot_mappings.shape[1])
    if num_reqs == 0 and slot_cap == 0:
        return tuple(_stop_grad_outputs(d) for d in dst_block_tables), _stop_grad_outputs(out_slot_mappings)

    inputs = prepared
    check_slot_i32 = _jittor_dtype_name(out_slot_mappings.dtype) == "int32"
    check_dst_i32 = (
        (not reuse_rows)
        and next(iter(src_dtypes)) == "int64"
        and _jittor_dtype_name(dst_block_tables[0].dtype) == "int32"
    )
    if (check_slot_i32 or check_dst_i32) and int(getattr(jt.flags, "keep_graph", 0)) == 2:
        return None
    flags_buf = jt.zeros((2,), dtype="int32").stop_grad()
    code_outputs = list(outputs) + [flags_buf]
    flags_p = "out%d_p" % len(outputs)

    if reuse_rows:
        entries_init = ",\n".join(
            "{in%d_p, nullptr, static_cast<int64_t>(in%d_shape1), 0, "
            "static_cast<int64_t>(data[\"bs_%d\"]), static_cast<int>(data[\"en_%d\"]) != 0}"
            % (4 + g, 4 + g, g, g)
            for g in range(num_groups)
        )
        dst_type_name = "in4_type"
        slots_out_ptr = "out0_p"
    else:
        entries_init = ",\n".join(
            "{in%d_p, out%d_p, static_cast<int64_t>(in%d_shape1), static_cast<int64_t>(out%d_shape1), "
            "static_cast<int64_t>(data[\"bs_%d\"]), static_cast<int>(data[\"en_%d\"]) != 0}"
            % (4 + g, g, 4 + g, g, g, g)
            for g in range(num_groups)
        )
        dst_type_name = "out0_type"
        slots_out_ptr = "out%d_p" % num_groups

    cuda_src = cached_source(
        r"""
        jt_seq_meta::PagedMetaGroups<%(num_groups)d, in4_type, %(dst_type_name)s> layouts{{%(entries)s}};
        const int64_t num_reqs = static_cast<int64_t>(data["num_reqs"]);
        const int64_t num_states = static_cast<int64_t>(data["num_states"]);
        const int64_t pos_len = static_cast<int64_t>(data["pos_len"]);
        const int64_t slot_stride = static_cast<int64_t>(data["slot_stride"]);
        const int64_t slot_cap = static_cast<int64_t>(data["slot_cap"]);
        const int64_t pad_value = static_cast<int64_t>(data["pad_value"]);
        const bool reuse_rows = (static_cast<int>(data["reuse_rows"]) != 0);
        CHECK(cudaMemsetAsync(%(flags_p)s, 0, 2 * sizeof(int32_t), cudaStreamPerThread) == cudaSuccess);
        int64_t bx = num_reqs > 0 ? num_reqs : 1;
        if (bx > 65535) bx = 65535;
        if (num_reqs > 0) {
            jt_seq_meta::check_paged_block_metadata_kernel<
                %(num_groups)d, in0_type, in1_type, in2_type, in3_type,
                in4_type, %(dst_type_name)s, %(chk_slot)s, %(chk_dst)s>
                <<<dim3(static_cast<unsigned>(bx), %(num_groups)d), 128>>>(
                    layouts, in0_p, in1_p, in2_p, in3_p, %(flags_p)s,
                    num_reqs, num_states, pos_len, slot_cap, reuse_rows);
            CHECK(0 == cudaGetLastError());
        }
        jt_seq_meta::paged_block_metadata_kernel<%(num_groups)d>
            <<<dim3(static_cast<unsigned>(bx), %(num_groups)d), 128>>>(
                layouts, in0_p, in1_p, in2_p, in3_p, %(flags_p)s, %(slots_out_ptr)s,
                num_reqs, num_states, pos_len, slot_stride, slot_cap, pad_value, reuse_rows);
        CHECK(0 == cudaGetLastError());
        """,
        {
            "num_groups": num_groups,
            "entries": entries_init,
            "dst_type_name": dst_type_name,
            "slots_out_ptr": slots_out_ptr,
            "flags_p": flags_p,
            "chk_slot": "true" if check_slot_i32 else "false",
            "chk_dst": "true" if check_dst_i32 else "false",
        },
    )

    data = {
        "_order_prepared_storage_writes": 1,
        "num_reqs": num_reqs,
        "num_states": num_states,
        "pos_len": pos_len,
        "slot_stride": slot_stride,
        "slot_cap": slot_cap,
        "pad_value": pad_value,
        "reuse_rows": 1 if reuse_rows else 0,
    }
    for g in range(num_groups):
        data["bs_%d" % g] = block_sizes[g]
        data["en_%d" % g] = 1 if slot_enabled[g] else 0

    jt.code(
        list(inputs),
        code_outputs,
        cuda_header=_SEQUENCE_METADATA_HEADER,
        cuda_src=cuda_src,
        data=data,
    )
    if (check_slot_i32 or check_dst_i32) and int(getattr(jt.flags, "keep_graph", 0)) != 2:
        if int(flags_buf.numpy()[1]) != 0:
            raise OverflowError("paged_block_metadata value overflows int32 destination")
    return tuple(_stop_grad_outputs(d) for d in dst_block_tables), _stop_grad_outputs(out_slot_mappings)
