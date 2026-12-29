"""Private CUDA kernels for MLA concatenation, paged caches, and FP8 indexer ops."""

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor._runtime.dispatch import optional_kernel

from ._inference import cached_source

_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_QUANT_FLOAT_DTYPES = ("float16", "bfloat16", "float32")
_INT_DTYPES = ("int32", "int64")
_GATHER_DTYPES = (
    "uint8", "int8", "int16", "uint16", "int32", "uint32",
    "int64", "uint64", "float16", "bfloat16", "float32", "float64",
)
_ELEM_BYTES = {
    "uint8": 1, "int8": 1,
    "int16": 2, "uint16": 2, "float16": 2, "bfloat16": 2,
    "int32": 4, "uint32": 4, "float32": 4,
    "int64": 8, "uint64": 8, "float64": 8,
}

_MLA_CACHE_HEADER = r"""
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

namespace jt_mla_cache {

template <int N> struct RawBits;
template <> struct RawBits<1> { using type = uint8_t; };
template <> struct RawBits<2> { using type = uint16_t; };
template <> struct RawBits<4> { using type = uint32_t; };
template <> struct RawBits<8> { using type = uint64_t; };

template <typename T>
__device__ __forceinline__ void copy_raw_elem(T* dst, const T* src) {
    typename RawBits<sizeof(T)>::type bits;
    memcpy(&bits, src, sizeof(T));
    memcpy(dst, &bits, sizeof(T));
}

__device__ __forceinline__ uint8_t encode_fp8_e4m3fn(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return 0x7fu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out_u32;
    asm("{\n\t"
        ".reg .b16 v;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 v, 0.0, %1;\n\t"
        "cvt.u32.u16 %0, v;\n\t"
        "}"
        : "=r"(out_u32) : "f"(x));
    return static_cast<uint8_t>(out_u32 & 0xffu);
#else
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    if (abs_u >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    int exp32 = static_cast<int>(abs_u >> 23);
    uint32_t mant23 = abs_u & 0x7fffffu;
    if (exp32 >= 121) {
        uint32_t e8 = static_cast<uint32_t>(exp32 - 120);
        uint32_t m3 = mant23 >> 20;
        uint32_t rem = mant23 & 0xfffffu;
        uint32_t round_up = (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u;
        uint32_t res = ((e8 << 3) | m3) + round_up;
        if (res > 0x7eu) res = 0x7eu;
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(res));
    }
    if (exp32 >= 117) {
        uint32_t full_mant = 0x800000u | mant23;
        uint32_t shift = static_cast<uint32_t>(141 - exp32);
        uint32_t m = full_mant >> shift;
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rem = full_mant & ((1u << shift) - 1u);
        uint32_t round_up = (rem > half_bit || (rem == half_bit && (m & 1u))) ? 1u : 0u;
        uint32_t res = m + round_up;
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(res));
    }
    return sign;
#endif
}

__device__ __forceinline__ float ceil_pow2_f32(float x) {
    if (!isfinite(x) || x <= 0.0f) return x;
    uint32_t u = __float_as_uint(x);
    uint32_t exp_bits = u & 0x7f800000u;
    uint32_t mant = u & 0x7fffffu;
    if (exp_bits != 0u) {
        if (mant != 0u) {
            u = exp_bits + 0x00800000u;
        }
        return __uint_as_float(u);
    }
    // Positive FP32 subnormal: exact bit-level power-of-two ceiling.
    if ((mant & (mant - 1u)) == 0u) return x;
    uint32_t m = mant - 1u;
    m |= m >> 1;
    m |= m >> 2;
    m |= m >> 4;
    m |= m >> 8;
    m |= m >> 16;
    return __uint_as_float(m + 1u);
}

template <typename NopeT, typename PeT, typename OutT, bool BROADCAST_PE>
__global__ void mla_concat_copy_kernel(
        const NopeT* __restrict__ nope,
        const PeT* __restrict__ pe,
        OutT* __restrict__ out,
        int64_t tokens,
        int64_t heads,
        int64_t dim_nope,
        int64_t dim_pe) {
    const int64_t total_rows = tokens * heads;
    const int64_t width = dim_nope + dim_pe;
    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < total_rows; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok = row / heads;
        const NopeT* n_ptr = nope + row * dim_nope;
        const PeT* p_ptr = pe + (BROADCAST_PE ? tok : row) * dim_pe;
        OutT* o_ptr = out + row * width;
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < dim_nope; d += static_cast<int64_t>(blockDim.x)) {
            copy_raw_elem(o_ptr + d, n_ptr + d);
        }
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < dim_pe; d += static_cast<int64_t>(blockDim.x)) {
            copy_raw_elem(o_ptr + dim_nope + d, p_ptr + d);
        }
    }
}

template <typename NopeT, typename PeT, typename PosT, typename CsT, typename OutT,
          typename AccT, bool BROADCAST_PE, bool INTERLEAVED>
__global__ void mla_concat_rope_kernel(
        const NopeT* __restrict__ nope,
        const PeT* __restrict__ pe,
        const PosT* __restrict__ positions,
        const CsT* __restrict__ cos_sin,
        OutT* __restrict__ out,
        int64_t tokens,
        int64_t heads,
        int64_t dim_nope,
        int64_t dim_pe,
        int64_t max_pos) {
    const int64_t total_rows = tokens * heads;
    const int64_t width = dim_nope + dim_pe;
    const int64_t half = dim_pe / 2;
    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < total_rows; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok = row / heads;
        const int64_t pos = static_cast<int64_t>(positions[tok]);
        const bool valid_pos = (pos >= 0 && pos < max_pos);
        const NopeT* n_ptr = nope + row * dim_nope;
        const PeT* p_ptr = pe + (BROADCAST_PE ? tok : row) * dim_pe;
        OutT* o_ptr = out + row * width;

        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < dim_nope; d += static_cast<int64_t>(blockDim.x)) {
            copy_raw_elem(o_ptr + d, n_ptr + d);
        }
        for (int64_t pair = static_cast<int64_t>(threadIdx.x);
             pair < half; pair += static_cast<int64_t>(blockDim.x)) {
            const int64_t i0 = INTERLEAVED ? (2 * pair) : pair;
            const int64_t i1 = INTERLEAVED ? (2 * pair + 1) : (pair + half);
            if (!valid_pos) {
                o_ptr[dim_nope + i0] = static_cast<OutT>(0.0f);
                o_ptr[dim_nope + i1] = static_cast<OutT>(0.0f);
            } else {
                const AccT c = static_cast<AccT>(cos_sin[pos * dim_pe + pair]);
                const AccT s = static_cast<AccT>(cos_sin[pos * dim_pe + half + pair]);
                const AccT x = static_cast<AccT>(p_ptr[i0]);
                const AccT y = static_cast<AccT>(p_ptr[i1]);
                o_ptr[dim_nope + i0] = static_cast<OutT>(x * c - y * s);
                o_ptr[dim_nope + i1] = static_cast<OutT>(x * s + y * c);
            }
        }
    }
}

template <typename SlotT>
__global__ void mark_slot_winners_kernel(
        const SlotT* __restrict__ slots,
        unsigned long long* __restrict__ bucket_max_tok_p1,
        int64_t tokens,
        int64_t slot_capacity,
        int64_t bucket_len) {
    for (int64_t tok = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)
                     + static_cast<int64_t>(threadIdx.x);
         tok < tokens;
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
    if (threadIdx.x == 0) *s_superseded = 0;
    __syncthreads();
    for (int64_t j = tok + 1 + static_cast<int64_t>(threadIdx.x);
         j <= hi_tok; j += static_cast<int64_t>(blockDim.x)) {
        if (static_cast<int64_t>(slots[j]) == slot) {
            *s_superseded = 1;
            break;
        }
    }
    __syncthreads();
    const bool ok = (*s_superseded == 0);
    __syncthreads();
    return ok;
}

template <typename LatT, typename PeT, typename SlotT, typename CacheT>
__global__ void mla_concat_cache_copy_kernel(
        const LatT* __restrict__ latent,
        const PeT* __restrict__ key_pe,
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        CacheT* __restrict__ cache,
        int64_t tokens,
        int64_t dim_latent,
        int64_t dim_pe,
        int64_t slot_capacity,
        int64_t bucket_len) {
    __shared__ int s_superseded;
    const int64_t width = dim_latent + dim_pe;
    for (int64_t tok = static_cast<int64_t>(blockIdx.x);
         tok < tokens; tok += static_cast<int64_t>(gridDim.x)) {
        const int64_t slot = static_cast<int64_t>(slots[tok]);
        if (slot < 0 || slot >= slot_capacity) continue;
        if (!block_is_slot_winner(slots, bucket_max_tok_p1, tok, slot, bucket_len, &s_superseded)) {
            continue;
        }
        const LatT* l_ptr = latent + tok * dim_latent;
        const PeT* p_ptr = key_pe + tok * dim_pe;
        CacheT* dst = cache + slot * width;
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < dim_latent; d += static_cast<int64_t>(blockDim.x)) {
            copy_raw_elem(dst + d, l_ptr + d);
        }
        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < dim_pe; d += static_cast<int64_t>(blockDim.x)) {
            copy_raw_elem(dst + dim_latent + d, p_ptr + d);
        }
    }
}

template <typename LatT, typename PeT, typename SlotT, typename PosT, typename CsT,
          typename CacheT, typename AccT, bool INTERLEAVED>
__global__ void mla_concat_cache_rope_kernel(
        const LatT* __restrict__ latent,
        const PeT* __restrict__ key_pe,
        const SlotT* __restrict__ slots,
        const PosT* __restrict__ positions,
        const CsT* __restrict__ cos_sin,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        CacheT* __restrict__ cache,
        int64_t tokens,
        int64_t dim_latent,
        int64_t dim_pe,
        int64_t max_pos,
        int64_t slot_capacity,
        int64_t bucket_len) {
    __shared__ int s_superseded;
    const int64_t width = dim_latent + dim_pe;
    const int64_t half = dim_pe / 2;
    for (int64_t tok = static_cast<int64_t>(blockIdx.x);
         tok < tokens; tok += static_cast<int64_t>(gridDim.x)) {
        const int64_t slot = static_cast<int64_t>(slots[tok]);
        if (slot < 0 || slot >= slot_capacity) continue;
        if (!block_is_slot_winner(slots, bucket_max_tok_p1, tok, slot, bucket_len, &s_superseded)) {
            continue;
        }
        const int64_t pos = static_cast<int64_t>(positions[tok]);
        const bool valid_pos = (pos >= 0 && pos < max_pos);
        const LatT* l_ptr = latent + tok * dim_latent;
        const PeT* p_ptr = key_pe + tok * dim_pe;
        CacheT* dst = cache + slot * width;

        for (int64_t d = static_cast<int64_t>(threadIdx.x);
             d < dim_latent; d += static_cast<int64_t>(blockDim.x)) {
            copy_raw_elem(dst + d, l_ptr + d);
        }
        for (int64_t pair = static_cast<int64_t>(threadIdx.x);
             pair < half; pair += static_cast<int64_t>(blockDim.x)) {
            const int64_t i0 = INTERLEAVED ? (2 * pair) : pair;
            const int64_t i1 = INTERLEAVED ? (2 * pair + 1) : (pair + half);
            if (!valid_pos) {
                dst[dim_latent + i0] = static_cast<CacheT>(0.0f);
                dst[dim_latent + i1] = static_cast<CacheT>(0.0f);
            } else {
                const AccT c = static_cast<AccT>(cos_sin[pos * dim_pe + pair]);
                const AccT s = static_cast<AccT>(cos_sin[pos * dim_pe + half + pair]);
                const AccT x = static_cast<AccT>(p_ptr[i0]);
                const AccT y = static_cast<AccT>(p_ptr[i1]);
                dst[dim_latent + i0] = static_cast<CacheT>(x * c - y * s);
                dst[dim_latent + i1] = static_cast<CacheT>(x * s + y * c);
            }
        }
    }
}

template <typename SrcT, typename BtT, typename CuT, typename StT, typename OutT, bool HAS_STARTS>
__global__ void paged_cache_gather_kernel(
        const SrcT* __restrict__ src_cache,
        const BtT* __restrict__ block_table,
        const CuT* __restrict__ cu_seqlens,
        const StT* __restrict__ seq_starts,
        OutT* __restrict__ out,
        int64_t num_tokens,
        int64_t num_reqs,
        int64_t max_blocks,
        int64_t num_blocks,
        int64_t block_size,
        int64_t width) {
    for (int64_t tok = static_cast<int64_t>(blockIdx.x);
         tok < num_tokens; tok += static_cast<int64_t>(gridDim.x)) {
        int64_t lo = 0;
        int64_t hi = num_reqs;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t end = static_cast<int64_t>(cu_seqlens[mid + 1]);
            if (tok >= end) lo = mid + 1;
            else hi = mid;
        }
        bool valid = false;
        int64_t src_row_off = 0;
        if (lo < num_reqs) {
            int64_t begin = static_cast<int64_t>(cu_seqlens[lo]);
            if (begin >= 0 && tok >= begin) {
                int64_t local = tok - begin;
                int64_t src_tok = local;
                valid = true;
                if (HAS_STARTS) {
                    const int64_t st = static_cast<int64_t>(seq_starts[lo]);
                    if (st < 0 || st > (INT64_MAX - local)) {
                        valid = false;
                    } else {
                        src_tok = local + st;
                    }
                }
                if (valid) {
                    int64_t logical = src_tok / block_size;
                    if (logical >= 0 && logical < max_blocks) {
                        int64_t phys = static_cast<int64_t>(block_table[lo * max_blocks + logical]);
                        if (phys >= 0 && phys < num_blocks) {
                            int64_t offset = src_tok % block_size;
                            src_row_off = (phys * block_size + offset) * width;
                        } else {
                            valid = false;
                        }
                    } else {
                        valid = false;
                    }
                }
            }
        }
        OutT* dst_row = out + tok * width;
        if (valid) {
            const SrcT* src_row = src_cache + src_row_off;
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < width; c += static_cast<int64_t>(blockDim.x)) {
                copy_raw_elem(dst_row + c, src_row + c);
            }
        } else {
            typename RawBits<sizeof(OutT)>::type zero_bits = 0;
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < width; c += static_cast<int64_t>(blockDim.x)) {
                memcpy(dst_row + c, &zero_bits, sizeof(OutT));
            }
        }
    }
}

template <typename LatT, typename PeT, typename SlotT, typename CacheT>
__global__ void quantize_and_cache_mla_kernel(
        const LatT* __restrict__ latent,
        const PeT* __restrict__ key_pe,
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        CacheT* __restrict__ cache,
        int64_t tokens,
        int64_t dim_latent,
        int64_t num_groups,
        int64_t group_size,
        int64_t dim_pe,
        int64_t pe_bytes,
        int64_t row_bytes,
        int64_t slot_capacity,
        int64_t bucket_len) {
    __shared__ float s_amax[256];
    __shared__ int s_nan[256];
    __shared__ float s_scale;
    __shared__ int s_superseded;
    const int tid = threadIdx.x;
    const int64_t total_tg = tokens * num_groups;
    for (int64_t tg = static_cast<int64_t>(blockIdx.x);
         tg < total_tg; tg += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok = tg / num_groups;
        const int64_t grp = tg - tok * num_groups;
        const int64_t slot = static_cast<int64_t>(slots[tok]);
        if (slot < 0 || slot >= slot_capacity) continue;
        if (!block_is_slot_winner(slots, bucket_max_tok_p1, tok, slot, bucket_len, &s_superseded)) {
            continue;
        }

        const LatT* src = latent + tok * dim_latent + grp * group_size;
        float local_amax = 0.0f;
        int local_nan = 0;
        for (int64_t i = static_cast<int64_t>(tid);
             i < group_size; i += static_cast<int64_t>(blockDim.x)) {
            float v = static_cast<float>(src[i]);
            if (isnan(v)) {
                local_nan = 1;
            } else {
                float av = fabsf(v);
                if (av > local_amax) local_amax = av;
            }
        }
        s_amax[tid] = local_amax;
        s_nan[tid] = local_nan;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_nan[tid + stride]) s_nan[tid] = 1;
                if (s_amax[tid + stride] > s_amax[tid]) s_amax[tid] = s_amax[tid + stride];
            }
            __syncthreads();
        }
        uint8_t* dst_row = reinterpret_cast<uint8_t*>(cache) + slot * row_bytes;
        if (tid == 0) {
            float scale;
            if (s_nan[0]) {
                scale = __uint_as_float(0x7fc00000u);
            } else {
                float raw = __fdiv_rn(s_amax[0], 448.0f);
                scale = raw > FLT_MIN ? raw : FLT_MIN;
            }
            s_scale = scale;
            memcpy(dst_row + dim_latent + grp * 4, &scale, 4);
        }
        __syncthreads();
        const float scale = s_scale;
        const int has_nan = s_nan[0];
        __syncthreads();

        uint8_t* q_dst = dst_row + grp * group_size;
        for (int64_t i = static_cast<int64_t>(tid);
             i < group_size; i += static_cast<int64_t>(blockDim.x)) {
            if (has_nan) {
                q_dst[i] = 0x7fu;
            } else {
                float v = static_cast<float>(src[i]);
                float scaled = __fdiv_rn(v, scale);
                q_dst[i] = encode_fp8_e4m3fn(scaled);
            }
        }
        if (grp == 0 && pe_bytes > 0) {
            const uint8_t* pe_src =
                reinterpret_cast<const uint8_t*>(key_pe + tok * dim_pe);
            uint8_t* pe_dst = dst_row + dim_latent + num_groups * 4;
            for (int64_t b = static_cast<int64_t>(tid);
                 b < pe_bytes; b += static_cast<int64_t>(blockDim.x)) {
                pe_dst[b] = pe_src[b];
            }
        }
    }
}

template <typename KeyT, typename SlotT, typename CacheT, bool USE_UE8M0>
__global__ void quantize_and_cache_indexer_kernel(
        const KeyT* __restrict__ keys,
        const SlotT* __restrict__ slots,
        const unsigned long long* __restrict__ bucket_max_tok_p1,
        CacheT* __restrict__ cache,
        int64_t tokens,
        int64_t dim,
        int64_t num_groups,
        int64_t group_size,
        int64_t block_size,
        int64_t row_bytes,
        int64_t slot_capacity,
        int64_t bucket_len) {
    __shared__ float s_amax[256];
    __shared__ int s_nan[256];
    __shared__ float s_scale;
    __shared__ int s_superseded;
    const int tid = threadIdx.x;
    const int64_t total_tg = tokens * num_groups;
    const int64_t block_stride = block_size * row_bytes;
    const int64_t scale_row_bytes = num_groups * 4;
    const int64_t scales_base = block_size * dim;

    for (int64_t tg = static_cast<int64_t>(blockIdx.x);
         tg < total_tg; tg += static_cast<int64_t>(gridDim.x)) {
        const int64_t tok = tg / num_groups;
        const int64_t grp = tg - tok * num_groups;
        const int64_t slot = static_cast<int64_t>(slots[tok]);
        if (slot < 0 || slot >= slot_capacity) continue;
        if (!block_is_slot_winner(slots, bucket_max_tok_p1, tok, slot, bucket_len, &s_superseded)) {
            continue;
        }

        const KeyT* src = keys + tok * dim + grp * group_size;
        float local_amax = 0.0f;
        int local_nan = 0;
        for (int64_t i = static_cast<int64_t>(tid);
             i < group_size; i += static_cast<int64_t>(blockDim.x)) {
            float v = static_cast<float>(src[i]);
            if (isnan(v)) {
                local_nan = 1;
            } else {
                float av = fabsf(v);
                if (av > local_amax) local_amax = av;
            }
        }
        s_amax[tid] = local_amax;
        s_nan[tid] = local_nan;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_nan[tid + stride]) s_nan[tid] = 1;
                if (s_amax[tid + stride] > s_amax[tid]) s_amax[tid] = s_amax[tid + stride];
            }
            __syncthreads();
        }

        const int64_t blk = slot / block_size;
        const int64_t off = slot % block_size;
        uint8_t* blk_base = reinterpret_cast<uint8_t*>(cache) + blk * block_stride;
        if (tid == 0) {
            float scale;
            if (s_nan[0]) {
                scale = __uint_as_float(0x7fc00000u);
            } else if (USE_UE8M0) {
                float floored = s_amax[0] > 1.0e-4f ? s_amax[0] : 1.0e-4f;
                float s0 = __fdiv_rn(floored, 448.0f);
                scale = ceil_pow2_f32(s0);
            } else {
                float raw = __fdiv_rn(s_amax[0], 448.0f);
                scale = raw > FLT_MIN ? raw : FLT_MIN;
            }
            s_scale = scale;
            memcpy(blk_base + scales_base + off * scale_row_bytes + grp * 4, &scale, 4);
        }
        __syncthreads();
        const float scale = s_scale;
        const int has_nan = s_nan[0];
        __syncthreads();

        uint8_t* q_dst = blk_base + off * dim + grp * group_size;
        for (int64_t i = static_cast<int64_t>(tid);
             i < group_size; i += static_cast<int64_t>(blockDim.x)) {
            if (has_nan) {
                q_dst[i] = 0x7fu;
            } else {
                float v = static_cast<float>(src[i]);
                float scaled = __fdiv_rn(v, scale);
                q_dst[i] = encode_fp8_e4m3fn(scaled);
            }
        }
    }
}

template <typename CacheT, typename BtT, typename CuT, typename OutKT, typename OutST>
__global__ void paged_indexer_gather_kernel(
        const CacheT* __restrict__ cache,
        const BtT* __restrict__ block_table,
        const CuT* __restrict__ cu_seqlens,
        OutKT* __restrict__ dst_keys,
        OutST* __restrict__ dst_scales,
        int64_t num_tokens,
        int64_t num_reqs,
        int64_t max_blocks,
        int64_t num_blocks,
        int64_t block_size,
        int64_t dim,
        int64_t scale_row_bytes,
        int64_t row_bytes) {
    const int64_t block_stride = block_size * row_bytes;
    const int64_t scales_base = block_size * dim;
    for (int64_t tok = static_cast<int64_t>(blockIdx.x);
         tok < num_tokens; tok += static_cast<int64_t>(gridDim.x)) {
        int64_t lo = 0;
        int64_t hi = num_reqs;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t end = static_cast<int64_t>(cu_seqlens[mid + 1]);
            if (tok >= end) lo = mid + 1;
            else hi = mid;
        }
        bool valid = false;
        int64_t phys = 0;
        int64_t off = 0;
        if (lo < num_reqs) {
            int64_t begin = static_cast<int64_t>(cu_seqlens[lo]);
            if (begin >= 0 && tok >= begin) {
                int64_t local = tok - begin;
                int64_t logical = local / block_size;
                if (logical >= 0 && logical < max_blocks) {
                    phys = static_cast<int64_t>(block_table[lo * max_blocks + logical]);
                    if (phys >= 0 && phys < num_blocks) {
                        off = local % block_size;
                        valid = true;
                    }
                }
            }
        }
        uint8_t* k_out = reinterpret_cast<uint8_t*>(dst_keys) + tok * dim;
        uint8_t* s_out = reinterpret_cast<uint8_t*>(dst_scales) + tok * scale_row_bytes;
        if (valid) {
            const uint8_t* blk_base =
                reinterpret_cast<const uint8_t*>(cache) + phys * block_stride;
            const uint8_t* k_src = blk_base + off * dim;
            const uint8_t* s_src = blk_base + scales_base + off * scale_row_bytes;
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < dim; c += static_cast<int64_t>(blockDim.x)) {
                k_out[c] = k_src[c];
            }
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < scale_row_bytes; c += static_cast<int64_t>(blockDim.x)) {
                s_out[c] = s_src[c];
            }
        } else {
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < dim; c += static_cast<int64_t>(blockDim.x)) {
                k_out[c] = 0;
            }
            for (int64_t c = static_cast<int64_t>(threadIdx.x);
                 c < scale_row_bytes; c += static_cast<int64_t>(blockDim.x)) {
                s_out[c] = 0;
            }
        }
    }
}

}  // namespace jt_mla_cache
"""


_INSPECT_ERRORS = (AttributeError, RuntimeError, TypeError, ValueError)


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


def _is_contiguous_owned_cache(cache):
    if not cache._storage_is_contiguous():
        return False
    if cache._is_view():
        return False
    if not cache.is_finished and cache._producer_is_view():
        return False
    try:
        if int(cache._storage_offset()) != 0:
            return False
    except _INSPECT_ERRORS:
        return False
    if getattr(cache, "_base", None) is not None:
        return False
    return True


def _storage_token_identity(tensor):
    try:
        info = tensor._saved_storage_version()
        if len(info) >= 2:
            return int(info[1])
    except _INSPECT_ERRORS:
        pass
    return None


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
    # Any other unmaterialized producer (e.g. code, fused_sgd, fused_adamw,
    # write_back, indexed_storage_write, cuda_launch, tvm_ffi_launch, setitem,
    # layout-reusing unary/binary) may bind or alias an existing allocation.
    return True


def _var_identity_key(tensor):
    vid = getattr(tensor, "id", None)
    vptr = getattr(tensor, "var_ptr", None)
    if vid is not None or vptr is not None:
        return (int(vid) if vid is not None else -1, int(vptr) if vptr is not None else -1)
    return ("py", id(tensor))


def _physical_byte_span(tensor):
    """Return ``(span_or_none, unknown_span)`` covering all physical bytes touched by ``tensor``."""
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
    lo_delta = 0
    hi_delta = 0
    for dim, stride in zip(shape, strides):
        if dim > 1:
            delta = (dim - 1) * stride * dsize
            if delta < 0:
                lo_delta += delta
            else:
                hi_delta += delta
    return (ptr + lo_delta, ptr + hi_delta + dsize), False


def _collect_storage_info(tensor):
    """Collect storage tokens, native var ids, materialized byte spans, and pending-shared flag."""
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
                except _INSPECT_ERRORS:
                    is_view_prod = False
                    pending_shared = True
            if not is_view_prod and _is_pending_shared_storage(cur):
                pending_shared = True

        # Enqueue all native and compat view ancestors; keying seen by native
        # (Var.id, var_ptr) prevents temporary VarHolder address reuse from
        # truncating multi-hop reshape/slice/transpose chains.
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
    """Clone any input that may share storage with ``target`` so in-place CUDA writes never race."""
    t_tokens, t_keys, t_spans, t_pending_shared = _collect_storage_info(target)
    isolated = []
    for inp in inputs:
        if not inp._storage_is_contiguous():
            # Gathering a strided view into a new contiguous buffer isolates it from target.
            isolated.append(inp.contiguous())
            continue
        i_tokens, i_keys, i_spans, i_pending_shared = _collect_storage_info(inp)
        shares = (
            bool(i_keys & t_keys)
            or bool(i_tokens & t_tokens)
            or _spans_overlap(i_spans, t_spans)
            or (t_pending_shared and (bool(i_spans) or i_pending_shared))
            or (i_pending_shared and bool(t_spans))
        )
        isolated.append(inp.clone() if shares else inp)
    return isolated


@optional_kernel(
    "nn.mla_concat_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "float64", "int32", "int64"},
)
def _mla_concat_cuda(
    nope,
    pe,
    *,
    broadcast_pe=False,
    positions=None,
    cos_sin_cache=None,
    rotary_interleaved=True,
):
    has_rope = positions is not None and cos_sin_cache is not None
    if (positions is None) != (cos_sin_cache is None):
        return None
    tensors = (nope, pe, positions, cos_sin_cache) if has_rope else (nope, pe)
    if not _cuda_placement_ok(*tensors):
        return None
    if _output_requires_grad(*((nope, pe, cos_sin_cache) if has_rope else (nope, pe))):
        return None

    dtype = _jittor_dtype_name(nope.dtype)
    if dtype not in _FLOAT_DTYPES or _jittor_dtype_name(pe.dtype) != dtype:
        return None
    nope_shape = tuple(int(s) for s in nope.shape)
    pe_shape = tuple(int(s) for s in pe.shape)
    if len(nope_shape) != 3:
        return None
    tokens, heads, dim_nope = nope_shape
    if broadcast_pe:
        if len(pe_shape) != 2 or pe_shape[0] != tokens:
            return None
        dim_pe = pe_shape[1]
    else:
        if len(pe_shape) != 3 or pe_shape[0] != tokens or pe_shape[1] != heads:
            return None
        dim_pe = pe_shape[2]
    if tokens <= 0 or heads <= 0 or (dim_nope + dim_pe) <= 0:
        return None

    nope = _ensure_contiguous(nope)
    pe = _ensure_contiguous(pe)
    out_shape = (tokens, heads, dim_nope + dim_pe)

    if not has_rope:
        cuda_src = cached_source(
            r"""
            const int64_t tokens = static_cast<int64_t>(data["tokens"]);
            const int64_t heads = static_cast<int64_t>(data["heads"]);
            const int64_t dim_nope = static_cast<int64_t>(data["dim_nope"]);
            const int64_t dim_pe = static_cast<int64_t>(data["dim_pe"]);
            const int64_t total_rows = tokens * heads;
            const int threads = 256;
            int64_t blocks = total_rows;
            if (blocks > 65535) blocks = 65535;
            if (blocks > 0) {
                jt_mla_cache::mla_concat_copy_kernel<in0_type, in1_type, out0_type, %(bcast)s>
                    <<<static_cast<int>(blocks), threads>>>(
                        in0_p, in1_p, out0_p, tokens, heads, dim_nope, dim_pe);
            }
            CHECK(0 == cudaGetLastError());
            """,
            {"bcast": "true" if broadcast_pe else "false"},
        )
        return _stop_grad_outputs(
            jt.code(
                out_shape,
                nope.dtype,
                [nope, pe],
                cuda_header=_MLA_CACHE_HEADER,
                cuda_src=cuda_src,
                data={
                    "tokens": tokens,
                    "heads": heads,
                    "dim_nope": dim_nope,
                    "dim_pe": dim_pe,
                },
            )
        )

    if _jittor_dtype_name(positions.dtype) not in _INT_DTYPES:
        return None
    if _jittor_dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES:
        return None
    pos_shape = tuple(int(s) for s in positions.shape)
    cs_shape = tuple(int(s) for s in cos_sin_cache.shape)
    if len(pos_shape) != 1 or pos_shape[0] != tokens:
        return None
    if dim_pe <= 0 or (dim_pe % 2) != 0:
        return None
    if len(cs_shape) != 2 or cs_shape[0] <= 0 or cs_shape[1] != dim_pe:
        return None

    positions = _ensure_contiguous(positions)
    cos_sin_cache = _ensure_contiguous(cos_sin_cache)
    acc_t = "double" if dtype == "float64" else "float"

    cuda_src = cached_source(
        r"""
        const int64_t tokens = static_cast<int64_t>(data["tokens"]);
        const int64_t heads = static_cast<int64_t>(data["heads"]);
        const int64_t dim_nope = static_cast<int64_t>(data["dim_nope"]);
        const int64_t dim_pe = static_cast<int64_t>(data["dim_pe"]);
        const int64_t max_pos = static_cast<int64_t>(data["max_pos"]);
        const int64_t total_rows = tokens * heads;
        const int threads = 256;
        int64_t blocks = total_rows;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_mla_cache::mla_concat_rope_kernel<
                in0_type, in1_type, in2_type, in3_type, out0_type,
                %(acc_t)s, %(bcast)s, %(interleaved)s>
                <<<static_cast<int>(blocks), threads>>>(
                    in0_p, in1_p, in2_p, in3_p, out0_p,
                    tokens, heads, dim_nope, dim_pe, max_pos);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {
            "bcast": "true" if broadcast_pe else "false",
            "interleaved": "true" if rotary_interleaved else "false",
            "acc_t": acc_t,
        },
    )
    return _stop_grad_outputs(
        jt.code(
            out_shape,
            nope.dtype,
            [nope, pe, positions, cos_sin_cache],
            cuda_header=_MLA_CACHE_HEADER,
            cuda_src=cuda_src,
            data={
                "tokens": tokens,
                "heads": heads,
                "dim_nope": dim_nope,
                "dim_pe": dim_pe,
                "max_pos": cs_shape[0],
            },
        )
    )


@optional_kernel(
    "nn.mla_concat_and_cache_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "float64", "int32", "int64"},
)
def _mla_concat_and_cache_cuda(
    latent,
    key_pe,
    kv_cache,
    slot_mapping,
    *,
    positions=None,
    cos_sin_cache=None,
    rotary_interleaved=True,
):
    has_rope = positions is not None and cos_sin_cache is not None
    if (positions is None) != (cos_sin_cache is None):
        return None
    tensors = (
        (latent, key_pe, kv_cache, slot_mapping, positions, cos_sin_cache)
        if has_rope
        else (latent, key_pe, kv_cache, slot_mapping)
    )
    if not _cuda_placement_ok(*tensors):
        return None
    if not _is_contiguous_owned_cache(kv_cache):
        return None

    dtype = _jittor_dtype_name(latent.dtype)
    if (
        dtype not in _FLOAT_DTYPES
        or _jittor_dtype_name(key_pe.dtype) != dtype
        or _jittor_dtype_name(kv_cache.dtype) != dtype
    ):
        return None
    if _jittor_dtype_name(slot_mapping.dtype) not in _INT_DTYPES:
        return None

    l_shape = tuple(int(s) for s in latent.shape)
    p_shape = tuple(int(s) for s in key_pe.shape)
    c_shape = tuple(int(s) for s in kv_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(l_shape) != 2 or len(p_shape) != 2 or l_shape[0] != p_shape[0]:
        return None
    tokens, dim_latent = l_shape
    dim_pe = p_shape[1]
    width = dim_latent + dim_pe
    if len(c_shape) != 3 or c_shape[1] <= 0 or c_shape[2] != width:
        return None
    if len(s_shape) != 1 or s_shape[0] != tokens:
        return None
    num_blocks = c_shape[0]
    block_size = c_shape[1]
    if tokens <= 0 or num_blocks <= 0 or width <= 0:
        return kv_cache

    slot_capacity = num_blocks * block_size
    bucket_len = min(slot_capacity, 65536)
    bucket_buf = jt.zeros((bucket_len,), dtype="uint64").stop_grad()

    if not has_rope:
        latent, key_pe, slot_mapping = _isolate_overlapping_inputs(
            (latent, key_pe, slot_mapping), kv_cache
        )
        cuda_src = cached_source(
            r"""
            const int64_t tokens = static_cast<int64_t>(in0_shape0);
            const int64_t dim_latent = static_cast<int64_t>(in0_shape1);
            const int64_t dim_pe = static_cast<int64_t>(in1_shape1);
            const int64_t slot_capacity = static_cast<int64_t>(out0_shape0) * static_cast<int64_t>(out0_shape1);
            const int64_t bucket_len = static_cast<int64_t>(out1_shape0);
            auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
            const int threads = 256;
            if (tokens > 0 && slot_capacity > 0 && bucket_len > 0) {
                CHECK(cudaMemsetAsync(b_ptr, 0, static_cast<size_t>(bucket_len) * sizeof(unsigned long long)) == cudaSuccess);
                int64_t m_blocks = (tokens + threads - 1) / threads;
                if (m_blocks > 65535) m_blocks = 65535;
                jt_mla_cache::mark_slot_winners_kernel<<<static_cast<int>(m_blocks), threads>>>(
                    in2_p, b_ptr, tokens, slot_capacity, bucket_len);
                CHECK(0 == cudaGetLastError());
                int64_t blocks = tokens;
                if (blocks > 65535) blocks = 65535;
                jt_mla_cache::mla_concat_cache_copy_kernel<<<static_cast<int>(blocks), threads>>>(
                    in0_p, in1_p, in2_p, b_ptr, out0_p,
                    tokens, dim_latent, dim_pe, slot_capacity, bucket_len);
            }
            CHECK(0 == cudaGetLastError());
            """,
            {},
        )
        cache_trainable = bool(kv_cache.requires_grad)
        jt.code(
            [latent, key_pe, slot_mapping],
            [kv_cache, bucket_buf],
            cuda_header=_MLA_CACHE_HEADER,
            cuda_src=cuda_src,
            data={"_order_prepared_storage_writes": 1},
        )
        if cache_trainable and not kv_cache.requires_grad:
            kv_cache.start_grad()
        return kv_cache

    if _jittor_dtype_name(positions.dtype) not in _INT_DTYPES:
        return None
    if _jittor_dtype_name(cos_sin_cache.dtype) not in _FLOAT_DTYPES:
        return None
    pos_shape = tuple(int(s) for s in positions.shape)
    cs_shape = tuple(int(s) for s in cos_sin_cache.shape)
    if len(pos_shape) != 1 or pos_shape[0] != tokens:
        return None
    if dim_pe <= 0 or (dim_pe % 2) != 0:
        return None
    if len(cs_shape) != 2 or cs_shape[0] <= 0 or cs_shape[1] != dim_pe:
        return None

    latent, key_pe, slot_mapping, positions, cos_sin_cache = _isolate_overlapping_inputs(
        (latent, key_pe, slot_mapping, positions, cos_sin_cache), kv_cache
    )
    acc_t = "double" if dtype == "float64" else "float"

    cuda_src = cached_source(
        r"""
        const int64_t tokens = static_cast<int64_t>(in0_shape0);
        const int64_t dim_latent = static_cast<int64_t>(in0_shape1);
        const int64_t dim_pe = static_cast<int64_t>(in1_shape1);
        const int64_t max_pos = static_cast<int64_t>(in4_shape0);
        const int64_t slot_capacity = static_cast<int64_t>(out0_shape0) * static_cast<int64_t>(out0_shape1);
        const int64_t bucket_len = static_cast<int64_t>(out1_shape0);
        auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
        const int threads = 256;
        if (tokens > 0 && slot_capacity > 0 && bucket_len > 0) {
            CHECK(cudaMemsetAsync(b_ptr, 0, static_cast<size_t>(bucket_len) * sizeof(unsigned long long)) == cudaSuccess);
            int64_t m_blocks = (tokens + threads - 1) / threads;
            if (m_blocks > 65535) m_blocks = 65535;
            jt_mla_cache::mark_slot_winners_kernel<<<static_cast<int>(m_blocks), threads>>>(
                in2_p, b_ptr, tokens, slot_capacity, bucket_len);
            CHECK(0 == cudaGetLastError());
            int64_t blocks = tokens;
            if (blocks > 65535) blocks = 65535;
            jt_mla_cache::mla_concat_cache_rope_kernel<
                in0_type, in1_type, in2_type, in3_type, in4_type, out0_type,
                %(acc_t)s, %(interleaved)s>
                <<<static_cast<int>(blocks), threads>>>(
                    in0_p, in1_p, in2_p, in3_p, in4_p, b_ptr, out0_p,
                    tokens, dim_latent, dim_pe, max_pos, slot_capacity, bucket_len);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {"interleaved": "true" if rotary_interleaved else "false", "acc_t": acc_t},
    )
    cache_trainable = bool(kv_cache.requires_grad)
    jt.code(
        [latent, key_pe, slot_mapping, positions, cos_sin_cache],
        [kv_cache, bucket_buf],
        cuda_header=_MLA_CACHE_HEADER,
        cuda_src=cuda_src,
        data={"_order_prepared_storage_writes": 1},
    )
    if cache_trainable and not kv_cache.requires_grad:
        kv_cache.start_grad()
    return kv_cache


@optional_kernel(
    "nn.paged_cache_gather_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={
        "uint8", "int8", "int16", "uint16", "int32", "uint32",
        "int64", "uint64", "float16", "bfloat16", "float32", "float64",
    },
)
def _paged_cache_gather_cuda(
    src_cache,
    block_table,
    cu_seqlens,
    *,
    num_tokens,
    seq_starts=None,
):
    has_starts = seq_starts is not None
    tensors = (
        (src_cache, block_table, cu_seqlens, seq_starts)
        if has_starts
        else (src_cache, block_table, cu_seqlens)
    )
    if not _cuda_placement_ok(*tensors):
        return None
    dtype = _jittor_dtype_name(src_cache.dtype)
    if dtype not in _GATHER_DTYPES:
        return None
    if _jittor_dtype_name(block_table.dtype) not in _INT_DTYPES:
        return None
    if _jittor_dtype_name(cu_seqlens.dtype) not in _INT_DTYPES:
        return None
    if has_starts and _jittor_dtype_name(seq_starts.dtype) not in _INT_DTYPES:
        return None

    c_shape = tuple(int(s) for s in src_cache.shape)
    t_shape = tuple(int(s) for s in block_table.shape)
    cu_shape = tuple(int(s) for s in cu_seqlens.shape)
    if len(c_shape) != 3 or len(t_shape) != 2 or len(cu_shape) != 1:
        return None
    num_blocks, block_size, width = c_shape
    num_reqs, max_blocks = t_shape
    if (
        num_tokens <= 0
        or num_blocks <= 0
        or block_size <= 0
        or width <= 0
        or num_reqs <= 0
        or max_blocks <= 0
        or cu_shape[0] != num_reqs + 1
    ):
        return None
    if has_starts:
        st_shape = tuple(int(s) for s in seq_starts.shape)
        if len(st_shape) != 1 or st_shape[0] != num_reqs:
            return None

    src_cache = _ensure_contiguous(src_cache)
    block_table = _ensure_contiguous(block_table)
    cu_seqlens = _ensure_contiguous(cu_seqlens)
    if has_starts:
        seq_starts = _ensure_contiguous(seq_starts)

    inputs = (
        [src_cache, block_table, cu_seqlens, seq_starts]
        if has_starts
        else [src_cache, block_table, cu_seqlens]
    )
    st_t = "in3_type" if has_starts else "int32_t"
    st_p = "in3_p" if has_starts else "static_cast<const int32_t*>(nullptr)"

    cuda_src = cached_source(
        r"""
        const int64_t num_tokens = static_cast<int64_t>(out0_shape0);
        const int64_t width = static_cast<int64_t>(out0_shape1);
        const int64_t num_blocks = static_cast<int64_t>(in0_shape0);
        const int64_t block_size = static_cast<int64_t>(in0_shape1);
        const int64_t num_reqs = static_cast<int64_t>(in1_shape0);
        const int64_t max_blocks = static_cast<int64_t>(in1_shape1);
        const int threads = 256;
        int64_t blocks = num_tokens;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_mla_cache::paged_cache_gather_kernel<
                in0_type, in1_type, in2_type, %(st_t)s, out0_type, %(has_starts)s>
                <<<static_cast<int>(blocks), threads>>>(
                    in0_p, in1_p, in2_p, %(st_p)s, out0_p,
                    num_tokens, num_reqs, max_blocks, num_blocks, block_size, width);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {"st_t": st_t, "st_p": st_p, "has_starts": "true" if has_starts else "false"},
    )
    return _stop_grad_outputs(
        jt.code(
            (num_tokens, width),
            src_cache.dtype,
            inputs,
            cuda_header=_MLA_CACHE_HEADER,
            cuda_src=cuda_src,
        )
    )


@optional_kernel(
    "nn.quantize_and_cache_mla_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "uint8", "int32", "int64"},
)
def _quantize_and_cache_mla_cuda(
    latent,
    key_pe,
    kv_cache,
    slot_mapping,
    *,
    quant_block_size=128,
):
    if not _cuda_placement_ok(latent, key_pe, kv_cache, slot_mapping):
        return None
    if not _is_contiguous_owned_cache(kv_cache):
        return None
    dtype = _jittor_dtype_name(latent.dtype)
    if (
        dtype not in _QUANT_FLOAT_DTYPES
        or _jittor_dtype_name(key_pe.dtype) != dtype
        or _jittor_dtype_name(kv_cache.dtype) != "uint8"
        or _jittor_dtype_name(slot_mapping.dtype) not in _INT_DTYPES
    ):
        return None

    l_shape = tuple(int(s) for s in latent.shape)
    p_shape = tuple(int(s) for s in key_pe.shape)
    c_shape = tuple(int(s) for s in kv_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(l_shape) != 2 or len(p_shape) != 2 or l_shape[0] != p_shape[0]:
        return None
    tokens, dim_latent = l_shape
    dim_pe = p_shape[1]
    if quant_block_size <= 0 or dim_latent <= 0 or (dim_latent % quant_block_size) != 0:
        return None
    num_groups = dim_latent // quant_block_size
    elem_bytes = _ELEM_BYTES[dtype]
    pe_bytes = dim_pe * elem_bytes
    row_bytes = dim_latent + num_groups * 4 + pe_bytes
    if len(c_shape) != 3 or c_shape[1] <= 0 or c_shape[2] != row_bytes:
        return None
    if len(s_shape) != 1 or s_shape[0] != tokens:
        return None
    num_blocks = c_shape[0]
    block_size = c_shape[1]
    if tokens <= 0 or num_blocks <= 0:
        return kv_cache

    latent, key_pe, slot_mapping = _isolate_overlapping_inputs(
        (latent, key_pe, slot_mapping), kv_cache
    )
    slot_capacity = num_blocks * block_size
    bucket_len = min(slot_capacity, 65536)
    bucket_buf = jt.zeros((bucket_len,), dtype="uint64").stop_grad()

    cuda_src = cached_source(
        r"""
        const int64_t tokens = static_cast<int64_t>(in0_shape0);
        const int64_t dim_latent = static_cast<int64_t>(in0_shape1);
        const int64_t dim_pe = static_cast<int64_t>(in1_shape1);
        const int64_t group_size = static_cast<int64_t>(data["group_size"]);
        const int64_t num_groups = dim_latent / group_size;
        const int64_t pe_bytes = dim_pe * static_cast<int64_t>(sizeof(in1_type));
        const int64_t row_bytes = static_cast<int64_t>(out0_shape2);
        const int64_t slot_capacity = static_cast<int64_t>(out0_shape0) * static_cast<int64_t>(out0_shape1);
        const int64_t bucket_len = static_cast<int64_t>(out1_shape0);
        auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
        const int threads = 256;
        if (tokens > 0 && slot_capacity > 0 && bucket_len > 0) {
            CHECK(cudaMemsetAsync(b_ptr, 0, static_cast<size_t>(bucket_len) * sizeof(unsigned long long)) == cudaSuccess);
            int64_t m_blocks = (tokens + threads - 1) / threads;
            if (m_blocks > 65535) m_blocks = 65535;
            jt_mla_cache::mark_slot_winners_kernel<<<static_cast<int>(m_blocks), threads>>>(
                in2_p, b_ptr, tokens, slot_capacity, bucket_len);
            CHECK(0 == cudaGetLastError());
            int64_t blocks = tokens * num_groups;
            if (blocks > 65535) blocks = 65535;
            if (blocks > 0) {
                jt_mla_cache::quantize_and_cache_mla_kernel<<<static_cast<int>(blocks), threads>>>(
                    in0_p, in1_p, in2_p, b_ptr, out0_p,
                    tokens, dim_latent, num_groups, group_size,
                    dim_pe, pe_bytes, row_bytes, slot_capacity, bucket_len);
            }
        }
        CHECK(0 == cudaGetLastError());
        """,
        {},
    )
    jt.code(
        [latent, key_pe, slot_mapping],
        [kv_cache, bucket_buf],
        cuda_header=_MLA_CACHE_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "group_size": quant_block_size,
        },
    )
    return kv_cache


@optional_kernel(
    "nn.quantize_and_cache_indexer_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"float16", "bfloat16", "float32", "uint8", "int32", "int64"},
)
def _quantize_and_cache_indexer_cuda(
    keys,
    kv_cache,
    slot_mapping,
    *,
    quant_block_size=128,
    scale_mode="ue8m0",
):
    if not _cuda_placement_ok(keys, kv_cache, slot_mapping):
        return None
    if not _is_contiguous_owned_cache(kv_cache):
        return None
    if scale_mode not in ("ue8m0", "fp32"):
        return None
    dtype = _jittor_dtype_name(keys.dtype)
    if (
        dtype not in _QUANT_FLOAT_DTYPES
        or _jittor_dtype_name(kv_cache.dtype) != "uint8"
        or _jittor_dtype_name(slot_mapping.dtype) not in _INT_DTYPES
    ):
        return None

    k_shape = tuple(int(s) for s in keys.shape)
    c_shape = tuple(int(s) for s in kv_cache.shape)
    s_shape = tuple(int(s) for s in slot_mapping.shape)
    if len(k_shape) != 2:
        return None
    tokens, dim = k_shape
    if quant_block_size <= 0 or dim <= 0 or (dim % quant_block_size) != 0:
        return None
    num_groups = dim // quant_block_size
    scale_row_bytes = num_groups * 4
    row_bytes = dim + scale_row_bytes
    if len(c_shape) != 3 or c_shape[1] <= 0 or c_shape[2] != row_bytes:
        return None
    if len(s_shape) != 1 or s_shape[0] != tokens:
        return None
    num_blocks = c_shape[0]
    block_size = c_shape[1]
    if tokens <= 0 or num_blocks <= 0:
        return kv_cache

    keys, slot_mapping = _isolate_overlapping_inputs((keys, slot_mapping), kv_cache)
    slot_capacity = num_blocks * block_size
    bucket_len = min(slot_capacity, 65536)
    bucket_buf = jt.zeros((bucket_len,), dtype="uint64").stop_grad()

    cuda_src = cached_source(
        r"""
        const int64_t tokens = static_cast<int64_t>(in0_shape0);
        const int64_t dim = static_cast<int64_t>(in0_shape1);
        const int64_t group_size = static_cast<int64_t>(data["group_size"]);
        const int64_t num_groups = dim / group_size;
        const int64_t block_size = static_cast<int64_t>(out0_shape1);
        const int64_t row_bytes = static_cast<int64_t>(out0_shape2);
        const int64_t slot_capacity = static_cast<int64_t>(out0_shape0) * block_size;
        const int64_t bucket_len = static_cast<int64_t>(out1_shape0);
        auto* b_ptr = reinterpret_cast<unsigned long long*>(out1_p);
        const int threads = 256;
        if (tokens > 0 && slot_capacity > 0 && bucket_len > 0) {
            CHECK(cudaMemsetAsync(b_ptr, 0, static_cast<size_t>(bucket_len) * sizeof(unsigned long long)) == cudaSuccess);
            int64_t m_blocks = (tokens + threads - 1) / threads;
            if (m_blocks > 65535) m_blocks = 65535;
            jt_mla_cache::mark_slot_winners_kernel<<<static_cast<int>(m_blocks), threads>>>(
                in1_p, b_ptr, tokens, slot_capacity, bucket_len);
            CHECK(0 == cudaGetLastError());
            int64_t blocks = tokens * num_groups;
            if (blocks > 65535) blocks = 65535;
            if (blocks > 0) {
                jt_mla_cache::quantize_and_cache_indexer_kernel<
                    in0_type, in1_type, out0_type, %(use_ue8m0)s>
                    <<<static_cast<int>(blocks), threads>>>(
                        in0_p, in1_p, b_ptr, out0_p,
                        tokens, dim, num_groups, group_size,
                        block_size, row_bytes, slot_capacity, bucket_len);
            }
        }
        CHECK(0 == cudaGetLastError());
        """,
        {"use_ue8m0": "true" if scale_mode == "ue8m0" else "false"},
    )
    jt.code(
        [keys, slot_mapping],
        [kv_cache, bucket_buf],
        cuda_header=_MLA_CACHE_HEADER,
        cuda_src=cuda_src,
        data={
            "_order_prepared_storage_writes": 1,
            "group_size": quant_block_size,
        },
    )
    return kv_cache


@optional_kernel(
    "nn.paged_indexer_gather_cuda",
    ("cuda", "rocm_legacy", "corex_legacy"),
    dtypes={"uint8", "int32", "int64"},
)
def _paged_indexer_gather_cuda(
    kv_cache,
    block_table,
    cu_seqlens,
    *,
    num_tokens,
    quant_block_size=128,
):
    if not _cuda_placement_ok(kv_cache, block_table, cu_seqlens):
        return None
    if _jittor_dtype_name(kv_cache.dtype) != "uint8":
        return None
    if _jittor_dtype_name(block_table.dtype) not in _INT_DTYPES:
        return None
    if _jittor_dtype_name(cu_seqlens.dtype) not in _INT_DTYPES:
        return None

    c_shape = tuple(int(s) for s in kv_cache.shape)
    t_shape = tuple(int(s) for s in block_table.shape)
    cu_shape = tuple(int(s) for s in cu_seqlens.shape)
    group_unit = quant_block_size + 4
    if (
        len(c_shape) != 3
        or len(t_shape) != 2
        or len(cu_shape) != 1
        or quant_block_size <= 0
        or c_shape[1] <= 0
        or c_shape[2] <= 0
        or (c_shape[2] % group_unit) != 0
    ):
        return None
    num_blocks, block_size, row_bytes = c_shape
    num_reqs, max_blocks = t_shape
    if (
        num_tokens <= 0
        or num_blocks <= 0
        or num_reqs <= 0
        or max_blocks <= 0
        or cu_shape[0] != num_reqs + 1
    ):
        return None

    num_groups = row_bytes // group_unit
    dim = num_groups * quant_block_size
    scale_row_bytes = num_groups * 4

    kv_cache = _ensure_contiguous(kv_cache)
    block_table = _ensure_contiguous(block_table)
    cu_seqlens = _ensure_contiguous(cu_seqlens)

    cuda_src = cached_source(
        r"""
        const int64_t num_tokens = static_cast<int64_t>(out0_shape0);
        const int64_t dim = static_cast<int64_t>(out0_shape1);
        const int64_t scale_row_bytes = static_cast<int64_t>(out1_shape1);
        const int64_t num_blocks = static_cast<int64_t>(in0_shape0);
        const int64_t block_size = static_cast<int64_t>(in0_shape1);
        const int64_t row_bytes = static_cast<int64_t>(in0_shape2);
        const int64_t num_reqs = static_cast<int64_t>(in1_shape0);
        const int64_t max_blocks = static_cast<int64_t>(in1_shape1);
        const int threads = 256;
        int64_t blocks = num_tokens;
        if (blocks > 65535) blocks = 65535;
        if (blocks > 0) {
            jt_mla_cache::paged_indexer_gather_kernel<<<static_cast<int>(blocks), threads>>>(
                in0_p, in1_p, in2_p, out0_p, out1_p,
                num_tokens, num_reqs, max_blocks, num_blocks,
                block_size, dim, scale_row_bytes, row_bytes);
        }
        CHECK(0 == cudaGetLastError());
        """,
        {},
    )
    dst_keys, dst_scales = jt.code(
        [(num_tokens, dim), (num_tokens, scale_row_bytes)],
        ["uint8", "uint8"],
        [kv_cache, block_table, cu_seqlens],
        cuda_header=_MLA_CACHE_HEADER,
        cuda_src=cuda_src,
    )
    return _stop_grad_outputs(dst_keys), _stop_grad_outputs(dst_scales)
