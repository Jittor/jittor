// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 11
#include <cuda_bf16.h>
#endif
#include <math.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "core/common.h"
#include "helper_cuda.h"
#include "ops/composite/index_bounds.h"
#include "runtime/cuda_fast_ops.h"
#include "runtime/device.h"
#include "stream_compat.h"

namespace jittor {
namespace fast_ops_detail {

// Keep the diagnostic path out of register-sensitive loss kernels. A class
// target is strict even when a negative value would be a valid Python index.
static __device__ __noinline__ void trap_class_index(
        int64_t target, int64_t classes, IndexFault* fault) {
    trap_index_fault(target, classes, 1, fault);
}

// Active compute stream for precompiled fast_ops kernels: honors the thread's
// current torch.cuda.Stream on `dev_id` (or current device) with a single TLS
// check on the default-stream hot path.
static inline cudaStream_t fast_ops_stream(int dev_id = -1) {
    if (!backend_compute_stream_has_active_user_stream()) {
        return cudaStreamPerThread;
    }
    int d = (dev_id >= 0) ? dev_id : current_device();
    return cuda_compute_stream(d >= 0 ? d : 0);
}

static inline int grid_blocks(int64_t work, int threads = 256) {
    int64_t b = (work + threads - 1) / threads;
    if (b < 1) b = 1;
    if (b > 65535) b = 65535;
    return static_cast<int>(b);
}

__host__ __device__ static inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

static inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 11
    __nv_bfloat16 bv = __float2bfloat16_rn(x);
    return *reinterpret_cast<const uint16_t*>(&bv);
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
#endif
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t b) {
    __half h = *reinterpret_cast<const __half*>(&b);
    return __half2float(h);
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float x) {
    __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

template <bool IS_BF16>
__device__ __forceinline__ void unpack_pair_16f(uint32_t packed, float& f0, float& f1) {
    if constexpr (IS_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 11
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&packed);
        float2 fl = __bfloat1622float2(b2);
        f0 = fl.x;
        f1 = fl.y;
#else
        f0 = bf16_bits_to_f32(static_cast<uint16_t>(packed & 0xffffU));
        f1 = bf16_bits_to_f32(static_cast<uint16_t>(packed >> 16));
#endif
    } else {
        __half2 h2 = *reinterpret_cast<const __half2*>(&packed);
        float2 fl = __half22float2(h2);
        f0 = fl.x;
        f1 = fl.y;
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t pack_pair_16f(float f0, float f1) {
    if constexpr (IS_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 11
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f0, f1));
        return *reinterpret_cast<const uint32_t*>(&b2);
#else
        uint16_t b0 = f32_to_bf16_bits(f0);
        uint16_t b1 = f32_to_bf16_bits(f1);
        return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
#endif
    } else {
        __half2 h2 = __float22half2_rn(make_float2(f0, f1));
        return *reinterpret_cast<const uint32_t*>(&h2);
    }
}

template <int DTYPE>
__device__ __forceinline__ float load_elem_f32(const void* p, int64_t i) {
    if constexpr (DTYPE == 0) {
        return static_cast<const float*>(p)[i];
    } else if constexpr (DTYPE == 1) {
        return fp16_bits_to_f32(static_cast<const uint16_t*>(p)[i]);
    } else {
        return bf16_bits_to_f32(static_cast<const uint16_t*>(p)[i]);
    }
}

template <int DTYPE>
__device__ __forceinline__ void store_elem_f32(void* p, int64_t i, float v) {
    if constexpr (DTYPE == 0) {
        static_cast<float*>(p)[i] = v;
    } else if constexpr (DTYPE == 1) {
        static_cast<uint16_t*>(p)[i] = f32_to_fp16_bits(v);
    } else {
        static_cast<uint16_t*>(p)[i] = f32_to_bf16_bits(v);
    }
}

__device__ __forceinline__ float warp_allsum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_allsum_f64(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int64_t warp_allsum_i64(int64_t v) {
    long long lv = static_cast<long long>(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lv += __shfl_xor_sync(0xffffffffu, lv, o);
    }
    return static_cast<int64_t>(lv);
}

__device__ __forceinline__ float warp_allmax_nan_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, o);
        v = (isnan(v) || isnan(other)) ? CUDART_NAN_F : (other > v ? other : v);
    }
    return v;
}

__device__ __forceinline__ float warp_allmin_nan_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, o);
        v = (isnan(v) || isnan(other)) ? CUDART_NAN_F : (other < v ? other : v);
    }
    return v;
}

// Associative, order-sensitive PyTorch cummax/cummin combine (a precedes b):
// takes b iff b is NaN, or a is non-NaN and (bv <= av for cummin, bv >= av for cummax).
// Latest tie, latest NaN, and the winning operand's signed-zero signbit match PyTorch.
// Ordering invariant: non-commutative (earlier segment must stay on the left, later on
// the right). Inactive suffix lanes in warp/subwarp scans use extremal sentinels that
// are safe only because inactive lanes form a strict suffix and never feed active lanes
// or subsequent tiles. Operands are passed by value so callers may alias inputs/outputs.
template <int IS_MIN, typename IdxT>
__device__ __forceinline__ void cumminmax_combine(
    float av, IdxT ai, float bv, IdxT bi, float& ov, IdxT& oi
) {
    const bool take_b = isnan(bv) || (!isnan(av) && (IS_MIN ? (bv <= av) : (bv >= av)));
    ov = take_b ? bv : av;
    oi = take_b ? bi : ai;
}

struct FastDivmod {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

// Precompute Granlund-Montgomery unsigned 32-bit division-by-constant state.
// Supported divisor range: 1 <= d <= 0x7fffffffu (INT32_MAX) for non-power-of-two
// divisors (and power-of-two divisors up to 0x80000000u). Keeping non-power-of-two
// divisors <= 0x7fffffffu guarantees s <= 31 so (1ull << (32 + s)) never shifts by 64.
static inline FastDivmod make_fast_divmod(uint32_t d) {
    CHECK(d >= 1u) << "make_fast_divmod requires d >= 1";
    if (d == 1u) return FastDivmod{1u, 0u, 0u};
    if ((d & (d - 1u)) == 0u) {
        uint32_t s = 0;
        uint32_t t = d;
        while (t > 1u) { t >>= 1; ++s; }
        return FastDivmod{d, 0u, s};
    }
    CHECK(d <= 0x7fffffffu)
        << "make_fast_divmod requires non-power-of-two d <= 0x7fffffffu, got " << d;
    uint32_t s = 0;
    uint64_t p = 1ull;
    while (p < d) { p <<= 1; ++s; }
    uint64_t m = ((1ull << (32 + s)) + d - 1ull) / d;
    return FastDivmod{d, static_cast<uint32_t>(m - (1ull << 32)), s};
}

__device__ __forceinline__ uint32_t fast_divmod_u32(
    uint32_t n, const FastDivmod& dm, uint32_t& rem
) {
    if (dm.d <= 1u) { rem = 0u; return n; }
    uint32_t q;
    if (dm.mul == 0u) {
        q = n >> dm.shift;
    } else {
        uint32_t t = __umulhi(n, dm.mul);
        q = (t + ((n - t) >> 1)) >> (dm.shift - 1u);
    }
    rem = n - q * dm.d;
    return q;
}

struct FastStridedDesc {
    int ndim;
    int use_u32;
    FastDivmod dm[kFastOpMaxDims];
    int64_t shape[kFastOpMaxDims];
    int64_t stride[kFastOpMaxDims];
};

static inline FastStridedDesc make_strided_desc(
    const FastStridedLayout& layout, int64_t total_elems
) {
    FastStridedDesc desc{};
    desc.ndim = layout.ndim;
    bool u32_ok = (total_elems >= 0 && total_elems <= 0xffffffffLL);
    for (int i = 0; i < layout.ndim; ++i) {
        desc.shape[i] = layout.shape[i];
        desc.stride[i] = layout.stride[i];
        if (layout.shape[i] <= 0 || layout.shape[i] > 0x7fffffffLL) u32_ok = false;
    }
    desc.use_u32 = u32_ok ? 1 : 0;
    if (u32_ok) {
        for (int i = 0; i < layout.ndim; ++i) {
            desc.dm[i] = make_fast_divmod(static_cast<uint32_t>(layout.shape[i]));
        }
    }
    return desc;
}

__device__ __forceinline__ int64_t strided_offset(
    int64_t linear_idx, const FastStridedDesc& desc
) {
    if (desc.ndim <= 0) return 0;
    if (desc.ndim == 1) return linear_idx * desc.stride[0];
    if (desc.use_u32) {
        uint32_t rem = static_cast<uint32_t>(linear_idx);
        int64_t off = 0;
        for (int d = desc.ndim - 1; d > 0; --d) {
            uint32_t c;
            rem = fast_divmod_u32(rem, desc.dm[d], c);
            off += static_cast<int64_t>(c) * desc.stride[d];
        }
        off += static_cast<int64_t>(rem) * desc.stride[0];
        return off;
    }
    int64_t rem = linear_idx;
    int64_t off = 0;
    for (int d = desc.ndim - 1; d > 0; --d) {
        int64_t s = desc.shape[d];
        int64_t c = rem % s;
        rem /= s;
        off += c * desc.stride[d];
    }
    off += rem * desc.stride[0];
    return off;
}

struct FastOpsScratch {
    void* buf = nullptr;
    size_t cap = 0;
    int* d_count = nullptr;
    int* h_count = nullptr;
    unsigned long long* d_range = nullptr;
    unsigned long long* h_range = nullptr;
    cudaEvent_t done_event = nullptr;
    // Unified monotonic stream token from `cuda_active_compute_stream_tag()`:
    // odd >= 3 for per-thread PTDS, even `gen << 1` for owned user streams,
    // `~uint64_t(0)` (`kStreamMulti`) for non-owning external streams (which
    // never skip `cudaStreamWaitEvent`, even across recycled raw handles).
    uint64_t last_stream_tag = 0;
    bool has_pending = false;
    bool needs_device_sync = false;
    bool current_borrow_capturing = false;

    void* ensure_buf(size_t bytes);
    bool ensure_counts();
    void wait_for_previous(int dev_id, cudaStream_t cur_stream);
    void record_done(int dev_id, cudaStream_t cur_stream);
};

enum class CallerDeviceQuery { Bound, Unbound, Unknown };
void ensure_cuda_driver_api_loaded() noexcept;
CallerDeviceQuery query_bound_cuda_device_no_bind(int& out_dev) noexcept;
bool is_primary_ctx_confirmed_inactive_or_terminal(int dev) noexcept;

std::mutex& scratch_mutex(int dev_id);
FastOpsScratch& device_scratch(int dev_id);

// Orders shared per-device scratch across independent CUDA streams (including
// PTDS <-> user streams) using a lightweight non-blocking event handoff.
// Must be constructed AFTER acquiring `scratch_mutex(dev_id)` so `record_done()`
// executes before the mutex unlocks.
struct ScratchStreamGuard {
    int dev_id;
    cudaStream_t stream;
    ScratchStreamGuard(int dev, cudaStream_t s) : dev_id(dev), stream(s) {
        device_scratch(dev_id).wait_for_previous(dev_id, stream);
    }
    ~ScratchStreamGuard() {
        device_scratch(dev_id).record_done(dev_id, stream);
    }
    ScratchStreamGuard(const ScratchStreamGuard&) = delete;
    ScratchStreamGuard& operator=(const ScratchStreamGuard&) = delete;
};

std::mutex& lib_path_mutex();
const std::string& registered_lib_path(int kind);
void* try_open_shared_lib(const std::string& custom, const char* const* names, int count);

} // namespace fast_ops_detail
} // namespace jittor
