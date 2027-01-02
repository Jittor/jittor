// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA multi-dtype reduction, scan, cumminmax, norm,
// normalize, cosine_similarity, and count_nonzero kernels.
#include "common.cuh"
#include "ops/composite/adamw_lerp.h"
#include <type_traits>

namespace jittor {
using namespace fast_ops_detail;
namespace {

// ---- Last-dimension normalize and 16-bit var / std ----
// A contiguous vector per lane changes the FP32 summation order. Stage the
// packs in shared memory so lane t still accumulates t, t+Threads, etc.
// Normalize keeps the original packs for stores; variance caches the striped
// FP32 values for its second (centered) reduction.
template <int DTYPE>
struct RowPack {
    using Bits = typename std::conditional<DTYPE == 0, float4, uint4>::type;
    static constexpr int size = DTYPE == 0 ? 4 : 8;

    __device__ static __forceinline__ Bits scale(Bits v, float inv) {
        if constexpr (DTYPE == 0) {
            return make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        } else {
            return make_uint4(scale_pair(v.x, inv), scale_pair(v.y, inv),
                              scale_pair(v.z, inv), scale_pair(v.w, inv));
        }
    }

    __device__ static __forceinline__ uint32_t scale_pair(uint32_t pair, float inv) {
        float x, y;
        unpack_pair_16f<DTYPE == 2>(pair, x, y);
        return pack_pair_16f<DTYPE == 2>(x * inv, y * inv);
    }
};

template <int Threads>
__device__ __forceinline__ void row_sync() {
    if constexpr (Threads == 32) __syncwarp();
    else __syncthreads();
}

template <int Threads>
__device__ __forceinline__ float row_sum(float x, float* partials) {
    x = warp_allsum_f32(x);
    if constexpr (Threads == 256) {
        const int lane = threadIdx.x & 31;
        if (lane == 0) partials[threadIdx.x >> 5] = x;
        __syncthreads();
        // Broadcast the same reduction to every warp without another barrier.
        x = partials[lane & 7];
        #pragma unroll
        for (int d = 4; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    }
    return x;
}

template <int Threads, int Items>
__host__ __device__ constexpr int row_groups() {
    // Limit register and shared-memory use for the longer warp rows.
    return Threads == 32 ? (Items <= 8 ? 8 : 4) : 1;
}

// Cached kernels cover the whole row in one tile. Streaming kernels reuse
// a bounded tile and issue a second set of loads for arbitrarily wide rows.
template <int DTYPE, bool Var, int Threads, int Items, bool Vector, bool Cached, bool Full = false>
__global__ void k_row_reduce(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t rows, int64_t width, float param, int take_sqrt
) {
    using Pack = RowPack<DTYPE>;
    using Bits = typename Pack::Bits;
    constexpr int tile = Threads * Items;
    constexpr int packs = Vector ? Items / Pack::size : 1;
    constexpr int groups = row_groups<Threads, Items>();
    static_assert(!Vector || Items % Pack::size == 0);
    static_assert(!Full || Vector);
    static_assert(!Var || Cached);
    __shared__ Bits staging[Vector ? groups * Threads * packs : 1];
    __shared__ float partials[2][8];
    const int t = threadIdx.x % Threads;
    const int group = threadIdx.x / Threads;
    Bits* stage = staging + (Vector ? group * Threads * packs : 0);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * groups;
    for (int64_t row = blockIdx.x * groups + group; row < rows; row += stride) {
        const int64_t base = row * width;
        Bits raw[Cached && Vector && !Var ? packs : 1];
        float values[Items];
        // Stream complete tiles one ahead. Fetch the first tile
        // of the second pass while reducing the last tile of the first.
        constexpr bool prefetch = Full && !Cached;
        Bits ahead[packs];
        if constexpr (prefetch) {
            #pragma unroll
            for (int i = 0; i < packs; ++i)
                ahead[i] = static_cast<const Bits*>(xp)[base / Pack::size + t + i * Threads];
        }
        float mean = 0.0f, inv = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            float sum = 0.0f;
            for (int64_t start = 0; start < width; start += tile) {
                const int64_t left = width - start;
                const int64_t offset = base + start;
                if constexpr (Vector) {
                    #pragma unroll
                    for (int i = 0; i < packs; ++i) {
                        const int p = t + i * Threads;
                        Bits v{};
                        if (pass == 0 || !Cached) {
                            if constexpr (prefetch) {
                                v = ahead[i];
                                if (left > tile || pass == 0) {
                                    const int64_t next = left > tile ? offset + tile : base;
                                    ahead[i] = static_cast<const Bits*>(xp)[next / Pack::size + p];
                                }
                            } else if (Full || p * Pack::size < left) {
                                v = static_cast<const Bits*>(xp)[offset / Pack::size + p];
                            }
                            if constexpr (Cached && !Var) raw[i] = v;
                            if (pass == 0) stage[p] = v;
                        }
                        if (!Var && pass == 1 && (Full || p * Pack::size < left)) {
                            if constexpr (Cached) v = raw[i];
                            static_cast<Bits*>(out)[offset / Pack::size + p] = Pack::scale(v, inv);
                        }
                    }
                    if (pass == 0) row_sync<Threads>();
                }
                if (pass == 0 || Var || !Vector) {
                    #pragma unroll
                    for (int i = 0; i < Items; ++i) {
                        const int c = t + i * Threads;
                        if (Full || c < left) {
                            float v;
                            if (Cached && pass == 1) {
                                v = values[i];
                            } else {
                                if constexpr (Vector) v = load_elem_f32<DTYPE>(stage, c);
                                else v = load_elem_f32<DTYPE>(xp, offset + c);
                                if constexpr (Cached && (Var || !Vector)) values[i] = v;
                            }
                            if (pass == 0) sum += Var ? v : v * v;
                            else if (Var) {
                                const float d = v - mean;
                                sum += d * d;
                            } else {
                                store_elem_f32<DTYPE>(out, offset + c, v * inv);
                            }
                        }
                    }
                }
                if constexpr (Cached) break;
                if (Vector && pass == 0) row_sync<Threads>();
            }
            if (pass == 0) {
                sum = row_sum<Threads>(sum, partials[0]);
                if constexpr (Var) {
                    mean = sum / static_cast<float>(width);
                } else {
                    float denom = ::sqrtf(sum);
                    if (denom < param) denom = param;  // Preserve NaN.
                    inv = 1.0f / denom;
                }
            } else if (Var) {
                sum = row_sum<Threads>(sum, partials[1]);
                if (t == 0) {
                    const float denom = static_cast<float>(width) - param;
                    float res = denom > 0.0f ? sum / denom : 0.0f;
                    if (res < 0.0f) res = 0.0f;
                    store_elem_f32<DTYPE>(out, row, take_sqrt ? ::sqrtf(res) : res);
                }
            }
        }
        if (row + stride < rows) row_sync<Threads>();
    }
}

template <int DTYPE, bool Var, int Threads, int Items, bool Cached = true>
static void launch_row_reduce(const void* x, void* out, int64_t rows, int64_t width,
                              float param, int take_sqrt) {
    constexpr int groups = row_groups<Threads, Items>();
    const int blocks = static_cast<int>(std::min<int64_t>((rows + groups - 1) / groups, 65535));
    if constexpr (Items % RowPack<DTYPE>::size == 0) {
        if (width % RowPack<DTYPE>::size == 0 && is_aligned16(x) && (Var || is_aligned16(out))) {
            if constexpr ((Threads == 32 && Items == 8) || (Threads == 256 && Items >= 24) || !Cached) {
                if (width % (Threads * Items) == 0) {
                    k_row_reduce<DTYPE, Var, Threads, Items, true, Cached, true>
                        <<<blocks, Threads * groups, 0, fast_ops_stream()>>>(x, out, rows, width, param, take_sqrt);
                    return;
                }
            }
            k_row_reduce<DTYPE, Var, Threads, Items, true, Cached>
                <<<blocks, Threads * groups, 0, fast_ops_stream()>>>(x, out, rows, width, param, take_sqrt);
            return;
        }
    }
    k_row_reduce<DTYPE, Var, Threads, Items, false, Cached>
        <<<blocks, Threads * groups, 0, fast_ops_stream()>>>(x, out, rows, width, param, take_sqrt);
}

// Streaming variance needs the original striped order for both passes.
// Coalesced scalar loads avoid a shared-memory transpose and tile barriers.
// Unroll independent loads while keeping a single ordered FP32 accumulator.
template <int DTYPE, bool Center, int N>
__device__ __forceinline__ float var_pass(const void* xp, int64_t base, int64_t width, float mean) {
    float sum = 0.0f;
    for (int64_t c = threadIdx.x; c < width; c += N * 256) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float v = load_elem_f32<DTYPE>(xp, base + c + i * 256);
            if constexpr (Center) v -= mean;
            sum += Center ? v * v : v;
        }
    }
    return sum;
}

template <int DTYPE, int N>
__global__ void k_var_std_block_t(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t rows, int64_t width, float correction, int take_sqrt
) {
    __shared__ float partials[2][8];
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        float sum = var_pass<DTYPE, false, N>(xp, base, width, 0.0f);
        float mean = row_sum<256>(sum, partials[0]) / static_cast<float>(width);
        float sq = var_pass<DTYPE, true, N>(xp, base, width, mean);
        sq = row_sum<256>(sq, partials[1]);
        if (threadIdx.x == 0) {
            float denom = static_cast<float>(width) - correction;
            float res = denom > 0.0f ? sq / denom : 0.0f;
            if (res < 0.0f) res = 0.0f;
            store_elem_f32<DTYPE>(out, row, take_sqrt ? ::sqrtf(res) : res);
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int DTYPE, bool Var>
static void dispatch_row_reduce(const void* x, void* out, int64_t rows, int64_t width,
                                float param, int take_sqrt = 0) {
    if (width <= 1024 && rows >= 8) {
        if (width <= 32) launch_row_reduce<DTYPE, Var, 32, 1>(x, out, rows, width, param, take_sqrt);
        else if (width <= 64) launch_row_reduce<DTYPE, Var, 32, 2>(x, out, rows, width, param, take_sqrt);
        else if (width <= 256) launch_row_reduce<DTYPE, Var, 32, 8>(x, out, rows, width, param, take_sqrt);
        else if (width <= 512) launch_row_reduce<DTYPE, Var, 32, 16>(x, out, rows, width, param, take_sqrt);
        else launch_row_reduce<DTYPE, Var, 32, 32>(x, out, rows, width, param, take_sqrt);
    } else if (width <= 2048) {
        launch_row_reduce<DTYPE, Var, 256, 8>(x, out, rows, width, param, take_sqrt);
    } else if (width <= 4096) {
        launch_row_reduce<DTYPE, Var, 256, 16>(x, out, rows, width, param, take_sqrt);
    } else if (Var && width <= 17 * 256) {
        // One partial stripe past 4096: avoid transposing a half-empty tile.
        launch_row_reduce<DTYPE, Var, 256, 17>(x, out, rows, width, param, take_sqrt);
    } else if (Var && width <= 24 * 256) {
        launch_row_reduce<DTYPE, Var, 256, 24>(x, out, rows, width, param, take_sqrt);
    } else if (width <= 8192) {
        launch_row_reduce<DTYPE, Var, 256, 32>(x, out, rows, width, param, take_sqrt);
    } else if constexpr (Var) {
        const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (width == 16384 && is_aligned16(x)) {
            k_row_reduce<DTYPE, true, 256, 64, true, true, true>
                <<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width, param, take_sqrt);
        } else if (width % (16 * 256) == 0) {
            k_var_std_block_t<DTYPE, 16><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, out, rows, width, param, take_sqrt);
        } else {
            k_var_std_block_t<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, out, rows, width, param, take_sqrt);
        }
    } else {
        launch_row_reduce<DTYPE, Var, 256, 16, false>(x, out, rows, width, param, take_sqrt);
    }
}

// ---- Prod / ArgReduce / Scan / CumMinMax (16f & Int; uses cumminmax_combine from common.cuh) ----

__device__ __forceinline__ float prod_mul_risk_16f(float a, float b, uint32_t& risk) {
    float r = a * b;
    uint32_t e = __float_as_uint(r) & 0x7f800000u;
    risk |= static_cast<uint32_t>((e == 0u) || (e == 0x7f800000u));
    return r;
}

template <int DTYPE, int STRIDE>
__device__ __forceinline__ float row_prod_16f(
    const void* __restrict__ xp, int64_t base, int64_t width, int idx, uint32_t& risk
) {
    constexpr bool IS_BF16 = (DTYPE == 2);
    const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
    float acc = 1.0f;
    if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
        int64_t lead = mis ? (8 - mis) : 0;
        int64_t n8 = (width - lead) >> 3;
        int64_t tail = lead + (n8 << 3);
        if (idx < lead) acc = prod_mul_risk_16f(acc, load_elem_f32<DTYPE>(p, idx), risk);
        const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
        for (int64_t c = idx; c < n8; c += STRIDE) {
            uint4 v = p8[c];
            float a0, b0, a1, b1, a2, b2, a3, b3;
            unpack_pair_16f<IS_BF16>(v.x, a0, b0);
            unpack_pair_16f<IS_BF16>(v.y, a1, b1);
            unpack_pair_16f<IS_BF16>(v.z, a2, b2);
            unpack_pair_16f<IS_BF16>(v.w, a3, b3);
            float p0 = prod_mul_risk_16f(a0, b0, risk);
            float p1 = prod_mul_risk_16f(a1, b1, risk);
            float p2 = prod_mul_risk_16f(a2, b2, risk);
            float p3 = prod_mul_risk_16f(a3, b3, risk);
            float q0 = prod_mul_risk_16f(p0, p1, risk);
            float q1 = prod_mul_risk_16f(p2, p3, risk);
            float q = prod_mul_risk_16f(q0, q1, risk);
            acc = prod_mul_risk_16f(acc, q, risk);
        }
        if (tail + idx < width) acc = prod_mul_risk_16f(acc, load_elem_f32<DTYPE>(p, tail + idx), risk);
    } else {
        for (int64_t c = idx; c < width; c += STRIDE) {
            acc = prod_mul_risk_16f(acc, load_elem_f32<DTYPE>(p, c), risk);
        }
    }
    return acc;
}

struct ProdScaled16f {
    float mant;
    int64_t exp2;
    uint32_t flags;  // bit0=nan, bit1=inf, bit2=zero, bit3=neg
};

__device__ __forceinline__ void prod_scaled_accum_16f(ProdScaled16f& p, float v) {
    if (isnan(v)) {
        p.flags |= 1u;
    } else if (isinf(v)) {
        p.flags |= 2u;
        if (signbit(v)) p.flags ^= 8u;
    } else if (v == 0.0f) {
        p.flags |= 4u;
        if (signbit(v)) p.flags ^= 8u;
    } else {
        if (signbit(v)) p.flags ^= 8u;
        int e = 0;
        float m = frexpf(fabsf(v), &e);
        p.mant *= m;
        p.exp2 += static_cast<int64_t>(e);
        if (p.mant < 0.5f) { p.mant *= 2.0f; p.exp2 -= 1; }
    }
}

__device__ __forceinline__ void prod_scaled_merge_16f(
    ProdScaled16f& a, float bm, int64_t be, uint32_t bf
) {
    a.flags = (a.flags & 7u) | (bf & 7u) | ((a.flags ^ bf) & 8u);
    a.mant *= bm;
    a.exp2 += be;
    if (a.mant < 0.5f) { a.mant *= 2.0f; a.exp2 -= 1; }
}

__device__ __forceinline__ float prod_scaled_finalize_16f(const ProdScaled16f& p) {
    if ((p.flags & 1u) || ((p.flags & 2u) && (p.flags & 4u))) return NAN;
    if (p.flags & 2u) return (p.flags & 8u) ? -INFINITY : INFINITY;
    if (p.flags & 4u) return (p.flags & 8u) ? -0.0f : 0.0f;
    if (p.exp2 > 1024) return (p.flags & 8u) ? -INFINITY : INFINITY;
    if (p.exp2 < -1024) return (p.flags & 8u) ? -0.0f : 0.0f;
    float r = ldexpf(p.mant, static_cast<int>(p.exp2));
    return (p.flags & 8u) ? -r : r;
}

template <int DTYPE>
__device__ __noinline__ float prod_scaled_warp_16f(
    const void* __restrict__ xp, int64_t base, int64_t width, int lane
) {
    ProdScaled16f p{1.0f, 0, 0u};
    for (int64_t c = lane; c < width; c += 32) {
        prod_scaled_accum_16f(p, load_elem_f32<DTYPE>(xp, base + c));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float bm = __shfl_down_sync(0xffffffffu, p.mant, d);
        int64_t be = __shfl_down_sync(0xffffffffu, p.exp2, d);
        uint32_t bf = __shfl_down_sync(0xffffffffu, p.flags, d);
        prod_scaled_merge_16f(p, bm, be, bf);
    }
    return prod_scaled_finalize_16f(p);
}

template <int DTYPE>
__device__ __noinline__ float prod_scaled_block_16f(
    const void* __restrict__ xp, int64_t base, int64_t width, int tid, int lane, int wid
) {
    __shared__ float sm[8];
    __shared__ int64_t se[8];
    __shared__ uint32_t sf[8];
    ProdScaled16f p{1.0f, 0, 0u};
    for (int64_t c = tid; c < width; c += 256) {
        prod_scaled_accum_16f(p, load_elem_f32<DTYPE>(xp, base + c));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float bm = __shfl_down_sync(0xffffffffu, p.mant, d);
        int64_t be = __shfl_down_sync(0xffffffffu, p.exp2, d);
        uint32_t bf = __shfl_down_sync(0xffffffffu, p.flags, d);
        prod_scaled_merge_16f(p, bm, be, bf);
    }
    if (lane == 0) { sm[wid] = p.mant; se[wid] = p.exp2; sf[wid] = p.flags; }
    __syncthreads();
    float out_v = 1.0f;
    if (wid == 0) {
        p = (lane < 8) ? ProdScaled16f{sm[lane], se[lane], sf[lane]} : ProdScaled16f{1.0f, 0, 0u};
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            float bm = __shfl_down_sync(0xffffffffu, p.mant, d);
            int64_t be = __shfl_down_sync(0xffffffffu, p.exp2, d);
            uint32_t bf = __shfl_down_sync(0xffffffffu, p.flags, d);
            prod_scaled_merge_16f(p, bm, be, bf);
        }
        out_v = prod_scaled_finalize_16f(p);
    }
    return out_v;
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_prod_warp_t(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * width;
        uint32_t risk = 0u;
        float acc = row_prod_16f<DTYPE, 32>(xp, base, width, lane, risk);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc = prod_mul_risk_16f(acc, __shfl_down_sync(0xffffffffu, acc, d), risk);
        }
        float res = __shfl_sync(0xffffffffu, acc, 0);
        if (__any_sync(0xffffffffu, risk != 0u)) {
            res = prod_scaled_warp_16f<DTYPE>(xp, base, width, lane);
        }
        if (lane == 0) store_elem_f32<DTYPE>(out, row, res);
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_prod_block_t(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    __shared__ float s[8];
    __shared__ int sr[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        uint32_t risk = 0u;
        float acc = row_prod_16f<DTYPE, 256>(xp, base, width, tid, risk);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc = prod_mul_risk_16f(acc, __shfl_down_sync(0xffffffffu, acc, d), risk);
        }
        int w_risk = __any_sync(0xffffffffu, risk != 0u) ? 1 : 0;
        if (lane == 0) { s[wid] = acc; sr[wid] = w_risk; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 1.0f;
            uint32_t r0 = (lane < 8) ? static_cast<uint32_t>(sr[lane]) : 0u;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                v = prod_mul_risk_16f(v, __shfl_down_sync(0xffffffffu, v, d), r0);
            }
            int any_r = __any_sync(0xffffffffu, r0 != 0u) ? 1 : 0;
            if (lane == 0) { s[0] = v; sr[0] = any_r; }
        }
        __syncthreads();
        float res = s[0];
        if (sr[0] != 0) {
            res = prod_scaled_block_16f<DTYPE>(xp, base, width, tid, lane, wid);
        }
        if (tid == 0) store_elem_f32<DTYPE>(out, row, res);
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <typename T, int STRIDE>
__device__ __forceinline__ uint64_t row_prod_int(
    const T* __restrict__ r, int64_t width, int idx
) {
    uint64_t acc = 1ULL;
    if constexpr (sizeof(T) == 4) {
        if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            if (idx < lead) acc *= static_cast<uint64_t>(static_cast<int64_t>(r[idx]));
            const int4* p4 = reinterpret_cast<const int4*>(r + lead);
            for (int64_t c = idx; c < n4; c += STRIDE) {
                int4 v = p4[c];
                uint64_t p0 = static_cast<uint64_t>(static_cast<int64_t>(v.x))
                            * static_cast<uint64_t>(static_cast<int64_t>(v.y));
                uint64_t p1 = static_cast<uint64_t>(static_cast<int64_t>(v.z))
                            * static_cast<uint64_t>(static_cast<int64_t>(v.w));
                acc *= p0 * p1;
            }
            if (tail + idx < width) acc *= static_cast<uint64_t>(static_cast<int64_t>(r[tail + idx]));
            return acc;
        }
    } else {
        if (width >= 4 && (reinterpret_cast<uintptr_t>(r) & 7u) == 0u) {
            int64_t lead = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 3) & 1u);
            int64_t n2 = (width - lead) >> 1;
            int64_t tail = lead + (n2 << 1);
            if (idx < lead) acc *= static_cast<uint64_t>(r[idx]);
            const longlong2* p2 = reinterpret_cast<const longlong2*>(r + lead);
            for (int64_t c = idx; c < n2; c += STRIDE) {
                longlong2 v = p2[c];
                acc *= static_cast<uint64_t>(v.x) * static_cast<uint64_t>(v.y);
            }
            if (tail + idx < width) acc *= static_cast<uint64_t>(r[tail + idx]);
            return acc;
        }
    }
    for (int64_t c = idx; c < width; c += STRIDE) {
        acc *= static_cast<uint64_t>(static_cast<int64_t>(r[c]));
    }
    return acc;
}

template <typename InT, typename OutT = InT>
__global__ __launch_bounds__(256) void k_prod_int_warp(
    const InT* __restrict__ xp, OutT* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        unsigned long long acc = static_cast<unsigned long long>(row_prod_int<InT, 32>(xp + row * width, width, lane));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc *= __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) out[row] = static_cast<OutT>(static_cast<int64_t>(acc));
    }
}

template <typename InT, typename OutT = InT>
__global__ __launch_bounds__(256) void k_prod_int_block(
    const InT* __restrict__ xp, OutT* __restrict__ out, int64_t rows, int64_t width
) {
    __shared__ unsigned long long s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        unsigned long long acc = static_cast<unsigned long long>(row_prod_int<InT, 256>(xp + row * width, width, tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc *= __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) s[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            unsigned long long v = (lane < 8) ? s[lane] : 1ULL;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v *= __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) out[row] = static_cast<OutT>(static_cast<int64_t>(v));
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int IS_MIN, typename IdxT>
__device__ __forceinline__ bool arg_better_16f(float cv, IdxT ci, float bv, IdxT bi) {
    const bool cn = isnan(cv);
    const bool bn = isnan(bv);
    if (cn || bn) {
        if (cn != bn) return cn;
        return ci < bi;
    }
    if (IS_MIN ? (cv < bv) : (cv > bv)) return true;
    if (cv == bv) return ci < bi;
    return false;
}

template <int DTYPE, int IS_MIN, int STRIDE>
__device__ __forceinline__ void row_arg_reduce_16f_i32(
    const void* __restrict__ xp, int64_t base, int64_t width, int idx,
    float& best_v, int32_t& best_i, bool& has_v
) {
    constexpr bool IS_BF16 = (DTYPE == 2);
    const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
    has_v = false;
    best_v = 0.0f;
    best_i = 0;
    auto upd = [&](float v, int32_t pos) {
        if (!has_v || arg_better_16f<IS_MIN>(v, pos, best_v, best_i)) {
            best_v = v; best_i = pos; has_v = true;
        }
    };
    if (width >= 16 && (width & 7) == 0 && is_aligned16(p)) {
        const uint4* p8 = reinterpret_cast<const uint4*>(p);
        const int64_t w8 = width >> 3;
        if (idx < w8) {
            uint4 v0 = p8[idx];
            float f0, f1, f2, f3, f4, f5, f6, f7;
            unpack_pair_16f<IS_BF16>(v0.x, f0, f1);
            unpack_pair_16f<IS_BF16>(v0.y, f2, f3);
            unpack_pair_16f<IS_BF16>(v0.z, f4, f5);
            unpack_pair_16f<IS_BF16>(v0.w, f6, f7);
            int32_t b0 = static_cast<int32_t>(idx << 3);
            best_v = f0; best_i = b0; has_v = true;
            if (arg_better_16f<IS_MIN>(f1, b0 + 1, best_v, best_i)) { best_v = f1; best_i = b0 + 1; }
            if (arg_better_16f<IS_MIN>(f2, b0 + 2, best_v, best_i)) { best_v = f2; best_i = b0 + 2; }
            if (arg_better_16f<IS_MIN>(f3, b0 + 3, best_v, best_i)) { best_v = f3; best_i = b0 + 3; }
            if (arg_better_16f<IS_MIN>(f4, b0 + 4, best_v, best_i)) { best_v = f4; best_i = b0 + 4; }
            if (arg_better_16f<IS_MIN>(f5, b0 + 5, best_v, best_i)) { best_v = f5; best_i = b0 + 5; }
            if (arg_better_16f<IS_MIN>(f6, b0 + 6, best_v, best_i)) { best_v = f6; best_i = b0 + 6; }
            if (arg_better_16f<IS_MIN>(f7, b0 + 7, best_v, best_i)) { best_v = f7; best_i = b0 + 7; }
            for (int64_t c = idx + STRIDE; c < w8; c += STRIDE) {
                uint4 v = p8[c];
                unpack_pair_16f<IS_BF16>(v.x, f0, f1);
                unpack_pair_16f<IS_BF16>(v.y, f2, f3);
                unpack_pair_16f<IS_BF16>(v.z, f4, f5);
                unpack_pair_16f<IS_BF16>(v.w, f6, f7);
                int32_t bc = static_cast<int32_t>(c << 3);
                if (arg_better_16f<IS_MIN>(f0, bc, best_v, best_i)) { best_v = f0; best_i = bc; }
                if (arg_better_16f<IS_MIN>(f1, bc + 1, best_v, best_i)) { best_v = f1; best_i = bc + 1; }
                if (arg_better_16f<IS_MIN>(f2, bc + 2, best_v, best_i)) { best_v = f2; best_i = bc + 2; }
                if (arg_better_16f<IS_MIN>(f3, bc + 3, best_v, best_i)) { best_v = f3; best_i = bc + 3; }
                if (arg_better_16f<IS_MIN>(f4, bc + 4, best_v, best_i)) { best_v = f4; best_i = bc + 4; }
                if (arg_better_16f<IS_MIN>(f5, bc + 5, best_v, best_i)) { best_v = f5; best_i = bc + 5; }
                if (arg_better_16f<IS_MIN>(f6, bc + 6, best_v, best_i)) { best_v = f6; best_i = bc + 6; }
                if (arg_better_16f<IS_MIN>(f7, bc + 7, best_v, best_i)) { best_v = f7; best_i = bc + 7; }
            }
        }
    } else if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
        int64_t lead = mis ? (8 - mis) : 0;
        int64_t n8 = (width - lead) >> 3;
        int64_t tail = lead + (n8 << 3);
        if (idx < lead) upd(load_elem_f32<DTYPE>(p, idx), static_cast<int32_t>(idx));
        const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
        for (int64_t c = idx; c < n8; c += STRIDE) {
            uint4 v = p8[c];
            float f0, f1, f2, f3, f4, f5, f6, f7;
            unpack_pair_16f<IS_BF16>(v.x, f0, f1);
            unpack_pair_16f<IS_BF16>(v.y, f2, f3);
            unpack_pair_16f<IS_BF16>(v.z, f4, f5);
            unpack_pair_16f<IS_BF16>(v.w, f6, f7);
            int32_t bc = static_cast<int32_t>(lead + (c << 3));
            upd(f0, bc); upd(f1, bc + 1); upd(f2, bc + 2); upd(f3, bc + 3);
            upd(f4, bc + 4); upd(f5, bc + 5); upd(f6, bc + 6); upd(f7, bc + 7);
        }
        if (tail + idx < width) upd(load_elem_f32<DTYPE>(p, tail + idx), static_cast<int32_t>(tail + idx));
    } else {
        for (int64_t c = idx; c < width; c += STRIDE) {
            upd(load_elem_f32<DTYPE>(p, c), static_cast<int32_t>(c));
        }
    }
}

template <int DTYPE, int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_warp_16f_i32(
    const void* __restrict__ xp, void* __restrict__ val_out,
    int64_t* __restrict__ idx_out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        float best_v;
        int32_t best_i;
        bool has_v;
        row_arg_reduce_16f_i32<DTYPE, IS_MIN, 32>(xp, row * width, width, lane, best_v, best_i, has_v);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, has_v ? 1 : 0, d);
            if (oh && (!has_v || arg_better_16f<IS_MIN>(ov, oi, best_v, best_i))) {
                best_v = ov; best_i = oi; has_v = true;
            }
        }
        if (lane == 0) {
            if (val_out) store_elem_f32<DTYPE>(val_out, row, best_v);
            if (idx_out) idx_out[row] = static_cast<int64_t>(best_i);
        }
    }
}

template <int DTYPE, int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_block_16f_i32(
    const void* __restrict__ xp, void* __restrict__ val_out,
    int64_t* __restrict__ idx_out, int64_t rows, int64_t width
) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ int sh[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float best_v;
        int32_t best_i;
        bool has_v;
        row_arg_reduce_16f_i32<DTYPE, IS_MIN, 256>(xp, row * width, width, tid, best_v, best_i, has_v);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, has_v ? 1 : 0, d);
            if (oh && (!has_v || arg_better_16f<IS_MIN>(ov, oi, best_v, best_i))) {
                best_v = ov; best_i = oi; has_v = true;
            }
        }
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; sh[wid] = has_v ? 1 : 0; }
        __syncthreads();
        if (wid == 0) {
            has_v = (lane < 8) && (sh[lane] != 0);
            best_v = has_v ? sv[lane] : 0.0f;
            best_i = has_v ? si[lane] : 0;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, best_v, d);
                int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
                int oh = __shfl_down_sync(0xffffffffu, has_v ? 1 : 0, d);
                if (oh && (!has_v || arg_better_16f<IS_MIN>(ov, oi, best_v, best_i))) {
                    best_v = ov; best_i = oi; has_v = true;
                }
            }
            if (lane == 0) {
                if (val_out) store_elem_f32<DTYPE>(val_out, row, best_v);
                if (idx_out) idx_out[row] = static_cast<int64_t>(best_i);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int DTYPE, int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_warp_t(
    const void* __restrict__ xp, void* __restrict__ val_out,
    int64_t* __restrict__ idx_out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * width;
        bool has_v = false;
        float best_v = 0.0f;
        int64_t best_i = 0;
        for (int64_t c = lane; c < width; c += 32) {
            float v = load_elem_f32<DTYPE>(xp, base + c);
            if (!has_v || arg_better_16f<IS_MIN>(v, c, best_v, best_i)) {
                best_v = v; best_i = c; has_v = true;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int64_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, (int)has_v, d);
            if (oh && (!has_v || arg_better_16f<IS_MIN>(ov, oi, best_v, best_i))) {
                best_v = ov; best_i = oi; has_v = true;
            }
        }
        if (lane == 0) {
            if (val_out) store_elem_f32<DTYPE>(val_out, row, best_v);
            if (idx_out) idx_out[row] = best_i;
        }
    }
}

template <typename T, int IS_MIN, int STRIDE>
__device__ __forceinline__ void row_arg_reduce_int(
    const T* __restrict__ r, int64_t width, int idx,
    long long& best_v, int64_t& best_i
) {
    best_v = 0;
    best_i = -1;
    auto upd = [&](long long v, int64_t ci) {
        if (best_i < 0 || (IS_MIN ? (v < best_v) : (v > best_v)) || (v == best_v && ci < best_i)) {
            best_v = v; best_i = ci;
        }
    };
    if constexpr (sizeof(T) == 4) {
        if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            if (idx < lead) upd(static_cast<long long>(r[idx]), idx);
            const int4* p4 = reinterpret_cast<const int4*>(r + lead);
            for (int64_t c = idx; c < n4; c += STRIDE) {
                int4 v = p4[c];
                int64_t bc = lead + (c << 2);
                upd(static_cast<long long>(v.x), bc);
                upd(static_cast<long long>(v.y), bc + 1);
                upd(static_cast<long long>(v.z), bc + 2);
                upd(static_cast<long long>(v.w), bc + 3);
            }
            if (tail + idx < width) upd(static_cast<long long>(r[tail + idx]), tail + idx);
            return;
        }
    } else {
        if (width >= 4 && (reinterpret_cast<uintptr_t>(r) & 15u) == 0u) {
            int64_t n2 = width >> 1;
            const longlong2* p2 = reinterpret_cast<const longlong2*>(r);
            for (int64_t c = idx; c < n2; c += STRIDE) {
                longlong2 v = p2[c];
                int64_t bc = c << 1;
                upd(v.x, bc);
                upd(v.y, bc + 1);
            }
            if ((width & 1) && idx == 0) upd(static_cast<long long>(r[width - 1]), width - 1);
            return;
        }
    }
    for (int64_t c = idx; c < width; c += STRIDE) {
        upd(static_cast<long long>(r[c]), c);
    }
}

template <typename T, int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_int_warp(
    const T* __restrict__ xp, T* __restrict__ val_out, int64_t* __restrict__ idx_out,
    int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        long long best_v;
        int64_t best_i;
        row_arg_reduce_int<T, IS_MIN, 32>(xp + row * width, width, lane, best_v, best_i);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            long long ov = __shfl_down_sync(0xffffffffu, best_v, o);
            int64_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
            if (oi >= 0 && (best_i < 0 || (IS_MIN ? (ov < best_v) : (ov > best_v)) || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            if (val_out) val_out[row] = static_cast<T>(best_v);
            if (idx_out) idx_out[row] = best_i;
        }
    }
}

template <typename T, int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_int_block(
    const T* __restrict__ xp, T* __restrict__ val_out, int64_t* __restrict__ idx_out,
    int64_t rows, int64_t width
) {
    __shared__ long long sv[8];
    __shared__ int64_t si[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        long long best_v;
        int64_t best_i;
        row_arg_reduce_int<T, IS_MIN, 256>(xp + row * width, width, tid, best_v, best_i);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            long long ov = __shfl_down_sync(0xffffffffu, best_v, o);
            int64_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
            if (oi >= 0 && (best_i < 0 || (IS_MIN ? (ov < best_v) : (ov > best_v)) || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            best_v = (lane < 8) ? sv[lane] : 0;
            best_i = (lane < 8) ? si[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                long long ov = __shfl_down_sync(0xffffffffu, best_v, o);
                int64_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
                if (oi >= 0 && (best_i < 0 || (IS_MIN ? (ov < best_v) : (ov > best_v)) || (ov == best_v && oi < best_i))) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                if (val_out) val_out[row] = static_cast<T>(best_v);
                if (idx_out) idx_out[row] = best_i;
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

__device__ __forceinline__ int scan_prod_is_risky(float x) {
    uint32_t u = __float_as_uint(x);
    // Input NaN cannot be recovered by reassociation; do not rewind earlier
    // finite columns onto the scalar sequential path.
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0;
    uint32_t e = (u >> 23) & 0xffu;
    return (e <= 2u || e >= 253u) ? 1 : 0;
}

template <int DTYPE, int IS_PROD>
__global__ __launch_bounds__(256) void k_scan_warp_t(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t row_start = row * width;
        float carry = IS_PROD ? 1.0f : 0.0f;
        int64_t seq_ckpt = 0;
        float seq_ckpt_carry = 1.0f;
        for (int64_t tile = 0; tile < width; tile += 32) {
            int64_t col = tile + lane;
            bool active = col < width;
            float v_orig = active ? load_elem_f32<DTYPE>(xp, row_start + col) : (IS_PROD ? 1.0f : 0.0f);
            float v = v_orig;
            int risky = 0;
            if constexpr (IS_PROD) {
                risky = scan_prod_is_risky(carry) | scan_prod_is_risky(v);
            }
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, v, d);
                if (lane >= d) {
                    v = IS_PROD ? (v * n) : (v + n);
                    if constexpr (IS_PROD) risky |= scan_prod_is_risky(v);
                }
            }
            v = IS_PROD ? (v * carry) : (v + carry);
            if constexpr (IS_PROD) {
                risky |= scan_prod_is_risky(v);
                if (__any_sync(0xffffffffu, risky)) {
                    float seq = seq_ckpt_carry;
                    if (seq_ckpt < tile) {
                        __syncwarp(0xffffffffu);
                        if (lane == 0) {
                            float exact = seq_ckpt_carry;
                            for (int64_t c = seq_ckpt; c < tile; ++c) {
                                exact = exact * load_elem_f32<DTYPE>(xp, row_start + c);
                                store_elem_f32<DTYPE>(yp, row_start + c, exact);
                            }
                            seq = exact;
                        }
                        seq = __shfl_sync(0xffffffffu, seq, 0);
                    }
                    for (int i = 0; i < 32; ++i) {
                        float xi = __shfl_sync(0xffffffffu, v_orig, i);
                        seq = seq * xi;
                        if (lane == i) v = seq;
                    }
                    seq_ckpt = tile + 32;
                    seq_ckpt_carry = __shfl_sync(0xffffffffu, v, 31);
                }
            }
            if (active) store_elem_f32<DTYPE>(yp, row_start + col, v);
            carry = __shfl_sync(0xffffffffu, v, 31);
        }
    }
}

// Each warp scans the same 32-element chunk as k_scan_warp_t. Fold the
// eight totals in order, starting with the preceding tile's carry: a tree
// over these totals would reassociate FP32 operations (notably Inf * 0).
template <int DTYPE, int IS_PROD>
__global__ __launch_bounds__(256) void k_scan_block_t(
    const void* __restrict__ xp, void* __restrict__ yp, int64_t rows, int64_t width
) {
    __shared__ float totals[2][8];
    __shared__ float s_seq_carry;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr float identity = IS_PROD ? 1.0f : 0.0f;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float carry = identity;
        int64_t seq_ckpt = 0;
        float seq_ckpt_carry = 1.0f;
        for (int64_t tile = 0; tile < width; tile += 256) {
            const int64_t c = tile + threadIdx.x;
            const int64_t index = row * width + c;
            float v = c < width ? load_elem_f32<DTYPE>(xp, index) : identity;
            int risky = 0;
            if constexpr (IS_PROD) {
                risky = scan_prod_is_risky(carry) | scan_prod_is_risky(v);
            }
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, v, d);
                if (lane >= d) {
                    v = IS_PROD ? v * n : v + n;
                    if constexpr (IS_PROD) risky |= scan_prod_is_risky(v);
                }
            }
            // Alternate slots so the next tile can start loading immediately.
            float* slot = totals[(tile >> 8) & 1];
            if (lane == 31) slot[wid] = v;
            __syncthreads();
            float prefix = carry;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w == wid) prefix = carry;
                carry = IS_PROD ? slot[w] * carry : slot[w] + carry;
                if constexpr (IS_PROD) risky |= scan_prod_is_risky(carry);
            }
            float out_v = IS_PROD ? (v * prefix) : (v + prefix);
            if constexpr (IS_PROD) {
                risky |= scan_prod_is_risky(out_v);
                if (__syncthreads_or(risky)) {
                    if (threadIdx.x == 0) {
                        float seq = seq_ckpt_carry;
                        for (int64_t col = seq_ckpt; col < tile; ++col) {
                            seq = seq * load_elem_f32<DTYPE>(xp, row * width + col);
                            store_elem_f32<DTYPE>(yp, row * width + col, seq);
                        }
                        const int64_t end = (tile + 256 < width) ? (tile + 256) : width;
                        for (int64_t col = tile; col < end; ++col) {
                            seq = seq * load_elem_f32<DTYPE>(xp, row * width + col);
                            store_elem_f32<DTYPE>(yp, row * width + col, seq);
                        }
                        s_seq_carry = seq;
                    }
                    __syncthreads();
                    carry = s_seq_carry;
                    seq_ckpt = tile + 256;
                    seq_ckpt_carry = carry;
                    __syncthreads();
                    continue;
                }
            }
            if (c < width) store_elem_f32<DTYPE>(yp, index, out_v);
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int DTYPE, int IS_PROD>
__global__ void k_scan_strided_t(
    const void* __restrict__ xp, void* __restrict__ yp,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = f / inner;
        int64_t in_i = f - o * inner;
        int64_t base = o * dim_size * inner + in_i;
        float acc = IS_PROD ? 1.0f : 0.0f;
        for (int64_t k = 0; k < dim_size; ++k) {
            float v = load_elem_f32<DTYPE>(xp, base + k * inner);
            acc = IS_PROD ? (acc * v) : (acc + v);
            store_elem_f32<DTYPE>(yp, base + k * inner, acc);
        }
    }
}

// Full-warp 128-bit vec8 cummax/cummin for aligned 16f rows (256 elems/tile, width <= INT32_MAX).
template <int DTYPE, int IS_MIN>
__global__ __launch_bounds__(256) void k_cumminmax_warp_16f_vec8(
    const uint4* __restrict__ xp8, uint4* __restrict__ vp8,
    longlong2* __restrict__ ip2, int64_t rows, int64_t w8
) {
    constexpr bool IS_BF16 = (DTYPE == 2);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t row_base = row * w8;
        bool has_carry = false;
        float carry_v = 0.0f;
        int32_t carry_i = 0;
        for (int64_t tile = 0; tile < w8; tile += 32) {
            int64_t col = tile + lane;
            bool active = col < w8;
            float fv[8];
            int32_t fi[8];
            if (active) {
                uint4 raw = xp8[row_base + col];
                unpack_pair_16f<IS_BF16>(raw.x, fv[0], fv[1]);
                unpack_pair_16f<IS_BF16>(raw.y, fv[2], fv[3]);
                unpack_pair_16f<IS_BF16>(raw.z, fv[4], fv[5]);
                unpack_pair_16f<IS_BF16>(raw.w, fv[6], fv[7]);
                int32_t base_c = static_cast<int32_t>(col << 3);
                fi[0] = base_c;
                #pragma unroll
                for (int k = 1; k < 8; ++k) {
                    cumminmax_combine<IS_MIN>(fv[k - 1], fi[k - 1], fv[k], base_c + k, fv[k], fi[k]);
                }
            } else {
                fv[7] = IS_MIN ? CUDART_INF_F : -CUDART_INF_F;
                fi[7] = static_cast<int32_t>(w8 << 3);
            }
            float tv = fv[7];
            int32_t ti = fi[7];
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float pv = __shfl_up_sync(0xffffffffu, tv, d);
                int32_t pi = __shfl_up_sync(0xffffffffu, ti, d);
                if (lane >= d) cumminmax_combine<IS_MIN>(pv, pi, tv, ti, tv, ti);
            }
            float excl_v = __shfl_up_sync(0xffffffffu, tv, 1);
            int32_t excl_i = __shfl_up_sync(0xffffffffu, ti, 1);
            if (active) {
                bool has_pref = has_carry || (lane > 0);
                float pref_v = carry_v;
                int32_t pref_i = carry_i;
                if (lane > 0) {
                    if (has_carry) cumminmax_combine<IS_MIN>(carry_v, carry_i, excl_v, excl_i, pref_v, pref_i);
                    else { pref_v = excl_v; pref_i = excl_i; }
                }
                if (has_pref) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        cumminmax_combine<IS_MIN>(pref_v, pref_i, fv[k], fi[k], fv[k], fi[k]);
                    }
                }
                uint4 out_v;
                out_v.x = pack_pair_16f<IS_BF16>(fv[0], fv[1]);
                out_v.y = pack_pair_16f<IS_BF16>(fv[2], fv[3]);
                out_v.z = pack_pair_16f<IS_BF16>(fv[4], fv[5]);
                out_v.w = pack_pair_16f<IS_BF16>(fv[6], fv[7]);
                vp8[row_base + col] = out_v;
                int64_t ibase = (row_base + col) << 2;
                ip2[ibase + 0] = make_longlong2(fi[0], fi[1]);
                ip2[ibase + 1] = make_longlong2(fi[2], fi[3]);
                ip2[ibase + 2] = make_longlong2(fi[4], fi[5]);
                ip2[ibase + 3] = make_longlong2(fi[6], fi[7]);
            }
            float end_v = tv;
            int32_t end_i = ti;
            if (has_carry) cumminmax_combine<IS_MIN>(carry_v, carry_i, tv, ti, end_v, end_i);
            carry_v = __shfl_sync(0xffffffffu, end_v, 31);
            carry_i = __shfl_sync(0xffffffffu, end_i, 31);
            has_carry = true;
        }
    }
}

template <int DTYPE, int IS_MIN>
__global__ __launch_bounds__(256) void k_cumminmax_warp_t(
    const void* __restrict__ xp, void* __restrict__ vp,
    int64_t* __restrict__ ip, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t row_start = row * width;
        bool has_carry = false;
        float carry_v = 0.0f;
        int64_t carry_i = 0;
        for (int64_t tile = 0; tile < width; tile += 32) {
            int64_t col = tile + lane;
            bool active = col < width;
            float v = active ? load_elem_f32<DTYPE>(xp, row_start + col) : (IS_MIN ? CUDART_INF_F : -CUDART_INF_F);
            int64_t idx = active ? col : width;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float pv = __shfl_up_sync(0xffffffffu, v, d);
                int64_t pi = __shfl_up_sync(0xffffffffu, idx, d);
                if (lane >= d) cumminmax_combine<IS_MIN>(pv, pi, v, idx, v, idx);
            }
            if (has_carry) cumminmax_combine<IS_MIN>(carry_v, carry_i, v, idx, v, idx);
            if (active) {
                store_elem_f32<DTYPE>(vp, row_start + col, v);
                ip[row_start + col] = idx;
            }
            carry_v = __shfl_sync(0xffffffffu, v, 31);
            carry_i = __shfl_sync(0xffffffffu, idx, 31);
            has_carry = true;
        }
    }
}

template <int DTYPE, int IS_MIN>
__global__ void k_cumminmax_strided_t(
    const void* __restrict__ xp, void* __restrict__ vp,
    int64_t* __restrict__ ip, int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = f / inner;
        int64_t in_i = f - o * inner;
        int64_t base = o * dim_size * inner + in_i;
        float best_v = load_elem_f32<DTYPE>(xp, base);
        int64_t best_i = 0;
        store_elem_f32<DTYPE>(vp, base, best_v);
        ip[base] = 0;
        for (int64_t k = 1; k < dim_size; ++k) {
            float cur = load_elem_f32<DTYPE>(xp, base + k * inner);
            cumminmax_combine<IS_MIN>(best_v, best_i, cur, k, best_v, best_i);
            store_elem_f32<DTYPE>(vp, base + k * inner, best_v);
            ip[base + k * inner] = best_i;
        }
    }
}

// ---- Norm P2 & Normalize P2 ----
template <int DTYPE, int STRIDE>
__device__ __forceinline__ float row_sq_sum_f32(
    const void* __restrict__ xp, int64_t base, int64_t width, int idx
) {
    float sq0 = 0.0f, sq1 = 0.0f;
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp) + base;
        if (width >= 8 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            if (idx < lead) { float v = p[idx]; sq0 = ::fmaf(v, v, sq0); }
            const float4* p4 = reinterpret_cast<const float4*>(p + lead);
            for (int64_t c = idx; c < n4; c += STRIDE) {
                float4 v = p4[c];
                sq0 = ::fmaf(v.x, v.x, ::fmaf(v.y, v.y, sq0));
                sq1 = ::fmaf(v.z, v.z, ::fmaf(v.w, v.w, sq1));
            }
            if (tail + idx < width) { float v = p[tail + idx]; sq0 = ::fmaf(v, v, sq0); }
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) { float v = p[c]; sq0 = ::fmaf(v, v, sq0); }
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
        if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
            int64_t lead = mis ? (8 - mis) : 0;
            int64_t n8 = (width - lead) >> 3;
            int64_t tail = lead + (n8 << 3);
            if (idx < lead) { float v = load_elem_f32<DTYPE>(p, idx); sq0 = ::fmaf(v, v, sq0); }
            const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
            for (int64_t c = idx; c < n8; c += STRIDE) {
                uint4 v = p8[c];
                float a0, b0, a1, b1, a2, b2, a3, b3;
                unpack_pair_16f<IS_BF16>(v.x, a0, b0);
                unpack_pair_16f<IS_BF16>(v.y, a1, b1);
                unpack_pair_16f<IS_BF16>(v.z, a2, b2);
                unpack_pair_16f<IS_BF16>(v.w, a3, b3);
                sq0 = ::fmaf(a0, a0, ::fmaf(b0, b0, ::fmaf(a1, a1, ::fmaf(b1, b1, sq0))));
                sq1 = ::fmaf(a2, a2, ::fmaf(b2, b2, ::fmaf(a3, a3, ::fmaf(b3, b3, sq1))));
            }
            if (tail + idx < width) { float v = load_elem_f32<DTYPE>(p, tail + idx); sq0 = ::fmaf(v, v, sq0); }
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) {
                float v = load_elem_f32<DTYPE>(p, c);
                sq0 = ::fmaf(v, v, sq0);
            }
        }
    }
    return sq0 + sq1;
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_norm_p2_warp(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        float sq = row_sq_sum_f32<DTYPE, 32>(xp, row * width, width, lane);
        sq = warp_allsum_f32(sq);
        if (lane == 0) store_elem_f32<DTYPE>(out, row, ::sqrtf(sq));
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_norm_p2_block(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float sq = row_sq_sum_f32<DTYPE, 256>(xp, row * width, width, tid);
        sq = warp_allsum_f32(sq);
        if (lane == 0) s[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 0.0f;
            v = warp_allsum_f32(v);
            if (lane == 0) store_elem_f32<DTYPE>(out, row, ::sqrtf(v));
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int DTYPE>
static void dispatch_norm_p2(const void* x, void* out, int64_t rows, int64_t width) {
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_norm_p2_warp<DTYPE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_norm_p2_block<DTYPE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    }
}

// ---- Last-dim & Strided Reductions (sum / mean / amax / amin / logsumexp / any / all / count_nonzero) ----
__device__ __forceinline__ float fmax_nan_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float r;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    if (isnan(a) || isnan(b)) return __int_as_float(0x7fc00000);
    if (a == 0.0f && b == 0.0f) return (signbit(a) && signbit(b)) ? -0.0f : 0.0f;
    return a > b ? a : b;
#endif
}

__device__ __forceinline__ float fmin_nan_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float r;
    asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    if (isnan(a) || isnan(b)) return __int_as_float(0x7fc00000);
    if (a == 0.0f && b == 0.0f) return (signbit(a) || signbit(b)) ? -0.0f : 0.0f;
    return a < b ? a : b;
#endif
}

__device__ __forceinline__ uint64_t warp_allsum_u64(uint64_t v) {
    unsigned long long uv = static_cast<unsigned long long>(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        uv += __shfl_xor_sync(0xffffffffu, uv, o);
    }
    return static_cast<uint64_t>(uv);
}

// Conditional cold FP64 recompute helpers triggered only when fast FP32
// accumulation produces a non-finite result (NaN / +-inf), avoiding extra work
// on finite rows/columns while preventing false overflow on extreme finite
// cancellations and large-value means.
template <int DTYPE, bool OUT_F32>
__device__ __forceinline__ void store_reduce_out(void* out, int64_t idx, float val) {
    if constexpr (OUT_F32) static_cast<float*>(out)[idx] = val;
    else store_elem_f32<DTYPE>(out, idx, val);
}

template <int DTYPE, int OP>
__device__ __forceinline__ float recompute_row_sum_or_mean_f64(
    const void* __restrict__ xp, int64_t base, int64_t width
) {
    double acc = 0.0;
    for (int64_t c = 0; c < width; ++c) {
        acc += static_cast<double>(load_elem_f32<DTYPE>(xp, base + c));
    }
    if constexpr (OP == 1) acc /= static_cast<double>(width);
    return static_cast<float>(acc);
}

template <int DTYPE, int OP>
__device__ __forceinline__ float recompute_strided_sum_or_mean_f64(
    const void* __restrict__ xp, int64_t base, int64_t dim_size, int64_t inner
) {
    double acc = 0.0;
    for (int64_t k = 0; k < dim_size; ++k) {
        acc += static_cast<double>(load_elem_f32<DTYPE>(xp, base + k * inner));
    }
    if constexpr (OP == 1) acc /= static_cast<double>(dim_size);
    return static_cast<float>(acc);
}

__device__ __forceinline__ float warp_allmax_fast_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmax_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float warp_allmin_fast_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmin_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

template <int OP>
__device__ __forceinline__ float reduce_combine_f32(float a, float b) {
    if constexpr (OP == 0 || OP == 1) return a + b;
    else if constexpr (OP == 2) return fmax_nan_f32(a, b);
    else return fmin_nan_f32(a, b);
}

template <int OP>
__device__ __forceinline__ float reduce_init_f32() {
    if constexpr (OP == 0 || OP == 1) return 0.0f;
    else if constexpr (OP == 2) return -CUDART_INF_F;
    else return CUDART_INF_F;
}

// Per-row 128-bit vectorized reduction passes with arbitrary alignment & width peeling.
// STRIDE >= 32 (warp=32, block=256/512/1024), so lead < 8 and tail < 8 are covered in 1 step.
template <int DTYPE, int STRIDE>
__device__ __forceinline__ float row_sum_f32(
    const void* __restrict__ xp, int64_t base, int64_t width, int idx
) {
    float acc = 0.0f;
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp) + base;
        if (width >= 8 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            if (idx < lead) acc += p[idx];
            const float4* p4 = reinterpret_cast<const float4*>(p + lead);
            for (int64_t c = idx; c < n4; c += STRIDE) {
                float4 v = p4[c];
                acc += (v.x + v.y) + (v.z + v.w);
            }
            if (tail + idx < width) acc += p[tail + idx];
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) acc += p[c];
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
        if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
            int64_t lead = mis ? (8 - mis) : 0;
            int64_t n8 = (width - lead) >> 3;
            int64_t tail = lead + (n8 << 3);
            if (idx < lead) acc += load_elem_f32<DTYPE>(p, idx);
            const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
            for (int64_t c = idx; c < n8; c += STRIDE) {
                uint4 v = p8[c];
                float a, b;
                unpack_pair_16f<IS_BF16>(v.x, a, b); acc += a + b;
                unpack_pair_16f<IS_BF16>(v.y, a, b); acc += a + b;
                unpack_pair_16f<IS_BF16>(v.z, a, b); acc += a + b;
                unpack_pair_16f<IS_BF16>(v.w, a, b); acc += a + b;
            }
            if (tail + idx < width) acc += load_elem_f32<DTYPE>(p, tail + idx);
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) acc += load_elem_f32<DTYPE>(p, c);
        }
    }
    return acc;
}

template <int DTYPE, bool IS_MIN, int STRIDE>
__device__ __forceinline__ float row_minmax_f32(
    const void* __restrict__ xp, int64_t base, int64_t width, int idx
) {
    float m = IS_MIN ? CUDART_INF_F : -CUDART_INF_F;
    auto comb = [](float a, float b) -> float {
        return IS_MIN ? fmin_nan_f32(a, b) : fmax_nan_f32(a, b);
    };
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp) + base;
        if (width >= 8 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            if (idx < lead) m = comb(m, p[idx]);
            const float4* p4 = reinterpret_cast<const float4*>(p + lead);
            for (int64_t c = idx; c < n4; c += STRIDE) {
                float4 v = p4[c];
                m = comb(m, comb(comb(v.x, v.y), comb(v.z, v.w)));
            }
            if (tail + idx < width) m = comb(m, p[tail + idx]);
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) m = comb(m, p[c]);
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
        if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
            int64_t lead = mis ? (8 - mis) : 0;
            int64_t n8 = (width - lead) >> 3;
            int64_t tail = lead + (n8 << 3);
            if (idx < lead) m = comb(m, load_elem_f32<DTYPE>(p, idx));
            const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
            for (int64_t c = idx; c < n8; c += STRIDE) {
                uint4 v = p8[c];
                float a0, b0, a1, b1, a2, b2, a3, b3;
                unpack_pair_16f<IS_BF16>(v.x, a0, b0);
                unpack_pair_16f<IS_BF16>(v.y, a1, b1);
                unpack_pair_16f<IS_BF16>(v.z, a2, b2);
                unpack_pair_16f<IS_BF16>(v.w, a3, b3);
                float m0 = comb(comb(a0, b0), comb(a1, b1));
                float m1 = comb(comb(a2, b2), comb(a3, b3));
                m = comb(m, comb(m0, m1));
            }
            if (tail + idx < width) m = comb(m, load_elem_f32<DTYPE>(p, tail + idx));
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) m = comb(m, load_elem_f32<DTYPE>(p, c));
        }
    }
    return m;
}

template <int DTYPE, int STRIDE>
__device__ __forceinline__ float row_exp_sum_f32(
    const void* __restrict__ xp, int64_t base, int64_t width, float shift, int idx
) {
    float s = 0.0f;
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp) + base;
        if (width >= 8 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            if (idx < lead) s += ::expf(p[idx] - shift);
            const float4* p4 = reinterpret_cast<const float4*>(p + lead);
            for (int64_t c = idx; c < n4; c += STRIDE) {
                float4 v = p4[c];
                s += (::expf(v.x - shift) + ::expf(v.y - shift))
                   + (::expf(v.z - shift) + ::expf(v.w - shift));
            }
            if (tail + idx < width) s += ::expf(p[tail + idx] - shift);
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) s += ::expf(p[c] - shift);
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
        if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
            int64_t lead = mis ? (8 - mis) : 0;
            int64_t n8 = (width - lead) >> 3;
            int64_t tail = lead + (n8 << 3);
            if (idx < lead) s += ::expf(load_elem_f32<DTYPE>(p, idx) - shift);
            const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
            for (int64_t c = idx; c < n8; c += STRIDE) {
                uint4 v = p8[c];
                float a, b;
                unpack_pair_16f<IS_BF16>(v.x, a, b); s += ::expf(a - shift) + ::expf(b - shift);
                unpack_pair_16f<IS_BF16>(v.y, a, b); s += ::expf(a - shift) + ::expf(b - shift);
                unpack_pair_16f<IS_BF16>(v.z, a, b); s += ::expf(a - shift) + ::expf(b - shift);
                unpack_pair_16f<IS_BF16>(v.w, a, b); s += ::expf(a - shift) + ::expf(b - shift);
            }
            if (tail + idx < width) s += ::expf(load_elem_f32<DTYPE>(p, tail + idx) - shift);
        } else {
            for (int64_t c = idx; c < width; c += STRIDE) {
                s += ::expf(load_elem_f32<DTYPE>(p, c) - shift);
            }
        }
    }
    return s;
}

template <int DTYPE, int OP, bool OUT_F32 = false>
__global__ __launch_bounds__(256) void k_reduce_fp_warp(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * width;
        if constexpr (OP == 0 || OP == 1) {
            float acc = row_sum_f32<DTYPE, 32>(xp, base, width, lane);
            acc = warp_allsum_f32(acc);
            if (lane == 0) {
                if (!isfinite(acc)) {
                    acc = recompute_row_sum_or_mean_f64<DTYPE, OP>(xp, base, width);
                } else if constexpr (OP == 1) {
                    acc /= static_cast<float>(width);
                }
                store_reduce_out<DTYPE, OUT_F32>(out, row, acc);
            }
        } else if constexpr (OP == 2) {
            float m = row_minmax_f32<DTYPE, false, 32>(xp, base, width, lane);
            m = warp_allmax_fast_f32(m);
            if (lane == 0) store_reduce_out<DTYPE, OUT_F32>(out, row, m);
        } else if constexpr (OP == 3) {
            float m = row_minmax_f32<DTYPE, true, 32>(xp, base, width, lane);
            m = warp_allmin_fast_f32(m);
            if (lane == 0) store_reduce_out<DTYPE, OUT_F32>(out, row, m);
        } else {
            float m = row_minmax_f32<DTYPE, false, 32>(xp, base, width, lane);
            m = warp_allmax_fast_f32(m);
            float shift = isinf(m) ? 0.0f : m;
            float s = row_exp_sum_f32<DTYPE, 32>(xp, base, width, shift, lane);
            s = warp_allsum_f32(s);
            if (lane == 0) store_reduce_out<DTYPE, OUT_F32>(out, row, shift + ::logf(s));
        }
    }
}

template <int DTYPE, int OP, int BLOCK_THREADS, bool OUT_F32 = false>
__global__ __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS == 512 ? 2 : 1)) void k_reduce_fp_block(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    __shared__ float s_buf[NUM_WARPS];
    __shared__ float s_max; // Dedicated slot for OP == 4 max broadcast (no aliasing with s_buf).
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        if constexpr (OP == 0 || OP == 1) {
            float acc = row_sum_f32<DTYPE, BLOCK_THREADS>(xp, base, width, tid);
            acc = warp_allsum_f32(acc);
            if (lane == 0) s_buf[wid] = acc;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < NUM_WARPS) ? s_buf[lane] : 0.0f;
                v = warp_allsum_f32(v);
                if (lane == 0) {
                    if (!isfinite(v)) {
                        v = recompute_row_sum_or_mean_f64<DTYPE, OP>(xp, base, width);
                    } else if constexpr (OP == 1) {
                        v /= static_cast<float>(width);
                    }
                    store_reduce_out<DTYPE, OUT_F32>(out, row, v);
                }
            }
        } else if constexpr (OP == 2 || OP == 3) {
            constexpr bool IS_MIN = (OP == 3);
            float m = row_minmax_f32<DTYPE, IS_MIN, BLOCK_THREADS>(xp, base, width, tid);
            m = IS_MIN ? warp_allmin_fast_f32(m) : warp_allmax_fast_f32(m);
            if (lane == 0) s_buf[wid] = m;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < NUM_WARPS) ? s_buf[lane] : (IS_MIN ? CUDART_INF_F : -CUDART_INF_F);
                v = IS_MIN ? warp_allmin_fast_f32(v) : warp_allmax_fast_f32(v);
                if (lane == 0) store_reduce_out<DTYPE, OUT_F32>(out, row, v);
            }
        } else {
            float m = row_minmax_f32<DTYPE, false, BLOCK_THREADS>(xp, base, width, tid);
            m = warp_allmax_fast_f32(m);
            if (lane == 0) s_buf[wid] = m;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < NUM_WARPS) ? s_buf[lane] : -CUDART_INF_F;
                v = warp_allmax_fast_f32(v);
                if (lane == 0) s_max = v;
            }
            __syncthreads();
            float m_val = s_max;
            float shift = isinf(m_val) ? 0.0f : m_val;
            float sum = row_exp_sum_f32<DTYPE, BLOCK_THREADS>(xp, base, width, shift, tid);
            sum = warp_allsum_f32(sum);
            if (lane == 0) s_buf[wid] = sum;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < NUM_WARPS) ? s_buf[lane] : 0.0f;
                v = warp_allsum_f32(v);
                if (lane == 0) store_reduce_out<DTYPE, OUT_F32>(out, row, shift + ::logf(v));
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double warp_allsum_f64(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

static inline int full_reduce_blocks(int64_t n) {
    if (n <= 0) return 1;
    const int64_t work = (n >= 4) ? (n >> 2) : n;
    int64_t b = (work + 255) / 256;
    if (b < 1) b = 1;
    if (b > 256) b = 256;
    return static_cast<int>(b);
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_reduce_full_stage1(
    const void* __restrict__ xp, float* __restrict__ partial, int64_t n
) {
    constexpr int NUM_WARPS = 8;
    __shared__ float s_buf[NUM_WARPS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * 256 + tid;
    const int64_t gstride = static_cast<int64_t>(gridDim.x) * 256;
    float acc = 0.0f;
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp);
        if (n >= 16 && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const int64_t n4 = n >> 2;
            const int64_t tail = n4 << 2;
            const float4* p4 = reinterpret_cast<const float4*>(p);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int64_t i = gid; i < n4; i += gstride) {
                float4 v = p4[i];
                s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            }
            acc = (s0 + s1) + (s2 + s3);
            if (blockIdx.x == 0 && tail + tid < n) {
                acc += p[tail + tid];
            }
        } else {
            for (int64_t i = gid; i < n; i += gstride) acc += p[i];
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* p = static_cast<const uint16_t*>(xp);
        if (n >= 32 && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const int64_t n8 = n >> 3;
            const int64_t tail = n8 << 3;
            const uint4* p8 = reinterpret_cast<const uint4*>(p);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int64_t i = gid; i < n8; i += gstride) {
                uint4 v = p8[i];
                float a, b;
                unpack_pair_16f<IS_BF16>(v.x, a, b); s0 += a + b;
                unpack_pair_16f<IS_BF16>(v.y, a, b); s1 += a + b;
                unpack_pair_16f<IS_BF16>(v.z, a, b); s2 += a + b;
                unpack_pair_16f<IS_BF16>(v.w, a, b); s3 += a + b;
            }
            acc = (s0 + s1) + (s2 + s3);
            if (blockIdx.x == 0 && tail + tid < n) {
                acc += load_elem_f32<DTYPE>(p, tail + tid);
            }
        } else {
            for (int64_t i = gid; i < n; i += gstride) {
                acc += load_elem_f32<DTYPE>(p, i);
            }
        }
    }
    acc = warp_allsum_f32(acc);
    if (lane == 0) s_buf[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < NUM_WARPS) ? s_buf[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) partial[blockIdx.x] = v;
    }
}

template <int DTYPE, int OP, bool OUT_F32>
__global__ __launch_bounds__(256) void k_reduce_full_stage2(
    const void* __restrict__ xp, const float* __restrict__ partial,
    void* __restrict__ out, int blocks, int64_t n
) {
    constexpr int NUM_WARPS = 8;
    __shared__ double s_buf[NUM_WARPS];
    __shared__ int s_recompute;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    // Deterministic FP64 tree reduction of Stage-1 partial sums.
    double acc = (tid < blocks) ? static_cast<double>(partial[tid]) : 0.0;
    acc = warp_allsum_f64(acc);
    if (lane == 0) s_buf[wid] = acc;
    __syncthreads();
    double total = 0.0;
    if (wid == 0) {
        double v = (lane < NUM_WARPS) ? s_buf[lane] : 0.0;
        v = warp_allsum_f64(v);
        if (lane == 0) {
            total = v;
            s_recompute = isfinite(total) ? 0 : 1;
        }
    }
    __syncthreads();

    // Non-finite check BEFORE division: parallel 256-thread deterministic FP64
    // recomputation from original inputs recovers from FP32 partial overflow
    // while preserving genuine NaNs, signed infinities, and mixed infinities.
    if (s_recompute) {
        double racc = 0.0;
        for (int64_t i = tid; i < n; i += 256) {
            racc += static_cast<double>(load_elem_f32<DTYPE>(xp, i));
        }
        racc = warp_allsum_f64(racc);
        if (lane == 0) s_buf[wid] = racc;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < NUM_WARPS) ? s_buf[lane] : 0.0;
            v = warp_allsum_f64(v);
            if (lane == 0) total = v;
        }
    }

    if (tid == 0) {
        if constexpr (OP == 1) {
            total /= static_cast<double>(n);
        }
        store_reduce_out<DTYPE, OUT_F32>(out, 0, static_cast<float>(total));
    }
}

static constexpr int64_t kFullReduceOneBlockMax = 16384;

template <int DTYPE, int OP, bool OUT_F32>
__global__ __launch_bounds__(1024) void k_reduce_full_oneblock(
    const void* __restrict__ xp, void* __restrict__ out, int64_t n
) {
    constexpr int NUM_WARPS = 32;
    __shared__ float s_f32[NUM_WARPS];
    __shared__ double s_f64[NUM_WARPS];
    __shared__ int s_recompute;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp);
        if (n >= 16 && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const int64_t n4 = n >> 2;
            const int64_t tail = n4 << 2;
            const float4* p4 = reinterpret_cast<const float4*>(p);
            for (int64_t i = tid; i < n4; i += 1024) {
                float4 v = p4[i];
                acc += (v.x + v.y) + (v.z + v.w);
            }
            if (tail + tid < n) acc += p[tail + tid];
        } else {
            for (int64_t i = tid; i < n; i += 1024) acc += p[i];
        }
    } else {
        constexpr bool IS_BF16 = (DTYPE == 2);
        const uint16_t* p = static_cast<const uint16_t*>(xp);
        if (n >= 32 && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const int64_t n8 = n >> 3;
            const int64_t tail = n8 << 3;
            const uint4* p8 = reinterpret_cast<const uint4*>(p);
            for (int64_t i = tid; i < n8; i += 1024) {
                uint4 v = p8[i];
                float a, b;
                unpack_pair_16f<IS_BF16>(v.x, a, b); acc += a + b;
                unpack_pair_16f<IS_BF16>(v.y, a, b); acc += a + b;
                unpack_pair_16f<IS_BF16>(v.z, a, b); acc += a + b;
                unpack_pair_16f<IS_BF16>(v.w, a, b); acc += a + b;
            }
            if (tail + tid < n) acc += load_elem_f32<DTYPE>(p, tail + tid);
        } else {
            for (int64_t i = tid; i < n; i += 1024) {
                acc += load_elem_f32<DTYPE>(p, i);
            }
        }
    }
    acc = warp_allsum_f32(acc);
    if (lane == 0) s_f32[wid] = acc;
    __syncthreads();
    double total = 0.0;
    if (wid == 0) {
        double v = static_cast<double>(s_f32[lane]);
        v = warp_allsum_f64(v);
        if (lane == 0) {
            total = v;
            s_recompute = isfinite(total) ? 0 : 1;
        }
    }
    __syncthreads();
    if (s_recompute) {
        double racc = 0.0;
        for (int64_t i = tid; i < n; i += 1024) {
            racc += static_cast<double>(load_elem_f32<DTYPE>(xp, i));
        }
        racc = warp_allsum_f64(racc);
        if (lane == 0) s_f64[wid] = racc;
        __syncthreads();
        if (wid == 0) {
            double v = s_f64[lane];
            v = warp_allsum_f64(v);
            if (lane == 0) total = v;
        }
    }
    if (tid == 0) {
        if constexpr (OP == 1) {
            total /= static_cast<double>(n);
        }
        store_reduce_out<DTYPE, OUT_F32>(out, 0, static_cast<float>(total));
    }
}

template <int DTYPE, int OP, bool OUT_F32 = false>
static void dispatch_reduce_fp(const void* x, void* out, int64_t rows, int64_t width) {
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_reduce_fp_warp<DTYPE, OP, OUT_F32><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (rows <= 32 && width >= 4096) {
            k_reduce_fp_block<DTYPE, OP, 1024, OUT_F32><<<blocks, 1024, 0, fast_ops_stream()>>>(x, out, rows, width);
        } else if (rows <= 256 && width >= 8192) {
            k_reduce_fp_block<DTYPE, OP, 512, OUT_F32><<<blocks, 512, 0, fast_ops_stream()>>>(x, out, rows, width);
        } else {
            k_reduce_fp_block<DTYPE, OP, 256, OUT_F32><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
        }
    }
}

// ---- Strided Reductions (zero extra workspace, 100% deterministic) ----

template <typename T, bool STREAM>
__device__ __forceinline__ T ld_strided(const T* p) {
    if constexpr (STREAM) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(p);
#else
        return *p;
#endif
    } else {
        return *p;
    }
}

// Fast path for tiny dim_size (1..8) with plenty of (outer * inner) outputs:
// 1 thread per output, zero shared memory, zero block barriers.
template <int DTYPE, int OP, bool OUT_F32 = false>
__global__ __launch_bounds__(256) void k_reduce_strided_small_k(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total = outer * inner;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += step) {
        const int64_t o = idx / inner;
        const int64_t col = idx - o * inner;
        const int64_t base = o * dim_size * inner + col;
        float acc = reduce_init_f32<OP>();
        for (int64_t k = 0; k < dim_size; ++k) {
            acc = reduce_combine_f32<OP>(acc, load_elem_f32<DTYPE>(xp, base + k * inner));
        }
        if constexpr (OP == 0 || OP == 1) {
            if (!isfinite(acc)) {
                acc = recompute_strided_sum_or_mean_f64<DTYPE, OP>(xp, base, dim_size, inner);
            } else if constexpr (OP == 1) {
                acc /= static_cast<float>(dim_size);
            }
        }
        store_reduce_out<DTYPE, OUT_F32>(out, idx, acc);
    }
}

// Full-warp (TX = 32) coalesced strided reduction for any alignment & odd inner.
// Each warp loads a contiguous 32-element slice (128B for fp32, 64B for fp16/bf16)
// with 4x k-unrolling; STREAM selects L2 evict-first (__ldcs) only for large tensors.
template <int DTYPE, int OP, int TY, bool STREAM, bool OUT_F32 = false>
__global__ __launch_bounds__(32 * TY, (TY == 16 ? 2 : 1)) void k_reduce_strided_fp_32(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    __shared__ float s[TY][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t col_tiles = (inner + 31) >> 5;
    const int64_t total_tiles = outer * col_tiles;
    const int64_t stride_o = dim_size * inner;
    const int64_t step1 = static_cast<int64_t>(TY) * inner;
    const int64_t step2 = step1 * 2;
    const int64_t step3 = step1 * 3;
    const int64_t step4 = step1 * 4;
    const int64_t k_stride4 = static_cast<int64_t>(TY) * 4;
    const int64_t k_lim4 = dim_size - static_cast<int64_t>(TY) * 3;

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int64_t o = tile / col_tiles;
        const int64_t col = ((tile - o * col_tiles) << 5) + tx;
        float acc = reduce_init_f32<OP>();
        if (col < inner) {
            int64_t k = ty;
            if constexpr (DTYPE == 0) {
                const float* ptr = static_cast<const float*>(xp) + o * stride_o + col + k * inner;
                for (; k < k_lim4; k += k_stride4) {
                    float v0 = ld_strided<float, STREAM>(ptr);
                    float v1 = ld_strided<float, STREAM>(ptr + step1);
                    float v2 = ld_strided<float, STREAM>(ptr + step2);
                    float v3 = ld_strided<float, STREAM>(ptr + step3);
                    ptr += step4;
                    acc = reduce_combine_f32<OP>(
                        acc, reduce_combine_f32<OP>(
                            reduce_combine_f32<OP>(v0, v1),
                            reduce_combine_f32<OP>(v2, v3)));
                }
                for (; k < dim_size; k += TY) {
                    acc = reduce_combine_f32<OP>(acc, ld_strided<float, STREAM>(ptr));
                    ptr += step1;
                }
            } else {
                const uint16_t* ptr = static_cast<const uint16_t*>(xp) + o * stride_o + col + k * inner;
                auto cvt = [](uint16_t b) -> float {
                    if constexpr (DTYPE == 1) return fp16_bits_to_f32(b);
                    else return bf16_bits_to_f32(b);
                };
                for (; k < k_lim4; k += k_stride4) {
                    float v0 = cvt(ld_strided<uint16_t, STREAM>(ptr));
                    float v1 = cvt(ld_strided<uint16_t, STREAM>(ptr + step1));
                    float v2 = cvt(ld_strided<uint16_t, STREAM>(ptr + step2));
                    float v3 = cvt(ld_strided<uint16_t, STREAM>(ptr + step3));
                    ptr += step4;
                    acc = reduce_combine_f32<OP>(
                        acc, reduce_combine_f32<OP>(
                            reduce_combine_f32<OP>(v0, v1),
                            reduce_combine_f32<OP>(v2, v3)));
                }
                for (; k < dim_size; k += TY) {
                    acc = reduce_combine_f32<OP>(acc, cvt(ld_strided<uint16_t, STREAM>(ptr)));
                    ptr += step1;
                }
            }
        }
        s[ty][tx] = acc;
        __syncthreads();
        if (ty == 0 && col < inner) {
            float res = s[0][tx];
            #pragma unroll
            for (int w = 1; w < TY; ++w) {
                res = reduce_combine_f32<OP>(res, s[w][tx]);
            }
            if constexpr (OP == 0 || OP == 1) {
                if (!isfinite(res)) {
                    res = recompute_strided_sum_or_mean_f64<DTYPE, OP>(xp, o * stride_o + col, dim_size, inner);
                } else if constexpr (OP == 1) {
                    res /= static_cast<float>(dim_size);
                }
            }
            store_reduce_out<DTYPE, OUT_F32>(out, o * inner + col, res);
        }
        __syncthreads();
    }
}

// Vectorized float2 full-warp (TX = 32 -> 64 floats = 256B = 2 full cache lines per warp)
// strided reduction for aligned wide even inner (FP32).
template <int OP, int TY, bool STREAM>
__global__ __launch_bounds__(32 * TY, (TY == 16 ? 2 : 1)) void k_reduce_strided_f32_32_vec2(
    const float2* __restrict__ xp2, float2* __restrict__ out2,
    int64_t outer, int64_t dim_size, int64_t inner2
) {
    __shared__ float s0[TY][33];
    __shared__ float s1[TY][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t col_tiles = (inner2 + 31) >> 5;
    const int64_t total_tiles = outer * col_tiles;
    const int64_t stride_o = dim_size * inner2;
    const int64_t step1 = static_cast<int64_t>(TY) * inner2;
    const int64_t step2 = step1 * 2;
    const int64_t step3 = step1 * 3;
    const int64_t step4 = step1 * 4;
    const int64_t k_stride4 = static_cast<int64_t>(TY) * 4;
    const int64_t k_lim4 = dim_size - static_cast<int64_t>(TY) * 3;

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int64_t o = tile / col_tiles;
        const int64_t col2 = ((tile - o * col_tiles) << 5) + tx;
        float a0 = reduce_init_f32<OP>();
        float a1 = a0;
        if (col2 < inner2) {
            int64_t k = ty;
            const float2* ptr = xp2 + o * stride_o + col2 + k * inner2;
            for (; k < k_lim4; k += k_stride4) {
                float2 v0 = ld_strided<float2, STREAM>(ptr);
                float2 v1 = ld_strided<float2, STREAM>(ptr + step1);
                float2 v2 = ld_strided<float2, STREAM>(ptr + step2);
                float2 v3 = ld_strided<float2, STREAM>(ptr + step3);
                ptr += step4;
                a0 = reduce_combine_f32<OP>(
                    a0, reduce_combine_f32<OP>(
                        reduce_combine_f32<OP>(v0.x, v1.x),
                        reduce_combine_f32<OP>(v2.x, v3.x)));
                a1 = reduce_combine_f32<OP>(
                    a1, reduce_combine_f32<OP>(
                        reduce_combine_f32<OP>(v0.y, v1.y),
                        reduce_combine_f32<OP>(v2.y, v3.y)));
            }
            for (; k < dim_size; k += TY) {
                float2 v0 = ld_strided<float2, STREAM>(ptr);
                ptr += step1;
                a0 = reduce_combine_f32<OP>(a0, v0.x);
                a1 = reduce_combine_f32<OP>(a1, v0.y);
            }
        }
        s0[ty][tx] = a0;
        s1[ty][tx] = a1;
        __syncthreads();
        if (ty == 0 && col2 < inner2) {
            float r0 = s0[0][tx];
            float r1 = s1[0][tx];
            #pragma unroll
            for (int w = 1; w < TY; ++w) {
                r0 = reduce_combine_f32<OP>(r0, s0[w][tx]);
                r1 = reduce_combine_f32<OP>(r1, s1[w][tx]);
            }
            if constexpr (OP == 0 || OP == 1) {
                const int64_t inner_elem = inner2 << 1;
                const int64_t base_elem = (o * stride_o + col2) << 1;
                if (!isfinite(r0)) {
                    r0 = recompute_strided_sum_or_mean_f64<0, OP>(xp2, base_elem, dim_size, inner_elem);
                } else if constexpr (OP == 1) {
                    r0 /= static_cast<float>(dim_size);
                }
                if (!isfinite(r1)) {
                    r1 = recompute_strided_sum_or_mean_f64<0, OP>(xp2, base_elem + 1, dim_size, inner_elem);
                } else if constexpr (OP == 1) {
                    r1 /= static_cast<float>(dim_size);
                }
            }
            out2[o * inner2 + col2] = make_float2(r0, r1);
        }
        __syncthreads();
    }
}

// Vectorized float4 full-warp (TX = 32 -> 128 floats = 512B = 4 cache lines per warp)
// strided reduction for 16B-aligned wide multiple-of-4 inner (FP32).
template <int OP, int TY, bool STREAM>
__global__ __launch_bounds__(32 * TY, (TY == 16 ? 2 : 1)) void k_reduce_strided_f32_32_vec4(
    const float4* __restrict__ xp4, float4* __restrict__ out4,
    int64_t outer, int64_t dim_size, int64_t inner4
) {
    __shared__ float s0[TY][33];
    __shared__ float s1[TY][33];
    __shared__ float s2[TY][33];
    __shared__ float s3[TY][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t col_tiles = (inner4 + 31) >> 5;
    const int64_t total_tiles = outer * col_tiles;
    const int64_t stride_o = dim_size * inner4;
    const int64_t step1 = static_cast<int64_t>(TY) * inner4;
    const int64_t step2 = step1 * 2;
    const int64_t step3 = step1 * 3;
    const int64_t step4 = step1 * 4;
    const int64_t k_stride4 = static_cast<int64_t>(TY) * 4;
    const int64_t k_lim4 = dim_size - static_cast<int64_t>(TY) * 3;

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int64_t o = tile / col_tiles;
        const int64_t col4 = ((tile - o * col_tiles) << 5) + tx;
        float a0 = reduce_init_f32<OP>();
        float a1 = a0, a2 = a0, a3 = a0;
        if (col4 < inner4) {
            int64_t k = ty;
            const float4* ptr = xp4 + o * stride_o + col4 + k * inner4;
            for (; k < k_lim4; k += k_stride4) {
                float4 v0 = ld_strided<float4, STREAM>(ptr);
                float4 v1 = ld_strided<float4, STREAM>(ptr + step1);
                float4 v2 = ld_strided<float4, STREAM>(ptr + step2);
                float4 v3 = ld_strided<float4, STREAM>(ptr + step3);
                ptr += step4;
                a0 = reduce_combine_f32<OP>(a0, reduce_combine_f32<OP>(
                    reduce_combine_f32<OP>(v0.x, v1.x), reduce_combine_f32<OP>(v2.x, v3.x)));
                a1 = reduce_combine_f32<OP>(a1, reduce_combine_f32<OP>(
                    reduce_combine_f32<OP>(v0.y, v1.y), reduce_combine_f32<OP>(v2.y, v3.y)));
                a2 = reduce_combine_f32<OP>(a2, reduce_combine_f32<OP>(
                    reduce_combine_f32<OP>(v0.z, v1.z), reduce_combine_f32<OP>(v2.z, v3.z)));
                a3 = reduce_combine_f32<OP>(a3, reduce_combine_f32<OP>(
                    reduce_combine_f32<OP>(v0.w, v1.w), reduce_combine_f32<OP>(v2.w, v3.w)));
            }
            for (; k < dim_size; k += TY) {
                float4 v0 = ld_strided<float4, STREAM>(ptr);
                ptr += step1;
                a0 = reduce_combine_f32<OP>(a0, v0.x);
                a1 = reduce_combine_f32<OP>(a1, v0.y);
                a2 = reduce_combine_f32<OP>(a2, v0.z);
                a3 = reduce_combine_f32<OP>(a3, v0.w);
            }
        }
        s0[ty][tx] = a0;
        s1[ty][tx] = a1;
        s2[ty][tx] = a2;
        s3[ty][tx] = a3;
        __syncthreads();
        if (ty == 0 && col4 < inner4) {
            float r0 = s0[0][tx], r1 = s1[0][tx], r2 = s2[0][tx], r3 = s3[0][tx];
            #pragma unroll
            for (int w = 1; w < TY; ++w) {
                r0 = reduce_combine_f32<OP>(r0, s0[w][tx]);
                r1 = reduce_combine_f32<OP>(r1, s1[w][tx]);
                r2 = reduce_combine_f32<OP>(r2, s2[w][tx]);
                r3 = reduce_combine_f32<OP>(r3, s3[w][tx]);
            }
            if constexpr (OP == 0 || OP == 1) {
                const int64_t inner_elem = inner4 << 2;
                const int64_t base_elem = (o * stride_o + col4) << 2;
                if (!isfinite(r0)) r0 = recompute_strided_sum_or_mean_f64<0, OP>(xp4, base_elem, dim_size, inner_elem);
                else if constexpr (OP == 1) r0 /= static_cast<float>(dim_size);
                if (!isfinite(r1)) r1 = recompute_strided_sum_or_mean_f64<0, OP>(xp4, base_elem + 1, dim_size, inner_elem);
                else if constexpr (OP == 1) r1 /= static_cast<float>(dim_size);
                if (!isfinite(r2)) r2 = recompute_strided_sum_or_mean_f64<0, OP>(xp4, base_elem + 2, dim_size, inner_elem);
                else if constexpr (OP == 1) r2 /= static_cast<float>(dim_size);
                if (!isfinite(r3)) r3 = recompute_strided_sum_or_mean_f64<0, OP>(xp4, base_elem + 3, dim_size, inner_elem);
                else if constexpr (OP == 1) r3 /= static_cast<float>(dim_size);
            }
            out4[o * inner4 + col4] = make_float4(r0, r1, r2, r3);
        }
        __syncthreads();
    }
}

// Vectorized 16-bit pair (uint32_t = 2x fp16/bf16) full-warp (TX = 32 -> 64 elems = 128B full cache line)
// strided reduction for aligned even inner. Accumulates in fp32 using fast hardware fadd / max.NaN.f32 / min.NaN.f32.
template <int DTYPE, int OP, int TY, bool STREAM, bool OUT_F32 = false>
__global__ __launch_bounds__(32 * TY, (TY == 16 ? 2 : 1)) void k_reduce_strided_16f_32_vec2(
    const uint32_t* __restrict__ xp2, void* __restrict__ out,
    int64_t outer, int64_t dim_size, int64_t inner2
) {
    constexpr bool IS_BF16 = (DTYPE == 2);
    __shared__ float s0[TY][33];
    __shared__ float s1[TY][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t col_tiles = (inner2 + 31) >> 5;
    const int64_t total_tiles = outer * col_tiles;
    const int64_t stride_o = dim_size * inner2;
    const int64_t step1 = static_cast<int64_t>(TY) * inner2;
    const int64_t step2 = step1 * 2;
    const int64_t step3 = step1 * 3;
    const int64_t step4 = step1 * 4;
    const int64_t k_stride4 = static_cast<int64_t>(TY) * 4;
    const int64_t k_lim4 = dim_size - static_cast<int64_t>(TY) * 3;

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int64_t o = tile / col_tiles;
        const int64_t col2 = ((tile - o * col_tiles) << 5) + tx;
        float a0 = reduce_init_f32<OP>();
        float a1 = a0;
        if (col2 < inner2) {
            int64_t k = ty;
            const uint32_t* ptr = xp2 + o * stride_o + col2 + k * inner2;
            for (; k < k_lim4; k += k_stride4) {
                uint32_t u0 = ld_strided<uint32_t, STREAM>(ptr);
                uint32_t u1 = ld_strided<uint32_t, STREAM>(ptr + step1);
                uint32_t u2 = ld_strided<uint32_t, STREAM>(ptr + step2);
                uint32_t u3 = ld_strided<uint32_t, STREAM>(ptr + step3);
                ptr += step4;
                float x0, y0, x1, y1, x2, y2, x3, y3;
                unpack_pair_16f<IS_BF16>(u0, x0, y0);
                unpack_pair_16f<IS_BF16>(u1, x1, y1);
                unpack_pair_16f<IS_BF16>(u2, x2, y2);
                unpack_pair_16f<IS_BF16>(u3, x3, y3);
                a0 = reduce_combine_f32<OP>(
                    a0, reduce_combine_f32<OP>(
                        reduce_combine_f32<OP>(x0, x1),
                        reduce_combine_f32<OP>(x2, x3)));
                a1 = reduce_combine_f32<OP>(
                    a1, reduce_combine_f32<OP>(
                        reduce_combine_f32<OP>(y0, y1),
                        reduce_combine_f32<OP>(y2, y3)));
            }
            for (; k < dim_size; k += TY) {
                float x0, y0;
                unpack_pair_16f<IS_BF16>(ld_strided<uint32_t, STREAM>(ptr), x0, y0);
                ptr += step1;
                a0 = reduce_combine_f32<OP>(a0, x0);
                a1 = reduce_combine_f32<OP>(a1, y0);
            }
        }
        s0[ty][tx] = a0;
        s1[ty][tx] = a1;
        __syncthreads();
        if (ty == 0 && col2 < inner2) {
            float r0 = s0[0][tx];
            float r1 = s1[0][tx];
            #pragma unroll
            for (int w = 1; w < TY; ++w) {
                r0 = reduce_combine_f32<OP>(r0, s0[w][tx]);
                r1 = reduce_combine_f32<OP>(r1, s1[w][tx]);
            }
            if constexpr (OP == 0 || OP == 1) {
                const int64_t inner_elem = inner2 << 1;
                const int64_t base_elem = (o * stride_o + col2) << 1;
                if (!isfinite(r0)) {
                    r0 = recompute_strided_sum_or_mean_f64<DTYPE, OP>(xp2, base_elem, dim_size, inner_elem);
                } else if constexpr (OP == 1) {
                    r0 /= static_cast<float>(dim_size);
                }
                if (!isfinite(r1)) {
                    r1 = recompute_strided_sum_or_mean_f64<DTYPE, OP>(xp2, base_elem + 1, dim_size, inner_elem);
                } else if constexpr (OP == 1) {
                    r1 /= static_cast<float>(dim_size);
                }
            }
            if constexpr (OUT_F32) {
                float* out_f = static_cast<float*>(out);
                const int64_t out_base = (o * inner2 + col2) << 1;
                out_f[out_base] = r0;
                out_f[out_base + 1] = r1;
            } else {
                static_cast<uint32_t*>(out)[o * inner2 + col2] = pack_pair_16f<IS_BF16>(r0, r1);
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, int OP, bool OUT_F32 = false>
static void dispatch_reduce_strided_fp_op(
    const void* x, void* out, int64_t outer, int64_t dim_size, int64_t inner
) {
    // 1. Tiny dim_size with ample outer*inner parallelism -> 1 thread per output, zero sync.
    if (dim_size <= 8 && outer * inner >= 4096) {
        int blocks = grid_blocks(outer * inner, 256);
        k_reduce_strided_small_k<DTYPE, OP, OUT_F32><<<blocks, 256, 0, fast_ops_stream()>>>(
            x, out, outer, dim_size, inner);
        return;
    }

    // Use L2 evict-first streaming loads (__ldcs) only when the input exceeds 32 MiB,
    // preserving L2 residency for small/medium tensors reused by immediately following ops.
    constexpr int64_t elem_bytes = (DTYPE == 0) ? 4 : 2;
    const bool use_stream = (static_cast<double>(outer) * static_cast<double>(dim_size) * static_cast<double>(inner) * static_cast<double>(elem_bytes)) > static_cast<double>(32LL << 20);

    if constexpr (DTYPE == 0) {
        const bool can_vec4 = (inner >= 128) && ((inner & 3) == 0)
            && is_aligned16(x) && is_aligned16(out);
        int64_t inner4 = inner >> 2;
        int64_t tiles_v4 = outer * ((inner4 + 31) >> 5);
        if (can_vec4 && tiles_v4 >= 128 && dim_size >= 128) {
            int blocks = static_cast<int>(std::min<int64_t>(tiles_v4, 65535));
            const float4* xp4 = static_cast<const float4*>(x);
            float4* out4 = static_cast<float4*>(out);
            if (use_stream) {
                k_reduce_strided_f32_32_vec4<OP, 16, true><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    xp4, out4, outer, dim_size, inner4);
            } else {
                k_reduce_strided_f32_32_vec4<OP, 16, false><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    xp4, out4, outer, dim_size, inner4);
            }
            return;
        }
        // Aligned wide even inner: TX=32 float2 (256B = 2 full cache lines per warp) beats 128B on wide rows.
        const bool can_vec2 = (inner >= 64) && ((inner & 1) == 0)
            && ((reinterpret_cast<uintptr_t>(x) & 7u) == 0u)
            && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
        int64_t inner2 = inner >> 1;
        int64_t tiles_v2 = outer * ((inner2 + 31) >> 5);
        if (can_vec2 && tiles_v2 >= 64 && dim_size >= 128) {
            int blocks = static_cast<int>(std::min<int64_t>(tiles_v2, 65535));
            const float2* xp2 = static_cast<const float2*>(x);
            float2* out2 = static_cast<float2*>(out);
            if (use_stream) {
                k_reduce_strided_f32_32_vec2<OP, 16, true><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    xp2, out2, outer, dim_size, inner2);
            } else {
                k_reduce_strided_f32_32_vec2<OP, 16, false><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    xp2, out2, outer, dim_size, inner2);
            }
            return;
        }
        // Full 128B cache-line TX=32 path (works for any alignment & odd inner).
        int64_t total_tiles = outer * ((inner + 31) >> 5);
        int blocks = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
        if (dim_size <= 32) {
            k_reduce_strided_fp_32<0, OP, 8, false, false><<<blocks, dim3(32, 8), 0, fast_ops_stream()>>>(
                x, out, outer, dim_size, inner);
        } else if (total_tiles <= 64 && dim_size >= 256) {
            if (use_stream) {
                k_reduce_strided_fp_32<0, OP, 32, true, false><<<blocks, dim3(32, 32), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            } else {
                k_reduce_strided_fp_32<0, OP, 32, false, false><<<blocks, dim3(32, 32), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            }
        } else {
            if (use_stream) {
                k_reduce_strided_fp_32<0, OP, 16, true, false><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            } else {
                k_reduce_strided_fp_32<0, OP, 16, false, false><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            }
        }
    } else {
        // Aligned even inner: TX=32 uint32_t pairs (64 elems = 128B full cache line per warp).
        const bool can_vec2 = (inner >= 32) && ((inner & 1) == 0)
            && ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u)
            && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
        if (can_vec2) {
            int64_t inner2 = inner >> 1;
            int64_t total_tiles = outer * ((inner2 + 31) >> 5);
            int blocks = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
            const uint32_t* xp2 = static_cast<const uint32_t*>(x);
            if (dim_size <= 32) {
                k_reduce_strided_16f_32_vec2<DTYPE, OP, 8, false, OUT_F32><<<blocks, dim3(32, 8), 0, fast_ops_stream()>>>(
                    xp2, out, outer, dim_size, inner2);
            } else if (total_tiles <= 32 && dim_size >= 256) {
                if (use_stream) {
                    k_reduce_strided_16f_32_vec2<DTYPE, OP, 32, true, OUT_F32><<<blocks, dim3(32, 32), 0, fast_ops_stream()>>>(
                        xp2, out, outer, dim_size, inner2);
                } else {
                    k_reduce_strided_16f_32_vec2<DTYPE, OP, 32, false, OUT_F32><<<blocks, dim3(32, 32), 0, fast_ops_stream()>>>(
                        xp2, out, outer, dim_size, inner2);
                }
            } else {
                if (use_stream) {
                    k_reduce_strided_16f_32_vec2<DTYPE, OP, 16, true, OUT_F32><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                        xp2, out, outer, dim_size, inner2);
                } else {
                    k_reduce_strided_16f_32_vec2<DTYPE, OP, 16, false, OUT_F32><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                        xp2, out, outer, dim_size, inner2);
                }
            }
            return;
        }
        // Odd/small/unaligned inner: TX=32 scalar with 4x unroll.
        int64_t total_tiles = outer * ((inner + 31) >> 5);
        int blocks = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
        if (dim_size <= 32) {
            k_reduce_strided_fp_32<DTYPE, OP, 8, false, OUT_F32><<<blocks, dim3(32, 8), 0, fast_ops_stream()>>>(
                x, out, outer, dim_size, inner);
        } else if (total_tiles <= 64 && dim_size >= 256) {
            if (use_stream) {
                k_reduce_strided_fp_32<DTYPE, OP, 32, true, OUT_F32><<<blocks, dim3(32, 32), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            } else {
                k_reduce_strided_fp_32<DTYPE, OP, 32, false, OUT_F32><<<blocks, dim3(32, 32), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            }
        } else {
            if (use_stream) {
                k_reduce_strided_fp_32<DTYPE, OP, 16, true, OUT_F32><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            } else {
                k_reduce_strided_fp_32<DTYPE, OP, 16, false, OUT_F32><<<blocks, dim3(32, 16), 0, fast_ops_stream()>>>(
                    x, out, outer, dim_size, inner);
            }
        }
    }
}

template <int DTYPE>
static void dispatch_reduce_strided_fp(
    const void* x, void* out, int64_t outer, int64_t dim_size, int64_t inner, int op
) {
    switch (op) {
        case 0: dispatch_reduce_strided_fp_op<DTYPE, 0>(x, out, outer, dim_size, inner); break;
        case 1: dispatch_reduce_strided_fp_op<DTYPE, 1>(x, out, outer, dim_size, inner); break;
        case 2: dispatch_reduce_strided_fp_op<DTYPE, 2>(x, out, outer, dim_size, inner); break;
        case 3: dispatch_reduce_strided_fp_op<DTYPE, 3>(x, out, outer, dim_size, inner); break;
        default: break;
    }
}

template <typename InT, typename OutT, int OP>
__global__ __launch_bounds__(256) void k_reduce_int_warp(
    const InT* __restrict__ xp, OutT* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const InT* r = xp + row * width;
        if constexpr (OP == 0) {
            uint64_t acc = 0;
            auto add_sext = [&acc](int64_t val) {
                acc += static_cast<uint64_t>(val);
            };
            if constexpr (sizeof(InT) == 4) {
                if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
                    int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
                    int64_t lead = mis ? (4 - mis) : 0;
                    int64_t n4 = (width - lead) >> 2;
                    int64_t tail = lead + (n4 << 2);
                    if (lane < lead) add_sext(static_cast<int64_t>(r[lane]));
                    const int4* p4 = reinterpret_cast<const int4*>(r + lead);
                    for (int64_t c = lane; c < n4; c += 32) {
                        int4 v = p4[c];
                        acc += static_cast<uint64_t>(static_cast<int64_t>(v.x))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.y))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.z))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.w));
                    }
                    if (tail + lane < width) add_sext(static_cast<int64_t>(r[tail + lane]));
                } else {
                    for (int64_t c = lane; c < width; c += 32) add_sext(static_cast<int64_t>(r[c]));
                }
            } else {
                if (width >= 4 && (reinterpret_cast<uintptr_t>(r) & 7u) == 0u) {
                    int64_t lead = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 3) & 1u);
                    int64_t n2 = (width - lead) >> 1;
                    int64_t tail = lead + (n2 << 1);
                    if (lane < lead) add_sext(static_cast<int64_t>(r[lane]));
                    const longlong2* p2 = reinterpret_cast<const longlong2*>(r + lead);
                    for (int64_t c = lane; c < n2; c += 32) {
                        longlong2 v = p2[c];
                        acc += static_cast<uint64_t>(static_cast<int64_t>(v.x))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.y));
                    }
                    if (tail + lane < width) add_sext(static_cast<int64_t>(r[tail + lane]));
                } else {
                    for (int64_t c = lane; c < width; c += 32) add_sext(static_cast<int64_t>(r[c]));
                }
            }
            acc = warp_allsum_u64(acc);
            if (lane == 0) out[row] = static_cast<OutT>(acc);
        } else {
            bool has = false;
            long long best = 0;
            auto upd = [&](long long v) {
                if (!has || (OP == 2 ? (v > best) : (v < best))) { best = v; has = true; }
            };
            if constexpr (sizeof(InT) == 4) {
                if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
                    int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
                    int64_t lead = mis ? (4 - mis) : 0;
                    int64_t n4 = (width - lead) >> 2;
                    int64_t tail = lead + (n4 << 2);
                    if (lane < lead) upd(static_cast<long long>(r[lane]));
                    const int4* p4 = reinterpret_cast<const int4*>(r + lead);
                    for (int64_t c = lane; c < n4; c += 32) {
                        int4 v = p4[c];
                        upd(static_cast<long long>(v.x));
                        upd(static_cast<long long>(v.y));
                        upd(static_cast<long long>(v.z));
                        upd(static_cast<long long>(v.w));
                    }
                    if (tail + lane < width) upd(static_cast<long long>(r[tail + lane]));
                } else {
                    for (int64_t c = lane; c < width; c += 32) upd(static_cast<long long>(r[c]));
                }
            } else {
                for (int64_t c = lane; c < width; c += 32) upd(static_cast<long long>(r[c]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                long long ob = __shfl_xor_sync(0xffffffffu, best, o);
                int oh = __shfl_xor_sync(0xffffffffu, has ? 1 : 0, o);
                if (oh && (!has || (OP == 2 ? (ob > best) : (ob < best)))) { best = ob; has = true; }
            }
            if (lane == 0) out[row] = static_cast<OutT>(best);
        }
    }
}

template <typename InT, typename OutT, int OP>
__global__ __launch_bounds__(256) void k_reduce_int_block(
    const InT* __restrict__ xp, OutT* __restrict__ out, int64_t rows, int64_t width
) {
    __shared__ unsigned long long s_sum[8];
    __shared__ long long s_val[8];
    __shared__ int s_has[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const InT* r = xp + row * width;
        if constexpr (OP == 0) {
            uint64_t acc = 0;
            if constexpr (sizeof(InT) == 4) {
                if (width >= 16 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
                    int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
                    int64_t lead = mis ? (4 - mis) : 0;
                    int64_t n4 = (width - lead) >> 2;
                    int64_t tail = lead + (n4 << 2);
                    if (tid < lead) acc += static_cast<uint64_t>(static_cast<int64_t>(r[tid]));
                    const int4* p4 = reinterpret_cast<const int4*>(r + lead);
                    for (int64_t c = tid; c < n4; c += 256) {
                        int4 v = p4[c];
                        acc += static_cast<uint64_t>(static_cast<int64_t>(v.x))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.y))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.z))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.w));
                    }
                    if (tail + tid < width) acc += static_cast<uint64_t>(static_cast<int64_t>(r[tail + tid]));
                } else {
                    for (int64_t c = tid; c < width; c += 256)
                        acc += static_cast<uint64_t>(static_cast<int64_t>(r[c]));
                }
            } else {
                if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 7u) == 0u) {
                    int64_t lead = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 3) & 1u);
                    int64_t n2 = (width - lead) >> 1;
                    int64_t tail = lead + (n2 << 1);
                    if (tid < lead) acc += static_cast<uint64_t>(static_cast<int64_t>(r[tid]));
                    const longlong2* p2 = reinterpret_cast<const longlong2*>(r + lead);
                    for (int64_t c = tid; c < n2; c += 256) {
                        longlong2 v = p2[c];
                        acc += static_cast<uint64_t>(static_cast<int64_t>(v.x))
                             + static_cast<uint64_t>(static_cast<int64_t>(v.y));
                    }
                    if (tail + tid < width) acc += static_cast<uint64_t>(static_cast<int64_t>(r[tail + tid]));
                } else {
                    for (int64_t c = tid; c < width; c += 256)
                        acc += static_cast<uint64_t>(static_cast<int64_t>(r[c]));
                }
            }
            acc = warp_allsum_u64(acc);
            if (lane == 0) s_sum[wid] = static_cast<unsigned long long>(acc);
            __syncthreads();
            if (wid == 0) {
                unsigned long long v = (lane < 8) ? s_sum[lane] : 0ULL;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
                if (lane == 0) out[row] = static_cast<OutT>(v);
            }
        } else {
            bool has = false;
            long long best = 0;
            auto upd = [&](long long v) {
                if (!has || (OP == 2 ? (v > best) : (v < best))) { best = v; has = true; }
            };
            if constexpr (sizeof(InT) == 4) {
                if (width >= 16 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
                    int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
                    int64_t lead = mis ? (4 - mis) : 0;
                    int64_t n4 = (width - lead) >> 2;
                    int64_t tail = lead + (n4 << 2);
                    if (tid < lead) upd(static_cast<long long>(r[tid]));
                    const int4* p4 = reinterpret_cast<const int4*>(r + lead);
                    for (int64_t c = tid; c < n4; c += 256) {
                        int4 v = p4[c];
                        upd(static_cast<long long>(v.x));
                        upd(static_cast<long long>(v.y));
                        upd(static_cast<long long>(v.z));
                        upd(static_cast<long long>(v.w));
                    }
                    if (tail + tid < width) upd(static_cast<long long>(r[tail + tid]));
                } else {
                    for (int64_t c = tid; c < width; c += 256) upd(static_cast<long long>(r[c]));
                }
            } else {
                for (int64_t c = tid; c < width; c += 256) upd(static_cast<long long>(r[c]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                long long ob = __shfl_xor_sync(0xffffffffu, best, o);
                int oh = __shfl_xor_sync(0xffffffffu, has ? 1 : 0, o);
                if (oh && (!has || (OP == 2 ? (ob > best) : (ob < best)))) { best = ob; has = true; }
            }
            if (lane == 0) { s_val[wid] = best; s_has[wid] = has ? 1 : 0; }
            __syncthreads();
            if (wid == 0) {
                long long bv = (lane < 8) ? s_val[lane] : 0LL;
                int bh = (lane < 8) ? s_has[lane] : 0;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    long long ob = __shfl_xor_sync(0xffffffffu, bv, o);
                    int oh = __shfl_xor_sync(0xffffffffu, bh, o);
                    if (oh && (!bh || (OP == 2 ? (ob > bv) : (ob < bv)))) { bv = ob; bh = 1; }
                }
                if (lane == 0) out[row] = static_cast<OutT>(bv);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int DTYPE>
__device__ __forceinline__ int is_elem_nz(const void* xp, int64_t idx) {
    if constexpr (DTYPE == 0) return static_cast<const float*>(xp)[idx] != 0.0f ? 1 : 0;
    else if constexpr (DTYPE == 1 || DTYPE == 2) return (static_cast<const uint16_t*>(xp)[idx] & 0x7fffu) != 0u ? 1 : 0;
    else if constexpr (DTYPE == 3) return static_cast<const int32_t*>(xp)[idx] != 0 ? 1 : 0;
    else if constexpr (DTYPE == 4) return static_cast<const int64_t*>(xp)[idx] != 0 ? 1 : 0;
    else return static_cast<const uint8_t*>(xp)[idx] != 0 ? 1 : 0;
}

__device__ __forceinline__ int swar_has_zero_byte(uint32_t w) {
    return (((w - 0x01010101u) & ~w & 0x80808080u) != 0u) ? 1 : 0;
}

__device__ __forceinline__ int swar_popc_nz_bytes(uint32_t w) {
    uint32_t nz = (((w & 0x7f7f7f7fu) + 0x7f7f7f7fu) | w) & 0x80808080u;
    return __popc(nz);
}

template <int DTYPE, int OP, int STRIDE>
__device__ __forceinline__ int64_t row_bool_or_cnz(
    const void* __restrict__ xp, int64_t base, int64_t width, int idx
) {
    if constexpr (DTYPE == 5) {
        const uint8_t* p = static_cast<const uint8_t*>(xp) + base;
        if (width >= 32) {
            int64_t mis = static_cast<int64_t>(reinterpret_cast<uintptr_t>(p) & 15u);
            int64_t lead = mis ? (16 - mis) : 0;
            int64_t n16 = (width - lead) >> 4;
            int64_t tail = lead + (n16 << 4);
            const uint4* p16 = reinterpret_cast<const uint4*>(p + lead);
            if constexpr (OP == 5) {
                if (idx < lead && p[idx] != 0u) return 1;
                for (int64_t c = idx; c < n16; c += STRIDE) {
                    uint4 v = p16[c];
                    if ((v.x | v.y | v.z | v.w) != 0u) return 1;
                }
                if (tail + idx < width && p[tail + idx] != 0u) return 1;
                return 0;
            } else if constexpr (OP == 6) {
                if (idx < lead && p[idx] == 0u) return 1;
                for (int64_t c = idx; c < n16; c += STRIDE) {
                    uint4 v = p16[c];
                    if (swar_has_zero_byte(v.x) | swar_has_zero_byte(v.y)
                        | swar_has_zero_byte(v.z) | swar_has_zero_byte(v.w)) return 1;
                }
                if (tail + idx < width && p[tail + idx] == 0u) return 1;
                return 0;
            } else {
                int64_t cnt = (idx < lead && p[idx] != 0u) ? 1 : 0;
                for (int64_t c = idx; c < n16; c += STRIDE) {
                    uint4 v = p16[c];
                    cnt += swar_popc_nz_bytes(v.x) + swar_popc_nz_bytes(v.y)
                         + swar_popc_nz_bytes(v.z) + swar_popc_nz_bytes(v.w);
                }
                if (tail + idx < width && p[tail + idx] != 0u) cnt += 1;
                return cnt;
            }
        }
    } else if constexpr (DTYPE == 1 || DTYPE == 2) {
        const uint16_t* p = static_cast<const uint16_t*>(xp) + base;
        if (width >= 16 && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 1) & 7u);
            int64_t lead = mis ? (8 - mis) : 0;
            int64_t n8 = (width - lead) >> 3;
            int64_t tail = lead + (n8 << 3);
            const uint4* p8 = reinterpret_cast<const uint4*>(p + lead);
            if constexpr (OP == 5) {
                if (idx < lead && (p[idx] & 0x7fffu) != 0u) return 1;
                for (int64_t c = idx; c < n8; c += STRIDE) {
                    uint4 v = p8[c];
                    if (((v.x | v.y | v.z | v.w) & 0x7fff7fffu) != 0u) return 1;
                }
                if (tail + idx < width && (p[tail + idx] & 0x7fffu) != 0u) return 1;
                return 0;
            } else if constexpr (OP == 6) {
                if (idx < lead && (p[idx] & 0x7fffu) == 0u) return 1;
                auto has_z2 = [](uint32_t u) -> int {
                    return ((u & 0x00007fffu) == 0u || (u & 0x7fff0000u) == 0u) ? 1 : 0;
                };
                for (int64_t c = idx; c < n8; c += STRIDE) {
                    uint4 v = p8[c];
                    if (has_z2(v.x) | has_z2(v.y) | has_z2(v.z) | has_z2(v.w)) return 1;
                }
                if (tail + idx < width && (p[tail + idx] & 0x7fffu) == 0u) return 1;
                return 0;
            } else {
                int64_t cnt = (idx < lead && (p[idx] & 0x7fffu) != 0u) ? 1 : 0;
                auto nz2 = [](uint32_t u) -> int {
                    return (((u & 0x00007fffu) != 0u) ? 1 : 0) + (((u & 0x7fff0000u) != 0u) ? 1 : 0);
                };
                for (int64_t c = idx; c < n8; c += STRIDE) {
                    uint4 v = p8[c];
                    cnt += nz2(v.x) + nz2(v.y) + nz2(v.z) + nz2(v.w);
                }
                if (tail + idx < width && (p[tail + idx] & 0x7fffu) != 0u) cnt += 1;
                return cnt;
            }
        }
    } else if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(xp) + base;
        if (width >= 8 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            const float4* p4 = reinterpret_cast<const float4*>(p + lead);
            if constexpr (OP == 5) {
                if (idx < lead && p[idx] != 0.0f) return 1;
                for (int64_t c = idx; c < n4; c += STRIDE) {
                    float4 v = p4[c];
                    if (v.x != 0.0f || v.y != 0.0f || v.z != 0.0f || v.w != 0.0f) return 1;
                }
                if (tail + idx < width && p[tail + idx] != 0.0f) return 1;
                return 0;
            } else if constexpr (OP == 6) {
                if (idx < lead && p[idx] == 0.0f) return 1;
                for (int64_t c = idx; c < n4; c += STRIDE) {
                    float4 v = p4[c];
                    if (v.x == 0.0f || v.y == 0.0f || v.z == 0.0f || v.w == 0.0f) return 1;
                }
                if (tail + idx < width && p[tail + idx] == 0.0f) return 1;
                return 0;
            } else {
                int64_t cnt = (idx < lead && p[idx] != 0.0f) ? 1 : 0;
                for (int64_t c = idx; c < n4; c += STRIDE) {
                    float4 v = p4[c];
                    cnt += (v.x != 0.0f) + (v.y != 0.0f) + (v.z != 0.0f) + (v.w != 0.0f);
                }
                if (tail + idx < width && p[tail + idx] != 0.0f) cnt += 1;
                return cnt;
            }
        }
    } else if constexpr (DTYPE == 3) {
        const int32_t* p = static_cast<const int32_t*>(xp) + base;
        if (width >= 8 && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(p) >> 2) & 3u);
            int64_t lead = mis ? (4 - mis) : 0;
            int64_t n4 = (width - lead) >> 2;
            int64_t tail = lead + (n4 << 2);
            const int4* p4 = reinterpret_cast<const int4*>(p + lead);
            if constexpr (OP == 5) {
                if (idx < lead && p[idx] != 0) return 1;
                for (int64_t c = idx; c < n4; c += STRIDE) {
                    int4 v = p4[c];
                    if ((v.x | v.y | v.z | v.w) != 0) return 1;
                }
                if (tail + idx < width && p[tail + idx] != 0) return 1;
                return 0;
            } else if constexpr (OP == 6) {
                if (idx < lead && p[idx] == 0) return 1;
                for (int64_t c = idx; c < n4; c += STRIDE) {
                    int4 v = p4[c];
                    if (v.x == 0 || v.y == 0 || v.z == 0 || v.w == 0) return 1;
                }
                if (tail + idx < width && p[tail + idx] == 0) return 1;
                return 0;
            } else {
                int64_t cnt = (idx < lead && p[idx] != 0) ? 1 : 0;
                for (int64_t c = idx; c < n4; c += STRIDE) {
                    int4 v = p4[c];
                    cnt += (v.x != 0) + (v.y != 0) + (v.z != 0) + (v.w != 0);
                }
                if (tail + idx < width && p[tail + idx] != 0) cnt += 1;
                return cnt;
            }
        }
    }
    if constexpr (OP == 5) {
        for (int64_t c = idx; c < width; c += STRIDE) {
            if (is_elem_nz<DTYPE>(xp, base + c)) return 1;
        }
        return 0;
    } else if constexpr (OP == 6) {
        for (int64_t c = idx; c < width; c += STRIDE) {
            if (!is_elem_nz<DTYPE>(xp, base + c)) return 1;
        }
        return 0;
    } else {
        int64_t cnt = 0;
        for (int64_t c = idx; c < width; c += STRIDE) cnt += is_elem_nz<DTYPE>(xp, base + c);
        return cnt;
    }
}

template <int DTYPE, int OP>
__global__ __launch_bounds__(256) void k_reduce_bool_or_cnz_warp(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        int64_t val = row_bool_or_cnz<DTYPE, OP, 32>(xp, row * width, width, lane);
        if constexpr (OP == 5) {
            unsigned mask = __ballot_sync(0xffffffffu, val != 0);
            if (lane == 0) static_cast<uint8_t*>(out)[row] = (mask != 0u) ? 1u : 0u;
        } else if constexpr (OP == 6) {
            unsigned mask = __ballot_sync(0xffffffffu, val != 0);
            if (lane == 0) static_cast<uint8_t*>(out)[row] = (mask == 0u) ? 1u : 0u;
        } else {
            val = warp_allsum_i64(val);
            if (lane == 0) static_cast<int64_t*>(out)[row] = val;
        }
    }
}

template <int DTYPE, int OP>
__global__ __launch_bounds__(256) void k_reduce_bool_or_cnz_block(
    const void* __restrict__ xp, void* __restrict__ out, int64_t rows, int64_t width
) {
    __shared__ int64_t s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        int64_t val = row_bool_or_cnz<DTYPE, OP, 256>(xp, row * width, width, tid);
        if constexpr (OP == 5 || OP == 6) {
            unsigned mask = __ballot_sync(0xffffffffu, val != 0);
            if (lane == 0) s[wid] = (mask != 0u) ? 1 : 0;
            __syncthreads();
            if (wid == 0) {
                int64_t wv = (lane < 8) ? s[lane] : 0;
                unsigned bmask = __ballot_sync(0xffffffffu, wv != 0);
                if (lane == 0) {
                    if constexpr (OP == 5) static_cast<uint8_t*>(out)[row] = (bmask != 0u) ? 1u : 0u;
                    else static_cast<uint8_t*>(out)[row] = (bmask == 0u) ? 1u : 0u;
                }
            }
        } else {
            val = warp_allsum_i64(val);
            if (lane == 0) s[wid] = val;
            __syncthreads();
            if (wid == 0) {
                int64_t wv = (lane < 8) ? s[lane] : 0;
                wv = warp_allsum_i64(wv);
                if (lane == 0) static_cast<int64_t*>(out)[row] = wv;
            }
        }
        __syncthreads();
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_count_nonzero_128(
    const void* __restrict__ xp, unsigned long long* __restrict__ out, int64_t n
) {
    __shared__ uint64_t s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    uint64_t cnt = 0;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    if constexpr (DTYPE == 0) {
        if ((n & 3) == 0 && is_aligned16(xp)) {
            const float4* p4 = static_cast<const float4*>(xp);
            int64_t n4 = n >> 2;
            for (int64_t i = idx0; i < n4; i += step) {
                float4 v = p4[i];
                cnt += (v.x != 0.0f) + (v.y != 0.0f) + (v.z != 0.0f) + (v.w != 0.0f);
            }
        } else {
            const float* p = static_cast<const float*>(xp);
            for (int64_t i = idx0; i < n; i += step) cnt += (p[i] != 0.0f);
        }
    } else if constexpr (DTYPE == 1 || DTYPE == 2) {
        if ((n & 7) == 0 && is_aligned16(xp)) {
            const uint4* p8 = static_cast<const uint4*>(xp);
            int64_t n8 = n >> 3;
            auto nz2 = [](uint32_t w) -> uint32_t {
                return ((w & 0x7fffu) != 0u) + ((w & 0x7fff0000u) != 0u);
            };
            for (int64_t i = idx0; i < n8; i += step) {
                uint4 v = p8[i];
                cnt += nz2(v.x) + nz2(v.y) + nz2(v.z) + nz2(v.w);
            }
        } else {
            const uint16_t* p = static_cast<const uint16_t*>(xp);
            for (int64_t i = idx0; i < n; i += step) cnt += ((p[i] & 0x7fffu) != 0u);
        }
    } else if constexpr (DTYPE == 3) {
        if ((n & 3) == 0 && is_aligned16(xp)) {
            const int4* p4 = static_cast<const int4*>(xp);
            int64_t n4 = n >> 2;
            for (int64_t i = idx0; i < n4; i += step) {
                int4 v = p4[i];
                cnt += (v.x != 0) + (v.y != 0) + (v.z != 0) + (v.w != 0);
            }
        } else {
            const int32_t* p = static_cast<const int32_t*>(xp);
            for (int64_t i = idx0; i < n; i += step) cnt += (p[i] != 0);
        }
    } else if constexpr (DTYPE == 4) {
        if ((n & 1) == 0 && is_aligned16(xp)) {
            const longlong2* p2 = static_cast<const longlong2*>(xp);
            int64_t n2 = n >> 1;
            for (int64_t i = idx0; i < n2; i += step) {
                longlong2 v = p2[i];
                cnt += (v.x != 0) + (v.y != 0);
            }
        } else {
            const int64_t* p = static_cast<const int64_t*>(xp);
            for (int64_t i = idx0; i < n; i += step) cnt += (p[i] != 0);
        }
    } else {
        const uint8_t* p = static_cast<const uint8_t*>(xp);
        for (int64_t i = idx0; i < n; i += step) cnt += (p[i] != 0);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    if (lane == 0) s[wid] = cnt;
    __syncthreads();
    if (wid == 0) {
        uint64_t v = (lane < 8) ? s[lane] : 0ULL;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0 && v) atomicAdd(out, static_cast<unsigned long long>(v));
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_count_nonzero_strided(
    const void* __restrict__ xp, int64_t* __restrict__ out,
    int64_t outer, int64_t dim_sz, int64_t inner
) {
    const int64_t total = outer * inner;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / inner;
        int64_t in_i = idx - o * inner;
        int64_t base = o * dim_sz * inner + in_i;
        int64_t cnt = 0;
        for (int64_t k = 0; k < dim_sz; ++k) cnt += is_elem_nz<DTYPE>(xp, base + k * inner);
        out[idx] = cnt;
    }
}

// ---- Cosine Similarity ----
template <int DTYPE>
__device__ inline float cosine_from_sums(
    const void* a, const void* b, int64_t base, int64_t size, int64_t stride,
    float dot, float n1, float n2, float eps_sq
) {
    float d1 = ::sqrtf(n1 > eps_sq ? n1 : eps_sq);
    float d2 = ::sqrtf(n2 > eps_sq ? n2 : eps_sq);
    if (::isfinite(dot)) return dot / (d1 * d2);

    // A finite row can overflow both the dot and a norm. Re-evaluate
    // only exceptional rows in normalized order, preserving Inf/NaN inputs.
    float sim = 0.0f;
    for (int64_t k = 0; k < size; ++k) {
        int64_t offset = base + k * stride;
        sim = ::fmaf(load_elem_f32<DTYPE>(a, offset) / d1,
                     load_elem_f32<DTYPE>(b, offset) / d2, sim);
    }
    return sim;
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_cosine_sim_lastdim_warp(
    const void* __restrict__ x1p, const void* __restrict__ x2p, void* __restrict__ outp,
    int64_t rows, int64_t width, float eps_sq
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + wid;
         row < rows;
         row += static_cast<int64_t>(gridDim.x) * 8) {
        const int64_t base = row * width;
        float dot = 0.0f, n1 = 0.0f, n2 = 0.0f;
        if constexpr (DTYPE == 0) {
            if ((width & 3) == 0 && is_aligned16(x1p) && is_aligned16(x2p)) {
                const float4* p1 = reinterpret_cast<const float4*>(static_cast<const float*>(x1p) + base);
                const float4* p2 = reinterpret_cast<const float4*>(static_cast<const float*>(x2p) + base);
                int64_t w4 = width >> 2;
                for (int64_t c = lane; c < w4; c += 32) {
                    float4 a = p1[c], b = p2[c];
                    dot = ::fmaf(a.x, b.x, ::fmaf(a.y, b.y, ::fmaf(a.z, b.z, ::fmaf(a.w, b.w, dot))));
                    n1  = ::fmaf(a.x, a.x, ::fmaf(a.y, a.y, ::fmaf(a.z, a.z, ::fmaf(a.w, a.w, n1))));
                    n2  = ::fmaf(b.x, b.x, ::fmaf(b.y, b.y, ::fmaf(b.z, b.z, ::fmaf(b.w, b.w, n2))));
                }
            } else {
                const float* p1 = static_cast<const float*>(x1p) + base;
                const float* p2 = static_cast<const float*>(x2p) + base;
                for (int64_t c = lane; c < width; c += 32) {
                    float a = p1[c], b = p2[c];
                    dot = ::fmaf(a, b, dot);
                    n1  = ::fmaf(a, a, n1);
                    n2  = ::fmaf(b, b, n2);
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            if ((width & 7) == 0 && is_aligned16(x1p) && is_aligned16(x2p)) {
                const uint4* p1 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x1p) + base);
                const uint4* p2 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x2p) + base);
                int64_t w8 = width >> 3;
                for (int64_t c = lane; c < w8; c += 32) {
                    uint4 va = p1[c], vb = p2[c];
                    float a0, a1, b0, b1;
                    auto acc2 = [&](uint32_t ax, uint32_t bx) {
                        unpack_pair_16f<IS_BF16>(ax, a0, a1);
                        unpack_pair_16f<IS_BF16>(bx, b0, b1);
                        dot = ::fmaf(a0, b0, ::fmaf(a1, b1, dot));
                        n1  = ::fmaf(a0, a0, ::fmaf(a1, a1, n1));
                        n2  = ::fmaf(b0, b0, ::fmaf(b1, b1, n2));
                    };
                    acc2(va.x, vb.x); acc2(va.y, vb.y); acc2(va.z, vb.z); acc2(va.w, vb.w);
                }
            } else {
                for (int64_t c = lane; c < width; c += 32) {
                    float a = load_elem_f32<DTYPE>(x1p, base + c);
                    float b = load_elem_f32<DTYPE>(x2p, base + c);
                    dot = ::fmaf(a, b, dot);
                    n1  = ::fmaf(a, a, n1);
                    n2  = ::fmaf(b, b, n2);
                }
            }
        }
        dot = warp_allsum_f32(dot);
        n1  = warp_allsum_f32(n1);
        n2  = warp_allsum_f32(n2);
        if (lane == 0) {
            store_elem_f32<DTYPE>(outp, row, cosine_from_sums<DTYPE>(
                x1p, x2p, base, width, 1, dot, n1, n2, eps_sq));
        }
    }
}

template <int DTYPE>
__global__ void k_cosine_sim_strided(
    const void* __restrict__ x1p, const void* __restrict__ x2p, void* __restrict__ outp,
    int64_t outer, int64_t dim_sz, int64_t inner, float eps_sq
) {
    int64_t total = outer * inner;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / inner;
        int64_t in_i = idx - o * inner;
        int64_t base = o * dim_sz * inner + in_i;
        float dot = 0.0f, n1 = 0.0f, n2 = 0.0f;
        for (int64_t k = 0; k < dim_sz; ++k) {
            int64_t off = base + k * inner;
            float a = load_elem_f32<DTYPE>(x1p, off);
            float b = load_elem_f32<DTYPE>(x2p, off);
            dot = ::fmaf(a, b, dot);
            n1  = ::fmaf(a, a, n1);
            n2  = ::fmaf(b, b, n2);
        }
        store_elem_f32<DTYPE>(outp, idx, cosine_from_sums<DTYPE>(
            x1p, x2p, base, dim_sz, inner, dot, n1, n2, eps_sq));
    }
}

} // namespace

void cuda_fast_var_std_lastdim_16f(
    const void* x, void* out, int64_t rows, int64_t width,
    float correction, int take_sqrt, int is_bf16
) {
    if (rows <= 0 || width <= 0) return;
    if (is_bf16) dispatch_row_reduce<2, true>(x, out, rows, width, correction, take_sqrt);
    else         dispatch_row_reduce<1, true>(x, out, rows, width, correction, take_sqrt);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_prod_lastdim_16f(
    const void* x, void* out, int64_t rows, int64_t width, int is_bf16
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_bf16) k_prod_warp_t<2><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
        else         k_prod_warp_t<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_bf16) k_prod_block_t<2><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
        else         k_prod_block_t<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_prod_lastdim_int(
    const void* x, void* out, int64_t rows, int64_t width, int is_i64
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (is_i64 == 1)      k_prod_int_warp<int64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t*>(out), rows, width);
        else if (is_i64 == 2) k_prod_int_warp<int32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int64_t*>(out), rows, width);
        else                  k_prod_int_warp<int32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t*>(out), rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_i64 == 1)      k_prod_int_block<int64_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t*>(out), rows, width);
        else if (is_i64 == 2) k_prod_int_block<int32_t, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int64_t*>(out), rows, width);
        else                  k_prod_int_block<int32_t, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t*>(out), rows, width);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_arg_reduce_lastdim_16f(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min, int is_bf16
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= INT32_MAX) {
        if (width <= 1024 && rows >= 8) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            if (is_bf16) {
                if (is_min) k_arg_reduce_warp_16f_i32<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
                else        k_arg_reduce_warp_16f_i32<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            } else {
                if (is_min) k_arg_reduce_warp_16f_i32<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
                else        k_arg_reduce_warp_16f_i32<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            }
        } else {
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (is_bf16) {
                if (is_min) k_arg_reduce_block_16f_i32<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
                else        k_arg_reduce_block_16f_i32<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            } else {
                if (is_min) k_arg_reduce_block_16f_i32<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
                else        k_arg_reduce_block_16f_i32<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            }
        }
    } else {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_bf16) {
            if (is_min) k_arg_reduce_warp_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            else        k_arg_reduce_warp_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
        } else {
            if (is_min) k_arg_reduce_warp_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            else        k_arg_reduce_warp_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_arg_reduce_lastdim_int(
    const void* x, void* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min, int is_i64
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (is_i64) {
            if (is_min) k_arg_reduce_int_warp<int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t*>(val_out), idx_out, rows, width);
            else        k_arg_reduce_int_warp<int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t*>(val_out), idx_out, rows, width);
        } else {
            if (is_min) k_arg_reduce_int_warp<int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t*>(val_out), idx_out, rows, width);
            else        k_arg_reduce_int_warp<int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t*>(val_out), idx_out, rows, width);
        }
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (is_i64) {
            if (is_min) k_arg_reduce_int_block<int64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t*>(val_out), idx_out, rows, width);
            else        k_arg_reduce_int_block<int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t*>(val_out), idx_out, rows, width);
        } else {
            if (is_min) k_arg_reduce_int_block<int32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t*>(val_out), idx_out, rows, width);
            else        k_arg_reduce_int_block<int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t*>(val_out), idx_out, rows, width);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scan_16f(
    const void* x, void* y, int64_t outer, int64_t dim_size,
    int64_t inner, int is_prod, int is_bf16
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0) return;
    // With enough independent rows the warp kernel already saturates the
    // device. Avoid the block-wide prefix overhead in that regime.
    if (inner == 1 && dim_size >= 256 && outer <= 2048) {
        int blocks = static_cast<int>(std::min<int64_t>(outer, 65535));
        if (is_bf16) {
            if (is_prod) k_scan_block_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
            else         k_scan_block_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
        } else {
            if (is_prod) k_scan_block_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
            else         k_scan_block_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
        }
    } else if (inner == 1) {
        int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
        if (is_bf16) {
            if (is_prod) k_scan_warp_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
            else         k_scan_warp_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
        } else {
            if (is_prod) k_scan_warp_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
            else         k_scan_warp_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
        }
    } else {
        int blocks = grid_blocks(outer * inner);
        if (is_bf16) {
            if (is_prod) k_scan_strided_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size, inner);
            else         k_scan_strided_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size, inner);
        } else {
            if (is_prod) k_scan_strided_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size, inner);
            else         k_scan_strided_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size, inner);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cumminmax_16f(
    const void* x, void* vals, int64_t* idxs,
    int64_t outer, int64_t dim_size, int64_t inner, int is_min, int is_bf16
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0) return;
    if (inner == 1) {
        if (dim_size > 64 && (dim_size & 7) == 0 && dim_size <= INT32_MAX
                && is_aligned16(x) && is_aligned16(vals) && is_aligned16(idxs)) {
            const int64_t w8 = dim_size >> 3;
            const uint4* x8 = static_cast<const uint4*>(x);
            uint4* v8 = static_cast<uint4*>(vals);
            longlong2* i2 = reinterpret_cast<longlong2*>(idxs);
            int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
            if (is_bf16) {
                if (is_min) k_cumminmax_warp_16f_vec8<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x8, v8, i2, outer, w8);
                else        k_cumminmax_warp_16f_vec8<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x8, v8, i2, outer, w8);
            } else {
                if (is_min) k_cumminmax_warp_16f_vec8<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x8, v8, i2, outer, w8);
                else        k_cumminmax_warp_16f_vec8<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x8, v8, i2, outer, w8);
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
        int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (is_bf16) {
            if (is_min) k_cumminmax_warp_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size);
            else        k_cumminmax_warp_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size);
        } else {
            if (is_min) k_cumminmax_warp_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size);
            else        k_cumminmax_warp_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size);
        }
    } else {
        int blocks = grid_blocks(outer * inner);
        if (is_bf16) {
            if (is_min) k_cumminmax_strided_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size, inner);
            else        k_cumminmax_strided_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size, inner);
        } else {
            if (is_min) k_cumminmax_strided_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size, inner);
            else        k_cumminmax_strided_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size, inner);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_norm_p2_lastdim(
    const void* x, void* out, int64_t rows, int64_t width, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    if (dtype_id == 0)      dispatch_norm_p2<0>(x, out, rows, width);
    else if (dtype_id == 1) dispatch_norm_p2<1>(x, out, rows, width);
    else if (dtype_id == 2) dispatch_norm_p2<2>(x, out, rows, width);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_normalize_p2_lastdim(
    const void* x, void* out, int64_t rows, int64_t width, float eps, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    if (dtype_id == 0)      dispatch_row_reduce<0, false>(x, out, rows, width, eps);
    else if (dtype_id == 1) dispatch_row_reduce<1, false>(x, out, rows, width, eps);
    else if (dtype_id == 2) dispatch_row_reduce<2, false>(x, out, rows, width, eps);
    checkCudaErrors(cudaGetLastError());
}

template <int OP_CODE>
static void dispatch_reduce_bool_cnz(
    const void* x, void* out, int64_t rows, int64_t width,
    int dtype_id, bool use_block, int blocks
) {
    if (use_block) {
        switch (dtype_id) {
            case 0: k_reduce_bool_or_cnz_block<0, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 1: k_reduce_bool_or_cnz_block<1, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 2: k_reduce_bool_or_cnz_block<2, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 3: k_reduce_bool_or_cnz_block<3, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 4: k_reduce_bool_or_cnz_block<4, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 5: k_reduce_bool_or_cnz_block<5, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            default: break;
        }
    } else {
        switch (dtype_id) {
            case 0: k_reduce_bool_or_cnz_warp<0, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 1: k_reduce_bool_or_cnz_warp<1, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 2: k_reduce_bool_or_cnz_warp<2, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 3: k_reduce_bool_or_cnz_warp<3, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 4: k_reduce_bool_or_cnz_warp<4, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            case 5: k_reduce_bool_or_cnz_warp<5, OP_CODE><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width); break;
            default: break;
        }
    }
}

size_t cuda_fast_reduce_full_scratch_bytes(int64_t n) {
    if (n <= kFullReduceOneBlockMax) return 0;
    return static_cast<size_t>(full_reduce_blocks(n)) * sizeof(float);
}

void cuda_fast_reduce_full_fp(
    const void* x, void* out, void* scratch,
    int64_t n, int op, int dtype_id, int out_f32
) {
    if (n <= 0 || (op != 0 && op != 1) || dtype_id < 0 || dtype_id > 2) return;
    cudaStream_t st = fast_ops_stream();
    if (n <= kFullReduceOneBlockMax) {
        auto run_one = [&](auto dt_tag) {
            constexpr int DT = decltype(dt_tag)::value;
            if (out_f32) {
                if (op == 0) k_reduce_full_oneblock<DT, 0, true><<<1, 1024, 0, st>>>(x, out, n);
                else         k_reduce_full_oneblock<DT, 1, true><<<1, 1024, 0, st>>>(x, out, n);
            } else {
                if (op == 0) k_reduce_full_oneblock<DT, 0, false><<<1, 1024, 0, st>>>(x, out, n);
                else         k_reduce_full_oneblock<DT, 1, false><<<1, 1024, 0, st>>>(x, out, n);
            }
        };
        if (dtype_id == 0) run_one(std::integral_constant<int, 0>{});
        else if (dtype_id == 1) run_one(std::integral_constant<int, 1>{});
        else run_one(std::integral_constant<int, 2>{});
        checkCudaErrors(cudaGetLastError());
        return;
    }
    CHECK(scratch != nullptr) << "cuda_fast_reduce_full_fp requires scratch buffer for n > " << kFullReduceOneBlockMax;
    const int blocks = full_reduce_blocks(n);
    float* partial = static_cast<float*>(scratch);
    auto run = [&](auto dt_tag) {
        constexpr int DT = decltype(dt_tag)::value;
        k_reduce_full_stage1<DT><<<blocks, 256, 0, st>>>(x, partial, n);
        if (out_f32) {
            if (op == 0) k_reduce_full_stage2<DT, 0, true><<<1, 256, 0, st>>>(x, partial, out, blocks, n);
            else         k_reduce_full_stage2<DT, 1, true><<<1, 256, 0, st>>>(x, partial, out, blocks, n);
        } else {
            if (op == 0) k_reduce_full_stage2<DT, 0, false><<<1, 256, 0, st>>>(x, partial, out, blocks, n);
            else         k_reduce_full_stage2<DT, 1, false><<<1, 256, 0, st>>>(x, partial, out, blocks, n);
        }
    };
    if (dtype_id == 0) run(std::integral_constant<int, 0>{});
    else if (dtype_id == 1) run(std::integral_constant<int, 1>{});
    else run(std::integral_constant<int, 2>{});
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_reduce_lastdim(
    const void* x, void* out, int64_t rows, int64_t width, int op, int dtype_id, int out_i64
) {
    if (rows <= 0 || width <= 0) return;
    if ((dtype_id == 17 || dtype_id == 18) && (op == 0 || op == 1)) {
        if (dtype_id == 17) {
            if (op == 0) dispatch_reduce_fp<1, 0, true>(x, out, rows, width);
            else         dispatch_reduce_fp<1, 1, true>(x, out, rows, width);
        } else {
            if (op == 0) dispatch_reduce_fp<2, 0, true>(x, out, rows, width);
            else         dispatch_reduce_fp<2, 1, true>(x, out, rows, width);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    if (op <= 4 && dtype_id <= 2) {
        if (dtype_id == 0) {
            switch (op) {
                case 0: dispatch_reduce_fp<0, 0>(x, out, rows, width); break;
                case 1: dispatch_reduce_fp<0, 1>(x, out, rows, width); break;
                case 2: dispatch_reduce_fp<0, 2>(x, out, rows, width); break;
                case 3: dispatch_reduce_fp<0, 3>(x, out, rows, width); break;
                case 4: dispatch_reduce_fp<0, 4>(x, out, rows, width); break;
                default: break;
            }
        } else if (dtype_id == 1) {
            switch (op) {
                case 0: dispatch_reduce_fp<1, 0>(x, out, rows, width); break;
                case 1: dispatch_reduce_fp<1, 1>(x, out, rows, width); break;
                case 2: dispatch_reduce_fp<1, 2>(x, out, rows, width); break;
                case 3: dispatch_reduce_fp<1, 3>(x, out, rows, width); break;
                case 4: dispatch_reduce_fp<1, 4>(x, out, rows, width); break;
                default: break;
            }
        } else {
            switch (op) {
                case 0: dispatch_reduce_fp<2, 0>(x, out, rows, width); break;
                case 1: dispatch_reduce_fp<2, 1>(x, out, rows, width); break;
                case 2: dispatch_reduce_fp<2, 2>(x, out, rows, width); break;
                case 3: dispatch_reduce_fp<2, 3>(x, out, rows, width); break;
                case 4: dispatch_reduce_fp<2, 4>(x, out, rows, width); break;
                default: break;
            }
        }
    } else if (op >= 5 && op <= 7) {
        const bool use_block = (width > 2048 || rows < 8);
        int blocks = use_block
            ? static_cast<int>(std::min<int64_t>(rows, 65535))
            : static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (op == 5)      dispatch_reduce_bool_cnz<5>(x, out, rows, width, dtype_id, use_block, blocks);
        else if (op == 6) dispatch_reduce_bool_cnz<6>(x, out, rows, width, dtype_id, use_block, blocks);
        else              dispatch_reduce_bool_cnz<7>(x, out, rows, width, dtype_id, use_block, blocks);
    } else if (dtype_id == 3 || dtype_id == 4) {
        const bool use_block = (width > 2048 || rows < 8);
        int blocks = use_block
            ? static_cast<int>(std::min<int64_t>(rows, 65535))
            : static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (dtype_id == 3) {
            const int32_t* ix = static_cast<const int32_t*>(x);
            if (op == 0) {
                if (use_block) {
                    if (out_i64) k_reduce_int_block<int32_t, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int64_t*>(out), rows, width);
                    else         k_reduce_int_block<int32_t, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int32_t*>(out), rows, width);
                } else {
                    if (out_i64) k_reduce_int_warp<int32_t, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int64_t*>(out), rows, width);
                    else         k_reduce_int_warp<int32_t, int32_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int32_t*>(out), rows, width);
                }
            } else if (op == 2) {
                if (use_block) k_reduce_int_block<int32_t, int32_t, 2><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int32_t*>(out), rows, width);
                else           k_reduce_int_warp<int32_t, int32_t, 2><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int32_t*>(out), rows, width);
            } else if (op == 3) {
                if (use_block) k_reduce_int_block<int32_t, int32_t, 3><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int32_t*>(out), rows, width);
                else           k_reduce_int_warp<int32_t, int32_t, 3><<<blocks, 256, 0, fast_ops_stream()>>>(ix, static_cast<int32_t*>(out), rows, width);
            }
        } else {
            const int64_t* ix = static_cast<const int64_t*>(x);
            int64_t* io = static_cast<int64_t*>(out);
            if (use_block) {
                if (op == 0)      k_reduce_int_block<int64_t, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(ix, io, rows, width);
                else if (op == 2) k_reduce_int_block<int64_t, int64_t, 2><<<blocks, 256, 0, fast_ops_stream()>>>(ix, io, rows, width);
                else if (op == 3) k_reduce_int_block<int64_t, int64_t, 3><<<blocks, 256, 0, fast_ops_stream()>>>(ix, io, rows, width);
            } else {
                if (op == 0)      k_reduce_int_warp<int64_t, int64_t, 0><<<blocks, 256, 0, fast_ops_stream()>>>(ix, io, rows, width);
                else if (op == 2) k_reduce_int_warp<int64_t, int64_t, 2><<<blocks, 256, 0, fast_ops_stream()>>>(ix, io, rows, width);
                else if (op == 3) k_reduce_int_warp<int64_t, int64_t, 3><<<blocks, 256, 0, fast_ops_stream()>>>(ix, io, rows, width);
            }
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_reduce_strided(
    const void* x, void* out, int64_t outer, int64_t dim_size, int64_t inner,
    int op, int dtype_id
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0 || op < 0 || op > 3) return;
    if (dtype_id == 0)      dispatch_reduce_strided_fp<0>(x, out, outer, dim_size, inner, op);
    else if (dtype_id == 1) dispatch_reduce_strided_fp<1>(x, out, outer, dim_size, inner, op);
    else if (dtype_id == 2) dispatch_reduce_strided_fp<2>(x, out, outer, dim_size, inner, op);
    else if (dtype_id == 17 && (op == 0 || op == 1)) {
        if (op == 0) dispatch_reduce_strided_fp_op<1, 0, true>(x, out, outer, dim_size, inner);
        else         dispatch_reduce_strided_fp_op<1, 1, true>(x, out, outer, dim_size, inner);
    } else if (dtype_id == 18 && (op == 0 || op == 1)) {
        if (op == 0) dispatch_reduce_strided_fp_op<2, 0, true>(x, out, outer, dim_size, inner);
        else         dispatch_reduce_strided_fp_op<2, 1, true>(x, out, outer, dim_size, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_count_nonzero(
    const void* x, int64_t* out, int64_t n, int dtype_id
) {
    checkCudaErrors(cudaMemsetAsync(out, 0, sizeof(int64_t), fast_ops_stream()));
    if (n <= 0) return;
    int blocks = static_cast<int>(std::min<int64_t>(std::max<int64_t>((n + 1023) / 1024, 1), 256));
    unsigned long long* uo = reinterpret_cast<unsigned long long*>(out);
    switch (dtype_id) {
        case 0: k_count_nonzero_128<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, uo, n); break;
        case 1: k_count_nonzero_128<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, uo, n); break;
        case 2: k_count_nonzero_128<2><<<blocks, 256, 0, fast_ops_stream()>>>(x, uo, n); break;
        case 3: k_count_nonzero_128<3><<<blocks, 256, 0, fast_ops_stream()>>>(x, uo, n); break;
        case 4: k_count_nonzero_128<4><<<blocks, 256, 0, fast_ops_stream()>>>(x, uo, n); break;
        case 5: k_count_nonzero_128<5><<<blocks, 256, 0, fast_ops_stream()>>>(x, uo, n); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_count_nonzero_dim(
    const void* x, int64_t* out,
    int64_t outer, int64_t dim_sz, int64_t inner, int dtype_id
) {
    if (outer <= 0 || inner <= 0) return;
    if (inner == 1) {
        if (dim_sz <= 0) {
            checkCudaErrors(cudaMemsetAsync(
                out, 0, static_cast<size_t>(outer) * sizeof(int64_t), fast_ops_stream()));
            return;
        }
        cuda_fast_reduce_lastdim(x, out, outer, dim_sz, 7, dtype_id, 1);
        return;
    } else {
        int blocks = grid_blocks(outer * inner);
        switch (dtype_id) {
            case 0: k_count_nonzero_strided<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, outer, dim_sz, inner); break;
            case 1: k_count_nonzero_strided<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, outer, dim_sz, inner); break;
            case 2: k_count_nonzero_strided<2><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, outer, dim_sz, inner); break;
            case 3: k_count_nonzero_strided<3><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, outer, dim_sz, inner); break;
            case 4: k_count_nonzero_strided<4><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, outer, dim_sz, inner); break;
            case 5: k_count_nonzero_strided<5><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, outer, dim_sz, inner); break;
            default: break;
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cosine_similarity(
    const void* x1, const void* x2, void* out,
    int64_t outer, int64_t dim_sz, int64_t inner, float eps, int dtype_id
) {
    if (outer <= 0 || dim_sz <= 0 || inner <= 0) return;
    float eps_sq = eps * eps;
    if (inner == 1) {
        int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (dtype_id == 0)      k_cosine_sim_lastdim_warp<0><<<blocks, 256, 0, fast_ops_stream()>>>(x1, x2, out, outer, dim_sz, eps_sq);
        else if (dtype_id == 1) k_cosine_sim_lastdim_warp<1><<<blocks, 256, 0, fast_ops_stream()>>>(x1, x2, out, outer, dim_sz, eps_sq);
        else if (dtype_id == 2) k_cosine_sim_lastdim_warp<2><<<blocks, 256, 0, fast_ops_stream()>>>(x1, x2, out, outer, dim_sz, eps_sq);
    } else {
        int blocks = grid_blocks(outer * inner);
        if (dtype_id == 0)      k_cosine_sim_strided<0><<<blocks, 256, 0, fast_ops_stream()>>>(x1, x2, out, outer, dim_sz, inner, eps_sq);
        else if (dtype_id == 1) k_cosine_sim_strided<1><<<blocks, 256, 0, fast_ops_stream()>>>(x1, x2, out, outer, dim_sz, inner, eps_sq);
        else if (dtype_id == 2) k_cosine_sim_strided<2><<<blocks, 256, 0, fast_ops_stream()>>>(x1, x2, out, outer, dim_sz, inner, eps_sq);
    }
    checkCudaErrors(cudaGetLastError());
}

template <int DTYPE>
__global__ void k_cumprod_bwd_t(
    const void* __restrict__ xp, const void* __restrict__ dyp,
    void* __restrict__ dxp, float* __restrict__ pref_buf,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    int64_t total = outer * inner;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / inner;
        int64_t in_i = idx - o * inner;
        int64_t base = o * dim_size * inner + in_i;
        float* pb = (DTYPE == 0) ? static_cast<float*>(dxp) : pref_buf;
        float pref = 1.0f;
        for (int64_t k = 0; k < dim_size; ++k) {
            int64_t off = base + k * inner;
            pb[off] = pref;
            pref *= load_elem_f32<DTYPE>(xp, off);
        }
        float acc = 0.0f;
        for (int64_t k = dim_size - 1; k >= 0; --k) {
            int64_t off = base + k * inner;
            float dy_k = load_elem_f32<DTYPE>(dyp, off);
            if (k == dim_size - 1) {
                acc = dy_k;
            } else {
                float x_next = load_elem_f32<DTYPE>(xp, base + (k + 1) * inner);
                acc = ::fmaf(x_next, acc, dy_k);
            }
            store_elem_f32<DTYPE>(dxp, off, pb[off] * acc);
        }
    }
}

void cuda_fast_cumprod_bwd(
    const void* x, const void* dy, void* dx, float* pref_buf,
    int64_t outer, int64_t dim_size, int64_t inner, int dtype_id
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0) return;
    int blocks = grid_blocks(outer * inner);
    if (dtype_id == 0)      k_cumprod_bwd_t<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, dy, dx, pref_buf, outer, dim_size, inner);
    else if (dtype_id == 1) k_cumprod_bwd_t<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, dy, dx, pref_buf, outer, dim_size, inner);
    else if (dtype_id == 2) k_cumprod_bwd_t<2><<<blocks, 256, 0, fast_ops_stream()>>>(x, dy, dx, pref_buf, outer, dim_size, inner);
    checkCudaErrors(cudaGetLastError());
}

// ---- Multi-Tensor L2 Norm & Clip-Scale (P1-1: zero-concat clip_grad_norm_) ----
namespace {

// Keep the by-value launch descriptor below CUDA's 4 KiB argument limit.
constexpr int kMtMaxTensors = 160;
constexpr int kMtThreads = 512;
constexpr int kMtChunkCap = 512;

template <typename Ptr, int Capacity>
struct MultiTensorLaunch {
    Ptr ptr[Capacity];
    int64_t numel[Capacity];
    int first_block[Capacity + 1];
    uint8_t dtype_id[Capacity];
    uint8_t aligned16[Capacity];
    int count;
};

__host__ __device__ static inline int64_t mt_tile_elems(uint8_t dt) {
    if (dt == 0) return static_cast<int64_t>(kMtThreads) * 4;       // float32: 2048
    if (dt == 1 || dt == 2) return static_cast<int64_t>(kMtThreads) * 8; // fp16/bf16: 4096
    return static_cast<int64_t>(kMtThreads) * 2;                    // float64: 1024
}

template <typename LaunchT>
__device__ __forceinline__ int mt_find_tensor(const LaunchT& launch, int blk) {
    int lo = 0, hi = launch.count - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (launch.first_block[mid] <= blk) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

template <bool Max, typename T>
__device__ __forceinline__ T mt_combine(T a, T b) {
    // fmax would discard a single NaN, hiding non-finite gradients.
    if constexpr (Max) return isnan(a) || a > b ? a : b;
    return a + b;
}

template <bool Max, typename T>
__device__ __forceinline__ T mt_warp_reduce(T v) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v = mt_combine<Max>(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

template <typename AccT, bool Max, int Capacity>
__global__ __launch_bounds__(kMtThreads) void k_mt_norm_partial(
    MultiTensorLaunch<const void*, Capacity> launch, bool l1, AccT* __restrict__ partials
) {
    __shared__ AccT s_buf[kMtThreads / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int total_blocks = launch.first_block[launch.count];
    AccT acc = static_cast<AccT>(0);

    for (int blk = static_cast<int>(blockIdx.x); blk < total_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = mt_find_tensor(launch, blk);
        const int64_t n = launch.numel[t];
        const uint8_t dt = launch.dtype_id[t];
        const int64_t tile = static_cast<int64_t>(blk - launch.first_block[t]);
        const int64_t base = tile * mt_tile_elems(dt);
        const void* p = launch.ptr[t];
        const bool al16 = launch.aligned16[t] != 0;

        if (Max || l1) {
            const int64_t end = base + mt_tile_elems(dt);
            for (int64_t i = base + tid; i < end && i < n; i += kMtThreads) {
                AccT v;
                if (dt == 0) v = load_elem_f32<0>(p, i);
                else if (dt == 1) v = load_elem_f32<1>(p, i);
                else if (dt == 2) v = load_elem_f32<2>(p, i);
                else v = static_cast<const double*>(p)[i];
                acc = mt_combine<Max>(acc, v < 0 ? -v : v);
            }
        } else if (dt == 0) {
            const float* fp = static_cast<const float*>(p);
            if (al16) {
                const int64_t idx = base + static_cast<int64_t>(tid) * 4;
                if (idx + 4 <= n) {
                    float4 v = *reinterpret_cast<const float4*>(fp + idx);
                    AccT x = static_cast<AccT>(v.x), y = static_cast<AccT>(v.y);
                    AccT z = static_cast<AccT>(v.z), w = static_cast<AccT>(v.w);
                    acc += x * x + y * y + z * z + w * w;
                } else {
                    for (int64_t i = idx; i < n && i < idx + 4; ++i) {
                        AccT v = static_cast<AccT>(fp[i]);
                        acc += v * v;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int64_t i = base + static_cast<int64_t>(k) * kMtThreads + tid;
                    if (i >= n) break;
                    AccT v = static_cast<AccT>(fp[i]);
                    acc += v * v;
                }
            }
        } else if (dt == 1 || dt == 2) {
            const uint16_t* hp = static_cast<const uint16_t*>(p);
            const bool is_bf16 = (dt == 2);
            if (al16) {
                const int64_t idx = base + static_cast<int64_t>(tid) * 8;
                if (idx + 8 <= n) {
                    uint4 v = *reinterpret_cast<const uint4*>(hp + idx);
                    float a, b;
                    if (is_bf16) {
                        unpack_pair_16f<true>(v.x, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                        unpack_pair_16f<true>(v.y, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                        unpack_pair_16f<true>(v.z, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                        unpack_pair_16f<true>(v.w, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                    } else {
                        unpack_pair_16f<false>(v.x, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                        unpack_pair_16f<false>(v.y, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                        unpack_pair_16f<false>(v.z, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                        unpack_pair_16f<false>(v.w, a, b); acc += static_cast<AccT>(a) * static_cast<AccT>(a) + static_cast<AccT>(b) * static_cast<AccT>(b);
                    }
                } else {
                    for (int64_t i = idx; i < n && i < idx + 8; ++i) {
                        AccT v = static_cast<AccT>(is_bf16 ? bf16_bits_to_f32(hp[i]) : fp16_bits_to_f32(hp[i]));
                        acc += v * v;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int64_t i = base + static_cast<int64_t>(k) * kMtThreads + tid;
                    if (i >= n) break;
                    AccT v = static_cast<AccT>(is_bf16 ? bf16_bits_to_f32(hp[i]) : fp16_bits_to_f32(hp[i]));
                    acc += v * v;
                }
            }
        } else {
            const double* dp = static_cast<const double*>(p);
            if (al16) {
                const int64_t idx = base + static_cast<int64_t>(tid) * 2;
                if (idx + 2 <= n) {
                    double2 v = *reinterpret_cast<const double2*>(dp + idx);
                    AccT x = static_cast<AccT>(v.x), y = static_cast<AccT>(v.y);
                    acc += x * x + y * y;
                } else if (idx < n) {
                    AccT v = static_cast<AccT>(dp[idx]);
                    acc += v * v;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    int64_t i = base + static_cast<int64_t>(k) * kMtThreads + tid;
                    if (i >= n) break;
                    AccT v = static_cast<AccT>(dp[i]);
                    acc += v * v;
                }
            }
        }
    }

    acc = mt_warp_reduce<Max>(acc);
    if (lane == 0) s_buf[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        AccT v = (lane < (kMtThreads / 32)) ? s_buf[lane] : static_cast<AccT>(0);
        v = mt_warp_reduce<Max>(v);
        if (lane == 0) partials[blockIdx.x] = v;
    }
}

template <typename AccT, bool Max>
__global__ __launch_bounds__(256) void k_mt_norm_finalize(
    const AccT* __restrict__ partials, int count, AccT* __restrict__ out, int take_sqrt
) {
    __shared__ AccT s_buf[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    AccT acc = static_cast<AccT>(0);
    for (int i = tid; i < count; i += 256) {
        acc = mt_combine<Max>(acc, partials[i]);
    }
    acc = mt_warp_reduce<Max>(acc);
    if (lane == 0) s_buf[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        AccT v = (lane < 8) ? s_buf[lane] : static_cast<AccT>(0);
        v = mt_warp_reduce<Max>(v);
        if (lane == 0) {
            if (take_sqrt) {
                if constexpr (sizeof(AccT) == 8) v = ::sqrt(v);
                else v = ::sqrtf(v);
            }
            out[0] = v;
        }
    }
}

template <int Capacity>
__global__ __launch_bounds__(kMtThreads) void k_mt_clip_scale(
    MultiTensorLaunch<void*, Capacity> launch,
    const void* __restrict__ total_norm_ptr, int norm_dtype_id,
    double max_norm, double eps
) {
    __shared__ double s_coef_d;
    __shared__ float s_coef_f;
    __shared__ int s_skip;
    const int tid = threadIdx.x;
    if (tid == 0) {
        if (norm_dtype_id == 3) {
            double nval = static_cast<const double*>(total_norm_ptr)[0];
            double raw = max_norm / (nval + eps);
            double c = isnan(raw) ? raw : (raw < 1.0 ? raw : 1.0);
            s_coef_d = c;
            s_coef_f = static_cast<float>(c);
            s_skip = (!isnan(c) && c >= 1.0) ? 1 : 0;
        } else {
            float nval = 0.0f;
            if (norm_dtype_id == 0)      nval = static_cast<const float*>(total_norm_ptr)[0];
            else if (norm_dtype_id == 1) nval = fp16_bits_to_f32(static_cast<const uint16_t*>(total_norm_ptr)[0]);
            else                         nval = bf16_bits_to_f32(static_cast<const uint16_t*>(total_norm_ptr)[0]);
            float raw = static_cast<float>(max_norm) / (nval + static_cast<float>(eps));
            float c = isnan(raw) ? raw : (raw < 1.0f ? raw : 1.0f);
            s_coef_f = c;
            s_coef_d = static_cast<double>(c);
            s_skip = (!isnan(c) && c >= 1.0f) ? 1 : 0;
        }
    }
    __syncthreads();
    if (s_skip) return;

    const float cf = s_coef_f;
    const double cd = s_coef_d;
    const int total_blocks = launch.first_block[launch.count];
    for (int blk = static_cast<int>(blockIdx.x); blk < total_blocks; blk += static_cast<int>(gridDim.x)) {
        const int t = mt_find_tensor(launch, blk);
        const int64_t n = launch.numel[t];
        const uint8_t dt = launch.dtype_id[t];
        const int64_t tile = static_cast<int64_t>(blk - launch.first_block[t]);
        const int64_t base = tile * mt_tile_elems(dt);
        void* p = launch.ptr[t];
        const bool al16 = launch.aligned16[t] != 0;

        if (dt == 0) {
            float* fp = static_cast<float*>(p);
            if (al16) {
                const int64_t idx = base + static_cast<int64_t>(tid) * 4;
                if (idx + 4 <= n) {
                    float4* vp = reinterpret_cast<float4*>(fp + idx);
                    float4 v = *vp;
                    v.x *= cf; v.y *= cf; v.z *= cf; v.w *= cf;
                    *vp = v;
                } else {
                    for (int64_t i = idx; i < n && i < idx + 4; ++i) fp[i] *= cf;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int64_t i = base + static_cast<int64_t>(k) * kMtThreads + tid;
                    if (i >= n) break;
                    fp[i] *= cf;
                }
            }
        } else if (dt == 1 || dt == 2) {
            uint16_t* hp = static_cast<uint16_t*>(p);
            const bool is_bf16 = (dt == 2);
            if (al16) {
                const int64_t idx = base + static_cast<int64_t>(tid) * 8;
                if (idx + 8 <= n) {
                    uint4* vp = reinterpret_cast<uint4*>(hp + idx);
                    uint4 v = *vp;
                    float a, b;
                    if (is_bf16) {
                        unpack_pair_16f<true>(v.x, a, b); v.x = pack_pair_16f<true>(a * cf, b * cf);
                        unpack_pair_16f<true>(v.y, a, b); v.y = pack_pair_16f<true>(a * cf, b * cf);
                        unpack_pair_16f<true>(v.z, a, b); v.z = pack_pair_16f<true>(a * cf, b * cf);
                        unpack_pair_16f<true>(v.w, a, b); v.w = pack_pair_16f<true>(a * cf, b * cf);
                    } else {
                        unpack_pair_16f<false>(v.x, a, b); v.x = pack_pair_16f<false>(a * cf, b * cf);
                        unpack_pair_16f<false>(v.y, a, b); v.y = pack_pair_16f<false>(a * cf, b * cf);
                        unpack_pair_16f<false>(v.z, a, b); v.z = pack_pair_16f<false>(a * cf, b * cf);
                        unpack_pair_16f<false>(v.w, a, b); v.w = pack_pair_16f<false>(a * cf, b * cf);
                    }
                    *vp = v;
                } else {
                    for (int64_t i = idx; i < n && i < idx + 8; ++i) {
                        float fv = is_bf16 ? bf16_bits_to_f32(hp[i]) : fp16_bits_to_f32(hp[i]);
                        hp[i] = is_bf16 ? f32_to_bf16_bits(fv * cf) : f32_to_fp16_bits(fv * cf);
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int64_t i = base + static_cast<int64_t>(k) * kMtThreads + tid;
                    if (i >= n) break;
                    float fv = is_bf16 ? bf16_bits_to_f32(hp[i]) : fp16_bits_to_f32(hp[i]);
                    hp[i] = is_bf16 ? f32_to_bf16_bits(fv * cf) : f32_to_fp16_bits(fv * cf);
                }
            }
        } else {
            double* dp = static_cast<double*>(p);
            if (al16) {
                const int64_t idx = base + static_cast<int64_t>(tid) * 2;
                if (idx + 2 <= n) {
                    double2* vp = reinterpret_cast<double2*>(dp + idx);
                    double2 v = *vp;
                    v.x *= cd; v.y *= cd;
                    *vp = v;
                } else if (idx < n) {
                    dp[idx] *= cd;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    int64_t i = base + static_cast<int64_t>(k) * kMtThreads + tid;
                    if (i >= n) break;
                    dp[i] *= cd;
                }
            }
        }
    }
}

} // namespace

// Small lists need only a few hundred bytes of kernel arguments. Share
// the tiling and descriptor construction between reduction and writeback.
template <int Capacity, typename Ptr, typename Emit>
static void mt_chunks(Ptr const* ptrs, const int64_t* numels, const uint8_t* dtype_ids,
                      int count, Emit emit) {
    MultiTensorLaunch<Ptr, Capacity> launch;
    launch.count = 0;
    int blocks = 0;
    auto flush = [&]() {
        if (!launch.count) return;
        launch.first_block[launch.count] = blocks;
        emit(launch, blocks);
        launch.count = 0;
        blocks = 0;
    };

    for (int i = 0; i < count; ++i) {
        int64_t n = numels[i];
        if (n <= 0) continue;
        int64_t tile_e = mt_tile_elems(dtype_ids[i]);
        int64_t need = (n + tile_e - 1) / tile_e;
        if (launch.count == Capacity || static_cast<int64_t>(blocks) + need > (1 << 30)) {
            flush();
        }
        int c = launch.count++;
        launch.ptr[c] = ptrs[i];
        launch.numel[c] = n;
        launch.dtype_id[c] = dtype_ids[i];
        launch.aligned16[c] = is_aligned16(ptrs[i]) ? 1 : 0;
        launch.first_block[c] = blocks;
        blocks += static_cast<int>(need);
    }
    flush();
}

template <typename Ptr, typename Emit>
static void mt_dispatch(Ptr const* ptrs, const int64_t* numels, const uint8_t* dtype_ids,
                        int count, Emit emit) {
    if (count <= 16) mt_chunks<16>(ptrs, numels, dtype_ids, count, emit);
    else mt_chunks<kMtMaxTensors>(ptrs, numels, dtype_ids, count, emit);
}

template <typename T, bool Max>
static void mt_norm(
    const void* const* ptrs, const int64_t* numels, const uint8_t* dtype_ids, int count,
    T* out, T* scratch_partials, int take_sqrt, bool l1
) {
    int total_partials = 0;
    mt_dispatch(ptrs, numels, dtype_ids, count, [&](const auto& launch, int blocks) {
        int grid = std::min(blocks, kMtChunkCap);
        k_mt_norm_partial<T, Max><<<grid, kMtThreads, 0, fast_ops_stream()>>>(
            launch, l1, scratch_partials + total_partials);
        total_partials += grid;
    });
    k_mt_norm_finalize<T, Max><<<1, 256, 0, fast_ops_stream()>>>(
        scratch_partials, total_partials, out, take_sqrt);
}

void cuda_fast_multi_tensor_norm(
    const void* const* ptrs, const int64_t* numels, const uint8_t* dtype_ids, int count,
    void* out, void* scratch_partials, int out_is_f64, int take_sqrt, double order
) {
    auto launch = [&](auto* result) {
        using T = std::remove_pointer_t<decltype(result)>;
        auto* scratch = static_cast<T*>(scratch_partials);
        if (order > 2)
            mt_norm<T, true>(ptrs, numels, dtype_ids, count, result, scratch, 0, false);
        else
            mt_norm<T, false>(ptrs, numels, dtype_ids, count, result, scratch,
                              order == 2 && take_sqrt, order == 1);
    };
    if (out_is_f64) launch(static_cast<double*>(out));
    else launch(static_cast<float*>(out));
    checkCudaErrors(cudaGetLastError());
}

// Independent DLPack imports can overlap even with distinct base pointers.
// Only destinations within one launch can race on fast_ops_stream().
template <int Capacity>
static bool mt_clip_overlaps(const MultiTensorLaunch<void*, Capacity>& launch) {
    if (launch.count < 2) return false;
    struct Span { uintptr_t lo, hi; };
    Span spans[Capacity];
    constexpr uintptr_t widths[] = {4, 2, 2, 8};  // f32, f16, bf16, f64
    for (int i = 0; i < launch.count; ++i) {
        auto lo = reinterpret_cast<uintptr_t>(launch.ptr[i]);
        spans[i] = {lo, lo + launch.numel[i] * widths[launch.dtype_id[i]]};
    }
    std::sort(spans, spans + launch.count,
              [](const Span& a, const Span& b) { return a.lo < b.lo; });
    for (int i = 1; i < launch.count; ++i)
        if (spans[i - 1].hi > spans[i].lo) return true;
    return false;
}

void cuda_fast_multi_tensor_clip_scale(
    void* const* ptrs, const int64_t* numels, const uint8_t* dtype_ids, int count,
    const void* total_norm_ptr, int norm_dtype_id, double max_norm, double eps
) {
    auto scale = [&](const auto& launch, int blocks) {
        int grid = std::min(blocks, 65535);
        k_mt_clip_scale<<<grid, kMtThreads, 0, fast_ops_stream()>>>(
            launch, total_norm_ptr, norm_dtype_id, max_norm, eps);
    };
    mt_dispatch(ptrs, numels, dtype_ids, count, [&](const auto& launch, int blocks) {
        if (!mt_clip_overlaps(launch)) {
            scale(launch, blocks);
            return;
        }
        // Keep the original input order and apply the coefficient once per
        // occurrence, without synchronizing the device or rebinding storage.
        for (int i = 0; i < launch.count; ++i)
            mt_chunks<16>(launch.ptr + i, launch.numel + i, launch.dtype_id + i, 1, scale);
    });
    checkCudaErrors(cudaGetLastError());
}

namespace {
constexpr int kAdamwMaxTensors = 64;
constexpr int kAdamwThreads = 512;

struct FastAdamwLaunch {
    void* p[kAdamwMaxTensors];
    void* m[kAdamwMaxTensors];
    void* v[kAdamwMaxTensors];
    const void* g[kAdamwMaxTensors];
    int64_t numel[kAdamwMaxTensors];
    int first_block[kAdamwMaxTensors + 1];
    uint8_t vec_mode[kAdamwMaxTensors];
    uint8_t skip_zero_moments[kAdamwMaxTensors];
    int count;
};

struct FastAdamwStep {
    float step_size;
    float correction;
    float inv_correction;
    float decay;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float eps;
    int zero_update;
};

__device__ __forceinline__ bool adamw_pos_zero_f4(float4 value) {
    return (__float_as_uint(value.x) | __float_as_uint(value.y)
            | __float_as_uint(value.z) | __float_as_uint(value.w)) == 0u;
}

__device__ __forceinline__ bool adamw_pos_zero_u4(uint4 value) {
    return (value.x | value.y | value.z | value.w) == 0u;
}

template <int RoundingMode>
__device__ __forceinline__ void fast_adamw_elem_f32(
    const FastAdamwStep& s, float grad, float& p, float& m, float& v
) {
    if constexpr (RoundingMode == 2) {
        adamw_foreach_element<true>(s, grad, p, m, v);
        return;
    }
    if constexpr (RoundingMode == 1) {
        adamw_foreach_element<false>(s, grad, p, m, v);
        return;
    }
    const float param = p * s.decay;
    const float moment = s.beta1 * m + s.one_minus_beta1 * grad;
    const float variance = s.beta2 * v + s.one_minus_beta2 * grad * grad;
    m = moment;
    v = variance;
    p = param - moment * s.step_size / (sqrtf(variance) / s.correction + s.eps);
}

template <bool IS_BF16>
__device__ __forceinline__ void fast_adamw_elem_16f(
    const FastAdamwStep& s, uint16_t gt, uint16_t& pt, uint16_t& mt, uint16_t& vt
) {
    const float grad = IS_BF16 ? bf16_bits_to_f32(gt) : fp16_bits_to_f32(gt);
    const float p_decayed = (IS_BF16 ? bf16_bits_to_f32(pt) : fp16_bits_to_f32(pt)) * s.decay;
    const uint16_t p_round = IS_BF16 ? f32_to_bf16_bits(p_decayed) : f32_to_fp16_bits(p_decayed);
    const float param = IS_BF16 ? bf16_bits_to_f32(p_round) : fp16_bits_to_f32(p_round);
    const float m_old = IS_BF16 ? bf16_bits_to_f32(mt) : fp16_bits_to_f32(mt);
    const float v_old = IS_BF16 ? bf16_bits_to_f32(vt) : fp16_bits_to_f32(vt);
    const uint16_t m_new = IS_BF16
        ? f32_to_bf16_bits(s.beta1 * m_old + s.one_minus_beta1 * grad)
        : f32_to_fp16_bits(s.beta1 * m_old + s.one_minus_beta1 * grad);
    const uint16_t v_new = IS_BF16
        ? f32_to_bf16_bits(s.beta2 * v_old + s.one_minus_beta2 * grad * grad)
        : f32_to_fp16_bits(s.beta2 * v_old + s.one_minus_beta2 * grad * grad);
    const float mf = IS_BF16 ? bf16_bits_to_f32(m_new) : fp16_bits_to_f32(m_new);
    const float vf = IS_BF16 ? bf16_bits_to_f32(v_new) : fp16_bits_to_f32(v_new);
    mt = m_new;
    vt = v_new;
    const float p_out = param - mf * s.step_size / (sqrtf(vf) / s.correction + s.eps);
    pt = IS_BF16 ? f32_to_bf16_bits(p_out) : f32_to_fp16_bits(p_out);
}

template <int RoundingMode>
__global__ void __launch_bounds__(kAdamwThreads) k_fast_adamw_f32(
    FastAdamwLaunch launch, FastAdamwStep scalars
) {
    constexpr int64_t kPerBlock = static_cast<int64_t>(kAdamwThreads) * 4;
    const int total = launch.first_block[launch.count];
    int t = 0;
    for (int block = blockIdx.x; block < total; block += gridDim.x) {
        for (int lo = t, hi = launch.count - 1; ; ) {
            if (lo >= hi) { t = lo; break; }
            int mid = (lo + hi + 1) >> 1;
            if (launch.first_block[mid] <= block) lo = mid; else hi = mid - 1;
        }
        const int64_t base = static_cast<int64_t>(block - launch.first_block[t]) * kPerBlock;
        float* p = static_cast<float*>(launch.p[t]);
        float* m = static_cast<float*>(launch.m[t]);
        float* v = static_cast<float*>(launch.v[t]);
        const float* g = static_cast<const float*>(launch.g[t]);
        if (launch.vec_mode[t] == 1) {
            const int64_t i = base / 4 + threadIdx.x;
            if (i * 4 >= launch.numel[t]) continue;
            float4 gv = reinterpret_cast<const float4*>(g)[i];
            float4 mv = reinterpret_cast<const float4*>(m)[i];
            float4 vv = reinterpret_cast<const float4*>(v)[i];
            if (launch.skip_zero_moments[t] && scalars.zero_update
                    && adamw_pos_zero_f4(gv) && adamw_pos_zero_f4(mv) && adamw_pos_zero_f4(vv)) {
                if (scalars.decay != 1.0f) {
                    float4 pv = reinterpret_cast<const float4*>(p)[i];
                    reinterpret_cast<float4*>(p)[i] = make_float4(
                        pv.x * scalars.decay, pv.y * scalars.decay,
                        pv.z * scalars.decay, pv.w * scalars.decay);
                }
                continue;
            }
            float4 pv = reinterpret_cast<const float4*>(p)[i];
            fast_adamw_elem_f32<RoundingMode>(scalars, gv.x, pv.x, mv.x, vv.x);
            fast_adamw_elem_f32<RoundingMode>(scalars, gv.y, pv.y, mv.y, vv.y);
            fast_adamw_elem_f32<RoundingMode>(scalars, gv.z, pv.z, mv.z, vv.z);
            fast_adamw_elem_f32<RoundingMode>(scalars, gv.w, pv.w, mv.w, vv.w);
            reinterpret_cast<float4*>(p)[i] = pv;
            reinterpret_cast<float4*>(m)[i] = mv;
            reinterpret_cast<float4*>(v)[i] = vv;
            continue;
        }
        for (int k = 0; k < 4; ++k) {
            const int64_t i = base + static_cast<int64_t>(k) * kAdamwThreads + threadIdx.x;
            if (i >= launch.numel[t]) break;
            float param = p[i], moment = m[i], variance = v[i];
            fast_adamw_elem_f32<RoundingMode>(scalars, g[i], param, moment, variance);
            m[i] = moment;
            v[i] = variance;
            p[i] = param;
        }
    }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(kAdamwThreads) k_fast_adamw_16f(
    FastAdamwLaunch launch, FastAdamwStep scalars
) {
    constexpr int64_t kPerBlock = static_cast<int64_t>(kAdamwThreads) * 8;
    const int total = launch.first_block[launch.count];
    int t = 0;
    for (int block = blockIdx.x; block < total; block += gridDim.x) {
        for (int lo = t, hi = launch.count - 1; ; ) {
            if (lo >= hi) { t = lo; break; }
            int mid = (lo + hi + 1) >> 1;
            if (launch.first_block[mid] <= block) lo = mid; else hi = mid - 1;
        }
        const int64_t base = static_cast<int64_t>(block - launch.first_block[t]) * kPerBlock;
        uint16_t* p = static_cast<uint16_t*>(launch.p[t]);
        uint16_t* m = static_cast<uint16_t*>(launch.m[t]);
        uint16_t* v = static_cast<uint16_t*>(launch.v[t]);
        const uint16_t* g = static_cast<const uint16_t*>(launch.g[t]);
        if (launch.vec_mode[t] == 1) {
            const int64_t i = base / 8 + threadIdx.x;
            if (i * 8 >= launch.numel[t]) continue;
            uint4 gr = reinterpret_cast<const uint4*>(g)[i];
            uint4 mr = reinterpret_cast<const uint4*>(m)[i];
            uint4 vr = reinterpret_cast<const uint4*>(v)[i];
            if (launch.skip_zero_moments[t] && scalars.zero_update
                    && adamw_pos_zero_u4(gr) && adamw_pos_zero_u4(mr) && adamw_pos_zero_u4(vr)) {
                if (scalars.decay != 1.0f) {
                    uint4 pr = reinterpret_cast<const uint4*>(p)[i];
                    uint16_t* pe = reinterpret_cast<uint16_t*>(&pr);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float pf = (IS_BF16 ? bf16_bits_to_f32(pe[k]) : fp16_bits_to_f32(pe[k])) * scalars.decay;
                        pe[k] = IS_BF16 ? f32_to_bf16_bits(pf) : f32_to_fp16_bits(pf);
                    }
                    reinterpret_cast<uint4*>(p)[i] = pr;
                }
                continue;
            }
            uint4 pr = reinterpret_cast<const uint4*>(p)[i];
            const uint16_t* ge = reinterpret_cast<const uint16_t*>(&gr);
            uint16_t* pe = reinterpret_cast<uint16_t*>(&pr);
            uint16_t* me = reinterpret_cast<uint16_t*>(&mr);
            uint16_t* ve = reinterpret_cast<uint16_t*>(&vr);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                fast_adamw_elem_16f<IS_BF16>(scalars, ge[k], pe[k], me[k], ve[k]);
            }
            reinterpret_cast<uint4*>(p)[i] = pr;
            reinterpret_cast<uint4*>(m)[i] = mr;
            reinterpret_cast<uint4*>(v)[i] = vr;
            continue;
        }
        if (launch.vec_mode[t] == 2) {
            const int64_t base4 = base / 4;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int64_t i = base4 + static_cast<int64_t>(pass) * kAdamwThreads + threadIdx.x;
                if (i * 4 >= launch.numel[t]) break;
                uint2 gr = reinterpret_cast<const uint2*>(g)[i];
                uint2 pr = reinterpret_cast<const uint2*>(p)[i];
                uint2 mr = reinterpret_cast<const uint2*>(m)[i];
                uint2 vr = reinterpret_cast<const uint2*>(v)[i];
                const uint16_t* ge = reinterpret_cast<const uint16_t*>(&gr);
                uint16_t* pe = reinterpret_cast<uint16_t*>(&pr);
                uint16_t* me = reinterpret_cast<uint16_t*>(&mr);
                uint16_t* ve = reinterpret_cast<uint16_t*>(&vr);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    fast_adamw_elem_16f<IS_BF16>(scalars, ge[k], pe[k], me[k], ve[k]);
                }
                reinterpret_cast<uint2*>(p)[i] = pr;
                reinterpret_cast<uint2*>(m)[i] = mr;
                reinterpret_cast<uint2*>(v)[i] = vr;
            }
            continue;
        }
        for (int k = 0; k < 8; ++k) {
            const int64_t i = base + static_cast<int64_t>(k) * kAdamwThreads + threadIdx.x;
            if (i >= launch.numel[t]) break;
            uint16_t pt = p[i], mt = m[i], vt = v[i];
            fast_adamw_elem_16f<IS_BF16>(scalars, g[i], pt, mt, vt);
            m[i] = mt;
            v[i] = vt;
            p[i] = pt;
        }
    }
}
} // namespace

void cuda_fast_fused_adamw(
    void* const* params, void* const* moments, void* const* variances,
    const void* const* grads, const int64_t* numels, int count,
    int dtype_id, double step_val, double lr, double beta1, double beta2,
    double weight_decay, double eps, bool torch_foreach, bool scalar_recip
) {
    if (count <= 0) return;
    constexpr float kFltMin = 1.1754943508222875e-38f;
    FastAdamwStep scalars;
    scalars.step_size = static_cast<float>(lr / (1.0 - ::pow(beta1, step_val)));
    const double bc2_sqrt = ::sqrt(1.0 - ::pow(beta2, step_val));
    scalars.correction = static_cast<float>(bc2_sqrt);
    scalars.inv_correction = static_cast<float>(1.0 / bc2_sqrt);
    scalars.decay = static_cast<float>(1.0 - lr * weight_decay);
    scalars.beta1 = static_cast<float>(beta1);
    scalars.beta2 = static_cast<float>(beta2);
    scalars.one_minus_beta1 = static_cast<float>(1.0 - beta1);
    scalars.one_minus_beta2 = static_cast<float>(1.0 - beta2);
    scalars.eps = static_cast<float>(eps);
    scalars.zero_update = (scalars.beta1 >= 0.0f && scalars.beta1 <= 1.0f
        && scalars.beta2 >= 0.0f && scalars.beta2 <= 1.0f
        && ::isfinite(scalars.step_size) && !::signbit(scalars.step_size)
        && ::isfinite(scalars.correction) && scalars.correction >= kFltMin
        && ::isfinite(scalars.eps) && scalars.eps >= kFltMin) ? 1 : 0;

    const int64_t elem_bytes = (dtype_id == 0) ? 4 : 2;
    const int64_t per_block = static_cast<int64_t>(kAdamwThreads) * (dtype_id == 0 ? 4 : 8);
    FastAdamwLaunch launch;
    launch.count = 0;
    int blocks = 0;

    auto flush = [&]() {
        if (!launch.count) return;
        launch.first_block[launch.count] = blocks;
        if (dtype_id == 0 && torch_foreach && scalar_recip) {
            k_fast_adamw_f32<2><<<blocks, kAdamwThreads, 0, fast_ops_stream()>>>(launch, scalars);
        } else if (dtype_id == 0 && torch_foreach) {
            k_fast_adamw_f32<1><<<blocks, kAdamwThreads, 0, fast_ops_stream()>>>(launch, scalars);
        } else if (dtype_id == 0) {
            k_fast_adamw_f32<0><<<blocks, kAdamwThreads, 0, fast_ops_stream()>>>(launch, scalars);
        } else if (dtype_id == 1) {
            k_fast_adamw_16f<false><<<blocks, kAdamwThreads, 0, fast_ops_stream()>>>(launch, scalars);
        } else {
            k_fast_adamw_16f<true><<<blocks, kAdamwThreads, 0, fast_ops_stream()>>>(launch, scalars);
        }
        launch.count = 0;
        blocks = 0;
    };

    for (int i = 0; i < count; ++i) {
        const int64_t n = numels[i];
        if (n <= 0) continue;
        const int64_t need = (n + per_block - 1) / per_block;
        if (launch.count == kAdamwMaxTensors || static_cast<int64_t>(blocks) + need > (1 << 30)) {
            flush();
        }
        const int c = launch.count++;
        launch.p[c] = params[i];
        launch.m[c] = moments[i];
        launch.v[c] = variances[i];
        launch.g[c] = grads[i];
        launch.numel[c] = n;
        const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(params[i])
            | reinterpret_cast<uintptr_t>(moments[i])
            | reinterpret_cast<uintptr_t>(variances[i])
            | reinterpret_cast<uintptr_t>(grads[i]);
        if (dtype_id == 0) {
            launch.vec_mode[c] = (n % 4 == 0 && (ptr_bits & 15u) == 0) ? 1 : 0;
        } else {
            if (n % 8 == 0 && (ptr_bits & 15u) == 0) launch.vec_mode[c] = 1;
            else if (n % 4 == 0 && (ptr_bits & 7u) == 0) launch.vec_mode[c] = 2;
            else launch.vec_mode[c] = 0;
        }
        auto disjoint = [n, elem_bytes](const void* a, const void* b) {
            auto lhs = reinterpret_cast<uintptr_t>(a);
            auto rhs = reinterpret_cast<uintptr_t>(b);
            auto dist = lhs > rhs ? lhs - rhs : rhs - lhs;
            return dist / static_cast<uintptr_t>(elem_bytes) >= static_cast<uint64_t>(n);
        };
        launch.skip_zero_moments[c] = (launch.vec_mode[c] == 1 && n >= (1 << 18)
            && disjoint(params[i], moments[i]) && disjoint(params[i], variances[i])) ? 1 : 0;
        launch.first_block[c] = blocks;
        blocks += static_cast<int>(need);
    }
    flush();
    checkCudaErrors(cudaGetLastError());
}


// Structural scans. A transition (a,v,f) maps h to v when f!=0 (segment reset)
// and otherwise to a*h+v (or combine(h,v) for unary scans). Composition is
// ordered: the right operand is encountered later, even on reverse scans.
namespace structural_scan {

template<class T> struct State { T a, v; int f; };
template<class T> struct Tile {
    State<T> aggregate, prefix;
    unsigned status;
};
static_assert(sizeof(Tile<int32_t>) == sizeof(Tile<float>), "32-bit scan tile size mismatch");
static_assert(sizeof(Tile<int64_t>) == sizeof(Tile<double>), "64-bit scan tile size mismatch");
enum { Invalid, Aggregate, Prefix };

template<class T, bool Affine>
struct Monoid {
    int kind;
    using S = State<T>;

    __device__ __forceinline__ S identity() const {
        T v = kind == 1 ? 1 : 0;
        if constexpr (std::is_integral<T>::value) {
            if (kind == 2) v = sizeof(T) == 4 ? INT_MIN : LLONG_MIN;
            if (kind == 3) v = sizeof(T) == 4 ? INT_MAX : LLONG_MAX;
        } else {
            if (kind == 2) v = -CUDART_INF;
            if (kind == 3) v = CUDART_INF;
        }
        return {1, v, 0};
    }

    __device__ __forceinline__ S join(S l, S r) const {
        if (r.f) return r;
        if constexpr (Affine) {
            if (l.f) return {T(0), r.a * l.v + r.v, 1};
            return {r.a * l.a, r.a * l.v + r.v, 0};
        }
        if constexpr (std::is_integral<T>::value) {
            using U = typename std::make_unsigned<T>::type;
            if (kind == 0) return {1, T(U(l.v) + U(r.v)), l.f};
            if (kind == 1) return {1, T(U(l.v) * U(r.v)), l.f};
        } else {
            if (kind == 0) return {1, l.v + r.v, l.f};
            if (kind == 1) return {1, l.v * r.v, l.f};
            if (isnan(r.v)) return {1, r.v, l.f};
        }
        T mv = (kind == 2 ? r.v >= l.v : r.v <= l.v) ? r.v : l.v;
        return {1, mv, l.f};
    }

    __device__ __forceinline__ bool step_unsafe(S l, S r, S out) const {
        if constexpr (!std::is_floating_point<T>::value) return false;
        if (r.f) return false;
        constexpr T min_normal = sizeof(T) == 8 ? T(2.2250738585072014e-308) : T(1.17549435e-38f);
        if constexpr (Affine) {
            if (!isfinite(out.v)) return true;
            if (!l.f) {
                if (!isfinite(out.a)) return true;
                if (l.a != T(0) && r.a != T(0) && fabs(out.a) < min_normal) return true;
            }
            if (r.a != T(0) && l.v != T(0) && fabs(r.a * l.v) < min_normal) return true;
            return false;
        } else {
            if (kind != 1) return false;
            if (!isfinite(out.v)) return true;
            if (l.v != T(0) && r.v != T(0) && fabs(out.v) < min_normal) return true;
            return false;
        }
    }

    __device__ __forceinline__ S join_checked(S l, S r, bool& unsafe) const {
        S out = join(l, r);
        if constexpr (std::is_floating_point<T>::value) {
            if (step_unsafe(l, r, out)) unsafe = true;
        }
        return out;
    }

    __device__ __forceinline__ S warp(S s, int lane, bool* unsafe_out = nullptr) const {
        bool unsafe = false;
        #pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            S left = {__shfl_up_sync(~0u, s.a, delta),
                      __shfl_up_sync(~0u, s.v, delta),
                      __shfl_up_sync(~0u, s.f, delta)};
            if (lane >= delta) s = join_checked(left, s, unsafe);
        }
        if (unsafe_out && unsafe) *unsafe_out = true;
        return s;
    }

    // Publish immutable aggregates before looking back. Readers can pass
    // multiple unfinished predecessors and stop at the first ready prefix.
    // The status word synchronizes both payloads at device scope.
    __device__ __forceinline__ S lookback(Tile<T>* p, int tile, int64_t stride, S total,
                                          bool* unsafe_out = nullptr) const {
        S carry = identity();
        bool unsafe = false;
        if (tile) {
            p->aggregate = total;
            __threadfence();
            atomicExch(&p->status, Aggregate);
            bool has_carry = false;
            for (auto* q = p - stride;; q -= stride) {
                unsigned status;
                do { status = atomicAdd(&q->status, 0u); } while (status == Invalid);
                __threadfence();
                S prev = status == Prefix ? q->prefix : q->aggregate;
                carry = has_carry ? join_checked(prev, carry, unsafe) : prev;
                has_carry = true;
                if (status == Prefix) break;
            }
        }
        p->prefix = tile ? join_checked(carry, total, unsafe) : total;
        __threadfence();
        atomicExch(&p->status, Prefix);
        if (unsafe_out && unsafe) *unsafe_out = true;
        return carry;
    }
};

template<class V, class T>
struct Codec {
    bool bf16;
    __device__ __forceinline__ T read(V x) const {
        if constexpr (sizeof(V) == 2)
            return bf16 ? bf16_bits_to_f32(x) : fp16_bits_to_f32(x);
        else return x;
    }
    __device__ __forceinline__ V write(T x) const {
        if constexpr (sizeof(V) == 2)
            return bf16 ? f32_to_bf16_bits(x) : f32_to_fp16_bits(x);
        else return x;
    }
};

template<class V, class T, bool Affine>
__device__ __forceinline__ void scan_row_sequential(
    const V* x, const V* b, const V* init_state, const uint8_t* reset_mask,
    V* y, int64_t row, int64_t n, int64_t inner, int64_t col,
    Codec<V,T> cv, bool rev, bool excl
) {
    const T id_v = Affine ? T(0) : T(1);
    const bool has_init = (init_state != nullptr);
    T acc = has_init ? cv.read(init_state[row * inner + col]) : id_v;
    for (int64_t k = 0; k < n; ++k) {
        int64_t t = rev ? (n - 1 - k) : k;
        int64_t pos = (row * n + t) * inner + col;
        const bool rst = reset_mask ? (reset_mask[pos] != 0) : false;
        if (rst) acc = id_v;
        T before = acc;
        if constexpr (Affine) {
            T bv = cv.read(b[pos]);
            if (rst || (k == 0 && !has_init)) {
                acc = bv;
            } else if (k == 0 && rev) {
                acc = acc + bv;
            } else {
                T a = rev ? cv.read(x[pos + inner]) : cv.read(x[pos]);
                acc = a * acc + bv;
            }
        } else {
            T xv = cv.read(x[pos]);
            if (rst || (k == 0 && !has_init)) {
                acc = xv;
            } else {
                acc = acc * xv;
            }
        }
        y[pos] = cv.write(excl ? before : acc);
    }
}

template<class V, class T, bool Affine>
__global__ void scan_warp(const V* x, const V* b, const V* init_state,
                          const uint8_t* reset_mask, V* y, int64_t rows, int n,
                          Monoid<T, Affine> op, Codec<V,T> cv, bool rev, bool excl) {
    int lane = threadIdx.x & 31;
    int64_t row = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    int64_t i = row * n + (rev ? n - 1 - lane : lane);
    const bool has_init = (init_state != nullptr);
    bool rst = false;
    State<T> s = op.identity();
    bool unsafe = false;
    if (lane < n) {
        rst = reset_mask ? (reset_mask[i] != 0) : false;
        const int f_flag = (rst || (lane == 0 && !has_init)) ? 1 : 0;
        if constexpr (Affine) {
            T a_val;
            if (f_flag) a_val = T(0);
            else if (rev && lane == 0) a_val = T(1);
            else a_val = cv.read(x[i + int(rev)]);
            s = {a_val, cv.read(b[i]), f_flag};
        } else {
            s = {T(1), cv.read(x[i]), f_flag};
        }
        if constexpr (std::is_floating_point<T>::value) {
            if ((Affine || op.kind == 1) && (!isfinite(s.a) || !isfinite(s.v)))
                unsafe = true;
        }
    }
    State<T> s_incl = op.warp(s, lane, &unsafe);
    State<T> s_excl = {__shfl_up_sync(~0u, s_incl.a, 1),
                       __shfl_up_sync(~0u, s_incl.v, 1),
                       __shfl_up_sync(~0u, s_incl.f, 1)};
    if (!lane) s_excl = op.identity();
    if (has_init) {
        T h0 = cv.read(init_state[row]);
        if constexpr (std::is_floating_point<T>::value) {
            if ((Affine || op.kind == 1) && !isfinite(h0)) unsafe = true;
        }
        State<T> p_init = {Affine ? T(0) : T(1), h0, 1};
        s_incl = op.join_checked(p_init, s_incl, unsafe);
        s_excl = lane ? op.join_checked(p_init, s_excl, unsafe) : p_init;
    }
    if constexpr (std::is_floating_point<T>::value) {
        if ((Affine || op.kind == 1) && __any_sync(~0u, lane < n && unsafe)) {
            if (lane == 0) scan_row_sequential<V,T,Affine>(
                x, b, init_state, reset_mask, y, row, n, 1, 0, cv, rev, excl);
            return;
        }
    }
    if (lane < n) {
        T out_val = excl ? (rst ? op.identity().v : s_excl.v) : s_incl.v;
        y[i] = cv.write(out_val);
    }
}

// Cooperative 128-bit I/O across D for aligned [B,L,D] tiles, or across
// time for [B,D,L]. Partial tiles use predicated scalar transfers.
template<bool Store, int Width, class V>
__device__ __forceinline__ void transfer(V* global, V* local, int64_t stride,
                                           int valid, int cols) {
    constexpr int pack = 16 / sizeof(V);
    if (cols == Width && is_aligned16(global) && (Width == 2048 || stride % pack == 0)
            && valid % pack == 0) {
        for (int k = threadIdx.x * pack; k < valid; k += 256 * pack) {
            auto* g = reinterpret_cast<uint4*>(global + (k / Width) * stride + k % Width);
            auto* s = reinterpret_cast<uint4*>(local + k);
            if constexpr (Store) *g = *s;
            else *s = *g;
        }
    } else {
        for (int k = threadIdx.x; k < valid; k += 256) {
            if (k % Width >= cols) continue;
            auto* g = global + (k / Width) * stride + k % Width;
            if constexpr (Store) *g = local[k];
            else local[k] = *g;
        }
    }
}

template<class V, class T, bool Affine, bool Strided>
__global__ void scan_tile(V* x, V* b, const V* init_state, uint8_t* reset_mask,
                          V* y, unsigned* counter, int64_t rows,
                          int64_t n, int64_t inner, Monoid<T, Affine> op,
                          Codec<V,T> cv, bool rev, bool excl) {
    constexpr int width = Strided ? 32 : 2048;
    constexpr int steps = Strided ? 64 : 2048;
    using S = State<T>;
    __shared__ __align__(16) V input[2048], bias[Affine ? 2048 : 1];
    __shared__ __align__(16) uint8_t rmask[2048];
    __shared__ S sums[Strided ? 256 : 8], carry[Strided ? 32 : 1];
    __shared__ unsigned task, tile_unsafe;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Assign tickets to resident blocks, so waiting on an earlier tile
    // can never depend on scheduling a block that has not started.
    if (!tid) {
        task = counter ? atomicAdd(counter, 1u) : blockIdx.x;
        tile_unsafe = 0u;
    }
    __syncthreads();
    const int64_t groups = Strided ? (inner + 31) / 32 : 1;
    const int64_t tasks = (rows / inner) * groups;
    const int tile = task / tasks;
    const int64_t batch = (task % tasks) / groups;
    const int64_t d = (task % groups) * 32;
    const int cols = Strided ? int(min(int64_t(32), inner - d)) : width;
    const int64_t start = int64_t(tile) * steps;
    const int count = int(min(int64_t(steps), n - start));
    const int64_t base = (batch * n + (rev ? n - start - count : start)) * inner + d;
    const int valid = count * (Strided ? 32 : 1);
    int a_valid = valid - (Affine && rev && !tile ? (Strided ? 32 : 1) : 0);
    transfer<false, width>(x + base + (Affine && rev ? inner : 0), input, inner, a_valid, cols);
    if constexpr (Affine) transfer<false, width>(b + base, bias, inner, valid, cols);
    if (reset_mask) transfer<false, width>(reset_mask + base, rmask, inner, valid, cols);
    __syncthreads();

    S values[8], total = op.identity();
    bool resets[8];
    bool unsafe = false;
    const bool has_init = (init_state != nullptr);
    const int first = (Strided ? warp : tid) * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int t = first + j;
        int k = rev ? count - 1 - t : t;
        if constexpr (Strided) k = k * 32 + lane;
        bool rst = false;
        S v = op.identity();
        if (t < count && lane < cols) {
            rst = reset_mask ? (rmask[k] != 0) : false;
            const bool is_global_first = (tile == 0 && t == 0);
            const int f_flag = (rst || (is_global_first && !has_init)) ? 1 : 0;
            if constexpr (Affine) {
                T a_val;
                if (f_flag) a_val = T(0);
                else if (rev && is_global_first) a_val = T(1);
                else a_val = (k < a_valid) ? cv.read(input[k]) : T(0);
                v = {a_val, cv.read(bias[k]), f_flag};
            } else {
                v = {T(1), cv.read(input[k]), f_flag};
            }
            if constexpr (std::is_floating_point<T>::value) {
                if ((Affine || op.kind == 1) && (!isfinite(v.a) || !isfinite(v.v)))
                    unsafe = true;
            }
        }
        resets[j] = rst;
        values[j] = total;
        total = (j == 0) ? v : op.join_checked(total, v, unsafe);
        if (!excl) values[j] = total;
    }

    S before = op.identity();
    if constexpr (Strided) {
        // One warp per eight consecutive steps. Scan the eight warp
        // aggregates independently for all 32 channels.
        sums[tid] = total;
        __syncthreads();
        #pragma unroll
        for (int delta = 1; delta < 8; delta *= 2) {
            if (warp >= delta) total = op.join_checked(sums[tid - delta*32], total, unsafe);
            __syncthreads();
            sums[tid] = total;
            __syncthreads();
        }
        if (warp) before = sums[tid - 32];
    } else {
        S w = op.warp(total, lane, &unsafe);
        if (lane == 31) sums[warp] = w;
        before = {__shfl_up_sync(~0u, w.a, 1),
                  __shfl_up_sync(~0u, w.v, 1),
                  __shfl_up_sync(~0u, w.f, 1)};
        if (!lane) before = op.identity();
        __syncthreads();
        if (!warp) {
            S z = op.warp(lane < 8 ? sums[lane] : op.identity(), lane, &unsafe);
            if (lane < 8) sums[lane] = z;
        }
        __syncthreads();
        if (warp) before = lane ? op.join_checked(sums[warp - 1], before, unsafe) : sums[warp - 1];
    }
    const bool has_local_before = Strided ? (warp > 0) : (tid > 0);
    S p_init = op.identity();
    if (tile == 0 && has_init) {
        if constexpr (Strided) {
            if (lane < cols) {
                T h0 = cv.read(init_state[batch * inner + d + lane]);
                if constexpr (std::is_floating_point<T>::value) {
                    if ((Affine || op.kind == 1) && !isfinite(h0)) unsafe = true;
                }
                p_init = {Affine ? T(0) : T(1), h0, 1};
            }
        } else {
            T h0 = cv.read(init_state[batch]);
            if constexpr (std::is_floating_point<T>::value) {
                if ((Affine || op.kind == 1) && !isfinite(h0)) unsafe = true;
            }
            p_init = {Affine ? T(0) : T(1), h0, 1};
        }
    }
    if (counter) {
        if (!warp && lane < (Strided ? cols : 1)) {
            auto* desc = reinterpret_cast<Tile<T>*>(counter + 4);
            int64_t row = batch * inner + d + lane;
            S tile_total = sums[Strided ? 224 + lane : 7];
            if (tile == 0 && has_init) {
                tile_total = op.join_checked(p_init, tile_total, unsafe);
            }
            carry[lane] = op.lookback(desc + tile * rows + row, tile, rows,
                                      tile_total, &unsafe);
        }
        __syncthreads();
        if (tile) {
            S c = carry[Strided && lane < cols ? lane : 0];
            before = has_local_before ? op.join_checked(c, before, unsafe) : c;
        } else if (has_init) {
            before = has_local_before ? op.join_checked(p_init, before, unsafe) : p_init;
        }
    } else if (has_init) {
        before = has_local_before ? op.join_checked(p_init, before, unsafe) : p_init;
    }
    const bool has_before = has_local_before || (counter && tile) || (tile == 0 && has_init);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int t = first + j;
        int k = rev ? count - 1 - t : t;
        if constexpr (Strided) k = k * 32 + lane;
        if (t < count && lane < cols) {
            S out_v;
            if (excl) {
                if (resets[j]) out_v = op.identity();
                else if (j == 0) out_v = has_before ? before : op.identity();
                else out_v = has_before ? op.join_checked(before, values[j], unsafe) : values[j];
            } else {
                out_v = has_before ? op.join_checked(before, values[j], unsafe) : values[j];
            }
            input[k] = cv.write(out_v.v);
        }
    }
    if constexpr (std::is_floating_point<T>::value) {
        if (Affine || op.kind == 1) {
            if (unsafe) atomicOr(&tile_unsafe, 1u);
            __syncthreads();
            if (tile_unsafe) {
                if (!counter) {
                    if constexpr (Strided) {
                        if (warp == 0 && lane < cols) {
                            scan_row_sequential<V,T,Affine>(
                                x, b, init_state, reset_mask, y, batch, n, inner, d + lane,
                                cv, rev, excl);
                        }
                    } else {
                        if (tid == 0) {
                            scan_row_sequential<V,T,Affine>(
                                x, b, init_state, reset_mask, y, batch, n, 1, 0, cv, rev, excl);
                        }
                    }
                    return;
                }
                if (tid == 0) atomicOr(&counter[1], 1u);
            }
        }
    }
    __syncthreads();
    transfer<true, width>(y + base, input, inner, valid, cols);
}

template<class V, class T, bool Affine>
__global__ void scan_sequential_if_flagged(
    const V* x, const V* b, const V* init_state, const uint8_t* reset_mask,
    V* y, const unsigned* flag,
    int64_t outer, int64_t n, int64_t inner, Codec<V,T> cv, bool rev, bool excl
) {
    if (!*flag) return;
    int64_t total = outer * inner;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += int64_t(gridDim.x) * blockDim.x) {
        int64_t row = idx / inner;
        int64_t col = idx - row * inner;
        scan_row_sequential<V,T,Affine>(
            x, b, init_state, reset_mask, y, row, n, inner, col, cv, rev, excl);
    }
}

template<class V, class T, bool Affine>
void launch(V* x, V* b, const V* init_state, uint8_t* reset_mask, V* y,
            void* scratch, int64_t outer, int64_t n,
            int64_t inner, int dtype, int kind, bool rev, bool excl) {
    Monoid<T, Affine> op{kind};
    Codec<V,T> cv{dtype == 2};
    auto stream = fast_ops_stream();
    auto* ticket = static_cast<unsigned*>(scratch);
    int64_t rows = outer * inner;
    if (inner == 1 && n <= 32) {
        scan_warp<<<(rows + 7)/8, 256, 0, stream>>>(
            x, b, init_state, reset_mask, y, rows, int(n), op, cv, rev, excl);
    } else if (inner == 1) {
        int64_t blocks = rows * ((n + 2047) / 2048);
        scan_tile<V,T,Affine,false><<<blocks, 256, 0, stream>>>(
            x, b, init_state, reset_mask, y, ticket, rows, n, inner, op, cv, rev, excl);
        if constexpr (std::is_floating_point<T>::value) {
            if (ticket && (Affine || kind == 1)) {
                int64_t fb_blocks = (rows + 255) / 256;
                if (fb_blocks > 65535) fb_blocks = 65535;
                if (fb_blocks < 1) fb_blocks = 1;
                scan_sequential_if_flagged<V,T,Affine><<<fb_blocks, 256, 0, stream>>>(
                    x, b, init_state, reset_mask, y, ticket + 1, outer, n, inner, cv, rev, excl);
            }
        }
    } else {
        int64_t blocks = outer * ((inner + 31)/32) * ((n + 63)/64);
        scan_tile<V,T,Affine,true><<<blocks, 256, 0, stream>>>(
            x, b, init_state, reset_mask, y, ticket, rows, n, inner, op, cv, rev, excl);
        if constexpr (std::is_floating_point<T>::value) {
            if (ticket && (Affine || kind == 1)) {
                int64_t fb_blocks = (rows + 255) / 256;
                if (fb_blocks > 65535) fb_blocks = 65535;
                if (fb_blocks < 1) fb_blocks = 1;
                scan_sequential_if_flagged<V,T,Affine><<<fb_blocks, 256, 0, stream>>>(
                    x, b, init_state, reset_mask, y, ticket + 1, outer, n, inner, cv, rev, excl);
            }
        }
    }
}

} // namespace structural_scan

size_t cuda_scan_workspace(int64_t outer, int64_t n, int64_t inner, int dtype, int) {
    const int steps = inner == 1 ? 2048 : 64;
    int64_t tiles = (n + steps - 1) / steps;
    if (tiles <= 1) return 0;
    size_t bytes = dtype >= 4 ? sizeof(structural_scan::Tile<double>)
                              : sizeof(structural_scan::Tile<float>);
    return 16 + bytes * outer * inner * tiles;
}

void cuda_associative_scan(const void* x, const void* b,
                           const void* init_state, const void* reset_mask,
                           void* y, void* scratch,
                           int64_t outer, int64_t n, int64_t inner,
                           int dtype, int kind, bool rev, bool excl) {
    size_t bytes = cuda_scan_workspace(outer, n, inner, dtype, kind);
    if (bytes) checkCudaErrors(cudaMemsetAsync(scratch, 0, bytes, fast_ops_stream()));
    auto dispatch = [&](auto storage, auto acc) {
        using V = decltype(storage);
        using T = decltype(acc);
        auto* in = static_cast<V*>(const_cast<void*>(x));
        auto* bias = static_cast<V*>(const_cast<void*>(b));
        const auto* h0 = static_cast<const V*>(init_state);
        auto* rst = static_cast<uint8_t*>(const_cast<void*>(reset_mask));
        auto* out = static_cast<V*>(y);
        if constexpr (std::is_floating_point<T>::value) {
            if (b) return structural_scan::launch<V,T,true>(
                in, bias, h0, rst, out, scratch, outer, n, inner, dtype, kind, rev, excl);
        }
        structural_scan::launch<V,T,false>(
            in, bias, h0, rst, out, scratch, outer, n, inner, dtype, kind, rev, excl);
    };
    switch (dtype) {
        case 0: dispatch(0.f, 0.f); break;
        case 1: case 2: dispatch(uint16_t(0), 0.f); break;
        case 3: dispatch(0, 0); break;
        case 4: dispatch(0LL, 0LL); break;
        case 5: dispatch(0., 0.); break;
    }
    checkCudaErrors(cudaGetLastError());
}

template <int MODE, int DT>
__device__ __forceinline__ int eval_bool_reduce_elem(const void* x, int64_t i) {
    if constexpr (MODE == 0) {
        return static_cast<const uint8_t*>(x)[i] != 0 ? 1 : 0;
    } else if constexpr (DT == 0) {
        uint32_t abs_u = static_cast<const uint32_t*>(x)[i] & 0x7fffffffu;
        if constexpr (MODE == 1) return abs_u > 0x7f800000u ? 1 : 0;
        else if constexpr (MODE == 2) return abs_u == 0x7f800000u ? 1 : 0;
        else return abs_u < 0x7f800000u ? 1 : 0;
    } else if constexpr (DT == 1) {
        uint16_t abs_u = static_cast<const uint16_t*>(x)[i] & 0x7fffu;
        if constexpr (MODE == 1) return abs_u > 0x7c00u ? 1 : 0;
        else if constexpr (MODE == 2) return abs_u == 0x7c00u ? 1 : 0;
        else return abs_u < 0x7c00u ? 1 : 0;
    } else {
        uint16_t abs_u = static_cast<const uint16_t*>(x)[i] & 0x7fffu;
        if constexpr (MODE == 1) return abs_u > 0x7f80u ? 1 : 0;
        else if constexpr (MODE == 2) return abs_u == 0x7f80u ? 1 : 0;
        else return abs_u < 0x7f80u ? 1 : 0;
    }
}

template <int MODE, int DT, bool IS_ALL, bool SINGLE_BLOCK>
__global__ __launch_bounds__(256) void k_bool_reduce_all_any(
    const void* __restrict__ x, uint8_t* __restrict__ out_bool,
    int32_t* __restrict__ scratch, int64_t n
) {
    __shared__ int warp_res[8];
    int acc = IS_ALL ? 1 : 0;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        int v = eval_bool_reduce_elem<MODE, DT>(x, i);
        if constexpr (IS_ALL) {
            acc &= v;
            if (!acc) break;
        } else {
            acc |= v;
            if (acc) break;
        }
    }
    unsigned mask = 0xffffffffu;
    if constexpr (IS_ALL) {
        acc = __all_sync(mask, acc) ? 1 : 0;
    } else {
        acc = __any_sync(mask, acc) ? 1 : 0;
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_res[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        int b = (lane < 8) ? warp_res[lane] : (IS_ALL ? 1 : 0);
        if constexpr (IS_ALL) b = __all_sync(mask, b) ? 1 : 0;
        else b = __any_sync(mask, b) ? 1 : 0;
        if (lane == 0) {
            if constexpr (SINGLE_BLOCK) {
                out_bool[0] = static_cast<uint8_t>(b);
            } else {
                if constexpr (IS_ALL) {
                    if (!b) atomicAnd(scratch, 0);
                } else {
                    if (b) atomicOr(scratch, 1);
                }
            }
        }
    }
}

__global__ void k_bool_reduce_init(int32_t* scratch, int32_t init_val) {
    scratch[0] = init_val;
}

__global__ void k_bool_reduce_finish(const int32_t* scratch, uint8_t* out_bool) {
    out_bool[0] = (scratch[0] != 0) ? 1 : 0;
}

template <int MODE, int DT>
static void dispatch_bool_reduce_all_any(
    const void* x, uint8_t* out_bool, int32_t* scratch, int64_t n, int is_all
) {
    auto stream = fast_ops_stream();
    if (n <= 4096 || !scratch) {
        if (is_all) k_bool_reduce_all_any<MODE, DT, true, true><<<1, 256, 0, stream>>>(x, out_bool, nullptr, n);
        else        k_bool_reduce_all_any<MODE, DT, false, true><<<1, 256, 0, stream>>>(x, out_bool, nullptr, n);
        return;
    }
    int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 256));
    if (blocks < 1) blocks = 1;
    k_bool_reduce_init<<<1, 1, 0, stream>>>(scratch, is_all ? 1 : 0);
    if (is_all) k_bool_reduce_all_any<MODE, DT, true, false><<<blocks, 256, 0, stream>>>(x, out_bool, scratch, n);
    else        k_bool_reduce_all_any<MODE, DT, false, false><<<blocks, 256, 0, stream>>>(x, out_bool, scratch, n);
    k_bool_reduce_finish<<<1, 1, 0, stream>>>(scratch, out_bool);
}

void cuda_fast_bool_reduce_all_any(
    const void* x, uint8_t* out_bool, int32_t* scratch, int64_t n,
    int mode, int dtype_id, int is_all
) {
    if (n < 0) return;
    if (n == 0) {
        checkCudaErrors(cudaMemsetAsync(out_bool, is_all ? 1 : 0, 1, fast_ops_stream()));
        return;
    }
    if (mode == 0) {
        dispatch_bool_reduce_all_any<0, 0>(x, out_bool, scratch, n, is_all);
    } else if (mode == 1) {
        if (dtype_id == 0)      dispatch_bool_reduce_all_any<1, 0>(x, out_bool, scratch, n, is_all);
        else if (dtype_id == 1) dispatch_bool_reduce_all_any<1, 1>(x, out_bool, scratch, n, is_all);
        else if (dtype_id == 2) dispatch_bool_reduce_all_any<1, 2>(x, out_bool, scratch, n, is_all);
    } else if (mode == 2) {
        if (dtype_id == 0)      dispatch_bool_reduce_all_any<2, 0>(x, out_bool, scratch, n, is_all);
        else if (dtype_id == 1) dispatch_bool_reduce_all_any<2, 1>(x, out_bool, scratch, n, is_all);
        else if (dtype_id == 2) dispatch_bool_reduce_all_any<2, 2>(x, out_bool, scratch, n, is_all);
    } else if (mode == 3) {
        if (dtype_id == 0)      dispatch_bool_reduce_all_any<3, 0>(x, out_bool, scratch, n, is_all);
        else if (dtype_id == 1) dispatch_bool_reduce_all_any<3, 1>(x, out_bool, scratch, n, is_all);
        else if (dtype_id == 2) dispatch_bool_reduce_all_any<3, 2>(x, out_bool, scratch, n, is_all);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
