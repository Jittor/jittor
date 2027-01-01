// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA elementwise, reduction, loss, vision, and comparison kernels.
#include "elementwise_math.cuh"

namespace jittor {
using namespace fast_ops_detail;
namespace {

template <int OP>
__global__ __launch_bounds__(256) void k_fast_unary_f32_vec4(
    const float* __restrict__ x, float* __restrict__ y,
    int64_t n4, int64_t n, float p0, float p1, int flags
) {
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float4* __restrict__ y4 = reinterpret_cast<float4*>(y);
    int64_t idx0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    int64_t step2 = step << 1;
    int64_t i = idx0;
    for (; i + step < n4; i += step2) {
        float4 v0 = x4[i];
        float4 v1 = x4[i + step];
        float4 r0, r1;
        r0.x = apply_unary_f32<OP>(v0.x, p0, p1, flags);
        r0.y = apply_unary_f32<OP>(v0.y, p0, p1, flags);
        r0.z = apply_unary_f32<OP>(v0.z, p0, p1, flags);
        r0.w = apply_unary_f32<OP>(v0.w, p0, p1, flags);
        r1.x = apply_unary_f32<OP>(v1.x, p0, p1, flags);
        r1.y = apply_unary_f32<OP>(v1.y, p0, p1, flags);
        r1.z = apply_unary_f32<OP>(v1.z, p0, p1, flags);
        r1.w = apply_unary_f32<OP>(v1.w, p0, p1, flags);
        y4[i] = r0;
        y4[i + step] = r1;
    }
    if (i < n4) {
        float4 v = x4[i];
        float4 r;
        r.x = apply_unary_f32<OP>(v.x, p0, p1, flags);
        r.y = apply_unary_f32<OP>(v.y, p0, p1, flags);
        r.z = apply_unary_f32<OP>(v.z, p0, p1, flags);
        r.w = apply_unary_f32<OP>(v.w, p0, p1, flags);
        y4[i] = r;
    }
    int64_t tail_base = n4 * 4;
    if (tail_base < n && blockIdx.x == 0 && threadIdx.x < 4) {
        int64_t idx = tail_base + threadIdx.x;
        if (idx < n) y[idx] = apply_unary_f32<OP>(x[idx], p0, p1, flags);
    }
}

template <int OP>
__global__ void k_fast_unary_f32_scalar(
    const float* __restrict__ x, float* __restrict__ y,
    int64_t n, float p0, float p1, int flags
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        y[i] = apply_unary_f32<OP>(x[i], p0, p1, flags);
    }
}

template <int OP>
static void launch_unary(const float* x, float* y, int64_t n, float p0, float p1, int flags) {
    if (n >= 4 && is_aligned16(x) && is_aligned16(y)) {
        int64_t n4 = n >> 2;
        constexpr bool heavy = (OP == (int)FastUnaryOp::Lgamma || OP == (int)FastUnaryOp::Digamma || OP == (int)FastUnaryOp::Erfinv);
        int64_t eff = (!heavy && n4 >= 65536) ? ((n4 + 1) >> 1) : n4;
        k_fast_unary_f32_vec4<OP><<<grid_blocks(eff), 256, 0, fast_ops_stream()>>>(
            x, y, n4, n, p0, p1, flags);
    } else {
        k_fast_unary_f32_scalar<OP><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
            x, y, n, p0, p1, flags);
    }
}

template <int OP>
__global__ __launch_bounds__(256) void k_fast_binary_f32_vec4(
    const float* __restrict__ x, const float* __restrict__ y,
    float* __restrict__ z, int64_t n4, int64_t n
) {
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    const float4* __restrict__ y4 = reinterpret_cast<const float4*>(y);
    float4* __restrict__ z4 = reinterpret_cast<float4*>(z);
    int64_t idx0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    int64_t step2 = step << 1;
    int64_t i = idx0;
    for (; i + step < n4; i += step2) {
        float4 a0 = x4[i], b0 = y4[i];
        float4 a1 = x4[i + step], b1 = y4[i + step];
        float4 r0, r1;
        r0.x = apply_binary_f32<OP>(a0.x, b0.x);
        r0.y = apply_binary_f32<OP>(a0.y, b0.y);
        r0.z = apply_binary_f32<OP>(a0.z, b0.z);
        r0.w = apply_binary_f32<OP>(a0.w, b0.w);
        r1.x = apply_binary_f32<OP>(a1.x, b1.x);
        r1.y = apply_binary_f32<OP>(a1.y, b1.y);
        r1.z = apply_binary_f32<OP>(a1.z, b1.z);
        r1.w = apply_binary_f32<OP>(a1.w, b1.w);
        z4[i] = r0;
        z4[i + step] = r1;
    }
    if (i < n4) {
        float4 a = x4[i];
        float4 b = y4[i];
        float4 r;
        r.x = apply_binary_f32<OP>(a.x, b.x);
        r.y = apply_binary_f32<OP>(a.y, b.y);
        r.z = apply_binary_f32<OP>(a.z, b.z);
        r.w = apply_binary_f32<OP>(a.w, b.w);
        z4[i] = r;
    }
    int64_t tail_base = n4 * 4;
    if (tail_base < n && blockIdx.x == 0 && threadIdx.x < 4) {
        int64_t idx = tail_base + threadIdx.x;
        if (idx < n) z[idx] = apply_binary_f32<OP>(x[idx], y[idx]);
    }
}

template <int OP>
__global__ void k_fast_binary_f32_scalar(
    const float* __restrict__ x, const float* __restrict__ y,
    float* __restrict__ z, int64_t n
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        z[i] = apply_binary_f32<OP>(x[i], y[i]);
    }
}

template <int OP>
static void launch_binary(const float* x, const float* y, float* z, int64_t n) {
    if (n >= 4 && is_aligned16(x) && is_aligned16(y) && is_aligned16(z)) {
        int64_t n4 = n >> 2;
        int64_t eff = (n4 >= 65536) ? ((n4 + 1) >> 1) : n4;
        k_fast_binary_f32_vec4<OP><<<grid_blocks(eff), 256, 0, fast_ops_stream()>>>(x, y, z, n4, n);
    } else {
        k_fast_binary_f32_scalar<OP><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, y, z, n);
    }
}

// =========================================================================
// Fast float4 warp-per-row var/std (ZERO inner-loop divisions!)
// =========================================================================
__global__ void k_var_std_warp_f32(
    const float* __restrict__ xp, float* __restrict__ out,
    int64_t rows, int64_t width, float correction, int take_sqrt
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = (int64_t)gridDim.x * wpb;
    const bool vec4_ok = ((width & 3) == 0) && is_aligned16(xp);
    const int64_t w4 = width >> 2;

    for (int64_t row = (int64_t)blockIdx.x * wpb + wid; row < rows; row += total_w) {
        const float* r = xp + row * width;
        float sum = 0.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            for (int64_t c = lane; c < w4; c += 32) {
                float4 v = r4[c];
                sum += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (int64_t c = lane; c < width; c += 32) sum += r[c];
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        float mean = __shfl_sync(0xffffffffu, sum, 0) / (float)width;

        float sq = 0.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            for (int64_t c = lane; c < w4; c += 32) {
                float4 v = r4[c];
                float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
                sq += dx * dx + dy * dy + dz * dz + dw * dw;
            }
        } else {
            for (int64_t c = lane; c < width; c += 32) {
                float d = r[c] - mean;
                sq += d * d;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
        if (lane == 0) {
            float denom = (float)width - correction;
            float v = denom > 0.0f ? (sq / denom) : 0.0f;
            if (v < 0.0f) v = 0.0f;
            out[row] = take_sqrt ? ::sqrtf(v) : v;
        }
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

// Only thread 0 owns the result. Synchronize before reusing partials.
__device__ __forceinline__ float block_sum_256_f32(float v, float* partials) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum_f32(v);
    if (lane == 0) partials[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = lane < 8 ? partials[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ float sum4_f32(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

__device__ __forceinline__ float squared_deviations_f32(float4 v, float mean) {
    float x = v.x - mean, y = v.y - mean, z = v.z - mean, w = v.w - mean;
    return (x * x + y * y) + (z * z + w * w);
}

template <bool Vec4, bool Cache>
__global__ void k_var_std_block_f32(
    const float* __restrict__ xp, float* __restrict__ out,
    int64_t rows, int64_t width, float correction, int take_sqrt
) {
    __shared__ float partials[8], mean;
    const int tid = threadIdx.x;
    const int64_t w4 = width >> 2;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* r = xp + row * width;
        const float4* r4 = reinterpret_cast<const float4*>(r);
        // Fixed, unrolled indices keep up to 4096 elements in registers.
        float4 values[4];
        float sum = 0.0f;
        if (Cache) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = tid + i * 256;
                if (c < w4) {
                    values[i] = r4[c];
                    sum += sum4_f32(values[i]);
                }
            }
        } else if (Vec4) {
            for (int64_t c = tid; c < w4; c += 256) sum += sum4_f32(r4[c]);
        } else {
            for (int64_t c = tid; c < width; c += 256) sum += r[c];
        }
        sum = block_sum_256_f32(sum, partials);
        if (tid == 0) mean = sum / (float)width;
        __syncthreads();
        float sq = 0.0f;
        if (Cache) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (tid + i * 256 < w4) sq += squared_deviations_f32(values[i], mean);
            }
        } else if (Vec4) {
            for (int64_t c = tid; c < w4; c += 256) sq += squared_deviations_f32(r4[c], mean);
        } else {
            for (int64_t c = tid; c < width; c += 256) {
                float d = r[c] - mean;
                sq += d * d;
            }
        }
        sq = block_sum_256_f32(sq, partials);
        if (tid == 0) {
            float denom = (float)width - correction;
            float res = denom > 0.0f ? (sq / denom) : 0.0f;
            if (res < 0.0f) res = 0.0f;
            out[row] = take_sqrt ? ::sqrtf(res) : res;
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

__device__ __forceinline__ float prod_mul_risk_f32(float a, float b, uint32_t& risk) {
    float r = a * b;
    uint32_t e = __float_as_uint(r) & 0x7f800000u;
    risk |= static_cast<uint32_t>((e == 0u) || (e == 0x7f800000u));
    return r;
}

template <int STRIDE>
__device__ __forceinline__ float row_prod_f32(
    const float* __restrict__ r, int64_t width, int idx, uint32_t& risk
) {
    float acc = 1.0f;
    if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
        int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
        int64_t lead = mis ? (4 - mis) : 0;
        int64_t n4 = (width - lead) >> 2;
        int64_t tail = lead + (n4 << 2);
        if (idx < lead) acc = prod_mul_risk_f32(acc, r[idx], risk);
        const float4* r4 = reinterpret_cast<const float4*>(r + lead);
        for (int64_t c = idx; c < n4; c += STRIDE) {
            float4 v = r4[c];
            float p01 = prod_mul_risk_f32(v.x, v.y, risk);
            float p23 = prod_mul_risk_f32(v.z, v.w, risk);
            float p4 = prod_mul_risk_f32(p01, p23, risk);
            acc = prod_mul_risk_f32(acc, p4, risk);
        }
        if (tail + idx < width) acc = prod_mul_risk_f32(acc, r[tail + idx], risk);
    } else {
        for (int64_t c = idx; c < width; c += STRIDE) acc = prod_mul_risk_f32(acc, r[c], risk);
    }
    return acc;
}

struct ProdScaledF32 {
    float mant;
    int64_t exp2;
    uint32_t flags;  // bit0=nan, bit1=inf, bit2=zero, bit3=neg
};

__device__ __forceinline__ void prod_scaled_accum_f32(ProdScaledF32& p, float v) {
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

__device__ __forceinline__ void prod_scaled_merge_f32(
    ProdScaledF32& a, float bm, int64_t be, uint32_t bf
) {
    a.flags = (a.flags & 7u) | (bf & 7u) | ((a.flags ^ bf) & 8u);
    a.mant *= bm;
    a.exp2 += be;
    if (a.mant < 0.5f) { a.mant *= 2.0f; a.exp2 -= 1; }
}

__device__ __forceinline__ float prod_scaled_finalize_f32(const ProdScaledF32& p) {
    if ((p.flags & 1u) || ((p.flags & 2u) && (p.flags & 4u))) return NAN;
    if (p.flags & 2u) return (p.flags & 8u) ? -INFINITY : INFINITY;
    if (p.flags & 4u) return (p.flags & 8u) ? -0.0f : 0.0f;
    if (p.exp2 > 1024) return (p.flags & 8u) ? -INFINITY : INFINITY;
    if (p.exp2 < -1024) return (p.flags & 8u) ? -0.0f : 0.0f;
    float r = ldexpf(p.mant, static_cast<int>(p.exp2));
    return (p.flags & 8u) ? -r : r;
}

__device__ __noinline__ float prod_scaled_warp_f32(
    const float* __restrict__ r, int64_t width, int lane
) {
    ProdScaledF32 p{1.0f, 0, 0u};
    for (int64_t c = lane; c < width; c += 32) prod_scaled_accum_f32(p, r[c]);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float bm = __shfl_down_sync(0xffffffffu, p.mant, d);
        int64_t be = __shfl_down_sync(0xffffffffu, p.exp2, d);
        uint32_t bf = __shfl_down_sync(0xffffffffu, p.flags, d);
        prod_scaled_merge_f32(p, bm, be, bf);
    }
    return prod_scaled_finalize_f32(p);
}

__device__ __noinline__ float prod_scaled_block_f32(
    const float* __restrict__ r, int64_t width, int tid, int lane, int wid
) {
    __shared__ float sm[8];
    __shared__ int64_t se[8];
    __shared__ uint32_t sf[8];
    ProdScaledF32 p{1.0f, 0, 0u};
    for (int64_t c = tid; c < width; c += 256) prod_scaled_accum_f32(p, r[c]);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float bm = __shfl_down_sync(0xffffffffu, p.mant, d);
        int64_t be = __shfl_down_sync(0xffffffffu, p.exp2, d);
        uint32_t bf = __shfl_down_sync(0xffffffffu, p.flags, d);
        prod_scaled_merge_f32(p, bm, be, bf);
    }
    if (lane == 0) { sm[wid] = p.mant; se[wid] = p.exp2; sf[wid] = p.flags; }
    __syncthreads();
    float out_v = 1.0f;
    if (wid == 0) {
        p = (lane < 8) ? ProdScaledF32{sm[lane], se[lane], sf[lane]} : ProdScaledF32{1.0f, 0, 0u};
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            float bm = __shfl_down_sync(0xffffffffu, p.mant, d);
            int64_t be = __shfl_down_sync(0xffffffffu, p.exp2, d);
            uint32_t bf = __shfl_down_sync(0xffffffffu, p.flags, d);
            prod_scaled_merge_f32(p, bm, be, bf);
        }
        out_v = prod_scaled_finalize_f32(p);
    }
    return out_v;
}

__global__ __launch_bounds__(256) void k_prod_warp_f32(
    const float* __restrict__ xp, float* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const float* rp = xp + row * width;
        uint32_t risk = 0u;
        float acc = row_prod_f32<32>(rp, width, lane, risk);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc = prod_mul_risk_f32(acc, __shfl_down_sync(0xffffffffu, acc, d), risk);
        }
        float res = __shfl_sync(0xffffffffu, acc, 0);
        if (__any_sync(0xffffffffu, risk != 0u)) {
            res = prod_scaled_warp_f32(rp, width, lane);
        }
        if (lane == 0) out[row] = res;
    }
}

__global__ __launch_bounds__(256) void k_prod_block_f32(
    const float* __restrict__ xp, float* __restrict__ out, int64_t rows, int64_t width
) {
    __shared__ float s[8];
    __shared__ int sr[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* rp = xp + row * width;
        uint32_t risk = 0u;
        float acc = row_prod_f32<256>(rp, width, tid, risk);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc = prod_mul_risk_f32(acc, __shfl_down_sync(0xffffffffu, acc, d), risk);
        }
        int w_risk = __any_sync(0xffffffffu, risk != 0u) ? 1 : 0;
        if (lane == 0) { s[wid] = acc; sr[wid] = w_risk; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 1.0f;
            uint32_t r0 = (lane < 8) ? static_cast<uint32_t>(sr[lane]) : 0u;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                v = prod_mul_risk_f32(v, __shfl_down_sync(0xffffffffu, v, d), r0);
            }
            int any_r = __any_sync(0xffffffffu, r0 != 0u) ? 1 : 0;
            if (lane == 0) { s[0] = v; sr[0] = any_r; }
        }
        __syncthreads();
        float res = s[0];
        if (sr[0] != 0) {
            res = prod_scaled_block_f32(rp, width, tid, lane, wid);
        }
        if (tid == 0) out[row] = res;
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int IS_MIN, typename IdxT>
__device__ __forceinline__ bool arg_better_f32(float cv, IdxT ci, float bv, IdxT bi) {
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

template <int IS_MIN, int STRIDE>
__device__ __forceinline__ void row_arg_reduce_f32_i32(
    const float* __restrict__ r, int64_t width, int idx,
    float& best_v, int32_t& best_i, bool& has_v
) {
    has_v = false;
    best_v = 0.0f;
    best_i = 0;
    auto upd = [&](float v, int32_t pos) {
        if (!has_v || arg_better_f32<IS_MIN>(v, pos, best_v, best_i)) {
            best_v = v; best_i = pos; has_v = true;
        }
    };
    if (width >= 8 && (width & 3) == 0 && is_aligned16(r)) {
        const float4* r4 = reinterpret_cast<const float4*>(r);
        const int64_t w4 = width >> 2;
        if (idx < w4) {
            float4 v0 = r4[idx];
            int32_t b0 = static_cast<int32_t>(idx << 2);
            best_v = v0.x; best_i = b0; has_v = true;
            if (arg_better_f32<IS_MIN>(v0.y, b0 + 1, best_v, best_i)) { best_v = v0.y; best_i = b0 + 1; }
            if (arg_better_f32<IS_MIN>(v0.z, b0 + 2, best_v, best_i)) { best_v = v0.z; best_i = b0 + 2; }
            if (arg_better_f32<IS_MIN>(v0.w, b0 + 3, best_v, best_i)) { best_v = v0.w; best_i = b0 + 3; }
            for (int64_t c = idx + STRIDE; c < w4; c += STRIDE) {
                float4 v = r4[c];
                int32_t bc = static_cast<int32_t>(c << 2);
                if (arg_better_f32<IS_MIN>(v.x, bc, best_v, best_i)) { best_v = v.x; best_i = bc; }
                if (arg_better_f32<IS_MIN>(v.y, bc + 1, best_v, best_i)) { best_v = v.y; best_i = bc + 1; }
                if (arg_better_f32<IS_MIN>(v.z, bc + 2, best_v, best_i)) { best_v = v.z; best_i = bc + 2; }
                if (arg_better_f32<IS_MIN>(v.w, bc + 3, best_v, best_i)) { best_v = v.w; best_i = bc + 3; }
            }
        }
    } else if (width >= 8 && (reinterpret_cast<uintptr_t>(r) & 3u) == 0u) {
        int64_t mis = static_cast<int64_t>((reinterpret_cast<uintptr_t>(r) >> 2) & 3u);
        int64_t lead = mis ? (4 - mis) : 0;
        int64_t n4 = (width - lead) >> 2;
        int64_t tail = lead + (n4 << 2);
        if (idx < lead) upd(r[idx], static_cast<int32_t>(idx));
        const float4* r4 = reinterpret_cast<const float4*>(r + lead);
        for (int64_t c = idx; c < n4; c += STRIDE) {
            float4 v = r4[c];
            int32_t bc = static_cast<int32_t>(lead + (c << 2));
            upd(v.x, bc); upd(v.y, bc + 1); upd(v.z, bc + 2); upd(v.w, bc + 3);
        }
        if (tail + idx < width) upd(r[tail + idx], static_cast<int32_t>(tail + idx));
    } else {
        for (int64_t c = idx; c < width; c += STRIDE) upd(r[c], static_cast<int32_t>(c));
    }
}

template <int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_warp_f32_i32(
    const float* __restrict__ xp, float* __restrict__ val_out,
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
        row_arg_reduce_f32_i32<IS_MIN, 32>(xp + row * width, width, lane, best_v, best_i, has_v);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, has_v ? 1 : 0, d);
            if (oh && (!has_v || arg_better_f32<IS_MIN>(ov, oi, best_v, best_i))) {
                best_v = ov; best_i = oi; has_v = true;
            }
        }
        if (lane == 0) {
            if (val_out) val_out[row] = best_v;
            if (idx_out) idx_out[row] = static_cast<int64_t>(best_i);
        }
    }
}

template <int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_block_f32_i32(
    const float* __restrict__ xp, float* __restrict__ val_out,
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
        row_arg_reduce_f32_i32<IS_MIN, 256>(xp + row * width, width, tid, best_v, best_i, has_v);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, has_v ? 1 : 0, d);
            if (oh && (!has_v || arg_better_f32<IS_MIN>(ov, oi, best_v, best_i))) {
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
                if (oh && (!has_v || arg_better_f32<IS_MIN>(ov, oi, best_v, best_i))) {
                    best_v = ov; best_i = oi; has_v = true;
                }
            }
            if (lane == 0) {
                if (val_out) val_out[row] = best_v;
                if (idx_out) idx_out[row] = static_cast<int64_t>(best_i);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <int IS_MIN>
__global__ __launch_bounds__(256) void k_arg_reduce_warp_f32(
    const float* __restrict__ xp, float* __restrict__ val_out,
    int64_t* __restrict__ idx_out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const float* r = xp + row * width;
        bool has_v = false;
        float best_v = 0.0f;
        int64_t best_i = 0;
        for (int64_t c = lane; c < width; c += 32) {
            float v = r[c];
            if (!has_v || arg_better_f32<IS_MIN>(v, c, best_v, best_i)) {
                best_v = v; best_i = c; has_v = true;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int64_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, (int)has_v, d);
            if (oh && (!has_v || arg_better_f32<IS_MIN>(ov, oi, best_v, best_i))) {
                best_v = ov; best_i = oi; has_v = true;
            }
        }
        if (lane == 0) {
            if (val_out) val_out[row] = best_v;
            if (idx_out) idx_out[row] = best_i;
        }
    }
}

__device__ __noinline__ void scan_block_sum_f64_fallback(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t base, int64_t width, int64_t first_nf_col, int wid, int lane
) {
    __shared__ double dtotals[2][8];
    double dcarry = 0.0;
    for (int64_t tile = 0; tile < width; tile += 256) {
        int64_t c = tile + threadIdx.x;
        int64_t index = base + c;
        double dv = (c < width) ? static_cast<double>(xp[index]) : 0.0;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            double dn = __shfl_up_sync(0xffffffffu, dv, d);
            if (lane >= d) dv += dn;
        }
        double* dslot = dtotals[(tile >> 8) & 1];
        if (lane == 31) dslot[wid] = dv;
        __syncthreads();
        double dprefix = dcarry;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w == wid) dprefix = dcarry;
            dcarry += dslot[w];
        }
        if (c >= first_nf_col && c < width) yp[index] = static_cast<float>(dv + dprefix);
    }
}

// Block-wide inclusive FP32 cumsum with causal, prefix-preserving FP64 fallback:
// only outputs at or after the exact first non-finite column are replaced, so
// unaffected earlier prefixes never depend on later elements in the row.
__global__ __launch_bounds__(256) void k_scan_block_sum_f32(
    const float* __restrict__ xp, float* __restrict__ yp, int64_t rows, int64_t width
) {
    __shared__ float totals[2][8];
    __shared__ int64_t s_nf[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        float carry = 0.0f;
        int64_t my_nf = width;
        const int64_t base = row * width;
        for (int64_t tile = 0; tile < width; tile += 256) {
            int64_t c = tile + threadIdx.x;
            int64_t index = base + c;
            float v = (c < width) ? xp[index] : 0.0f;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, v, d);
                if (lane >= d) v += n;
            }
            float* slot = totals[(tile >> 8) & 1];
            if (lane == 31) slot[wid] = v;
            __syncthreads();
            float prefix = carry;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w == wid) prefix = carry;
                carry += slot[w];
            }
            float out_v = v + prefix;
            if (c < width) {
                if ((!isfinite(v) || !isfinite(prefix) || !isfinite(out_v)) && c < my_nf) {
                    my_nf = c;
                }
                yp[index] = out_v;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            int64_t o = __shfl_down_sync(0xffffffffu, my_nf, d);
            if (o < my_nf) my_nf = o;
        }
        if (lane == 0) s_nf[wid] = my_nf;
        __syncthreads();
        if (wid == 0) {
            int64_t b = (lane < 8) ? s_nf[lane] : width;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                int64_t o = __shfl_down_sync(0xffffffffu, b, d);
                if (o < b) b = o;
            }
            if (lane == 0) s_nf[0] = b;
        }
        __syncthreads();
        int64_t first_nf_col = s_nf[0];
        if (first_nf_col < width) {
            scan_block_sum_f64_fallback(xp, yp, base, width, first_nf_col, wid, lane);
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

__device__ __noinline__ void scan_warp_sum_f64_fallback(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t row_start, int64_t width, int64_t first_nf_col, int lane
) {
    double dcarry = 0.0;
    for (int64_t tile = 0; tile < width; tile += 32) {
        int64_t col = tile + lane;
        bool active = col < width;
        double dv = active ? static_cast<double>(xp[row_start + col]) : 0.0;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            double dn = __shfl_up_sync(0xffffffffu, dv, d);
            if (lane >= d) dv += dn;
        }
        dv += dcarry;
        if (active && col >= first_nf_col) yp[row_start + col] = static_cast<float>(dv);
        dcarry = __shfl_sync(0xffffffffu, dv, 31);
    }
}

__device__ __forceinline__ int scan_prod_f32_is_risky(float x) {
    uint32_t e = (__float_as_uint(x) >> 23) & 0xffu;
    return (e <= 2u || e >= 253u) ? 1 : 0;
}

template <int IS_PROD>
__global__ __launch_bounds__(256) void k_scan_warp_f32(
    const float* __restrict__ xp, float* __restrict__ yp, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = (int64_t)gridDim.x * wpb;
    for (int64_t row = (int64_t)blockIdx.x * wpb + wid; row < rows; row += total_w) {
        const int64_t row_start = row * width;
        float carry = IS_PROD ? 1.0f : 0.0f;
        int64_t seq_ckpt = 0;
        float seq_ckpt_carry = 1.0f;
        int64_t first_nf_col = width;
        for (int64_t tile = 0; tile < width; tile += 32) {
            int64_t col = tile + lane;
            bool active = col < width;
            float v_orig = active ? xp[row_start + col] : (IS_PROD ? 1.0f : 0.0f);
            float v = v_orig;
            int risky = 0;
            if constexpr (IS_PROD) {
                risky = scan_prod_f32_is_risky(carry) | scan_prod_f32_is_risky(v);
            }
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, v, d);
                if (lane >= d) {
                    v = IS_PROD ? (v * n) : (v + n);
                    if constexpr (IS_PROD) risky |= scan_prod_f32_is_risky(v);
                }
            }
            v = IS_PROD ? (v * carry) : (v + carry);
            if constexpr (IS_PROD) {
                risky |= scan_prod_f32_is_risky(v);
                if (__any_sync(0xffffffffu, risky)) {
                    float seq = seq_ckpt_carry;
                    if (seq_ckpt < tile) {
                        __syncwarp(0xffffffffu);
                        if (lane == 0) {
                            float exact = seq_ckpt_carry;
                            for (int64_t c = seq_ckpt; c < tile; ++c) {
                                exact = exact * xp[row_start + c];
                                yp[row_start + c] = exact;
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
            } else {
                unsigned nf_mask = __ballot_sync(0xffffffffu, active && !isfinite(v));
                if (nf_mask != 0u && first_nf_col == width) {
                    first_nf_col = tile + static_cast<int64_t>(__ffs(nf_mask) - 1);
                }
            }
            if (active) yp[row_start + col] = v;
            carry = __shfl_sync(0xffffffffu, v, 31);
        }
        if constexpr (!IS_PROD) {
            if (first_nf_col < width) {
                scan_warp_sum_f64_fallback(xp, yp, row_start, width, first_nf_col, lane);
            }
        }
    }
}

template <int IS_PROD>
__global__ void k_scan_strided_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += (int64_t)gridDim.x * blockDim.x) {
        int64_t o = f / inner;
        int64_t in_i = f - o * inner;
        int64_t base = o * dim_size * inner + in_i;
        float acc = IS_PROD ? 1.0f : 0.0f;
        for (int64_t k = 0; k < dim_size; ++k) {
            float v = xp[base + k * inner];
            acc = IS_PROD ? (acc * v) : (acc + v);
            yp[base + k * inner] = acc;
        }
    }
}

// =========================================================================
// Fast float4-vectorized Cross-Entropy, NLL, BCE-with-Logits
// =========================================================================
template <typename TType>
__global__ void k_ce_fwd_f32(
    const float* __restrict__ xp,
    const TType* __restrict__ tp,
    const float* __restrict__ wp,
    float* __restrict__ loss_p,
    float* __restrict__ rw_p,
    int64_t N, int64_t C,
    int has_ignore, int64_t ignore_idx,
    IndexFault* fault
) {
    __shared__ float s_buf[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool vec4_ok = ((C & 3) == 0) && is_aligned16(xp);
    const int64_t C4 = C >> 2;

    for (int64_t row = blockIdx.x; row < N; row += gridDim.x) {
        const int64_t t = (int64_t)tp[row];
        const bool ignored = (has_ignore && t == ignore_idx);
        if (!ignored && (t < 0 || t >= C)) {
            if (tid == 0) {
                if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
                    fault->index = t;
                    fault->size = C;
                    __threadfence_system();
                    fault->dim = 1;
                    __threadfence_system();
                } else {
                    printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
                           (long long)t, (long long)C);
                }
                __trap();
            }
            return;
        }
        if (ignored) {
            if (tid == 0) {
                loss_p[row] = 0.0f;
                if (rw_p) rw_p[row] = 0.0f;
            }
            continue;
        }
        const float* rx = xp + row * C;
        // Pass 1: branch-free float4 max
        float m = -CUDART_INF_F;
        if (vec4_ok) {
            const float4* rx4 = reinterpret_cast<const float4*>(rx);
            for (int64_t c = tid; c < C4; c += 256) {
                float4 v = rx4[c];
                float m0 = v.x > v.y ? v.x : v.y;
                float m1 = v.z > v.w ? v.z : v.w;
                float mv = m0 > m1 ? m0 : m1;
                if (mv > m) m = mv;
            }
        } else {
            for (int64_t c = tid; c < C; c += 256) {
                float v = rx[c];
                if (v > m) m = v;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float o = __shfl_down_sync(0xffffffffu, m, d);
            if (o > m) m = o;
        }
        if (lane == 0) s_buf[wid] = m;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_buf[lane] : -CUDART_INF_F;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                float o = __shfl_down_sync(0xffffffffu, v, d);
                if (o > v) v = o;
            }
            if (lane == 0) s_buf[0] = v;
        }
        __syncthreads();
        float row_max = s_buf[0];

        // Pass 2: branch-free float4 exp sum (hits L1/L2 cache!)
        float s = 0.0f;
        if (vec4_ok) {
            const float4* rx4 = reinterpret_cast<const float4*>(rx);
            for (int64_t c = tid; c < C4; c += 256) {
                float4 v = rx4[c];
                s += ::expf(v.x - row_max) + ::expf(v.y - row_max)
                   + ::expf(v.z - row_max) + ::expf(v.w - row_max);
            }
        } else {
            for (int64_t c = tid; c < C; c += 256) {
                s += ::expf(rx[c] - row_max);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
        if (lane == 0) s_buf[wid] = s;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_buf[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) {
                float w = wp ? wp[t] : 1.0f;
                float log_s = ::logf(v);
                loss_p[row] = (w == 0.0f) ? 0.0f : (log_s - (rx[t] - row_max)) * w;
                if (rw_p) rw_p[row] = w;
            }
        }
        __syncthreads();
    }
}

__global__ void k_loss_reduce_f32(
    const float* __restrict__ losses,
    const float* __restrict__ weights,
    float* __restrict__ out_scalar,
    int64_t N, int is_mean
) {
    __shared__ float sl[8];
    __shared__ float sw[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float ls = 0.0f, ws = 0.0f;
    for (int64_t i = tid; i < N; i += 256) {
        ls += losses[i];
        ws += weights[i];
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        ls += __shfl_down_sync(0xffffffffu, ls, d);
        ws += __shfl_down_sync(0xffffffffu, ws, d);
    }
    if (lane == 0) { sl[wid] = ls; sw[wid] = ws; }
    __syncthreads();
    if (wid == 0) {
        ls = (lane < 8) ? sl[lane] : 0.0f;
        ws = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            ls += __shfl_down_sync(0xffffffffu, ls, d);
            ws += __shfl_down_sync(0xffffffffu, ws, d);
        }
        if (lane == 0) out_scalar[0] = is_mean ? (ls / ws) : ls;
    }
}

__device__ __noinline__ void nll_f32_trap_oob(int64_t t, int64_t C, IndexFault* fault) {
    if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
        fault->index = t;
        fault->size = C;
        __threadfence_system();
        fault->dim = 1;
        __threadfence_system();
    } else {
        printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
               (long long)t, (long long)C);
    }
    __trap();
}

template <typename TType>
__global__ __launch_bounds__(256) void k_nll_fwd_reduce_1blk_f32(
    const float* __restrict__ xp, const TType* __restrict__ tp,
    const float* __restrict__ wp, float* __restrict__ out_scalar,
    int64_t N, int64_t C, int64_t ignore_idx, int is_mean, IndexFault* fault
) {
    __shared__ float sl[8];
    __shared__ float sw[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float ls = 0.0f;
    float ws = 0.0f;
    for (int64_t row = tid; row < N; row += 256) {
        int64_t t = (int64_t)tp[row];
        if (t == ignore_idx) continue;
        if (t < 0 || t >= C) {
            nll_f32_trap_oob(t, C, fault);
            return;
        }
        float w = wp ? wp[t] : 1.0f;
        if (w != 0.0f) {
            const float loss = __fmul_rn(-xp[row * C + t], w);
            ls = __fadd_rn(ls, loss);
        }
        ws += w;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        ls += __shfl_down_sync(0xffffffffu, ls, d);
        ws += __shfl_down_sync(0xffffffffu, ws, d);
    }
    if (lane == 0) { sl[wid] = ls; sw[wid] = ws; }
    __syncthreads();
    if (wid == 0) {
        ls = (lane < 8) ? sl[lane] : 0.0f;
        ws = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            ls += __shfl_down_sync(0xffffffffu, ls, d);
            ws += __shfl_down_sync(0xffffffffu, ws, d);
        }
        if (lane == 0) out_scalar[0] = is_mean ? (ls / ws) : ls;
    }
}

template <typename TType>
__global__ void k_nll_fwd_f32(
    const float* __restrict__ xp, const TType* __restrict__ tp,
    const float* __restrict__ wp, float* __restrict__ loss_p,
    float* __restrict__ rw_p, int64_t N, int64_t C,
    int64_t ignore_idx, IndexFault* fault
) {
    for (int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         row < N;
         row += (int64_t)gridDim.x * blockDim.x) {
        int64_t t = (int64_t)tp[row];
        if (t == ignore_idx) {
            loss_p[row] = 0.0f;
            if (rw_p) rw_p[row] = 0.0f;
            continue;
        }
        if (t < 0 || t >= C) {
            if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
                fault->index = t;
                fault->size = C;
                __threadfence_system();
                fault->dim = 1;
                __threadfence_system();
            } else {
                printf("[jittor] index %lld is out of bounds for dimension 1 with size %lld\n",
                       (long long)t, (long long)C);
            }
            __trap();
            return;
        }
        float w = wp ? wp[t] : 1.0f;
        loss_p[row] = (w == 0.0f) ? 0.0f : (-xp[row * C + t] * w);
        if (rw_p) rw_p[row] = w;
    }
}

__device__ __forceinline__ float bce_logits_one(float x, float t) {
    if (!::isfinite(x)) x = (x < 0.0f) ? -50.0f : 50.0f;
    float mv = (-x > 0.0f) ? -x : 0.0f;
    return (1.0f - t) * x + mv + ::log1pf(::expf(-::fabsf(x)));
}

__global__ void k_bce_elem_f32(
    const float* __restrict__ xp, const float* __restrict__ tp,
    float* __restrict__ out, int64_t n
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        out[i] = bce_logits_one(xp[i], tp[i]);
    }
}

__global__ void k_bce_reduce_f32(
    const float* __restrict__ xp, const float* __restrict__ tp,
    float* __restrict__ part, int64_t n
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        acc += bce_logits_one(xp[i], tp[i]);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) part[blockIdx.x] = v;
    }
}

__global__ void k_sum_finalize_f32(
    const float* __restrict__ part, float* __restrict__ out,
    int64_t count, float inv_scale
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int64_t i = tid; i < count; i += 256) acc += part[i];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) out[0] = v * inv_scale;
    }
}

// =========================================================================
// Fast Pooling, Grid Sample, Bilinear Resize, Affine Grid, Triu/Tril, Trace
// =========================================================================
// A warp handles one short plane, a full block handles larger planes or
// small batches. The scalar loop also handles odd strides and offset views.
template <int Threads>
__global__ void k_global_aap2d_f32(
    const float* __restrict__ xp, float* __restrict__ yp, int64_t planes, int64_t hw
) {
    constexpr int groups = 256 / Threads;
    const int tid = threadIdx.x % Threads;
    const int64_t step = (int64_t)gridDim.x * groups;
    const bool vec4 = (hw & 3) == 0 && is_aligned16(xp);
    __shared__ float partials[8];
    for (int64_t p = (int64_t)blockIdx.x * groups + threadIdx.x / Threads;
         p < planes; p += step) {
        const float* r = xp + p * hw;
        float sum = 0.0f;
        if (vec4) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            #pragma unroll 4
            for (int64_t i = tid; i < (hw >> 2); i += Threads) sum += sum4_f32(r4[i]);
        } else {
            #pragma unroll 4
            for (int64_t i = tid; i < hw; i += Threads) sum += r[i];
        }
        if (Threads == 32) {
            sum = warp_sum_f32(sum);
        } else {
            sum = block_sum_256_f32(sum, partials);
            if (p + step < planes) __syncthreads();
        }
        if (tid == 0) yp[p] = sum / (float)hw;
    }
}

template <bool Packed>
__global__ void k_avgpool2x2_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t total, int64_t h, int64_t w, int64_t oh, int64_t ow
) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t row = i / ow;
        int64_t col = i - row * ow;
        // Full-height windows can flatten the plane and row dimensions.
        int64_t skipped = h == 2 * oh ? 0 : (row / oh) * (h - 2 * oh);
        const float* top = xp + (row * 2 + skipped) * w + col * 2;
        float2 a, b;
        if (Packed) {
            a = *reinterpret_cast<const float2*>(top);
            b = *reinterpret_cast<const float2*>(top + w);
        } else {
            a = make_float2(top[0], top[1]);
            b = make_float2(top[w], top[w + 1]);
        }
        // Preserve the generic row-major addition order, including signed zero.
        yp[i] = (0.0f + a.x + a.y + b.x + b.y) * 0.25f;
    }
}

__global__ void k_aap2d_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t nc = idx / oHW;
        int64_t rem = idx - nc * oHW;
        int64_t oh = rem / oW;
        int64_t ow = rem - oh * oW;
        int64_t h0 = (oh * H) / oH;
        int64_t h1 = ((oh + 1) * H + oH - 1) / oH;
        int64_t w0 = (ow * W) / oW;
        int64_t w1 = ((ow + 1) * W + oW - 1) / oW;
        const float* plane = xp + nc * HW;
        float sum = 0.0f;
        for (int64_t ih = h0; ih < h1; ++ih) {
            int64_t ro = ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) sum += plane[ro + iw];
        }
        yp[idx] = sum / (float)((h1 - h0) * (w1 - w0));
    }
}

__global__ void k_avgpool2d_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t nc = idx / oHW;
        int64_t rem = idx - nc * oHW;
        int64_t oh = rem / oW;
        int64_t ow = rem - oh * oW;
        int64_t hs = oh * sH - pH, ws = ow * sW - pW;
        int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
        int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
        int64_t h0 = hs > 0 ? hs : 0, w0 = ws > 0 ? ws : 0;
        int64_t h1 = hs + kH < H ? hs + kH : H, w1 = ws + kW < W ? ws + kW : W;
        const float* plane = xp + nc * HW;
        float sum = 0.0f;
        for (int64_t ih = h0; ih < h1; ++ih) {
            int64_t ro = ih * W;
            for (int64_t iw = w0; iw < w1; ++iw) sum += plane[ro + iw];
        }
        int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
        int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
        if (dh < 1) dh = 1;
        if (dw < 1) dw = 1;
        yp[idx] = sum / (float)(dh * dw);
    }
}

__global__ void k_avgpool3d_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad
) {
    const int64_t oHW = oH * oW, oDHW = oD * oHW;
    const int64_t HW = H * W, DHW = D * HW;
    const int64_t total = N * C * oDHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t nc = idx / oDHW;
        int64_t rem = idx - nc * oDHW;
        int64_t od = rem / oHW; rem -= od * oHW;
        int64_t oh = rem / oW; int64_t ow = rem - oh * oW;
        int64_t ds = od * sD - pD, hs = oh * sH - pH, ws = ow * sW - pW;
        int64_t de_p = ds + kD < D + pD ? ds + kD : D + pD;
        int64_t he_p = hs + kH < H + pH ? hs + kH : H + pH;
        int64_t we_p = ws + kW < W + pW ? ws + kW : W + pW;
        int64_t d0 = ds > 0 ? ds : 0, h0 = hs > 0 ? hs : 0, w0 = ws > 0 ? ws : 0;
        int64_t d1 = ds + kD < D ? ds + kD : D;
        int64_t h1 = hs + kH < H ? hs + kH : H;
        int64_t w1 = ws + kW < W ? ws + kW : W;
        const float* vol = xp + nc * DHW;
        float sum = 0.0f;
        for (int64_t id = d0; id < d1; ++id) {
            int64_t dof = id * HW;
            for (int64_t ih = h0; ih < h1; ++ih) {
                int64_t ro = dof + ih * W;
                for (int64_t iw = w0; iw < w1; ++iw) sum += vol[ro + iw];
            }
        }
        int64_t dd = count_pad ? (de_p - ds) : (d1 - d0);
        int64_t dh = count_pad ? (he_p - hs) : (h1 - h0);
        int64_t dw = count_pad ? (we_p - ws) : (w1 - w0);
        if (dd < 1) dd = 1;
        if (dh < 1) dh = 1;
        if (dw < 1) dw = 1;
        yp[idx] = sum / (float)(dd * dh * dw);
    }
}

__device__ __forceinline__ float gs_coord_f32(float c, int64_t sz, int pad, int align) {
    float v = align ? (((c + 1.0f) * 0.5f) * (float)(sz - 1))
                    : (((c + 1.0f) * (float)sz - 1.0f) * 0.5f);
    if (pad == 1) {
        if (v < 0.0f) v = 0.0f;
        if (v > (float)(sz - 1)) v = (float)(sz - 1);
    } else if (pad == 2) {
        float tlo = align ? 0.0f : -1.0f;
        float thi = align ? (float)(2 * (sz - 1)) : (float)(2 * sz - 1);
        if (tlo == thi) {
            v = 0.0f;
        } else {
            float m = tlo * 0.5f;
            float span = (thi - tlo) * 0.5f;
            float a = ::fabsf(v - m);
            float ex = ::fmodf(a, span);
            int64_t fl = (int64_t)::floorf(a / span);
            v = ((fl & 1LL) == 0) ? (ex + m) : (span - ex + m);
        }
        if (v < 0.0f) v = 0.0f;
        if (v > (float)(sz - 1)) v = (float)(sz - 1);
    }
    return v;
}

__global__ void k_grid_sample_2d_f32(
    const float* __restrict__ xp, const float* __restrict__ gp,
    float* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int pad, int align
) {
    const int64_t oHW = oH * oW;
    const int64_t HW = H * W;
    const int64_t total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t nc = idx / oHW;
        int64_t hw = idx - nc * oHW;
        int64_t n = nc / C;
        int64_t go = (n * oHW + hw) * 2;
        float ix = gs_coord_f32(gp[go], W, pad, align);
        float iy = gs_coord_f32(gp[go + 1], H, pad, align);
        const float* plane = xp + nc * HW;
        if (mode == 1) {
            int64_t ixn = (int64_t)::rintf(ix), iyn = (int64_t)::rintf(iy);
            yp[idx] = (ixn >= 0 && ixn < W && iyn >= 0 && iyn < H) ? plane[iyn * W + ixn] : 0.0f;
        } else {
            int64_t ix0 = (int64_t)::floorf(ix), iy0 = (int64_t)::floorf(iy);
            int64_t ix1 = ix0 + 1, iy1 = iy0 + 1;
            float dx = ix - (float)ix0, dy = iy - (float)iy0;
            float dnx = (float)ix1 - ix, dny = (float)iy1 - iy;
            float val = 0.0f;
            if (iy0 >= 0 && iy0 < H && ix0 >= 0 && ix0 < W) val += plane[iy0 * W + ix0] * dnx * dny;
            if (iy1 >= 0 && iy1 < H && ix0 >= 0 && ix0 < W) val += plane[iy1 * W + ix0] * dnx * dy;
            if (iy0 >= 0 && iy0 < H && ix1 >= 0 && ix1 < W) val += plane[iy0 * W + ix1] * dx * dny;
            if (iy1 >= 0 && iy1 < H && ix1 >= 0 && ix1 < W) val += plane[iy1 * W + ix1] * dx * dy;
            yp[idx] = val;
        }
    }
}

__global__ void k_resize_bilinear_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align, int tf_mode
) {
    const int64_t oHW = oH * oW, HW = H * W, total = N * C * oHW;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t nc = idx / oHW;
        int64_t rem = idx - nc * oHW;
        int64_t oh = rem / oW, ow = rem - oh * oW;
        float x, y;
        if (align) {
            x = ((float)oh * (float)(H - 1)) / (float)(oH > 1 ? oH - 1 : 1);
            y = ((float)ow * (float)(W - 1)) / (float)(oW > 1 ? oW - 1 : 1);
        } else if (tf_mode) {
            x = ((float)oh * (float)H) / (float)oH;
            y = ((float)ow * (float)W) / (float)oW;
            if (oH > H) { if (x < 0.0f) x = 0.0f; if (x > (float)(H - 1)) x = (float)(H - 1); }
            if (oW > W) { if (y < 0.0f) y = 0.0f; if (y > (float)(W - 1)) y = (float)(W - 1); }
        } else {
            x = (((float)oh + 0.5f) * (float)H) / (float)oH - 0.5f;
            y = (((float)ow + 0.5f) * (float)W) / (float)oW - 0.5f;
            if (oH > H) { if (x < 0.0f) x = 0.0f; if (x > (float)(H - 1)) x = (float)(H - 1); }
            if (oW > W) { if (y < 0.0f) y = 0.0f; if (y > (float)(W - 1)) y = (float)(W - 1); }
        }
        int64_t fx = (int64_t)::floorf(x), fy = (int64_t)::floorf(y);
        int64_t cx = fx + 1, cy = fy + 1;
        float dx = x - (float)fx, dy = y - (float)fy;
        float dnx = 1.0f - dx, dny = 1.0f - dy;
        if (fx < 0) fx = 0; else if (fx >= H) fx = H - 1;
        if (cx < 0) cx = 0; else if (cx >= H) cx = H - 1;
        if (fy < 0) fy = 0; else if (fy >= W) fy = W - 1;
        if (cy < 0) cy = 0; else if (cy >= W) cy = W - 1;
        const float* plane = xp + nc * HW;
        float ab = dx * plane[cx * W + fy] + dnx * plane[fx * W + fy];
        float cd = dx * plane[cx * W + cy] + dnx * plane[fx * W + cy];
        yp[idx] = ab * dny + cd * dy;
    }
}

__global__ void k_affine_grid_4d_f32(
    const float* __restrict__ theta, float* __restrict__ out,
    int64_t N, int64_t H, int64_t W, int align
) {
    const int64_t HW = H * W, total = N * HW;
    const float sx = (W > 1) ? (2.0f / (float)(W - 1)) : 0.0f;
    const float sy = (H > 1) ? (2.0f / (float)(H - 1)) : 0.0f;
    const float fx = align ? 1.0f : ((float)(W - 1) / (float)W);
    const float fy = align ? 1.0f : ((float)(H - 1) / (float)H);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t n = idx / HW;
        int64_t rem = idx - n * HW;
        int64_t h = rem / W, w = rem - h * W;
        float x = (W > 1) ? (((float)w * sx - 1.0f) * fx) : 0.0f;
        float y = (H > 1) ? (((float)h * sy - 1.0f) * fy) : 0.0f;
        const float* th = theta + n * 6;
        out[idx * 2]     = th[0] * x + th[1] * y + th[2];
        out[idx * 2 + 1] = th[3] * x + th[4] * y + th[5];
    }
}

__global__ void k_triu_tril_f32(
    const float* __restrict__ xp, float* __restrict__ yp,
    int64_t batch, int64_t rows, int64_t cols, int64_t diag, int is_lower
) {
    const int64_t rc = rows * cols;
    const int64_t total = batch * rc;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t rem = idx % rc;
        int64_t r = rem / cols;
        int64_t c = rem - r * cols;
        bool keep = is_lower ? (r >= c - diag) : (r <= c - diag);
        yp[idx] = keep ? xp[idx] : 0.0f;
    }
}

__global__ void k_trace_f32(
    const float* __restrict__ xp, float* __restrict__ out,
    int64_t size, int64_t stride
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int64_t i = tid; i < size; i += 256) acc += xp[i * stride];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) out[0] = v;
    }
}


// ---- Compare (eq/ne/lt/le/gt/ge) & Compare-Scalar (used by BinaryOp) ----
template <int OP, typename T>
__device__ __forceinline__ uint8_t eval_cmp(T a, T b) {
    if constexpr (OP == 0) return a == b ? 1u : 0u;
    else if constexpr (OP == 1) return a != b ? 1u : 0u;
    else if constexpr (OP == 2) return a < b ? 1u : 0u;
    else if constexpr (OP == 3) return a <= b ? 1u : 0u;
    else if constexpr (OP == 4) return a > b ? 1u : 0u;
    else return a >= b ? 1u : 0u;
}

template <int OP>
__device__ __forceinline__ uint32_t cmp_f32x4(float4 a, float4 b) {
    return static_cast<uint32_t>(eval_cmp<OP>(a.x, b.x))
         | (static_cast<uint32_t>(eval_cmp<OP>(a.y, b.y)) << 8)
         | (static_cast<uint32_t>(eval_cmp<OP>(a.z, b.z)) << 16)
         | (static_cast<uint32_t>(eval_cmp<OP>(a.w, b.w)) << 24);
}

template <int OP>
__global__ __launch_bounds__(256) void k_cmp_f32_vec16(
    const float4* __restrict__ a4, const float4* __restrict__ b4,
    uint4* __restrict__ o16, int64_t n16
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n16;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t j = i << 2;
        uint4 r;
        r.x = cmp_f32x4<OP>(a4[j],     b4[j]);
        r.y = cmp_f32x4<OP>(a4[j + 1], b4[j + 1]);
        r.z = cmp_f32x4<OP>(a4[j + 2], b4[j + 2]);
        r.w = cmp_f32x4<OP>(a4[j + 3], b4[j + 3]);
        o16[i] = r;
    }
}

template <int OP>
__global__ __launch_bounds__(256) void k_cmp_f32_vec4(
    const float4* __restrict__ a4, const float4* __restrict__ b4,
    uint32_t* __restrict__ o4, int64_t n4
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        o4[i] = cmp_f32x4<OP>(a4[i], b4[i]);
    }
}

template <int OP, int DTYPE>
__global__ void k_cmp_fp_scalar(
    const void* __restrict__ a, const void* __restrict__ b, uint8_t* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = eval_cmp<OP>(load_elem_f32<DTYPE>(a, i), load_elem_f32<DTYPE>(b, i));
    }
}

template <int OP, typename T>
__global__ void k_cmp_typed(
    const T* __restrict__ a, const T* __restrict__ b, uint8_t* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = eval_cmp<OP>(a[i], b[i]);
    }
}

template <int OP, bool IS_BF16>
__device__ __forceinline__ uint2 cmp_16fx8(uint4 a, uint4 b) {
    float a0, a1, b0, b1;
    unpack_pair_16f<IS_BF16>(a.x, a0, a1); unpack_pair_16f<IS_BF16>(b.x, b0, b1);
    uint32_t lo = static_cast<uint32_t>(eval_cmp<OP>(a0, b0))
                | (static_cast<uint32_t>(eval_cmp<OP>(a1, b1)) << 8);
    unpack_pair_16f<IS_BF16>(a.y, a0, a1); unpack_pair_16f<IS_BF16>(b.y, b0, b1);
    lo |= (static_cast<uint32_t>(eval_cmp<OP>(a0, b0)) << 16)
        | (static_cast<uint32_t>(eval_cmp<OP>(a1, b1)) << 24);
    unpack_pair_16f<IS_BF16>(a.z, a0, a1); unpack_pair_16f<IS_BF16>(b.z, b0, b1);
    uint32_t hi = static_cast<uint32_t>(eval_cmp<OP>(a0, b0))
                | (static_cast<uint32_t>(eval_cmp<OP>(a1, b1)) << 8);
    unpack_pair_16f<IS_BF16>(a.w, a0, a1); unpack_pair_16f<IS_BF16>(b.w, b0, b1);
    hi |= (static_cast<uint32_t>(eval_cmp<OP>(a0, b0)) << 16)
        | (static_cast<uint32_t>(eval_cmp<OP>(a1, b1)) << 24);
    return make_uint2(lo, hi);
}

template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_cmp_16f_vec16(
    const uint4* __restrict__ a8, const uint4* __restrict__ b8,
    uint4* __restrict__ o16, int64_t n16
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n16;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t j = i << 1;
        uint2 r0 = cmp_16fx8<OP, IS_BF16>(a8[j],     b8[j]);
        uint2 r1 = cmp_16fx8<OP, IS_BF16>(a8[j + 1], b8[j + 1]);
        o16[i] = make_uint4(r0.x, r0.y, r1.x, r1.y);
    }
}

template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_cmp_16f_vec8(
    const uint4* __restrict__ a8, const uint4* __restrict__ b8,
    uint2* __restrict__ o8, int64_t n8
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        o8[i] = cmp_16fx8<OP, IS_BF16>(a8[i], b8[i]);
    }
}

template <int OP>
static void dispatch_cmp_op(const void* a, const void* b, uint8_t* out, int64_t n, int dtype_id) {
    if (dtype_id == 0) {
        if ((n & 15) == 0 && is_aligned16(a) && is_aligned16(b) && is_aligned16(out)) {
            int64_t n16 = n >> 4;
            k_cmp_f32_vec16<OP><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
                static_cast<const float4*>(a), static_cast<const float4*>(b),
                reinterpret_cast<uint4*>(out), n16);
        } else if ((n & 3) == 0 && is_aligned16(a) && is_aligned16(b) && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0)) {
            int64_t n4 = n >> 2;
            k_cmp_f32_vec4<OP><<<grid_blocks(n4), 256, 0, fast_ops_stream()>>>(
                static_cast<const float4*>(a), static_cast<const float4*>(b),
                reinterpret_cast<uint32_t*>(out), n4);
        } else {
            k_cmp_fp_scalar<OP, 0><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(a, b, out, n);
        }
    } else if (dtype_id == 1) {
        if ((n & 15) == 0 && is_aligned16(a) && is_aligned16(b) && is_aligned16(out)) {
            int64_t n16 = n >> 4;
            k_cmp_16f_vec16<OP, false><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(a), static_cast<const uint4*>(b),
                reinterpret_cast<uint4*>(out), n16);
        } else if ((n & 7) == 0 && is_aligned16(a) && is_aligned16(b) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0)) {
            int64_t n8 = n >> 3;
            k_cmp_16f_vec8<OP, false><<<grid_blocks(n8), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(a), static_cast<const uint4*>(b),
                reinterpret_cast<uint2*>(out), n8);
        } else {
            k_cmp_fp_scalar<OP, 1><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(a, b, out, n);
        }
    } else if (dtype_id == 2) {
        if ((n & 15) == 0 && is_aligned16(a) && is_aligned16(b) && is_aligned16(out)) {
            int64_t n16 = n >> 4;
            k_cmp_16f_vec16<OP, true><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(a), static_cast<const uint4*>(b),
                reinterpret_cast<uint4*>(out), n16);
        } else if ((n & 7) == 0 && is_aligned16(a) && is_aligned16(b) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0)) {
            int64_t n8 = n >> 3;
            k_cmp_16f_vec8<OP, true><<<grid_blocks(n8), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(a), static_cast<const uint4*>(b),
                reinterpret_cast<uint2*>(out), n8);
        } else {
            k_cmp_fp_scalar<OP, 2><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(a, b, out, n);
        }
    } else if (dtype_id == 3) {
        k_cmp_typed<OP, int32_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
            static_cast<const int32_t*>(a), static_cast<const int32_t*>(b), out, n);
    } else if (dtype_id == 4) {
        k_cmp_typed<OP, int64_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
            static_cast<const int64_t*>(a), static_cast<const int64_t*>(b), out, n);
    } else if (dtype_id == 5) {
        k_cmp_typed<OP, uint8_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), out, n);
    }
}

template <int OP>
__device__ __forceinline__ uint32_t cmp_scalar_f32x4(float4 a, float s) {
    return static_cast<uint32_t>(eval_cmp<OP>(a.x, s))
         | (static_cast<uint32_t>(eval_cmp<OP>(a.y, s)) << 8)
         | (static_cast<uint32_t>(eval_cmp<OP>(a.z, s)) << 16)
         | (static_cast<uint32_t>(eval_cmp<OP>(a.w, s)) << 24);
}

template <int OP>
__global__ __launch_bounds__(256) void k_cmp_scalar_f32_vec16(
    const float4* __restrict__ a4, float s, uint4* __restrict__ o16, int64_t n16
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n16;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t j = i << 2;
        o16[i] = make_uint4(
            cmp_scalar_f32x4<OP>(a4[j],     s),
            cmp_scalar_f32x4<OP>(a4[j + 1], s),
            cmp_scalar_f32x4<OP>(a4[j + 2], s),
            cmp_scalar_f32x4<OP>(a4[j + 3], s));
    }
}

template <int OP, bool IS_BF16>
__device__ __forceinline__ uint2 cmp_scalar_16fx8(uint4 a, float s) {
    float a0, a1;
    unpack_pair_16f<IS_BF16>(a.x, a0, a1);
    uint32_t lo = static_cast<uint32_t>(eval_cmp<OP>(a0, s)) | (static_cast<uint32_t>(eval_cmp<OP>(a1, s)) << 8);
    unpack_pair_16f<IS_BF16>(a.y, a0, a1);
    lo |= (static_cast<uint32_t>(eval_cmp<OP>(a0, s)) << 16) | (static_cast<uint32_t>(eval_cmp<OP>(a1, s)) << 24);
    unpack_pair_16f<IS_BF16>(a.z, a0, a1);
    uint32_t hi = static_cast<uint32_t>(eval_cmp<OP>(a0, s)) | (static_cast<uint32_t>(eval_cmp<OP>(a1, s)) << 8);
    unpack_pair_16f<IS_BF16>(a.w, a0, a1);
    hi |= (static_cast<uint32_t>(eval_cmp<OP>(a0, s)) << 16) | (static_cast<uint32_t>(eval_cmp<OP>(a1, s)) << 24);
    return make_uint2(lo, hi);
}

template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_cmp_scalar_16f_vec16(
    const uint4* __restrict__ a8, float s, uint4* __restrict__ o16, int64_t n16
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n16;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t j = i << 1;
        uint2 r0 = cmp_scalar_16fx8<OP, IS_BF16>(a8[j],     s);
        uint2 r1 = cmp_scalar_16fx8<OP, IS_BF16>(a8[j + 1], s);
        o16[i] = make_uint4(r0.x, r0.y, r1.x, r1.y);
    }
}

template <int OP, int DTYPE>
__global__ void k_cmp_scalar_fp(const void* __restrict__ xp, float s, uint8_t* __restrict__ out, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = load_elem_f32<DTYPE>(xp, i);
        out[i] = eval_cmp<OP>(v, s);
    }
}

template <int OP, typename T>
__global__ void k_cmp_scalar_int(const T* __restrict__ xp, T s, uint8_t* __restrict__ out, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = eval_cmp<OP>(xp[i], s);
    }
}

template <int OP>
static void dispatch_cmp_scalar_op(const void* x, double scalar, uint8_t* out, int64_t n, int dtype_id) {
    if (dtype_id == 0) {
        float sf = static_cast<float>(scalar);
        if ((n & 15) == 0 && is_aligned16(x) && is_aligned16(out)) {
            int64_t n16 = n >> 4;
            k_cmp_scalar_f32_vec16<OP><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
                static_cast<const float4*>(x), sf, reinterpret_cast<uint4*>(out), n16);
        } else {
            k_cmp_scalar_fp<OP, 0><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, sf, out, n);
        }
    } else if (dtype_id == 1) {
        float sf = static_cast<float>(scalar);
        if ((n & 15) == 0 && is_aligned16(x) && is_aligned16(out)) {
            int64_t n16 = n >> 4;
            k_cmp_scalar_16f_vec16<OP, false><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(x), sf, reinterpret_cast<uint4*>(out), n16);
        } else {
            k_cmp_scalar_fp<OP, 1><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, sf, out, n);
        }
    } else if (dtype_id == 2) {
        float sf = static_cast<float>(scalar);
        if ((n & 15) == 0 && is_aligned16(x) && is_aligned16(out)) {
            int64_t n16 = n >> 4;
            k_cmp_scalar_16f_vec16<OP, true><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(x), sf, reinterpret_cast<uint4*>(out), n16);
        } else {
            k_cmp_scalar_fp<OP, 2><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, sf, out, n);
        }
    } else if (dtype_id == 3) {
        k_cmp_scalar_int<OP, int32_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(static_cast<const int32_t*>(x), static_cast<int32_t>(scalar), out, n);
    } else if (dtype_id == 4) {
        k_cmp_scalar_int<OP, int64_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(static_cast<const int64_t*>(x), static_cast<int64_t>(scalar), out, n);
    }
}

} // namespace

void cuda_fast_unary_f32(
    FastUnaryOp op, const float* x, float* y, int64_t n,
    float p0, float p1, int flags
) {
    if (n <= 0) return;
    switch (op) {
        case FastUnaryOp::Exp:         launch_unary<(int)FastUnaryOp::Exp>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Log:         launch_unary<(int)FastUnaryOp::Log>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Log1p:       launch_unary<(int)FastUnaryOp::Log1p>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Log2:        launch_unary<(int)FastUnaryOp::Log2>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Exp2:        launch_unary<(int)FastUnaryOp::Exp2>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Expm1:       launch_unary<(int)FastUnaryOp::Expm1>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sqrt:        launch_unary<(int)FastUnaryOp::Sqrt>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Rsqrt:       launch_unary<(int)FastUnaryOp::Rsqrt>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Reciprocal:  launch_unary<(int)FastUnaryOp::Reciprocal>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Abs:         launch_unary<(int)FastUnaryOp::Abs>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Neg:         launch_unary<(int)FastUnaryOp::Neg>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sin:         launch_unary<(int)FastUnaryOp::Sin>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Cos:         launch_unary<(int)FastUnaryOp::Cos>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Tan:         launch_unary<(int)FastUnaryOp::Tan>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Tanh:        launch_unary<(int)FastUnaryOp::Tanh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sigmoid:     launch_unary<(int)FastUnaryOp::Sigmoid>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Relu:        launch_unary<(int)FastUnaryOp::Relu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Erf:         launch_unary<(int)FastUnaryOp::Erf>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Floor:       launch_unary<(int)FastUnaryOp::Floor>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Ceil:        launch_unary<(int)FastUnaryOp::Ceil>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Round:       launch_unary<(int)FastUnaryOp::Round>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Trunc:       launch_unary<(int)FastUnaryOp::Trunc>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sign:        launch_unary<(int)FastUnaryOp::Sign>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Deg2Rad:     launch_unary<(int)FastUnaryOp::Deg2Rad>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Rad2Deg:     launch_unary<(int)FastUnaryOp::Rad2Deg>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Lgamma:      launch_unary<(int)FastUnaryOp::Lgamma>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Digamma:     launch_unary<(int)FastUnaryOp::Digamma>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Clamp:       launch_unary<(int)FastUnaryOp::Clamp>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Hardswish:   launch_unary<(int)FastUnaryOp::Hardswish>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Hardsigmoid: launch_unary<(int)FastUnaryOp::Hardsigmoid>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Hardtanh:    launch_unary<(int)FastUnaryOp::Hardtanh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Elu:         launch_unary<(int)FastUnaryOp::Elu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Celu:        launch_unary<(int)FastUnaryOp::Celu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Selu:        launch_unary<(int)FastUnaryOp::Selu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Softplus:    launch_unary<(int)FastUnaryOp::Softplus>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Mish:        launch_unary<(int)FastUnaryOp::Mish>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Logsigmoid:  launch_unary<(int)FastUnaryOp::Logsigmoid>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Gelu:        launch_unary<(int)FastUnaryOp::Gelu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::GeluTanh:    launch_unary<(int)FastUnaryOp::GeluTanh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Silu:        launch_unary<(int)FastUnaryOp::Silu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::LeakyRelu:   launch_unary<(int)FastUnaryOp::LeakyRelu>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Asin:        launch_unary<(int)FastUnaryOp::Asin>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Acos:        launch_unary<(int)FastUnaryOp::Acos>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Atan:        launch_unary<(int)FastUnaryOp::Atan>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sinh:        launch_unary<(int)FastUnaryOp::Sinh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Cosh:        launch_unary<(int)FastUnaryOp::Cosh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Asinh:       launch_unary<(int)FastUnaryOp::Asinh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Acosh:       launch_unary<(int)FastUnaryOp::Acosh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Atanh:       launch_unary<(int)FastUnaryOp::Atanh>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Erfinv:      launch_unary<(int)FastUnaryOp::Erfinv>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Tanhshrink:  launch_unary<(int)FastUnaryOp::Tanhshrink>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Square:      launch_unary<(int)FastUnaryOp::Square>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Softsign:    launch_unary<(int)FastUnaryOp::Softsign>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Trigamma:    launch_unary<(int)FastUnaryOp::Trigamma>(x, y, n, p0, p1, flags); break;
    }
    checkCudaErrors(cudaGetLastError());
}

__global__ __launch_bounds__(256) void k_fast_cast_copy(
    void* __restrict__ dst, int dst_dt, const void* __restrict__ src, int src_dt, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        float v;
        if (src_dt == 0) v = static_cast<const float*>(src)[i];
        else if (src_dt == 1) v = fp16_bits_to_f32(static_cast<const uint16_t*>(src)[i]);
        else v = bf16_bits_to_f32(static_cast<const uint16_t*>(src)[i]);
        if (dst_dt == 0) static_cast<float*>(dst)[i] = v;
        else if (dst_dt == 1) static_cast<uint16_t*>(dst)[i] = f32_to_fp16_bits(v);
        else static_cast<uint16_t*>(dst)[i] = f32_to_bf16_bits(v);
    }
}

template <int SRC_DT, bool UNIT_ALPHA>
__global__ __launch_bounds__(256) void k_fast_inplace_add_f32_vec4(
    float* dst, const void* src, float alpha, int64_t n4, int64_t n
) {
    float4* d4 = reinterpret_cast<float4*>(dst);
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n4; i += step) {
        float4 dv = d4[i];
        float s0, s1, s2, s3;
        if constexpr (SRC_DT == 0) {
            float4 sv = reinterpret_cast<const float4*>(src)[i];
            s0 = sv.x; s1 = sv.y; s2 = sv.z; s3 = sv.w;
        } else {
            uint2 sv = reinterpret_cast<const uint2*>(src)[i];
            unpack_pair_16f<SRC_DT == 2>(sv.x, s0, s1);
            unpack_pair_16f<SRC_DT == 2>(sv.y, s2, s3);
        }
        if constexpr (UNIT_ALPHA) {
            dv.x += s0; dv.y += s1; dv.z += s2; dv.w += s3;
        } else {
            dv.x += s0 * alpha; dv.y += s1 * alpha; dv.z += s2 * alpha; dv.w += s3 * alpha;
        }
        d4[i] = dv;
    }
    int64_t tail = n4 * 4;
    if (tail < n && blockIdx.x == 0 && threadIdx.x < 4) {
        int64_t k = tail + threadIdx.x;
        if (k < n) {
            float s;
            if constexpr (SRC_DT == 0) s = static_cast<const float*>(src)[k];
            else if constexpr (SRC_DT == 1) s = fp16_bits_to_f32(static_cast<const uint16_t*>(src)[k]);
            else s = bf16_bits_to_f32(static_cast<const uint16_t*>(src)[k]);
            dst[k] = UNIT_ALPHA ? (dst[k] + s) : (dst[k] + s * alpha);
        }
    }
}

template <int SRC_DT, bool UNIT_ALPHA>
__global__ __launch_bounds__(256) void k_fast_inplace_add_f32_scalar(
    float* dst, const void* src, float alpha, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        float s;
        if constexpr (SRC_DT == 0) s = static_cast<const float*>(src)[i];
        else if constexpr (SRC_DT == 1) s = fp16_bits_to_f32(static_cast<const uint16_t*>(src)[i]);
        else s = bf16_bits_to_f32(static_cast<const uint16_t*>(src)[i]);
        dst[i] = UNIT_ALPHA ? (dst[i] + s) : (dst[i] + s * alpha);
    }
}

template <bool UNIT_ALPHA, bool INVERT>
__global__ __launch_bounds__(256) void k_fast_inplace_add_f32_bool(
    float* dst, const uint8_t* src, float alpha, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        bool bit = (src[i] != 0);
        if constexpr (INVERT) bit = !bit;
        float s = bit ? 1.0f : 0.0f;
        dst[i] = UNIT_ALPHA ? (dst[i] + s) : (dst[i] + s * alpha);
    }
}

template <int DT>
__global__ __launch_bounds__(256) void k_fast_inplace_mul_scalar(
    void* __restrict__ dst, float scale, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        if constexpr (DT == 0) {
            static_cast<float*>(dst)[i] *= scale;
        } else if constexpr (DT == 1) {
            uint16_t* p = static_cast<uint16_t*>(dst);
            p[i] = f32_to_fp16_bits(fp16_bits_to_f32(p[i]) * scale);
        } else {
            uint16_t* p = static_cast<uint16_t*>(dst);
            p[i] = f32_to_bf16_bits(bf16_bits_to_f32(p[i]) * scale);
        }
    }
}

void cuda_fast_cast_copy(
    void* dst, int dst_dtype_id, const void* src, int src_dtype_id, int64_t n
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n, 256);
    k_fast_cast_copy<<<blocks, 256, 0, fast_ops_stream()>>>(dst, dst_dtype_id, src, src_dtype_id, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_inplace_add_f32(
    float* dst, const void* src, int src_dtype_id, float alpha, int64_t n
) {
    if (n <= 0) return;
    const bool unit = (alpha == 1.0f);
    if (src_dtype_id == 3 || src_dtype_id == 4) {
        int blocks = grid_blocks(n, 256);
        const auto* sb = static_cast<const uint8_t*>(src);
        if (src_dtype_id == 4) {
            if (unit) k_fast_inplace_add_f32_bool<true, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, sb, alpha, n);
            else      k_fast_inplace_add_f32_bool<false, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, sb, alpha, n);
        } else {
            if (unit) k_fast_inplace_add_f32_bool<true, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, sb, alpha, n);
            else      k_fast_inplace_add_f32_bool<false, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, sb, alpha, n);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    const bool src_aligned = (src_dtype_id == 0)
        ? is_aligned16(src)
        : ((reinterpret_cast<uintptr_t>(src) & 7u) == 0);
    const bool vec_ok = (n >= 4) && is_aligned16(dst) && src_aligned;
    if (vec_ok) {
        int64_t n4 = n / 4;
        int blocks = grid_blocks(n4, 256);
        if (src_dtype_id == 0) {
            if (unit) k_fast_inplace_add_f32_vec4<0, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n4, n);
            else k_fast_inplace_add_f32_vec4<0, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n4, n);
        } else if (src_dtype_id == 1) {
            if (unit) k_fast_inplace_add_f32_vec4<1, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n4, n);
            else k_fast_inplace_add_f32_vec4<1, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n4, n);
        } else {
            if (unit) k_fast_inplace_add_f32_vec4<2, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n4, n);
            else k_fast_inplace_add_f32_vec4<2, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n4, n);
        }
    } else {
        int blocks = grid_blocks(n, 256);
        if (src_dtype_id == 0) {
            if (unit) k_fast_inplace_add_f32_scalar<0, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n);
            else k_fast_inplace_add_f32_scalar<0, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n);
        } else if (src_dtype_id == 1) {
            if (unit) k_fast_inplace_add_f32_scalar<1, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n);
            else k_fast_inplace_add_f32_scalar<1, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n);
        } else {
            if (unit) k_fast_inplace_add_f32_scalar<2, true><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n);
            else k_fast_inplace_add_f32_scalar<2, false><<<blocks, 256, 0, fast_ops_stream()>>>(dst, src, alpha, n);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

template <bool IS_BF16, bool UNIT_ALPHA>
__global__ __launch_bounds__(256) void k_fast_inplace_add_same16(
    uint16_t* dst, const uint16_t* src, float alpha, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        float d = IS_BF16 ? bf16_bits_to_f32(dst[i]) : fp16_bits_to_f32(dst[i]);
        float s = IS_BF16 ? bf16_bits_to_f32(src[i]) : fp16_bits_to_f32(src[i]);
        float r = UNIT_ALPHA ? (d + s) : (d + s * alpha);
        dst[i] = IS_BF16 ? f32_to_bf16_bits(r) : f32_to_fp16_bits(r);
    }
}

void cuda_fast_inplace_add_same16(
    void* dst, const void* src, int dtype_id, float alpha, int64_t n
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n, 256);
    const bool unit = (alpha == 1.0f);
    auto* d = static_cast<uint16_t*>(dst);
    auto* s = static_cast<const uint16_t*>(src);
    if (dtype_id == 2) {
        if (unit) k_fast_inplace_add_same16<true, true><<<blocks, 256, 0, fast_ops_stream()>>>(d, s, alpha, n);
        else k_fast_inplace_add_same16<true, false><<<blocks, 256, 0, fast_ops_stream()>>>(d, s, alpha, n);
    } else {
        if (unit) k_fast_inplace_add_same16<false, true><<<blocks, 256, 0, fast_ops_stream()>>>(d, s, alpha, n);
        else k_fast_inplace_add_same16<false, false><<<blocks, 256, 0, fast_ops_stream()>>>(d, s, alpha, n);
    }
    checkCudaErrors(cudaGetLastError());
}

template <int DT, typename ScaleT>
__global__ __launch_bounds__(256) void k_fast_inplace_mul_scalar_ptr(
    void* __restrict__ dst, const ScaleT* __restrict__ scale_ptr, int64_t n
) {
    const float scale = static_cast<float>(*scale_ptr);
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        if constexpr (DT == 0) {
            static_cast<float*>(dst)[i] *= scale;
        } else if constexpr (DT == 1) {
            uint16_t* p = static_cast<uint16_t*>(dst);
            p[i] = f32_to_fp16_bits(fp16_bits_to_f32(p[i]) * scale);
        } else {
            uint16_t* p = static_cast<uint16_t*>(dst);
            p[i] = f32_to_bf16_bits(bf16_bits_to_f32(p[i]) * scale);
        }
    }
}

template <int DT>
__global__ __launch_bounds__(256) void k_fast_inplace_div_scalar(
    void* __restrict__ dst, float divisor, int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t step = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += step) {
        if constexpr (DT == 0) {
            static_cast<float*>(dst)[i] /= divisor;
        } else if constexpr (DT == 1) {
            uint16_t* p = static_cast<uint16_t*>(dst);
            p[i] = f32_to_fp16_bits(fp16_bits_to_f32(p[i]) / divisor);
        } else {
            uint16_t* p = static_cast<uint16_t*>(dst);
            p[i] = f32_to_bf16_bits(bf16_bits_to_f32(p[i]) / divisor);
        }
    }
}

void cuda_fast_inplace_mul_scalar(
    void* dst, int dtype_id, float scale, int64_t n
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n, 256);
    if (dtype_id == 0) k_fast_inplace_mul_scalar<0><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale, n);
    else if (dtype_id == 1) k_fast_inplace_mul_scalar<1><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale, n);
    else k_fast_inplace_mul_scalar<2><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_inplace_mul_scalar_ptr(
    void* dst, int dtype_id, const float* scale_ptr, int64_t n
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n, 256);
    if (dtype_id == 0) k_fast_inplace_mul_scalar_ptr<0, float><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale_ptr, n);
    else if (dtype_id == 1) k_fast_inplace_mul_scalar_ptr<1, float><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale_ptr, n);
    else k_fast_inplace_mul_scalar_ptr<2, float><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale_ptr, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_inplace_mul_scalar_ptr_f64(
    void* dst, int dtype_id, const double* scale_ptr, int64_t n
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n, 256);
    if (dtype_id == 0) k_fast_inplace_mul_scalar_ptr<0, double><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale_ptr, n);
    else if (dtype_id == 1) k_fast_inplace_mul_scalar_ptr<1, double><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale_ptr, n);
    else k_fast_inplace_mul_scalar_ptr<2, double><<<blocks, 256, 0, fast_ops_stream()>>>(dst, scale_ptr, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_inplace_div_scalar(
    void* dst, int dtype_id, float divisor, int64_t n
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n, 256);
    if (dtype_id == 0) k_fast_inplace_div_scalar<0><<<blocks, 256, 0, fast_ops_stream()>>>(dst, divisor, n);
    else if (dtype_id == 1) k_fast_inplace_div_scalar<1><<<blocks, 256, 0, fast_ops_stream()>>>(dst, divisor, n);
    else k_fast_inplace_div_scalar<2><<<blocks, 256, 0, fast_ops_stream()>>>(dst, divisor, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_binary_f32(
    FastBinaryOp op, const float* x, const float* y, float* z, int64_t n
) {
    if (n <= 0) return;
    switch (op) {
        case FastBinaryOp::Pow:       launch_binary<(int)FastBinaryOp::Pow>(x, y, z, n); break;
        case FastBinaryOp::Atan2:     launch_binary<(int)FastBinaryOp::Atan2>(x, y, z, n); break;
        case FastBinaryOp::Add:       launch_binary<(int)FastBinaryOp::Add>(x, y, z, n); break;
        case FastBinaryOp::Sub:       launch_binary<(int)FastBinaryOp::Sub>(x, y, z, n); break;
        case FastBinaryOp::Mul:       launch_binary<(int)FastBinaryOp::Mul>(x, y, z, n); break;
        case FastBinaryOp::Div:       launch_binary<(int)FastBinaryOp::Div>(x, y, z, n); break;
        case FastBinaryOp::Maximum:   launch_binary<(int)FastBinaryOp::Maximum>(x, y, z, n); break;
        case FastBinaryOp::Minimum:   launch_binary<(int)FastBinaryOp::Minimum>(x, y, z, n); break;
        case FastBinaryOp::Hypot:     launch_binary<(int)FastBinaryOp::Hypot>(x, y, z, n); break;
        case FastBinaryOp::LogAddExp: launch_binary<(int)FastBinaryOp::LogAddExp>(x, y, z, n); break;
        case FastBinaryOp::FloorDiv:  launch_binary<(int)FastBinaryOp::FloorDiv>(x, y, z, n); break;
        case FastBinaryOp::Fmod:      launch_binary<(int)FastBinaryOp::Fmod>(x, y, z, n); break;
        case FastBinaryOp::Remainder: launch_binary<(int)FastBinaryOp::Remainder>(x, y, z, n); break;
        case FastBinaryOp::GeluTanhBackward: launch_binary<(int)FastBinaryOp::GeluTanhBackward>(x, y, z, n); break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_var_std_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width,
    float correction, int take_sqrt
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_var_std_warp_f32<<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width, correction, take_sqrt);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if ((width & 3) != 0 || !is_aligned16(x)) {
            k_var_std_block_f32<false, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, out, rows, width, correction, take_sqrt);
        } else if (width <= 4096) {
            k_var_std_block_f32<true, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, out, rows, width, correction, take_sqrt);
        } else {
            k_var_std_block_f32<true, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, out, rows, width, correction, take_sqrt);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_prod_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= 1024 && rows >= 8) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_prod_warp_f32<<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_prod_block_f32<<<blocks, 256, 0, fast_ops_stream()>>>(x, out, rows, width);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_arg_reduce_lastdim_f32(
    const float* x, float* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min
) {
    if (rows <= 0 || width <= 0) return;
    if (width <= INT32_MAX) {
        if (width <= 1024 && rows >= 8) {
            int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
            if (is_min) k_arg_reduce_warp_f32_i32<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            else        k_arg_reduce_warp_f32_i32<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
        } else {
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (is_min) k_arg_reduce_block_f32_i32<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
            else        k_arg_reduce_block_f32_i32<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
        }
    } else {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (is_min) k_arg_reduce_warp_f32<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
        else        k_arg_reduce_warp_f32<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, val_out, idx_out, rows, width);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scan_f32(
    const float* x, float* y, int64_t outer, int64_t dim_size,
    int64_t inner, int is_prod
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0) return;
    if (inner == 1) {
        if (!is_prod && dim_size >= 512 && dim_size <= 16384 && outer >= 2 && outer <= 2048) {
            int blocks = static_cast<int>(std::min<int64_t>(outer, 65535));
            k_scan_block_sum_f32<<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
        } else {
            int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
            if (is_prod) k_scan_warp_f32<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
            else         k_scan_warp_f32<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size);
        }
    } else {
        int64_t fibers = outer * inner;
        if (is_prod) k_scan_strided_f32<1><<<grid_blocks(fibers), 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size, inner);
        else         k_scan_strided_f32<0><<<grid_blocks(fibers), 256, 0, fast_ops_stream()>>>(x, y, outer, dim_size, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_entropy_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int has_ignore, int64_t ignore_idx,
    int red_mode, IndexFault* fault
) {
    if (N <= 0 || C <= 0) return;
    cuda_fast_cross_entropy_fused_fwd(
        x, target, target_is_i64, weight, out,
        nullptr, temp_losses, temp_weights,
        N, C, has_ignore, ignore_idx, red_mode, /*dtype_id=*/0, /*out_f32=*/1, fault);
}

void cuda_fast_nll_loss_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int64_t ignore_idx,
    int red_mode, IndexFault* fault
) {
    if (N <= 0 || C <= 0) return;
    if (red_mode != 0 && (N <= 1024 || !temp_losses || !temp_weights)) {
        const int is_mean = (red_mode == 2) ? 1 : 0;
        if (target_is_i64) {
            k_nll_fwd_reduce_1blk_f32<int64_t><<<1, 256, 0, fast_ops_stream()>>>(
                x, static_cast<const int64_t*>(target), weight, out,
                N, C, ignore_idx, is_mean, fault);
        } else {
            k_nll_fwd_reduce_1blk_f32<int32_t><<<1, 256, 0, fast_ops_stream()>>>(
                x, static_cast<const int32_t*>(target), weight, out,
                N, C, ignore_idx, is_mean, fault);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    float* loss_dst = (red_mode == 0) ? out : temp_losses;
    float* rw_dst = (red_mode == 0) ? nullptr : temp_weights;
    if (target_is_i64) {
        k_nll_fwd_f32<int64_t><<<grid_blocks(N), 256, 0, fast_ops_stream()>>>(
            x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst,
            N, C, ignore_idx, fault);
    } else {
        k_nll_fwd_f32<int32_t><<<grid_blocks(N), 256, 0, fast_ops_stream()>>>(
            x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst,
            N, C, ignore_idx, fault);
    }
    if (red_mode != 0) {
        k_loss_reduce_f32<<<1, 256, 0, fast_ops_stream()>>>(
            temp_losses, temp_weights, out, N, red_mode == 2 ? 1 : 0);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_bce_with_logits_f32(
    const float* x, const float* target, float* out, float* part_buf,
    int64_t n, int n_blocks, int red_mode
) {
    if (n <= 0) return;
    if (red_mode == 0) {
        k_bce_elem_f32<<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, target, out, n);
    } else {
        k_bce_reduce_f32<<<n_blocks, 256, 0, fast_ops_stream()>>>(x, target, part_buf, n);
        float inv_scale = (red_mode == 2) ? (1.0f / (float)n) : 1.0f;
        k_sum_finalize_f32<<<1, 256, 0, fast_ops_stream()>>>(part_buf, out, n_blocks, inv_scale);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_adaptive_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    int64_t total = N * C * oH * oW;
    if (total <= 0) return;
    if (oH == 1 && oW == 1 && H * W >= 32) {
        if (H * W < 4096 && total >= 128) {
            k_global_aap2d_f32<32><<<grid_blocks(total, 8), 256, 0, fast_ops_stream()>>>(
                x, y, total, H * W);
        } else {
            k_global_aap2d_f32<256><<<grid_blocks(total, 1), 256, 0, fast_ops_stream()>>>(
                x, y, total, H * W);
        }
    } else {
        k_aap2d_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(x, y, N, C, H, W, oH, oW);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW,
    int64_t pH, int64_t pW, int count_pad
) {
    int64_t total = N * C * oH * oW;
    if (total <= 0) return;
    if (kH == 2 && kW == 2 && sH == 2 && sW == 2 && pH == 0 && pW == 0 &&
        oH <= H / 2 && oW <= W / 2) {
        if ((W & 1) == 0 && (reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
            k_avgpool2x2_f32<true><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
                x, y, total, H, W, oH, oW);
        } else {
            k_avgpool2x2_f32<false><<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
                x, y, total, H, W, oH, oW);
        }
    } else {
        k_avgpool2d_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
            x, y, N, C, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_avg_pool3d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t D, int64_t H, int64_t W,
    int64_t oD, int64_t oH, int64_t oW,
    int64_t kD, int64_t kH, int64_t kW,
    int64_t sD, int64_t sH, int64_t sW,
    int64_t pD, int64_t pH, int64_t pW, int count_pad
) {
    int64_t total = N * C * oD * oH * oW;
    if (total <= 0) return;
    k_avgpool3d_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
        x, y, N, C, D, H, W, oD, oH, oW, kD, kH, kW, sD, sH, sW, pD, pH, pW, count_pad);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_grid_sample_2d_f32(
    const float* x, const float* grid, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int mode, int padding_mode, int align_corners
) {
    int64_t total = N * C * oH * oW;
    if (total <= 0) return;
    k_grid_sample_2d_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
        x, grid, y, N, C, H, W, oH, oW, mode, padding_mode, align_corners);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_resize_bilinear_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW,
    int align_corners, int tf_mode
) {
    int64_t total = N * C * oH * oW;
    if (total <= 0) return;
    k_resize_bilinear_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
        x, y, N, C, H, W, oH, oW, align_corners, tf_mode);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_affine_grid_4d_f32(
    const float* theta, float* out,
    int64_t N, int64_t H, int64_t W, int align_corners
) {
    int64_t total = N * H * W;
    if (total <= 0) return;
    k_affine_grid_4d_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
        theta, out, N, H, W, align_corners);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_triu_tril_f32(
    const float* x, float* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    int64_t total = batch * rows * cols;
    if (total <= 0) return;
    k_triu_tril_f32<<<grid_blocks(total), 256, 0, fast_ops_stream()>>>(
        x, y, batch, rows, cols, diagonal, is_lower);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_trace_f32(
    const float* x, float* out, int64_t size, int64_t stride
) {
    if (size <= 0) return;
    k_trace_f32<<<1, 256, 0, fast_ops_stream()>>>(x, out, size, stride);
    checkCudaErrors(cudaGetLastError());
}


void cuda_fast_compare(
    const void* a, const void* b, uint8_t* out, int64_t n, int op, int dtype_id
) {
    if (n <= 0) return;
    switch (op) {
        case 0: dispatch_cmp_op<0>(a, b, out, n, dtype_id); break;
        case 1: dispatch_cmp_op<1>(a, b, out, n, dtype_id); break;
        case 2: dispatch_cmp_op<2>(a, b, out, n, dtype_id); break;
        case 3: dispatch_cmp_op<3>(a, b, out, n, dtype_id); break;
        case 4: dispatch_cmp_op<4>(a, b, out, n, dtype_id); break;
        case 5: dispatch_cmp_op<5>(a, b, out, n, dtype_id); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_compare_scalar(
    const void* x, double scalar, uint8_t* out, int64_t n, int op, int dtype_id
) {
    if (n <= 0) return;
    switch (op) {
        case 0: dispatch_cmp_scalar_op<0>(x, scalar, out, n, dtype_id); break;
        case 1: dispatch_cmp_scalar_op<1>(x, scalar, out, n, dtype_id); break;
        case 2: dispatch_cmp_scalar_op<2>(x, scalar, out, n, dtype_id); break;
        case 3: dispatch_cmp_scalar_op<3>(x, scalar, out, n, dtype_id); break;
        case 4: dispatch_cmp_scalar_op<4>(x, scalar, out, n, dtype_id); break;
        case 5: dispatch_cmp_scalar_op<5>(x, scalar, out, n, dtype_id); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
