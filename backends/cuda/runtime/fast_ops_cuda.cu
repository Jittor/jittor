// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled float4-vectorized CUDA kernels for eager C++ fast paths.
// Compiled once with the CUDA backend; launched directly on cudaStreamPerThread
// with zero JIT, zero JitKey hashing, and zero graph-fusion overhead.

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

#include "core/common.h"
#include "helper_cuda.h"
#include "cublas_row_product.h"
#include "ops/composite/index_bounds.h"
#include "runtime/cuda_fast_ops.h"

namespace jittor {
namespace {

static inline int grid_blocks(int64_t work, int threads = 256) {
    int64_t b = (work + threads - 1) / threads;
    if (b < 1) b = 1;
    if (b > 65535) b = 65535;
    return static_cast<int>(b);
}

__host__ __device__ static inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ float f_signed_powf(float x, float y) {
    if (x < 0.0f && ::floorf(y) == y)
        return ::powf(-x, y) * (::fmodf(y, 2.0f) != 0.0f ? -1.0f : 1.0f);
    return ::powf(x, y);
}

__device__ __forceinline__ float f_digamma_f32(float x) {
    constexpr float PSI_10 = 2.25175258906672110764f;
    if (x == 0.0f) return ::copysignf(CUDART_INF_F, -x);
    bool x_is_int = (x == ::truncf(x));
    if (x < 0.0f) {
        if (x_is_int) return ::nanf("");
        float q = 0.0f;
        float r = ::modff(x, &q);
        float pi_over_tan = 3.14159265358979323846f / ::tanf(3.14159265358979323846f * r);
        return f_digamma_f32(1.0f - x) - pi_over_tan;
    }
    float result = 0.0f;
    while (x < 10.0f) {
        result -= 1.0f / x;
        x += 1.0f;
    }
    if (x == 10.0f) return result + PSI_10;
    static constexpr float A[7] = {
         8.33333333333333333333e-2f,
        -2.10927960927960927961e-2f,
         7.57575757575757575758e-3f,
        -4.16666666666666666667e-3f,
         3.96825396825396825397e-3f,
        -8.33333333333333333333e-3f,
         8.33333333333333333333e-2f,
    };
    float y = 0.0f;
    if (x < 1.0e17f) {
        float z = 1.0f / (x * x);
        float p = A[0];
        #pragma unroll
        for (int i = 1; i <= 6; ++i) p = p * z + A[i];
        y = z * p;
    }
    return result + ::logf(x) - (0.5f / x) - y;
}

template <int OP>
__device__ __forceinline__ float apply_unary_f32(float x, float p0, float p1, int flags) {
    switch (OP) {
        case (int)FastUnaryOp::Exp:         return ::expf(x);
        case (int)FastUnaryOp::Log:         return ::logf(x);
        case (int)FastUnaryOp::Log1p:       return ::log1pf(x);
        case (int)FastUnaryOp::Log2:        return ::log2f(x);
        case (int)FastUnaryOp::Exp2:        return ::exp2f(x);
        case (int)FastUnaryOp::Expm1:       return ::expm1f(x);
        case (int)FastUnaryOp::Sqrt:        return ::sqrtf(x);
        case (int)FastUnaryOp::Rsqrt:       return ::rsqrtf(x);
        case (int)FastUnaryOp::Reciprocal:  return 1.0f / x;
        case (int)FastUnaryOp::Abs:         return ::fabsf(x);
        case (int)FastUnaryOp::Neg:         return -x;
        case (int)FastUnaryOp::Sin:         return ::sinf(x);
        case (int)FastUnaryOp::Cos:         return ::cosf(x);
        case (int)FastUnaryOp::Tan:         return ::tanf(x);
        case (int)FastUnaryOp::Tanh:        return ::tanhf(x);
        case (int)FastUnaryOp::Sigmoid:     return 1.0f / (1.0f + ::expf(-x));
        case (int)FastUnaryOp::Relu:        return x > 0.0f ? x : 0.0f;
        case (int)FastUnaryOp::Erf:         return ::erff(x);
        case (int)FastUnaryOp::Floor:       return ::floorf(x);
        case (int)FastUnaryOp::Ceil:        return ::ceilf(x);
        case (int)FastUnaryOp::Round:       return ::rintf(x);
        case (int)FastUnaryOp::Trunc:       return ::truncf(x);
        case (int)FastUnaryOp::Sign:        return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case (int)FastUnaryOp::Deg2Rad:     return x * 0.017453292519943295f;
        case (int)FastUnaryOp::Rad2Deg:     return x * 57.29577951308232f;
        case (int)FastUnaryOp::Lgamma:      return ::lgammaf(x);
        case (int)FastUnaryOp::Digamma:     return f_digamma_f32(x);
        case (int)FastUnaryOp::Clamp: {
            if (::isnan(x)) return x;
            float v = x;
            if ((flags & 1) && v < p0) v = p0;
            if ((flags & 2) && v > p1) v = p1;
            return v;
        }
        case (int)FastUnaryOp::Hardswish: {
            if (::isnan(x)) return x;
            if (x <= -3.0f) return 0.0f;
            if (x >= 3.0f) return x;
            return x * (x + 3.0f) * (1.0f / 6.0f);
        }
        case (int)FastUnaryOp::Hardsigmoid: {
            if (::isnan(x)) return x;
            if (x <= -3.0f) return 0.0f;
            if (x >= 3.0f) return 1.0f;
            return (x + 3.0f) * (1.0f / 6.0f);
        }
        case (int)FastUnaryOp::Hardtanh: {
            if (::isnan(x)) return x;
            return x < p0 ? p0 : (x > p1 ? p1 : x);
        }
        case (int)FastUnaryOp::Elu:         return x > 0.0f ? x : p0 * ::expm1f(x);
        case (int)FastUnaryOp::Celu:        return x > 0.0f ? x : p0 * ::expm1f(x / p0);
        case (int)FastUnaryOp::Selu: {
            const float a = 1.6732632423543772848170429916717f;
            const float s = 1.0507009873554804934193349852946f;
            return x > 0.0f ? (s * x) : (s * a * ::expm1f(x));
        }
        case (int)FastUnaryOp::Softplus: {
            float bx = p0 * x;
            return bx > p1 ? x : (::log1pf(::expf(bx)) / p0);
        }
        case (int)FastUnaryOp::Mish: {
            float sp = x > 20.0f ? x : ::log1pf(::expf(x));
            return x * ::tanhf(sp);
        }
        case (int)FastUnaryOp::Logsigmoid: {
            float m = x < 0.0f ? x : 0.0f;
            return m - ::log1pf(::expf(-::fabsf(x)));
        }
        case (int)FastUnaryOp::Gelu:        return 0.5f * x * (1.0f + ::erff(x * 0.7071067811865476f));
        case (int)FastUnaryOp::GeluTanh: {
            const float cubic = x * x * x;
            const float inner = 0.7978845608028654f * __fadd_rn(x, __fmul_rn(0.044715f, cubic));
            return (0.5f * x) * (1.0f + ::tanhf(inner));
        }
        case (int)FastUnaryOp::Silu:        return x / (1.0f + ::expf(-x));
        case (int)FastUnaryOp::LeakyRelu:   return x >= 0.0f ? x : p0 * x;
        default:                            return x;
    }
}

template <int OP>
__global__ void k_fast_unary_f32_vec4(
    const float* __restrict__ x, float* __restrict__ y,
    int64_t n4, int64_t n, float p0, float p1, int flags
) {
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    float4* __restrict__ y4 = reinterpret_cast<float4*>(y);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n4;
         i += (int64_t)gridDim.x * blockDim.x) {
        float4 v = x4[i];
        float4 r;
        r.x = apply_unary_f32<OP>(v.x, p0, p1, flags);
        r.y = apply_unary_f32<OP>(v.y, p0, p1, flags);
        r.z = apply_unary_f32<OP>(v.z, p0, p1, flags);
        r.w = apply_unary_f32<OP>(v.w, p0, p1, flags);
        y4[i] = r;
    }
    int64_t tail_base = n4 * 4;
    if (blockIdx.x == 0 && threadIdx.x < 4) {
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
        k_fast_unary_f32_vec4<OP><<<grid_blocks(n4), 256, 0, cudaStreamPerThread>>>(
            x, y, n4, n, p0, p1, flags);
    } else {
        k_fast_unary_f32_scalar<OP><<<grid_blocks(n), 256, 0, cudaStreamPerThread>>>(
            x, y, n, p0, p1, flags);
    }
}

template <int OP>
__device__ __forceinline__ float apply_binary_f32(float a, float b) {
    switch (OP) {
        case (int)FastBinaryOp::Pow:       return f_signed_powf(a, b);
        case (int)FastBinaryOp::Atan2:     return ::atan2f(a, b);
        case (int)FastBinaryOp::Add:       return a + b;
        case (int)FastBinaryOp::Sub:       return a - b;
        case (int)FastBinaryOp::Mul:       return a * b;
        case (int)FastBinaryOp::Div:       return a / b;
        case (int)FastBinaryOp::Maximum:   return (::isnan(a) || ::isnan(b)) ? ::nanf("") : (a > b ? a : b);
        case (int)FastBinaryOp::Minimum:   return (::isnan(a) || ::isnan(b)) ? ::nanf("") : (a < b ? a : b);
        case (int)FastBinaryOp::Hypot:     return ::hypotf(a, b);
        case (int)FastBinaryOp::LogAddExp: {
            if (a == b && ::isinf(a)) return a;
            float m = a > b ? a : b;
            float d = ::fabsf(a - b);
            return m + ::log1pf(::expf(-d));
        }
        default: return a;
    }
}

template <int OP>
__global__ void k_fast_binary_f32_vec4(
    const float* __restrict__ x, const float* __restrict__ y,
    float* __restrict__ z, int64_t n4, int64_t n
) {
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    const float4* __restrict__ y4 = reinterpret_cast<const float4*>(y);
    float4* __restrict__ z4 = reinterpret_cast<float4*>(z);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n4;
         i += (int64_t)gridDim.x * blockDim.x) {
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
    if (blockIdx.x == 0 && threadIdx.x < 4) {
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
        k_fast_binary_f32_vec4<OP><<<grid_blocks(n4), 256, 0, cudaStreamPerThread>>>(x, y, z, n4, n);
    } else {
        k_fast_binary_f32_scalar<OP><<<grid_blocks(n), 256, 0, cudaStreamPerThread>>>(x, y, z, n);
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

__global__ void k_var_std_block_f32(
    const float* __restrict__ xp, float* __restrict__ out,
    int64_t rows, int64_t width, float correction, int take_sqrt
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* r = xp + row * width;
        float sum = 0.0f;
        for (int64_t c = tid; c < width; c += 256) sum += r[c];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0) s[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) s[0] = v / (float)width;
        }
        __syncthreads();
        float mean = s[0];
        float sq = 0.0f;
        for (int64_t c = tid; c < width; c += 256) {
            float d = r[c] - mean;
            sq += d * d;
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
        if (lane == 0) s[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (lane == 0) {
                float denom = (float)width - correction;
                float res = denom > 0.0f ? (v / denom) : 0.0f;
                if (res < 0.0f) res = 0.0f;
                out[row] = take_sqrt ? ::sqrtf(res) : res;
            }
        }
        __syncthreads();
    }
}

__global__ void k_prod_warp_f32(
    const float* __restrict__ xp, float* __restrict__ out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = (int64_t)gridDim.x * wpb;
    const bool vec4_ok = ((width & 3) == 0) && is_aligned16(xp);
    const int64_t w4 = width >> 2;
    for (int64_t row = (int64_t)blockIdx.x * wpb + wid; row < rows; row += total_w) {
        const float* r = xp + row * width;
        float acc = 1.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            for (int64_t c = lane; c < w4; c += 32) {
                float4 v = r4[c];
                acc *= (v.x * v.y) * (v.z * v.w);
            }
        } else {
            for (int64_t c = lane; c < width; c += 32) acc *= r[c];
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc *= __shfl_down_sync(0xffffffffu, acc, d);
        if (lane == 0) out[row] = acc;
    }
}

template <int IS_MIN>
__global__ void k_arg_reduce_warp_f32(
    const float* __restrict__ xp, float* __restrict__ val_out,
    int64_t* __restrict__ idx_out, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = (int64_t)gridDim.x * wpb;
    const bool vec4_ok = ((width & 3) == 0) && is_aligned16(xp);
    const int64_t w4 = width >> 2;

    for (int64_t row = (int64_t)blockIdx.x * wpb + wid; row < rows; row += total_w) {
        const float* r = xp + row * width;
        bool has_v = false;
        float best_v = 0.0f;
        int64_t best_i = 0;

        auto update = [&](float v, int64_t i) {
            if (!has_v) {
                best_v = v; best_i = i; has_v = true;
            } else {
                bool better = IS_MIN ? (v < best_v) : (v > best_v);
                if (better) { best_v = v; best_i = i; }
            }
        };

        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            for (int64_t c = lane; c < w4; c += 32) {
                float4 v = r4[c];
                int64_t base = c << 2;
                update(v.x, base);
                update(v.y, base + 1);
                update(v.z, base + 2);
                update(v.w, base + 3);
            }
        } else {
            for (int64_t c = lane; c < width; c += 32) update(r[c], c);
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, d);
            int64_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int oh = __shfl_down_sync(0xffffffffu, (int)has_v, d);
            if (oh) {
                if (!has_v) {
                    best_v = ov; best_i = oi; has_v = true;
                } else {
                    bool better = IS_MIN ? ((ov < best_v) || (ov == best_v && oi < best_i))
                                         : ((ov > best_v) || (ov == best_v && oi < best_i));
                    if (better) { best_v = ov; best_i = oi; }
                }
            }
        }
        if (lane == 0) {
            val_out[row] = best_v;
            idx_out[row] = best_i;
        }
    }
}

template <int IS_PROD>
__global__ void k_scan_warp_f32(
    const float* __restrict__ xp, float* __restrict__ yp, int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = (int64_t)gridDim.x * wpb;
    for (int64_t row = (int64_t)blockIdx.x * wpb + wid; row < rows; row += total_w) {
        const int64_t row_start = row * width;
        float carry = IS_PROD ? 1.0f : 0.0f;
        for (int64_t tile = 0; tile < width; tile += 32) {
            int64_t col = tile + lane;
            bool active = col < width;
            float v = active ? xp[row_start + col] : (IS_PROD ? 1.0f : 0.0f);
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, v, d);
                if (lane >= d) v = IS_PROD ? (v * n) : (v + n);
            }
            v = IS_PROD ? (v * carry) : (v + carry);
            if (active) yp[row_start + col] = v;
            carry = __shfl_sync(0xffffffffu, v, 31);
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
                loss_p[row] = (log_s - (rx[t] - row_max)) * w;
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
        loss_p[row] = -xp[row * C + t] * w;
        if (rw_p) rw_p[row] = w;
    }
}

__device__ __forceinline__ float bce_logits_one(float x, float t) {
    if (x < -50.0f) x = -50.0f;
    else if (x > 50.0f) x = 50.0f;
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

} // namespace

bool cuda_fast_row_product_f32(
        const float* input, const float* weight, float* output,
        int64_t inner, int64_t columns, int64_t batches) {
    return batches == 1
        ? row_product::launch<float>(input, weight, nullptr, output, inner, columns)
        : row_product::launch<float, false, true>(
            input, weight, nullptr, output, inner, columns, batches);
}

bool cuda_fast_row_product_f32_supports(
        const float* input, const float* weight, int64_t inner, int64_t columns) {
    return row_product::supports(input, weight, inner, columns, 1);
}

namespace {
template<class T>
__global__ void cat_pair(
        const T* left, const T* right, T* output, unsigned left_width,
        unsigned right_width, unsigned count) {
    const unsigned width = left_width + right_width;
    const unsigned step = blockDim.x * gridDim.x;
    for (unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
            index < count; index += step) {
        const unsigned row = index / width;
        const unsigned column = index - row * width;
        output[index] = column < left_width ? left[row * left_width + column]
            : right[row * right_width + column - left_width];
    }
}

template<class T>
void launch_cat(const void* left, const void* right, void* output,
                unsigned left_width, unsigned right_width, unsigned count) {
    cat_pair<<<std::min((count + 255) / 256, 4096u), 256, 0, cudaStreamPerThread>>>(
        static_cast<const T*>(left), static_cast<const T*>(right), static_cast<T*>(output),
        left_width, right_width, count);
}

template<int Warps, class T>
__device__ T norm_row_sum(T value, T* partial, T* result) {
    const int lane = threadIdx.x % 32;
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if (Warps == 1) return __shfl_sync(0xffffffff, value, 0);
    if (lane == 0) partial[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        T sum = lane < Warps ? partial[lane] : T(0);
        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) *result = sum;
    }
    __syncthreads();
    return *result;
}

__device__ __forceinline__ float4 norm_load(const float* data, int pack, bool aligned) {
    if (aligned) return reinterpret_cast<const float4*>(data)[pack];
    data += 4 * pack;
    return make_float4(data[0], data[1], data[2], data[3]);
}

template<int Threads, int PacksPerThread>
__global__ void layer_norm_f32(const float* input, const float* weight,
                               const float* bias, float* output, int width, double eps) {
    const auto first = int64_t(blockIdx.x) * width;
    input += first;
    output += first;
    const int packs = width / 4;
    const bool aligned = is_aligned16(input);
    constexpr int warps = Threads / 32;
    __shared__ float sums[warps], squares[warps], sum, square;
    float4 values[PacksPerThread];
    float total = 0;
    #pragma unroll
    for (int block = 0; block < PacksPerThread; ++block) {
        const int pack = block * blockDim.x + threadIdx.x;
        if (pack >= packs) break;
        const auto v = values[block] = norm_load(input, pack, aligned);
        total += v.x + v.y + v.z + v.w;
    }
    const float mean = norm_row_sum<warps>(total, sums, &sum) / float(width);
    total = 0;
    #pragma unroll
    for (int block = 0; block < PacksPerThread; ++block) {
        const int pack = block * blockDim.x + threadIdx.x;
        if (pack >= packs) break;
        auto& v = values[block];
        v.x -= mean;
        v.y -= mean;
        v.z -= mean;
        v.w -= mean;
        total += __fmul_rn(v.x, v.x) + __fmul_rn(v.y, v.y)
            + __fmul_rn(v.z, v.z) + __fmul_rn(v.w, v.w);
    }
    const float variance = norm_row_sum<warps>(total, squares, &square);
    if (isfinite(variance)) {
        const float rstd = rsqrtf(variance / float(width) + float(eps));
        const bool weight_aligned = is_aligned16(weight);
        const bool bias_aligned = is_aligned16(bias);
        #pragma unroll
        for (int block = 0; block < PacksPerThread; ++block) {
            const int pack = block * blockDim.x + threadIdx.x;
            if (pack >= packs) break;
            const auto v = values[block];
            const auto w = norm_load(weight, pack, weight_aligned);
            const auto b = bias ? norm_load(bias, pack, bias_aligned) : make_float4(0, 0, 0, 0);
            reinterpret_cast<float4*>(output)[pack] = make_float4(
                __fadd_rn(__fmul_rn(v.x * rstd, w.x), b.x),
                __fadd_rn(__fmul_rn(v.y * rstd, w.y), b.y),
                __fadd_rn(__fmul_rn(v.z * rstd, w.z), b.z),
                __fadd_rn(__fmul_rn(v.w * rstd, w.w), b.w));
        }
    } else {
        // As in the JIT kernel, finite large inputs can overflow an FP32
        // partial sum or variance even though the normalized result is finite.
        __shared__ double wide_sums[warps], wide_squares[warps], wide_sum, wide_square;
        double local = 0;
        for (int i = threadIdx.x; i < width; i += blockDim.x) local += double(input[i]);
        const double average = norm_row_sum<warps>(local, wide_sums, &wide_sum) / double(width);
        local = 0;
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const double centered = double(input[i]) - average;
            local += __dmul_rn(centered, centered);
        }
        const double var = norm_row_sum<warps>(local, wide_squares, &wide_square) / double(width);
        const double rstd = 1.0 / sqrt(var + eps);
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            output[i] = __dadd_rn(__dmul_rn((double(input[i]) - average) * rstd, double(weight[i])),
                                  bias ? double(bias[i]) : 0.0);
    }
}
} // namespace

void cuda_fast_layer_norm_f32(const float* input, const float* weight, const float* bias,
                              float* output, int64_t rows, int width, double eps) {
    if (width <= 128)
        layer_norm_f32<32, 1><<<rows, 32, 0, cudaStreamPerThread>>>(input, weight, bias, output, width, eps);
    else if (width <= 256)
        layer_norm_f32<64, 1><<<rows, 64, 0, cudaStreamPerThread>>>(input, weight, bias, output, width, eps);
    else if (width <= 512)
        layer_norm_f32<128, 1><<<rows, 128, 0, cudaStreamPerThread>>>(input, weight, bias, output, width, eps);
    else if (width <= 1024)
        layer_norm_f32<256, 1><<<rows, 256, 0, cudaStreamPerThread>>>(input, weight, bias, output, width, eps);
    else if (width <= 2048)
        layer_norm_f32<256, 2><<<rows, 256, 0, cudaStreamPerThread>>>(input, weight, bias, output, width, eps);
    else
        layer_norm_f32<256, 4><<<rows, 256, 0, cudaStreamPerThread>>>(input, weight, bias, output, width, eps);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cat_pair(const void* left, const void* right, void* output, int bytes,
                        unsigned left_width, unsigned right_width, unsigned count) {
    const unsigned pack = sizeof(uint4) / bytes;
    if (left_width % pack == 0 && right_width % pack == 0
            && is_aligned16(left) && is_aligned16(right) && is_aligned16(output)) {
        launch_cat<uint4>(left, right, output, left_width / pack, right_width / pack, count / pack);
    } else {
        switch (bytes) {
            case 1: launch_cat<uint8_t>(left, right, output, left_width, right_width, count); break;
            case 2: launch_cat<uint16_t>(left, right, output, left_width, right_width, count); break;
            case 4: launch_cat<uint32_t>(left, right, output, left_width, right_width, count); break;
            case 8: launch_cat<uint64_t>(left, right, output, left_width, right_width, count); break;
        }
    }
    checkCudaErrors(cudaGetLastError());
}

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
    }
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
        k_var_std_warp_f32<<<blocks, 256, 0, cudaStreamPerThread>>>(x, out, rows, width, correction, take_sqrt);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_var_std_block_f32<<<blocks, 256, 0, cudaStreamPerThread>>>(x, out, rows, width, correction, take_sqrt);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_prod_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width
) {
    if (rows <= 0 || width <= 0) return;
    int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
    k_prod_warp_f32<<<blocks, 256, 0, cudaStreamPerThread>>>(x, out, rows, width);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_arg_reduce_lastdim_f32(
    const float* x, float* val_out, int64_t* idx_out,
    int64_t rows, int64_t width, int is_min
) {
    if (rows <= 0 || width <= 0) return;
    int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
    if (is_min) {
        k_arg_reduce_warp_f32<1><<<blocks, 256, 0, cudaStreamPerThread>>>(x, val_out, idx_out, rows, width);
    } else {
        k_arg_reduce_warp_f32<0><<<blocks, 256, 0, cudaStreamPerThread>>>(x, val_out, idx_out, rows, width);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_scan_f32(
    const float* x, float* y, int64_t outer, int64_t dim_size,
    int64_t inner, int is_prod
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0) return;
    if (inner == 1 && dim_size <= 256) {
        int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
        if (is_prod) k_scan_warp_f32<1><<<blocks, 256, 0, cudaStreamPerThread>>>(x, y, outer, dim_size);
        else         k_scan_warp_f32<0><<<blocks, 256, 0, cudaStreamPerThread>>>(x, y, outer, dim_size);
    } else {
        int64_t fibers = outer * inner;
        if (is_prod) k_scan_strided_f32<1><<<grid_blocks(fibers), 256, 0, cudaStreamPerThread>>>(x, y, outer, dim_size, inner);
        else         k_scan_strided_f32<0><<<grid_blocks(fibers), 256, 0, cudaStreamPerThread>>>(x, y, outer, dim_size, inner);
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
    int blocks = static_cast<int>(std::min<int64_t>(N, 65535));
    float* loss_dst = (red_mode == 0) ? out : temp_losses;
    float* rw_dst = (red_mode == 0) ? nullptr : temp_weights;
    if (target_is_i64) {
        k_ce_fwd_f32<int64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst,
            N, C, has_ignore, ignore_idx, fault);
    } else {
        k_ce_fwd_f32<int32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst,
            N, C, has_ignore, ignore_idx, fault);
    }
    if (red_mode != 0) {
        k_loss_reduce_f32<<<1, 256, 0, cudaStreamPerThread>>>(
            temp_losses, temp_weights, out, N, red_mode == 2 ? 1 : 0);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_nll_loss_f32(
    const float* x, const void* target, int target_is_i64,
    const float* weight, float* out, float* temp_losses, float* temp_weights,
    int64_t N, int64_t C, int64_t ignore_idx,
    int red_mode, IndexFault* fault
) {
    if (N <= 0 || C <= 0) return;
    float* loss_dst = (red_mode == 0) ? out : temp_losses;
    float* rw_dst = (red_mode == 0) ? nullptr : temp_weights;
    if (target_is_i64) {
        k_nll_fwd_f32<int64_t><<<grid_blocks(N), 256, 0, cudaStreamPerThread>>>(
            x, static_cast<const int64_t*>(target), weight, loss_dst, rw_dst,
            N, C, ignore_idx, fault);
    } else {
        k_nll_fwd_f32<int32_t><<<grid_blocks(N), 256, 0, cudaStreamPerThread>>>(
            x, static_cast<const int32_t*>(target), weight, loss_dst, rw_dst,
            N, C, ignore_idx, fault);
    }
    if (red_mode != 0) {
        k_loss_reduce_f32<<<1, 256, 0, cudaStreamPerThread>>>(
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
        k_bce_elem_f32<<<grid_blocks(n), 256, 0, cudaStreamPerThread>>>(x, target, out, n);
    } else {
        k_bce_reduce_f32<<<n_blocks, 256, 0, cudaStreamPerThread>>>(x, target, part_buf, n);
        float inv_scale = (red_mode == 2) ? (1.0f / (float)n) : 1.0f;
        k_sum_finalize_f32<<<1, 256, 0, cudaStreamPerThread>>>(part_buf, out, n_blocks, inv_scale);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_adaptive_avg_pool2d_f32(
    const float* x, float* y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t oH, int64_t oW
) {
    int64_t total = N * C * oH * oW;
    if (total <= 0) return;
    k_aap2d_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(x, y, N, C, H, W, oH, oW);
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
    k_avgpool2d_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
        x, y, N, C, H, W, oH, oW, kH, kW, sH, sW, pH, pW, count_pad);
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
    k_avgpool3d_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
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
    k_grid_sample_2d_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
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
    k_resize_bilinear_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
        x, y, N, C, H, W, oH, oW, align_corners, tf_mode);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_affine_grid_4d_f32(
    const float* theta, float* out,
    int64_t N, int64_t H, int64_t W, int align_corners
) {
    int64_t total = N * H * W;
    if (total <= 0) return;
    k_affine_grid_4d_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
        theta, out, N, H, W, align_corners);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_triu_tril_f32(
    const float* x, float* y,
    int64_t batch, int64_t rows, int64_t cols, int64_t diagonal, int is_lower
) {
    int64_t total = batch * rows * cols;
    if (total <= 0) return;
    k_triu_tril_f32<<<grid_blocks(total), 256, 0, cudaStreamPerThread>>>(
        x, y, batch, rows, cols, diagonal, is_lower);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_trace_f32(
    const float* x, float* out, int64_t size, int64_t stride
) {
    if (size <= 0) return;
    k_trace_f32<<<1, 256, 0, cudaStreamPerThread>>>(x, out, size, stride);
    checkCudaErrors(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Precompiled BF16 / FP16 GEMV (M = 1..4, Trans_a = N, Trans_b = T),
// Fused FlashDecoding GQA SDPA (q_len = 1), and 2-way Cat kernels.
// ---------------------------------------------------------------------------
namespace {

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

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CONST, int WARPS_PER_BLOCK>
__global__ void k_gemv_16f(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int64_t N,
    int64_t K8
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int4* b_row = b + row * K8;
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (int64_t idx = lane; idx < K8; idx += 32) {
        int4 bv = __ldg(b_row + idx);
        float b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.x), b0, b1);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.y), b2, b3);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.z), b4, b5);
        unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.w), b6, b7);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            int4 av = __ldg(a + static_cast<int64_t>(m) * K8 + idx);
            float a0, a1, a2, a3, a4, a5, a6, a7;
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.x), a0, a1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.y), a2, a3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.z), a4, a5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.w), a6, a7);
            acc[m] = ::fmaf(a0, b0, acc[m]);
            acc[m] = ::fmaf(a1, b1, acc[m]);
            acc[m] = ::fmaf(a2, b2, acc[m]);
            acc[m] = ::fmaf(a3, b3, acc[m]);
            acc[m] = ::fmaf(a4, b4, acc[m]);
            acc[m] = ::fmaf(a5, b5, acc[m]);
            acc[m] = ::fmaf(a6, b6, acc[m]);
            acc[m] = ::fmaf(a7, b7, acc[m]);
        }
    }

    float b_val = 0.0f;
    if constexpr (HAS_BIAS) {
        if (lane == 0) {
            uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + row);
            b_val = IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) {
            if constexpr (HAS_BIAS) v += b_val;
            int64_t out_idx = static_cast<int64_t>(m) * N + row;
            if constexpr (OUT_F32) {
                static_cast<float*>(c)[out_idx] = v;
            } else if constexpr (IS_BF16) {
                static_cast<uint16_t*>(c)[out_idx] = f32_to_bf16_bits(v);
            } else {
                static_cast<uint16_t*>(c)[out_idx] = f32_to_fp16_bits(v);
            }
        }
    }
}

// 2-warps-per-row split-K GEMV for M=1 with medium N (e.g. 1024..4096) and K >= 1024:
// increases SM occupancy and hides DRAM latency on wide GPUs (e.g. 128-SM sm_89).
template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int ROWS_PER_BLOCK>
__global__ void k_gemv_16f_m1_2w(
    const int4* __restrict__ a,
    const int4* __restrict__ b,
    const void* __restrict__ bias,
    void* __restrict__ c,
    int64_t N,
    int64_t K8
) {
    __shared__ float smem[ROWS_PER_BLOCK][2];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_row = warp_id >> 1;
    const int sub_warp = warp_id & 1;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + local_row;

    float acc = 0.0f;
    if (row < N) {
        const int4* b_row = b + row * K8;
        #pragma unroll 4
        for (int64_t idx = sub_warp * 32 + lane; idx < K8; idx += 64) {
            int4 bv = __ldg(b_row + idx);
            int4 av = __ldg(a + idx);
            float b0, b1, b2, b3, b4, b5, b6, b7;
            float a0, a1, a2, a3, a4, a5, a6, a7;
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.x), b0, b1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.y), b2, b3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.z), b4, b5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(bv.w), b6, b7);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.x), a0, a1);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.y), a2, a3);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.z), a4, a5);
            unpack_pair_16f<IS_BF16>(static_cast<uint32_t>(av.w), a6, a7);
            acc = ::fmaf(a0, b0, acc);
            acc = ::fmaf(a1, b1, acc);
            acc = ::fmaf(a2, b2, acc);
            acc = ::fmaf(a3, b3, acc);
            acc = ::fmaf(a4, b4, acc);
            acc = ::fmaf(a5, b5, acc);
            acc = ::fmaf(a6, b6, acc);
            acc = ::fmaf(a7, b7, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffU, acc, off);
        }
        if (lane == 0) smem[local_row][sub_warp] = acc;
    }
    __syncthreads();
    if (row < N && sub_warp == 0 && lane == 0) {
        float v = smem[local_row][0] + smem[local_row][1];
        if constexpr (HAS_BIAS) {
            uint16_t raw = __ldg(static_cast<const uint16_t*>(bias) + row);
            v += IS_BF16 ? bf16_bits_to_f32(raw) : fp16_bits_to_f32(raw);
        }
        if constexpr (OUT_F32) {
            static_cast<float*>(c)[row] = v;
        } else if constexpr (IS_BF16) {
            static_cast<uint16_t*>(c)[row] = f32_to_bf16_bits(v);
        } else {
            static_cast<uint16_t*>(c)[row] = f32_to_fp16_bits(v);
        }
    }
}

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS, int M_CONST>
void launch_gemv_16f_m(
    const void* a, const void* b, const void* bias, void* c,
    int64_t N, int64_t K8, cudaStream_t stream
) {
    if constexpr (M_CONST == 1) {
        // Use 2-warps/row split-K when N is small/medium AND K >= 2048 so
        // each warp still performs >= 4 int4 loads to amortize __syncthreads.
        if (N <= 2048 && K8 >= 256) {
            constexpr int R = 2;
            int blocks = static_cast<int>((N + R - 1) / R);
            k_gemv_16f_m1_2w<IS_BF16, OUT_F32, HAS_BIAS, R><<<blocks, R * 64, 0, stream>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
            return;
        }
    }
    if (N <= 1024) {
        constexpr int W = 2;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_16f<IS_BF16, OUT_F32, HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    } else {
        constexpr int W = 4;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_16f<IS_BF16, OUT_F32, HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            static_cast<const int4*>(a), static_cast<const int4*>(b), bias, c, N, K8);
    }
}

template <bool IS_BF16, bool OUT_F32, bool HAS_BIAS>
void launch_gemv_16f_dt(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K8, cudaStream_t stream
) {
    switch (M) {
        case 1: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 1>(a, b, bias, c, N, K8, stream); break;
        case 2: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 2>(a, b, bias, c, N, K8, stream); break;
        case 3: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 3>(a, b, bias, c, N, K8, stream); break;
        case 4: launch_gemv_16f_m<IS_BF16, OUT_F32, HAS_BIAS, 4>(a, b, bias, c, N, K8, stream); break;
        default: break;
    }
}

// ---- Precompiled float4 FP32 GEMV (+ optional bias) for M = 1..4 ----

template <bool HAS_BIAS, int M_CONST, int WARPS_PER_BLOCK>
__global__ void k_gemv_f32(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    const float* __restrict__ bias,
    float* __restrict__ c,
    int64_t N,
    int64_t K4
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const float4* b_row = b + row * K4;
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    for (int64_t idx = lane; idx < K4; idx += 32) {
        float4 bv = __ldg(b_row + idx);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float4 av = __ldg(a + static_cast<int64_t>(m) * K4 + idx);
            acc[m] = ::fmaf(av.x, bv.x, acc[m]);
            acc[m] = ::fmaf(av.y, bv.y, acc[m]);
            acc[m] = ::fmaf(av.z, bv.z, acc[m]);
            acc[m] = ::fmaf(av.w, bv.w, acc[m]);
        }
    }

    float b_val = 0.0f;
    if constexpr (HAS_BIAS) {
        if (lane == 0) b_val = __ldg(bias + row);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffU, v, off);
        }
        if (lane == 0) {
            if constexpr (HAS_BIAS) v += b_val;
            c[static_cast<int64_t>(m) * N + row] = v;
        }
    }
}

template <bool HAS_BIAS, int M_CONST>
void launch_gemv_f32_m(
    const float* a, const float* b, const float* bias, float* c,
    int64_t N, int64_t K4, cudaStream_t stream
) {
    if (N <= 2048) {
        constexpr int W = 2;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_f32<HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), bias, c, N, K4);
    } else {
        constexpr int W = 4;
        int blocks = static_cast<int>((N + W - 1) / W);
        k_gemv_f32<HAS_BIAS, M_CONST, W><<<blocks, W * 32, 0, stream>>>(
            reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), bias, c, N, K4);
    }
}

template <bool HAS_BIAS>
void launch_gemv_f32_b(
    const float* a, const float* b, const float* bias, float* c,
    int64_t M, int64_t N, int64_t K4, cudaStream_t stream
) {
    switch (M) {
        case 1: launch_gemv_f32_m<HAS_BIAS, 1>(a, b, bias, c, N, K4, stream); break;
        case 2: launch_gemv_f32_m<HAS_BIAS, 2>(a, b, bias, c, N, K4, stream); break;
        case 3: launch_gemv_f32_m<HAS_BIAS, 3>(a, b, bias, c, N, K4, stream); break;
        case 4: launch_gemv_f32_m<HAS_BIAS, 4>(a, b, bias, c, N, K4, stream); break;
        default: break;
    }
}

// ---- SDPA Decode (q_len == 1, GQA, optional mask, BF16 / FP16 / FP32) ----

template <int DTYPE_ID>
__device__ __forceinline__ float sdpa_load(const void* ptr, int64_t idx) {
    if constexpr (DTYPE_ID == 0) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    } else if constexpr (DTYPE_ID == 1) {
        return fp16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    } else {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ void sdpa_load4(const void* ptr, int64_t base_idx,
                                           float& v0, float& v1, float& v2, float& v3) {
    if constexpr (DTYPE_ID == 0) {
        const float* p = static_cast<const float*>(ptr) + base_idx;
        float4 f = __ldg(reinterpret_cast<const float4*>(p));
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    } else if constexpr (DTYPE_ID == 1) {
        const uint16_t* p = static_cast<const uint16_t*>(ptr) + base_idx;
        uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
        unpack_pair_16f<false>(u.x, v0, v1);
        unpack_pair_16f<false>(u.y, v2, v3);
    } else {
        const uint16_t* p = static_cast<const uint16_t*>(ptr) + base_idx;
        uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
        unpack_pair_16f<true>(u.x, v0, v1);
        unpack_pair_16f<true>(u.y, v2, v3);
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ void sdpa_store(void* ptr, int64_t idx, float val) {
    if constexpr (DTYPE_ID == 0) {
        static_cast<float*>(ptr)[idx] = val;
    } else if constexpr (DTYPE_ID == 1) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_fp16_bits(val);
    } else {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(val);
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ void sdpa_store4(void* ptr, int64_t base_idx,
                                            float v0, float v1, float v2, float v3) {
    if constexpr (DTYPE_ID == 0) {
        float* p = static_cast<float*>(ptr) + base_idx;
        *reinterpret_cast<float4*>(p) = make_float4(v0, v1, v2, v3);
    } else if constexpr (DTYPE_ID == 1) {
        uint16_t* p = static_cast<uint16_t*>(ptr) + base_idx;
        uint32_t p0 = static_cast<uint32_t>(f32_to_fp16_bits(v0)) | (static_cast<uint32_t>(f32_to_fp16_bits(v1)) << 16);
        uint32_t p1 = static_cast<uint32_t>(f32_to_fp16_bits(v2)) | (static_cast<uint32_t>(f32_to_fp16_bits(v3)) << 16);
        *reinterpret_cast<uint2*>(p) = make_uint2(p0, p1);
    } else {
        uint16_t* p = static_cast<uint16_t*>(ptr) + base_idx;
        uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_bits(v0)) | (static_cast<uint32_t>(f32_to_bf16_bits(v1)) << 16);
        uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_bits(v2)) | (static_cast<uint32_t>(f32_to_bf16_bits(v3)) << 16);
        *reinterpret_cast<uint2*>(p) = make_uint2(p0, p1);
    }
}

template <int MASK_KIND>
__device__ __forceinline__ float sdpa_load_mask(const void* mask, int64_t idx) {
    if constexpr (MASK_KIND == 0) {
        return __ldg(static_cast<const float*>(mask) + idx);
    } else if constexpr (MASK_KIND == 1) {
        return fp16_bits_to_f32(__ldg(static_cast<const uint16_t*>(mask) + idx));
    } else if constexpr (MASK_KIND == 2) {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(mask) + idx));
    } else if constexpr (MASK_KIND == 3) {
        return __ldg(static_cast<const uint8_t*>(mask) + idx) ? 0.0f : -CUDART_INF_F;
    } else {
        return 0.0f;
    }
}

template <int DTYPE_ID>
__device__ __forceinline__ float sdpa_expf(float x) {
    if constexpr (DTYPE_ID == 0) return ::expf(x);
    else return __expf(x);
}

// Per-thread, per-device persistent scratch for FlashDecoding split-K partial
// reductions (130 floats per split: [m, l, o[128]]). Lazily allocated only
// outside CUDA Graph capture so captured graphs reuse a fixed device address.
struct SdpaSplitScratch {
    static constexpr int kMaxDevices = 16;
    static constexpr size_t kScratchBytes = 2u * 1024u * 1024u; // 2 MB (~4000 partials)
    float* ptrs[kMaxDevices] = {};

    float* get(size_t needed_bytes) {
        if (needed_bytes > kScratchBytes) return nullptr;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return nullptr;
        if (ptrs[dev]) return ptrs[dev];
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &status) != cudaSuccess
                || status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, kScratchBytes) != cudaSuccess) return nullptr;
        ptrs[dev] = static_cast<float*>(p);
        return ptrs[dev];
    }
};

static inline float* get_sdpa_split_scratch(size_t needed_bytes) {
    thread_local SdpaSplitScratch scratch;
    return scratch.get(needed_bytes);
}

template <int DTYPE_ID, int MASK_KIND>
__global__ void k_sdpa_decode_d128(
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const void* __restrict__ mask,
    void* __restrict__ out,
    int64_t Hq, int64_t group_size, int64_t S,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    const int b = blockIdx.y;
    const int hq = blockIdx.x;
    const int hkv = hq / group_size;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_off = lane * 4;

    const int64_t q_base = b * q_sb + hq * q_sh + d_off;
    float q0, q1, q2, q3;
    sdpa_load4<DTYPE_ID>(q, q_base, q0, q1, q2, q3);
    q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;

    const int64_t k_head = b * k_sb + hkv * k_sh + d_off;
    const int64_t v_head = b * v_sb + hkv * v_sh + d_off;
    const int64_t m_head = b * m_sb + hq * m_sh;

    float m_w = -CUDART_INF_F;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t s = warp_id; s < S; s += NUM_WARPS) {
        float mv = 0.0f;
        if constexpr (MASK_KIND >= 0) {
            mv = sdpa_load_mask<MASK_KIND>(mask, m_head + s * m_ss);
            if (::isinf(mv) && mv < 0.0f) continue;
        }
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        sdpa_load4<DTYPE_ID>(k, k_head + s * k_ss, k0, k1, k2, k3);
        sdpa_load4<DTYPE_ID>(v, v_head + s * v_ss, v0, v1, v2, v3);
        float dot = ::fmaf(q0, k0, ::fmaf(q1, k1, ::fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffU, dot, off);
        }
        if constexpr (MASK_KIND >= 0) {
            dot += mv;
        }
        float m_new = ::fmaxf(m_w, dot);
        float alpha = (m_w == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(m_w - m_new);
        float p = (dot == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(dot - m_new);
        a0 = ::fmaf(a0, alpha, p * v0);
        a1 = ::fmaf(a1, alpha, p * v1);
        a2 = ::fmaf(a2, alpha, p * v2);
        a3 = ::fmaf(a3, alpha, p * v3);
        l_w = ::fmaf(l_w, alpha, p);
        m_w = m_new;
    }

    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_acc[NUM_WARPS * 128];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    float* sw = sm_acc + warp_id * 128 + d_off;
    sw[0] = a0; sw[1] = a1; sw[2] = a2; sw[3] = a3;
    __syncthreads();

    if (warp_id == 0) {
        float m_max = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_max = ::fmaxf(m_max, sm_m[w]);
        }
        float l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float mw = sm_m[w];
            if (mw == -CUDART_INF_F) continue;
            float sc = sdpa_expf<DTYPE_ID>(mw - m_max);
            l_sum += sm_l[w] * sc;
            const float* rw = sm_acc + w * 128 + d_off;
            o0 = ::fmaf(rw[0], sc, o0);
            o1 = ::fmaf(rw[1], sc, o1);
            o2 = ::fmaf(rw[2], sc, o2);
            o3 = ::fmaf(rw[3], sc, o3);
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const int64_t out_base = (static_cast<int64_t>(b) * Hq + hq) * 128 + d_off;
        sdpa_store4<DTYPE_ID>(out, out_base, o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    }
}

// FlashDecoding Stage 1: grid = (Hq, num_splits, B), block = 128 (4 warps).
// Saturates wide GPUs when B*Hq is small (e.g. 16 heads on a 128-SM GPU).
template <int DTYPE_ID, int MASK_KIND>
__global__ void k_sdpa_decode_d128_split(
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const void* __restrict__ mask,
    float* __restrict__ scratch,
    int64_t Hq, int64_t group_size, int64_t S, int num_splits,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    constexpr int NUM_WARPS = 4;
    const int hq = blockIdx.x;
    const int sp = blockIdx.y;
    const int b = blockIdx.z;
    const int hkv = hq / group_size;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d_off = lane * 4;

    const int64_t chunk = (S + num_splits - 1) / num_splits;
    const int64_t s_start = static_cast<int64_t>(sp) * chunk;
    const int64_t s_end = (s_start + chunk < S) ? (s_start + chunk) : S;

    const int64_t slot = (static_cast<int64_t>(b) * Hq + hq) * num_splits + sp;
    float* dst = scratch + slot * 130;

    if (s_start >= s_end) {
        if (warp_id == 0 && lane == 0) {
            dst[0] = -CUDART_INF_F;
            dst[1] = 0.0f;
        }
        return;
    }

    const int64_t q_base = b * q_sb + hq * q_sh + d_off;
    float q0, q1, q2, q3;
    sdpa_load4<DTYPE_ID>(q, q_base, q0, q1, q2, q3);
    q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;

    const int64_t k_head = b * k_sb + hkv * k_sh + d_off;
    const int64_t v_head = b * v_sb + hkv * v_sh + d_off;
    const int64_t m_head = b * m_sb + hq * m_sh;

    float m_w = -CUDART_INF_F;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t s = s_start + warp_id; s < s_end; s += NUM_WARPS) {
        float mv = 0.0f;
        if constexpr (MASK_KIND >= 0) {
            mv = sdpa_load_mask<MASK_KIND>(mask, m_head + s * m_ss);
            if (::isinf(mv) && mv < 0.0f) continue;
        }
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        sdpa_load4<DTYPE_ID>(k, k_head + s * k_ss, k0, k1, k2, k3);
        sdpa_load4<DTYPE_ID>(v, v_head + s * v_ss, v0, v1, v2, v3);
        float dot = ::fmaf(q0, k0, ::fmaf(q1, k1, ::fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffU, dot, off);
        }
        if constexpr (MASK_KIND >= 0) {
            dot += mv;
        }
        float m_new = ::fmaxf(m_w, dot);
        float alpha = (m_w == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(m_w - m_new);
        float p = (dot == -CUDART_INF_F) ? 0.0f : sdpa_expf<DTYPE_ID>(dot - m_new);
        a0 = ::fmaf(a0, alpha, p * v0);
        a1 = ::fmaf(a1, alpha, p * v1);
        a2 = ::fmaf(a2, alpha, p * v2);
        a3 = ::fmaf(a3, alpha, p * v3);
        l_w = ::fmaf(l_w, alpha, p);
        m_w = m_new;
    }

    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_acc[NUM_WARPS * 128];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    float* sw = sm_acc + warp_id * 128 + d_off;
    sw[0] = a0; sw[1] = a1; sw[2] = a2; sw[3] = a3;
    __syncthreads();

    if (warp_id == 0) {
        float m_max = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_max = ::fmaxf(m_max, sm_m[w]);
        }
        float l_sum = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (m_max != -CUDART_INF_F) {
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float mw = sm_m[w];
                if (mw == -CUDART_INF_F) continue;
                float sc = sdpa_expf<DTYPE_ID>(mw - m_max);
                l_sum += sm_l[w] * sc;
                const float* rw = sm_acc + w * 128 + d_off;
                o0 = ::fmaf(rw[0], sc, o0);
                o1 = ::fmaf(rw[1], sc, o1);
                o2 = ::fmaf(rw[2], sc, o2);
                o3 = ::fmaf(rw[3], sc, o3);
            }
        }
        if (lane == 0) {
            dst[0] = m_max;
            dst[1] = l_sum;
        }
        float* od = dst + 2 + d_off;
        od[0] = o0; od[1] = o1; od[2] = o2; od[3] = o3;
    }
}

// FlashDecoding Stage 2: grid = (Hq, B), block = 32 (1 warp per head).
template <int DTYPE_ID>
__global__ void k_sdpa_decode_d128_combine(
    const float* __restrict__ scratch,
    void* __restrict__ out,
    int64_t Hq, int num_splits
) {
    const int hq = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int d_off = lane * 4;
    const int64_t base_slot = (static_cast<int64_t>(b) * Hq + hq) * num_splits;

    float m_max = -CUDART_INF_F;
    for (int sp = 0; sp < num_splits; ++sp) {
        float mp = scratch[(base_slot + sp) * 130];
        m_max = ::fmaxf(m_max, mp);
    }
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (m_max != -CUDART_INF_F) {
        for (int sp = 0; sp < num_splits; ++sp) {
            const float* src = scratch + (base_slot + sp) * 130;
            float mp = src[0];
            if (mp == -CUDART_INF_F) continue;
            float sc = sdpa_expf<DTYPE_ID>(mp - m_max);
            l_sum += src[1] * sc;
            const float* op = src + 2 + d_off;
            o0 = ::fmaf(op[0], sc, o0);
            o1 = ::fmaf(op[1], sc, o1);
            o2 = ::fmaf(op[2], sc, o2);
            o3 = ::fmaf(op[3], sc, o3);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const int64_t out_base = (static_cast<int64_t>(b) * Hq + hq) * 128 + d_off;
    sdpa_store4<DTYPE_ID>(out, out_base, o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
}

template <int DTYPE_ID, int MASK_KIND>
__global__ void k_sdpa_decode_gen(
    const void* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const void* __restrict__ mask,
    void* __restrict__ out,
    int64_t Hq, int64_t group_size, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    const int b = blockIdx.y;
    const int hq = blockIdx.x;
    const int hkv = hq / group_size;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t q_head = b * q_sb + hq * q_sh;
    const int64_t k_head = b * k_sb + hkv * k_sh;
    const int64_t v_head = b * v_sb + hkv * v_sh;
    const int64_t m_head = b * m_sb + hq * m_sh;

    float q_reg[8];
    float a_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < D) ? (sdpa_load<DTYPE_ID>(q, q_head + d) * scale) : 0.0f;
        a_reg[i] = 0.0f;
    }

    float m_w = -CUDART_INF_F;
    float l_w = 0.0f;

    for (int64_t s = warp_id; s < S; s += NUM_WARPS) {
        float mv = 0.0f;
        if constexpr (MASK_KIND >= 0) {
            mv = sdpa_load_mask<MASK_KIND>(mask, m_head + s * m_ss);
            if (::isinf(mv) && mv < 0.0f) continue;
        }
        float dot = 0.0f;
        const int64_t ks = k_head + s * k_ss;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < D) {
                dot = ::fmaf(q_reg[i], sdpa_load<DTYPE_ID>(k, ks + d), dot);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffU, dot, off);
        }
        if constexpr (MASK_KIND >= 0) {
            dot += mv;
        }
        float m_new = ::fmaxf(m_w, dot);
        float alpha = (m_w == -CUDART_INF_F) ? 0.0f : ::expf(m_w - m_new);
        float p = (dot == -CUDART_INF_F) ? 0.0f : ::expf(dot - m_new);
        const int64_t vs = v_head + s * v_ss;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < D) {
                a_reg[i] = ::fmaf(a_reg[i], alpha, p * sdpa_load<DTYPE_ID>(v, vs + d));
            }
        }
        l_w = ::fmaf(l_w, alpha, p);
        m_w = m_new;
    }

    __shared__ float sm_m[NUM_WARPS];
    __shared__ float sm_l[NUM_WARPS];
    __shared__ float sm_acc[NUM_WARPS * 256];

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    float* sw = sm_acc + warp_id * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < D) sw[d] = a_reg[i];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_max = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            m_max = ::fmaxf(m_max, sm_m[w]);
        }
        float l_sum = 0.0f;
        float w_scale[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float mw = sm_m[w];
            float sc = (mw == -CUDART_INF_F) ? 0.0f : ::expf(mw - m_max);
            w_scale[w] = sc;
            l_sum += sm_l[w] * sc;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const int64_t out_head = (static_cast<int64_t>(b) * Hq + hq) * D;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < D) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    acc = ::fmaf(sm_acc[w * 256 + d], w_scale[w], acc);
                }
                sdpa_store<DTYPE_ID>(out, out_head + d, acc * inv_l);
            }
        }
    }
}

template <int DTYPE_ID, int MASK_KIND>
void launch_sdpa_decode_tm(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    float scale
) {
    dim3 grid(static_cast<unsigned int>(Hq), static_cast<unsigned int>(B));
    int64_t group_size = Hq / Hkv;
    constexpr int align_bytes = (DTYPE_ID == 0) ? 16 : 8;
    auto aligned_p = [](const void* p) {
        return (reinterpret_cast<uintptr_t>(p) & (align_bytes - 1)) == 0;
    };
    bool vec128 = (D == 128)
        && aligned_p(q) && aligned_p(k) && aligned_p(v) && aligned_p(out)
        && ((q_sb & 3) == 0) && ((q_sh & 3) == 0)
        && ((k_sb & 3) == 0) && ((k_sh & 3) == 0) && ((k_ss & 3) == 0)
        && ((v_sb & 3) == 0) && ((v_sh & 3) == 0) && ((v_ss & 3) == 0);
    if (vec128) {
        int64_t bh = B * Hq;
        if (S >= 64 && bh <= 64) {
            int splits = static_cast<int>(128 / (bh > 0 ? bh : 1));
            if (splits < 4) splits = 4;
            if (splits > 16) splits = 16;
            int max_s_splits = static_cast<int>((S + 15) / 16);
            if (splits > max_s_splits) splits = max_s_splits;
            if (splits >= 2) {
                size_t need = static_cast<size_t>(bh) * static_cast<size_t>(splits) * 130u * sizeof(float);
                float* scratch = get_sdpa_split_scratch(need);
                if (scratch) {
                    dim3 sgrid(static_cast<unsigned int>(Hq), static_cast<unsigned int>(splits),
                               static_cast<unsigned int>(B));
                    k_sdpa_decode_d128_split<DTYPE_ID, MASK_KIND><<<sgrid, 128, 0, cudaStreamPerThread>>>(
                        q, k, v, mask, scratch, Hq, group_size, S, splits,
                        q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
                        m_sb, m_sh, m_ss, scale);
                    k_sdpa_decode_d128_combine<DTYPE_ID><<<grid, 32, 0, cudaStreamPerThread>>>(
                        scratch, out, Hq, splits);
                    return;
                }
            }
        }
        k_sdpa_decode_d128<DTYPE_ID, MASK_KIND><<<grid, 256, 0, cudaStreamPerThread>>>(
            q, k, v, mask, out, Hq, group_size, S,
            q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
            m_sb, m_sh, m_ss, scale);
    } else {
        k_sdpa_decode_gen<DTYPE_ID, MASK_KIND><<<grid, 256, 0, cudaStreamPerThread>>>(
            q, k, v, mask, out, Hq, group_size, S, D,
            q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
            m_sb, m_sh, m_ss, scale);
    }
}

template <int DTYPE_ID>
void launch_sdpa_decode_dt(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    int mask_dtype_id, float scale
) {
    switch (mask_dtype_id) {
        case -1: launch_sdpa_decode_tm<DTYPE_ID, -1>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 0:  launch_sdpa_decode_tm<DTYPE_ID, 0>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 1:  launch_sdpa_decode_tm<DTYPE_ID, 1>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 2:  launch_sdpa_decode_tm<DTYPE_ID, 2>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        case 3:  launch_sdpa_decode_tm<DTYPE_ID, 3>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, scale); break;
        default: break;
    }
}

// ---- Fast 2-way Cat (contiguous vectorized & 4D strided, optional IEEE-754 neg_a) ----

template <typename T, int NEG_ELEM_BYTES>
__device__ __forceinline__ T maybe_neg_bits(T val) {
    if constexpr (NEG_ELEM_BYTES == 0) {
        return val;
    } else if constexpr (sizeof(T) == 2 && NEG_ELEM_BYTES == 2) {
        return static_cast<T>(val ^ static_cast<uint16_t>(0x8000U));
    } else if constexpr (sizeof(T) == 4 && NEG_ELEM_BYTES == 2) {
        return static_cast<T>(val ^ 0x80008000U);
    } else if constexpr (sizeof(T) == 4 && NEG_ELEM_BYTES == 4) {
        return static_cast<T>(val ^ 0x80000000U);
    } else if constexpr (sizeof(T) == 8 && NEG_ELEM_BYTES == 8) {
        return static_cast<T>(val ^ 0x8000000000000000ULL);
    } else if constexpr (sizeof(T) == 16) {
        int4 out = val;
        if constexpr (NEG_ELEM_BYTES == 2) {
            out.x ^= static_cast<int>(0x80008000U);
            out.y ^= static_cast<int>(0x80008000U);
            out.z ^= static_cast<int>(0x80008000U);
            out.w ^= static_cast<int>(0x80008000U);
        } else if constexpr (NEG_ELEM_BYTES == 4) {
            out.x ^= static_cast<int>(0x80000000U);
            out.y ^= static_cast<int>(0x80000000U);
            out.z ^= static_cast<int>(0x80000000U);
            out.w ^= static_cast<int>(0x80000000U);
        } else if constexpr (NEG_ELEM_BYTES == 8) {
            out.y ^= static_cast<int>(0x80000000U);
            out.w ^= static_cast<int>(0x80000000U);
        }
        return out;
    } else {
        return val;
    }
}

template <typename T, int NEG_ELEM_BYTES = 0>
__global__ void k_cat2_contig(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t outer, int64_t a_w, int64_t b_w
) {
    int64_t row_w = a_w + b_w;
    int64_t total = outer * row_w;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / row_w;
        int64_t col = idx - o * row_w;
        out[idx] = (col < a_w)
            ? maybe_neg_bits<T, NEG_ELEM_BYTES>(__ldg(a + o * a_w + col))
            : __ldg(b + o * b_w + (col - a_w));
    }
}

template <typename T, bool NEG_A = false>
__global__ void k_cat2_strided4d(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t a_dim_size,
    int64_t sa0, int64_t sa1, int64_t sa2, int64_t sa3,
    int64_t sb0, int64_t sb1, int64_t sb2, int64_t sb3
) {
    int64_t total = d0 * d1 * d2 * d3;
    int64_t s23 = d2 * d3;
    int64_t s123 = d1 * s23;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = idx;
        int64_t i0 = rem / s123; rem -= i0 * s123;
        int64_t i1 = rem / s23;  rem -= i1 * s23;
        int64_t i2 = rem / d3;
        int64_t i3 = rem - i2 * d3;
        int64_t ic = (cat_dim == 0) ? i0 : (cat_dim == 1 ? i1 : (cat_dim == 2 ? i2 : i3));
        if (ic < a_dim_size) {
            T v = __ldg(a + i0 * sa0 + i1 * sa1 + i2 * sa2 + i3 * sa3);
            if constexpr (NEG_A) {
                v = maybe_neg_bits<T, sizeof(T)>(v);
            }
            out[idx] = v;
        } else {
            int64_t j0 = (cat_dim == 0) ? (i0 - a_dim_size) : i0;
            int64_t j1 = (cat_dim == 1) ? (i1 - a_dim_size) : i1;
            int64_t j2 = (cat_dim == 2) ? (i2 - a_dim_size) : i2;
            int64_t j3 = (cat_dim == 3) ? (i3 - a_dim_size) : i3;
            out[idx] = __ldg(b + j0 * sb0 + j1 * sb1 + j2 * sb2 + j3 * sb3);
        }
    }
}

template <typename T, int NEG_ELEM_BYTES = 0>
__global__ void k_cat2_strided4d_vec(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t a_dim_size,
    int64_t sa0, int64_t sa1, int64_t sa2,
    int64_t sb0, int64_t sb1, int64_t sb2
) {
    int64_t total = d0 * d1 * d2 * d3;
    int64_t s23 = d2 * d3;
    int64_t s123 = d1 * s23;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = idx;
        int64_t i0 = rem / s123; rem -= i0 * s123;
        int64_t i1 = rem / s23;  rem -= i1 * s23;
        int64_t i2 = rem / d3;
        int64_t i3 = rem - i2 * d3;
        int64_t ic = (cat_dim == 0) ? i0 : (cat_dim == 1 ? i1 : (cat_dim == 2 ? i2 : i3));
        if (ic < a_dim_size) {
            T v = __ldg(a + i0 * sa0 + i1 * sa1 + i2 * sa2 + i3);
            if constexpr (NEG_ELEM_BYTES > 0) {
                v = maybe_neg_bits<T, NEG_ELEM_BYTES>(v);
            }
            out[idx] = v;
        } else {
            int64_t j0 = (cat_dim == 0) ? (i0 - a_dim_size) : i0;
            int64_t j1 = (cat_dim == 1) ? (i1 - a_dim_size) : i1;
            int64_t j2 = (cat_dim == 2) ? (i2 - a_dim_size) : i2;
            int64_t j3 = (cat_dim == 3) ? (i3 - a_dim_size) : i3;
            out[idx] = __ldg(b + j0 * sb0 + j1 * sb1 + j2 * sb2 + j3);
        }
    }
}

template <typename T, bool FILL_FIRST>
__global__ void k_cat2_const_4d(
    const T* __restrict__ x,
    T* __restrict__ out,
    T fill_val,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t a_dim_size,
    int64_t sx0, int64_t sx1, int64_t sx2, int64_t sx3
) {
    int64_t total = d0 * d1 * d2 * d3;
    int64_t s23 = d2 * d3;
    int64_t s123 = d1 * s23;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = idx;
        int64_t i0 = rem / s123; rem -= i0 * s123;
        int64_t i1 = rem / s23;  rem -= i1 * s23;
        int64_t i2 = rem / d3;
        int64_t i3 = rem - i2 * d3;
        int64_t ic = (cat_dim == 0) ? i0 : (cat_dim == 1 ? i1 : (cat_dim == 2 ? i2 : i3));
        if constexpr (FILL_FIRST) {
            if (ic < a_dim_size) {
                out[idx] = fill_val;
            } else {
                int64_t j0 = (cat_dim == 0) ? (i0 - a_dim_size) : i0;
                int64_t j1 = (cat_dim == 1) ? (i1 - a_dim_size) : i1;
                int64_t j2 = (cat_dim == 2) ? (i2 - a_dim_size) : i2;
                int64_t j3 = (cat_dim == 3) ? (i3 - a_dim_size) : i3;
                out[idx] = __ldg(x + j0 * sx0 + j1 * sx1 + j2 * sx2 + j3 * sx3);
            }
        } else {
            if (ic < a_dim_size) {
                out[idx] = __ldg(x + i0 * sx0 + i1 * sx1 + i2 * sx2 + i3 * sx3);
            } else {
                out[idx] = fill_val;
            }
        }
    }
}

static inline int4 pack_fill_int4(uint64_t fill_bits, int elem_bytes) {
    if (elem_bytes == 1) {
        uint32_t b = static_cast<uint32_t>(fill_bits & 0xffu);
        uint32_t w = b | (b << 8) | (b << 16) | (b << 24);
        return make_int4((int)w, (int)w, (int)w, (int)w);
    }
    if (elem_bytes == 2) {
        uint32_t h = static_cast<uint32_t>(fill_bits & 0xffffu);
        uint32_t w = h | (h << 16);
        return make_int4((int)w, (int)w, (int)w, (int)w);
    }
    if (elem_bytes == 4) {
        int w = static_cast<int>(static_cast<uint32_t>(fill_bits));
        return make_int4(w, w, w, w);
    }
    int lo = static_cast<int>(static_cast<uint32_t>(fill_bits));
    int hi = static_cast<int>(static_cast<uint32_t>(fill_bits >> 32));
    return make_int4(lo, hi, lo, hi);
}

} // anonymous namespace

void cuda_fast_gemv_16f_bias(
    const void* a, const void* b, const void* bias, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread;
    int64_t K8 = K >> 3;
    if (bias) {
        if (is_bf16) {
            if (out_is_f32) launch_gemv_16f_dt<true, true, true>(a, b, bias, c, M, N, K8, st);
            else            launch_gemv_16f_dt<true, false, true>(a, b, bias, c, M, N, K8, st);
        } else {
            if (out_is_f32) launch_gemv_16f_dt<false, true, true>(a, b, bias, c, M, N, K8, st);
            else            launch_gemv_16f_dt<false, false, true>(a, b, bias, c, M, N, K8, st);
        }
    } else {
        if (is_bf16) {
            if (out_is_f32) launch_gemv_16f_dt<true, true, false>(a, b, nullptr, c, M, N, K8, st);
            else            launch_gemv_16f_dt<true, false, false>(a, b, nullptr, c, M, N, K8, st);
        } else {
            if (out_is_f32) launch_gemv_16f_dt<false, true, false>(a, b, nullptr, c, M, N, K8, st);
            else            launch_gemv_16f_dt<false, false, false>(a, b, nullptr, c, M, N, K8, st);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_gemv_16f(
    const void* a, const void* b, void* c,
    int64_t M, int64_t N, int64_t K,
    int is_bf16, int out_is_f32, void* stream
) {
    cuda_fast_gemv_16f_bias(a, b, nullptr, c, M, N, K, is_bf16, out_is_f32, stream);
}

void cuda_fast_gemv_f32(
    const float* a, const float* b, const float* bias, float* c,
    int64_t M, int64_t N, int64_t K, void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread;
    int64_t K4 = K >> 2;
    if (bias) launch_gemv_f32_b<true>(a, b, bias, c, M, N, K4, st);
    else      launch_gemv_f32_b<false>(a, b, nullptr, c, M, N, K4, st);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_sdpa_decode(
    const void* q, const void* k, const void* v,
    const void* mask, void* out,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t S, int64_t D,
    int64_t q_sb, int64_t q_sh,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t m_sb, int64_t m_sh, int64_t m_ss,
    int dtype_id, int mask_dtype_id, float scale
) {
    if (B <= 0 || Hq <= 0 || Hkv <= 0 || S <= 0 || D <= 0) return;
    switch (dtype_id) {
        case 0: launch_sdpa_decode_dt<0>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, mask_dtype_id, scale); break;
        case 1: launch_sdpa_decode_dt<1>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, mask_dtype_id, scale); break;
        case 2: launch_sdpa_decode_dt<2>(q, k, v, mask, out, B, Hq, Hkv, S, D, q_sb, q_sh, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, m_sb, m_sh, m_ss, mask_dtype_id, scale); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cat2_contig(
    const void* a, const void* b, void* out,
    int64_t outer, int64_t a_bytes, int64_t b_bytes,
    int neg_a_elem_bytes
) {
    int64_t total_bytes = outer * (a_bytes + b_bytes);
    if (total_bytes <= 0) return;
    auto aligned = [](const void* p, uintptr_t mask) {
        return (reinterpret_cast<uintptr_t>(p) & mask) == 0;
    };
    if ((a_bytes & 15) == 0 && (b_bytes & 15) == 0
            && aligned(a, 15) && aligned(b, 15) && aligned(out, 15)) {
        int64_t aw = a_bytes >> 4, bw = b_bytes >> 4;
        int bl = grid_blocks(outer * (aw + bw));
        if (neg_a_elem_bytes == 2)
            k_cat2_contig<int4, 2><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
        else if (neg_a_elem_bytes == 4)
            k_cat2_contig<int4, 4><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
        else if (neg_a_elem_bytes == 8)
            k_cat2_contig<int4, 8><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
        else
            k_cat2_contig<int4, 0><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
    } else if (neg_a_elem_bytes == 8 && (a_bytes & 7) == 0 && (b_bytes & 7) == 0
            && aligned(a, 7) && aligned(b, 7) && aligned(out, 7)) {
        int64_t aw = a_bytes >> 3, bw = b_bytes >> 3;
        k_cat2_contig<uint64_t, 8><<<grid_blocks(outer * (aw + bw)), 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint64_t*>(a), static_cast<const uint64_t*>(b),
            static_cast<uint64_t*>(out), outer, aw, bw);
    } else if (neg_a_elem_bytes != 8 && (a_bytes & 3) == 0 && (b_bytes & 3) == 0
            && aligned(a, 3) && aligned(b, 3) && aligned(out, 3)) {
        int64_t aw = a_bytes >> 2, bw = b_bytes >> 2;
        int bl = grid_blocks(outer * (aw + bw));
        if (neg_a_elem_bytes == 2)
            k_cat2_contig<uint32_t, 2><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), static_cast<uint32_t*>(out), outer, aw, bw);
        else if (neg_a_elem_bytes == 4)
            k_cat2_contig<uint32_t, 4><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), static_cast<uint32_t*>(out), outer, aw, bw);
        else
            k_cat2_contig<uint32_t, 0><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), static_cast<uint32_t*>(out), outer, aw, bw);
    } else if ((neg_a_elem_bytes == 0 || neg_a_elem_bytes == 2)
            && (a_bytes & 1) == 0 && (b_bytes & 1) == 0
            && aligned(a, 1) && aligned(b, 1) && aligned(out, 1)) {
        int64_t aw = a_bytes >> 1, bw = b_bytes >> 1;
        int bl = grid_blocks(outer * (aw + bw));
        if (neg_a_elem_bytes == 2)
            k_cat2_contig<uint16_t, 2><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out), outer, aw, bw);
        else
            k_cat2_contig<uint16_t, 0><<<bl, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out), outer, aw, bw);
    } else {
        k_cat2_contig<uint8_t, 0><<<grid_blocks(total_bytes), 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b),
            static_cast<uint8_t*>(out), outer, a_bytes, b_bytes);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cat2_strided4d(
    const void* a, const void* b, void* out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t a_dim_size,
    int64_t sa0, int64_t sa1, int64_t sa2, int64_t sa3,
    int64_t sb0, int64_t sb1, int64_t sb2, int64_t sb3,
    int elem_bytes, int neg_a
) {
    int64_t total = d0 * d1 * d2 * d3;
    if (total <= 0) return;
    // Vectorize 4D strided cat when the innermost axis is unit-stride and
    // aligned (e.g. head-transposed attention Q/K/V concat or RoPE halves).
    if (sa3 == 1 && sb3 == 1 && elem_bytes > 0 && elem_bytes <= 8) {
        auto aligned = [](const void* p, uintptr_t mask) {
            return (reinterpret_cast<uintptr_t>(p) & mask) == 0;
        };
        const int vec16 = 16 / elem_bytes;
        if (vec16 > 1 && (d3 % vec16) == 0
                && (cat_dim != 3 || (a_dim_size % vec16) == 0)
                && (sa0 % vec16) == 0 && (sa1 % vec16) == 0 && (sa2 % vec16) == 0
                && (sb0 % vec16) == 0 && (sb1 % vec16) == 0 && (sb2 % vec16) == 0
                && aligned(a, 15) && aligned(b, 15) && aligned(out, 15)) {
            int64_t d3_v = d3 / vec16;
            int64_t a_sz_v = (cat_dim == 3) ? (a_dim_size / vec16) : a_dim_size;
            int vblocks = grid_blocks(d0 * d1 * d2 * d3_v);
            if (neg_a && elem_bytes == 2)
                k_cat2_strided4d_vec<int4, 2><<<vblocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            else if (neg_a && elem_bytes == 4)
                k_cat2_strided4d_vec<int4, 4><<<vblocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            else if (neg_a && elem_bytes == 8)
                k_cat2_strided4d_vec<int4, 8><<<vblocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            else
                k_cat2_strided4d_vec<int4, 0><<<vblocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    int blocks = grid_blocks(total);
    if (neg_a) {
        switch (elem_bytes) {
            case 2:
                k_cat2_strided4d<uint16_t, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b),
                    static_cast<uint16_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                    sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
                break;
            case 4:
                k_cat2_strided4d<uint32_t, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b),
                    static_cast<uint32_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                    sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
                break;
            case 8:
                k_cat2_strided4d<uint64_t, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const uint64_t*>(a), static_cast<const uint64_t*>(b),
                    static_cast<uint64_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                    sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
                break;
            default: break;
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    switch (elem_bytes) {
        case 1:
            k_cat2_strided4d<uint8_t, false><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b),
                static_cast<uint8_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        case 2:
            k_cat2_strided4d<uint16_t, false><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b),
                static_cast<uint16_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        case 4:
            k_cat2_strided4d<uint32_t, false><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b),
                static_cast<uint32_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        case 8:
            k_cat2_strided4d<uint64_t, false><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint64_t*>(a), static_cast<const uint64_t*>(b),
                static_cast<uint64_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cat2_const(
    const void* x, void* out,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int cat_dim, int64_t fill_len, int fill_first,
    int64_t sx0, int64_t sx1, int64_t sx2, int64_t sx3,
    int elem_bytes, uint64_t fill_bits
) {
    int64_t total = d0 * d1 * d2 * d3;
    if (total <= 0) return;
    int64_t dim_total = (cat_dim == 0) ? d0 : (cat_dim == 1 ? d1 : (cat_dim == 2 ? d2 : d3));
    int64_t a_dim_size = fill_first ? fill_len : (dim_total - fill_len);
    if (sx3 == 1 && elem_bytes > 0 && elem_bytes <= 8) {
        auto aligned = [](const void* p, uintptr_t mask) {
            return (reinterpret_cast<uintptr_t>(p) & mask) == 0;
        };
        const int vec16 = 16 / elem_bytes;
        if (vec16 > 1 && (d3 % vec16) == 0
                && (cat_dim != 3 || (a_dim_size % vec16) == 0)
                && (sx0 % vec16) == 0 && (sx1 % vec16) == 0 && (sx2 % vec16) == 0
                && aligned(x, 15) && aligned(out, 15)) {
            int64_t d3_v = d3 / vec16;
            int64_t a_sz_v = (cat_dim == 3) ? (a_dim_size / vec16) : a_dim_size;
            int4 fv = pack_fill_int4(fill_bits, elem_bytes);
            int vblocks = grid_blocks(d0 * d1 * d2 * d3_v);
            if (fill_first) {
                k_cat2_const_4d<int4, true><<<vblocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const int4*>(x), static_cast<int4*>(out), fv,
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sx0 / vec16, sx1 / vec16, sx2 / vec16, 1);
            } else {
                k_cat2_const_4d<int4, false><<<vblocks, 256, 0, cudaStreamPerThread>>>(
                    static_cast<const int4*>(x), static_cast<int4*>(out), fv,
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sx0 / vec16, sx1 / vec16, sx2 / vec16, 1);
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    int blocks = grid_blocks(total);
    auto launch_scalar = [&](auto tag) {
        using T = decltype(tag);
        T fv = static_cast<T>(fill_bits);
        if (fill_first) {
            k_cat2_const_4d<T, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const T*>(x), static_cast<T*>(out), fv,
                d0, d1, d2, d3, cat_dim, a_dim_size, sx0, sx1, sx2, sx3);
        } else {
            k_cat2_const_4d<T, false><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const T*>(x), static_cast<T*>(out), fv,
                d0, d1, d2, d3, cat_dim, a_dim_size, sx0, sx1, sx2, sx3);
        }
    };
    switch (elem_bytes) {
        case 1: launch_scalar(uint8_t{}); break;
        case 2: launch_scalar(uint16_t{}); break;
        case 4: launch_scalar(uint32_t{}); break;
        case 8: launch_scalar(uint64_t{}); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

// ---- Fast N-way Cat (2..32 contiguous tensors in 1 kernel) ----
namespace {

constexpr int kFastCatNMax = 32;

struct CatNArgs {
    const void* ptrs[kFastCatNMax];
    int64_t ends[kFastCatNMax];
    int64_t row_strides[kFastCatNMax];
    int64_t uniform_w;
    int n;
};

template <typename T>
__global__ void k_cat_n_contig(
    CatNArgs args, T* __restrict__ out, int64_t outer, int64_t row_w
) {
    int64_t total = outer * row_w;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / row_w;
        int64_t col = idx - o * row_w;
        if (args.uniform_w > 0) {
            int k = static_cast<int>(col / args.uniform_w);
            int64_t off = col - static_cast<int64_t>(k) * args.uniform_w;
            const T* src = static_cast<const T*>(args.ptrs[k]);
            out[idx] = __ldg(src + o * args.row_strides[k] + off);
        } else {
            int lo = 0, hi = args.n - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (col < args.ends[mid]) hi = mid;
                else lo = mid + 1;
            }
            int64_t prev = lo > 0 ? args.ends[lo - 1] : 0;
            const T* src = static_cast<const T*>(args.ptrs[lo]);
            out[idx] = __ldg(src + o * args.row_strides[lo] + (col - prev));
        }
    }
}

} // anonymous namespace

void cuda_fast_cat_n_contig(
    const void* const* ptrs, const int64_t* dim_bytes, int n,
    void* out, int64_t outer, const int64_t* src_row_strides
) {
    if (n <= 0 || n > kFastCatNMax || outer <= 0) return;
    int64_t row_bytes = 0;
    bool ok16 = is_aligned16(out);
    bool ok4 = (reinterpret_cast<uintptr_t>(out) & 3u) == 0;
    bool ok2 = (reinterpret_cast<uintptr_t>(out) & 1u) == 0;
    for (int i = 0; i < n; ++i) {
        int64_t rs = src_row_strides ? src_row_strides[i] : dim_bytes[i];
        row_bytes += dim_bytes[i];
        ok16 = ok16 && ((dim_bytes[i] & 15) == 0) && ((rs & 15) == 0) && is_aligned16(ptrs[i]);
        ok4 = ok4 && ((dim_bytes[i] & 3) == 0) && ((rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(ptrs[i]) & 3u) == 0);
        ok2 = ok2 && ((dim_bytes[i] & 1) == 0) && ((rs & 1) == 0) && ((reinterpret_cast<uintptr_t>(ptrs[i]) & 1u) == 0);
    }
    if (row_bytes <= 0) return;
    int shift = ok16 ? 4 : (ok4 ? 2 : (ok2 ? 1 : 0));
    CatNArgs args;
    args.n = n;
    int64_t acc = 0;
    int64_t first_w = dim_bytes[0] >> shift;
    bool uniform = first_w > 0;
    for (int i = 0; i < n; ++i) {
        args.ptrs[i] = ptrs[i];
        int64_t w = dim_bytes[i] >> shift;
        int64_t rs = src_row_strides ? src_row_strides[i] : dim_bytes[i];
        args.row_strides[i] = rs >> shift;
        if (w != first_w) uniform = false;
        acc += w;
        args.ends[i] = acc;
    }
    args.uniform_w = uniform ? first_w : 0;
    int64_t row_w = acc;
    int blocks = grid_blocks(outer * row_w);
    if (shift == 4) {
        k_cat_n_contig<int4><<<blocks, 256, 0, cudaStreamPerThread>>>(args, static_cast<int4*>(out), outer, row_w);
    } else if (shift == 2) {
        k_cat_n_contig<uint32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(args, static_cast<uint32_t*>(out), outer, row_w);
    } else if (shift == 1) {
        k_cat_n_contig<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(args, static_cast<uint16_t*>(out), outer, row_w);
    } else {
        k_cat_n_contig<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(args, static_cast<uint8_t*>(out), outer, row_w);
    }
    checkCudaErrors(cudaGetLastError());
}

namespace {

__device__ __forceinline__ int64_t gather_check_row(
    int64_t raw, int64_t num_in_rows, IndexFault* fault
) {
    int64_t r = raw < 0 ? raw + num_in_rows : raw;
    if ((uint64_t)r >= (uint64_t)num_in_rows) {
        if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
            fault->index = raw;
            fault->size = num_in_rows;
            __threadfence_system();
            fault->dim = 0;
            __threadfence_system();
        } else {
            printf("[jittor] index %lld is out of bounds for dimension 0 with size %lld\n",
                   (long long)raw, (long long)num_in_rows);
        }
        __trap();
        return 0;
    }
    return r;
}

template <typename IdxT, typename ElemT, int VecN>
__global__ void k_gather_rows_1t(
    const ElemT* __restrict__ src, const IdxT* __restrict__ idx,
    ElemT* __restrict__ dst, int64_t num_in_rows, int64_t num_idx,
    IndexFault* fault
) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; r < num_idx; r += stride) {
        int64_t sr = gather_check_row((int64_t)__ldg(idx + r), num_in_rows, fault);
        const ElemT* sp = src + sr * VecN;
        ElemT* dp = dst + r * VecN;
        #pragma unroll
        for (int k = 0; k < VecN; ++k) {
            dp[k] = __ldg(sp + k);
        }
    }
}

template <typename IdxT, typename WordT, int SubWarp>
__global__ void k_gather_rows_subwarp(
    const WordT* __restrict__ src, const IdxT* __restrict__ idx,
    WordT* __restrict__ dst, int64_t num_in_rows, int64_t num_idx,
    int64_t row_words, IndexFault* fault
) {
    int lane = threadIdx.x & (SubWarp - 1);
    unsigned sub_mask = (SubWarp == 32)
        ? 0xffffffffu
        : (((1u << SubWarp) - 1u) << (threadIdx.x & (32 - SubWarp)));
    int64_t group_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / SubWarp;
    int64_t group_stride = ((int64_t)gridDim.x * blockDim.x) / SubWarp;
    for (int64_t r = group_id; r < num_idx; r += group_stride) {
        int64_t sr = 0;
        if (lane == 0) {
            sr = gather_check_row((int64_t)__ldg(idx + r), num_in_rows, fault);
        }
        int lo = __shfl_sync(sub_mask, (int)(sr & 0xffffffffLL), 0, SubWarp);
        int hi = __shfl_sync(sub_mask, (int)((uint64_t)sr >> 32), 0, SubWarp);
        sr = ((int64_t)(uint32_t)hi << 32) | (uint32_t)lo;
        const WordT* sp = src + sr * row_words;
        WordT* dp = dst + r * row_words;
        for (int64_t w = lane; w < row_words; w += SubWarp) {
            dp[w] = __ldg(sp + w);
        }
    }
}

template <typename IdxT>
static void dispatch_gather_rows(
    const void* src, const IdxT* idx, void* dst,
    int64_t num_in_rows, int64_t num_idx, int64_t row_bytes,
    IndexFault* fault
) {
    uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    bool a16 = ((s_addr | d_addr) & 15u) == 0 && (row_bytes & 15) == 0;
    bool a8 = ((s_addr | d_addr) & 7u) == 0 && (row_bytes & 7) == 0;
    bool a4 = ((s_addr | d_addr) & 3u) == 0 && (row_bytes & 3) == 0;
    bool a2 = ((s_addr | d_addr) & 1u) == 0 && (row_bytes & 1) == 0;

    if (row_bytes == 16 && a16) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, int4, 1><<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const int4*>(src), idx, static_cast<int4*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 8 && a8) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint64_t, 1><<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint64_t*>(src), idx, static_cast<uint64_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 4 && a4) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint32_t, 1><<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint32_t*>(src), idx, static_cast<uint32_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 12 && a4) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint32_t, 3><<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint32_t*>(src), idx, static_cast<uint32_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 2 && a2) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint16_t, 1><<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint16_t*>(src), idx, static_cast<uint16_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 1) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint8_t, 1><<<blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint8_t*>(src), idx, static_cast<uint8_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }

    auto launch_sw = [&](auto tag, int64_t words) {
        using W = decltype(tag);
        if (words >= 16) {
            int blocks = grid_blocks(num_idx * 32);
            k_gather_rows_subwarp<IdxT, W, 32><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        } else if (words >= 8) {
            int blocks = grid_blocks(num_idx * 16);
            k_gather_rows_subwarp<IdxT, W, 16><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        } else if (words >= 4) {
            int blocks = grid_blocks(num_idx * 8);
            k_gather_rows_subwarp<IdxT, W, 8><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        } else {
            int blocks = grid_blocks(num_idx * 4);
            k_gather_rows_subwarp<IdxT, W, 4><<<blocks, 256, 0, cudaStreamPerThread>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        }
    };

    if (a16) {
        launch_sw(int4{}, row_bytes >> 4);
    } else if (a4) {
        launch_sw(uint32_t{}, row_bytes >> 2);
    } else if (a2) {
        launch_sw(uint16_t{}, row_bytes >> 1);
    } else {
        launch_sw(uint8_t{}, row_bytes);
    }
}

// ---------------------------------------------------------------------------
// Precompiled LayerNorm (optional weight/bias, f32/f16/bf16), RMSNorm, SiLU,
// O(L) CumMax/CumMin, Histc, Cross, Dot, and Where kernels.
// ---------------------------------------------------------------------------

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

// Warp-per-row LayerNorm for hidden <= 512 (fits in 16 float registers per lane).
template <int DTYPE>
__global__ void k_layer_norm_warp(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int64_t rows, int64_t hidden, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int per = static_cast<int>((hidden + 31) >> 5);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * hidden;
        float cache[16];
        float sum = 0.0f;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            float v = (j < hidden) ? load_elem_f32<DTYPE>(x, base + j) : 0.0f;
            cache[i] = v;
            sum += v;
        }
        sum = warp_allsum_f32(sum);
        bool use_double = !isfinite(sum);
        float mean = sum / static_cast<float>(hidden);
        float inv_std = 0.0f;
        if (!use_double) {
            float var = 0.0f;
            for (int i = 0; i < per; ++i) {
                int j = lane + (i << 5);
                if (j < hidden) {
                    float d = cache[i] - mean;
                    var += d * d;
                }
            }
            var = warp_allsum_f32(var);
            use_double = !isfinite(var);
            inv_std = ::rsqrtf(var / static_cast<float>(hidden) + eps);
        }
        if (use_double) {
            double dsum = 0.0;
            for (int j = lane; j < hidden; j += 32) dsum += static_cast<double>(load_elem_f32<DTYPE>(x, base + j));
            double dmean = warp_allsum_f64(dsum) / static_cast<double>(hidden);
            double dvar = 0.0;
            for (int j = lane; j < hidden; j += 32) {
                double d = static_cast<double>(load_elem_f32<DTYPE>(x, base + j)) - dmean;
                dvar += d * d;
            }
            double dinv = 1.0 / ::sqrt(warp_allsum_f64(dvar) / static_cast<double>(hidden) + static_cast<double>(eps));
            for (int j = lane; j < hidden; j += 32) {
                double outv = (static_cast<double>(load_elem_f32<DTYPE>(x, base + j)) - dmean) * dinv;
                if (weight) outv *= static_cast<double>(load_elem_f32<DTYPE>(weight, j));
                if (bias)   outv += static_cast<double>(load_elem_f32<DTYPE>(bias, j));
                store_elem_f32<DTYPE>(y, base + j, static_cast<float>(outv));
            }
            continue;
        }
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < hidden) {
                float outv = (cache[i] - mean) * inv_std;
                if (weight) outv *= load_elem_f32<DTYPE>(weight, j);
                if (bias)   outv += load_elem_f32<DTYPE>(bias, j);
                store_elem_f32<DTYPE>(y, base + j, outv);
            }
        }
    }
}

// Block-per-row LayerNorm (256 threads/block; caches in registers up to hidden <= 2048).
template <int DTYPE, bool CACHE_REGS>
__global__ void k_layer_norm_block(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[8];
    __shared__ double sd_buf[8];
    __shared__ float s_mean;
    __shared__ float s_inv;
    __shared__ double sd_mean;
    __shared__ double sd_inv;
    __shared__ int s_use_double;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * hidden;
        float cache[CACHE_REGS ? 8 : 1];
        float sum = 0.0f;
        if constexpr (CACHE_REGS) {
            int k = 0;
            for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                float v = load_elem_f32<DTYPE>(x, base + j);
                cache[k] = v;
                sum += v;
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                sum += load_elem_f32<DTYPE>(x, base + j);
            }
        }
        sum = warp_allsum_f32(sum);
        if (lane == 0) s_buf[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
            v = warp_allsum_f32(v);
            if (lane == 0) {
                s_use_double = !isfinite(v) ? 1 : 0;
                s_mean = v / static_cast<float>(hidden);
            }
        }
        __syncthreads();

        if (!s_use_double) {
            float mean = s_mean;
            float var = 0.0f;
            if constexpr (CACHE_REGS) {
                int k = 0;
                for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                    float d = cache[k] - mean;
                    var += d * d;
                }
            } else {
                for (int64_t j = tid; j < hidden; j += blockDim.x) {
                    float d = load_elem_f32<DTYPE>(x, base + j) - mean;
                    var += d * d;
                }
            }
            var = warp_allsum_f32(var);
            if (lane == 0) s_buf[wid] = var;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
                v = warp_allsum_f32(v);
                if (lane == 0) {
                    if (!isfinite(v)) {
                        s_use_double = 1;
                    } else {
                        s_inv = ::rsqrtf(v / static_cast<float>(hidden) + eps);
                    }
                }
            }
            __syncthreads();
        }

        if (s_use_double) {
            double dsum = 0.0;
            for (int64_t j = tid; j < hidden; j += blockDim.x)
                dsum += static_cast<double>(load_elem_f32<DTYPE>(x, base + j));
            dsum = warp_allsum_f64(dsum);
            if (lane == 0) sd_buf[wid] = dsum;
            __syncthreads();
            if (wid == 0) {
                double v = (lane < nwarps) ? sd_buf[lane] : 0.0;
                v = warp_allsum_f64(v);
                if (lane == 0) sd_mean = v / static_cast<double>(hidden);
            }
            __syncthreads();
            double dmean = sd_mean;
            double dvar = 0.0;
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                double d = static_cast<double>(load_elem_f32<DTYPE>(x, base + j)) - dmean;
                dvar += d * d;
            }
            dvar = warp_allsum_f64(dvar);
            if (lane == 0) sd_buf[wid] = dvar;
            __syncthreads();
            if (wid == 0) {
                double v = (lane < nwarps) ? sd_buf[lane] : 0.0;
                v = warp_allsum_f64(v);
                if (lane == 0) sd_inv = 1.0 / ::sqrt(v / static_cast<double>(hidden) + static_cast<double>(eps));
            }
            __syncthreads();
            double dinv = sd_inv;
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                double outv = (static_cast<double>(load_elem_f32<DTYPE>(x, base + j)) - dmean) * dinv;
                if (weight) outv *= static_cast<double>(load_elem_f32<DTYPE>(weight, j));
                if (bias)   outv += static_cast<double>(load_elem_f32<DTYPE>(bias, j));
                store_elem_f32<DTYPE>(y, base + j, static_cast<float>(outv));
            }
        } else {
            float mean = s_mean;
            float inv_std = s_inv;
            if constexpr (CACHE_REGS) {
                int k = 0;
                for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                    float outv = (cache[k] - mean) * inv_std;
                    if (weight) outv *= load_elem_f32<DTYPE>(weight, j);
                    if (bias)   outv += load_elem_f32<DTYPE>(bias, j);
                    store_elem_f32<DTYPE>(y, base + j, outv);
                }
            } else {
                for (int64_t j = tid; j < hidden; j += blockDim.x) {
                    float outv = (load_elem_f32<DTYPE>(x, base + j) - mean) * inv_std;
                    if (weight) outv *= load_elem_f32<DTYPE>(weight, j);
                    if (bias)   outv += load_elem_f32<DTYPE>(bias, j);
                    store_elem_f32<DTYPE>(y, base + j, outv);
                }
            }
        }
        __syncthreads();
    }
}

template <int DTYPE>
static void dispatch_layer_norm(
    const void* x, const void* weight, const void* bias, void* y,
    int64_t rows, int64_t hidden, float eps
) {
    if (hidden <= 512 && rows >= 64) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_layer_norm_warp<DTYPE><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, weight, bias, y, rows, hidden, eps);
    } else if (hidden <= 2048) {
        int threads = (hidden <= 128) ? 64 : ((hidden <= 512) ? 128 : 256);
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_layer_norm_block<DTYPE, true><<<blocks, threads, 0, cudaStreamPerThread>>>(
            x, weight, bias, y, rows, hidden, eps);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_layer_norm_block<DTYPE, false><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, weight, bias, y, rows, hidden, eps);
    }
}

// ---- Fast RMSNorm (warp-per-row + block-per-row, f32/f16/bf16) ----
// Matches HuggingFace Qwen3/Llama RMSNorm and `rms_norm_cuda.py`
// (`round_before_weight=True`): rounds normalized `x * inv_rms` to the
// target half/bfloat16 dtype before multiplying by `weight`.
template <int DTYPE>
__device__ __forceinline__ float round_norm_elem(float v) {
    if constexpr (DTYPE == 0) {
        return v;
    } else if constexpr (DTYPE == 1) {
        return fp16_bits_to_f32(f32_to_fp16_bits(v));
    } else {
        return bf16_bits_to_f32(f32_to_bf16_bits(v));
    }
}

template <int DTYPE, bool ROUND_BEFORE_WEIGHT>
__global__ void k_rms_norm_warp(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    void* __restrict__ y,
    int64_t rows, int64_t hidden, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int per = static_cast<int>((hidden + 31) >> 5);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t base = row * hidden;
        float cache[16];
        float sq = 0.0f;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            float v = (j < hidden) ? load_elem_f32<DTYPE>(x, base + j) : 0.0f;
            cache[i] = v;
            sq += v * v;
        }
        sq = warp_allsum_f32(sq);
        float inv_rms = ::rsqrtf(sq / static_cast<float>(hidden) + eps);
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < hidden) {
                float norm = ROUND_BEFORE_WEIGHT ? round_norm_elem<DTYPE>(cache[i] * inv_rms) : (cache[i] * inv_rms);
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j)) : norm;
                store_elem_f32<DTYPE>(y, base + j, out_v);
            }
        }
    }
}

template <int DTYPE, bool CACHE_REGS, bool ROUND_BEFORE_WEIGHT>
__global__ void k_rms_norm_block(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    void* __restrict__ y,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[8];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * hidden;
        float cache[CACHE_REGS ? 8 : 1];
        float sq = 0.0f;
        if constexpr (CACHE_REGS) {
            int k = 0;
            for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                float v = load_elem_f32<DTYPE>(x, base + j);
                cache[k] = v;
                sq += v * v;
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                float v = load_elem_f32<DTYPE>(x, base + j);
                sq += v * v;
            }
        }
        sq = warp_allsum_f32(sq);
        if (lane == 0) s_buf[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
            v = warp_allsum_f32(v);
            if (lane == 0) s_inv = ::rsqrtf(v / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
        float inv_rms = s_inv;
        if constexpr (CACHE_REGS) {
            int k = 0;
            for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                float norm = ROUND_BEFORE_WEIGHT ? round_norm_elem<DTYPE>(cache[k] * inv_rms) : (cache[k] * inv_rms);
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j)) : norm;
                store_elem_f32<DTYPE>(y, base + j, out_v);
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                float v = load_elem_f32<DTYPE>(x, base + j);
                float norm = ROUND_BEFORE_WEIGHT ? round_norm_elem<DTYPE>(v * inv_rms) : (v * inv_rms);
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j)) : norm;
                store_elem_f32<DTYPE>(y, base + j, out_v);
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool ROUND_BEFORE_WEIGHT>
static void dispatch_rms_norm(
    const void* x, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps
) {
    if (hidden <= 128) {
        int wpb = (rows <= 8) ? 1 : ((rows <= 32) ? 4 : 8);
        int threads = wpb * 32;
        int blocks = static_cast<int>(std::min<int64_t>((rows + wpb - 1) / wpb, 65535));
        k_rms_norm_warp<DTYPE, ROUND_BEFORE_WEIGHT><<<blocks, threads, 0, cudaStreamPerThread>>>(
            x, weight, y, rows, hidden, eps);
    } else if (hidden <= 512 && rows >= 32) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_rms_norm_warp<DTYPE, ROUND_BEFORE_WEIGHT><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, weight, y, rows, hidden, eps);
    } else if (hidden <= 2048) {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_rms_norm_block<DTYPE, true, ROUND_BEFORE_WEIGHT><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, weight, y, rows, hidden, eps);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_rms_norm_block<DTYPE, false, ROUND_BEFORE_WEIGHT><<<blocks, 256, 0, cudaStreamPerThread>>>(
            x, weight, y, rows, hidden, eps);
    }
}

// ---- Fast SiLU (f32 / f16 / bf16 with FP32 opmath) ----
__device__ __forceinline__ float silu_f32(float v) {
    return v / (1.0f + ::expf(-v));
}

template <bool IS_BF16>
__global__ void k_silu_16f_vec2(
    const uint32_t* __restrict__ x2, uint32_t* __restrict__ y2, int64_t n2
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n2;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float f0, f1;
        unpack_pair_16f<IS_BF16>(x2[i], f0, f1);
        f0 = silu_f32(f0);
        f1 = silu_f32(f1);
        uint16_t b0 = IS_BF16 ? f32_to_bf16_bits(f0) : f32_to_fp16_bits(f0);
        uint16_t b1 = IS_BF16 ? f32_to_bf16_bits(f1) : f32_to_fp16_bits(f1);
        y2[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    }
}

template <bool IS_BF16>
__global__ void k_silu_16f_scalar(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float f = IS_BF16 ? bf16_bits_to_f32(x[i]) : fp16_bits_to_f32(x[i]);
        f = silu_f32(f);
        y[i] = IS_BF16 ? f32_to_bf16_bits(f) : f32_to_fp16_bits(f);
    }
}

// ---- Fast O(L) CumMax / CumMin (first-index tie-breaking, NaN-propagating) ----
template <int IS_MIN>
__device__ __forceinline__ void cumminmax_combine(
    float av, int64_t ai, float bv, int64_t bi, float& ov, int64_t& oi
) {
    // a precedes b. Keep a if a is NaN; else take b if b is NaN or strictly better.
    if (isnan(av)) {
        ov = av; oi = ai;
        return;
    }
    bool b_wins = isnan(bv) || (IS_MIN ? (bv < av) : (bv > av));
    if (b_wins) {
        ov = bv; oi = bi;
    } else {
        ov = av; oi = ai;
    }
}

template <int IS_MIN>
__global__ void k_cumminmax_warp_f32(
    const float* __restrict__ xp,
    float* __restrict__ vp,
    int64_t* __restrict__ ip,
    int64_t rows, int64_t width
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
            float v = active ? xp[row_start + col] : (IS_MIN ? CUDART_INF_F : -CUDART_INF_F);
            int64_t idx = active ? col : width;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float pv = __shfl_up_sync(0xffffffffu, v, d);
                int64_t pi = __shfl_up_sync(0xffffffffu, idx, d);
                if (lane >= d) {
                    cumminmax_combine<IS_MIN>(pv, pi, v, idx, v, idx);
                }
            }
            if (has_carry) {
                cumminmax_combine<IS_MIN>(carry_v, carry_i, v, idx, v, idx);
            }
            if (active) {
                vp[row_start + col] = v;
                ip[row_start + col] = idx;
            }
            carry_v = __shfl_sync(0xffffffffu, v, 31);
            carry_i = __shfl_sync(0xffffffffu, idx, 31);
            has_carry = true;
        }
    }
}

template <int IS_MIN>
__global__ void k_cumminmax_strided_f32(
    const float* __restrict__ xp,
    float* __restrict__ vp,
    int64_t* __restrict__ ip,
    int64_t outer, int64_t dim_size, int64_t inner
) {
    const int64_t total_fibers = outer * inner;
    for (int64_t f = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         f < total_fibers;
         f += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = f / inner;
        int64_t in_i = f - o * inner;
        int64_t base = o * dim_size * inner + in_i;
        float best_v = xp[base];
        int64_t best_i = 0;
        vp[base] = best_v;
        ip[base] = 0;
        for (int64_t k = 1; k < dim_size; ++k) {
            float cur = xp[base + k * inner];
            cumminmax_combine<IS_MIN>(best_v, best_i, cur, k, best_v, best_i);
            vp[base + k * inner] = best_v;
            ip[base + k * inner] = best_i;
        }
    }
}

// ---- Fast Shared-Memory Histogram (histc) ----
__global__ void k_histc_smem_f32(
    const float* __restrict__ x, float* __restrict__ out,
    int64_t n, int bins, float min_val, float max_val, float inv_bin_len
) {
    extern __shared__ float s_hist[];
    for (int i = threadIdx.x; i < bins; i += blockDim.x) s_hist[i] = 0.0f;
    __syncthreads();
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = x[i];
        if (v >= min_val && v <= max_val) {
            int b = (v == max_val)
                ? (bins - 1)
                : static_cast<int>(::floorf((v - min_val) * inv_bin_len));
            if (b < 0) b = 0;
            if (b >= bins) b = bins - 1;
            atomicAdd(&s_hist[b], 1.0f);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < bins; i += blockDim.x) {
        float c = s_hist[i];
        if (c != 0.0f) atomicAdd(&out[i], c);
    }
}

__global__ void k_histc_global_f32(
    const float* __restrict__ x, float* __restrict__ out,
    int64_t n, int64_t bins, float min_val, float max_val, float inv_bin_len
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = x[i];
        if (v >= min_val && v <= max_val) {
            int64_t b = (v == max_val)
                ? (bins - 1)
                : static_cast<int64_t>(::floorf((v - min_val) * inv_bin_len));
            if (b < 0) b = 0;
            if (b >= bins) b = bins - 1;
            atomicAdd(&out[b], 1.0f);
        }
    }
}

// ---- Fast 3D Cross Product ----
__global__ void k_cross_inner1_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    int64_t outer
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < outer;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t base = i * 3;
        float a0 = a[base], a1 = a[base + 1], a2 = a[base + 2];
        float b0 = b[base], b1 = b[base + 1], b2 = b[base + 2];
        out[base]     = a1 * b2 - a2 * b1;
        out[base + 1] = a2 * b0 - a0 * b2;
        out[base + 2] = a0 * b1 - a1 * b0;
    }
}

__global__ void k_cross_strided_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    int64_t outer, int64_t inner
) {
    int64_t total = outer * inner;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / inner;
        int64_t ii = idx - o * inner;
        int64_t base = o * 3 * inner + ii;
        float a0 = a[base], a1 = a[base + inner], a2 = a[base + 2 * inner];
        float b0 = b[base], b1 = b[base + inner], b2 = b[base + 2 * inner];
        out[base]             = a1 * b2 - a2 * b1;
        out[base + inner]     = a2 * b0 - a0 * b2;
        out[base + 2 * inner] = a0 * b1 - a1 * b0;
    }
}

// ---- Fast 1D Dot Product (f32 / f16 / bf16) ----
__global__ void k_dot_stage1_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ part, int64_t n
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    if (is_aligned16(a) && is_aligned16(b)) {
        int64_t n4 = n >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
             i < n4;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            float4 va = a4[i], vb = b4[i];
            acc += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
        }
        int64_t tail_start = n4 << 2;
        if (blockIdx.x == 0 && tail_start + tid < n) {
            acc += a[tail_start + tid] * b[tail_start + tid];
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
             i < n;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            acc += a[i] * b[i];
        }
    }
    acc = warp_allsum_f32(acc);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) part[blockIdx.x] = v;
    }
}

template <bool IS_BF16>
__global__ void k_dot_stage1_16f(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    float* __restrict__ part, int64_t n
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u) == 0) {
        int64_t n2 = n >> 1;
        const uint32_t* a2 = reinterpret_cast<const uint32_t*>(a);
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(b);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
             i < n2;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            float fa0, fa1, fb0, fb1;
            unpack_pair_16f<IS_BF16>(a2[i], fa0, fa1);
            unpack_pair_16f<IS_BF16>(b2[i], fb0, fb1);
            acc += fa0 * fb0 + fa1 * fb1;
        }
        if (blockIdx.x == 0 && tid == 0 && (n & 1)) {
            float fa = IS_BF16 ? bf16_bits_to_f32(a[n - 1]) : fp16_bits_to_f32(a[n - 1]);
            float fb = IS_BF16 ? bf16_bits_to_f32(b[n - 1]) : fp16_bits_to_f32(b[n - 1]);
            acc += fa * fb;
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
             i < n;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            float fa = IS_BF16 ? bf16_bits_to_f32(a[i]) : fp16_bits_to_f32(a[i]);
            float fb = IS_BF16 ? bf16_bits_to_f32(b[i]) : fp16_bits_to_f32(b[i]);
            acc += fa * fb;
        }
    }
    acc = warp_allsum_f32(acc);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) part[blockIdx.x] = v;
    }
}

template <int OUT_DTYPE>
__global__ void k_dot_stage2(const float* __restrict__ part, void* __restrict__ out, int n_blocks) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float acc = 0.0f;
    for (int i = tid; i < n_blocks; i += blockDim.x) acc += part[i];
    acc = warp_allsum_f32(acc);
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s[lane] : 0.0f;
        v = warp_allsum_f32(v);
        if (lane == 0) store_elem_f32<OUT_DTYPE>(out, 0, v);
    }
}

// ---- Fast Contiguous Where (1/2/4/8-byte dtypes) ----
template <typename T>
__global__ void k_where_contig(
    const uint8_t* __restrict__ cond,
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = cond[i] ? a[i] : b[i];
    }
}

__global__ void k_arange_i64(int64_t* __restrict__ out, int64_t start, int64_t step, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = start + i * step;
    }
}

} // anonymous namespace

void cuda_fast_gather_rows(
    const void* src, const void* indices, void* dst,
    int64_t num_in_rows, int64_t num_idx, int64_t row_bytes,
    int idx_is_i64, IndexFault* fault
) {
    if (num_idx <= 0 || row_bytes <= 0 || num_in_rows <= 0) return;
    if (idx_is_i64) {
        dispatch_gather_rows<int64_t>(
            src, static_cast<const int64_t*>(indices), dst,
            num_in_rows, num_idx, row_bytes, fault);
    } else {
        dispatch_gather_rows<int32_t>(
            src, static_cast<const int32_t*>(indices), dst,
            num_in_rows, num_idx, row_bytes, fault);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_layer_norm(
    const void* x, const void* weight, const void* bias, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id
) {
    if (rows <= 0 || hidden <= 0) return;
    if (dtype_id == 0) dispatch_layer_norm<0>(x, weight, bias, y, rows, hidden, eps);
    else if (dtype_id == 1) dispatch_layer_norm<1>(x, weight, bias, y, rows, hidden, eps);
    else if (dtype_id == 2) dispatch_layer_norm<2>(x, weight, bias, y, rows, hidden, eps);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_rms_norm(
    const void* x, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id,
    int round_before_weight
) {
    if (rows <= 0 || hidden <= 0) return;
    if (dtype_id == 0) {
        dispatch_rms_norm<0, false>(x, weight, y, rows, hidden, eps);
    } else if (dtype_id == 1) {
        if (round_before_weight) dispatch_rms_norm<1, true>(x, weight, y, rows, hidden, eps);
        else dispatch_rms_norm<1, false>(x, weight, y, rows, hidden, eps);
    } else if (dtype_id == 2) {
        if (round_before_weight) dispatch_rms_norm<2, true>(x, weight, y, rows, hidden, eps);
        else dispatch_rms_norm<2, false>(x, weight, y, rows, hidden, eps);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_silu(const void* x, void* y, int64_t n, int dtype_id) {
    if (n <= 0) return;
    if (dtype_id == 0) {
        cuda_fast_unary_f32(FastUnaryOp::Silu, static_cast<const float*>(x),
                            static_cast<float*>(y), n, 0.0f, 0.0f, 0);
        return;
    }
    bool aligned4 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 3u) == 0;
    if (dtype_id == 1) {
        if (aligned4 && (n & 1) == 0) {
            int64_t n2 = n >> 1;
            k_silu_16f_vec2<false><<<grid_blocks(n2), 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), n2);
        } else {
            k_silu_16f_scalar<false><<<grid_blocks(n), 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), n);
        }
    } else if (dtype_id == 2) {
        if (aligned4 && (n & 1) == 0) {
            int64_t n2 = n >> 1;
            k_silu_16f_vec2<true><<<grid_blocks(n2), 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), n2);
        } else {
            k_silu_16f_scalar<true><<<grid_blocks(n), 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), n);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cumminmax_f32(
    const float* x, float* vals, int64_t* idxs,
    int64_t outer, int64_t dim_size, int64_t inner, int is_min
) {
    if (outer <= 0 || dim_size <= 0 || inner <= 0) return;
    if (inner == 1) {
        int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (is_min) {
            k_cumminmax_warp_f32<1><<<blocks, 256, 0, cudaStreamPerThread>>>(x, vals, idxs, outer, dim_size);
        } else {
            k_cumminmax_warp_f32<0><<<blocks, 256, 0, cudaStreamPerThread>>>(x, vals, idxs, outer, dim_size);
        }
    } else {
        int blocks = grid_blocks(outer * inner);
        if (is_min) {
            k_cumminmax_strided_f32<1><<<blocks, 256, 0, cudaStreamPerThread>>>(x, vals, idxs, outer, dim_size, inner);
        } else {
            k_cumminmax_strided_f32<0><<<blocks, 256, 0, cudaStreamPerThread>>>(x, vals, idxs, outer, dim_size, inner);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_histc_f32(
    const float* x, float* out,
    int64_t n, int64_t bins, float min_val, float max_val
) {
    if (bins <= 0) return;
    checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(bins) * sizeof(float), cudaStreamPerThread));
    if (n <= 0 || !(max_val > min_val)) return;
    float inv_bin_len = static_cast<float>(static_cast<double>(bins) / (static_cast<double>(max_val) - static_cast<double>(min_val)));
    if (bins <= 4096) {
        int blocks = static_cast<int>(std::min<int64_t>(grid_blocks(n, 256), 256));
        size_t smem = static_cast<size_t>(bins) * sizeof(float);
        k_histc_smem_f32<<<blocks, 256, smem, cudaStreamPerThread>>>(
            x, out, n, static_cast<int>(bins), min_val, max_val, inv_bin_len);
    } else {
        k_histc_global_f32<<<grid_blocks(n, 256), 256, 0, cudaStreamPerThread>>>(
            x, out, n, bins, min_val, max_val, inv_bin_len);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_f32(
    const float* a, const float* b, float* out,
    int64_t outer, int64_t inner
) {
    if (outer <= 0 || inner <= 0) return;
    if (inner == 1) {
        k_cross_inner1_f32<<<grid_blocks(outer), 256, 0, cudaStreamPerThread>>>(a, b, out, outer);
    } else {
        k_cross_strided_f32<<<grid_blocks(outer * inner), 256, 0, cudaStreamPerThread>>>(a, b, out, outer, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_dot_f32(
    const float* a, const float* b, float* out, float* part_buf,
    int64_t n, int n_blocks
) {
    if (n <= 0 || n_blocks <= 0) return;
    k_dot_stage1_f32<<<n_blocks, 256, 0, cudaStreamPerThread>>>(a, b, part_buf, n);
    k_dot_stage2<0><<<1, 256, 0, cudaStreamPerThread>>>(part_buf, out, n_blocks);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_dot_16f(
    const void* a, const void* b, void* out, float* part_buf,
    int64_t n, int n_blocks, int is_bf16
) {
    if (n <= 0 || n_blocks <= 0) return;
    if (is_bf16) {
        k_dot_stage1_16f<true><<<n_blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), part_buf, n);
        k_dot_stage2<2><<<1, 256, 0, cudaStreamPerThread>>>(part_buf, out, n_blocks);
    } else {
        k_dot_stage1_16f<false><<<n_blocks, 256, 0, cudaStreamPerThread>>>(
            static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), part_buf, n);
        k_dot_stage2<1><<<1, 256, 0, cudaStreamPerThread>>>(part_buf, out, n_blocks);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_where(
    const uint8_t* cond, const void* a, const void* b, void* out,
    int64_t n, int elem_bytes
) {
    if (n <= 0) return;
    int blocks = grid_blocks(n);
    switch (elem_bytes) {
        case 1:
            k_where_contig<uint8_t><<<blocks, 256, 0, cudaStreamPerThread>>>(
                cond, static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b),
                static_cast<uint8_t*>(out), n);
            break;
        case 2:
            k_where_contig<uint16_t><<<blocks, 256, 0, cudaStreamPerThread>>>(
                cond, static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b),
                static_cast<uint16_t*>(out), n);
            break;
        case 4:
            k_where_contig<uint32_t><<<blocks, 256, 0, cudaStreamPerThread>>>(
                cond, static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b),
                static_cast<uint32_t*>(out), n);
            break;
        case 8:
            k_where_contig<uint64_t><<<blocks, 256, 0, cudaStreamPerThread>>>(
                cond, static_cast<const uint64_t*>(a), static_cast<const uint64_t*>(b),
                static_cast<uint64_t*>(out), n);
            break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_arange_i64(int64_t* out, int64_t start, int64_t step, int64_t n) {
    if (n <= 0) return;
    int threads = (n <= 64) ? 64 : 256;
    int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, 65535));
    k_arange_i64<<<blocks, threads, 0, cudaStreamPerThread>>>(out, start, step, n);
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
