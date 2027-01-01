// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA FP16/BF16 unary/binary, bitwise/logical, predicate,
// GLU, and PReLU kernels (compiled in parallel with other fast_ops/*.cu).
#include "elementwise_math.cuh"

namespace jittor {
using namespace fast_ops_detail;
namespace {

// ---- FP16 / BF16 Unary (FP32 opmath, 128-bit vec8 / 64-bit vec4) ----
template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_fast_unary_16f_vec8(
    const uint4* __restrict__ x8, uint4* __restrict__ y8,
    int64_t n8, float p0, float p1, int flags
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = x8[i];
        uint4 r;
        float f0, f1;
        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
        r.x = pack_pair_16f<IS_BF16>(apply_unary_f32<OP>(f0, p0, p1, flags),
                                     apply_unary_f32<OP>(f1, p0, p1, flags));
        unpack_pair_16f<IS_BF16>(v.y, f0, f1);
        r.y = pack_pair_16f<IS_BF16>(apply_unary_f32<OP>(f0, p0, p1, flags),
                                     apply_unary_f32<OP>(f1, p0, p1, flags));
        unpack_pair_16f<IS_BF16>(v.z, f0, f1);
        r.z = pack_pair_16f<IS_BF16>(apply_unary_f32<OP>(f0, p0, p1, flags),
                                     apply_unary_f32<OP>(f1, p0, p1, flags));
        unpack_pair_16f<IS_BF16>(v.w, f0, f1);
        r.w = pack_pair_16f<IS_BF16>(apply_unary_f32<OP>(f0, p0, p1, flags),
                                     apply_unary_f32<OP>(f1, p0, p1, flags));
        y8[i] = r;
    }
}

template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_fast_unary_16f_vec4(
    const uint2* __restrict__ x4, uint2* __restrict__ y4,
    int64_t n4, float p0, float p1, int flags
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint2 v = x4[i];
        uint2 r;
        float f0, f1;
        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
        r.x = pack_pair_16f<IS_BF16>(apply_unary_f32<OP>(f0, p0, p1, flags),
                                     apply_unary_f32<OP>(f1, p0, p1, flags));
        unpack_pair_16f<IS_BF16>(v.y, f0, f1);
        r.y = pack_pair_16f<IS_BF16>(apply_unary_f32<OP>(f0, p0, p1, flags),
                                     apply_unary_f32<OP>(f1, p0, p1, flags));
        y4[i] = r;
    }
}

template <int OP, bool IS_BF16>
__global__ void k_fast_unary_16f_vec2(
    const uint32_t* __restrict__ x2, uint32_t* __restrict__ y2,
    int64_t n2, float p0, float p1, int flags
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n2;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float f0, f1;
        unpack_pair_16f<IS_BF16>(x2[i], f0, f1);
        f0 = apply_unary_f32<OP>(f0, p0, p1, flags);
        f1 = apply_unary_f32<OP>(f1, p0, p1, flags);
        y2[i] = pack_pair_16f<IS_BF16>(f0, f1);
    }
}

template <int OP, bool IS_BF16>
__global__ void k_fast_unary_16f_scalar(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    int64_t n, float p0, float p1, int flags
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float f = IS_BF16 ? bf16_bits_to_f32(x[i]) : fp16_bits_to_f32(x[i]);
        f = apply_unary_f32<OP>(f, p0, p1, flags);
        y[i] = IS_BF16 ? f32_to_bf16_bits(f) : f32_to_fp16_bits(f);
    }
}

template <int OP, bool IS_BF16>
static void launch_unary_16f(
    const void* x, void* y, int64_t n, float p0, float p1, int flags
) {
    // Limit the number of live FP32 intermediates for the full tanhf path.
    if constexpr (OP == (int)FastUnaryOp::Lgamma || OP == (int)FastUnaryOp::Digamma
            || OP == (int)FastUnaryOp::Erfinv || (IS_BF16 && OP == (int)FastUnaryOp::GeluTanh)) {
        bool aligned8 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 7u) == 0;
        if (n >= 4 && (n & 3) == 0 && aligned8) {
            int64_t n4 = n >> 2;
            k_fast_unary_16f_vec4<OP, IS_BF16><<<grid_blocks(n4), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint2*>(x), static_cast<uint2*>(y), n4, p0, p1, flags);
            return;
        }
    }
    if (n >= 8 && (n & 7) == 0 && is_aligned16(x) && is_aligned16(y)) {
        int64_t n8 = n >> 3;
        k_fast_unary_16f_vec8<OP, IS_BF16><<<grid_blocks(n8), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint4*>(x), static_cast<uint4*>(y), n8, p0, p1, flags);
        return;
    }
    bool aligned4 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 3u) == 0;
    if (aligned4 && (n & 1) == 0 && n >= 2) {
        int64_t n2 = n >> 1;
        k_fast_unary_16f_vec2<OP, IS_BF16><<<grid_blocks(n2), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), n2, p0, p1, flags);
    } else {
        k_fast_unary_16f_scalar<OP, IS_BF16><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), n, p0, p1, flags);
    }
}

template <bool IS_BF16>
static void dispatch_unary_16f(
    FastUnaryOp op, const void* x, void* y, int64_t n, float p0, float p1, int flags
) {
    switch (op) {
        case FastUnaryOp::Exp:         launch_unary_16f<(int)FastUnaryOp::Exp, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Log:         launch_unary_16f<(int)FastUnaryOp::Log, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Log1p:       launch_unary_16f<(int)FastUnaryOp::Log1p, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Log2:        launch_unary_16f<(int)FastUnaryOp::Log2, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Exp2:        launch_unary_16f<(int)FastUnaryOp::Exp2, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Expm1:       launch_unary_16f<(int)FastUnaryOp::Expm1, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sqrt:        launch_unary_16f<(int)FastUnaryOp::Sqrt, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Rsqrt:       launch_unary_16f<(int)FastUnaryOp::Rsqrt, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Reciprocal:  launch_unary_16f<(int)FastUnaryOp::Reciprocal, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Abs:         launch_unary_16f<(int)FastUnaryOp::Abs, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Neg:         launch_unary_16f<(int)FastUnaryOp::Neg, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sin:         launch_unary_16f<(int)FastUnaryOp::Sin, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Cos:         launch_unary_16f<(int)FastUnaryOp::Cos, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Tan:         launch_unary_16f<(int)FastUnaryOp::Tan, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Tanh:        launch_unary_16f<(int)FastUnaryOp::Tanh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sigmoid:     launch_unary_16f<(int)FastUnaryOp::Sigmoid, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Relu:        launch_unary_16f<(int)FastUnaryOp::Relu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Erf:         launch_unary_16f<(int)FastUnaryOp::Erf, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Floor:       launch_unary_16f<(int)FastUnaryOp::Floor, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Ceil:        launch_unary_16f<(int)FastUnaryOp::Ceil, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Round:       launch_unary_16f<(int)FastUnaryOp::Round, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Trunc:       launch_unary_16f<(int)FastUnaryOp::Trunc, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sign:        launch_unary_16f<(int)FastUnaryOp::Sign, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Deg2Rad:     launch_unary_16f<(int)FastUnaryOp::Deg2Rad, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Rad2Deg:     launch_unary_16f<(int)FastUnaryOp::Rad2Deg, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Lgamma:      launch_unary_16f<(int)FastUnaryOp::Lgamma, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Digamma:     launch_unary_16f<(int)FastUnaryOp::Digamma, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Clamp:       launch_unary_16f<(int)FastUnaryOp::Clamp, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Hardswish:   launch_unary_16f<(int)FastUnaryOp::Hardswish, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Hardsigmoid: launch_unary_16f<(int)FastUnaryOp::Hardsigmoid, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Hardtanh:    launch_unary_16f<(int)FastUnaryOp::Hardtanh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Elu:         launch_unary_16f<(int)FastUnaryOp::Elu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Celu:        launch_unary_16f<(int)FastUnaryOp::Celu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Selu:        launch_unary_16f<(int)FastUnaryOp::Selu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Softplus:    launch_unary_16f<(int)FastUnaryOp::Softplus, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Mish:        launch_unary_16f<(int)FastUnaryOp::Mish, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Logsigmoid:  launch_unary_16f<(int)FastUnaryOp::Logsigmoid, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Gelu:        launch_unary_16f<(int)FastUnaryOp::Gelu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::GeluTanh:    launch_unary_16f<(int)FastUnaryOp::GeluTanh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Silu:        launch_unary_16f<(int)FastUnaryOp::Silu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::LeakyRelu:   launch_unary_16f<(int)FastUnaryOp::LeakyRelu, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Asin:        launch_unary_16f<(int)FastUnaryOp::Asin, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Acos:        launch_unary_16f<(int)FastUnaryOp::Acos, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Atan:        launch_unary_16f<(int)FastUnaryOp::Atan, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Sinh:        launch_unary_16f<(int)FastUnaryOp::Sinh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Cosh:        launch_unary_16f<(int)FastUnaryOp::Cosh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Asinh:       launch_unary_16f<(int)FastUnaryOp::Asinh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Acosh:       launch_unary_16f<(int)FastUnaryOp::Acosh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Atanh:       launch_unary_16f<(int)FastUnaryOp::Atanh, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Erfinv:      launch_unary_16f<(int)FastUnaryOp::Erfinv, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Tanhshrink:  launch_unary_16f<(int)FastUnaryOp::Tanhshrink, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Square:      launch_unary_16f<(int)FastUnaryOp::Square, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Softsign:    launch_unary_16f<(int)FastUnaryOp::Softsign, IS_BF16>(x, y, n, p0, p1, flags); break;
        case FastUnaryOp::Trigamma:    launch_unary_16f<(int)FastUnaryOp::Trigamma, IS_BF16>(x, y, n, p0, p1, flags); break;
    }
}

// ---- FP16 / BF16 Binary (FP32 opmath, 128-bit vec8) ----
template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_fast_binary_16f_vec8(
    const uint4* __restrict__ x8, const uint4* __restrict__ y8,
    uint4* __restrict__ z8, int64_t n8
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 a = x8[i], b = y8[i], r;
        float a0, a1, b0, b1;
        unpack_pair_16f<IS_BF16>(a.x, a0, a1); unpack_pair_16f<IS_BF16>(b.x, b0, b1);
        r.x = pack_pair_16f<IS_BF16>(apply_binary_f32<OP>(a0, b0), apply_binary_f32<OP>(a1, b1));
        unpack_pair_16f<IS_BF16>(a.y, a0, a1); unpack_pair_16f<IS_BF16>(b.y, b0, b1);
        r.y = pack_pair_16f<IS_BF16>(apply_binary_f32<OP>(a0, b0), apply_binary_f32<OP>(a1, b1));
        unpack_pair_16f<IS_BF16>(a.z, a0, a1); unpack_pair_16f<IS_BF16>(b.z, b0, b1);
        r.z = pack_pair_16f<IS_BF16>(apply_binary_f32<OP>(a0, b0), apply_binary_f32<OP>(a1, b1));
        unpack_pair_16f<IS_BF16>(a.w, a0, a1); unpack_pair_16f<IS_BF16>(b.w, b0, b1);
        r.w = pack_pair_16f<IS_BF16>(apply_binary_f32<OP>(a0, b0), apply_binary_f32<OP>(a1, b1));
        z8[i] = r;
    }
}

template <int OP, bool IS_BF16>
__global__ void k_fast_binary_16f_vec2(
    const uint32_t* __restrict__ x2, const uint32_t* __restrict__ y2,
    uint32_t* __restrict__ z2, int64_t n2
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n2;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float a0, a1, b0, b1;
        unpack_pair_16f<IS_BF16>(x2[i], a0, a1);
        unpack_pair_16f<IS_BF16>(y2[i], b0, b1);
        z2[i] = pack_pair_16f<IS_BF16>(apply_binary_f32<OP>(a0, b0), apply_binary_f32<OP>(a1, b1));
    }
}

template <int OP, bool IS_BF16>
__global__ void k_fast_binary_16f_scalar(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ y,
    uint16_t* __restrict__ z, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float a = IS_BF16 ? bf16_bits_to_f32(x[i]) : fp16_bits_to_f32(x[i]);
        float b = IS_BF16 ? bf16_bits_to_f32(y[i]) : fp16_bits_to_f32(y[i]);
        float r = apply_binary_f32<OP>(a, b);
        z[i] = IS_BF16 ? f32_to_bf16_bits(r) : f32_to_fp16_bits(r);
    }
}

template <int OP, bool IS_BF16>
static void launch_binary_16f(const void* x, const void* y, void* z, int64_t n) {
    if (n >= 8 && (n & 7) == 0 && is_aligned16(x) && is_aligned16(y) && is_aligned16(z)) {
        int64_t n8 = n >> 3;
        k_fast_binary_16f_vec8<OP, IS_BF16><<<grid_blocks(n8), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint4*>(x), static_cast<const uint4*>(y), static_cast<uint4*>(z), n8);
        return;
    }
    bool aligned4 = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(z)) & 3u) == 0;
    if (aligned4 && (n & 1) == 0 && n >= 2) {
        int64_t n2 = n >> 1;
        k_fast_binary_16f_vec2<OP, IS_BF16><<<grid_blocks(n2), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint32_t*>(x), static_cast<const uint32_t*>(y), static_cast<uint32_t*>(z), n2);
    } else {
        k_fast_binary_16f_scalar<OP, IS_BF16><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(y), static_cast<uint16_t*>(z), n);
    }
}

template <bool IS_BF16>
static void dispatch_binary_16f(FastBinaryOp op, const void* x, const void* y, void* z, int64_t n) {
    switch (op) {
        case FastBinaryOp::Pow:       launch_binary_16f<(int)FastBinaryOp::Pow, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Atan2:     launch_binary_16f<(int)FastBinaryOp::Atan2, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Add:       launch_binary_16f<(int)FastBinaryOp::Add, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Sub:       launch_binary_16f<(int)FastBinaryOp::Sub, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Mul:       launch_binary_16f<(int)FastBinaryOp::Mul, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Div:       launch_binary_16f<(int)FastBinaryOp::Div, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Maximum:   launch_binary_16f<(int)FastBinaryOp::Maximum, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Minimum:   launch_binary_16f<(int)FastBinaryOp::Minimum, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Hypot:     launch_binary_16f<(int)FastBinaryOp::Hypot, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::LogAddExp: launch_binary_16f<(int)FastBinaryOp::LogAddExp, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::FloorDiv:  launch_binary_16f<(int)FastBinaryOp::FloorDiv, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Fmod:      launch_binary_16f<(int)FastBinaryOp::Fmod, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::Remainder: launch_binary_16f<(int)FastBinaryOp::Remainder, IS_BF16>(x, y, z, n); break;
        case FastBinaryOp::GeluTanhBackward: launch_binary_16f<(int)FastBinaryOp::GeluTanhBackward, IS_BF16>(x, y, z, n); break;
    }
}

// ---- Bitwise & Logical (vectorized 128-bit) ----
template <int OP>
__global__ __launch_bounds__(256) void k_bitwise_i32_vec4(
    const int4* __restrict__ a4, const int4* __restrict__ b4, int4* __restrict__ o4, int64_t n4
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int4 a = a4[i];
        int4 b = (OP == 5) ? make_int4(0, 0, 0, 0) : b4[i];
        int4 r;
        if constexpr (OP == 0)      { r.x = a.x & b.x; r.y = a.y & b.y; r.z = a.z & b.z; r.w = a.w & b.w; }
        else if constexpr (OP == 1) { r.x = a.x | b.x; r.y = a.y | b.y; r.z = a.z | b.z; r.w = a.w | b.w; }
        else if constexpr (OP == 2) { r.x = a.x ^ b.x; r.y = a.y ^ b.y; r.z = a.z ^ b.z; r.w = a.w ^ b.w; }
        else if constexpr (OP == 3) { r.x = a.x << b.x; r.y = a.y << b.y; r.z = a.z << b.z; r.w = a.w << b.w; }
        else if constexpr (OP == 4) { r.x = a.x >> b.x; r.y = a.y >> b.y; r.z = a.z >> b.z; r.w = a.w >> b.w; }
        else                        { r.x = ~a.x; r.y = ~a.y; r.z = ~a.z; r.w = ~a.w; }
        o4[i] = r;
    }
}

template <int OP>
__global__ __launch_bounds__(256) void k_bitwise_i64_vec2(
    const longlong2* __restrict__ a2, const longlong2* __restrict__ b2, longlong2* __restrict__ o2, int64_t n2
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n2;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        longlong2 a = a2[i];
        longlong2 b = (OP == 5) ? make_longlong2(0, 0) : b2[i];
        longlong2 r;
        if constexpr (OP == 0)      { r.x = a.x & b.x; r.y = a.y & b.y; }
        else if constexpr (OP == 1) { r.x = a.x | b.x; r.y = a.y | b.y; }
        else if constexpr (OP == 2) { r.x = a.x ^ b.x; r.y = a.y ^ b.y; }
        else if constexpr (OP == 3) { r.x = a.x << b.x; r.y = a.y << b.y; }
        else if constexpr (OP == 4) { r.x = a.x >> b.x; r.y = a.y >> b.y; }
        else                        { r.x = ~a.x; r.y = ~a.y; }
        o2[i] = r;
    }
}

template <int OP>
__global__ __launch_bounds__(256) void k_logical_bool_vec16(
    const uint4* __restrict__ a16, const uint4* __restrict__ b16, uint4* __restrict__ o16, int64_t n16
) {
    auto norm4 = [](uint32_t v) -> uint32_t {
        uint32_t b0 = (v & 0x000000ffu) ? 0x00000001u : 0u;
        uint32_t b1 = (v & 0x0000ff00u) ? 0x00000100u : 0u;
        uint32_t b2 = (v & 0x00ff0000u) ? 0x00010000u : 0u;
        uint32_t b3 = (v & 0xff000000u) ? 0x01000000u : 0u;
        return b0 | b1 | b2 | b3;
    };
    auto apply4 = [&](uint32_t av, uint32_t bv) -> uint32_t {
        uint32_t na = norm4(av);
        if constexpr (OP == 9 || OP == 5) return na ^ 0x01010101u;
        uint32_t nb = norm4(bv);
        if constexpr (OP == 0 || OP == 6) return na & nb;
        else if constexpr (OP == 1 || OP == 7) return na | nb;
        else return na ^ nb;
    };
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n16;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 a = a16[i];
        uint4 b = (OP == 9 || OP == 5) ? make_uint4(0, 0, 0, 0) : b16[i];
        o16[i] = make_uint4(apply4(a.x, b.x), apply4(a.y, b.y), apply4(a.z, b.z), apply4(a.w, b.w));
    }
}

template <int OP, typename T>
__global__ void k_bitwise_int(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if constexpr (OP == 0)      out[i] = a[i] & b[i];
        else if constexpr (OP == 1) out[i] = a[i] | b[i];
        else if constexpr (OP == 2) out[i] = a[i] ^ b[i];
        else if constexpr (OP == 3) out[i] = a[i] << b[i];
        else if constexpr (OP == 4) out[i] = a[i] >> b[i];
        else                        out[i] = ~a[i];
    }
}

template <int OP, int DTYPE>
__global__ void k_logical_t(
    const void* __restrict__ a, const void* __restrict__ b, uint8_t* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        bool va, vb = false;
        if constexpr (DTYPE <= 2) {
            va = load_elem_f32<DTYPE>(a, i) != 0.0f;
            if constexpr (OP != 9 && OP != 5) vb = load_elem_f32<DTYPE>(b, i) != 0.0f;
        } else if constexpr (DTYPE == 3) {
            va = static_cast<const int32_t*>(a)[i] != 0;
            if constexpr (OP != 9 && OP != 5) vb = static_cast<const int32_t*>(b)[i] != 0;
        } else if constexpr (DTYPE == 4) {
            va = static_cast<const int64_t*>(a)[i] != 0;
            if constexpr (OP != 9 && OP != 5) vb = static_cast<const int64_t*>(b)[i] != 0;
        } else {
            va = static_cast<const uint8_t*>(a)[i] != 0;
            if constexpr (OP != 9 && OP != 5) vb = static_cast<const uint8_t*>(b)[i] != 0;
        }
        bool r;
        if constexpr (OP == 0 || OP == 6)      r = va && vb;
        else if constexpr (OP == 1 || OP == 7) r = va || vb;
        else if constexpr (OP == 2 || OP == 8) r = (va != vb);
        else                                   r = !va;
        out[i] = r ? 1u : 0u;
    }
}

template <int OP>
static void dispatch_logical_op(const void* a, const void* b, uint8_t* out, int64_t n, int dtype_id) {
    if (dtype_id == 5 && (n & 15) == 0 && is_aligned16(a) && is_aligned16(out)
            && ((OP == 9 || OP == 5) || is_aligned16(b))) {
        int64_t n16 = n >> 4;
        k_logical_bool_vec16<OP><<<grid_blocks(n16), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint4*>(a), static_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(out), n16);
        return;
    }
    int blocks = grid_blocks(n);
    switch (dtype_id) {
        case 0: k_logical_t<OP, 0><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, n); break;
        case 1: k_logical_t<OP, 1><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, n); break;
        case 2: k_logical_t<OP, 2><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, n); break;
        case 3: k_logical_t<OP, 3><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, n); break;
        case 4: k_logical_t<OP, 4><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, n); break;
        case 5: k_logical_t<OP, 5><<<blocks, 256, 0, fast_ops_stream()>>>(a, b, out, n); break;
        default: break;
    }
}

// ---- Predicates (isnan / isinf / isfinite, vectorized) ----
template <int OP>
__device__ __forceinline__ uint8_t eval_pred(float v) {
    if constexpr (OP == 0) return isnan(v) ? 1u : 0u;
    else if constexpr (OP == 1) return isinf(v) ? 1u : 0u;
    else return isfinite(v) ? 1u : 0u;
}

template <int OP>
__global__ __launch_bounds__(256) void k_predicate_f32_vec4(
    const float4* __restrict__ x4, uint32_t* __restrict__ o4, int64_t n4
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float4 v = x4[i];
        o4[i] = static_cast<uint32_t>(eval_pred<OP>(v.x))
              | (static_cast<uint32_t>(eval_pred<OP>(v.y)) << 8)
              | (static_cast<uint32_t>(eval_pred<OP>(v.z)) << 16)
              | (static_cast<uint32_t>(eval_pred<OP>(v.w)) << 24);
    }
}

template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_predicate_16f_vec8(
    const uint4* __restrict__ x8, uint2* __restrict__ o8, int64_t n8
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = x8[i];
        float f0, f1;
        unpack_pair_16f<IS_BF16>(v.x, f0, f1);
        uint32_t lo = static_cast<uint32_t>(eval_pred<OP>(f0))
                    | (static_cast<uint32_t>(eval_pred<OP>(f1)) << 8);
        unpack_pair_16f<IS_BF16>(v.y, f0, f1);
        lo |= (static_cast<uint32_t>(eval_pred<OP>(f0)) << 16)
            | (static_cast<uint32_t>(eval_pred<OP>(f1)) << 24);
        unpack_pair_16f<IS_BF16>(v.z, f0, f1);
        uint32_t hi = static_cast<uint32_t>(eval_pred<OP>(f0))
                    | (static_cast<uint32_t>(eval_pred<OP>(f1)) << 8);
        unpack_pair_16f<IS_BF16>(v.w, f0, f1);
        hi |= (static_cast<uint32_t>(eval_pred<OP>(f0)) << 16)
            | (static_cast<uint32_t>(eval_pred<OP>(f1)) << 24);
        o8[i] = make_uint2(lo, hi);
    }
}

template <int OP, int DTYPE>
__global__ void k_predicate_t(
    const void* __restrict__ xp, uint8_t* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = load_elem_f32<DTYPE>(xp, i);
        out[i] = eval_pred<OP>(v);
    }
}

// ---- GLU & PReLU (vectorized 128-bit) ----
__global__ __launch_bounds__(256) void k_glu_f32_vec4(
    const float* __restrict__ xp, float* __restrict__ out, int64_t outer, int64_t hi
) {
    const int64_t hi4 = hi >> 2;
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const float4* a4 = reinterpret_cast<const float4*>(xp + o * (hi << 1));
        const float4* b4 = reinterpret_cast<const float4*>(xp + o * (hi << 1) + hi);
        float4* y4 = reinterpret_cast<float4*>(out + o * hi);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < hi4;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            float4 a = a4[i], b = b4[i];
            y4[i] = make_float4(
                a.x / (1.0f + ::expf(-b.x)),
                a.y / (1.0f + ::expf(-b.y)),
                a.z / (1.0f + ::expf(-b.z)),
                a.w / (1.0f + ::expf(-b.w)));
        }
    }
}

template <bool IS_BF16>
__global__ __launch_bounds__(256) void k_glu_16f_vec8(
    const uint16_t* __restrict__ xp, uint16_t* __restrict__ out, int64_t outer, int64_t hi
) {
    const int64_t hi8 = hi >> 3;
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const uint4* a8 = reinterpret_cast<const uint4*>(xp + o * (hi << 1));
        const uint4* b8 = reinterpret_cast<const uint4*>(xp + o * (hi << 1) + hi);
        uint4* y8 = reinterpret_cast<uint4*>(out + o * hi);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < hi8;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            uint4 a = a8[i], b = b8[i];
            auto do2 = [](uint32_t ap, uint32_t bp) -> uint32_t {
                float a0, a1, b0, b1;
                unpack_pair_16f<IS_BF16>(ap, a0, a1);
                unpack_pair_16f<IS_BF16>(bp, b0, b1);
                return pack_pair_16f<IS_BF16>(a0 / (1.0f + ::expf(-b0)), a1 / (1.0f + ::expf(-b1)));
            };
            y8[i] = make_uint4(do2(a.x, b.x), do2(a.y, b.y), do2(a.z, b.z), do2(a.w, b.w));
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_glu_t(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t outer, int64_t hi
) {
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const int64_t base_a = o * (2 * hi);
        const int64_t base_y = o * hi;
        for (int64_t rem = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             rem < hi;
             rem += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            float a = load_elem_f32<DTYPE>(xp, base_a + rem);
            float b = load_elem_f32<DTYPE>(xp, base_a + hi + rem);
            store_elem_f32<DTYPE>(out, base_y + rem, a / (1.0f + ::expf(-b)));
        }
    }
}

template <int PER_CHANNEL>
__global__ __launch_bounds__(256) void k_prelu_f32_vec4(
    const float* __restrict__ xp, const float* __restrict__ wp, float* __restrict__ out,
    int64_t n4, int64_t C, int64_t inner4
) {
    const float w0 = PER_CHANNEL ? 0.0f : wp[0];
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float w = PER_CHANNEL ? wp[(i / inner4) % C] : w0;
        float4 v = x4[i];
        v.x = v.x > 0.0f ? v.x : (w * v.x);
        v.y = v.y > 0.0f ? v.y : (w * v.y);
        v.z = v.z > 0.0f ? v.z : (w * v.z);
        v.w = v.w > 0.0f ? v.w : (w * v.w);
        o4[i] = v;
    }
}

template <bool IS_BF16, int PER_CHANNEL>
__global__ __launch_bounds__(256) void k_prelu_16f_vec8(
    const uint16_t* __restrict__ xp, const uint16_t* __restrict__ wp, uint16_t* __restrict__ out,
    int64_t n8, int64_t C, int64_t inner8
) {
    const float w0 = PER_CHANNEL ? 0.0f : load_elem_f32<IS_BF16 ? 2 : 1>(wp, 0);
    const uint4* x8 = reinterpret_cast<const uint4*>(xp);
    uint4* o8 = reinterpret_cast<uint4*>(out);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float w = PER_CHANNEL ? load_elem_f32<IS_BF16 ? 2 : 1>(wp, (i / inner8) % C) : w0;
        uint4 v = x8[i];
        float a, b;
        uint4 r;
        unpack_pair_16f<IS_BF16>(v.x, a, b); r.x = pack_pair_16f<IS_BF16>(a > 0.0f ? a : w * a, b > 0.0f ? b : w * b);
        unpack_pair_16f<IS_BF16>(v.y, a, b); r.y = pack_pair_16f<IS_BF16>(a > 0.0f ? a : w * a, b > 0.0f ? b : w * b);
        unpack_pair_16f<IS_BF16>(v.z, a, b); r.z = pack_pair_16f<IS_BF16>(a > 0.0f ? a : w * a, b > 0.0f ? b : w * b);
        unpack_pair_16f<IS_BF16>(v.w, a, b); r.w = pack_pair_16f<IS_BF16>(a > 0.0f ? a : w * a, b > 0.0f ? b : w * b);
        o8[i] = r;
    }
}

template <int DTYPE, int PER_CHANNEL>
__global__ void k_prelu_t(
    const void* __restrict__ xp, const void* __restrict__ wp, void* __restrict__ out,
    int64_t n, int64_t C, int64_t inner
) {
    const float w0 = PER_CHANNEL ? 0.0f : load_elem_f32<DTYPE>(wp, 0);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = load_elem_f32<DTYPE>(xp, i);
        float w = PER_CHANNEL ? load_elem_f32<DTYPE>(wp, (i / inner) % C) : w0;
        store_elem_f32<DTYPE>(out, i, v > 0.0f ? v : (w * v));
    }
}

// ---- Vectorized SiLU / SwiGLU Backward (FP32 / FP16 / BF16, FP32 opmath) ----
// mode=1: silu dx     = dout * dsilu(x)
// mode=2: silu_mul dx = (dout * y) * dsilu(x)
// mode=3: silu_mul dy = dout * (x * sigmoid(x))
template <int MODE>
__device__ __forceinline__ float silu_grad_eval_f32(float x, float d, float y) {
    // Use non-contracting IEEE FP32 intrinsics so precompiled fast_ops
    // (built without --fmad=false) matches strict parent JIT rounding around
    // SiLU's stationary point x ~= -1.278464556.
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, ::expf(-x)));
    if constexpr (MODE == 3) {
        (void)y;
        return __fmul_rn(d, __fmul_rn(x, sig));
    } else {
        const float oms = __fsub_rn(1.0f, sig);
        const float inner = __fadd_rn(1.0f, __fmul_rn(x, oms));
        const float dsilu = (x < -88.0f) ? 0.0f : __fmul_rn(sig, inner);
        if constexpr (MODE == 2) {
            return __fmul_rn(__fmul_rn(d, y), dsilu);
        } else {
            (void)y;
            return __fmul_rn(d, dsilu);
        }
    }
}

template <int MODE, bool IS_BF16>
__global__ __launch_bounds__(256) void k_fast_silu_grad_16f_vec8(
    const uint16_t* __restrict__ xp,
    const uint16_t* __restrict__ dp,
    const uint16_t* __restrict__ yp,
    uint16_t* __restrict__ outp,
    int64_t n
) {
    const int64_t n8 = n >> 3;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* __restrict__ x8 = reinterpret_cast<const uint4*>(xp);
    const uint4* __restrict__ d8 = reinterpret_cast<const uint4*>(dp);
    uint4* __restrict__ o8 = reinterpret_cast<uint4*>(outp);
    for (int64_t i = tid; i < n8; i += stride) {
        uint4 vx = x8[i];
        uint4 vd = d8[i];
        uint4 vy{};
        if constexpr (MODE == 2) {
            vy = reinterpret_cast<const uint4*>(yp)[i];
        }
        uint4 r;
        float x0, x1, d0, d1, y0 = 0.0f, y1 = 0.0f;

        unpack_pair_16f<IS_BF16>(vx.x, x0, x1);
        unpack_pair_16f<IS_BF16>(vd.x, d0, d1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.x, y0, y1);
        r.x = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, d0, y0),
            silu_grad_eval_f32<MODE>(x1, d1, y1));

        unpack_pair_16f<IS_BF16>(vx.y, x0, x1);
        unpack_pair_16f<IS_BF16>(vd.y, d0, d1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.y, y0, y1);
        r.y = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, d0, y0),
            silu_grad_eval_f32<MODE>(x1, d1, y1));

        unpack_pair_16f<IS_BF16>(vx.z, x0, x1);
        unpack_pair_16f<IS_BF16>(vd.z, d0, d1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.z, y0, y1);
        r.z = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, d0, y0),
            silu_grad_eval_f32<MODE>(x1, d1, y1));

        unpack_pair_16f<IS_BF16>(vx.w, x0, x1);
        unpack_pair_16f<IS_BF16>(vd.w, d0, d1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.w, y0, y1);
        r.w = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, d0, y0),
            silu_grad_eval_f32<MODE>(x1, d1, y1));

        o8[i] = r;
    }
    const int64_t tail = n8 << 3;
    for (int64_t i = tail + tid; i < n; i += stride) {
        float fx = IS_BF16 ? bf16_bits_to_f32(xp[i]) : fp16_bits_to_f32(xp[i]);
        float fd = IS_BF16 ? bf16_bits_to_f32(dp[i]) : fp16_bits_to_f32(dp[i]);
        float fy = 0.0f;
        if constexpr (MODE == 2) {
            fy = IS_BF16 ? bf16_bits_to_f32(yp[i]) : fp16_bits_to_f32(yp[i]);
        } else {
            (void)yp;
        }
        float fo = silu_grad_eval_f32<MODE>(fx, fd, fy);
        outp[i] = IS_BF16 ? f32_to_bf16_bits(fo) : f32_to_fp16_bits(fo);
    }
}

template <int MODE, bool IS_BF16>
__global__ __launch_bounds__(256) void k_fast_silu_grad_16f_df32_vec8(
    const uint16_t* __restrict__ xp,
    const float* __restrict__ dp,
    const uint16_t* __restrict__ yp,
    uint16_t* __restrict__ outp,
    int64_t n
) {
    const int64_t n8 = n >> 3;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint4* __restrict__ x8 = reinterpret_cast<const uint4*>(xp);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(dp);
    uint4* __restrict__ o8 = reinterpret_cast<uint4*>(outp);
    for (int64_t i = tid; i < n8; i += stride) {
        uint4 vx = x8[i];
        float4 vd0 = d4[i * 2];
        float4 vd1 = d4[i * 2 + 1];
        uint4 vy{};
        if constexpr (MODE == 2) {
            vy = reinterpret_cast<const uint4*>(yp)[i];
        }
        uint4 r;
        float x0, x1, y0 = 0.0f, y1 = 0.0f;

        unpack_pair_16f<IS_BF16>(vx.x, x0, x1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.x, y0, y1);
        r.x = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, vd0.x, y0),
            silu_grad_eval_f32<MODE>(x1, vd0.y, y1));

        unpack_pair_16f<IS_BF16>(vx.y, x0, x1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.y, y0, y1);
        r.y = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, vd0.z, y0),
            silu_grad_eval_f32<MODE>(x1, vd0.w, y1));

        unpack_pair_16f<IS_BF16>(vx.z, x0, x1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.z, y0, y1);
        r.z = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, vd1.x, y0),
            silu_grad_eval_f32<MODE>(x1, vd1.y, y1));

        unpack_pair_16f<IS_BF16>(vx.w, x0, x1);
        if constexpr (MODE == 2) unpack_pair_16f<IS_BF16>(vy.w, y0, y1);
        r.w = pack_pair_16f<IS_BF16>(
            silu_grad_eval_f32<MODE>(x0, vd1.z, y0),
            silu_grad_eval_f32<MODE>(x1, vd1.w, y1));

        o8[i] = r;
    }
    const int64_t tail = n8 << 3;
    for (int64_t i = tail + tid; i < n; i += stride) {
        float fx = IS_BF16 ? bf16_bits_to_f32(xp[i]) : fp16_bits_to_f32(xp[i]);
        float fd = dp[i];
        float fy = 0.0f;
        if constexpr (MODE == 2) {
            fy = IS_BF16 ? bf16_bits_to_f32(yp[i]) : fp16_bits_to_f32(yp[i]);
        } else {
            (void)yp;
        }
        float fo = silu_grad_eval_f32<MODE>(fx, fd, fy);
        outp[i] = IS_BF16 ? f32_to_bf16_bits(fo) : f32_to_fp16_bits(fo);
    }
}

template <int MODE>
__global__ __launch_bounds__(256, 4) void k_fast_silu_grad_f32_vec4(
    const float* __restrict__ xp,
    const float* __restrict__ dp,
    const float* __restrict__ yp,
    float* __restrict__ outp,
    int64_t n
) {
    const int64_t n4 = n >> 2;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(xp);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(dp);
    float4* __restrict__ o4 = reinterpret_cast<float4*>(outp);
    for (int64_t i = tid; i < n4; i += stride) {
        const float4 vx = x4[i];
        const float4 vd = d4[i];
        if constexpr (MODE == 2) {
            const float4 vy = reinterpret_cast<const float4*>(yp)[i];
            o4[i] = make_float4(
                silu_grad_eval_f32<2>(vx.x, vd.x, vy.x),
                silu_grad_eval_f32<2>(vx.y, vd.y, vy.y),
                silu_grad_eval_f32<2>(vx.z, vd.z, vy.z),
                silu_grad_eval_f32<2>(vx.w, vd.w, vy.w));
        } else {
            o4[i] = make_float4(
                silu_grad_eval_f32<MODE>(vx.x, vd.x, 0.0f),
                silu_grad_eval_f32<MODE>(vx.y, vd.y, 0.0f),
                silu_grad_eval_f32<MODE>(vx.z, vd.z, 0.0f),
                silu_grad_eval_f32<MODE>(vx.w, vd.w, 0.0f));
        }
    }
    const int64_t tail = n4 << 2;
    for (int64_t i = tail + tid; i < n; i += stride) {
        float fy = 0.0f;
        if constexpr (MODE == 2) {
            fy = yp[i];
        } else {
            (void)yp;
        }
        outp[i] = silu_grad_eval_f32<MODE>(xp[i], dp[i], fy);
    }
}

template <int MODE, int DTYPE, int DDTYPE>
__global__ __launch_bounds__(256) void k_fast_silu_grad_scalar(
    const void* __restrict__ xp,
    const void* __restrict__ dp,
    const void* __restrict__ yp,
    void* __restrict__ outp,
    int64_t n
) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        float fx = load_elem_f32<DTYPE>(xp, i);
        float fd = load_elem_f32<DDTYPE>(dp, i);
        float fy = 0.0f;
        if constexpr (MODE == 2) {
            fy = load_elem_f32<DTYPE>(yp, i);
        } else {
            (void)yp;
        }
        store_elem_f32<DTYPE>(outp, i, silu_grad_eval_f32<MODE>(fx, fd, fy));
    }
}

template <int MODE>
static void dispatch_fast_silu_grad_mode(
    const void* x, const void* dout, const void* y, void* out,
    int64_t n, int dtype_id, int dout_dtype_id
) {
    const cudaStream_t stream = fast_ops_stream();
    const bool aligned = is_aligned16(x) && is_aligned16(dout) && is_aligned16(out)
        && (MODE != 2 || is_aligned16(y));
    if (dtype_id == 0) {
        if (aligned) {
            int blocks = grid_blocks(std::max<int64_t>(1, (n + 3) >> 2));
            k_fast_silu_grad_f32_vec4<MODE><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(x), static_cast<const float*>(dout),
                static_cast<const float*>(y), static_cast<float*>(out), n);
        } else {
            k_fast_silu_grad_scalar<MODE, 0, 0><<<grid_blocks(n), 256, 0, stream>>>(
                x, dout, y, out, n);
        }
    } else if (dtype_id == 1) {
        if (dout_dtype_id == 1) {
            if (aligned) {
                int blocks = grid_blocks(std::max<int64_t>(1, (n + 7) >> 3));
                k_fast_silu_grad_16f_vec8<MODE, false><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(dout),
                    static_cast<const uint16_t*>(y), static_cast<uint16_t*>(out), n);
            } else {
                k_fast_silu_grad_scalar<MODE, 1, 1><<<grid_blocks(n), 256, 0, stream>>>(
                    x, dout, y, out, n);
            }
        } else {
            if (aligned) {
                int blocks = grid_blocks(std::max<int64_t>(1, (n + 7) >> 3));
                k_fast_silu_grad_16f_df32_vec8<MODE, false><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x), static_cast<const float*>(dout),
                    static_cast<const uint16_t*>(y), static_cast<uint16_t*>(out), n);
            } else {
                k_fast_silu_grad_scalar<MODE, 1, 0><<<grid_blocks(n), 256, 0, stream>>>(
                    x, dout, y, out, n);
            }
        }
    } else if (dtype_id == 2) {
        if (dout_dtype_id == 2) {
            if (aligned) {
                int blocks = grid_blocks(std::max<int64_t>(1, (n + 7) >> 3));
                k_fast_silu_grad_16f_vec8<MODE, true><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(dout),
                    static_cast<const uint16_t*>(y), static_cast<uint16_t*>(out), n);
            } else {
                k_fast_silu_grad_scalar<MODE, 2, 2><<<grid_blocks(n), 256, 0, stream>>>(
                    x, dout, y, out, n);
            }
        } else {
            if (aligned) {
                int blocks = grid_blocks(std::max<int64_t>(1, (n + 7) >> 3));
                k_fast_silu_grad_16f_df32_vec8<MODE, true><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x), static_cast<const float*>(dout),
                    static_cast<const uint16_t*>(y), static_cast<uint16_t*>(out), n);
            } else {
                k_fast_silu_grad_scalar<MODE, 2, 0><<<grid_blocks(n), 256, 0, stream>>>(
                    x, dout, y, out, n);
            }
        }
    }
}

} // namespace

void cuda_fast_unary_16f(
    FastUnaryOp op, const void* x, void* y, int64_t n,
    float p0, float p1, int flags, int is_bf16
) {
    if (n <= 0) return;
    if (is_bf16) dispatch_unary_16f<true>(op, x, y, n, p0, p1, flags);
    else         dispatch_unary_16f<false>(op, x, y, n, p0, p1, flags);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_binary_16f(
    FastBinaryOp op, const void* x, const void* y, void* z, int64_t n, int is_bf16
) {
    if (n <= 0) return;
    if (is_bf16) dispatch_binary_16f<true>(op, x, y, z, n);
    else         dispatch_binary_16f<false>(op, x, y, z, n);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_bitwise(
    const void* a, const void* b, void* out, int64_t n, int op, int dtype_id
) {
    if (n <= 0) return;
    if (op >= 6 || dtype_id == 5) {
        uint8_t* uo = static_cast<uint8_t*>(out);
        switch (op) {
            case 0: dispatch_logical_op<0>(a, b, uo, n, dtype_id); break;
            case 1: dispatch_logical_op<1>(a, b, uo, n, dtype_id); break;
            case 2: dispatch_logical_op<2>(a, b, uo, n, dtype_id); break;
            case 5: dispatch_logical_op<5>(a, b, uo, n, dtype_id); break;
            case 6: dispatch_logical_op<6>(a, b, uo, n, dtype_id); break;
            case 7: dispatch_logical_op<7>(a, b, uo, n, dtype_id); break;
            case 8: dispatch_logical_op<8>(a, b, uo, n, dtype_id); break;
            case 9: dispatch_logical_op<9>(a, b, uo, n, dtype_id); break;
            default: break;
        }
    } else if (dtype_id == 3) {
        if ((n & 3) == 0 && is_aligned16(a) && is_aligned16(out) && (op == 5 || is_aligned16(b))) {
            int64_t n4 = n >> 2;
            int bl = grid_blocks(n4);
            const int4* a4 = static_cast<const int4*>(a);
            const int4* b4 = static_cast<const int4*>(b);
            int4* o4 = static_cast<int4*>(out);
            switch (op) {
                case 0: k_bitwise_i32_vec4<0><<<bl, 256, 0, fast_ops_stream()>>>(a4, b4, o4, n4); break;
                case 1: k_bitwise_i32_vec4<1><<<bl, 256, 0, fast_ops_stream()>>>(a4, b4, o4, n4); break;
                case 2: k_bitwise_i32_vec4<2><<<bl, 256, 0, fast_ops_stream()>>>(a4, b4, o4, n4); break;
                case 3: k_bitwise_i32_vec4<3><<<bl, 256, 0, fast_ops_stream()>>>(a4, b4, o4, n4); break;
                case 4: k_bitwise_i32_vec4<4><<<bl, 256, 0, fast_ops_stream()>>>(a4, b4, o4, n4); break;
                case 5: k_bitwise_i32_vec4<5><<<bl, 256, 0, fast_ops_stream()>>>(a4, b4, o4, n4); break;
                default: break;
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
        int blocks = grid_blocks(n);
        const int32_t* ia = static_cast<const int32_t*>(a);
        const int32_t* ib = static_cast<const int32_t*>(b);
        int32_t* io = static_cast<int32_t*>(out);
        switch (op) {
            case 0: k_bitwise_int<0, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 1: k_bitwise_int<1, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 2: k_bitwise_int<2, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 3: k_bitwise_int<3, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 4: k_bitwise_int<4, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 5: k_bitwise_int<5, int32_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            default: break;
        }
    } else if (dtype_id == 4) {
        if ((n & 1) == 0 && is_aligned16(a) && is_aligned16(out) && (op == 5 || is_aligned16(b))) {
            int64_t n2 = n >> 1;
            int bl = grid_blocks(n2);
            const longlong2* a2 = static_cast<const longlong2*>(a);
            const longlong2* b2 = static_cast<const longlong2*>(b);
            longlong2* o2 = static_cast<longlong2*>(out);
            switch (op) {
                case 0: k_bitwise_i64_vec2<0><<<bl, 256, 0, fast_ops_stream()>>>(a2, b2, o2, n2); break;
                case 1: k_bitwise_i64_vec2<1><<<bl, 256, 0, fast_ops_stream()>>>(a2, b2, o2, n2); break;
                case 2: k_bitwise_i64_vec2<2><<<bl, 256, 0, fast_ops_stream()>>>(a2, b2, o2, n2); break;
                case 3: k_bitwise_i64_vec2<3><<<bl, 256, 0, fast_ops_stream()>>>(a2, b2, o2, n2); break;
                case 4: k_bitwise_i64_vec2<4><<<bl, 256, 0, fast_ops_stream()>>>(a2, b2, o2, n2); break;
                case 5: k_bitwise_i64_vec2<5><<<bl, 256, 0, fast_ops_stream()>>>(a2, b2, o2, n2); break;
                default: break;
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
        int blocks = grid_blocks(n);
        const int64_t* ia = static_cast<const int64_t*>(a);
        const int64_t* ib = static_cast<const int64_t*>(b);
        int64_t* io = static_cast<int64_t*>(out);
        switch (op) {
            case 0: k_bitwise_int<0, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 1: k_bitwise_int<1, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 2: k_bitwise_int<2, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 3: k_bitwise_int<3, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 4: k_bitwise_int<4, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            case 5: k_bitwise_int<5, int64_t><<<blocks, 256, 0, fast_ops_stream()>>>(ia, ib, io, n); break;
            default: break;
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_predicate(
    const void* x, uint8_t* out, int64_t n, int op, int dtype_id
) {
    if (n <= 0) return;
    if (dtype_id == 0 && (n & 3) == 0 && is_aligned16(x) && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0)) {
        int64_t n4 = n >> 2;
        int bl = grid_blocks(n4);
        if (op == 0)      k_predicate_f32_vec4<0><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const float4*>(x), reinterpret_cast<uint32_t*>(out), n4);
        else if (op == 1) k_predicate_f32_vec4<1><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const float4*>(x), reinterpret_cast<uint32_t*>(out), n4);
        else              k_predicate_f32_vec4<2><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const float4*>(x), reinterpret_cast<uint32_t*>(out), n4);
        checkCudaErrors(cudaGetLastError());
        return;
    }
    if ((dtype_id == 1 || dtype_id == 2) && (n & 7) == 0 && is_aligned16(x) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0)) {
        int64_t n8 = n >> 3;
        int bl = grid_blocks(n8);
        if (dtype_id == 1) {
            if (op == 0)      k_predicate_16f_vec8<0, false><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const uint4*>(x), reinterpret_cast<uint2*>(out), n8);
            else if (op == 1) k_predicate_16f_vec8<1, false><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const uint4*>(x), reinterpret_cast<uint2*>(out), n8);
            else              k_predicate_16f_vec8<2, false><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const uint4*>(x), reinterpret_cast<uint2*>(out), n8);
        } else {
            if (op == 0)      k_predicate_16f_vec8<0, true><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const uint4*>(x), reinterpret_cast<uint2*>(out), n8);
            else if (op == 1) k_predicate_16f_vec8<1, true><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const uint4*>(x), reinterpret_cast<uint2*>(out), n8);
            else              k_predicate_16f_vec8<2, true><<<bl, 256, 0, fast_ops_stream()>>>(static_cast<const uint4*>(x), reinterpret_cast<uint2*>(out), n8);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int blocks = grid_blocks(n);
    if (dtype_id == 0) {
        if (op == 0)      k_predicate_t<0, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
        else if (op == 1) k_predicate_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
        else              k_predicate_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
    } else if (dtype_id == 1) {
        if (op == 0)      k_predicate_t<0, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
        else if (op == 1) k_predicate_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
        else              k_predicate_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
    } else if (dtype_id == 2) {
        if (op == 0)      k_predicate_t<0, 2><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
        else if (op == 1) k_predicate_t<1, 2><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
        else              k_predicate_t<2, 2><<<blocks, 256, 0, fast_ops_stream()>>>(x, out, n);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_glu(
    const void* x, void* out, int64_t outer, int64_t half, int64_t inner, int dtype_id
) {
    int64_t hi = half * inner;
    if (outer <= 0 || hi <= 0) return;
    unsigned gy = static_cast<unsigned>(std::min<int64_t>(outer, 65535));
    if (dtype_id == 0 && (hi & 3) == 0 && is_aligned16(x) && is_aligned16(out)) {
        unsigned gx = static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(((hi >> 2) + 255) / 256, 1), 65535));
        k_glu_f32_vec4<<<dim3(gx, gy), 256, 0, fast_ops_stream()>>>(
            static_cast<const float*>(x), static_cast<float*>(out), outer, hi);
    } else if ((dtype_id == 1 || dtype_id == 2) && (hi & 7) == 0 && is_aligned16(x) && is_aligned16(out)) {
        unsigned gx = static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(((hi >> 3) + 255) / 256, 1), 65535));
        if (dtype_id == 2)
            k_glu_16f_vec8<true><<<dim3(gx, gy), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), outer, hi);
        else
            k_glu_16f_vec8<false><<<dim3(gx, gy), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(out), outer, hi);
    } else {
        unsigned gx = static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>((hi + 255) / 256, 1), 65535));
        if (dtype_id == 0)      k_glu_t<0><<<dim3(gx, gy), 256, 0, fast_ops_stream()>>>(x, out, outer, hi);
        else if (dtype_id == 1) k_glu_t<1><<<dim3(gx, gy), 256, 0, fast_ops_stream()>>>(x, out, outer, hi);
        else if (dtype_id == 2) k_glu_t<2><<<dim3(gx, gy), 256, 0, fast_ops_stream()>>>(x, out, outer, hi);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_prelu(
    const void* x, const void* w, void* out,
    int64_t n, int64_t C, int64_t inner, int per_channel, int dtype_id
) {
    if (n <= 0) return;
    if (dtype_id == 0 && (n & 3) == 0 && (!per_channel || (inner & 3) == 0)
            && is_aligned16(x) && is_aligned16(out)) {
        int64_t n4 = n >> 2;
        int blocks = grid_blocks(n4);
        if (per_channel)
            k_prelu_f32_vec4<1><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const float*>(x), static_cast<const float*>(w), static_cast<float*>(out), n4, C, inner >> 2);
        else
            k_prelu_f32_vec4<0><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const float*>(x), static_cast<const float*>(w), static_cast<float*>(out), n4, C, 1);
        checkCudaErrors(cudaGetLastError());
        return;
    }
    if ((dtype_id == 1 || dtype_id == 2) && (n & 7) == 0 && (!per_channel || (inner & 7) == 0)
            && is_aligned16(x) && is_aligned16(out)) {
        int64_t n8 = n >> 3;
        int blocks = grid_blocks(n8);
        if (dtype_id == 2) {
            if (per_channel)
                k_prelu_16f_vec8<true, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w), static_cast<uint16_t*>(out), n8, C, inner >> 3);
            else
                k_prelu_16f_vec8<true, 0><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w), static_cast<uint16_t*>(out), n8, C, 1);
        } else {
            if (per_channel)
                k_prelu_16f_vec8<false, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w), static_cast<uint16_t*>(out), n8, C, inner >> 3);
            else
                k_prelu_16f_vec8<false, 0><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(x), static_cast<const uint16_t*>(w), static_cast<uint16_t*>(out), n8, C, 1);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }
    int blocks = grid_blocks(n);
    if (dtype_id == 0) {
        if (per_channel) k_prelu_t<0, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, w, out, n, C, inner);
        else             k_prelu_t<0, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, w, out, n, C, inner);
    } else if (dtype_id == 1) {
        if (per_channel) k_prelu_t<1, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, w, out, n, C, inner);
        else             k_prelu_t<1, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, w, out, n, C, inner);
    } else if (dtype_id == 2) {
        if (per_channel) k_prelu_t<2, 1><<<blocks, 256, 0, fast_ops_stream()>>>(x, w, out, n, C, inner);
        else             k_prelu_t<2, 0><<<blocks, 256, 0, fast_ops_stream()>>>(x, w, out, n, C, inner);
    }
    checkCudaErrors(cudaGetLastError());
}

// ---- P1-3: Direct stream-ordered vectorized in-place scalar/tensor arithmetic ----
namespace {

template <int OP>
__device__ __forceinline__ float eval_ip_f32(float a, float b) {
    if constexpr (OP == 0) return a + b;
    else if constexpr (OP == 1) return a - b;
    else if constexpr (OP == 2) return a * b;
    else return a / b;
}

template <int OP, typename IntT>
__device__ __forceinline__ IntT eval_ip_int(IntT a, IntT b) {
    if constexpr (OP == 0) return a + b;
    else if constexpr (OP == 1) return a - b;
    else return a * b;
}

template <int OP>
__global__ __launch_bounds__(256) void k_ip_scalar_f32_vec4(float* __restrict__ p, float s, int64_t n) {
    int64_t n4 = n >> 2;
    float4* p4 = reinterpret_cast<float4*>(p);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float4 v = p4[i];
        v.x = eval_ip_f32<OP>(v.x, s);
        v.y = eval_ip_f32<OP>(v.y, s);
        v.z = eval_ip_f32<OP>(v.z, s);
        v.w = eval_ip_f32<OP>(v.w, s);
        p4[i] = v;
    }
    int64_t tail = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail < n) p[tail] = eval_ip_f32<OP>(p[tail], s);
}

template <int OP, bool IS_BF16>
__global__ __launch_bounds__(256) void k_ip_scalar_16f_vec8(uint16_t* __restrict__ p, float s, int64_t n) {
    int64_t n8 = n >> 3;
    uint4* p8 = reinterpret_cast<uint4*>(p);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = p8[i];
        float a, b;
        unpack_pair_16f<IS_BF16>(v.x, a, b); v.x = pack_pair_16f<IS_BF16>(eval_ip_f32<OP>(a, s), eval_ip_f32<OP>(b, s));
        unpack_pair_16f<IS_BF16>(v.y, a, b); v.y = pack_pair_16f<IS_BF16>(eval_ip_f32<OP>(a, s), eval_ip_f32<OP>(b, s));
        unpack_pair_16f<IS_BF16>(v.z, a, b); v.z = pack_pair_16f<IS_BF16>(eval_ip_f32<OP>(a, s), eval_ip_f32<OP>(b, s));
        unpack_pair_16f<IS_BF16>(v.w, a, b); v.w = pack_pair_16f<IS_BF16>(eval_ip_f32<OP>(a, s), eval_ip_f32<OP>(b, s));
        p8[i] = v;
    }
    int64_t tail = (n8 << 3) + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail < n) {
        float v = IS_BF16 ? bf16_bits_to_f32(p[tail]) : fp16_bits_to_f32(p[tail]);
        float r = eval_ip_f32<OP>(v, s);
        p[tail] = IS_BF16 ? f32_to_bf16_bits(r) : f32_to_fp16_bits(r);
    }
}

template <int OP, int DTYPE>
__global__ __launch_bounds__(256) void k_ip_scalar_fp(void* __restrict__ p, float s, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        store_elem_f32<DTYPE>(p, i, eval_ip_f32<OP>(load_elem_f32<DTYPE>(p, i), s));
    }
}

template <int OP, typename IntT>
__global__ __launch_bounds__(256) void k_ip_scalar_int(IntT* __restrict__ p, IntT s, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        p[i] = eval_ip_int<OP>(p[i], s);
    }
}

template <int OP, int HAS_ALPHA>
__device__ __forceinline__ float eval_ip_bin_f32(float a, float b, float alpha) {
    if constexpr (OP == 0) return HAS_ALPHA ? (a + b * alpha) : (a + b);
    else if constexpr (OP == 1) return HAS_ALPHA ? (a - b * alpha) : (a - b);
    else if constexpr (OP == 2) return a * b;
    else return a / b;
}

template <int OP, int HAS_ALPHA, typename IntT>
__device__ __forceinline__ IntT eval_ip_bin_int(IntT a, IntT b, IntT alpha) {
    if constexpr (OP == 0) return HAS_ALPHA ? (a + b * alpha) : (a + b);
    else if constexpr (OP == 1) return HAS_ALPHA ? (a - b * alpha) : (a - b);
    else return a * b;
}

template <int OP, int HAS_ALPHA>
__global__ __launch_bounds__(256) void k_ip_tensor_f32_vec4(
    float* dst, const float* src, float alpha, int64_t n
) {
    int64_t n4 = n >> 2;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float4 a = d4[i];
        float4 b = s4[i];
        a.x = eval_ip_bin_f32<OP, HAS_ALPHA>(a.x, b.x, alpha);
        a.y = eval_ip_bin_f32<OP, HAS_ALPHA>(a.y, b.y, alpha);
        a.z = eval_ip_bin_f32<OP, HAS_ALPHA>(a.z, b.z, alpha);
        a.w = eval_ip_bin_f32<OP, HAS_ALPHA>(a.w, b.w, alpha);
        d4[i] = a;
    }
    int64_t tail = (n4 << 2) + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail < n) dst[tail] = eval_ip_bin_f32<OP, HAS_ALPHA>(dst[tail], src[tail], alpha);
}

template <int OP, int HAS_ALPHA, bool IS_BF16>
__global__ __launch_bounds__(256) void k_ip_tensor_16f_vec8(
    uint16_t* dst, const uint16_t* src, float alpha, int64_t n
) {
    int64_t n8 = n >> 3;
    uint4* d8 = reinterpret_cast<uint4*>(dst);
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 av = d8[i];
        uint4 bv = s8[i];
        float a0, a1, b0, b1;
        unpack_pair_16f<IS_BF16>(av.x, a0, a1); unpack_pair_16f<IS_BF16>(bv.x, b0, b1);
        av.x = pack_pair_16f<IS_BF16>(eval_ip_bin_f32<OP, HAS_ALPHA>(a0, b0, alpha), eval_ip_bin_f32<OP, HAS_ALPHA>(a1, b1, alpha));
        unpack_pair_16f<IS_BF16>(av.y, a0, a1); unpack_pair_16f<IS_BF16>(bv.y, b0, b1);
        av.y = pack_pair_16f<IS_BF16>(eval_ip_bin_f32<OP, HAS_ALPHA>(a0, b0, alpha), eval_ip_bin_f32<OP, HAS_ALPHA>(a1, b1, alpha));
        unpack_pair_16f<IS_BF16>(av.z, a0, a1); unpack_pair_16f<IS_BF16>(bv.z, b0, b1);
        av.z = pack_pair_16f<IS_BF16>(eval_ip_bin_f32<OP, HAS_ALPHA>(a0, b0, alpha), eval_ip_bin_f32<OP, HAS_ALPHA>(a1, b1, alpha));
        unpack_pair_16f<IS_BF16>(av.w, a0, a1); unpack_pair_16f<IS_BF16>(bv.w, b0, b1);
        av.w = pack_pair_16f<IS_BF16>(eval_ip_bin_f32<OP, HAS_ALPHA>(a0, b0, alpha), eval_ip_bin_f32<OP, HAS_ALPHA>(a1, b1, alpha));
        d8[i] = av;
    }
    int64_t tail = (n8 << 3) + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail < n) {
        float a = IS_BF16 ? bf16_bits_to_f32(dst[tail]) : fp16_bits_to_f32(dst[tail]);
        float b = IS_BF16 ? bf16_bits_to_f32(src[tail]) : fp16_bits_to_f32(src[tail]);
        float r = eval_ip_bin_f32<OP, HAS_ALPHA>(a, b, alpha);
        dst[tail] = IS_BF16 ? f32_to_bf16_bits(r) : f32_to_fp16_bits(r);
    }
}

template <int OP, int HAS_ALPHA, int DTYPE>
__global__ __launch_bounds__(256) void k_ip_tensor_fp(
    void* dst, const void* src, float alpha, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float a = load_elem_f32<DTYPE>(dst, i);
        float b = load_elem_f32<DTYPE>(src, i);
        store_elem_f32<DTYPE>(dst, i, eval_ip_bin_f32<OP, HAS_ALPHA>(a, b, alpha));
    }
}

template <int OP, int HAS_ALPHA, typename IntT>
__global__ __launch_bounds__(256) void k_ip_tensor_int(
    IntT* dst, const IntT* src, IntT alpha, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = eval_ip_bin_int<OP, HAS_ALPHA>(dst[i], src[i], alpha);
    }
}

template <int OP>
static void dispatch_ip_scalar(void* dst, double val, int64_t val_i64, int64_t n, int dtype_id) {
    if (dtype_id == 0) {
        float s = static_cast<float>(val);
        if (is_aligned16(dst)) {
            int blocks = grid_blocks(std::max<int64_t>(1, (n + 3) >> 2));
            k_ip_scalar_f32_vec4<OP><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<float*>(dst), s, n);
        } else {
            k_ip_scalar_fp<OP, 0><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(dst, s, n);
        }
    } else if (dtype_id == 1 || dtype_id == 2) {
        float s = static_cast<float>(val);
        if (is_aligned16(dst)) {
            int blocks = grid_blocks(std::max<int64_t>(1, (n + 7) >> 3));
            if (dtype_id == 2) k_ip_scalar_16f_vec8<OP, true><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<uint16_t*>(dst), s, n);
            else               k_ip_scalar_16f_vec8<OP, false><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<uint16_t*>(dst), s, n);
        } else {
            if (dtype_id == 2) k_ip_scalar_fp<OP, 2><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(dst, s, n);
            else               k_ip_scalar_fp<OP, 1><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(dst, s, n);
        }
    } else if constexpr (OP < 3) {
        if (dtype_id == 3) {
            k_ip_scalar_int<OP, int32_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
                static_cast<int32_t*>(dst), static_cast<int32_t>(val_i64), n);
        } else if (dtype_id == 4) {
            k_ip_scalar_int<OP, int64_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
                static_cast<int64_t*>(dst), val_i64, n);
        }
    }
}

template <int OP, int HAS_ALPHA>
static void dispatch_ip_tensor_ha(void* dst, const void* src, double alpha, int64_t alpha_i64, int64_t n, int dtype_id) {
    if (dtype_id == 0) {
        float af = static_cast<float>(alpha);
        if (is_aligned16(dst) && is_aligned16(src)) {
            int blocks = grid_blocks(std::max<int64_t>(1, (n + 3) >> 2));
            k_ip_tensor_f32_vec4<OP, HAS_ALPHA><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<float*>(dst), static_cast<const float*>(src), af, n);
        } else {
            k_ip_tensor_fp<OP, HAS_ALPHA, 0><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(dst, src, af, n);
        }
    } else if (dtype_id == 1 || dtype_id == 2) {
        float af = static_cast<float>(alpha);
        if (is_aligned16(dst) && is_aligned16(src)) {
            int blocks = grid_blocks(std::max<int64_t>(1, (n + 7) >> 3));
            if (dtype_id == 2) k_ip_tensor_16f_vec8<OP, HAS_ALPHA, true><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<uint16_t*>(dst), static_cast<const uint16_t*>(src), af, n);
            else               k_ip_tensor_16f_vec8<OP, HAS_ALPHA, false><<<blocks, 256, 0, fast_ops_stream()>>>(static_cast<uint16_t*>(dst), static_cast<const uint16_t*>(src), af, n);
        } else {
            if (dtype_id == 2) k_ip_tensor_fp<OP, HAS_ALPHA, 2><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(dst, src, af, n);
            else               k_ip_tensor_fp<OP, HAS_ALPHA, 1><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(dst, src, af, n);
        }
    } else if constexpr (OP < 3) {
        if (dtype_id == 3) {
            k_ip_tensor_int<OP, HAS_ALPHA, int32_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
                static_cast<int32_t*>(dst), static_cast<const int32_t*>(src), static_cast<int32_t>(alpha_i64), n);
        } else if (dtype_id == 4) {
            k_ip_tensor_int<OP, HAS_ALPHA, int64_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
                static_cast<int64_t*>(dst), static_cast<const int64_t*>(src), alpha_i64, n);
        }
    }
}

template <int OP>
static void dispatch_ip_tensor(void* dst, const void* src, double alpha, int64_t alpha_i64, int64_t n, int dtype_id) {
    if constexpr (OP == 0 || OP == 1) {
        const bool is_one = (dtype_id >= 3) ? (alpha_i64 == 1) : (alpha == 1.0);
        if (is_one) dispatch_ip_tensor_ha<OP, 0>(dst, src, alpha, alpha_i64, n, dtype_id);
        else        dispatch_ip_tensor_ha<OP, 1>(dst, src, alpha, alpha_i64, n, dtype_id);
    } else {
        dispatch_ip_tensor_ha<OP, 0>(dst, src, 1.0, 1, n, dtype_id);
    }
}

} // namespace

void cuda_fast_inplace_scalar(
    FastInplaceOp op, void* dst, double val, int64_t val_i64, int64_t n, int dtype_id
) {
    if (n <= 0) return;
    switch (op) {
        case FastInplaceOp::Add: dispatch_ip_scalar<0>(dst, val, val_i64, n, dtype_id); break;
        case FastInplaceOp::Sub: dispatch_ip_scalar<1>(dst, val, val_i64, n, dtype_id); break;
        case FastInplaceOp::Mul: dispatch_ip_scalar<2>(dst, val, val_i64, n, dtype_id); break;
        case FastInplaceOp::Div: dispatch_ip_scalar<3>(dst, val, val_i64, n, dtype_id); break;
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_inplace_tensor(
    FastInplaceOp op, void* dst, const void* src, double alpha, int64_t alpha_i64,
    int64_t n, int dtype_id
) {
    if (n <= 0) return;
    switch (op) {
        case FastInplaceOp::Add: dispatch_ip_tensor<0>(dst, src, alpha, alpha_i64, n, dtype_id); break;
        case FastInplaceOp::Sub: dispatch_ip_tensor<1>(dst, src, alpha, alpha_i64, n, dtype_id); break;
        case FastInplaceOp::Mul: dispatch_ip_tensor<2>(dst, src, alpha, alpha_i64, n, dtype_id); break;
        case FastInplaceOp::Div: dispatch_ip_tensor<3>(dst, src, alpha, alpha_i64, n, dtype_id); break;
    }
    checkCudaErrors(cudaGetLastError());
}

EXTERN_LIB void cuda_fast_silu_grad(
    const void* x, const void* dout, const void* y, void* out,
    int64_t n, int dtype_id, int dout_dtype_id, int mode
) {
    if (n <= 0) return;
    USER_CHECK(mode >= 1 && mode <= 3) << "cuda_fast_silu_grad invalid mode: " << mode;
    USER_CHECK(dtype_id >= 0 && dtype_id <= 2) << "cuda_fast_silu_grad invalid dtype_id: " << dtype_id;
    USER_CHECK(dout_dtype_id == dtype_id || dout_dtype_id == 0)
        << "cuda_fast_silu_grad invalid dout_dtype_id: " << dout_dtype_id;
    USER_CHECK(mode != 2 || y != nullptr) << "cuda_fast_silu_grad mode 2 requires y";
    if (mode == 1) {
        dispatch_fast_silu_grad_mode<1>(x, dout, y, out, n, dtype_id, dout_dtype_id);
    } else if (mode == 2) {
        dispatch_fast_silu_grad_mode<2>(x, dout, y, out, n, dtype_id, dout_dtype_id);
    } else {
        dispatch_fast_silu_grad_mode<3>(x, dout, y, out, n, dtype_id, dout_dtype_id);
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
