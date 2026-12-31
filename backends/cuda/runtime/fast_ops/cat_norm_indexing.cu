// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled CUDA cat, normalization, SiLU/SwiGLU, gather, slice-fill, and scan kernels.
#include <type_traits>
#include "common.cuh"
#include "strided_copy.cuh"
#include <atomic>

namespace jittor {
using namespace fast_ops_detail;

namespace {
static std::atomic<uint64_t> g_test_slice_write_vec16_count{0};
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
    cat_pair<<<std::min((count + 255) / 256, 4096u), 256, 0, fast_ops_stream()>>>(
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
        layer_norm_f32<32, 1><<<rows, 32, 0, fast_ops_stream()>>>(input, weight, bias, output, width, eps);
    else if (width <= 256)
        layer_norm_f32<64, 1><<<rows, 64, 0, fast_ops_stream()>>>(input, weight, bias, output, width, eps);
    else if (width <= 512)
        layer_norm_f32<128, 1><<<rows, 128, 0, fast_ops_stream()>>>(input, weight, bias, output, width, eps);
    else if (width <= 1024)
        layer_norm_f32<256, 1><<<rows, 256, 0, fast_ops_stream()>>>(input, weight, bias, output, width, eps);
    else if (width <= 2048)
        layer_norm_f32<256, 2><<<rows, 256, 0, fast_ops_stream()>>>(input, weight, bias, output, width, eps);
    else
        layer_norm_f32<256, 4><<<rows, 256, 0, fast_ops_stream()>>>(input, weight, bias, output, width, eps);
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


namespace {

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
            k_cat2_contig<int4, 2><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
        else if (neg_a_elem_bytes == 4)
            k_cat2_contig<int4, 4><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
        else if (neg_a_elem_bytes == 8)
            k_cat2_contig<int4, 8><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
        else
            k_cat2_contig<int4, 0><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out), outer, aw, bw);
    } else if (neg_a_elem_bytes == 8 && (a_bytes & 7) == 0 && (b_bytes & 7) == 0
            && aligned(a, 7) && aligned(b, 7) && aligned(out, 7)) {
        int64_t aw = a_bytes >> 3, bw = b_bytes >> 3;
        k_cat2_contig<uint64_t, 8><<<grid_blocks(outer * (aw + bw)), 256, 0, fast_ops_stream()>>>(
            static_cast<const uint64_t*>(a), static_cast<const uint64_t*>(b),
            static_cast<uint64_t*>(out), outer, aw, bw);
    } else if (neg_a_elem_bytes != 8 && (a_bytes & 3) == 0 && (b_bytes & 3) == 0
            && aligned(a, 3) && aligned(b, 3) && aligned(out, 3)) {
        int64_t aw = a_bytes >> 2, bw = b_bytes >> 2;
        int bl = grid_blocks(outer * (aw + bw));
        if (neg_a_elem_bytes == 2)
            k_cat2_contig<uint32_t, 2><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), static_cast<uint32_t*>(out), outer, aw, bw);
        else if (neg_a_elem_bytes == 4)
            k_cat2_contig<uint32_t, 4><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), static_cast<uint32_t*>(out), outer, aw, bw);
        else
            k_cat2_contig<uint32_t, 0><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), static_cast<uint32_t*>(out), outer, aw, bw);
    } else if ((neg_a_elem_bytes == 0 || neg_a_elem_bytes == 2)
            && (a_bytes & 1) == 0 && (b_bytes & 1) == 0
            && aligned(a, 1) && aligned(b, 1) && aligned(out, 1)) {
        int64_t aw = a_bytes >> 1, bw = b_bytes >> 1;
        int bl = grid_blocks(outer * (aw + bw));
        if (neg_a_elem_bytes == 2)
            k_cat2_contig<uint16_t, 2><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out), outer, aw, bw);
        else
            k_cat2_contig<uint16_t, 0><<<bl, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), static_cast<uint16_t*>(out), outer, aw, bw);
    } else {
        k_cat2_contig<uint8_t, 0><<<grid_blocks(total_bytes), 256, 0, fast_ops_stream()>>>(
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
                k_cat2_strided4d_vec<int4, 2><<<vblocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            else if (neg_a && elem_bytes == 4)
                k_cat2_strided4d_vec<int4, 4><<<vblocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            else if (neg_a && elem_bytes == 8)
                k_cat2_strided4d_vec<int4, 8><<<vblocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const int4*>(a), static_cast<const int4*>(b), static_cast<int4*>(out),
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sa0 / vec16, sa1 / vec16, sa2 / vec16, sb0 / vec16, sb1 / vec16, sb2 / vec16);
            else
                k_cat2_strided4d_vec<int4, 0><<<vblocks, 256, 0, fast_ops_stream()>>>(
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
                k_cat2_strided4d<uint16_t, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b),
                    static_cast<uint16_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                    sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
                break;
            case 4:
                k_cat2_strided4d<uint32_t, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b),
                    static_cast<uint32_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                    sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
                break;
            case 8:
                k_cat2_strided4d<uint64_t, true><<<blocks, 256, 0, fast_ops_stream()>>>(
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
            k_cat2_strided4d<uint8_t, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b),
                static_cast<uint8_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        case 2:
            k_cat2_strided4d<uint16_t, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b),
                static_cast<uint16_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        case 4:
            k_cat2_strided4d<uint32_t, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b),
                static_cast<uint32_t*>(out), d0, d1, d2, d3, cat_dim, a_dim_size,
                sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
            break;
        case 8:
            k_cat2_strided4d<uint64_t, false><<<blocks, 256, 0, fast_ops_stream()>>>(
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
                k_cat2_const_4d<int4, true><<<vblocks, 256, 0, fast_ops_stream()>>>(
                    static_cast<const int4*>(x), static_cast<int4*>(out), fv,
                    d0, d1, d2, d3_v, cat_dim, a_sz_v,
                    sx0 / vec16, sx1 / vec16, sx2 / vec16, 1);
            } else {
                k_cat2_const_4d<int4, false><<<vblocks, 256, 0, fast_ops_stream()>>>(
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
            k_cat2_const_4d<T, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const T*>(x), static_cast<T*>(out), fv,
                d0, d1, d2, d3, cat_dim, a_dim_size, sx0, sx1, sx2, sx3);
        } else {
            k_cat2_const_4d<T, false><<<blocks, 256, 0, fast_ops_stream()>>>(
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


// ---- Fast N-way Cat (inline by-value for 1..32, device-staged single kernel for N > 32) ----
namespace {

constexpr int kFastCatNMax = 32;
constexpr int kCatNHostSlots = 8;

struct CatNArgs {
    const void* ptrs[kFastCatNMax];
    int64_t ends[kFastCatNMax];
    int64_t row_strides[kFastCatNMax];
    int64_t uniform_w;
    FastDivmod row_dm;
    FastDivmod uni_dm;
    int n;
    int use_u32;
};

struct CatNHostSlot {
    void* ptr = nullptr;
    size_t cap = 0;
    cudaEvent_t copy_done = nullptr;
    bool in_use = false;
};

struct CatNHostRing {
    CatNHostSlot slots[kCatNHostSlots];
    int cursor = 0;
    int dev_id = -1;

    // Pinned staging slots are reused across arbitrary-N cat_n launches under
    // fast_ops_detail::scratch_mutex(dev_id). Release safely on teardown when
    // the device's primary CUDA context is still live; skip if the runtime is
    // already unloading or the primary context is inactive/terminal.
    ~CatNHostRing() {
        if (dev_id >= 0 && fast_ops_detail::is_primary_ctx_confirmed_inactive_or_terminal(dev_id)) {
            return;
        }
        for (int i = 0; i < kCatNHostSlots; ++i) {
            if (slots[i].copy_done) {
                cudaError_t err = cudaEventDestroy(slots[i].copy_done);
                if (err == cudaSuccess || err == cudaErrorCudartUnloading) {
                    slots[i].copy_done = nullptr;
                } else {
                    cudaGetLastError();
                }
            }
            if (slots[i].ptr) {
                cudaError_t err = cudaFreeHost(slots[i].ptr);
                if (err == cudaSuccess || err == cudaErrorCudartUnloading) {
                    slots[i].ptr = nullptr;
                    slots[i].cap = 0;
                } else {
                    cudaGetLastError();
                }
            }
        }
    }
};

// Protected by fast_ops_detail::scratch_mutex(dev_id).
CatNHostRing g_cat_n_host_rings[16];

template <typename T>
__global__ __launch_bounds__(256) void k_cat_n_contig(
    CatNArgs args, T* __restrict__ out, int64_t outer, int64_t row_w
) {
    const int64_t total = outer * row_w;
    if (args.use_u32) {
        const uint32_t tot32 = static_cast<uint32_t>(total);
        for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < tot32;
             idx += gridDim.x * blockDim.x) {
            uint32_t col = 0u;
            uint32_t o = fast_divmod_u32(idx, args.row_dm, col);
            if (args.uniform_w > 0) {
                uint32_t off = 0u;
                uint32_t k = fast_divmod_u32(col, args.uni_dm, off);
                const T* src = static_cast<const T*>(args.ptrs[k]);
                out[idx] = __ldg(src + static_cast<int64_t>(o) * args.row_strides[k] + static_cast<int64_t>(off));
            } else {
                int lo = 0, hi = args.n - 1;
                int64_t col64 = static_cast<int64_t>(col);
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (col64 < args.ends[mid]) hi = mid;
                    else lo = mid + 1;
                }
                int64_t prev = lo > 0 ? args.ends[lo - 1] : 0;
                const T* src = static_cast<const T*>(args.ptrs[lo]);
                out[idx] = __ldg(src + static_cast<int64_t>(o) * args.row_strides[lo] + (col64 - prev));
            }
        }
        return;
    }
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

template <typename T>
__global__ void k_cat_n_contig_slice(
    CatNArgs args, T* __restrict__ out, int64_t outer,
    int64_t out_row_w, int64_t col_offset, int64_t chunk_row_w
) {
    int64_t total = outer * chunk_row_w;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / chunk_row_w;
        int64_t col = idx - o * chunk_row_w;
        int64_t dst_idx = o * out_row_w + col_offset + col;
        if (args.uniform_w > 0) {
            int k = static_cast<int>(col / args.uniform_w);
            int64_t off = col - static_cast<int64_t>(k) * args.uniform_w;
            const T* src = static_cast<const T*>(args.ptrs[k]);
            out[dst_idx] = __ldg(src + o * args.row_strides[k] + off);
        } else {
            int lo = 0, hi = args.n - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (col < args.ends[mid]) hi = mid;
                else lo = mid + 1;
            }
            int64_t prev = lo > 0 ? args.ends[lo - 1] : 0;
            const T* src = static_cast<const T*>(args.ptrs[lo]);
            out[dst_idx] = __ldg(src + o * args.row_strides[lo] + (col - prev));
        }
    }
}

template <typename T>
__global__ void k_cat_n_contig_dev(
    const void* const* __restrict__ ptrs,
    const int64_t* __restrict__ ends,
    const int64_t* __restrict__ row_strides,
    int64_t uniform_w,
    int64_t uniform_stride,
    int n,
    T* __restrict__ out,
    int64_t outer,
    int64_t row_w
) {
    int64_t total = outer * row_w;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t o = idx / row_w;
        int64_t col = idx - o * row_w;
        if (uniform_w == 1) {
            int k = static_cast<int>(col);
            int64_t rs = (uniform_stride >= 0) ? uniform_stride : __ldg(row_strides + k);
            const T* src = static_cast<const T*>(ptrs[k]);
            out[idx] = __ldg(src + o * rs);
        } else if (uniform_w > 0) {
            int k = static_cast<int>(col / uniform_w);
            int64_t off = col - static_cast<int64_t>(k) * uniform_w;
            int64_t rs = (uniform_stride >= 0) ? uniform_stride : __ldg(row_strides + k);
            const T* src = static_cast<const T*>(ptrs[k]);
            out[idx] = __ldg(src + o * rs + off);
        } else {
            int lo = 0, hi = n - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (col < __ldg(ends + mid)) hi = mid;
                else lo = mid + 1;
            }
            int64_t prev = lo > 0 ? __ldg(ends + lo - 1) : 0;
            int64_t rs = (uniform_stride >= 0) ? uniform_stride : __ldg(row_strides + lo);
            const T* src = static_cast<const T*>(ptrs[lo]);
            out[idx] = __ldg(src + o * rs + (col - prev));
        }
    }
}

static void launch_cat_n_chunked(
    const void* const* ptrs, const int64_t* dim_bytes, int n,
    void* out, int64_t outer, const int64_t* src_row_strides,
    int shift, int64_t out_row_w, cudaStream_t stream
) {
    int64_t col_offset = 0;
    for (int start = 0; start < n; start += kFastCatNMax) {
        int cnt = std::min(kFastCatNMax, n - start);
        CatNArgs args{};
        args.n = cnt;
        int64_t acc = 0;
        int64_t first_w = dim_bytes[start] >> shift;
        bool uniform = first_w > 0;
        for (int i = 0; i < cnt; ++i) {
            int idx = start + i;
            args.ptrs[i] = ptrs[idx];
            int64_t w = dim_bytes[idx] >> shift;
            int64_t rs = src_row_strides ? src_row_strides[idx] : dim_bytes[idx];
            args.row_strides[i] = rs >> shift;
            if (w != first_w) uniform = false;
            acc += w;
            args.ends[i] = acc;
        }
        if (acc <= 0) continue;
        args.uniform_w = uniform ? first_w : 0;
        int blocks = grid_blocks(outer * acc);
        if (shift == 4) {
            k_cat_n_contig_slice<int4><<<blocks, 256, 0, stream>>>(
                args, static_cast<int4*>(out), outer, out_row_w, col_offset, acc);
        } else if (shift == 2) {
            k_cat_n_contig_slice<uint32_t><<<blocks, 256, 0, stream>>>(
                args, static_cast<uint32_t*>(out), outer, out_row_w, col_offset, acc);
        } else if (shift == 1) {
            k_cat_n_contig_slice<uint16_t><<<blocks, 256, 0, stream>>>(
                args, static_cast<uint16_t*>(out), outer, out_row_w, col_offset, acc);
        } else {
            k_cat_n_contig_slice<uint8_t><<<blocks, 256, 0, stream>>>(
                args, static_cast<uint8_t*>(out), outer, out_row_w, col_offset, acc);
        }
        col_offset += acc;
    }
    checkCudaErrors(cudaGetLastError());
}

} // anonymous namespace

void cuda_fast_cat_n_contig(
    const void* const* ptrs, const int64_t* dim_bytes, int n,
    void* out, int64_t outer, const int64_t* src_row_strides
) {
    if (n <= 0 || outer <= 0) return;
    int64_t row_bytes = 0;
    bool ok16 = is_aligned16(out);
    bool ok4 = (reinterpret_cast<uintptr_t>(out) & 3u) == 0;
    bool ok2 = (reinterpret_cast<uintptr_t>(out) & 1u) == 0;
    for (int i = 0; i < n; ++i) {
        int64_t db = dim_bytes[i];
        row_bytes += db;
        if (db <= 0) continue;
        int64_t rs = src_row_strides ? src_row_strides[i] : db;
        ok16 = ok16 && ((db & 15) == 0) && ((rs & 15) == 0) && is_aligned16(ptrs[i]);
        ok4 = ok4 && ((db & 3) == 0) && ((rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(ptrs[i]) & 3u) == 0);
        ok2 = ok2 && ((db & 1) == 0) && ((rs & 1) == 0) && ((reinterpret_cast<uintptr_t>(ptrs[i]) & 1u) == 0);
    }
    if (row_bytes <= 0) return;
    int shift = ok16 ? 4 : (ok4 ? 2 : (ok2 ? 1 : 0));

    // Zero-overhead inline by-value fast path for 1..32 inputs.
    if (n <= kFastCatNMax) {
        CatNArgs args{};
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
        const int64_t total_items = outer * row_w;
        args.use_u32 = total_items <= INT32_MAX;
        if (args.use_u32) {
            args.row_dm = make_fast_divmod(static_cast<uint32_t>(row_w));
            if (uniform) args.uni_dm = make_fast_divmod(static_cast<uint32_t>(first_w));
        }
        int blocks = grid_blocks(total_items);
        cudaStream_t stream = fast_ops_stream();
        if (shift == 4) {
            k_cat_n_contig<int4><<<blocks, 256, 0, stream>>>(args, static_cast<int4*>(out), outer, row_w);
        } else if (shift == 2) {
            k_cat_n_contig<uint32_t><<<blocks, 256, 0, stream>>>(args, static_cast<uint32_t*>(out), outer, row_w);
        } else if (shift == 1) {
            k_cat_n_contig<uint16_t><<<blocks, 256, 0, stream>>>(args, static_cast<uint16_t*>(out), outer, row_w);
        } else {
            k_cat_n_contig<uint8_t><<<blocks, 256, 0, stream>>>(args, static_cast<uint8_t*>(out), outer, row_w);
        }
        checkCudaErrors(cudaGetLastError());
        return;
    }

    int64_t row_w = row_bytes >> shift;
    int dev_id = -1;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        cudaGetLastError();
        dev_id = -1;
    }
    cudaStream_t stream = (dev_id >= 0) ? fast_ops_stream(dev_id) : fast_ops_stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    const bool is_capturing = (cap_err != cudaSuccess) || (cap_status != cudaStreamCaptureStatusNone);
    if (cap_err != cudaSuccess) cudaGetLastError();

    // During CUDA Graph capture (or if device id is out of scratch range),
    // embed pointers by value in chunked 32-input launches so graph replay
    // never aliases shared host/device staging memory or calls cudaMalloc.
    if (is_capturing || dev_id < 0 || dev_id >= 16) {
        launch_cat_n_chunked(ptrs, dim_bytes, n, out, outer, src_row_strides, shift, row_w, stream);
        return;
    }

    int64_t first_w = dim_bytes[0] >> shift;
    bool uniform = first_w > 0;
    int64_t uniform_stride = -2;
    for (int i = 0; i < n; ++i) {
        int64_t w = dim_bytes[i] >> shift;
        if (w != first_w) uniform = false;
        if (w > 0) {
            int64_t rs = (src_row_strides ? src_row_strides[i] : dim_bytes[i]) >> shift;
            if (uniform_stride == -2) uniform_stride = rs;
            else if (uniform_stride != rs) uniform_stride = -1;
        }
    }
    if (uniform_stride == -2) uniform_stride = 0;
    int64_t uniform_w = uniform ? first_w : 0;

    const size_t ptrs_bytes = align256(static_cast<size_t>(n) * sizeof(const void*));
    const size_t ends_bytes = uniform ? 0 : align256(static_cast<size_t>(n) * sizeof(int64_t));
    const size_t strides_bytes = (uniform_stride >= 0) ? 0 : align256(static_cast<size_t>(n) * sizeof(int64_t));
    const size_t total_stage_bytes = ptrs_bytes + ends_bytes + strides_bytes;

    bool launched = false;
    {
        std::lock_guard<std::mutex> lk(fast_ops_detail::scratch_mutex(dev_id));
        fast_ops_detail::ScratchStreamGuard sync_guard(dev_id, stream);
        auto& sc = fast_ops_detail::device_scratch(dev_id);
        uint8_t* d_base = static_cast<uint8_t*>(sc.ensure_buf(total_stage_bytes));
        auto& ring = g_cat_n_host_rings[dev_id];
        if (ring.dev_id < 0) ring.dev_id = dev_id;
        auto& slot = ring.slots[ring.cursor];
        if (slot.in_use) {
            if (slot.copy_done) {
                if (cudaEventSynchronize(slot.copy_done) != cudaSuccess) {
                    cudaGetLastError();
                    checkCudaErrors(cudaDeviceSynchronize());
                }
            } else {
                checkCudaErrors(cudaDeviceSynchronize());
            }
            slot.in_use = false;
        }
        if (d_base && slot.cap < total_stage_bytes) {
            if (slot.ptr) {
                cudaError_t free_err = cudaFreeHost(slot.ptr);
                if (free_err == cudaSuccess || free_err == cudaErrorCudartUnloading) {
                    slot.ptr = nullptr;
                    slot.cap = 0;
                } else {
                    cudaGetLastError();
                }
            }
            if (!slot.ptr) {
                size_t alloc_sz = std::max<size_t>(total_stage_bytes, 16 * 1024);
                if (cudaHostAlloc(&slot.ptr, alloc_sz, cudaHostAllocDefault) == cudaSuccess) {
                    slot.cap = alloc_sz;
                } else {
                    cudaGetLastError();
                }
            }
        }
        if (d_base && slot.ptr && slot.cap >= total_stage_bytes) {
            ring.cursor = (ring.cursor + 1) % kCatNHostSlots;
            uint8_t* h_base = static_cast<uint8_t*>(slot.ptr);
            const void** h_ptrs = reinterpret_cast<const void**>(h_base);
            std::memcpy(h_ptrs, ptrs, static_cast<size_t>(n) * sizeof(const void*));
            size_t off = ptrs_bytes;
            const int64_t* d_ends = nullptr;
            if (!uniform) {
                int64_t* h_ends = reinterpret_cast<int64_t*>(h_base + off);
                int64_t acc = 0;
                for (int i = 0; i < n; ++i) {
                    acc += (dim_bytes[i] >> shift);
                    h_ends[i] = acc;
                }
                d_ends = reinterpret_cast<const int64_t*>(d_base + off);
                off += ends_bytes;
            }
            const int64_t* d_strides = nullptr;
            if (uniform_stride < 0) {
                int64_t* h_strides = reinterpret_cast<int64_t*>(h_base + off);
                for (int i = 0; i < n; ++i) {
                    int64_t rs = src_row_strides ? src_row_strides[i] : dim_bytes[i];
                    h_strides[i] = rs >> shift;
                }
                d_strides = reinterpret_cast<const int64_t*>(d_base + off);
            }
            checkCudaErrors(cudaMemcpyAsync(
                d_base, h_base, total_stage_bytes, cudaMemcpyHostToDevice, stream));
            if (!slot.copy_done) {
                if (cudaEventCreateWithFlags(&slot.copy_done, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    slot.copy_done = nullptr;
                }
            }
            if (slot.copy_done && cudaEventRecord(slot.copy_done, stream) == cudaSuccess) {
                slot.in_use = true;
            } else {
                cudaGetLastError();
                checkCudaErrors(cudaStreamSynchronize(stream));
                slot.in_use = false;
            }
            const void* const* d_ptrs = reinterpret_cast<const void* const*>(d_base);
            int blocks = grid_blocks(outer * row_w);
            if (shift == 4) {
                k_cat_n_contig_dev<int4><<<blocks, 256, 0, stream>>>(
                    d_ptrs, d_ends, d_strides, uniform_w, uniform_stride, n,
                    static_cast<int4*>(out), outer, row_w);
            } else if (shift == 2) {
                k_cat_n_contig_dev<uint32_t><<<blocks, 256, 0, stream>>>(
                    d_ptrs, d_ends, d_strides, uniform_w, uniform_stride, n,
                    static_cast<uint32_t*>(out), outer, row_w);
            } else if (shift == 1) {
                k_cat_n_contig_dev<uint16_t><<<blocks, 256, 0, stream>>>(
                    d_ptrs, d_ends, d_strides, uniform_w, uniform_stride, n,
                    static_cast<uint16_t*>(out), outer, row_w);
            } else {
                k_cat_n_contig_dev<uint8_t><<<blocks, 256, 0, stream>>>(
                    d_ptrs, d_ends, d_strides, uniform_w, uniform_stride, n,
                    static_cast<uint8_t*>(out), outer, row_w);
            }
            checkCudaErrors(cudaGetLastError());
            launched = true;
        }
    }
    if (!launched) {
        launch_cat_n_chunked(ptrs, dim_bytes, n, out, outer, src_row_strides, shift, row_w, stream);
    }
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
        k_gather_rows_1t<IdxT, int4, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const int4*>(src), idx, static_cast<int4*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 8 && a8) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint64_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint64_t*>(src), idx, static_cast<uint64_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 4 && a4) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint32_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint32_t*>(src), idx, static_cast<uint32_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 12 && a4) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint32_t, 3><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint32_t*>(src), idx, static_cast<uint32_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 2 && a2) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint16_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint16_t*>(src), idx, static_cast<uint16_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }
    if (row_bytes == 1) {
        int blocks = grid_blocks(num_idx);
        k_gather_rows_1t<IdxT, uint8_t, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint8_t*>(src), idx, static_cast<uint8_t*>(dst),
            num_in_rows, num_idx, fault);
        return;
    }

    auto launch_sw = [&](auto tag, int64_t words) {
        using W = decltype(tag);
        if (words >= 16) {
            int blocks = grid_blocks(num_idx * 32);
            k_gather_rows_subwarp<IdxT, W, 32><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        } else if (words >= 8) {
            int blocks = grid_blocks(num_idx * 16);
            k_gather_rows_subwarp<IdxT, W, 16><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        } else if (words >= 4) {
            int blocks = grid_blocks(num_idx * 8);
            k_gather_rows_subwarp<IdxT, W, 8><<<blocks, 256, 0, fast_ops_stream()>>>(
                static_cast<const W*>(src), idx, static_cast<W*>(dst),
                num_in_rows, num_idx, words, fault);
        } else {
            int blocks = grid_blocks(num_idx * 4);
            k_gather_rows_subwarp<IdxT, W, 4><<<blocks, 256, 0, fast_ops_stream()>>>(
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

static inline bool norm_outer_strides_aligned(
    const FastStridedLayout& layout, int64_t align_elems
) {
    for (int i = 0; i < layout.ndim; ++i) {
        if ((layout.stride[i] & (align_elems - 1)) != 0) return false;
    }
    return true;
}

template <int GROUP>
__device__ __forceinline__ float subwarp_allsum_f32(float v) {
    #pragma unroll
    for (int o = GROUP >> 1; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

template <int GROUP>
__device__ __forceinline__ double subwarp_allsum_f64(double v) {
    #pragma unroll
    for (int o = GROUP >> 1; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

// Dense launches need neither a stride descriptor nor a per-row divmod.
struct DenseNormRows {};

// Preserve the original reduction tree, including the nonfinite retry.
// Round the add at exactly the storage boundary of the elided BinaryOp.
struct ResidualNormRows : DenseNormRows {
    const void* residual;
    explicit ResidualNormRows(const void* p) : residual(p) {}
};

template <int DTYPE, class Pack, class Layout>
__device__ __forceinline__ Pack layer_norm_load(const Pack* x, int64_t i, Layout layout) {
    Pack a = x[i];
    if constexpr (std::is_same<Layout, ResidualNormRows>::value) {
        Pack b = static_cast<const Pack*>(layout.residual)[i];
        if constexpr (DTYPE == 0) {
            return make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w);
        } else {
            uint16_t av[8], bv[8];
            memcpy(av, &a, 16);
            memcpy(bv, &b, 16);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float sum = load_elem_f32<DTYPE>(av, k) + load_elem_f32<DTYPE>(bv, k);
                store_elem_f32<DTYPE>(av, k, sum);
            }
            memcpy(&a, av, 16);
        }
    }
    return a;
}


template <int SHIFT>
__device__ __forceinline__ int64_t norm_vec_offset(int64_t row, int64_t n_vec, DenseNormRows) {
    return row * n_vec;
}

template <int SHIFT>
__device__ __forceinline__ int64_t norm_vec_offset(
    int64_t row, int64_t, const FastStridedDesc& desc
) {
    return strided_offset(row, desc) >> SHIFT;
}

template <int DTYPE, int GROUP, typename RowLayout>
__global__ void k_layer_norm_16f_subwarp_vec8(
    const int4* __restrict__ x8,
    const int4* __restrict__ w8,
    const int4* __restrict__ b8,
    int4* __restrict__ y8,
    RowLayout outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    constexpr bool IS_BF16 = (DTYPE == 2);
    const int lane = threadIdx.x & (GROUP - 1);
    const int sub = threadIdx.x / GROUP;
    const int spb = blockDim.x / GROUP;
    const int64_t n_vec = hidden >> 3;
    const int64_t stride_blk = static_cast<int64_t>(gridDim.x) * spb;

    for (int64_t blk_row = static_cast<int64_t>(blockIdx.x) * spb; blk_row < rows; blk_row += stride_blk) {
        const int64_t row = blk_row + sub;
        const bool active = (row < rows) && (lane < n_vec);
        const int64_t x_row_off = (row < rows) ? norm_vec_offset<3>(row, n_vec, outer_desc) : 0;
        float vals[8];
        float sum = 0.0f;
        if (active) {
            int4 ax = layer_norm_load<DTYPE>(x8, x_row_off + lane, outer_desc);
            uint16_t ux[8];
            memcpy(ux, &ax, 16);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float v = IS_BF16 ? bf16_bits_to_f32(ux[c]) : fp16_bits_to_f32(ux[c]);
                vals[c] = v;
                sum += v;
            }
        }
        sum = subwarp_allsum_f32<GROUP>(sum);
        bool use_double = (row < rows) && !isfinite(sum);
        const float mean = sum / static_cast<float>(hidden);
        float var = 0.0f;
        if (active && !use_double) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float d = vals[c] - mean;
                var += d * d;
            }
        }
        var = subwarp_allsum_f32<GROUP>(var);
        if (row < rows && !isfinite(var)) use_double = true;
        if (__any_sync(0xffffffffu, use_double)) {
            double dsum = 0.0;
            if (active && use_double) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) dsum += static_cast<double>(vals[c]);
            }
            double dmean = subwarp_allsum_f64<GROUP>(dsum) / static_cast<double>(hidden);
            double dvar = 0.0;
            if (active && use_double) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    double d = static_cast<double>(vals[c]) - dmean;
                    dvar += d * d;
                }
            }
            double dinv = 1.0 / ::sqrt(subwarp_allsum_f64<GROUP>(dvar) / static_cast<double>(hidden) + static_cast<double>(eps));
            if (active && use_double) {
                uint16_t uw[8], ub[8], uo[8];
                if (w8) { int4 aw = w8[lane]; memcpy(uw, &aw, 16); }
                if (b8) { int4 ab = b8[lane]; memcpy(ub, &ab, 16); }
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    double ov = (static_cast<double>(vals[c]) - dmean) * dinv;
                    if (w8) ov *= static_cast<double>(IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]));
                    if (b8) ov += static_cast<double>(IS_BF16 ? bf16_bits_to_f32(ub[c]) : fp16_bits_to_f32(ub[c]));
                    uo[c] = IS_BF16 ? f32_to_bf16_bits(static_cast<float>(ov)) : f32_to_fp16_bits(static_cast<float>(ov));
                }
                int4 out_v;
                memcpy(&out_v, uo, 16);
                y8[row * n_vec + lane] = out_v;
            }
        }
        if (active && !use_double) {
            const float inv_std = ::rsqrtf(var / static_cast<float>(hidden) + eps);
            uint16_t uw[8], ub[8], uo[8];
            if (w8) { int4 aw = w8[lane]; memcpy(uw, &aw, 16); }
            if (b8) { int4 ab = b8[lane]; memcpy(ub, &ab, 16); }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float ov = (vals[c] - mean) * inv_std;
                if (w8) ov *= IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]);
                if (b8) ov += IS_BF16 ? bf16_bits_to_f32(ub[c]) : fp16_bits_to_f32(ub[c]);
                uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
            }
            int4 out_v;
            memcpy(&out_v, uo, 16);
            y8[row * n_vec + lane] = out_v;
        }
    }
}

template <int GROUP, typename RowLayout>
__global__ void k_layer_norm_f32_subwarp_vec4(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float4* __restrict__ b4,
    float4* __restrict__ y4,
    RowLayout outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    const int lane = threadIdx.x & (GROUP - 1);
    const int sub = threadIdx.x / GROUP;
    const int spb = blockDim.x / GROUP;
    const int64_t n_vec = hidden >> 2;
    const int64_t stride_blk = static_cast<int64_t>(gridDim.x) * spb;

    for (int64_t blk_row = static_cast<int64_t>(blockIdx.x) * spb; blk_row < rows; blk_row += stride_blk) {
        const int64_t row = blk_row + sub;
        const bool active = (row < rows) && (lane < n_vec);
        const int64_t x_row_off = (row < rows) ? norm_vec_offset<2>(row, n_vec, outer_desc) : 0;
        float4 vx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (active) {
            vx = layer_norm_load<0>(x4, x_row_off + lane, outer_desc);
            sum = vx.x + vx.y + vx.z + vx.w;
        }
        sum = subwarp_allsum_f32<GROUP>(sum);
        bool use_double = (row < rows) && !isfinite(sum);
        const float mean = sum / static_cast<float>(hidden);
        float var = 0.0f;
        if (active && !use_double) {
            float dx = vx.x - mean, dy = vx.y - mean, dz = vx.z - mean, dw = vx.w - mean;
            var = dx * dx + dy * dy + dz * dz + dw * dw;
        }
        var = subwarp_allsum_f32<GROUP>(var);
        if (row < rows && !isfinite(var)) use_double = true;
        if (__any_sync(0xffffffffu, use_double)) {
            double dsum = 0.0;
            if (active && use_double) {
                dsum = static_cast<double>(vx.x) + static_cast<double>(vx.y)
                     + static_cast<double>(vx.z) + static_cast<double>(vx.w);
            }
            double dmean = subwarp_allsum_f64<GROUP>(dsum) / static_cast<double>(hidden);
            double dvar = 0.0;
            if (active && use_double) {
                double dx = static_cast<double>(vx.x) - dmean;
                double dy = static_cast<double>(vx.y) - dmean;
                double dz = static_cast<double>(vx.z) - dmean;
                double dw = static_cast<double>(vx.w) - dmean;
                dvar = dx * dx + dy * dy + dz * dz + dw * dw;
            }
            double dinv = 1.0 / ::sqrt(subwarp_allsum_f64<GROUP>(dvar) / static_cast<double>(hidden) + static_cast<double>(eps));
            if (active && use_double) {
                double ox = (static_cast<double>(vx.x) - dmean) * dinv;
                double oy = (static_cast<double>(vx.y) - dmean) * dinv;
                double oz = (static_cast<double>(vx.z) - dmean) * dinv;
                double ow = (static_cast<double>(vx.w) - dmean) * dinv;
                if (w4) {
                    float4 wt = w4[lane];
                    ox *= wt.x; oy *= wt.y; oz *= wt.z; ow *= wt.w;
                }
                if (b4) {
                    float4 bt = b4[lane];
                    ox += bt.x; oy += bt.y; oz += bt.z; ow += bt.w;
                }
                y4[row * n_vec + lane] = make_float4(
                    static_cast<float>(ox), static_cast<float>(oy),
                    static_cast<float>(oz), static_cast<float>(ow));
            }
        }
        if (active && !use_double) {
            const float inv_std = ::rsqrtf(var / static_cast<float>(hidden) + eps);
            float4 ov = make_float4(
                (vx.x - mean) * inv_std, (vx.y - mean) * inv_std,
                (vx.z - mean) * inv_std, (vx.w - mean) * inv_std);
            if (w4) {
                float4 wt = w4[lane];
                ov.x *= wt.x; ov.y *= wt.y; ov.z *= wt.z; ov.w *= wt.w;
            }
            if (b4) {
                float4 bt = b4[lane];
                ov.x += bt.x; ov.y += bt.y; ov.z += bt.z; ov.w += bt.w;
            }
            y4[row * n_vec + lane] = ov;
        }
    }
}

template <int DTYPE, int UNROLL, typename RowLayout>
__global__ void k_layer_norm_16f_vec8(
    const int4* __restrict__ x8,
    const int4* __restrict__ w8,
    const int4* __restrict__ b8,
    int4* __restrict__ y8,
    RowLayout outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[16];
    __shared__ double sd_buf[16];
    __shared__ float s_mean, s_inv;
    __shared__ double sd_mean, sd_inv;
    __shared__ int s_use_double;
    constexpr bool IS_BF16 = (DTYPE == 2);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t n_vec = hidden >> 3;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_row_off = norm_vec_offset<3>(row, n_vec, outer_desc);
        const int64_t y_row_off = row * n_vec;
        float vals[UNROLL][8];
        float sum = 0.0f;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                int4 ax = layer_norm_load<DTYPE>(x8, x_row_off + vi, outer_desc);
                uint16_t ux[8];
                memcpy(ux, &ax, 16);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float v = IS_BF16 ? bf16_bits_to_f32(ux[c]) : fp16_bits_to_f32(ux[c]);
                    vals[u][c] = v;
                    sum += v;
                }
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
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float d = vals[u][c] - mean;
                        var += d * d;
                    }
                }
            }
            var = warp_allsum_f32(var);
            if (lane == 0) s_buf[wid] = var;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
                v = warp_allsum_f32(v);
                if (lane == 0) {
                    if (!isfinite(v)) s_use_double = 1;
                    else s_inv = ::rsqrtf(v / static_cast<float>(hidden) + eps);
                }
            }
            __syncthreads();
        }

        if (s_use_double) {
            double dsum = 0.0;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dsum += static_cast<double>(vals[u][c]);
                }
            }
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
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        double d = static_cast<double>(vals[u][c]) - dmean;
                        dvar += d * d;
                    }
                }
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
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    uint16_t uw[8], ub[8], uo[8];
                    if (w8) { int4 aw = w8[vi]; memcpy(uw, &aw, 16); }
                    if (b8) { int4 ab = b8[vi]; memcpy(ub, &ab, 16); }
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        double ov = (static_cast<double>(vals[u][c]) - dmean) * dinv;
                        if (w8) ov *= static_cast<double>(IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]));
                        if (b8) ov += static_cast<double>(IS_BF16 ? bf16_bits_to_f32(ub[c]) : fp16_bits_to_f32(ub[c]));
                        uo[c] = IS_BF16 ? f32_to_bf16_bits(static_cast<float>(ov)) : f32_to_fp16_bits(static_cast<float>(ov));
                    }
                    int4 out_v;
                    memcpy(&out_v, uo, 16);
                    y8[y_row_off + vi] = out_v;
                }
            }
        } else {
            float mean = s_mean;
            float inv_std = s_inv;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    uint16_t uw[8], ub[8], uo[8];
                    if (w8) { int4 aw = w8[vi]; memcpy(uw, &aw, 16); }
                    if (b8) { int4 ab = b8[vi]; memcpy(ub, &ab, 16); }
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float ov = (vals[u][c] - mean) * inv_std;
                        if (w8) ov *= IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]);
                        if (b8) ov += IS_BF16 ? bf16_bits_to_f32(ub[c]) : fp16_bits_to_f32(ub[c]);
                        uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                    }
                    int4 out_v;
                    memcpy(&out_v, uo, 16);
                    y8[y_row_off + vi] = out_v;
                }
            }
        }
        __syncthreads();
    }
}

template <int UNROLL, typename RowLayout>
__global__ void k_layer_norm_f32_vec4(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    const float4* __restrict__ b4,
    float4* __restrict__ y4,
    RowLayout outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[16];
    __shared__ double sd_buf[16];
    __shared__ float s_mean, s_inv;
    __shared__ double sd_mean, sd_inv;
    __shared__ int s_use_double;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t n_vec = hidden >> 2;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_row_off = norm_vec_offset<2>(row, n_vec, outer_desc);
        const int64_t y_row_off = row * n_vec;
        float4 vals[UNROLL];
        float sum = 0.0f;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                float4 vx = layer_norm_load<0>(x4, x_row_off + vi, outer_desc);
                vals[u] = vx;
                sum += vx.x + vx.y + vx.z + vx.w;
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
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    float dx = vals[u].x - mean, dy = vals[u].y - mean;
                    float dz = vals[u].z - mean, dw = vals[u].w - mean;
                    var += dx * dx + dy * dy + dz * dz + dw * dw;
                }
            }
            var = warp_allsum_f32(var);
            if (lane == 0) s_buf[wid] = var;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < nwarps) ? s_buf[lane] : 0.0f;
                v = warp_allsum_f32(v);
                if (lane == 0) {
                    if (!isfinite(v)) s_use_double = 1;
                    else s_inv = ::rsqrtf(v / static_cast<float>(hidden) + eps);
                }
            }
            __syncthreads();
        }

        if (s_use_double) {
            double dsum = 0.0;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    dsum += static_cast<double>(vals[u].x) + static_cast<double>(vals[u].y)
                          + static_cast<double>(vals[u].z) + static_cast<double>(vals[u].w);
                }
            }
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
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    double dx = static_cast<double>(vals[u].x) - dmean;
                    double dy = static_cast<double>(vals[u].y) - dmean;
                    double dz = static_cast<double>(vals[u].z) - dmean;
                    double dw = static_cast<double>(vals[u].w) - dmean;
                    dvar += dx * dx + dy * dy + dz * dz + dw * dw;
                }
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
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    double ox = (static_cast<double>(vals[u].x) - dmean) * dinv;
                    double oy = (static_cast<double>(vals[u].y) - dmean) * dinv;
                    double oz = (static_cast<double>(vals[u].z) - dmean) * dinv;
                    double ow = (static_cast<double>(vals[u].w) - dmean) * dinv;
                    if (w4) {
                        float4 wt = w4[vi];
                        ox *= wt.x; oy *= wt.y; oz *= wt.z; ow *= wt.w;
                    }
                    if (b4) {
                        float4 bt = b4[vi];
                        ox += bt.x; oy += bt.y; oz += bt.z; ow += bt.w;
                    }
                    y4[y_row_off + vi] = make_float4(
                        static_cast<float>(ox), static_cast<float>(oy),
                        static_cast<float>(oz), static_cast<float>(ow));
                }
            }
        } else {
            float mean = s_mean;
            float inv_std = s_inv;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
                if (vi < n_vec) {
                    float4 ov = make_float4(
                        (vals[u].x - mean) * inv_std, (vals[u].y - mean) * inv_std,
                        (vals[u].z - mean) * inv_std, (vals[u].w - mean) * inv_std);
                    if (w4) {
                        float4 wt = w4[vi];
                        ov.x *= wt.x; ov.y *= wt.y; ov.z *= wt.z; ov.w *= wt.w;
                    }
                    if (b4) {
                        float4 bt = b4[vi];
                        ov.x += bt.x; ov.y += bt.y; ov.z += bt.z; ov.w += bt.w;
                    }
                    y4[y_row_off + vi] = ov;
                }
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool UNIT_INNER>
__global__ void k_layer_norm_warp_strided(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ y,
    FastStridedDesc outer_desc,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride, int64_t b_stride,
    float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int per = static_cast<int>((hidden + 31) >> 5);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const int64_t y_base = row * hidden;
        float cache[16];
        float sum = 0.0f;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            float v = 0.0f;
            if (j < hidden) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                v = load_elem_f32<DTYPE>(x, xi);
            }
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
            for (int j = lane; j < hidden; j += 32) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                dsum += static_cast<double>(load_elem_f32<DTYPE>(x, xi));
            }
            double dmean = warp_allsum_f64(dsum) / static_cast<double>(hidden);
            double dvar = 0.0;
            for (int j = lane; j < hidden; j += 32) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                double d = static_cast<double>(load_elem_f32<DTYPE>(x, xi)) - dmean;
                dvar += d * d;
            }
            double dinv = 1.0 / ::sqrt(warp_allsum_f64(dvar) / static_cast<double>(hidden) + static_cast<double>(eps));
            for (int j = lane; j < hidden; j += 32) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                double outv = (static_cast<double>(load_elem_f32<DTYPE>(x, xi)) - dmean) * dinv;
                if (weight) outv *= static_cast<double>(load_elem_f32<DTYPE>(weight, j * w_stride));
                if (bias)   outv += static_cast<double>(load_elem_f32<DTYPE>(bias, j * b_stride));
                store_elem_f32<DTYPE>(y, y_base + j, static_cast<float>(outv));
            }
            continue;
        }
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < hidden) {
                float outv = (cache[i] - mean) * inv_std;
                if (weight) outv *= load_elem_f32<DTYPE>(weight, j * w_stride);
                if (bias)   outv += load_elem_f32<DTYPE>(bias, j * b_stride);
                store_elem_f32<DTYPE>(y, y_base + j, outv);
            }
        }
    }
}

template <int DTYPE, bool CACHE_REGS, bool UNIT_INNER>
__global__ void k_layer_norm_block_strided(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ y,
    FastStridedDesc outer_desc,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride, int64_t b_stride,
    float eps
) {
    __shared__ float s_buf[8];
    __shared__ double sd_buf[8];
    __shared__ float s_mean, s_inv;
    __shared__ double sd_mean, sd_inv;
    __shared__ int s_use_double;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const int64_t y_base = row * hidden;
        float cache[CACHE_REGS ? 8 : 1];
        float sum = 0.0f;
        if constexpr (CACHE_REGS) {
            int k = 0;
            for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                float v = load_elem_f32<DTYPE>(x, xi);
                cache[k] = v;
                sum += v;
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                sum += load_elem_f32<DTYPE>(x, xi);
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
                    int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                    float d = load_elem_f32<DTYPE>(x, xi) - mean;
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
                    if (!isfinite(v)) s_use_double = 1;
                    else s_inv = ::rsqrtf(v / static_cast<float>(hidden) + eps);
                }
            }
            __syncthreads();
        }

        if (s_use_double) {
            double dsum = 0.0;
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                dsum += static_cast<double>(load_elem_f32<DTYPE>(x, xi));
            }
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
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                double d = static_cast<double>(load_elem_f32<DTYPE>(x, xi)) - dmean;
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
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                double outv = (static_cast<double>(load_elem_f32<DTYPE>(x, xi)) - dmean) * dinv;
                if (weight) outv *= static_cast<double>(load_elem_f32<DTYPE>(weight, j * w_stride));
                if (bias)   outv += static_cast<double>(load_elem_f32<DTYPE>(bias, j * b_stride));
                store_elem_f32<DTYPE>(y, y_base + j, static_cast<float>(outv));
            }
        } else {
            float mean = s_mean;
            float inv_std = s_inv;
            if constexpr (CACHE_REGS) {
                int k = 0;
                for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                    float outv = (cache[k] - mean) * inv_std;
                    if (weight) outv *= load_elem_f32<DTYPE>(weight, j * w_stride);
                    if (bias)   outv += load_elem_f32<DTYPE>(bias, j * b_stride);
                    store_elem_f32<DTYPE>(y, y_base + j, outv);
                }
            } else {
                for (int64_t j = tid; j < hidden; j += blockDim.x) {
                    int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                    float outv = (load_elem_f32<DTYPE>(x, xi) - mean) * inv_std;
                    if (weight) outv *= load_elem_f32<DTYPE>(weight, j * w_stride);
                    if (bias)   outv += load_elem_f32<DTYPE>(bias, j * b_stride);
                    store_elem_f32<DTYPE>(y, y_base + j, outv);
                }
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, class Layout = DenseNormRows>
static void dispatch_layer_norm(
    const void* x, const void* weight, const void* bias, void* y,
    int64_t rows, int64_t hidden, float eps, Layout layout = {}
) {
    constexpr int pack = DTYPE == 0 ? 4 : 8;
    const int64_t n_vec = hidden / pack;
    if (hidden % pack == 0 && n_vec >= 8 && n_vec <= 1024 &&
        is_aligned16(x) && is_aligned16(y) && is_aligned16(weight) && is_aligned16(bias)) {
        const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        const int threads = static_cast<int>(std::min<int64_t>((n_vec + 31) & ~31LL, 512));
        if constexpr (DTYPE == 0) {
            auto x4 = static_cast<const float4*>(x);
            auto w4 = static_cast<const float4*>(weight);
            auto b4 = static_cast<const float4*>(bias);
            auto y4 = static_cast<float4*>(y);
            if (n_vec <= 16)
                k_layer_norm_f32_subwarp_vec4<16><<<grid_blocks(rows, 16), 256, 0, fast_ops_stream()>>>(
                    x4, w4, b4, y4, layout, rows, hidden, eps);
            else if (n_vec <= 32)
                k_layer_norm_f32_subwarp_vec4<32><<<grid_blocks(rows, 8), 256, 0, fast_ops_stream()>>>(
                    x4, w4, b4, y4, layout, rows, hidden, eps);
            else if (n_vec <= 512)
                k_layer_norm_f32_vec4<1><<<blocks, threads, 0, fast_ops_stream()>>>(
                    x4, w4, b4, y4, layout, rows, hidden, eps);
            else
                k_layer_norm_f32_vec4<2><<<blocks, 512, 0, fast_ops_stream()>>>(
                    x4, w4, b4, y4, layout, rows, hidden, eps);
        } else {
            auto x8 = static_cast<const int4*>(x);
            auto w8 = static_cast<const int4*>(weight);
            auto b8 = static_cast<const int4*>(bias);
            auto y8 = static_cast<int4*>(y);
            if (n_vec <= 8)
                k_layer_norm_16f_subwarp_vec8<DTYPE, 8><<<grid_blocks(rows, 32), 256, 0, fast_ops_stream()>>>(
                    x8, w8, b8, y8, layout, rows, hidden, eps);
            else if (n_vec <= 16)
                k_layer_norm_16f_subwarp_vec8<DTYPE, 16><<<grid_blocks(rows, 16), 256, 0, fast_ops_stream()>>>(
                    x8, w8, b8, y8, layout, rows, hidden, eps);
            else if (n_vec <= 32)
                k_layer_norm_16f_subwarp_vec8<DTYPE, 32><<<grid_blocks(rows, 8), 256, 0, fast_ops_stream()>>>(
                    x8, w8, b8, y8, layout, rows, hidden, eps);
            else if (n_vec <= (DTYPE == 2 ? 384 : 512))
                k_layer_norm_16f_vec8<DTYPE, 1><<<blocks, threads, 0, fast_ops_stream()>>>(
                    x8, w8, b8, y8, layout, rows, hidden, eps);
            else {
                // Two packs per thread. Round up to whole warps for the reduction.
                const int threads2 = static_cast<int>(((n_vec + 63) / 64) * 32);
                k_layer_norm_16f_vec8<DTYPE, 2><<<blocks, threads2, 0, fast_ops_stream()>>>(
                    x8, w8, b8, y8, layout, rows, hidden, eps);
            }
        }
        return;
    }
    if constexpr (std::is_same<Layout, ResidualNormRows>::value)
        LOGf << "Invalid residual layer norm pack";
    if (hidden <= 512 && rows >= 64) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_layer_norm_warp<DTYPE><<<blocks, 256, 0, fast_ops_stream()>>>(
            x, weight, bias, y, rows, hidden, eps);
    } else if (hidden <= 2048) {
        int threads = (hidden <= 128) ? 64 : ((hidden <= 512) ? 128 : 256);
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_layer_norm_block<DTYPE, true><<<blocks, threads, 0, fast_ops_stream()>>>(
            x, weight, bias, y, rows, hidden, eps);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_layer_norm_block<DTYPE, false><<<blocks, 256, 0, fast_ops_stream()>>>(
            x, weight, bias, y, rows, hidden, eps);
    }
}

template <int DTYPE>
static void dispatch_layer_norm_strided(
    const void* x, const void* weight, const void* bias, void* y,
    const FastStridedLayout& outer_layout,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride, int64_t b_stride,
    float eps
) {
    FastStridedDesc outer_desc = make_strided_desc(outer_layout, rows);
    const bool unit_inner = (x_inner_stride == 1);
    const bool unit_params = (!weight || w_stride == 1) && (!bias || b_stride == 1);
    if (unit_inner && unit_params) {
        const bool aligned = is_aligned16(x) && is_aligned16(y)
            && (!weight || is_aligned16(weight)) && (!bias || is_aligned16(bias));
        if constexpr (DTYPE == 1 || DTYPE == 2) {
            if (aligned && (hidden & 7) == 0 && norm_outer_strides_aligned(outer_layout, 8)) {
                if (hidden <= 64) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 31) / 32, 65535));
                    k_layer_norm_16f_subwarp_vec8<DTYPE, 8><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<const int4*>(bias), static_cast<int4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden <= 128) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 15) / 16, 65535));
                    k_layer_norm_16f_subwarp_vec8<DTYPE, 16><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<const int4*>(bias), static_cast<int4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden <= 256) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
                    k_layer_norm_16f_subwarp_vec8<DTYPE, 32><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<const int4*>(bias), static_cast<int4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden >= 512 && hidden <= 8192) {
                    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
                    if (hidden <= 2048) {
                        k_layer_norm_16f_vec8<DTYPE, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const int4*>(x), static_cast<const int4*>(weight),
                            static_cast<const int4*>(bias), static_cast<int4*>(y),
                            outer_desc, rows, hidden, eps);
                        return;
                    }
                    if (hidden <= 4096) {
                        k_layer_norm_16f_vec8<DTYPE, 1><<<blocks, 512, 0, fast_ops_stream()>>>(
                            static_cast<const int4*>(x), static_cast<const int4*>(weight),
                            static_cast<const int4*>(bias), static_cast<int4*>(y),
                            outer_desc, rows, hidden, eps);
                        return;
                    }
                    k_layer_norm_16f_vec8<DTYPE, 2><<<blocks, 512, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<const int4*>(bias), static_cast<int4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
            }
        } else {
            if (aligned && (hidden & 3) == 0 && norm_outer_strides_aligned(outer_layout, 4)) {
                if (hidden <= 64) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 15) / 16, 65535));
                    k_layer_norm_f32_subwarp_vec4<16><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<const float4*>(bias), static_cast<float4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden <= 128) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
                    k_layer_norm_f32_subwarp_vec4<32><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<const float4*>(bias), static_cast<float4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden >= 512 && hidden <= 4096) {
                    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
                    if (hidden <= 1024) {
                        k_layer_norm_f32_vec4<1><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const float4*>(x), static_cast<const float4*>(weight),
                            static_cast<const float4*>(bias), static_cast<float4*>(y),
                            outer_desc, rows, hidden, eps);
                        return;
                    }
                    if (hidden <= 2048) {
                        k_layer_norm_f32_vec4<1><<<blocks, 512, 0, fast_ops_stream()>>>(
                            static_cast<const float4*>(x), static_cast<const float4*>(weight),
                            static_cast<const float4*>(bias), static_cast<float4*>(y),
                            outer_desc, rows, hidden, eps);
                        return;
                    }
                    k_layer_norm_f32_vec4<2><<<blocks, 512, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<const float4*>(bias), static_cast<float4*>(y),
                        outer_desc, rows, hidden, eps);
                    return;
                }
            }
        }
    }
    if (hidden <= 512 && rows >= 64) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (unit_inner) {
            k_layer_norm_warp_strided<DTYPE, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, bias, y, outer_desc, rows, hidden, 1, w_stride, b_stride, eps);
        } else {
            k_layer_norm_warp_strided<DTYPE, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, bias, y, outer_desc, rows, hidden, x_inner_stride, w_stride, b_stride, eps);
        }
    } else if (hidden <= 2048) {
        int threads = (hidden <= 128) ? 64 : ((hidden <= 512) ? 128 : 256);
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (unit_inner) {
            k_layer_norm_block_strided<DTYPE, true, true><<<blocks, threads, 0, fast_ops_stream()>>>(
                x, weight, bias, y, outer_desc, rows, hidden, 1, w_stride, b_stride, eps);
        } else {
            k_layer_norm_block_strided<DTYPE, true, false><<<blocks, threads, 0, fast_ops_stream()>>>(
                x, weight, bias, y, outer_desc, rows, hidden, x_inner_stride, w_stride, b_stride, eps);
        }
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (unit_inner) {
            k_layer_norm_block_strided<DTYPE, false, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, bias, y, outer_desc, rows, hidden, 1, w_stride, b_stride, eps);
        } else {
            k_layer_norm_block_strided<DTYPE, false, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, bias, y, outer_desc, rows, hidden, x_inner_stride, w_stride, b_stride, eps);
        }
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

template <int DTYPE, bool HAS_ADD, bool ROUND_BEFORE_WEIGHT>
__global__ void k_rms_norm_warp(
    const void* __restrict__ x,
    const void* __restrict__ b,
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
            float v = 0.0f;
            if (j < hidden) {
                v = load_elem_f32<DTYPE>(x, base + j);
                if constexpr (HAS_ADD) {
                    v = round_norm_elem<DTYPE>(v + load_elem_f32<DTYPE>(b, base + j));
                }
            }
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

template <int DTYPE, bool HAS_ADD, bool CACHE_REGS, bool ROUND_BEFORE_WEIGHT>
__global__ void k_rms_norm_block(
    const void* __restrict__ x,
    const void* __restrict__ b,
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
                if constexpr (HAS_ADD) {
                    v = round_norm_elem<DTYPE>(v + load_elem_f32<DTYPE>(b, base + j));
                }
                cache[k] = v;
                sq += v * v;
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                float v = load_elem_f32<DTYPE>(x, base + j);
                if constexpr (HAS_ADD) {
                    v = round_norm_elem<DTYPE>(v + load_elem_f32<DTYPE>(b, base + j));
                }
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
                if constexpr (HAS_ADD) {
                    v = round_norm_elem<DTYPE>(v + load_elem_f32<DTYPE>(b, base + j));
                }
                float norm = ROUND_BEFORE_WEIGHT ? round_norm_elem<DTYPE>(v * inv_rms) : (v * inv_rms);
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j)) : norm;
                store_elem_f32<DTYPE>(y, base + j, out_v);
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool HAS_ADD, bool ROUND_BEFORE_WEIGHT, int UNROLL>
__global__ void k_rms_norm_16f_vec8(
    const int4* __restrict__ x8,
    const int4* __restrict__ b8,
    const int4* __restrict__ w8,
    int4* __restrict__ y8,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[16];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t n_vec = hidden >> 3;
    constexpr bool IS_BF16 = (DTYPE == 2);

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t row_off = row * n_vec;
        float vals[UNROLL][8];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                int4 ax = x8[row_off + vi];
                uint16_t ux[8];
                memcpy(ux, &ax, 16);
                if constexpr (HAS_ADD) {
                    int4 ab = b8[row_off + vi];
                    uint16_t ub[8];
                    memcpy(ub, &ab, 16);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float vx = IS_BF16 ? bf16_bits_to_f32(ux[c]) : fp16_bits_to_f32(ux[c]);
                        float vb = IS_BF16 ? bf16_bits_to_f32(ub[c]) : fp16_bits_to_f32(ub[c]);
                        float v = round_norm_elem<DTYPE>(vx + vb);
                        vals[u][c] = v;
                        sq += v * v;
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float v = IS_BF16 ? bf16_bits_to_f32(ux[c]) : fp16_bits_to_f32(ux[c]);
                        vals[u][c] = v;
                        sq += v * v;
                    }
                }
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
        const float inv_rms = s_inv;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                uint16_t uo[8];
                if (w8) {
                    int4 aw = w8[vi];
                    uint16_t uw[8];
                    memcpy(uw, &aw, 16);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float norm = ROUND_BEFORE_WEIGHT
                            ? round_norm_elem<DTYPE>(vals[u][c] * inv_rms)
                            : (vals[u][c] * inv_rms);
                        float wt = IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]);
                        float ov = norm * wt;
                        uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float ov = vals[u][c] * inv_rms;
                        uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                    }
                }
                int4 out_v;
                memcpy(&out_v, uo, 16);
                y8[row_off + vi] = out_v;
            }
        }
        __syncthreads();
    }
}

template <bool HAS_ADD, int UNROLL>
__global__ void k_rms_norm_f32_vec4(
    const float4* __restrict__ x4,
    const float4* __restrict__ b4,
    const float4* __restrict__ w4,
    float4* __restrict__ y4,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[16];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t n_vec = hidden >> 2;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t row_off = row * n_vec;
        float4 vals[UNROLL];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                float4 vx = x4[row_off + vi];
                if constexpr (HAS_ADD) {
                    float4 vb = b4[row_off + vi];
                    vx.x += vb.x; vx.y += vb.y; vx.z += vb.z; vx.w += vb.w;
                }
                vals[u] = vx;
                sq += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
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
        const float inv_rms = s_inv;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                float4 vx = vals[u];
                float4 ov = make_float4(vx.x * inv_rms, vx.y * inv_rms, vx.z * inv_rms, vx.w * inv_rms);
                if (w4) {
                    float4 wt = w4[vi];
                    ov.x *= wt.x; ov.y *= wt.y; ov.z *= wt.z; ov.w *= wt.w;
                }
                y4[row_off + vi] = ov;
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool ROUND_BEFORE_WEIGHT, int GROUP, bool HAS_ADD = false, typename RowLayout>
__global__ void k_rms_norm_16f_subwarp_vec8(
    const int4* __restrict__ x8,
    const int4* __restrict__ w8,
    int4* __restrict__ y8,
    const int4* __restrict__ add, RowLayout outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    constexpr bool IS_BF16 = (DTYPE == 2);
    const int lane = threadIdx.x & (GROUP - 1);
    const int sub = threadIdx.x / GROUP;
    const int spb = blockDim.x / GROUP;
    const int64_t n_vec = hidden >> 3;
    const int64_t stride_blk = static_cast<int64_t>(gridDim.x) * spb;

    for (int64_t blk_row = static_cast<int64_t>(blockIdx.x) * spb; blk_row < rows; blk_row += stride_blk) {
        const int64_t row = blk_row + sub;
        const bool active = (row < rows) && (lane < n_vec);
        const int64_t x_row_off = (row < rows) ? norm_vec_offset<3>(row, n_vec, outer_desc) : 0;
        float vals[8];
        float sq = 0.0f;
        if (active) {
            int4 ax = x8[x_row_off + lane];
            uint16_t ux[8];
            memcpy(ux, &ax, 16);
            uint16_t ub[8];
            if (HAS_ADD) {
                int4 ab = add[x_row_off + lane];
                memcpy(ub, &ab, 16);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float v = IS_BF16 ? bf16_bits_to_f32(ux[c]) : fp16_bits_to_f32(ux[c]);
                if (HAS_ADD) {
                    float b = IS_BF16 ? bf16_bits_to_f32(ub[c]) : fp16_bits_to_f32(ub[c]);
                    v = round_norm_elem<DTYPE>(v + b);
                }
                vals[c] = v;
                sq += v * v;
            }
        }
        sq = subwarp_allsum_f32<GROUP>(sq);
        if (active) {
            const float inv_rms = ::rsqrtf(sq / static_cast<float>(hidden) + eps);
            uint16_t uo[8];
            if (w8) {
                int4 aw = w8[lane];
                uint16_t uw[8];
                memcpy(uw, &aw, 16);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float norm = ROUND_BEFORE_WEIGHT
                        ? round_norm_elem<DTYPE>(vals[c] * inv_rms)
                        : (vals[c] * inv_rms);
                    float wt = IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]);
                    float ov = norm * wt;
                    uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float ov = vals[c] * inv_rms;
                    uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                }
            }
            int4 out_v;
            memcpy(&out_v, uo, 16);
            y8[row * n_vec + lane] = out_v;
        }
    }
}

template <int GROUP, bool HAS_ADD = false, typename RowLayout>
__global__ void k_rms_norm_f32_subwarp_vec4(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    float4* __restrict__ y4,
    const float4* __restrict__ add, RowLayout outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    const int lane = threadIdx.x & (GROUP - 1);
    const int sub = threadIdx.x / GROUP;
    const int spb = blockDim.x / GROUP;
    const int64_t n_vec = hidden >> 2;
    const int64_t stride_blk = static_cast<int64_t>(gridDim.x) * spb;

    for (int64_t blk_row = static_cast<int64_t>(blockIdx.x) * spb; blk_row < rows; blk_row += stride_blk) {
        const int64_t row = blk_row + sub;
        const bool active = (row < rows) && (lane < n_vec);
        const int64_t x_row_off = (row < rows) ? norm_vec_offset<2>(row, n_vec, outer_desc) : 0;
        float4 vx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = 0.0f;
        if (active) {
            vx = x4[x_row_off + lane];
            if (HAS_ADD) {
                float4 b = add[x_row_off + lane];
                vx.x += b.x; vx.y += b.y; vx.z += b.z; vx.w += b.w;
            }
            sq = vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        }
        sq = subwarp_allsum_f32<GROUP>(sq);
        if (active) {
            const float inv_rms = ::rsqrtf(sq / static_cast<float>(hidden) + eps);
            float4 ov = make_float4(
                vx.x * inv_rms, vx.y * inv_rms, vx.z * inv_rms, vx.w * inv_rms);
            if (w4) {
                float4 wt = w4[lane];
                ov.x *= wt.x; ov.y *= wt.y; ov.z *= wt.z; ov.w *= wt.w;
            }
            y4[row * n_vec + lane] = ov;
        }
    }
}

template <int DTYPE, bool HAS_ADD, bool ROUND_BEFORE_WEIGHT>
static void dispatch_rms_norm_impl(
    const void* x, const void* b, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps
) {
    if constexpr (DTYPE == 1 || DTYPE == 2) {
        const bool aligned = is_aligned16(x) && is_aligned16(y)
            && (!HAS_ADD || is_aligned16(b)) && (!weight || is_aligned16(weight));
        if (aligned && hidden >= 64 && hidden <= 8192 && (hidden & 7) == 0) {
            if (hidden <= 64) {
                k_rms_norm_16f_subwarp_vec8<DTYPE, ROUND_BEFORE_WEIGHT, 8, HAS_ADD>
                    <<<grid_blocks(rows, 32), 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), static_cast<const int4*>(b), DenseNormRows{}, rows, hidden, eps);
                return;
            }
            if (hidden <= 128) {
                k_rms_norm_16f_subwarp_vec8<DTYPE, ROUND_BEFORE_WEIGHT, 16, HAS_ADD>
                    <<<grid_blocks(rows, 16), 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), static_cast<const int4*>(b), DenseNormRows{}, rows, hidden, eps);
                return;
            }
            if (hidden <= 256) {
                k_rms_norm_16f_subwarp_vec8<DTYPE, ROUND_BEFORE_WEIGHT, 32, HAS_ADD>
                    <<<grid_blocks(rows, 8), 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), static_cast<const int4*>(b), DenseNormRows{}, rows, hidden, eps);
                return;
            }
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (hidden <= 2048) {
                const int threads = hidden < 512 ? 64 : 256;
                k_rms_norm_16f_vec8<DTYPE, HAS_ADD, ROUND_BEFORE_WEIGHT, 1><<<blocks, threads, 0, fast_ops_stream()>>>(
                    static_cast<const int4*>(x), static_cast<const int4*>(b),
                    static_cast<const int4*>(weight), static_cast<int4*>(y),
                    rows, hidden, eps);
                return;
            }
            if (hidden <= 4096) {
                k_rms_norm_16f_vec8<DTYPE, HAS_ADD, ROUND_BEFORE_WEIGHT, 1><<<blocks, 512, 0, fast_ops_stream()>>>(
                    static_cast<const int4*>(x), static_cast<const int4*>(b),
                    static_cast<const int4*>(weight), static_cast<int4*>(y),
                    rows, hidden, eps);
                return;
            }
            k_rms_norm_16f_vec8<DTYPE, HAS_ADD, ROUND_BEFORE_WEIGHT, 2><<<blocks, 512, 0, fast_ops_stream()>>>(
                static_cast<const int4*>(x), static_cast<const int4*>(b),
                static_cast<const int4*>(weight), static_cast<int4*>(y),
                rows, hidden, eps);
            return;
        }
    } else {
        const bool aligned = is_aligned16(x) && is_aligned16(y)
            && (!HAS_ADD || is_aligned16(b)) && (!weight || is_aligned16(weight));
        if (aligned && hidden >= 64 && hidden <= 4096 && (hidden & 3) == 0) {
            if (hidden <= 64) {
                k_rms_norm_f32_subwarp_vec4<16, HAS_ADD>
                    <<<grid_blocks(rows, 16), 256, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<float4*>(y), static_cast<const float4*>(b), DenseNormRows{}, rows, hidden, eps);
                return;
            }
            if (hidden <= 128) {
                k_rms_norm_f32_subwarp_vec4<32, HAS_ADD>
                    <<<grid_blocks(rows, 8), 256, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<float4*>(y), static_cast<const float4*>(b), DenseNormRows{}, rows, hidden, eps);
                return;
            }
            int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
            if (hidden <= 1024) {
                const int threads = hidden < 512 ? 128 : 256;
                k_rms_norm_f32_vec4<HAS_ADD, 1><<<blocks, threads, 0, fast_ops_stream()>>>(
                    static_cast<const float4*>(x), static_cast<const float4*>(b),
                    static_cast<const float4*>(weight), static_cast<float4*>(y),
                    rows, hidden, eps);
                return;
            }
            if (hidden <= 2048) {
                k_rms_norm_f32_vec4<HAS_ADD, 1><<<blocks, 512, 0, fast_ops_stream()>>>(
                    static_cast<const float4*>(x), static_cast<const float4*>(b),
                    static_cast<const float4*>(weight), static_cast<float4*>(y),
                    rows, hidden, eps);
                return;
            }
            k_rms_norm_f32_vec4<HAS_ADD, 2><<<blocks, 512, 0, fast_ops_stream()>>>(
                static_cast<const float4*>(x), static_cast<const float4*>(b),
                static_cast<const float4*>(weight), static_cast<float4*>(y),
                rows, hidden, eps);
            return;
        }
    }
    if (hidden <= 128) {
        int wpb = (rows <= 8) ? 1 : ((rows <= 32) ? 4 : 8);
        int threads = wpb * 32;
        int blocks = static_cast<int>(std::min<int64_t>((rows + wpb - 1) / wpb, 65535));
        k_rms_norm_warp<DTYPE, HAS_ADD, ROUND_BEFORE_WEIGHT><<<blocks, threads, 0, fast_ops_stream()>>>(
            x, b, weight, y, rows, hidden, eps);
    } else if (hidden <= 512 && rows >= 32) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_rms_norm_warp<DTYPE, HAS_ADD, ROUND_BEFORE_WEIGHT><<<blocks, 256, 0, fast_ops_stream()>>>(
            x, b, weight, y, rows, hidden, eps);
    } else if (hidden <= 2048) {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_rms_norm_block<DTYPE, HAS_ADD, true, ROUND_BEFORE_WEIGHT><<<blocks, 256, 0, fast_ops_stream()>>>(
            x, b, weight, y, rows, hidden, eps);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_rms_norm_block<DTYPE, HAS_ADD, false, ROUND_BEFORE_WEIGHT><<<blocks, 256, 0, fast_ops_stream()>>>(
            x, b, weight, y, rows, hidden, eps);
    }
}

template <int DTYPE, bool ROUND_BEFORE_WEIGHT, int UNROLL>
__global__ void k_rms_norm_16f_vec8_strided(
    const int4* __restrict__ x8,
    const int4* __restrict__ w8,
    int4* __restrict__ y8,
    FastStridedDesc outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[16];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t n_vec = hidden >> 3;
    constexpr bool IS_BF16 = (DTYPE == 2);

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_row_off = strided_offset(row, outer_desc) >> 3;
        const int64_t y_row_off = row * n_vec;
        float vals[UNROLL][8];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                int4 ax = x8[x_row_off + vi];
                uint16_t ux[8];
                memcpy(ux, &ax, 16);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float v = IS_BF16 ? bf16_bits_to_f32(ux[c]) : fp16_bits_to_f32(ux[c]);
                    vals[u][c] = v;
                    sq += v * v;
                }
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
        const float inv_rms = s_inv;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                uint16_t uo[8];
                if (w8) {
                    int4 aw = w8[vi];
                    uint16_t uw[8];
                    memcpy(uw, &aw, 16);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float norm = ROUND_BEFORE_WEIGHT
                            ? round_norm_elem<DTYPE>(vals[u][c] * inv_rms)
                            : (vals[u][c] * inv_rms);
                        float wt = IS_BF16 ? bf16_bits_to_f32(uw[c]) : fp16_bits_to_f32(uw[c]);
                        float ov = norm * wt;
                        uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float ov = vals[u][c] * inv_rms;
                        uo[c] = IS_BF16 ? f32_to_bf16_bits(ov) : f32_to_fp16_bits(ov);
                    }
                }
                int4 out_v;
                memcpy(&out_v, uo, 16);
                y8[y_row_off + vi] = out_v;
            }
        }
        __syncthreads();
    }
}

template <int UNROLL>
__global__ void k_rms_norm_f32_vec4_strided(
    const float4* __restrict__ x4,
    const float4* __restrict__ w4,
    float4* __restrict__ y4,
    FastStridedDesc outer_desc,
    int64_t rows, int64_t hidden, float eps
) {
    __shared__ float s_buf[16];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int64_t n_vec = hidden >> 2;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_row_off = strided_offset(row, outer_desc) >> 2;
        const int64_t y_row_off = row * n_vec;
        float4 vals[UNROLL];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                float4 vx = x4[x_row_off + vi];
                vals[u] = vx;
                sq += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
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
        const float inv_rms = s_inv;
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int64_t vi = static_cast<int64_t>(tid) + static_cast<int64_t>(u) * blockDim.x;
            if (vi < n_vec) {
                float4 vx = vals[u];
                float4 ov = make_float4(vx.x * inv_rms, vx.y * inv_rms, vx.z * inv_rms, vx.w * inv_rms);
                if (w4) {
                    float4 wt = w4[vi];
                    ov.x *= wt.x; ov.y *= wt.y; ov.z *= wt.z; ov.w *= wt.w;
                }
                y4[y_row_off + vi] = ov;
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool ROUND_BEFORE_WEIGHT, bool UNIT_INNER>
__global__ void k_rms_norm_warp_strided(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    void* __restrict__ y,
    FastStridedDesc outer_desc,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride,
    float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const int per = static_cast<int>((hidden + 31) >> 5);
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const int64_t y_base = row * hidden;
        float cache[16];
        float sq = 0.0f;
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            float v = 0.0f;
            if (j < hidden) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                v = load_elem_f32<DTYPE>(x, xi);
            }
            cache[i] = v;
            sq += v * v;
        }
        sq = warp_allsum_f32(sq);
        float inv_rms = ::rsqrtf(sq / static_cast<float>(hidden) + eps);
        for (int i = 0; i < per; ++i) {
            int j = lane + (i << 5);
            if (j < hidden) {
                float norm = ROUND_BEFORE_WEIGHT ? round_norm_elem<DTYPE>(cache[i] * inv_rms) : (cache[i] * inv_rms);
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j * w_stride)) : norm;
                store_elem_f32<DTYPE>(y, y_base + j, out_v);
            }
        }
    }
}

template <int DTYPE, bool CACHE_REGS, bool ROUND_BEFORE_WEIGHT, bool UNIT_INNER>
__global__ void k_rms_norm_block_strided(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    void* __restrict__ y,
    FastStridedDesc outer_desc,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride,
    float eps
) {
    __shared__ float s_buf[8];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t x_base = strided_offset(row, outer_desc);
        const int64_t y_base = row * hidden;
        float cache[CACHE_REGS ? 8 : 1];
        float sq = 0.0f;
        if constexpr (CACHE_REGS) {
            int k = 0;
            for (int64_t j = tid; j < hidden; j += blockDim.x, ++k) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                float v = load_elem_f32<DTYPE>(x, xi);
                cache[k] = v;
                sq += v * v;
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                float v = load_elem_f32<DTYPE>(x, xi);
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
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j * w_stride)) : norm;
                store_elem_f32<DTYPE>(y, y_base + j, out_v);
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                int64_t xi = UNIT_INNER ? (x_base + j) : (x_base + j * x_inner_stride);
                float v = load_elem_f32<DTYPE>(x, xi);
                float norm = ROUND_BEFORE_WEIGHT ? round_norm_elem<DTYPE>(v * inv_rms) : (v * inv_rms);
                float out_v = weight ? (norm * load_elem_f32<DTYPE>(weight, j * w_stride)) : norm;
                store_elem_f32<DTYPE>(y, y_base + j, out_v);
            }
        }
        __syncthreads();
    }
}

template <int DTYPE, bool ROUND_BEFORE_WEIGHT>
static void dispatch_rms_norm_strided_impl(
    const void* x, const void* weight, void* y,
    const FastStridedLayout& outer_layout,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride,
    float eps
) {
    FastStridedDesc outer_desc = make_strided_desc(outer_layout, rows);
    const bool unit_inner = (x_inner_stride == 1);
    const bool unit_weight = (!weight || w_stride == 1);
    if (unit_inner && unit_weight) {
        const bool aligned = is_aligned16(x) && is_aligned16(y)
            && (!weight || is_aligned16(weight));
        if constexpr (DTYPE == 1 || DTYPE == 2) {
            if (aligned && (hidden & 7) == 0 && norm_outer_strides_aligned(outer_layout, 8)) {
                if (hidden <= 64) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 31) / 32, 65535));
                    k_rms_norm_16f_subwarp_vec8<DTYPE, ROUND_BEFORE_WEIGHT, 8><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), nullptr, outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden <= 128) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 15) / 16, 65535));
                    k_rms_norm_16f_subwarp_vec8<DTYPE, ROUND_BEFORE_WEIGHT, 16><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), nullptr, outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden <= 256) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
                    k_rms_norm_16f_subwarp_vec8<DTYPE, ROUND_BEFORE_WEIGHT, 32><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), nullptr, outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden >= 512 && hidden <= 8192) {
                    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
                    if (hidden <= 2048) {
                        k_rms_norm_16f_vec8_strided<DTYPE, ROUND_BEFORE_WEIGHT, 1><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const int4*>(x), static_cast<const int4*>(weight),
                            static_cast<int4*>(y), outer_desc, rows, hidden, eps);
                        return;
                    }
                    if (hidden <= 4096) {
                        k_rms_norm_16f_vec8_strided<DTYPE, ROUND_BEFORE_WEIGHT, 1><<<blocks, 512, 0, fast_ops_stream()>>>(
                            static_cast<const int4*>(x), static_cast<const int4*>(weight),
                            static_cast<int4*>(y), outer_desc, rows, hidden, eps);
                        return;
                    }
                    k_rms_norm_16f_vec8_strided<DTYPE, ROUND_BEFORE_WEIGHT, 2><<<blocks, 512, 0, fast_ops_stream()>>>(
                        static_cast<const int4*>(x), static_cast<const int4*>(weight),
                        static_cast<int4*>(y), outer_desc, rows, hidden, eps);
                    return;
                }
            }
        } else {
            if (aligned && (hidden & 3) == 0 && norm_outer_strides_aligned(outer_layout, 4)) {
                if (hidden <= 64) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 15) / 16, 65535));
                    k_rms_norm_f32_subwarp_vec4<16><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<float4*>(y), nullptr, outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden <= 128) {
                    int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
                    k_rms_norm_f32_subwarp_vec4<32><<<blocks, 256, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<float4*>(y), nullptr, outer_desc, rows, hidden, eps);
                    return;
                }
                if (hidden >= 512 && hidden <= 4096) {
                    int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
                    if (hidden <= 1024) {
                        k_rms_norm_f32_vec4_strided<1><<<blocks, 256, 0, fast_ops_stream()>>>(
                            static_cast<const float4*>(x), static_cast<const float4*>(weight),
                            static_cast<float4*>(y), outer_desc, rows, hidden, eps);
                        return;
                    }
                    if (hidden <= 2048) {
                        k_rms_norm_f32_vec4_strided<1><<<blocks, 512, 0, fast_ops_stream()>>>(
                            static_cast<const float4*>(x), static_cast<const float4*>(weight),
                            static_cast<float4*>(y), outer_desc, rows, hidden, eps);
                        return;
                    }
                    k_rms_norm_f32_vec4_strided<2><<<blocks, 512, 0, fast_ops_stream()>>>(
                        static_cast<const float4*>(x), static_cast<const float4*>(weight),
                        static_cast<float4*>(y), outer_desc, rows, hidden, eps);
                    return;
                }
            }
        }
    }
    if (hidden <= 128) {
        int wpb = (rows <= 8) ? 1 : ((rows <= 32) ? 4 : 8);
        int threads = wpb * 32;
        int blocks = static_cast<int>(std::min<int64_t>((rows + wpb - 1) / wpb, 65535));
        if (unit_inner) {
            k_rms_norm_warp_strided<DTYPE, ROUND_BEFORE_WEIGHT, true><<<blocks, threads, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, 1, w_stride, eps);
        } else {
            k_rms_norm_warp_strided<DTYPE, ROUND_BEFORE_WEIGHT, false><<<blocks, threads, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, x_inner_stride, w_stride, eps);
        }
    } else if (hidden <= 512 && rows >= 32) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if (unit_inner) {
            k_rms_norm_warp_strided<DTYPE, ROUND_BEFORE_WEIGHT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, 1, w_stride, eps);
        } else {
            k_rms_norm_warp_strided<DTYPE, ROUND_BEFORE_WEIGHT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, x_inner_stride, w_stride, eps);
        }
    } else if (hidden <= 2048) {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (unit_inner) {
            k_rms_norm_block_strided<DTYPE, true, ROUND_BEFORE_WEIGHT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, 1, w_stride, eps);
        } else {
            k_rms_norm_block_strided<DTYPE, true, ROUND_BEFORE_WEIGHT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, x_inner_stride, w_stride, eps);
        }
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        if (unit_inner) {
            k_rms_norm_block_strided<DTYPE, false, ROUND_BEFORE_WEIGHT, true><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, 1, w_stride, eps);
        } else {
            k_rms_norm_block_strided<DTYPE, false, ROUND_BEFORE_WEIGHT, false><<<blocks, 256, 0, fast_ops_stream()>>>(
                x, weight, y, outer_desc, rows, hidden, x_inner_stride, w_stride, eps);
        }
    }
}

// ---- Fast SiLU (f32 / f16 / bf16 with FP32 opmath) ----
__device__ __forceinline__ float silu_f32(float v) {
    return v / (1.0f + ::expf(-v));
}

template <bool IS_BF16>
__global__ void k_silu_16f_vec8(
    const uint4* __restrict__ x, uint4* __restrict__ y, int64_t n_vec
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 pack = x[i];
        uint16_t bits[8];
        memcpy(bits, &pack, 16);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float v = IS_BF16 ? bf16_bits_to_f32(bits[c]) : fp16_bits_to_f32(bits[c]);
            float out = silu_f32(v);
            bits[c] = IS_BF16 ? f32_to_bf16_bits(out) : f32_to_fp16_bits(out);
        }
        memcpy(&pack, bits, 16);
        y[i] = pack;
    }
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

// ---- Fast O(L) CumMax / CumMin (uses unified cumminmax_combine from common.cuh) ----

// Sub-warp 128-bit vec4 cummax/cummin for FP32 rows with width <= 64 (16 lanes/row -> 2 rows/warp).
template <int IS_MIN>
__global__ __launch_bounds__(256) void k_cumminmax_subwarp_f32_vec4(
    const float4* __restrict__ xp4,
    float4* __restrict__ vp4,
    longlong2* __restrict__ ip2,
    int64_t rows, int64_t w4
) {
    const int sub_id = threadIdx.x >> 4;
    const int sub_lane = threadIdx.x & 15;
    const int spb = blockDim.x >> 4;
    const int64_t total_s = static_cast<int64_t>(gridDim.x) * spb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * spb + sub_id; row < rows; row += total_s) {
        bool active = sub_lane < w4;
        float fv[4];
        int32_t fi[4];
        if (active) {
            float4 raw = xp4[row * w4 + sub_lane];
            fv[0] = raw.x; fv[1] = raw.y; fv[2] = raw.z; fv[3] = raw.w;
            int32_t base_c = sub_lane << 2;
            fi[0] = base_c;
            cumminmax_combine<IS_MIN>(fv[0], fi[0], fv[1], base_c + 1, fv[1], fi[1]);
            cumminmax_combine<IS_MIN>(fv[1], fi[1], fv[2], base_c + 2, fv[2], fi[2]);
            cumminmax_combine<IS_MIN>(fv[2], fi[2], fv[3], base_c + 3, fv[3], fi[3]);
        } else {
            fv[3] = IS_MIN ? CUDART_INF_F : -CUDART_INF_F;
            fi[3] = static_cast<int32_t>(w4 << 2);
        }
        float tv = fv[3];
        int32_t ti = fi[3];
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            float pv = __shfl_up_sync(0xffffffffu, tv, d, 16);
            int32_t pi = __shfl_up_sync(0xffffffffu, ti, d, 16);
            if (sub_lane >= d) cumminmax_combine<IS_MIN>(pv, pi, tv, ti, tv, ti);
        }
        float excl_v = __shfl_up_sync(0xffffffffu, tv, 1, 16);
        int32_t excl_i = __shfl_up_sync(0xffffffffu, ti, 1, 16);
        if (active) {
            if (sub_lane > 0) {
                cumminmax_combine<IS_MIN>(excl_v, excl_i, fv[0], fi[0], fv[0], fi[0]);
                cumminmax_combine<IS_MIN>(excl_v, excl_i, fv[1], fi[1], fv[1], fi[1]);
                cumminmax_combine<IS_MIN>(excl_v, excl_i, fv[2], fi[2], fv[2], fi[2]);
                cumminmax_combine<IS_MIN>(excl_v, excl_i, fv[3], fi[3], fv[3], fi[3]);
            }
            vp4[row * w4 + sub_lane] = make_float4(fv[0], fv[1], fv[2], fv[3]);
            int64_t ibase = (row * w4 + sub_lane) << 1;
            ip2[ibase + 0] = make_longlong2(fi[0], fi[1]);
            ip2[ibase + 1] = make_longlong2(fi[2], fi[3]);
        }
    }
}

// Full-warp 128-bit vec4 cummax/cummin for aligned FP32 rows (128 elems/tile, width <= INT32_MAX).
template <int IS_MIN>
__global__ __launch_bounds__(256) void k_cumminmax_warp_f32_vec4(
    const float4* __restrict__ xp4,
    float4* __restrict__ vp4,
    longlong2* __restrict__ ip2,
    int64_t rows, int64_t w4
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const int64_t row_base = row * w4;
        bool has_carry = false;
        float carry_v = 0.0f;
        int32_t carry_i = 0;
        for (int64_t tile = 0; tile < w4; tile += 32) {
            int64_t col = tile + lane;
            bool active = col < w4;
            float fv[4];
            int32_t fi[4];
            if (active) {
                float4 raw = xp4[row_base + col];
                fv[0] = raw.x; fv[1] = raw.y; fv[2] = raw.z; fv[3] = raw.w;
                int32_t base_c = static_cast<int32_t>(col << 2);
                fi[0] = base_c;
                cumminmax_combine<IS_MIN>(fv[0], fi[0], fv[1], base_c + 1, fv[1], fi[1]);
                cumminmax_combine<IS_MIN>(fv[1], fi[1], fv[2], base_c + 2, fv[2], fi[2]);
                cumminmax_combine<IS_MIN>(fv[2], fi[2], fv[3], base_c + 3, fv[3], fi[3]);
            } else {
                fv[3] = IS_MIN ? CUDART_INF_F : -CUDART_INF_F;
                fi[3] = static_cast<int32_t>(w4 << 2);
            }
            float tv = fv[3];
            int32_t ti = fi[3];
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
                    cumminmax_combine<IS_MIN>(pref_v, pref_i, fv[0], fi[0], fv[0], fi[0]);
                    cumminmax_combine<IS_MIN>(pref_v, pref_i, fv[1], fi[1], fv[1], fi[1]);
                    cumminmax_combine<IS_MIN>(pref_v, pref_i, fv[2], fi[2], fv[2], fi[2]);
                    cumminmax_combine<IS_MIN>(pref_v, pref_i, fv[3], fi[3], fv[3], fi[3]);
                }
                vp4[row_base + col] = make_float4(fv[0], fv[1], fv[2], fv[3]);
                int64_t ibase = (row_base + col) << 1;
                ip2[ibase + 0] = make_longlong2(fi[0], fi[1]);
                ip2[ibase + 1] = make_longlong2(fi[2], fi[3]);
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

template <int IS_MIN>
__global__ __launch_bounds__(256) void k_cumminmax_warp_f32(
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

// ---- Fast 3D Cross Product (coalesced shared-memory tile + FastDivmod strided) ----
__global__ __launch_bounds__(256) void k_cross_inner1_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    int64_t outer
) {
    __shared__ float sa[768];
    __shared__ float sb[768];
    const int tid = threadIdx.x;
    const int64_t n_tiles = (outer + 255) >> 8;
    for (int64_t tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int64_t vec_base = tile << 8;
        const int64_t rem_vec = outer - vec_base;
        const int n_vec = static_cast<int>(rem_vec < 256 ? rem_vec : 256);
        const int n_elem = n_vec * 3;
        const int64_t elem_base = vec_base * 3;
        for (int j = tid; j < n_elem; j += 256) {
            sa[j] = a[elem_base + j];
            sb[j] = b[elem_base + j];
        }
        __syncthreads();
        if (tid < n_vec) {
            const int t3 = tid * 3;
            float a0 = sa[t3], a1 = sa[t3 + 1], a2 = sa[t3 + 2];
            float b0 = sb[t3], b1 = sb[t3 + 1], b2 = sb[t3 + 2];
            sa[t3]     = a1 * b2 - a2 * b1;
            sa[t3 + 1] = a2 * b0 - a0 * b2;
            sa[t3 + 2] = a0 * b1 - a1 * b0;
        }
        __syncthreads();
        for (int j = tid; j < n_elem; j += 256) {
            out[elem_base + j] = sa[j];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void k_cross_strided_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    int64_t outer, int64_t inner, FastDivmod inner_dm, int use_u32
) {
    const int64_t total = outer * inner;
    if (use_u32) {
        const uint32_t tot32 = static_cast<uint32_t>(total);
        for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < tot32;
             idx += gridDim.x * blockDim.x) {
            uint32_t ii = 0u;
            uint32_t o = fast_divmod_u32(idx, inner_dm, ii);
            int64_t base = static_cast<int64_t>(o) * 3 * inner + static_cast<int64_t>(ii);
            float a0 = a[base], a1 = a[base + inner], a2 = a[base + 2 * inner];
            float b0 = b[base], b1 = b[base + inner], b2 = b[base + 2 * inner];
            out[base]             = a1 * b2 - a2 * b1;
            out[base + inner]     = a2 * b0 - a0 * b2;
            out[base + 2 * inner] = a0 * b1 - a1 * b0;
        }
        return;
    }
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
// Keep both operands in integer representation, including NaN payloads.
template <typename T, typename Mask>
__global__ void k_where_vec(
    const Mask* __restrict__ cond, const uint4* __restrict__ a,
    const uint4* __restrict__ b, uint4* __restrict__ out, int64_t n_vec
) {
    constexpr int count = 16 / sizeof(T);
    static_assert(sizeof(Mask) == count, "one condition byte per element");
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        Mask mask = cond[i];
        uint4 left = a[i], right = b[i];
        uint8_t flags[count];
        T x[count], y[count];
        memcpy(flags, &mask, count);
        memcpy(x, &left, 16);
        memcpy(y, &right, 16);
        #pragma unroll
        for (int j = 0; j < count; ++j)
            x[j] = flags[j] ? x[j] : y[j];
        memcpy(&left, x, 16);
        out[i] = left;
    }
}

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

void cuda_fast_add_layer_norm(
    const void* x, const void* residual, const void* weight, const void* bias,
    void* y, int64_t rows, int64_t hidden, float eps, int dtype_id
) {
    ResidualNormRows layout(residual);
    if (dtype_id == 0) dispatch_layer_norm<0>(x, weight, bias, y, rows, hidden, eps, layout);
    else if (dtype_id == 1) dispatch_layer_norm<1>(x, weight, bias, y, rows, hidden, eps, layout);
    else if (dtype_id == 2) dispatch_layer_norm<2>(x, weight, bias, y, rows, hidden, eps, layout);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_layer_norm_strided(
    const void* x, const void* weight, const void* bias, void* y,
    FastStridedLayout outer_layout,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride, int64_t b_stride,
    float eps, int dtype_id
) {
    if (rows <= 0 || hidden <= 0) return;
    if (dtype_id == 0) {
        dispatch_layer_norm_strided<0>(x, weight, bias, y, outer_layout, rows, hidden,
            x_inner_stride, w_stride, b_stride, eps);
    } else if (dtype_id == 1) {
        dispatch_layer_norm_strided<1>(x, weight, bias, y, outer_layout, rows, hidden,
            x_inner_stride, w_stride, b_stride, eps);
    } else if (dtype_id == 2) {
        dispatch_layer_norm_strided<2>(x, weight, bias, y, outer_layout, rows, hidden,
            x_inner_stride, w_stride, b_stride, eps);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_rms_norm(
    const void* x, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id,
    int round_before_weight
) {
    if (rows <= 0 || hidden <= 0) return;
    if (dtype_id == 0) {
        dispatch_rms_norm_impl<0, false, false>(x, nullptr, weight, y, rows, hidden, eps);
    } else if (dtype_id == 1) {
        if (round_before_weight) dispatch_rms_norm_impl<1, false, true>(x, nullptr, weight, y, rows, hidden, eps);
        else dispatch_rms_norm_impl<1, false, false>(x, nullptr, weight, y, rows, hidden, eps);
    } else if (dtype_id == 2) {
        if (round_before_weight) dispatch_rms_norm_impl<2, false, true>(x, nullptr, weight, y, rows, hidden, eps);
        else dispatch_rms_norm_impl<2, false, false>(x, nullptr, weight, y, rows, hidden, eps);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_rms_norm_strided(
    const void* x, const void* weight, void* y,
    FastStridedLayout outer_layout,
    int64_t rows, int64_t hidden,
    int64_t x_inner_stride, int64_t w_stride,
    float eps, int dtype_id,
    int round_before_weight
) {
    if (rows <= 0 || hidden <= 0) return;
    if (dtype_id == 0) {
        dispatch_rms_norm_strided_impl<0, false>(x, weight, y, outer_layout, rows, hidden,
            x_inner_stride, w_stride, eps);
    } else if (dtype_id == 1) {
        if (round_before_weight) {
            dispatch_rms_norm_strided_impl<1, true>(x, weight, y, outer_layout, rows, hidden,
                x_inner_stride, w_stride, eps);
        } else {
            dispatch_rms_norm_strided_impl<1, false>(x, weight, y, outer_layout, rows, hidden,
                x_inner_stride, w_stride, eps);
        }
    } else if (dtype_id == 2) {
        if (round_before_weight) {
            dispatch_rms_norm_strided_impl<2, true>(x, weight, y, outer_layout, rows, hidden,
                x_inner_stride, w_stride, eps);
        } else {
            dispatch_rms_norm_strided_impl<2, false>(x, weight, y, outer_layout, rows, hidden,
                x_inner_stride, w_stride, eps);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_add_rms_norm(
    const void* a, const void* b, const void* weight, void* y,
    int64_t rows, int64_t hidden, float eps, int dtype_id,
    int round_before_weight
) {
    if (rows <= 0 || hidden <= 0) return;
    if (dtype_id == 0) {
        dispatch_rms_norm_impl<0, true, false>(a, b, weight, y, rows, hidden, eps);
    } else if (dtype_id == 1) {
        if (round_before_weight) dispatch_rms_norm_impl<1, true, true>(a, b, weight, y, rows, hidden, eps);
        else dispatch_rms_norm_impl<1, true, false>(a, b, weight, y, rows, hidden, eps);
    } else if (dtype_id == 2) {
        if (round_before_weight) dispatch_rms_norm_impl<2, true, true>(a, b, weight, y, rows, hidden, eps);
        else dispatch_rms_norm_impl<2, true, false>(a, b, weight, y, rows, hidden, eps);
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
        if (is_aligned16(x) && is_aligned16(y) && (n & 7) == 0) {
            k_silu_16f_vec8<false><<<grid_blocks(n / 8), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(x), static_cast<uint4*>(y), n / 8);
        } else if (aligned4 && (n & 1) == 0) {
            int64_t n2 = n >> 1;
            k_silu_16f_vec2<false><<<grid_blocks(n2), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), n2);
        } else {
            k_silu_16f_scalar<false><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), n);
        }
    } else if (dtype_id == 2) {
        if (is_aligned16(x) && is_aligned16(y) && (n & 7) == 0) {
            k_silu_16f_vec8<true><<<grid_blocks(n / 8), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint4*>(x), static_cast<uint4*>(y), n / 8);
        } else if (aligned4 && (n & 1) == 0) {
            int64_t n2 = n >> 1;
            k_silu_16f_vec2<true><<<grid_blocks(n2), 256, 0, fast_ops_stream()>>>(
                static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), n2);
        } else {
            k_silu_16f_scalar<true><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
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
        if ((dim_size & 3) == 0 && dim_size <= INT32_MAX
                && is_aligned16(x) && is_aligned16(vals) && is_aligned16(idxs)) {
            const int64_t w4 = dim_size >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            float4* v4 = reinterpret_cast<float4*>(vals);
            longlong2* i2 = reinterpret_cast<longlong2*>(idxs);
            if (w4 <= 16) {
                int blocks = static_cast<int>(std::min<int64_t>((outer + 15) / 16, 65535));
                if (is_min) k_cumminmax_subwarp_f32_vec4<1><<<blocks, 256, 0, fast_ops_stream()>>>(x4, v4, i2, outer, w4);
                else        k_cumminmax_subwarp_f32_vec4<0><<<blocks, 256, 0, fast_ops_stream()>>>(x4, v4, i2, outer, w4);
            } else {
                int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
                if (is_min) k_cumminmax_warp_f32_vec4<1><<<blocks, 256, 0, fast_ops_stream()>>>(x4, v4, i2, outer, w4);
                else        k_cumminmax_warp_f32_vec4<0><<<blocks, 256, 0, fast_ops_stream()>>>(x4, v4, i2, outer, w4);
            }
            checkCudaErrors(cudaGetLastError());
            return;
        }
        int blocks = static_cast<int>(std::min<int64_t>((outer + 7) / 8, 65535));
        if (blocks < 1) blocks = 1;
        if (is_min) {
            k_cumminmax_warp_f32<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size);
        } else {
            k_cumminmax_warp_f32<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size);
        }
    } else {
        int blocks = grid_blocks(outer * inner);
        if (is_min) {
            k_cumminmax_strided_f32<1><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size, inner);
        } else {
            k_cumminmax_strided_f32<0><<<blocks, 256, 0, fast_ops_stream()>>>(x, vals, idxs, outer, dim_size, inner);
        }
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_histc_f32(
    const float* x, float* out,
    int64_t n, int64_t bins, float min_val, float max_val
) {
    if (bins <= 0) return;
    checkCudaErrors(cudaMemsetAsync(out, 0, static_cast<size_t>(bins) * sizeof(float), fast_ops_stream()));
    if (n <= 0 || !(max_val > min_val)) return;
    float inv_bin_len = static_cast<float>(static_cast<double>(bins) / (static_cast<double>(max_val) - static_cast<double>(min_val)));
    if (bins <= 4096) {
        int blocks = static_cast<int>(std::min<int64_t>(grid_blocks(n, 256), 256));
        size_t smem = static_cast<size_t>(bins) * sizeof(float);
        k_histc_smem_f32<<<blocks, 256, smem, fast_ops_stream()>>>(
            x, out, n, static_cast<int>(bins), min_val, max_val, inv_bin_len);
    } else {
        k_histc_global_f32<<<grid_blocks(n, 256), 256, 0, fast_ops_stream()>>>(
            x, out, n, bins, min_val, max_val, inv_bin_len);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_cross_f32(
    const float* a, const float* b, float* out,
    int64_t outer, int64_t inner
) {
    if (outer <= 0 || inner <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    if (inner == 1) {
        k_cross_inner1_f32<<<grid_blocks(outer), 256, 0, stream>>>(a, b, out, outer);
    } else {
        int64_t total = outer * inner;
        bool u32 = (total <= 0x7fffffffLL && inner >= 1 && inner <= 0x7fffffffLL);
        FastDivmod dm = u32 ? make_fast_divmod(static_cast<uint32_t>(inner)) : FastDivmod{1u, 0u, 0u};
        k_cross_strided_f32<<<grid_blocks(total), 256, 0, stream>>>(a, b, out, outer, inner, dm, u32 ? 1 : 0);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_dot_f32(
    const float* a, const float* b, float* out, float* part_buf,
    int64_t n, int n_blocks
) {
    if (n <= 0 || n_blocks <= 0) return;
    k_dot_stage1_f32<<<n_blocks, 256, 0, fast_ops_stream()>>>(a, b, part_buf, n);
    k_dot_stage2<0><<<1, 256, 0, fast_ops_stream()>>>(part_buf, out, n_blocks);
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_dot_16f(
    const void* a, const void* b, void* out, float* part_buf,
    int64_t n, int n_blocks, int is_bf16
) {
    if (n <= 0 || n_blocks <= 0) return;
    if (is_bf16) {
        k_dot_stage1_16f<true><<<n_blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), part_buf, n);
        k_dot_stage2<2><<<1, 256, 0, fast_ops_stream()>>>(part_buf, out, n_blocks);
    } else {
        k_dot_stage1_16f<false><<<n_blocks, 256, 0, fast_ops_stream()>>>(
            static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), part_buf, n);
        k_dot_stage2<1><<<1, 256, 0, fast_ops_stream()>>>(part_buf, out, n_blocks);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_where(
    const uint8_t* cond, const void* a, const void* b, void* out,
    int64_t n, int elem_bytes
) {
    if (n <= 0) return;
    const bool aligned = is_aligned16(a) && is_aligned16(b) && is_aligned16(out);
    auto launch = [&](auto value, auto mask) {
        using T = decltype(value);
        using Mask = decltype(mask);
        constexpr int count = 16 / sizeof(T);
        if (aligned && n % count == 0 && (reinterpret_cast<uintptr_t>(cond) & (count - 1)) == 0) {
            k_where_vec<T, Mask><<<grid_blocks(n / count), 256, 0, fast_ops_stream()>>>(
                reinterpret_cast<const Mask*>(cond), static_cast<const uint4*>(a),
                static_cast<const uint4*>(b), static_cast<uint4*>(out), n / count);
        } else {
            k_where_contig<T><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
                cond, static_cast<const T*>(a), static_cast<const T*>(b), static_cast<T*>(out), n);
        }
    };
    switch (elem_bytes) {
        case 1: launch(uint8_t{}, uint4{}); break;
        case 2: launch(uint16_t{}, uint64_t{}); break;
        case 4: launch(uint32_t{}, uint32_t{}); break;
        case 8:
            // Two selections per vector cost more than the scalar 64-bit loads.
            k_where_contig<uint64_t><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(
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
    k_arange_i64<<<blocks, threads, 0, fast_ops_stream()>>>(out, start, step, n);
    checkCudaErrors(cudaGetLastError());
}


namespace {

// ---- Precompiled In-Place Scalar Slice Fill ----
struct SliceFillArgs {
    int64_t strides[8];
    int64_t lens[8];
    int64_t steps[8];
    int64_t base_offset;
    int64_t total;
    int rank;
};

template <typename T>
__global__ void k_slice_fill_1d(T* __restrict__ dst, int64_t base, int64_t step_stride, int64_t len, T val) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < len;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[base + i * step_stride] = val;
    }
}

template <typename T>
__global__ void k_slice_fill_2d(
    T* __restrict__ dst, int64_t base,
    int64_t s0, int64_t s1, int64_t len1, int64_t total, T val
) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t r = idx / len1;
        int64_t c = idx - r * len1;
        dst[base + r * s0 + c * s1] = val;
    }
}

template <typename T>
__global__ void k_slice_fill_nd(T* __restrict__ dst, SliceFillArgs args, T val) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < args.total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rem = idx;
        int64_t off = args.base_offset;
        for (int d = args.rank - 1; d >= 0; --d) {
            int64_t ln = args.lens[d];
            int64_t q = rem / ln;
            int64_t c = rem - q * ln;
            off += c * args.steps[d] * args.strides[d];
            rem = q;
        }
        dst[off] = val;
    }
}

template <typename T>
static void launch_slice_fill_t(T* dst, const SliceFillArgs& args, T val) {
    if (args.total <= 0) return;
    int blocks = grid_blocks(args.total);
    if (args.rank == 0) {
        k_slice_fill_1d<T><<<1, 1, 0, fast_ops_stream()>>>(dst, args.base_offset, 1, 1, val);
    } else if (args.rank == 1) {
        k_slice_fill_1d<T><<<blocks, 256, 0, fast_ops_stream()>>>(
            dst, args.base_offset, args.steps[0] * args.strides[0], args.lens[0], val);
    } else if (args.rank == 2) {
        k_slice_fill_2d<T><<<blocks, 256, 0, fast_ops_stream()>>>(
            dst, args.base_offset,
            args.steps[0] * args.strides[0], args.steps[1] * args.strides[1],
            args.lens[1], args.total, val);
    } else {
        k_slice_fill_nd<T><<<blocks, 256, 0, fast_ops_stream()>>>(dst, args, val);
    }
}

static inline uint16_t host_f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline uint16_t host_f32_to_bf16_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}


} // namespace

void cuda_fast_slice_fill(
    void* dst, const int64_t* dst_strides, const int64_t* starts,
    const int64_t* lens, const int64_t* steps, int rank,
    double fill_val, int dtype_id
) {
    if (rank < 1 || rank > 8) return;
    SliceFillArgs args{};
    args.base_offset = 0;
    args.total = 1;
    args.rank = 0;
    for (int d = 0; d < rank; ++d) {
        if (lens[d] <= 0) return;
        args.base_offset += starts[d] * dst_strides[d];
        if (lens[d] > 1) {
            args.strides[args.rank] = dst_strides[d];
            args.lens[args.rank] = lens[d];
            args.steps[args.rank] = steps[d];
            args.total *= lens[d];
            args.rank++;
        }
    }
    switch (dtype_id) {
        case 0: launch_slice_fill_t<float>(static_cast<float*>(dst), args, static_cast<float>(fill_val)); break;
        case 1: launch_slice_fill_t<uint16_t>(static_cast<uint16_t*>(dst), args, host_f32_to_fp16_bits(static_cast<float>(fill_val))); break;
        case 2: launch_slice_fill_t<uint16_t>(static_cast<uint16_t*>(dst), args, host_f32_to_bf16_bits(static_cast<float>(fill_val))); break;
        case 3: launch_slice_fill_t<int32_t>(static_cast<int32_t*>(dst), args, static_cast<int32_t>(fill_val)); break;
        case 4: launch_slice_fill_t<int64_t>(static_cast<int64_t*>(dst), args, static_cast<int64_t>(fill_val)); break;
        case 5: launch_slice_fill_t<uint8_t>(static_cast<uint8_t*>(dst), args, fill_val != 0.0 ? 1u : 0u); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

// ============================================================================
// Basic-slice N-D tensor write (e.g. KV-cache k_cache[:, :, pos:pos+L, :] = k)
// ============================================================================
namespace {

template <typename T>
__global__ void k_slice_write_2d_contig_inner(
    T* __restrict__ dst, const T* __restrict__ src,
    int64_t base_offset, int64_t row_stride, int64_t cols, int64_t total
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < total; i += step) {
        int64_t r = i / cols;
        int64_t c = i - r * cols;
        dst[base_offset + r * row_stride + c] = src[i];
    }
}

template <typename T>
__global__ void k_slice_write_nd(
    T* __restrict__ dst, const T* __restrict__ src, StridedCopyArgs args
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < args.total; i += step) {
        int64_t rem = i;
        int64_t off = args.base_offset;
        #pragma unroll
        for (int d = 7; d >= 0; --d) {
            if (d < args.rank) {
                int64_t l = args.lens[d];
                int64_t q = rem / l;
                int64_t idx = rem - q * l;
                off += idx * args.strides[d];
                rem = q;
            }
        }
        dst[off] = src[i];
    }
}

template <typename T>
static void launch_slice_write_t(void* dst_v, const void* src_v, const StridedCopyArgs& args, cudaStream_t stream) {
    auto* dst = static_cast<T*>(dst_v);
    const auto* src = static_cast<const T*>(src_v);
    int64_t raw_blocks = (args.total + 255) / 256;
    int blocks = raw_blocks > 65535 ? 65535 : (raw_blocks < 1 ? 1 : static_cast<int>(raw_blocks));
    if (args.rank == 2 && args.strides[1] == 1) {
        k_slice_write_2d_contig_inner<T><<<blocks, 256, 0, stream>>>(
            dst, src, args.base_offset, args.strides[0], args.lens[1], args.total);
    } else {
        k_slice_write_nd<T><<<blocks, 256, 0, stream>>>(dst, src, args);
    }
}

static inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_add_overflow(a, b, &out);
}

} // namespace

void cuda_fast_slice_write_nd(
    void* dst, const void* src,
    const int64_t* dst_strides, const int64_t* starts,
    const int64_t* lens, const int64_t* steps,
    int rank, int elem_bytes
) {
    if (rank < 1 || rank > 8) return;
    if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) return;
    StridedCopyArgs args{};
    args.base_offset = 0;
    args.total = 1;
    args.rank = 0;
    for (int d = 0; d < rank; ++d) {
        if (lens[d] <= 0) return;
        int64_t start_off = 0;
        CHECK(checked_mul_i64(starts[d], dst_strides[d], start_off)
              && checked_add_i64(args.base_offset, start_off, args.base_offset))
            << "cuda_fast_slice_write_nd offset overflow";
        if (lens[d] > 1) {
            int64_t eff_stride = 0;
            CHECK(checked_mul_i64(steps[d], dst_strides[d], eff_stride))
                << "cuda_fast_slice_write_nd stride overflow";
            int64_t expected_outer = 0;
            if (args.rank > 0 && checked_mul_i64(eff_stride, lens[d], expected_outer)
                    && args.strides[args.rank - 1] == expected_outer) {
                CHECK(checked_mul_i64(args.lens[args.rank - 1], lens[d], args.lens[args.rank - 1]))
                    << "cuda_fast_slice_write_nd length overflow";
                args.strides[args.rank - 1] = eff_stride;
            } else {
                args.strides[args.rank] = eff_stride;
                args.lens[args.rank] = lens[d];
                args.rank++;
            }
            CHECK(checked_mul_i64(args.total, lens[d], args.total))
                << "cuda_fast_slice_write_nd total elements overflow";
        }
    }
    int64_t base_bytes = 0;
    CHECK(checked_mul_i64(args.base_offset, static_cast<int64_t>(elem_bytes), base_bytes))
        << "cuda_fast_slice_write_nd base byte offset overflow";
    cudaStream_t stream = fast_ops_stream();
    if (args.rank == 0 || (args.rank == 1 && args.strides[0] == 1)) {
        char* dst_p = static_cast<char*>(dst) + base_bytes;
        checkCudaErrors(cudaMemcpyAsync(
            dst_p, src, static_cast<size_t>(args.total) * static_cast<size_t>(elem_bytes),
            cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (args.rank >= 2 && args.strides[args.rank - 1] == 1) {
        int64_t inner_bytes = 0;
        const bool inner_ok = checked_mul_i64(
            args.lens[args.rank - 1], static_cast<int64_t>(elem_bytes), inner_bytes);
        char* aligned_dst = static_cast<char*>(dst) + base_bytes;
        bool vec16 = inner_ok && (inner_bytes % 16 == 0)
            && (reinterpret_cast<uintptr_t>(aligned_dst) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(src) % 16 == 0);
        if (vec16) {
            for (int d = 0; d < args.rank - 1; ++d) {
                int64_t stride_bytes = 0;
                if (!checked_mul_i64(args.strides[d], static_cast<int64_t>(elem_bytes), stride_bytes)
                        || (stride_bytes % 16 != 0)) {
                    vec16 = false;
                    break;
                }
            }
        }
        if (vec16) {
            StridedCopyArgs vargs = args;
            int scale = 16 / elem_bytes;
            // Start from `aligned_dst` with base_offset == 0 so an unaligned
            // destination view whose `dst + base_offset * elem_bytes` is 16B-aligned
            // writes at the exact target offset instead of truncating base_offset / scale.
            vargs.base_offset = 0;
            vargs.lens[vargs.rank - 1] /= scale;
            for (int d = 0; d < vargs.rank - 1; ++d) vargs.strides[d] /= scale;
            vargs.total /= scale;
            g_test_slice_write_vec16_count.fetch_add(1, std::memory_order_relaxed);
            launch_slice_write_t<uint4>(aligned_dst, src, vargs, stream);
            checkCudaErrors(cudaGetLastError());
            return;
        }
    }
    switch (elem_bytes) {
        case 1: launch_slice_write_t<uint8_t>(dst, src, args, stream); break;
        case 2: launch_slice_write_t<uint16_t>(dst, src, args, stream); break;
        case 4: launch_slice_write_t<uint32_t>(dst, src, args, stream); break;
        case 8: launch_slice_write_t<uint64_t>(dst, src, args, stream); break;
        default: break;
    }
    checkCudaErrors(cudaGetLastError());
}

uint64_t cuda_fast_ops_test_slice_write_vec16_count() {
    return g_test_slice_write_vec16_count.load(std::memory_order_acquire);
}

// ============================================================================
// Fused SwiGLU silu(x) * y (FP32 opmath for f32/f16/bf16; optional intermediate
// FP16/BF16 SiLU boundary rounding for F.silu(x) * y fusion)
// ============================================================================
template <int DTYPE, bool ROUND_SILU>
__global__ void k_silu_mul_scalar(
    const void* __restrict__ xp, const void* __restrict__ yp, void* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float vx = load_elem_f32<DTYPE>(xp, i);
        float vy = load_elem_f32<DTYPE>(yp, i);
        float s = silu_f32(vx);
        if constexpr (ROUND_SILU && DTYPE == 1) {
            s = fp16_bits_to_f32(f32_to_fp16_bits(s));
        } else if constexpr (ROUND_SILU && DTYPE == 2) {
            s = bf16_bits_to_f32(f32_to_bf16_bits(s));
        }
        store_elem_f32<DTYPE>(out, i, s * vy);
    }
}

__global__ void k_silu_mul_f32_vec4(
    const float4* __restrict__ xp, const float4* __restrict__ yp, float4* __restrict__ out, int64_t n4
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float4 a = xp[i];
        float4 b = yp[i];
        float4 r;
        r.x = silu_f32(a.x) * b.x;
        r.y = silu_f32(a.y) * b.y;
        r.z = silu_f32(a.z) * b.z;
        r.w = silu_f32(a.w) * b.w;
        out[i] = r;
    }
}

template <int IS_BF16, bool ROUND_SILU>
__global__ void k_silu_mul_16f_vec8(
    const int4* __restrict__ xp, const int4* __restrict__ yp, int4* __restrict__ out, int64_t n8
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n8;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int4 ax = xp[i];
        int4 ay = yp[i];
        uint16_t ux[8], uy[8], uo[8];
        memcpy(ux, &ax, 16);
        memcpy(uy, &ay, 16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vx = IS_BF16 ? bf16_bits_to_f32(ux[j]) : fp16_bits_to_f32(ux[j]);
            float vy = IS_BF16 ? bf16_bits_to_f32(uy[j]) : fp16_bits_to_f32(uy[j]);
            float s = silu_f32(vx);
            if constexpr (ROUND_SILU) {
                s = IS_BF16 ? bf16_bits_to_f32(f32_to_bf16_bits(s))
                            : fp16_bits_to_f32(f32_to_fp16_bits(s));
            }
            uo[j] = IS_BF16 ? f32_to_bf16_bits(s * vy) : f32_to_fp16_bits(s * vy);
        }
        int4 res;
        memcpy(&res, uo, 16);
        out[i] = res;
    }
}

template <int DTYPE, bool ROUND_SILU>
static void dispatch_silu_mul_16f(const void* x, const void* y, void* out, int64_t n, uintptr_t align) {
    constexpr int IS_BF16 = (DTYPE == 2) ? 1 : 0;
    if ((n & 7) == 0 && (align & 15u) == 0) {
        int64_t n8 = n >> 3;
        k_silu_mul_16f_vec8<IS_BF16, ROUND_SILU><<<grid_blocks(n8), 256, 0, fast_ops_stream()>>>(
            static_cast<const int4*>(x), static_cast<const int4*>(y),
            static_cast<int4*>(out), n8);
    } else {
        k_silu_mul_scalar<DTYPE, ROUND_SILU><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, y, out, n);
    }
}

void cuda_fast_silu_mul(const void* x, const void* y, void* out, int64_t n, int dtype_id, int round_silu) {
    if (n <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x)
                          | reinterpret_cast<uintptr_t>(y)
                          | reinterpret_cast<uintptr_t>(out);
    if (dtype_id == 0) {
        if ((n & 3) == 0 && (align & 15u) == 0) {
            int64_t n4 = n >> 2;
            k_silu_mul_f32_vec4<<<grid_blocks(n4), 256, 0, fast_ops_stream()>>>(
                static_cast<const float4*>(x), static_cast<const float4*>(y),
                static_cast<float4*>(out), n4);
        } else {
            k_silu_mul_scalar<0, false><<<grid_blocks(n), 256, 0, fast_ops_stream()>>>(x, y, out, n);
        }
    } else if (dtype_id == 1) {
        if (round_silu) dispatch_silu_mul_16f<1, true>(x, y, out, n, align);
        else dispatch_silu_mul_16f<1, false>(x, y, out, n, align);
    } else if (dtype_id == 2) {
        if (round_silu) dispatch_silu_mul_16f<2, true>(x, y, out, n, align);
        else dispatch_silu_mul_16f<2, false>(x, y, out, n, align);
    }
    checkCudaErrors(cudaGetLastError());
}
namespace {
// Keep the two narrow boundaries of the unfused graph. In particular
// silu_f32 divides by the denominator; multiplying by its reciprocal is
// not bit-equivalent. Share expf with the strict SiLU derivative.
template <int DT>
__device__ __forceinline__ float swiglu_round(float v) {
    if constexpr (DT == 2) return bf16_bits_to_f32(f32_to_bf16_bits(v));
    if constexpr (DT == 1) return fp16_bits_to_f32(f32_to_fp16_bits(v));
    return v;
}

template <typename T, int N>
struct alignas(sizeof(T) * N) SwigluPack { T lane[N]; };

template <int DT, typename Pack>
__global__ void k_swiglu_grad(
    const Pack* x, const Pack* y, const Pack* dout, Pack* dx, Pack* dy, int64_t n
) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const Pack a = x[i], b = y[i], d = dout[i];
        Pack gx, gy;
        constexpr int lanes = sizeof(Pack) / sizeof(a.lane[0]);
        #pragma unroll
        for (int j = 0; j < lanes; ++j) {
            const float gate = load_elem_f32<DT>(a.lane, j);
            const float up = load_elem_f32<DT>(b.lane, j);
            const float grad = load_elem_f32<DT>(d.lane, j);
            const float ds = swiglu_round<DT>(__fmul_rn(grad, up));
            const float denom = __fadd_rn(1.f, ::expf(-gate));
            const float s = swiglu_round<DT>(__fdiv_rn(gate, denom));
            // Match silu_grad_eval_f32<1>, including the negative tail.
            const float sig = __fdiv_rn(1.f, denom);
            const float inner = __fadd_rn(1.f, __fmul_rn(gate, __fsub_rn(1.f, sig)));
            const float deriv = gate < -88.f ? 0.f : __fmul_rn(sig, inner);
            store_elem_f32<DT>(gx.lane, j, __fmul_rn(ds, deriv));
            store_elem_f32<DT>(gy.lane, j, __fmul_rn(grad, s));
        }
        dx[i] = gx;
        dy[i] = gy;
    }
}

template <int DT, typename T, int N>
static void launch_swiglu_grad(
    const void* x, const void* y, const void* g, void* dx, void* dy, int64_t n
) {
    using Pack = SwigluPack<T, N>;
    k_swiglu_grad<DT, Pack><<<grid_blocks(n / N), 256, 0, fast_ops_stream()>>>(
        static_cast<const Pack*>(x), static_cast<const Pack*>(y), static_cast<const Pack*>(g),
        static_cast<Pack*>(dx), static_cast<Pack*>(dy), n / N);
}

} // namespace

EXTERN_LIB void cuda_fast_swiglu_grad(
    const void* x, const void* y, const void* g, void* dx, void* dy, int64_t n, int dtype_id
) {
    const bool aligned = is_aligned16(x) && is_aligned16(y) && is_aligned16(g)
        && is_aligned16(dx) && is_aligned16(dy);
    auto launch = [&](auto dt) {
        constexpr int id = decltype(dt)::value;
        using T = typename std::conditional<id == 0, float, uint16_t>::type;
        constexpr int width = 16 / sizeof(T);
        if (aligned && n % width == 0)
            launch_swiglu_grad<id, T, width>(x, y, g, dx, dy, n);
        else
            launch_swiglu_grad<id, T, 1>(x, y, g, dx, dy, n);
    };
    if (dtype_id == 0) launch(std::integral_constant<int, 0>{});
    else if (dtype_id == 1) launch(std::integral_constant<int, 1>{});
    else launch(std::integral_constant<int, 2>{});
    checkCudaErrors(cudaGetLastError());
}

namespace {

__global__ void k_sum_lastdim_warp_f32(
    const float* __restrict__ xp, float* __restrict__ out,
    int64_t rows, int64_t width
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const int64_t total_w = static_cast<int64_t>(gridDim.x) * wpb;
    const bool vec4_ok = ((width & 3) == 0) && is_aligned16(xp);
    const int64_t w4 = width >> 2;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * wpb + wid; row < rows; row += total_w) {
        const float* r = xp + row * width;
        float acc = 0.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            for (int64_t c = lane; c < w4; c += 32) {
                float4 v = __ldg(r4 + c);
                acc += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (int64_t c = lane; c < width; c += 32) {
                acc += __ldg(r + c);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, d);
        }
        if (lane == 0) out[row] = acc;
    }
}

__global__ void k_sum_lastdim_block_f32(
    const float* __restrict__ xp, float* __restrict__ out,
    int64_t rows, int64_t width
) {
    __shared__ float s[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool vec4_ok = ((width & 3) == 0) && is_aligned16(xp);
    const int64_t w4 = width >> 2;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* r = xp + row * width;
        float acc = 0.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(r);
            for (int64_t c = tid; c < w4; c += 256) {
                float4 v = __ldg(r4 + c);
                acc += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (int64_t c = tid; c < width; c += 256) {
                acc += __ldg(r + c);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, d);
        }
        if (lane == 0) s[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, d);
            }
            if (lane == 0) out[row] = v;
        }
        __syncthreads();
    }
}


__device__ __forceinline__ double welford_shfl_down_f64(double v, int delta) {
    int lo = __double2loint(v);
    int hi = __double2hiint(v);
    lo = __shfl_down_sync(0xffffffffu, lo, delta);
    hi = __shfl_down_sync(0xffffffffu, hi, delta);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ void welford_add_f64(
    double& count, double& mean, double& m2, double x
) {
    count += 1.0;
    double delta = x - mean;
    mean += delta / count;
    double delta2 = x - mean;
    m2 += delta * delta2;
}

__device__ __forceinline__ void welford_merge_f64(
    double& cA, double& mA, double& sA,
    double cB, double mB, double sB
) {
    if (cB == 0.0) return;
    if (cA == 0.0) {
        cA = cB;
        mA = mB;
        sA = sB;
        return;
    }
    double c = cA + cB;
    double delta = mB - mA;
    mA += delta * (cB / c);
    sA += sB + delta * delta * (cA * cB / c);
    cA = c;
}

template <int DTYPE>
__device__ __forceinline__ void welford_finalize_store(
    void* out, int64_t row, double mean, double m2, float f_denom, int take_sqrt
) {
    float res;
    if (!::isfinite(mean)) {
        res = CUDART_NAN_F;
    } else if (!(f_denom > 0.0f)) {
        res = (!(m2 > 0.0)) ? CUDART_NAN_F : CUDART_INF_F;
    } else {
        double v = m2 / static_cast<double>(f_denom);
        if (v < 0.0) v = 0.0;
        res = take_sqrt ? static_cast<float>(::sqrt(v)) : static_cast<float>(v);
    }
    store_elem_f32<DTYPE>(out, row, res);
}

// Exact FP64 Welford fallback for rows containing Inf/NaN or extreme magnitudes
// (>1e19) whose FP32 shifted sum-of-squares overflows. Invoked only after all
// fast-path registers are dead so inlining requires zero stack frame / spills.
template <int DTYPE>
__device__ __forceinline__ void welford_row_fallback_warp(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t row, int64_t width, float f_denom, int take_sqrt
) {
    const int lane = threadIdx.x & 31;
    const int64_t base = row * width;
    double count = 0.0, mean = 0.0, m2 = 0.0;
    for (int64_t c = lane; c < width; c += 32) {
        welford_add_f64(count, mean, m2, static_cast<double>(load_elem_f32<DTYPE>(xp, base + c)));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        double cB = welford_shfl_down_f64(count, d);
        double mB = welford_shfl_down_f64(mean, d);
        double sB = welford_shfl_down_f64(m2, d);
        welford_merge_f64(count, mean, m2, cB, mB, sB);
    }
    if (lane == 0) {
        welford_finalize_store<DTYPE>(out, row, mean, m2, f_denom, take_sqrt);
    }
}

template <int DTYPE>
__device__ __forceinline__ void welford_row_fallback_block(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t row, int64_t width, float f_denom, int take_sqrt,
    double* sc, double* sm, double* ss
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t base = row * width;
    double count = 0.0, mean = 0.0, m2 = 0.0;
    for (int64_t c = tid; c < width; c += 256) {
        welford_add_f64(count, mean, m2, static_cast<double>(load_elem_f32<DTYPE>(xp, base + c)));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        double cB = welford_shfl_down_f64(count, d);
        double mB = welford_shfl_down_f64(mean, d);
        double sB = welford_shfl_down_f64(m2, d);
        welford_merge_f64(count, mean, m2, cB, mB, sB);
    }
    if (lane == 0) {
        sc[wid] = count;
        sm[wid] = mean;
        ss[wid] = m2;
    }
    __syncthreads();
    if (wid == 0) {
        double c = (lane < 8) ? sc[lane] : 0.0;
        double m = (lane < 8) ? sm[lane] : 0.0;
        double s = (lane < 8) ? ss[lane] : 0.0;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            double cB = welford_shfl_down_f64(c, d);
            double mB = welford_shfl_down_f64(m, d);
            double sB = welford_shfl_down_f64(s, d);
            welford_merge_f64(c, m, s, cB, mB, sB);
        }
        if (lane == 0) {
            welford_finalize_store<DTYPE>(out, row, m, s, f_denom, take_sqrt);
        }
    }
    __syncthreads();
}

// Single-pass register-cached warp kernel for aligned vectorized rows up to
// width <= 32 * MAX_PER_LANE. Every array index is a compile-time constant so
// vals[] stays 100% in registers with 0 bytes stack frame and 0 spills.
template <int DTYPE, int MAX_PER_LANE>
__global__ __launch_bounds__(256) void k_var_std_reg_warp_vec(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t rows, int64_t width, float f_denom, int take_sqrt
) {
    constexpr int VEC_ELEMS = (DTYPE == 0) ? 4 : 8;
    constexpr int MAX_PACKS = MAX_PER_LANE / VEC_ELEMS;
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const int w_packs = static_cast<int>(width / VEC_ELEMS);
    const float inv_w = 1.0f / static_cast<float>(width);

    for (int64_t row = warp_id; row < rows; row += warp_stride) {
        const int64_t base = row * width;
        float vals[MAX_PER_LANE];
        unsigned valid_mask = 0u;

        if constexpr (DTYPE == 0) {
            const float4* r4 = reinterpret_cast<const float4*>(static_cast<const float*>(xp) + base);
            #pragma unroll
            for (int p = 0; p < MAX_PACKS; ++p) {
                const int c = lane + p * 32;
                if (c < w_packs) {
                    float4 v = __ldg(r4 + c);
                    vals[p * 4 + 0] = v.x;
                    vals[p * 4 + 1] = v.y;
                    vals[p * 4 + 2] = v.z;
                    vals[p * 4 + 3] = v.w;
                    valid_mask |= (1u << p);
                } else {
                    vals[p * 4 + 0] = 0.0f;
                    vals[p * 4 + 1] = 0.0f;
                    vals[p * 4 + 2] = 0.0f;
                    vals[p * 4 + 3] = 0.0f;
                }
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint4* r8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(xp) + base);
            #pragma unroll
            for (int p = 0; p < MAX_PACKS; ++p) {
                const int c = lane + p * 32;
                if (c < w_packs) {
                    uint4 v = __ldg(r8 + c);
                    unpack_pair_16f<IS_BF16>(v.x, vals[p * 8 + 0], vals[p * 8 + 1]);
                    unpack_pair_16f<IS_BF16>(v.y, vals[p * 8 + 2], vals[p * 8 + 3]);
                    unpack_pair_16f<IS_BF16>(v.z, vals[p * 8 + 4], vals[p * 8 + 5]);
                    unpack_pair_16f<IS_BF16>(v.w, vals[p * 8 + 6], vals[p * 8 + 7]);
                    valid_mask |= (1u << p);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) vals[p * 8 + j] = 0.0f;
                }
            }
        }

        const float anchor = __shfl_sync(0xffffffffu, vals[0], 0);
        float sum_d = 0.0f;
        #pragma unroll
        for (int p = 0; p < MAX_PACKS; ++p) {
            if (valid_mask & (1u << p)) {
                #pragma unroll
                for (int j = 0; j < VEC_ELEMS; ++j) {
                    float d = vals[p * VEC_ELEMS + j] - anchor;
                    vals[p * VEC_ELEMS + j] = d;
                    sum_d += d;
                }
            }
        }
        sum_d = warp_allsum_f32(sum_d);
        const float mean_d = sum_d * inv_w;

        float m2 = 0.0f;
        #pragma unroll
        for (int p = 0; p < MAX_PACKS; ++p) {
            if (valid_mask & (1u << p)) {
                #pragma unroll
                for (int j = 0; j < VEC_ELEMS; ++j) {
                    float diff = vals[p * VEC_ELEMS + j] - mean_d;
                    m2 = ::fmaf(diff, diff, m2);
                }
            }
        }
        m2 = warp_allsum_f32(m2);

        if (::isfinite(anchor) && ::isfinite(sum_d) && ::isfinite(m2)) {
            if (lane == 0) {
                welford_finalize_store<DTYPE>(
                    out, row, static_cast<double>(anchor) + static_cast<double>(mean_d),
                    static_cast<double>(m2), f_denom, take_sqrt);
            }
        } else {
            welford_row_fallback_warp<DTYPE>(xp, out, row, width, f_denom, take_sqrt);
        }
    }
}

template <int DTYPE, int STRIDE>
__device__ __forceinline__ float shifted_var_pass1(
    const void* __restrict__ xp, int64_t base, int64_t width,
    int tid, bool vec_ok, float anchor
) {
    float acc = 0.0f;
    if (vec_ok) {
        if constexpr (DTYPE == 0) {
            const float4* r4 = reinterpret_cast<const float4*>(static_cast<const float*>(xp) + base);
            const int64_t w4 = width >> 2;
            for (int64_t c = tid; c < w4; c += STRIDE) {
                float4 v = __ldg(r4 + c);
                acc += ((v.x - anchor) + (v.y - anchor)) + ((v.z - anchor) + (v.w - anchor));
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint4* r8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(xp) + base);
            const int64_t w8 = width >> 3;
            for (int64_t c = tid; c < w8; c += STRIDE) {
                uint4 v = __ldg(r8 + c);
                float f0, f1;
                auto accum2 = [&](uint32_t pair) {
                    unpack_pair_16f<IS_BF16>(pair, f0, f1);
                    acc += (f0 - anchor) + (f1 - anchor);
                };
                accum2(v.x); accum2(v.y); accum2(v.z); accum2(v.w);
            }
        }
    } else {
        for (int64_t c = tid; c < width; c += STRIDE) {
            acc += load_elem_f32<DTYPE>(xp, base + c) - anchor;
        }
    }
    return acc;
}

template <int DTYPE, int STRIDE>
__device__ __forceinline__ float shifted_var_pass2(
    const void* __restrict__ xp, int64_t base, int64_t width,
    int tid, bool vec_ok, float anchor, float mean_d
) {
    float m2 = 0.0f;
    if (vec_ok) {
        if constexpr (DTYPE == 0) {
            const float4* r4 = reinterpret_cast<const float4*>(static_cast<const float*>(xp) + base);
            const int64_t w4 = width >> 2;
            for (int64_t c = tid; c < w4; c += STRIDE) {
                float4 v = __ldg(r4 + c);
                float d0 = (v.x - anchor) - mean_d;
                float d1 = (v.y - anchor) - mean_d;
                float d2 = (v.z - anchor) - mean_d;
                float d3 = (v.w - anchor) - mean_d;
                m2 = ::fmaf(d0, d0, ::fmaf(d1, d1, ::fmaf(d2, d2, ::fmaf(d3, d3, m2))));
            }
        } else {
            constexpr bool IS_BF16 = (DTYPE == 2);
            const uint4* r8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(xp) + base);
            const int64_t w8 = width >> 3;
            for (int64_t c = tid; c < w8; c += STRIDE) {
                uint4 v = __ldg(r8 + c);
                float f0, f1;
                auto acc2 = [&](uint32_t pair) {
                    unpack_pair_16f<IS_BF16>(pair, f0, f1);
                    float d0 = (f0 - anchor) - mean_d;
                    float d1 = (f1 - anchor) - mean_d;
                    m2 = ::fmaf(d0, d0, ::fmaf(d1, d1, m2));
                };
                acc2(v.x); acc2(v.y); acc2(v.z); acc2(v.w);
            }
        }
    } else {
        for (int64_t c = tid; c < width; c += STRIDE) {
            float d = (load_elem_f32<DTYPE>(xp, base + c) - anchor) - mean_d;
            m2 = ::fmaf(d, d, m2);
        }
    }
    return m2;
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_var_std_2pass_warp(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t rows, int64_t width, float f_denom, int take_sqrt
) {
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    constexpr int VEC_ELEMS = (DTYPE == 0) ? 4 : 8;
    const bool vec_ok = ((width & (VEC_ELEMS - 1)) == 0) && is_aligned16(xp);
    const float inv_w = 1.0f / static_cast<float>(width);

    for (int64_t row = warp_id; row < rows; row += warp_stride) {
        const int64_t base = row * width;
        const float anchor = load_elem_f32<DTYPE>(xp, base);
        float sum_d = shifted_var_pass1<DTYPE, 32>(xp, base, width, lane, vec_ok, anchor);
        sum_d = warp_allsum_f32(sum_d);
        const float mean_d = sum_d * inv_w;
        float m2 = shifted_var_pass2<DTYPE, 32>(xp, base, width, lane, vec_ok, anchor, mean_d);
        m2 = warp_allsum_f32(m2);
        if (::isfinite(anchor) && ::isfinite(sum_d) && ::isfinite(m2)) {
            if (lane == 0) {
                welford_finalize_store<DTYPE>(
                    out, row, static_cast<double>(anchor) + static_cast<double>(mean_d),
                    static_cast<double>(m2), f_denom, take_sqrt);
            }
        } else {
            welford_row_fallback_warp<DTYPE>(xp, out, row, width, f_denom, take_sqrt);
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(256) void k_var_std_2pass_block(
    const void* __restrict__ xp, void* __restrict__ out,
    int64_t rows, int64_t width, float f_denom, int take_sqrt
) {
    __shared__ float s_f32[8];
    __shared__ float s_bcast[2];
    __shared__ double sc[8];
    __shared__ double sm[8];
    __shared__ double ss[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int VEC_ELEMS = (DTYPE == 0) ? 4 : 8;
    const bool vec_ok = ((width & (VEC_ELEMS - 1)) == 0) && is_aligned16(xp);

    auto block_reduce_sum_f32 = [&](float val) -> float {
        val = warp_allsum_f32(val);
        if (lane == 0) s_f32[wid] = val;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_f32[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_bcast[0] = v;
        }
        __syncthreads();
        return s_bcast[0];
    };

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        const float anchor = load_elem_f32<DTYPE>(xp, base);
        float sum_d = shifted_var_pass1<DTYPE, 256>(xp, base, width, tid, vec_ok, anchor);
        sum_d = block_reduce_sum_f32(sum_d);
        const float mean_d = static_cast<float>(static_cast<double>(sum_d) / static_cast<double>(width));
        float m2 = shifted_var_pass2<DTYPE, 256>(xp, base, width, tid, vec_ok, anchor, mean_d);
        m2 = block_reduce_sum_f32(m2);

        if (::isfinite(anchor) && ::isfinite(sum_d) && ::isfinite(m2)) {
            if (tid == 0) {
                welford_finalize_store<DTYPE>(
                    out, row, static_cast<double>(anchor) + static_cast<double>(mean_d),
                    static_cast<double>(m2), f_denom, take_sqrt);
            }
            if (row + gridDim.x < rows) __syncthreads();
        } else {
            welford_row_fallback_block<DTYPE>(xp, out, row, width, f_denom, take_sqrt, sc, sm, ss);
        }
    }
}

template <int DTYPE>
static void launch_var_std_typed(
    const void* x, void* out, int64_t rows, int64_t width,
    float f_denom, int take_sqrt, cudaStream_t stream
) {
    constexpr int VEC_ELEMS = (DTYPE == 0) ? 4 : 8;
    const bool vec_ok = ((width & (VEC_ELEMS - 1)) == 0) && is_aligned16(x);
    if (vec_ok && width <= 512 && rows >= 8) {
        const int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        if constexpr (DTYPE == 0) {
            if (width <= 128) {
                k_var_std_reg_warp_vec<0, 4><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
            } else if (width <= 256) {
                k_var_std_reg_warp_vec<0, 8><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
            } else {
                k_var_std_reg_warp_vec<0, 16><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
            }
        } else {
            if (width <= 256) {
                k_var_std_reg_warp_vec<DTYPE, 8><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
            } else {
                k_var_std_reg_warp_vec<DTYPE, 16><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
            }
        }
    } else if (width <= 2048 && rows >= 8) {
        const int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_var_std_2pass_warp<DTYPE><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_var_std_2pass_block<DTYPE><<<blocks, 256, 0, stream>>>(x, out, rows, width, f_denom, take_sqrt);
    }
}

template <int OP>
__device__ __forceinline__ float apply_binary_scalar_f32(float a, float s) {
    if constexpr (OP == 0) return a + s;
    else if constexpr (OP == 1) return a - s;
    else if constexpr (OP == 2) return s - a;
    else if constexpr (OP == 3) return a * s;
    else if constexpr (OP == 4) return __fdiv_rn(a, s);
    else if constexpr (OP == 5) return __fdiv_rn(s, a);
    // Torch evaluates Python float / FP32 as a rounded reciprocal then multiply.
    else return __fmul_rn(s, __fdiv_rn(1.0f, a));
}

template <int OP>
__global__ void k_binary_scalar_f32(
    const float* __restrict__ xp, float scalar, float* __restrict__ out, int64_t n
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = apply_binary_scalar_f32<OP>(__ldg(xp + i), scalar);
    }
}

template <int OP>
__global__ void k_binary_scalar_f32_vec4(
    const float4* __restrict__ xp, float scalar, float4* __restrict__ out, int64_t n4
) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float4 v = __ldg(xp + i);
        float4 r;
        r.x = apply_binary_scalar_f32<OP>(v.x, scalar);
        r.y = apply_binary_scalar_f32<OP>(v.y, scalar);
        r.z = apply_binary_scalar_f32<OP>(v.z, scalar);
        r.w = apply_binary_scalar_f32<OP>(v.w, scalar);
        out[i] = r;
    }
}

template <int OP>
void launch_binary_scalar_f32(const float* x, float scalar, float* out, int64_t n, cudaStream_t stream) {
    if (n >= 4 && (n & 3) == 0 && is_aligned16(x) && is_aligned16(out)) {
        int64_t n4 = n >> 2;
        int threads = (n4 < 256) ? static_cast<int>((n4 + 31) & ~31LL) : 256;
        int blocks = (n4 < 256) ? 1 : grid_blocks(n4);
        k_binary_scalar_f32_vec4<OP><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(x), scalar, reinterpret_cast<float4*>(out), n4);
    } else {
        int threads = (n < 256) ? static_cast<int>((n + 31) & ~31LL) : 256;
        int blocks = (n < 256) ? 1 : grid_blocks(n);
        k_binary_scalar_f32<OP><<<blocks, threads, 0, stream>>>(x, scalar, out, n);
    }
}

} // namespace


static inline float to_f32_ieee_host(double v) {
    if (std::isnan(v)) return std::numeric_limits<float>::quiet_NaN();
    if (v > static_cast<double>(std::numeric_limits<float>::max()))
        return std::numeric_limits<float>::infinity();
    if (v < -static_cast<double>(std::numeric_limits<float>::max()))
        return -std::numeric_limits<float>::infinity();
    return static_cast<float>(v);
}

void cuda_fast_var_std_welford_typed(
    const void* x, void* out, int64_t rows, int64_t width,
    double correction, int take_sqrt, int dtype_id
) {
    if (rows <= 0 || width <= 0) return;
    // Match PyTorch 2.11 CUDA FP32 denominator policy: max(0.0f, float(width) - float(correction)).
    const float f_denom = to_f32_ieee_host(static_cast<double>(width)) - to_f32_ieee_host(correction);
    cudaStream_t stream = fast_ops_stream();
    if (dtype_id == 0) {
        launch_var_std_typed<0>(x, out, rows, width, f_denom, take_sqrt, stream);
    } else if (dtype_id == 1) {
        launch_var_std_typed<1>(x, out, rows, width, f_denom, take_sqrt, stream);
    } else if (dtype_id == 2) {
        launch_var_std_typed<2>(x, out, rows, width, f_denom, take_sqrt, stream);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_var_std_welford_f32(
    const float* x, float* out, int64_t rows, int64_t width,
    double correction, int take_sqrt
) {
    cuda_fast_var_std_welford_typed(x, out, rows, width, correction, take_sqrt, 0);
}

void cuda_fast_sum_lastdim_f32(
    const float* x, float* out, int64_t rows, int64_t width
) {
    if (rows <= 0 || width <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    if (width <= 4096) {
        int blocks = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
        k_sum_lastdim_warp_f32<<<blocks, 256, 0, stream>>>(x, out, rows, width);
    } else {
        int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));
        k_sum_lastdim_block_f32<<<blocks, 256, 0, stream>>>(x, out, rows, width);
    }
    checkCudaErrors(cudaGetLastError());
}

void cuda_fast_binary_scalar_f32(
    int op_code, const float* x, float scalar, float* out, int64_t n
) {
    if (n <= 0) return;
    cudaStream_t stream = fast_ops_stream();
    switch (op_code) {
        case 0: launch_binary_scalar_f32<0>(x, scalar, out, n, stream); break;
        case 1: launch_binary_scalar_f32<1>(x, scalar, out, n, stream); break;
        case 2: launch_binary_scalar_f32<2>(x, scalar, out, n, stream); break;
        case 3: launch_binary_scalar_f32<3>(x, scalar, out, n, stream); break;
        case 4: launch_binary_scalar_f32<4>(x, scalar, out, n, stream); break;
        case 5: launch_binary_scalar_f32<5>(x, scalar, out, n, stream); break;
        case 6: launch_binary_scalar_f32<6>(x, scalar, out, n, stream); break;
        default: return;
    }
    checkCudaErrors(cudaGetLastError());
}

} // namespace jittor
