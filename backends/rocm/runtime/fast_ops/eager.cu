#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "eager.h"
#define JIT_cuda 1
// Reuse the JIT indexing fault contract without inheriting DTK diagnostics
// from the host logging headers in a device translation unit.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunqualified-std-cast-call"
#pragma clang diagnostic ignored "-Wreturn-type-void-func"
#include "ops/composite/index_bounds.h"
#pragma clang diagnostic pop
#undef JIT_cuda

namespace jittor::rocm_eager {
namespace {
constexpr unsigned threads = 256;

template<class T, int N = 16 / sizeof(T)>
struct alignas(N * sizeof(T)) Pack { T value[N]; };

template<bool Tanh>
__device__ __forceinline__ float gelu_value(float v) {
    if constexpr (Tanh) {
        const float z = 0.7978845608028654f * (v + 0.044715f * (v * v * v));
        const float e = __expf(-2.f * fabsf(z));
        const float t = copysignf(fmaf(-2.f * e, __frcp_rn(1.f + e), 1.f), z);
        return (0.5f * v) * (1.f + t);
    }
    return (0.5f * v) * (1.f + erff(v * 0.7071067811865476f));
}

template<class T, bool Tanh, int N>
__global__ __launch_bounds__(threads) void direct_gelu(const T* x, T* y, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / N) {
        auto in = reinterpret_cast<const Pack<T, N>*>(x)[i];
        Pack<T, N> out;
        #pragma unroll
        for (int j = 0; j < N; ++j) out.value[j] = T(gelu_value<Tanh>(float(in.value[j])));
        reinterpret_cast<Pack<T, N>*>(y)[i] = out;
    } else if (i - n / N < n % N) {
        const unsigned tail = i - n / N + (n / N) * N;
        y[tail] = T(gelu_value<Tanh>(float(x[tail])));
    }
    return;
}

// Separate shared slots for each reduction permit one barrier each. Short
// rows use 32-lane shuffle groups and don't touch LDS at all.
template<int Lanes, bool Max = false>
__device__ __forceinline__ float row_reduce(float x, float* partial) {
    constexpr int group = 32;
    const int lane = threadIdx.x % group;
    for (int d = group / 2; d; d /= 2) {
        const float v = __shfl_down(x, d, group);
        x = Max ? fmaxf(x, v) : x + v;
    }
    if constexpr (Lanes == group) return __shfl(x, 0, group);
    if (lane == 0) partial[threadIdx.x / group] = x;
    __syncthreads();
    x = partial[0];
    #pragma unroll
    for (int i = 1; i < Lanes / group; ++i)
        x = Max ? fmaxf(x, partial[i]) : x + partial[i];
    return x;
}

template<class T, int Lanes, int Items, int N>
__global__ __launch_bounds__(Lanes > 32 ? Lanes : threads) void direct_softmax(
        const T* x, T* y, unsigned rows, unsigned width, bool zero_neg_inf) {
    const unsigned row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (row >= rows) return;
    const unsigned tid = threadIdx.x % Lanes;
    using P = Pack<T, N>;
    const unsigned packs = width / N;
    const size_t base = size_t(row) * packs;
    const auto* in = reinterpret_cast<const P*>(x) + base;
    auto* out = reinterpret_cast<P*>(y) + base;
    __shared__ float maxima[Lanes / 32], sums[Lanes / 32];
    float values[Items][N], maximum = -INFINITY;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const unsigned j = tid + i * Lanes;
        if (j < packs) {
            const P item = in[j];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                values[i][k] = float(item.value[k]);
                maximum = fmaxf(maximum, values[i][k]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < N; ++k) values[i][k] = -INFINITY;
        }
    }
    maximum = row_reduce<Lanes, true>(maximum, maxima);
    if (zero_neg_inf && maximum == -INFINITY) maximum = 0.f;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            values[i][k] = expf(values[i][k] - maximum);
            sum += values[i][k];
        }
    sum = row_reduce<Lanes>(sum, sums);
    const float inv = zero_neg_inf && sum == 0.f ? 0.f : __frcp_rn(sum);
    #pragma unroll
    for (int i = 0; i < Items; ++i) if (tid + i * Lanes < packs) {
        P item;
        #pragma unroll
        for (int k = 0; k < N; ++k) item.value[k] = T(values[i][k] * inv);
        out[tid + i * Lanes] = item;
    }
    return;
}

template<class T, int Lanes, int Items, int N>
__global__ __launch_bounds__(Lanes > 32 ? Lanes : threads) void direct_layer_norm(
        const T* x, T* y, const T* weight, const T* bias, float scale, float shift,
        unsigned rows, unsigned width, float eps) {
    const unsigned row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (row >= rows) return;
    const unsigned tid = threadIdx.x % Lanes;
    using P = Pack<T, N>;
    const unsigned packs = width / N;
    const size_t base = size_t(row) * packs;
    const auto* in = reinterpret_cast<const P*>(x) + base;
    auto* out = reinterpret_cast<P*>(y) + base;
    __shared__ float sums[2][Lanes / 32], squares[2][Lanes / 32], maxima[Lanes / 32];
    const float anchor = float(x[size_t(row) * width]);
    float centered[Items][N];
    float mean = 0.f, variance = 0.f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const unsigned j = tid + i * Lanes;
        if (j < packs) {
            const P item = in[j];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                centered[i][k] = float(item.value[k]) - anchor;
                mean += centered[i][k];
            }
        }
    }
    const float inv_width = __frcp_rn(float(width));
    mean = row_reduce<Lanes>(mean, sums[0]) * inv_width;
    #pragma unroll
    for (int i = 0; i < Items; ++i) if (tid + i * Lanes < packs)
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const float d = centered[i][k] - mean;
            variance += d * d;
        }
    variance = row_reduce<Lanes>(variance, squares[0]) * inv_width;
    // Preserve the lazy kernel's scaled two-pass recovery on finite FP32
    // extremes (and NaN propagation on genuinely nonfinite rows).
    if (!isfinite(mean) || !isfinite(variance)) {
        float magnitude = 0.f;
        for (unsigned j = tid; j < width; j += Lanes)
            magnitude = fmaxf(magnitude, fabsf(float(x[size_t(row) * width + j])));
        magnitude = row_reduce<Lanes, true>(magnitude, maxima);
        mean = variance = 0.f;
        #pragma unroll
        for (int i = 0; i < Items; ++i) if (tid + i * Lanes < packs) {
            const P item = in[tid + i * Lanes];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                centered[i][k] = float(item.value[k]) / magnitude;
                mean += centered[i][k];
            }
        }
        mean = row_reduce<Lanes>(mean, sums[1]) * inv_width;
        #pragma unroll
        for (int i = 0; i < Items; ++i) if (tid + i * Lanes < packs)
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float d = centered[i][k] - mean;
                variance += d * d;
            }
        variance = row_reduce<Lanes>(variance, squares[1]) * inv_width;
        eps = (eps / magnitude) / magnitude;
    }
    const float inv = rsqrtf(variance + eps);
    #pragma unroll
    for (int i = 0; i < Items; ++i) if (tid + i * Lanes < packs) {
        const unsigned j = tid + i * Lanes;
        P w, b, item;
        if (weight) w = reinterpret_cast<const P*>(weight)[j];
        if (bias) b = reinterpret_cast<const P*>(bias)[j];
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const float value = (centered[i][k] - mean) * inv;
            item.value[k] = T(value * (weight ? float(w.value[k]) : scale)
                              + (bias ? float(b.value[k]) : shift));
        }
        out[j] = item;
    }
    return;
}

template<class T> __device__ __forceinline__ void scatter_add(T* dst, T value) {
    if constexpr (std::is_same_v<T, hip_bfloat16>) {
        uint16_t bits;
        __builtin_memcpy(&bits, &value, 2);
        atomicAdd(reinterpret_cast<__hip_bfloat16*>(dst), __ushort_as_bfloat16(bits));
    } else {
        atomicAdd(dst, value);
    }
    return;
}

template<class I, int Tiles, int N = 1>
__global__ __launch_bounds__(threads) void zero_row_scatter_add(const float* src, const I* ids,
        float* dst, unsigned width, unsigned index_width, int dim, IndexFault* fault) {
    extern __shared__ float tile[];
    const unsigned row = blockIdx.x / Tiles;
    const unsigned size = (width + Tiles - 1) / Tiles;
    const unsigned begin = (blockIdx.x % Tiles) * size;
    const unsigned end = min(begin + size, width);
    for (unsigned j = threadIdx.x; j < end - begin; j += threads) tile[j] = 0.f;
    __syncthreads();
    const unsigned input = row * index_width;
    for (unsigned j = threadIdx.x; j < index_width / N; j += threads) {
        const auto indices = reinterpret_cast<const Pack<I, N>*>(ids + input)[j];
        const auto values = reinterpret_cast<const Pack<float, N>*>(src + input)[j];
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const unsigned target = bounded_index(indices.value[k], width, dim, fault);
            if (target >= begin && target < end) atomicAdd(tile + (target - begin), values.value[k]);
        }
    }
    __syncthreads();
    const unsigned output = row * width + begin;
    for (unsigned j = threadIdx.x; j < end - begin; j += threads) dst[output + j] = tile[j];
    return;
}

template<class T, class I, int N>
__global__ __launch_bounds__(threads) void packed_last_gather(const T* x, const I* ids, T* y,
        unsigned n, unsigned width, unsigned shift, int dim, IndexFault* fault) {
    const unsigned work = blockIdx.x * blockDim.x + threadIdx.x;
    if (work >= n / N) return;
    const unsigned first = work * N;
    const T* row = x + (first >> shift) * width;
    const auto idx = reinterpret_cast<const Pack<I, N>*>(ids)[work];
    Pack<T, N> result;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const unsigned normalized = bounded_index(idx.value[j], width, dim, fault);
        result.value[j] = row[normalized];
    }
    reinterpret_cast<Pack<T, N>*>(y)[work] = result;
    return;
}

template<class T, class I, IndexOp Op, bool LastAxis>
__global__ __launch_bounds__(threads) void direct_index(const T* x, const I* indices, T* y,
        unsigned n, unsigned base_extent, unsigned index_extent, unsigned inner,
        int dim, IndexFault* fault) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned row = tid / (LastAxis ? index_extent : index_extent * inner);
    const unsigned index = bounded_index(indices[tid], base_extent, dim, fault);
    const unsigned addr = LastAxis ? row * base_extent + index
        : (row * base_extent + index) * inner + tid % inner;
    if constexpr (Op == IndexOp::Gather) y[tid] = x[addr];
    if constexpr (Op == IndexOp::Scatter) y[addr] = x[tid];
    if constexpr (Op == IndexOp::Add) scatter_add(y + addr, x[tid]);
    return;
}

void check_launch() {
    const auto error = hipGetLastError();
    if (error != hipSuccess)
        throw std::runtime_error(std::string("ROCm eager launch: ") + hipGetErrorString(error));
}

template<class T> struct Type { using type = T; };

template<class F> void floating(Dtype dtype, F f) {
    switch (dtype) {
        case Dtype::Float: return f(Type<float>{});
        case Dtype::Half: return f(Type<__half>{});
        case Dtype::BFloat: return f(Type<hip_bfloat16>{});
        default: throw std::logic_error("invalid ROCm eager floating dtype");
    }
}

void gelu(void* stream, Dtype dtype, const void* x, void* y, unsigned n, bool tanh) {
    floating(dtype, [&](auto type) {
        using T = typename decltype(type)::type;
        constexpr unsigned pack = 16 / sizeof(T);
        auto s = static_cast<hipStream_t>(stream);
        if (n >= threads * pack && ((uintptr_t(x) | uintptr_t(y)) & 15) == 0) {
            const unsigned blocks = (n / pack + n % pack + threads - 1) / threads;
            if (tanh) direct_gelu<T, true, pack><<<blocks, threads, 0, s>>>(static_cast<const T*>(x), static_cast<T*>(y), n);
            else direct_gelu<T, false, pack><<<blocks, threads, 0, s>>>(static_cast<const T*>(x), static_cast<T*>(y), n);
        } else {
            const unsigned blocks = (n + threads - 1) / threads;
            if (tanh) direct_gelu<T, true, 1><<<blocks, threads, 0, s>>>(static_cast<const T*>(x), static_cast<T*>(y), n);
            else direct_gelu<T, false, 1><<<blocks, threads, 0, s>>>(static_cast<const T*>(x), static_cast<T*>(y), n);
        }
    });
    check_launch();
    return;
}

// Keep the number of register tiles bounded: the caller falls back to the
// lazy implementation for very wide rows. Choose layouts by row length and
// alignment, not by the shape of the leading dimensions.
template<class T, class F> void row_layout(unsigned width, uintptr_t address, F f) {
    if (width <= 128) {
        f(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        return;
    }
    constexpr int pack = 16 / sizeof(T);
    if (width % pack == 0 && (address & 15) == 0 && width >= 256) {
        if (width <= 128 * pack)
            f(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, pack>{});
        else if (width <= 256 * pack)
            f(std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, pack>{});
        else if (width <= 512 * pack)
            f(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, pack>{});
        else
            f(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, pack>{});
    } else if (width <= 1024) {
        f(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    } else if (width <= 2048) {
        f(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    } else if (width <= 4096) {
        f(std::integral_constant<int, 256>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
    } else {
        f(std::integral_constant<int, 256>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{});
    }
}

void softmax(void* stream, Dtype dtype, const void* x, void* y,
             unsigned rows, unsigned width, bool zero_neg_inf) {
    floating(dtype, [&](auto type) {
        using T = typename decltype(type)::type;
        row_layout<T>(width, uintptr_t(x) | uintptr_t(y), [&](auto lanes, auto items, auto pack) {
            constexpr unsigned block = lanes == 32 ? threads : unsigned(lanes);
            constexpr unsigned per_block = block / lanes;
            direct_softmax<T, lanes, items, pack><<<(rows + per_block - 1) / per_block, block, 0,
                static_cast<hipStream_t>(stream)>>>(static_cast<const T*>(x), static_cast<T*>(y), rows, width, zero_neg_inf);
        });
    });
    check_launch();
    return;
}

void layer_norm(void* stream, Dtype dtype, const void* x, void* y,
                const void* weight, const void* bias, float scale, float shift,
                unsigned rows, unsigned width, float eps) {
    floating(dtype, [&](auto type) {
        using T = typename decltype(type)::type;
        row_layout<T>(width, uintptr_t(x) | uintptr_t(y) | uintptr_t(weight) | uintptr_t(bias),
                     [&](auto lanes, auto items, auto pack) {
            constexpr unsigned block = lanes == 32 ? threads : unsigned(lanes);
            constexpr unsigned per_block = block / lanes;
            direct_layer_norm<T, lanes, items, pack><<<(rows + per_block - 1) / per_block, block, 0,
                static_cast<hipStream_t>(stream)>>>(static_cast<const T*>(x), static_cast<T*>(y),
                static_cast<const T*>(weight), static_cast<const T*>(bias), scale, shift, rows, width, eps);
        });
    });
    check_launch();
    return;
}

void index(void* stream, Dtype dtype, bool index64, const void* x, const void* indices,
           void* y, unsigned n, unsigned base_extent, unsigned index_extent, unsigned inner,
           int dim, IndexOp op, IndexFault* fault) {
    if (op == IndexOp::ZeroAdd) {
        const auto* src = static_cast<const float*>(x);
        auto* dst = static_cast<float*>(y);
        const unsigned rows = n / index_extent;
        auto s = static_cast<hipStream_t>(stream);
        auto zero = [&](auto type) {
            using I = typename decltype(type)::type;
            const auto* ids = static_cast<const I*>(indices);
            // Split wide rows on small grids, but avoid rereading the
            // indices four times when two tiles already fill the machine.
            auto launch = [&](auto tiles, auto pack) {
                constexpr int T = decltype(tiles)::value;
                constexpr int N = decltype(pack)::value;
                zero_row_scatter_add<I, T, N><<<rows * T, threads,
                    (base_extent + T - 1) / T * sizeof(float), s>>>(
                    src, ids, dst, base_extent, index_extent, dim, fault);
            };
            auto select = [&](auto tiles) {
                constexpr int N = 16 / sizeof(I);
                if (index_extent % N == 0 && index_extent >= threads * N
                        && ((uintptr_t(ids) | uintptr_t(src)) & 15) == 0)
                    launch(tiles, std::integral_constant<int, N>{});
                else
                    launch(tiles, std::integral_constant<int, 1>{});
            };
            if (rows < 64 && base_extent > 512)
                select(std::integral_constant<int, 4>{});
            else if (rows < 128 && base_extent > 512)
                select(std::integral_constant<int, 2>{});
            else
                select(std::integral_constant<int, 1>{});
        };
        if (index64) zero(Type<int64_t>{});
        else zero(Type<int32_t>{});
        check_launch();
        return;
    }
    auto run = [&](auto type) {
        using T = typename decltype(type)::type;
        auto select = [&](auto index_type, auto mode) {
            using I = typename decltype(index_type)::type;
            const auto blocks = (n + threads - 1) / threads;
            auto s = static_cast<hipStream_t>(stream);
            if constexpr (mode == IndexOp::Gather && sizeof(T) <= 4) {
                constexpr unsigned pack = 16 / sizeof(I);
                if (inner == 1 && index_extent >= pack && (index_extent & (index_extent - 1)) == 0
                        && n >= threads * pack && ((uintptr_t(indices) | uintptr_t(y)) & 15) == 0) {
                    packed_last_gather<T, I, pack><<<(n / pack + threads - 1) / threads, threads, 0, s>>>(
                        static_cast<const T*>(x), static_cast<const I*>(indices), static_cast<T*>(y),
                        n, base_extent, __builtin_ctz(index_extent), dim, fault);
                    return;
                }
            }
            if (inner == 1)
                direct_index<T, I, mode, true><<<blocks, threads, 0, s>>>(static_cast<const T*>(x),
                    static_cast<const I*>(indices), static_cast<T*>(y), n, base_extent, index_extent, inner, dim, fault);
            else
                direct_index<T, I, mode, false><<<blocks, threads, 0, s>>>(static_cast<const T*>(x),
                    static_cast<const I*>(indices), static_cast<T*>(y), n, base_extent, index_extent, inner, dim, fault);
        };
        auto dispatch = [&](auto ids) {
            switch (op) {
                case IndexOp::Gather: return select(ids, std::integral_constant<IndexOp, IndexOp::Gather>{});
                case IndexOp::Scatter: return select(ids, std::integral_constant<IndexOp, IndexOp::Scatter>{});
                case IndexOp::Add: return select(ids, std::integral_constant<IndexOp, IndexOp::Add>{});
                case IndexOp::ZeroAdd: return;
            }
        };
        if (index64) dispatch(Type<int64_t>{});
        else dispatch(Type<int32_t>{});
    };
    // Integer addition follows modulo arithmetic, including overflow.
    if (dtype == Dtype::Int) run(Type<unsigned int>{});
    else if (dtype == Dtype::Long) run(Type<unsigned long long>{});
    else floating(dtype, run);
    check_launch();
    return;
}
} // namespace

const Launchers& launchers() {
    static const Launchers table{gelu, softmax, layer_norm, index};
    return table;
}
} // namespace jittor::rocm_eager
