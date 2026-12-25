#ifdef IS_ROCM
#include "multi_tensor_clip.h"
#include <algorithm>
#include <cstring>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <stdexcept>

namespace jittor {
namespace {
constexpr unsigned threads = 256;
constexpr unsigned tile_size = rocm_clip_tile_size;

// Passed by value: no H2D metadata copy, staging lifetime, or pointer table
// to rebuild on graph replay. The prefix maps only nonempty tiles to blocks.
struct Batch {
    void* ptr[rocm_clip_batch_size];
    uint64_t size[rocm_clip_batch_size];
    RocmClipDtype dtype[rocm_clip_batch_size];
    unsigned first[rocm_clip_batch_size + 1];
    unsigned count = 0;
};
static_assert(sizeof(Batch) < 3584, "keep space for other HIP launch arguments");

__device__ __forceinline__ unsigned tensor_at(const Batch& b) {
    unsigned lo = 0, hi = b.count;
    while (hi - lo > 1) {
        const unsigned mid = (lo + hi) / 2;
        if (b.first[mid] <= blockIdx.x) lo = mid;
        else hi = mid;
    }
    return lo;
}

template<class T>
__device__ __forceinline__ T block_sum(T sum) {
    __shared__ T waves[threads / 32];
    const unsigned lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    for (unsigned d = warpSize / 2; d; d /= 2) sum += __shfl_down(sum, d);
    if (!lane) waves[wave] = sum;
    __syncthreads();
    if (!wave) {
        sum = lane < threads / warpSize ? waves[lane] : T(0);
        for (unsigned d = threads / warpSize / 2; d; d /= 2) sum += __shfl_down(sum, d);
    }
    return sum;
}

template<class A> __device__ __forceinline__ A root(A x) { return sqrt(x); }
template<> __device__ __forceinline__ float root(float x) { return sqrtf(x); }

// Each block covers one or more disjoint aligned tiles of a single tensor.
// memcpy preserves strict aliasing and allows the compiler to emit dwordx4
// loads/stores. A short tail or a non-aligned view uses coalesced scalar I/O.
template<class T, class A, bool scale>
__device__ __forceinline__ A visit_tiles(T* ptr, uint64_t n, unsigned tile,
                                        unsigned num_tiles, A coefficient) {
    constexpr unsigned pack = 16 / sizeof(T);
    const bool aligned = (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
    A sum = 0;
    for (uint64_t base = uint64_t(tile) * tile_size; base < n;
            base += uint64_t(num_tiles) * tile_size) {
        const unsigned len = n - base < tile_size ? n - base : tile_size;
        T* p = ptr + base;
        unsigned tail = 0;
        if (aligned) {
            const unsigned packs = len / pack;
            for (unsigned i = threadIdx.x; i < packs; i += threads) {
                alignas(16) T values[pack];
                auto* address = __builtin_assume_aligned(p + i * pack, 16);
                __builtin_memcpy(values, address, 16);
                #pragma unroll
                for (unsigned j = 0; j < pack; ++j) {
                    const A v = A(values[j]);
                    if constexpr (scale) values[j] = T(v * coefficient);
                    else sum += v * v;
                }
                if constexpr (scale) __builtin_memcpy(address, values, 16);
            }
            tail = packs * pack;
        }
        for (unsigned i = tail + threadIdx.x; i < len; i += threads) {
            const A v = A(p[i]);
            if constexpr (scale) p[i] = T(v * coefficient);
            else sum += v * v;
        }
    }
    return sum;
}

template<class A, bool scale>
__device__ __forceinline__ A visit(const Batch& b, unsigned t, A coef, bool round_narrow = false) {
    const auto tile = blockIdx.x - b.first[t], count = b.first[t + 1] - b.first[t];
    switch (b.dtype[t]) {
        case ClipF32:
            if constexpr (scale)
                return visit_tiles<float, float, true>(static_cast<float*>(b.ptr[t]), b.size[t], tile, count, float(coef));
            else
                return visit_tiles<float, A, false>(static_cast<float*>(b.ptr[t]), b.size[t], tile, count, A(0));
        case ClipF16:
            if constexpr (scale)
                return visit_tiles<__half, float, true>(static_cast<__half*>(b.ptr[t]), b.size[t], tile, count,
                    round_narrow ? float(__half(float(coef))) : float(coef));
            else
                return visit_tiles<__half, A, false>(static_cast<__half*>(b.ptr[t]), b.size[t], tile, count, A(0));
        case ClipBF16:
            if constexpr (scale)
                return visit_tiles<hip_bfloat16, float, true>(static_cast<hip_bfloat16*>(b.ptr[t]), b.size[t], tile, count,
                    round_narrow ? float(hip_bfloat16(float(coef))) : float(coef));
            else
                return visit_tiles<hip_bfloat16, A, false>(static_cast<hip_bfloat16*>(b.ptr[t]), b.size[t], tile, count, A(0));
        case ClipF64:
            if constexpr (sizeof(A) == 8)
                return visit_tiles<double, A, scale>(static_cast<double*>(b.ptr[t]), b.size[t], tile, count, coef);
    }
    return A(0);
}

template<class A>
__global__ __launch_bounds__(threads) void hip_clip_l2_partials(Batch batch, A* partial) {
    A sum = block_sum(visit<A, false>(batch, tensor_at(batch), A(0)));
    if (!threadIdx.x) partial[blockIdx.x] = sum;
    return;
}

template<class A>
__global__ __launch_bounds__(threads) void hip_clip_round_narrow(Batch batch, A* partial) {
    // Match Torch's per-tensor rounded norm before combining narrow gradients.
    const auto t = blockIdx.x;
    if (batch.dtype[t] != ClipF16 && batch.dtype[t] != ClipBF16) return;
    const auto start = batch.first[t], end = batch.first[t + 1];
    A sum = block_sum(start + threadIdx.x < end ? partial[start + threadIdx.x] : A(0));
    if (threadIdx.x == 0) {
        const float n = root(float(sum));
        const A rounded = batch.dtype[t] == ClipF16 ? A(float(__half(n))) : A(float(hip_bfloat16(n)));
        partial[start] = rounded * rounded;
    } else if (start + threadIdx.x < end) partial[start + threadIdx.x] = A(0);
    return;
}

template<class A>
__global__ __launch_bounds__(threads) void hip_clip_l2_finish(const A* partial, size_t n, A* out, bool take_sqrt) {
    A sum = 0;
    for (size_t i = threadIdx.x; i < n; i += threads) sum += partial[i];
    sum = block_sum(sum);
    if (!threadIdx.x) *out = take_sqrt ? root(sum) : sum;
    return;
}

template<class A>
__device__ __forceinline__ A read_norm(RocmClipTensor norm) {
    switch (norm.dtype) {
        case ClipF32: return A(*static_cast<const float*>(norm.ptr));
        case ClipF16: return A(float(*static_cast<const __half*>(norm.ptr)));
        case ClipBF16: return A(float(*static_cast<const hip_bfloat16*>(norm.ptr)));
        case ClipF64:
            if constexpr (sizeof(A) == 8) return *static_cast<const double*>(norm.ptr);
    }
    return A(0);
}

template<class A>
__global__ __launch_bounds__(threads) void hip_clip_scale_tiles(Batch batch, RocmClipTensor norm, A limit, A eps,
                                                                bool round_narrow_coef) {
    __shared__ A coefficient;
    if (!threadIdx.x) {
        const A raw = limit / (read_norm<A>(norm) + eps);
        coefficient = raw >= A(1) ? A(1) : raw; // NaN propagates.
    }
    __syncthreads();
    if (coefficient != A(1)) visit<A, true>(batch, tensor_at(batch), coefficient, round_narrow_coef);
    return;
}

template<class F>
void batches(const RocmClipTensor* tensors, size_t count, F&& launch) {
    Batch batch{};
    unsigned blocks = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& t = tensors[i];
        if (!t.size) continue;
        if (batch.count == rocm_clip_batch_size) {
            launch(batch, blocks);
            batch.count = blocks = 0;
        }
        const auto j = batch.count++;
        batch.ptr[j] = t.ptr;
        batch.size[j] = t.size;
        batch.dtype[j] = t.dtype;
        batch.first[j] = blocks;
        blocks += rocm_clip_tiles(t.size);
        batch.first[j + 1] = blocks;
    }
    if (blocks) launch(batch, blocks);
    return;
}

template<class A>
void norm_impl(const RocmClipTensor* tensors, size_t count, A* partial, A* out,
               bool take_sqrt, bool round_tensor_norms) {
    size_t offset = 0;
    batches(tensors, count, [&](const Batch& batch, unsigned blocks) {
        hip_clip_l2_partials<<<blocks, threads, 0, hipStreamPerThread>>>(batch, partial + offset);
        if (round_tensor_norms) {
            // The narrow-only finish skips wide tensors, which already have
            // the same precision as the accumulator.
            hip_clip_round_narrow<<<batch.count, threads, 0, hipStreamPerThread>>>(batch, partial + offset);
        }
        offset += blocks;
        return;
    });
    hip_clip_l2_finish<<<1, threads, 0, hipStreamPerThread>>>(partial, offset, out, take_sqrt);
    return;
}

void check_hip(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
    return;
}
} // namespace

void rocm_multi_tensor_norm(const RocmClipTensor* tensors, size_t count,
    void* scratch, void* out, bool out_is_f64, bool take_sqrt, bool round_tensor_norms) {
    if (out_is_f64) norm_impl(tensors, count, static_cast<double*>(scratch),
        static_cast<double*>(out), take_sqrt, round_tensor_norms);
    else norm_impl(tensors, count, static_cast<float*>(scratch),
        static_cast<float*>(out), take_sqrt, round_tensor_norms);
    check_hip(hipGetLastError());
    return;
}

void rocm_multi_tensor_scale(const RocmClipTensor* tensors, size_t count,
    RocmClipTensor norm, double limit, double eps, bool round_narrow_coef) {
    const bool fp64 = norm.dtype == ClipF64 || std::any_of(tensors, tensors + count,
        [](const RocmClipTensor& t) { return t.dtype == ClipF64; });
    batches(tensors, count, [&](const Batch& batch, unsigned blocks) {
        if (fp64) hip_clip_scale_tiles<<<blocks, threads, 0, hipStreamPerThread>>>(
            batch, norm, limit, eps, round_narrow_coef);
        else hip_clip_scale_tiles<<<blocks, threads, 0, hipStreamPerThread>>>(
            batch, norm, float(limit), float(eps), round_narrow_coef);
        return;
    });
    check_hip(hipGetLastError());
    return;
}

bool rocm_clip_has_fp64(int device) {
    hipDeviceProp_t props;
    check_hip(hipGetDeviceProperties(&props, device));
    return props.arch.hasDoubles && std::strncmp(props.gcnArchName, "gfx928", 6) != 0;
}
} // namespace jittor
#endif
