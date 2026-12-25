#ifdef IS_ROCM
#include "arg_reduce.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace jittor {
namespace {
template<class T>
__device__ bool prefer(T candidate, int candidate_index, T best, int best_index, bool minimum) {
    if (candidate_index < 0) return false;
    if (best_index < 0) return true;
    const bool candidate_nan = candidate != candidate, best_nan = best != best;
    if (candidate_nan != best_nan) return candidate_nan;
    if (candidate_nan || candidate == best) return candidate_index < best_index;
    return minimum ? candidate < best : candidate > best;
}

// Some HIP targets lower double comparisons to FP32. Compare the IEEE-754
// encoding instead, retaining the original value (including NaN payloads).
template<>
__device__ bool prefer<double>(double candidate, int candidate_index, double best,
                               int best_index, bool minimum) {
    if (candidate_index < 0) return false;
    if (best_index < 0) return true;
    uint64_t a, b;
    __builtin_memcpy(&a, &candidate, sizeof(a));
    __builtin_memcpy(&b, &best, sizeof(b));
    constexpr uint64_t sign = uint64_t(1) << 63, inf = 0x7ff0000000000000ULL;
    const bool candidate_nan = (a & ~sign) > inf, best_nan = (b & ~sign) > inf;
    if (candidate_nan != best_nan) return candidate_nan;
    if (candidate_nan || a == b || !((a | b) & ~sign)) return candidate_index < best_index;
    // Flip the sign bit for nonnegative values and reverse the negative range.
    a ^= (a & sign) ? ~uint64_t(0) : sign;
    b ^= (b & sign) ? ~uint64_t(0) : sign;
    return minimum ? a < b : a > b;
}

template<class T>
__global__ __launch_bounds__(256) void reduce_rows(const T* input, int64_t input_count,
                           const int* offsets, int rows,
                           T* values, int* indices, bool minimum) {
    __shared__ T partial_values[256];
    __shared__ int partial_indices[256];
    const int thread = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int begin = offsets[row], end = offsets[row + 1];
        const bool valid = begin >= 0 && begin <= end && int64_t(end) <= input_count;
        T best = T(0);
        int best_index = -1;
        if (valid) {
            for (int64_t position = int64_t(begin) + thread; position < end; position += blockDim.x) {
                const T candidate = input[position];
                const int index = int(position - begin);
                if (prefer(candidate, index, best, best_index, minimum)) {
                    best = candidate;
                    best_index = index;
                }
            }
        }
        partial_values[thread] = best;
        partial_indices[thread] = best_index;
        __syncthreads();
        for (int distance = 128; distance; distance >>= 1) {
            if (thread < distance && prefer(partial_values[thread + distance],
                    partial_indices[thread + distance], partial_values[thread],
                    partial_indices[thread], minimum)) {
                partial_values[thread] = partial_values[thread + distance];
                partial_indices[thread] = partial_indices[thread + distance];
            }
            __syncthreads();
        }
        if (!thread) {
            values[row] = partial_values[0];
            indices[row] = partial_indices[0];
        }
        __syncthreads();
    }
    return;
}

// For many short segments a whole 256-thread block spends most of its
// time on barriers and nearly-empty reductions. Partition each workgroup
// into logical 32-lane tiles instead. The actual offsets still determine
// each segment's bounds (including an empty segment); the width passed by
// the caller is a scheduling hint, not an alternative source of bounds.
__global__ __launch_bounds__(256) void reduce_short_rows(const float* input, int64_t input_count,
                                  const int* offsets, int rows,
                                  float* values, int* indices, bool minimum) {
    const int lane = threadIdx.x % 32;
    const int group = threadIdx.x / 32;
    for (int64_t row = int64_t(blockIdx.x) * 8 + group; row < rows; row += int64_t(gridDim.x) * 8) {
        const int begin = offsets[row], end = offsets[row + 1];
        const bool valid = begin >= 0 && begin <= end && int64_t(end) <= input_count;
        float best = 0.0f;
        int index = -1;
        if (valid) {
            for (int64_t pos = int64_t(begin) + lane; pos < end; pos += 32) {
                float candidate = input[pos];
                int id = int(pos - begin);
                if (prefer(candidate, id, best, index, minimum)) {
                    best = candidate;
                    index = id;
                }
            }
        }
        #pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            float candidate = __shfl_down(best, step, 32);
            int id = __shfl_down(index, step, 32);
            if (lane < step && prefer(candidate, id, best, index, minimum)) {
                best = candidate;
                index = id;
            }
        }
        if (lane == 0) { values[row] = best; indices[row] = index; }
    }
    return;
}

template<class T>
__device__ __forceinline__ void consider(T candidate, int id, T& value, int& index, bool minimum) {
    if (prefer(candidate, id, value, index, minimum)) {
        value = candidate;
        index = id;
    }
    return;
}

template<class T>
__device__ __forceinline__ void reduce_wave(T& value, int& index, int lane, bool minimum) {
    for (int step = warpSize / 2; step; step >>= 1) {
        const T candidate = __shfl_down(value, step);
        const int id = __shfl_down(index, step);
        if (lane < step) consider(candidate, id, value, index, minimum);
    }
    return;
}

template<class T>
__device__ __forceinline__ void reduce_block(T& value, int& index, bool minimum) {
    // 256 threads: four wave64s or eight wave32s.
    __shared__ T wave_values[8];
    __shared__ int wave_indices[8];
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    reduce_wave(value, index, lane, minimum);
    if (!lane) {
        wave_values[wave] = value;
        wave_indices[wave] = index;
    }
    __syncthreads();
    if (!wave) {
        value = lane < 256 / warpSize ? wave_values[lane] : T(0);
        index = lane < 256 / warpSize ? wave_indices[lane] : -1;
        reduce_wave(value, index, lane, minimum);
    }
    return;
}

constexpr int tile_elems = 1024;

template<class T>
__global__ __launch_bounds__(256) void reduce_rows_tiles(
        const T* input, int64_t input_count, const int* offsets,
        T* values, int* indices, bool minimum) {
    const int row = blockIdx.y;
    const int begin = offsets[row], end = offsets[row + 1];
    if (begin < 0 || begin >= end || int64_t(end) > input_count) {
        if (!threadIdx.x) {
            const int slot = row * gridDim.x + blockIdx.x;
            values[slot] = T(0);
            indices[slot] = -1;
        }
        return;
    }
    const T* src = input + begin;
    const int length = end - begin;
    constexpr int pack = 16 / sizeof(T);
    // Align to the actual segment address (input can be an offset view).
    const int misalignment = (reinterpret_cast<uintptr_t>(src) & 15) / sizeof(T);
    int head = (pack - misalignment) % pack;
    if (head > length) head = length;
    const int packed_end = length - (length - head) % pack;
    const int thread = threadIdx.x;
    T value = T(0);
    int index = -1;
    // Grid-stride over tiles, not just the nominal row width: offsets can
    // describe empty segments or segments wider than the scheduling hint.
    for (int64_t base = int64_t(head) + blockIdx.x * tile_elems;
            base < packed_end; base += gridDim.x * tile_elems) {
        const int end = base + tile_elems < packed_end ? int(base + tile_elems) : packed_end;
        for (int64_t pos = base + thread * pack; pos < end; pos += 256 * pack) {
            T lanes[pack];
            __builtin_memcpy(lanes, __builtin_assume_aligned(src + pos, 16), 16);
            #pragma unroll
            for (int k = 0; k < pack; ++k)
                consider(lanes[k], int(pos) + k, value, index, minimum);
        }
    }
    if (blockIdx.x == 0) {
        if (thread < head) consider(src[thread], thread, value, index, minimum);
        if (thread < length - packed_end)
            consider(src[packed_end + thread], packed_end + thread, value, index, minimum);
    }
    reduce_block(value, index, minimum);
    if (!thread) {
        const int slot = row * gridDim.x + blockIdx.x;
        values[slot] = value;
        indices[slot] = index;
    }
    return;
}

template<class T>
__global__ __launch_bounds__(256) void reduce_rows_combine(
        const T* partial_values, const int* partial_indices, int tiles,
        T* values, int* indices, bool minimum) {
    const int row = blockIdx.x, thread = threadIdx.x;
    const int slot = row * tiles + thread;
    T value = thread < tiles ? partial_values[slot] : T(0);
    int index = thread < tiles ? partial_indices[slot] : -1;
    reduce_block(value, index, minimum);
    if (!thread) {
        values[row] = value;
        indices[row] = index;
    }
    return;
}

template<class T>
hipError_t launch(const void* input, int64_t input_count, const int* offsets, int rows,
                  void* values, int* indices, bool minimum, hipStream_t stream,
                  int tiles, void* workspace) {
    if (tiles > 1) {
        auto* partial_values = static_cast<T*>(workspace);
        auto* partial_indices = reinterpret_cast<int*>(partial_values + rows * tiles);
        reduce_rows_tiles<T><<<dim3(tiles, rows), 256, 0, stream>>>(
            static_cast<const T*>(input), input_count, offsets, partial_values, partial_indices, minimum);
        const auto status = hipGetLastError();
        if (status != hipSuccess) return status;
        reduce_rows_combine<T><<<rows, 256, 0, stream>>>(
            partial_values, partial_indices, tiles, static_cast<T*>(values), indices, minimum);
    } else {
        reduce_rows<T><<<rows < 65535 ? rows : 65535, 256, 0, stream>>>(
            static_cast<const T*>(input), input_count, offsets, rows, static_cast<T*>(values), indices, minimum);
    }
    return hipGetLastError();
}
} // namespace

int rocm_arg_reduce_tiles(int rows, int width) {
    if (rows <= 0 || rows > 128 || width < 4096) return 1;
    const int budget = 2048 / rows;
    const int cap = budget < 128 ? budget : 128;
    const int needed = 1 + (width - 1) / tile_elems;
    return needed < cap ? needed : cap;
}

hipError_t rocm_arg_reduce(const void* input, int64_t input_count, const int* offsets,
                          int rows, int width, void* values, int* indices, RocprimScanType dtype,
                          bool minimum, hipStream_t stream, int tiles, void* workspace) {
    if (!rows) return hipSuccess;
    if (dtype == RocprimScanType::Float32 && width <= 32 && rows >= 1024) {
        int blocks = int((int64_t(rows) + 7) / 8);
        reduce_short_rows<<<blocks < 65535 ? blocks : 65535, 256, 0, stream>>>(
            static_cast<const float*>(input), input_count, offsets, rows,
            static_cast<float*>(values), indices, minimum);
        return hipGetLastError();
    }
    switch (dtype) {
        case RocprimScanType::Float32: return launch<float>(input, input_count, offsets, rows, values, indices, minimum, stream, tiles, workspace);
        case RocprimScanType::Float64: return launch<double>(input, input_count, offsets, rows, values, indices, minimum, stream, tiles, workspace);
        case RocprimScanType::Int32: return launch<int32_t>(input, input_count, offsets, rows, values, indices, minimum, stream, tiles, workspace);
        case RocprimScanType::Int64: return launch<int64_t>(input, input_count, offsets, rows, values, indices, minimum, stream, tiles, workspace);
        default: return hipErrorInvalidValue;
    }
}
} // namespace jittor
#endif // IS_ROCM
