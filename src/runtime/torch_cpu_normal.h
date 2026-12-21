#pragma once
#include "runtime/rng_state.h"
#include <cmath>
#include <limits>

// CPU JIT kernels enable OpenMP. Share the sequence implementation with
// the serial core entry point used by previously compiled kernels.
namespace jittor {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

template<class T>
T torch_uniform(TorchCpuNormal& state) {
    constexpr int bits = std::numeric_limits<T>::digits;
    uint64 raw = state.engine();
    if (bits > 32) raw = (raw << 32) | state.engine();
    constexpr uint64 range = uint64(1) << bits;
    return T(raw & (range - 1)) / T(range);
}

inline double torch_scalar_normal(TorchCpuNormal& state) {
    if (state.has_spare) {
        state.has_spare = false;
        return state.spare;
    }
    const double angle = kTwoPi * torch_uniform<double>(state);
    const double radius = std::sqrt(-2.0 * std::log1p(-torch_uniform<double>(state)));
    state.spare = radius * std::sin(angle);
    state.has_spare = true;
    return radius * std::cos(angle);
}

template<class T>
void torch_normal_block(T* values) {
    for (int lane = 0; lane < 8; ++lane) {
        const T radius = std::sqrt(T(-2) * std::log(T(1) - values[lane]));
        const T angle = T(kTwoPi) * values[lane + 8];
        values[lane] = radius * std::cos(angle);
        values[lane + 8] = radius * std::sin(angle);
    }
}

template<class T>
void fill_torch_normal(TorchCpuNormal& state, T* output, int64 size) {
    // ATen CPU uses a cached scalar Box–Muller for short tensors. Contiguous
    // draws from 16 elements use blocks of eight radii and eight angles.
    // When the tail overlaps a full block, ATen redraws the last 16 entries.
    // Its architecture-specific vector math can round bulk FP32 differently.
    if (size < 16) {
        for (int64 i = 0; i < size; ++i) output[i] = T(torch_scalar_normal(state));
        return;
    }
    for (int64 i = 0; i < size; ++i) output[i] = torch_uniform<T>(state);
    // Keep the MT stream strictly sequential. Only the independent Box-Muller
    // transforms run in parallel, with a barrier before the overlapping tail.
    const int64 blocks = size / 16;
#ifdef _OPENMP
    if (size >= 262144) {
        #pragma omp parallel for schedule(static)
        for (int64 i = 0; i < blocks; ++i) torch_normal_block(output + i * 16);
    } else
#endif
    {
        for (int64 i = 0; i < blocks; ++i) torch_normal_block(output + i * 16);
    }
    if (size % 16) {
        auto* tail = output + size - 16;
        for (int i = 0; i < 16; ++i) tail[i] = torch_uniform<T>(state);
        torch_normal_block(tail);
    }
}

} // namespace

} // namespace jittor
