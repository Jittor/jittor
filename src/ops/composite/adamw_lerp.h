#pragma once
#include <cmath>

namespace jittor {

// CUDA foreach lerp rounds the difference first, then interpolates from
// the nearer endpoint. For large weights use the complement of the rounded
// FP32 weight, which can differ from casting beta1 directly.
__device__ __forceinline__ float adamw_lerp(float m, float grad, float weight) {
    const float delta = grad - m;
    return weight < 0.5f ? fmaf(weight, delta, m)
                         : fmaf(-(1.0f - weight), delta, grad);
}

} // jittor
