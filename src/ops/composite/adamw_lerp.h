#pragma once
#include <cmath>

namespace jittor {

// CUDA foreach lerp rounds the difference first, then interpolates from
// the nearer endpoint. For large weights use the complement of the rounded
// FP32 weight, which can differ from casting beta1 directly.
__device__ __forceinline__ float adamw_lerp(float m, float grad, float weight) {
    const float delta = __fsub_rn(grad, m);
    return weight < 0.5f ? fmaf(weight, delta, m)
                         : fmaf(-(1.0f - weight), delta, grad);
}

// Both the graph and ready-gradient kernels round mul_, addcmul_ and
// addcdiv_ at the same boundaries as the FP32 foreach operations.
template <bool RecipCorrection = false, typename Step>
__device__ __forceinline__ void adamw_foreach_element(
    const Step& s, float grad, float& p, float& m, float& v
) {
    const float param = __fmul_rn(p, s.decay);
    m = adamw_lerp(m, grad, s.one_minus_beta1);
    v = fmaf(s.one_minus_beta2, __fmul_rn(grad, grad), __fmul_rn(s.beta2, v));
    const float denom = RecipCorrection
        ? (__fmul_rn(__fsqrt_rn(v), s.inv_correction) + s.eps)
        : (__fdiv_rn(__fsqrt_rn(v), s.correction) + s.eps);
    p = fmaf(-s.step_size, __fdiv_rn(m, denom), param);
}

} // jittor
