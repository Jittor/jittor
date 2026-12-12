#pragma once
#include <hip/hip_runtime_api.h>
#include <cstdint>

namespace jittor {

// All directions describe the same grouped cross-correlation. x and y may
// have different spatial extents, including a transposed output-padding tail.
struct HipConv3dGeometry {
    int64_t n, ic, oc, groups;
    int64_t in[3], out[3], kernel[3], stride[3], pad[3], dilation[3];
};

enum class HipConv3dType { F16, BF16, F32, F64 };

hipError_t hip_conv3d_direct(const void* a, const void* b, void* result,
    const HipConv3dGeometry& geometry, int direction, HipConv3dType dtype,
    int64_t result_count, hipStream_t stream);

} // namespace jittor
