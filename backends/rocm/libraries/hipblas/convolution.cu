#include "convolution.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <algorithm>
#include <climits>
#include <type_traits>

namespace jittor {
namespace {
template<class T, class Index>
__global__ void columns_kernel(const T* x, T* columns, Index count,
    int channels, int height, int width, int kh, int kw, int tile_spatial, int ow,
    int spatial_offset, int sh, int sw, int ph, int pw, int dh, int dw) {
    using Coordinate = typename std::conditional<sizeof(Index) == 4, int, int64_t>::type;
    const Index inner = Index(channels) * kh * kw;
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
            i < count; i += Index(gridDim.x) * blockDim.x) {
        const Index p = i % tile_spatial + spatial_offset;
        const Index k = i / tile_spatial % inner, n = i / tile_spatial / inner;
        const Coordinate h = Coordinate(p / ow) * sh - ph + Coordinate(k / kw % kh) * dh;
        const Coordinate w = Coordinate(p % ow) * sw - pw + Coordinate(k % kw) * dw;
        columns[i] = h >= 0 && h < height && w >= 0 && w < width
            ? x[((n * channels + k / (kh * kw)) * height + h) * width + w] : T(0.f);
    }
    return;
}

__global__ void bias_kernel(float* y, const float* bias, int64_t count,
                          int channels, int spatial) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            i < count; i += (int64_t)gridDim.x * blockDim.x)
        y[i] += bias[i / spatial % channels];
    return;
}

unsigned blocks(int64_t count) { return (unsigned)std::min<int64_t>((count+255)/256, 65535); }

// The generic columns layout is unchanged; avoid the expensive 64-bit
// quotient/remainder instructions on tensors whose addressing fits in 32 bits.
// Bound the entire iteration and signed spatial expression, not just the
// workspace allocation (a tiled workspace may address a much larger image).
bool compact_columns(int64_t count, int channels, int height, int width, int kh, int kw,
        int tile_spatial, int ow, int spatial_offset, int sh, int sw, int ph, int pw, int dh, int dw) {
    if (count <= 0 || count > INT_MAX || channels <= 0 || height <= 0 || width <= 0
            || kh <= 0 || kw <= 0 || tile_spatial <= 0 || ow <= 0 || spatial_offset < 0
            || sh <= 0 || sw <= 0 || ph < 0 || pw < 0 || dh <= 0 || dw <= 0)
        return false;
    const int64_t taps = int64_t(kh) * kw;
    const int64_t image = int64_t(height) * width;
    if (taps > INT_MAX / channels || image > INT_MAX / channels) return false;
    const int64_t inner = taps * channels;
    const int64_t rows = count / tile_spatial;
    // Each call owns an integral number of packed input batches (including
    // the single-batch offset tiles). Use division to bound all products.
    if (count % tile_spatial || rows % inner || rows / inner > INT_MAX / (image * channels))
        return false;
    const int64_t last = int64_t(spatial_offset) + tile_spatial - 1;
    return last <= INT_MAX && last / ow * sh + int64_t(kh - 1) * dh <= INT_MAX
                        && int64_t(ow - 1) * sw + int64_t(kw - 1) * dw <= INT_MAX;
}

template<class T>
hipError_t launch_columns(const T* x, T* columns, int64_t count,
    int channels, int height, int width, int kh, int kw, int tile_spatial, int ow,
    int spatial_offset, int sh, int sw, int ph, int pw, int dh, int dw, hipStream_t stream) {
    if (!count) return hipSuccess;
    if (compact_columns(count, channels, height, width, kh, kw, tile_spatial, ow,
                        spatial_offset, sh, sw, ph, pw, dh, dw))
        columns_kernel<T, uint32_t><<<blocks(count), 256, 0, stream>>>(x, columns, uint32_t(count),
            channels, height, width, kh, kw, tile_spatial, ow, spatial_offset, sh, sw, ph, pw, dh, dw);
    else
        columns_kernel<T, int64_t><<<blocks(count), 256, 0, stream>>>(x, columns, count,
            channels, height, width, kh, kw, tile_spatial, ow, spatial_offset, sh, sw, ph, pw, dh, dw);
    return hipGetLastError();
}
} // namespace

hipError_t hip_conv_columns(const float* x, float* columns, int64_t count,
    int channels, int height, int width, int kh, int kw, int tile_spatial, int ow,
    int spatial_offset, int sh, int sw, int ph, int pw, int dh, int dw, hipStream_t stream) {
    return launch_columns(x, columns, count, channels, height, width, kh, kw,
        tile_spatial, ow, spatial_offset, sh, sw, ph, pw, dh, dw, stream);
}

hipError_t hip_conv_columns_half(const void* x, void* columns, int64_t count,
    int channels, int height, int width, int kh, int kw, int tile_spatial, int ow,
    int spatial_offset, int sh, int sw, int ph, int pw, int dh, int dw,
    bool bf16, hipStream_t stream) {
    if (bf16)
        return launch_columns(static_cast<const hip_bfloat16*>(x), static_cast<hip_bfloat16*>(columns),
            count,channels,height,width,kh,kw,tile_spatial,ow,spatial_offset,sh,sw,ph,pw,dh,dw,stream);
    return launch_columns(static_cast<const __half*>(x), static_cast<__half*>(columns),
        count,channels,height,width,kh,kw,tile_spatial,ow,spatial_offset,sh,sw,ph,pw,dh,dw,stream);
}

hipError_t hip_conv_bias(float* y, const float* bias, int64_t count,
                        int channels, int spatial, hipStream_t stream) {
    bias_kernel<<<blocks(count), 256, 0, stream>>>(y, bias, count, channels, spatial);
    return hipGetLastError();
}
} // namespace jittor
