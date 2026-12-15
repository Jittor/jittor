"""Dense bilinear border grid sampling on ROCm (FP32 opmath)."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_BORDER_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {

__device__ static inline float border_position(float normalized, unsigned extent, bool align) {
    if (isnan(normalized)) return normalized;
    if (align && extent <= 1u) return 0.f;
    float position = align ? ((normalized + 1.f) * .5f) * float(extent - 1)
                           : ((normalized + 1.f) * float(extent) - 1.f) * .5f;
    return position < 0.f ? 0.f : position > float(extent - 1) ? float(extent - 1) : position;
}

template<int CHANNELS, typename T>
__global__ __launch_bounds__(128) void rocm_border_grid_sample(const T* input, const T* grid, T* output,
    unsigned channels, unsigned height, unsigned width, unsigned points,
    unsigned channel_blocks, bool align) {
#pragma clang fp contract(off)
    unsigned point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= points) return;
    unsigned batch = blockIdx.y / channel_blocks;
    unsigned channel = (blockIdx.y % channel_blocks) * CHANNELS;
    unsigned position = 2 * (batch * points + point);
    float x = border_position(float(grid[position]), width, align);
    float y = border_position(float(grid[position + 1]), height, align);
    if (isnan(x) || isnan(y)) {
        for (unsigned c = channel; c < channels && c < channel + CHANNELS; ++c)
            output[(batch * channels + c) * points + point] = T(x + y);
        return;
    }
    unsigned ix = unsigned(x), iy = unsigned(y);
    float dx = x - float(ix), dy = y - float(iy);
    float dnx = float(ix + 1) - x, dny = float(iy + 1) - y;
    unsigned offset = iy * width + ix;
    for (unsigned c = channel; c < channels && c < channel + CHANNELS; ++c) {
        const T* channel_input = input + (batch * channels + c) * height * width + offset;
        float a = float(channel_input[0]);
        float b = iy + 1 < height ? float(channel_input[width]) : 0.f;
        float d = ix + 1 < width ? float(channel_input[1]) : 0.f;
        float e = iy + 1 < height && ix + 1 < width ? float(channel_input[width + 1]) : 0.f;
        output[(batch * channels + c) * points + point] =
            T(a * dnx * dny + b * dnx * dy + d * dx * dny + e * dx * dy);
    }
}
}
'''
_BORDER_SOURCE = r'''
constexpr unsigned threads = 128;
const unsigned batches = in0->shape[0];
const unsigned channels = in0->shape[1];
const unsigned points = out0->shape[2] * out0->shape[3];
const unsigned channel_blocks = (channels + %(tile)d - 1) / %(tile)d;
const dim3 blocks((points + threads - 1) / threads, batches * channel_blocks);
rocm_border_grid_sample<%(tile)d><<<blocks, threads>>>(in0_p, in1_p, out0_p,
    channels, in0->shape[2], in0->shape[3], points, channel_blocks, %(align)d);
CHECK(hipGetLastError() == hipSuccess);
'''
# Reuse each grid coordinate across a small channel tile while adjacent
# lanes read adjacent coordinates and write adjacent output points.
_BORDER_SOURCES = {align: _BORDER_SOURCE % {'tile': 4, 'align': align} for align in (False, True)}


def supports_border(input, grid, mode, padding_mode, align_corners):
    if (mode != 'bilinear' or padding_mode != 'border' or type(align_corners) is not bool
            or not isinstance(input, jt.Var) or not isinstance(grid, jt.Var)
            or jt.flags.amp_reg or jt.flags.cuda_kernel_math != 'strict'
            or _output_requires_grad(input, grid)
            or input.ndim != 4 or grid.ndim != 4
            or dtype_name(input.dtype) not in ('float32', 'float16', 'bfloat16') or input.dtype != grid.dtype
            or not input._storage_is_contiguous() or not grid._storage_is_contiguous()
            or input._storage_offset() or grid._storage_offset()):
        return False
    n, channels, height, width = input.shape
    batch, oh, ow, coords = grid.shape
    if (n != batch or coords != 2 or min(n, channels, height, width, oh, ow) <= 0
            or max(height, width) >= 2**24 or n * channels > 65535
            or max(input.numel(), grid.numel(), n * channels * oh * ow) >= 2**31):
        return False
    target = ('rocm', jt.current_device())
    return jt.core.dispatch_context([input]) == jt.core.dispatch_context([grid]) == target


def border_sample(input, grid, mode, padding_mode, align_corners):
    shape = [input.shape[0], input.shape[1], grid.shape[1], grid.shape[2]]
    return _stop_grad_outputs(jt.code(shape, input.dtype, [input, grid], backend='rocm',
                                      cuda_header=_BORDER_HEADER, cuda_src=_BORDER_SOURCES[align_corners]))


_TRAIN_HEADER = r'''
#include <hip/hip_runtime.h>
#include <cmath>
namespace jittor {
struct GridBorderPoint {
    int x0, x1, y0, y1;
    float dx, dy, ux, uy, sx, sy;
};

__device__ __forceinline__ float position(float coord, int extent, bool align) {
    if (isnan(coord)) return coord;
    if (align && extent <= 1) return 0.f;
    return align ? (coord + 1.f) * .5f * (extent - 1)
                 : ((coord + 1.f) * extent - 1.f) * .5f;
}

__device__ __forceinline__ GridBorderPoint grid_border_point(
    const float* xy, int h, int w, bool align) {
    float x = position(xy[0], w, align), y = position(xy[1], h, align);
    GridBorderPoint point{};
    if (x >= 0.f && x <= (float)(w - 1)) point.sx = .5f * (align ? w - 1 : w);
    if (y >= 0.f && y <= (float)(h - 1)) point.sy = .5f * (align ? h - 1 : h);
    // Clamp leaves NaN coordinates on the non-differentiable branch.
    // The gfx928 float-to-index conversion in floor_int maps NaN to zero.
    // Preserve the NaN weights so those indexed neighbors get the same VJP.
    const bool xn = isnan(x), yn = isnan(y);
    if (!xn) x = fminf(fmaxf(x, 0.f), (float)(w - 1));
    if (!yn) y = fminf(fmaxf(y, 0.f), (float)(h - 1));
    point.x0 = xn ? 0 : (int)x; point.y0 = yn ? 0 : (int)y;
    point.x1 = point.x0 + 1; point.y1 = point.y0 + 1;
    point.dx = x - point.x0; point.dy = y - point.y0;
    point.ux = point.x1 - x; point.uy = point.y1 - y;
    return point;
}

__device__ __forceinline__ float border_grad_term(
        float neg0, float pos0, float w0, float neg1, float pos1, float w1, float g, float s) {
    const float gs = g * s;
    if (isfinite(gs) && (gs != 0.f || g == 0.f)) {
        const float k0 = w0 * gs, k1 = w1 * gs;
        return (pos0 * k0 - neg0 * k0) + (pos1 * k1 - neg1 * k1);
    }
    const float d0 = (pos0 - neg0) * w0 + (pos1 - neg1) * w1;
    if (isfinite(d0)) return (d0 * g) * s;
    return (((pos0 * w0) * g - (neg0 * w0) * g) + ((pos1 * w1) * g - (neg1 * w1) * g)) * s;
}

__device__ __forceinline__ float read_border_neighbor(const float* plane, int y, int x, int h, int w) {
    return y < h && x < w ? plane[y * w + x] : 0.f;
}

template<bool align>
__global__ void grid_border_fwd(const float* x, const float* grid, float* out,
                                int channels, int h, int w, int points) {
#pragma clang fp contract(off)
    const int batch = blockIdx.y;
    const int pt = blockIdx.x * blockDim.x + threadIdx.x;
    if (pt >= points) return;
    auto p = grid_border_point(grid + 2 * (batch * points + pt), h, w, align);
    for (int channel = 0; channel < channels; ++channel) {
        int plane_id = batch * channels + channel;
        const float* src = x + plane_id * h * w;
        const float a = read_border_neighbor(src, p.y0, p.x0, h, w);
        const float b = read_border_neighbor(src, p.y1, p.x0, h, w);
        const float c = read_border_neighbor(src, p.y0, p.x1, h, w);
        const float d = read_border_neighbor(src, p.y1, p.x1, h, w);
        const float value = a * p.ux * p.uy + b * p.ux * p.dy + c * p.dx * p.uy + d * p.dx * p.dy;
        out[plane_id * points + pt] = value;
    }
}

template<bool align>
__global__ void grid_border_dgrid(const float* x, const float* grid, const float* dy,
                                  float* dgrid, int channels, int h, int w, int points) {
#pragma clang fp contract(off)
    const int batch = blockIdx.y;
    const int pt = blockIdx.x * blockDim.x + threadIdx.x;
    if (pt >= points) return;
    const int record = 2 * (batch * points + pt);
    auto p = grid_border_point(grid + record, h, w, align);
    float u = 0.f, v = 0.f;
    if (p.sx != 0.f || p.sy != 0.f) {
        for (int channel = 0; channel < channels; ++channel) {
            const int plane_id = batch * channels + channel;
            const float* src = x + plane_id * h * w;
            const float g = dy[plane_id * points + pt];
            const float a = read_border_neighbor(src, p.y0, p.x0, h, w);
            const float b = read_border_neighbor(src, p.y1, p.x0, h, w);
            const float c = read_border_neighbor(src, p.y0, p.x1, h, w);
            const float d = read_border_neighbor(src, p.y1, p.x1, h, w);
            if (p.sx != 0.f) u += border_grad_term(a, c, p.uy, b, d, p.dy, g, p.sx);
            if (p.sy != 0.f) v += border_grad_term(a, b, p.ux, c, d, p.dx, g, p.sy);
        }
    }
    dgrid[record] = u;
    dgrid[record+1] = v;
}

template<bool align, int Tile>
__global__ void grid_border_dinput(const float* grid, const float* dy, float* dst,
                                   int channels, int h, int w, int points) {
#pragma clang fp contract(off)
    const int plane = blockIdx.y, batch = plane / channels;
    const int area = h * w;
    extern __shared__ float bins[];
    for (int i = threadIdx.x; i < area; i += blockDim.x) bins[i] = 0.f;
    __syncthreads();
    const int start = blockIdx.x * Tile;
    const int end = min(start + Tile, points);
    for (int pt = start + threadIdx.x; pt < end; pt += blockDim.x) {
        auto p = grid_border_point(grid + 2 * (batch * points + pt), h, w, align);
        const float g = dy[plane * points + pt];
        const int i = p.y0 * w + p.x0;
        atomicAdd(bins + i, (g * p.uy) * p.ux);
        if (p.y1 < h) atomicAdd(bins + i + w, (g * p.dy) * p.ux);
        if (p.x1 < w) atomicAdd(bins + i + 1, (g * p.uy) * p.dx);
        if (p.y1 < h && p.x1 < w) atomicAdd(bins + i + w + 1, (g * p.dy) * p.dx);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < area; i += blockDim.x)
        if (bins[i] != 0.f) atomicAdd(dst + plane * area + i, bins[i]);
}

__global__ void grid_border_clear(float* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = 0.f;
}

}
'''


# A block accumulates one tile from one input plane. Short planes keep the
# histogram in LDS. The global atomics merge only the block's nonzero bins.
@lru_cache(maxsize=4)
def _forward_source(align):
    return f"""
    const int batches=in0->shape[0], channels=in0->shape[1];
    const int height=in0->shape[2], width=in0->shape[3];
    const int points=in1->shape[1]*in1->shape[2];
    grid_border_fwd<{int(align)}><<<dim3((points+127)/128,batches),128>>>(
        in0_p,in1_p,out0_p,channels,height,width,points);
    CHECK(hipGetLastError()==hipSuccess);
    """


@lru_cache(maxsize=4)
def _backward_source(align):
    return f"""
    const int batches=in0->shape[0], channels=in0->shape[1];
    const int height=in0->shape[2], width=in0->shape[3];
    const int area=height*width, points=in1->shape[1]*in1->shape[2];
    const int planes=batches*channels, tiles=(points+1023)/1024;
    grid_border_clear<<<(planes*area+255)/256,256>>>(out0_p,planes*area);
    grid_border_dinput<{int(align)},1024><<<dim3(tiles,planes),256,area*sizeof(float)>>>(
        in1_p,in2_p,out0_p,channels,height,width,points);
    grid_border_dgrid<{int(align)}><<<dim3((points+127)/128,batches),128>>>(
        in0_p,in1_p,in2_p,out1_p,channels,height,width,points);
    CHECK(hipGetLastError()==hipSuccess);
    """


def _forward(x, grid, align):
    shape = (*x.shape[:2], *grid.shape[1:3])
    return jt.code(shape, x.dtype, [x, grid], backend='rocm',
                   cuda_header=_TRAIN_HEADER, cuda_src=_forward_source(align))


def _backward(x, grid, dy, align):
    return tuple(jt.code([x.shape, grid.shape], [x.dtype, grid.dtype], [x, grid, dy],
                         backend='rocm', cuda_header=_TRAIN_HEADER, cuda_src=_backward_source(align)))


class _BorderGradient(jt.Function):
    def __init__(self, align):
        self.align = align

    def execute(self, x, grid, dy):
        self.saved = x, grid, dy
        contiguous_dy = dy if dy._storage_is_contiguous() else dy.contiguous()
        return _backward(x, grid, contiguous_dy, self.align)

    def grad(self, ddx, ddg):
        from jittor.nn.functional.grid import grid_sampler_2d
        x, grid, dy = self.saved
        with jt.enable_grad():
            sampled = grid_sampler_2d(x, grid, 'bilinear', 'border', self.align)
            dx, dg = jt.grad((sampled * dy).sum(), [x, grid], retain_graph=True)
            factors = [(d * seed).sum() for d, seed in zip((dx, dg), (ddx, ddg)) if seed is not None]
            return tuple(jt.grad(sum(factors), [x, grid, dy], retain_graph=True)) if factors else (None,) * 3


class _BorderSampler(jt.Function):
    def __init__(self, align):
        self.align = align

    def execute(self, x, grid):
        self.saved = x, grid
        return _forward(x, grid, self.align)

    def grad(self, dy):
        return _BorderGradient(self.align)(*self.saved, dy)


def supports_training(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False):
    if (mode != 'bilinear' or padding_mode != 'border' or type(align_corners) is not bool
            or jt.flags.amp_reg or not all(isinstance(t, jt.Var) and t.ndim == 4
                                          and dtype_name(t.dtype) == 'float32' for t in (x, grid))):
        return False
    n, c, h, w = x.shape
    points = grid.shape[1] * grid.shape[2]
    # Bound LDS per block to 16 KiB and keep signed offset products in range.
    if not (n == grid.shape[0] and grid.shape[3] == 2 and 0 < n * c < 65536
            and 0 < h * w <= 4096 and 2048 <= points <= (1 << 19)
            and points * n * c < (1 << 28)
            and all(t._storage_is_contiguous() and not t._storage_offset() for t in (x, grid))):
        return False
    context = tuple(jt.core.dispatch_context([x, grid]))
    return context == ('rocm', jt.current_device())


def training_grid_sample(x, grid, mode, padding_mode, align_corners):
    return _BorderSampler(align_corners)(x, grid)
