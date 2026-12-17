"""Tiled HIP normalization for class-index cross entropy, log-softmax, logsumexp, and wide softmax."""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

_FLOATS = {'float32', 'float16', 'bfloat16'}
_TILE = 4096
_MAX_PARTIALS = 1 << 21  # 16 MiB of row statistics.


def _geometry(x):
    if (not isinstance(x, jt.Var) or x.ndim < 2
            or (jt.flags.amp_reg and not torch_autocast_active())
            or not x._storage_is_contiguous() or dtype_name(x.dtype) not in _FLOATS):
        return False
    width = x.shape[-1]
    if not 1024 <= width < (1 << 31) or x.numel() < (1 << 16):
        return False
    return x.numel() // width * ((width + _TILE - 1) // _TILE) <= _MAX_PARTIALS


def supports_cross_entropy(x, target, weight):
    return (_geometry(x) and x.ndim == 2 and target.shape == weight.shape == (x.shape[0],)
            and dtype_name(target.dtype) in ('int32', 'int64')
            and dtype_name(weight.dtype) == 'float32')


def supports_log_softmax(x, log=False, zero_all_neg_inf=False, dim=-1):
    return (log and not zero_all_neg_inf and _geometry(x)
            and dim in (-1, x.ndim - 1))


def supports_logsumexp(x, dim=-1, keepdim=False):
    if not _geometry(x):
        return False
    if not isinstance(dim, int):
        return False
    return dim in (-1, x.ndim - 1)


def supports_wide_softmax(x, zero_all_neg_inf=False):
    return (not zero_all_neg_inf and _geometry(x) and x.shape[-1] > 8192)


_HEADER = r'''
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

template<class T, int N> struct alignas(sizeof(T)*N) LossPack { T value[N]; };

// One partial per physical wave; all waves read the small LDS array. The
// final barrier protects readers when the next reduction reuses the array.
template <bool maximum>
__device__ static float row_reduce(float value, float* shared) {
    const int lane = threadIdx.x % warpSize, group = threadIdx.x / warpSize;
    for (int delta = warpSize / 2; delta; delta >>= 1) {
        float next = __shfl_down(value, delta);
        value = maximum ? fmaxf(value, next) : value + next;
    }
    if (!lane) shared[group] = value;
    __syncthreads();
    value = shared[0];
    #pragma unroll
    for (int i = 1; i < 256 / warpSize; ++i)
        value = maximum ? fmaxf(value, shared[i]) : value + shared[i];
    __syncthreads();
    return value;
}
'''

_PARTIALS_HEADER = r'''
template<class T, int N>
__global__ __launch_bounds__(256) static void loss_row_tiles(const T* x, float* partials, uint32_t width, uint32_t tiles) {
    constexpr int items = 16;
    const uint32_t row = blockIdx.x / tiles;
    const uint32_t start = (blockIdx.x % tiles) * (256 * items) + threadIdx.x * N;
    const T* input = x + int64_t(row) * width;
    using Pack = LossPack<T, N>;
    __shared__ float shared[8];
    float value[items];
    float maximum = -INFINITY;
    bool has_nan = false;
    #pragma unroll
    for (int i = 0; i < items / N; ++i) {
        const uint32_t column = start + 256 * i * N;
        Pack pack;
        if (column < width) pack = *reinterpret_cast<const Pack*>(input + column);
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const float v = column < width ? float(pack.value[k]) : -INFINITY;
            value[i * N + k] = v;
            if (isnan(v)) has_nan = true;
            else maximum = fmaxf(maximum, v);
        }
    }
    const float any_nan = row_reduce<false>(has_nan ? 1.f : 0.f, shared);
    maximum = row_reduce<true>(maximum, shared);
    // A tile of only -Inf contributes zero weight to any finite row. NaNs
    // still propagate through both maximum and total.
    const float shift = maximum == -INFINITY ? 0.f : maximum;
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < items; ++i)
        total += expf(value[i] - shift);
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) {
        partials[2 * blockIdx.x] = any_nan > 0.f ? NAN : maximum;
        partials[2 * blockIdx.x + 1] = any_nan > 0.f ? NAN : total;
    }
    return;
}
'''

_PARTIALS = r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t tiles = (width + 4095u) / 4096u;
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && (reinterpret_cast<uintptr_t>(in0_p) & (pack*sizeof(in0_type)-1)) == 0)
    loss_row_tiles<in0_type, pack><<<out0->shape[0], 256>>>(in0_p, out0_p, width, tiles);
else
    loss_row_tiles<in0_type, 1><<<out0->shape[0], 256>>>(in0_p, out0_p, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''

_COMBINE = r'''
__global__ __launch_bounds__(256) static void loss_row_stats(const float* partials, float* stats, const int tiles) {
    const int row = blockIdx.x;
    const float* data = partials + int64_t(row) * tiles * 2;
    __shared__ float shared[8];
    float maximum = -INFINITY;
    bool has_nan = false;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
        const float top = data[2 * tile];
        if (isnan(top)) has_nan = true;
        else maximum = fmaxf(maximum, top);
    }
    const float any_nan = row_reduce<false>(has_nan ? 1.f : 0.f, shared);
    maximum = row_reduce<true>(maximum, shared);
    float total = 0.f;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
        const float top = data[2 * tile];
        total += data[2 * tile + 1] * (top == maximum ? 1.f : expf(top - maximum));
    }
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) {
        stats[2 * row] = any_nan > 0.f ? NAN : maximum;
        stats[2 * row + 1] = any_nan > 0.f ? NAN : logf(total);
    }
    return;
}
const int rows = out0->shape[0];
loss_row_stats<<<rows, 256>>>(in0_p, out0_p, in0->shape[0] / rows);
CHECK(hipGetLastError() == hipSuccess);
'''


def _row_stats(x):
    width = x.shape[-1]
    rows = x.numel() // width
    tiles = (width + _TILE - 1) // _TILE
    partials = jt.code((rows * tiles, 2), 'float32', [x], backend='rocm',
                       cuda_header=_HEADER + _PARTIALS_HEADER, cuda_src=_PARTIALS)
    return _stop_grad_outputs(jt.code((rows, 2), 'float32', [partials], backend='rocm',
                                      cuda_header=_HEADER, cuda_src=_COMBINE))


_ROW_SUM_PARTIALS_HEADER = r'''
template<class T, int N>
__global__ __launch_bounds__(256) static void loss_row_sum_tiles(const T* x, float* partials, uint32_t width, uint32_t tiles) {
    constexpr int items = 16;
    const uint32_t row = blockIdx.x / tiles;
    const uint32_t start = (blockIdx.x % tiles) * (256 * items) + threadIdx.x * N;
    const T* input = x + int64_t(row) * width;
    using Pack = LossPack<T, N>;
    __shared__ float shared[8];
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < items / N; ++i) {
        const uint32_t column = start + 256 * i * N;
        if (column < width) {
            const Pack pack = *reinterpret_cast<const Pack*>(input + column);
            #pragma unroll
            for (int k = 0; k < N; ++k) total += float(pack.value[k]);
        }
    }
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) partials[blockIdx.x] = total;
    return;
}
'''

_ROW_SUM_PARTIALS = r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t tiles = (width + 4095u) / 4096u;
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && (reinterpret_cast<uintptr_t>(in0_p) & (pack*sizeof(in0_type)-1)) == 0)
    loss_row_sum_tiles<in0_type, pack><<<out0->shape[0], 256>>>(in0_p, out0_p, width, tiles);
else
    loss_row_sum_tiles<in0_type, 1><<<out0->shape[0], 256>>>(in0_p, out0_p, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''

_ROW_SUM_COMBINE = r'''
__global__ __launch_bounds__(256) static void loss_row_sum_combine(const float* partials, float* sums, const int tiles) {
    const int row = blockIdx.x;
    const float* data = partials + int64_t(row) * tiles;
    __shared__ float shared[8];
    float total = 0.f;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x)
        total += data[tile];
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) sums[row] = total;
    return;
}
const int rows = out0->shape[0];
loss_row_sum_combine<<<rows, 256>>>(in0_p, out0_p, in0->shape[0] / rows);
CHECK(hipGetLastError() == hipSuccess);
'''


def _row_sum(x):
    width = x.shape[-1]
    rows = x.numel() // width
    tiles = (width + _TILE - 1) // _TILE
    partials = jt.code((rows * tiles,), 'float32', [x], backend='rocm',
                       cuda_header=_HEADER + _ROW_SUM_PARTIALS_HEADER, cuda_src=_ROW_SUM_PARTIALS)
    return _stop_grad_outputs(jt.code((rows,), 'float32', [partials], backend='rocm',
                                      cuda_header=_HEADER, cuda_src=_ROW_SUM_COMBINE))


_ROW_DOT_PARTIALS_HEADER = r'''
template<class T, int N>
__global__ __launch_bounds__(256) static void loss_row_dot_tiles(const T* a, const T* b, float* partials, uint32_t width, uint32_t tiles) {
    constexpr int items = 16;
    const uint32_t row = blockIdx.x / tiles;
    const uint32_t start = (blockIdx.x % tiles) * (256 * items) + threadIdx.x * N;
    const int64_t base = int64_t(row) * width;
    using Pack = LossPack<T, N>;
    __shared__ float shared[8];
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < items / N; ++i) {
        const uint32_t column = start + 256 * i * N;
        if (column < width) {
            const Pack pa = *reinterpret_cast<const Pack*>(a + base + column);
            const Pack pb = *reinterpret_cast<const Pack*>(b + base + column);
            #pragma unroll
            for (int k = 0; k < N; ++k) total += float(pa.value[k]) * float(pb.value[k]);
        }
    }
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) partials[blockIdx.x] = total;
    return;
}
'''

_ROW_DOT_PARTIALS = r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t tiles = (width + 4095u) / 4096u;
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_row_dot_tiles<in0_type, pack><<<out0->shape[0], 256>>>(in0_p, in1_p, out0_p, width, tiles);
else
    loss_row_dot_tiles<in0_type, 1><<<out0->shape[0], 256>>>(in0_p, in1_p, out0_p, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''


def _row_dot(a, b):
    width = a.shape[-1]
    rows = a.numel() // width
    tiles = (width + _TILE - 1) // _TILE
    partials = jt.code((rows * tiles,), 'float32', [a, b], backend='rocm',
                       cuda_header=_HEADER + _ROW_DOT_PARTIALS_HEADER, cuda_src=_ROW_DOT_PARTIALS)
    return _stop_grad_outputs(jt.code((rows,), 'float32', [partials], backend='rocm',
                                      cuda_header=_HEADER, cuda_src=_ROW_SUM_COMBINE))


_BACKWARD_HEADER = r'''
template<class T, class I, class O, int N>
__global__ __launch_bounds__(256) static void loss_row_gradient(const T* x, const I* target,
        const float* stats, const float* scale, O* dx, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const int64_t candidate = target[row];
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float g = scale[row], top = stats[2 * row], logsum = stats[2 * row + 1];
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t column = start + 256 * i * N;
            if (column < width) {
                Out result;
                // An inactive row can have nonfinite logits or a nonfinite
                // upstream scale (for example, an all-ignored mean).
                if (candidate < 0) {
                    #pragma unroll
                    for (int k = 0; k < N; ++k) result.value[k] = O(0.f);
                } else {
                    In values = *reinterpret_cast<const In*>(x + base + column);
                    #pragma unroll
                    for (int k = 0; k < N; ++k) {
                        const float p = expf((float(values.value[k]) - top) - logsum);
                        result.value[k] = O(p * g - (column + k == candidate ? g : 0.f));
                    }
                }
                *reinterpret_cast<Out*>(dx + base + column) = result;
            }
        }
    }
    return;
}
'''

_BACKWARD = r'''
const uint32_t width = out0->shape[1];
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = uint32_t(out0->shape[0]) * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_row_gradient<in0_type, in1_type, out0_type, pack><<<grid, 256>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, blocks, width, tiles);
else
    loss_row_gradient<in0_type, in1_type, out0_type, 1><<<grid, 256>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, blocks, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''


class _CrossEntropyGradient(jt.Function):
    def execute(self, x, target, scale, stats):
        self.saved = x, target, scale
        return jt.code(x.shape, x.dtype, [x, target, stats, scale.contiguous()], backend='rocm',
                       cuda_header=_HEADER + _BACKWARD_HEADER, cuda_src=_BACKWARD)

    def grad(self, ddx):
        x, target, scale = self.saved
        # Rebuild the differentiable probabilities only for higher derivatives.
        active = target >= 0
        row_active = active.reshape((-1, 1)).broadcast(x.shape)
        x_float = jt.ternary(row_active, x.float32(), jt.zeros_like(x, dtype='float32'))
        ddx_float = ddx.float32()
        shift = x_float - x_float.max([1], keepdims=True)
        exponent = shift.exp()
        probability = exponent / exponent.sum([1], keepdims=True)
        inner = (probability * ddx_float).sum([1], keepdims=True)
        dx = probability * (ddx_float - inner) * scale.reshape((-1, 1))
        safe = jt.ternary(active, target, jt.zeros_like(target))
        picked = ddx_float.reindex(scale.shape, ['i0', '@e0(i0)'], extras=[safe])
        dscale = jt.ternary(active, inner.reshape(scale.shape) - picked, jt.zeros_like(scale))
        return jt.ternary(row_active, dx, jt.zeros_like(dx)).cast(x.dtype), None, dscale, None


class _FusedCrossEntropyRows(jt.Function):
    def execute(self, x, target, weight):
        stats = _row_stats(x)
        # The owner bounds-checks all classes before calling this provider.
        active = weight != 0
        safe = jt.ternary(active, target, jt.zeros_like(target))
        picked = x.reindex(target.shape, ['i0', '@e0(i0)'], extras=[safe]).float32()
        # Keep the inactive bit for the adjoint; a zero scale alone is not
        # enough to distinguish ignored rows from active nonfinite rows.
        masked_target = jt.ternary(active, target, jt.full_like(target, -1)).contiguous()
        self.saved = x, masked_target, weight, stats
        loss = (stats[:, 1] - (picked - stats[:, 0])) * weight
        return jt.ternary(active, loss, jt.zeros_like(loss))

    def grad(self, dy):
        x, target, weight, stats = self.saved
        return _CrossEntropyGradient.apply(x, target, dy * weight, stats), None, None


def cross_entropy(x, target, weight):
    return _FusedCrossEntropyRows.apply(x, target, weight)


_LOG_SOFTMAX_HEADER = r'''
template<class T, class O, int N>
__global__ __launch_bounds__(256) static void loss_log_softmax_tiled(
        const T* x, const float* stats, O* out, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float top = stats[2 * row], logsum = stats[2 * row + 1];
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t column = start + 256 * i * N;
            if (column < width) {
                In values = *reinterpret_cast<const In*>(x + base + column);
                Out result;
                #pragma unroll
                for (int k = 0; k < N; ++k)
                    result.value[k] = O((float(values.value[k]) - top) - logsum);
                *reinterpret_cast<Out*>(out + base + column) = result;
            }
        }
    }
    return;
}
'''

_LOG_SOFTMAX = r'''
const uint32_t width = out0->shape[out0->shape.size() - 1];
const uint32_t rows = uint32_t(out0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_log_softmax_tiled<in0_type, out0_type, pack><<<grid, 256>>>(in0_p, in1_p, out0_p, blocks, width, tiles);
else
    loss_log_softmax_tiled<in0_type, out0_type, 1><<<grid, 256>>>(in0_p, in1_p, out0_p, blocks, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''

_LOG_SOFTMAX_BWD_HEADER = r'''
template<class T, class O, int N>
__global__ __launch_bounds__(256) static void loss_log_softmax_bwd_tiled(
        const T* x, const T* dy, const float* stats, const float* row_sum,
        O* dx, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float top = stats[2 * row], logsum = stats[2 * row + 1], sum_dy = row_sum[row];
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t column = start + 256 * i * N;
            if (column < width) {
                In vx = *reinterpret_cast<const In*>(x + base + column);
                In vdy = *reinterpret_cast<const In*>(dy + base + column);
                Out result;
                #pragma unroll
                for (int k = 0; k < N; ++k) {
                    const float p = expf((float(vx.value[k]) - top) - logsum);
                    result.value[k] = O(float(vdy.value[k]) - p * sum_dy);
                }
                *reinterpret_cast<Out*>(dx + base + column) = result;
            }
        }
    }
    return;
}
'''

_LOG_SOFTMAX_BWD = r'''
const uint32_t width = out0->shape[out0->shape.size() - 1];
const uint32_t rows = uint32_t(out0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p) | reinterpret_cast<uintptr_t>(out0_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_log_softmax_bwd_tiled<in0_type, out0_type, pack><<<grid, 256>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, blocks, width, tiles);
else
    loss_log_softmax_bwd_tiled<in0_type, out0_type, 1><<<grid, 256>>>(
        in0_p, in1_p, in2_p, in3_p, out0_p, blocks, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''


class _LogSoftmaxGradient(jt.Function):
    def execute(self, x, dy, stats):
        dy_c = dy if dy._storage_is_contiguous() and dy.dtype == x.dtype else dy.cast(x.dtype).contiguous()
        row_sum = _row_sum(dy_c)
        self.saved = x, dy_c
        return jt.code(x.shape, x.dtype, [x, dy_c, stats, row_sum], backend='rocm',
                       cuda_header=_HEADER + _LOG_SOFTMAX_BWD_HEADER, cuda_src=_LOG_SOFTMAX_BWD)

    def grad(self, ddx):
        x, dy = self.saved
        xf = x.float32()
        dyf = dy.float32()
        ddxf = ddx.float32()
        p = jt.nn.softmax(xf, dim=-1)
        sum_dy = dyf.sum(-1, keepdims=True)
        dot = (p * ddxf).sum(-1, keepdims=True)
        dx = -sum_dy * p * (ddxf - dot)
        ddy = ddxf - dot
        return dx.cast(x.dtype), ddy.cast(dy.dtype), None


class _FusedLogSoftmax(jt.Function):
    def execute(self, x):
        stats = _row_stats(x)
        self.saved = x, stats
        return jt.code(x.shape, x.dtype, [x, stats], backend='rocm',
                       cuda_header=_HEADER + _LOG_SOFTMAX_HEADER, cuda_src=_LOG_SOFTMAX)

    def grad(self, dy):
        x, stats = self.saved
        return _LogSoftmaxGradient.apply(x, dy, stats)


def log_softmax(x, log=False, zero_all_neg_inf=False, dim=-1):
    if _output_requires_grad(x):
        return _FusedLogSoftmax.apply(x)
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [x, _row_stats(x)], backend='rocm',
                                      cuda_header=_HEADER + _LOG_SOFTMAX_HEADER, cuda_src=_LOG_SOFTMAX))


_SOFTMAX_FWD_HEADER = r'''
template<class T, class O, int N>
__global__ __launch_bounds__(256) static void loss_softmax_fwd_tiled(
        const T* x, const float* stats, O* out, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float top = stats[2 * row], logsum = stats[2 * row + 1];
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t column = start + 256 * i * N;
            if (column < width) {
                In values = *reinterpret_cast<const In*>(x + base + column);
                Out result;
                #pragma unroll
                for (int k = 0; k < N; ++k)
                    result.value[k] = O(expf((float(values.value[k]) - top) - logsum));
                *reinterpret_cast<Out*>(out + base + column) = result;
            }
        }
    }
    return;
}
'''

_SOFTMAX_FWD = r'''
const uint32_t width = out0->shape[out0->shape.size() - 1];
const uint32_t rows = uint32_t(out0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_softmax_fwd_tiled<in0_type, out0_type, pack><<<grid, 256>>>(in0_p, in1_p, out0_p, blocks, width, tiles);
else
    loss_softmax_fwd_tiled<in0_type, out0_type, 1><<<grid, 256>>>(in0_p, in1_p, out0_p, blocks, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''

_SOFTMAX_BWD_HEADER = r'''
template<class T, class O, int N>
__global__ __launch_bounds__(256) static void loss_softmax_bwd_tiled(
        const T* y, const T* dy, const float* row_dot,
        O* dx, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float dot = row_dot[row];
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t column = start + 256 * i * N;
            if (column < width) {
                In vy = *reinterpret_cast<const In*>(y + base + column);
                In vdy = *reinterpret_cast<const In*>(dy + base + column);
                Out result;
                #pragma unroll
                for (int k = 0; k < N; ++k) {
                    const float p = float(vy.value[k]);
                    result.value[k] = O(p * (float(vdy.value[k]) - dot));
                }
                *reinterpret_cast<Out*>(dx + base + column) = result;
            }
        }
    }
    return;
}
'''

_SOFTMAX_BWD = r'''
const uint32_t width = out0->shape[out0->shape.size() - 1];
const uint32_t rows = uint32_t(out0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p) | reinterpret_cast<uintptr_t>(out0_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_softmax_bwd_tiled<in0_type, out0_type, pack><<<grid, 256>>>(in0_p, in1_p, in2_p, out0_p, blocks, width, tiles);
else
    loss_softmax_bwd_tiled<in0_type, out0_type, 1><<<grid, 256>>>(in0_p, in1_p, in2_p, out0_p, blocks, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''


class _WideSoftmaxGradient(jt.Function):
    def execute(self, x, y, dy):
        dy_c = dy if dy._storage_is_contiguous() and dy.dtype == y.dtype else dy.cast(y.dtype).contiguous()
        dot = _row_dot(y, dy_c)
        self.saved = x, dy_c
        return jt.code(y.shape, y.dtype, [y, dy_c, dot], backend='rocm',
                       cuda_header=_HEADER + _SOFTMAX_BWD_HEADER, cuda_src=_SOFTMAX_BWD)

    def grad(self, seed):
        x, dy = self.saved
        y = _WideSoftmax.apply(x).float32()
        g, h = dy.float32(), seed.float32()
        s = (y * g).sum(-1, keepdims=True)
        t = (y * h).sum(-1, keepdims=True)
        v = h * (g - s) - g * t
        return (y * (v - (y * v).sum(-1, keepdims=True))).cast(x.dtype), None, (y * (h - t)).cast(dy.dtype)


class _WideSoftmax(jt.Function):
    def execute(self, x):
        stats = _row_stats(x)
        y = jt.code(x.shape, x.dtype, [x, stats], backend='rocm',
                    cuda_header=_HEADER + _SOFTMAX_FWD_HEADER, cuda_src=_SOFTMAX_FWD)
        self.saved = x, y
        return y

    def grad(self, dy):
        x, y = self.saved
        return _WideSoftmaxGradient.apply(x, y, dy)


def wide_softmax(x):
    if _output_requires_grad(x):
        return _WideSoftmax.apply(x)
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [x, _row_stats(x)], backend='rocm',
                                      cuda_header=_HEADER + _SOFTMAX_FWD_HEADER, cuda_src=_SOFTMAX_FWD))


_LSE_OUT = r'''
__global__ __launch_bounds__(256) static void loss_lse_out(const float* stats, out0_type* out, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float top = stats[2 * row];
    const float logsum = stats[2 * row + 1];
    const float val = isnan(top) ? top : (isfinite(top) ? top + logsum : top);
    out[row] = out0_type(val);
}
const int rows = out0->num;
if (rows) {
    loss_lse_out<<<(rows + 255) / 256, 256>>>(in0_p, out0_p, rows);
    CHECK(hipGetLastError() == hipSuccess);
}
'''

_LSE_BWD_HEADER = r'''
template<class T, class G, class O, int N>
__global__ __launch_bounds__(256) static void loss_lse_bwd_tiled(
        const T* x, const float* stats, const G* dy,
        O* dx, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float top = stats[2 * row], logsum = stats[2 * row + 1];
        const float g = float(dy[row]);
        const bool is_nan_row = isnan(top) || (isinf(top) && top < 0.f);
        const bool finite = isfinite(top);
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t column = start + 256 * i * N;
            if (column < width) {
                In values = *reinterpret_cast<const In*>(x + base + column);
                Out result;
                #pragma unroll
                for (int k = 0; k < N; ++k) {
                    const float xv = float(values.value[k]);
                    const float p = is_nan_row ? NAN : (
                        finite ? expf((xv - top) - logsum)
                               : ((top > 0.f && isinf(xv) && xv > 0.f) ? NAN : 0.f));
                    result.value[k] = O(p * g);
                }
                *reinterpret_cast<Out*>(dx + base + column) = result;
            }
        }
    }
    return;
}
'''

_LSE_BWD = r'''
const uint32_t width = out0->shape[out0->shape.size() - 1];
const uint32_t rows = uint32_t(out0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p))
        & (pack*sizeof(in0_type)-1)) == 0)
    loss_lse_bwd_tiled<in0_type, in2_type, out0_type, pack><<<grid, 256>>>(in0_p, in1_p, in2_p, out0_p, blocks, width, tiles);
else
    loss_lse_bwd_tiled<in0_type, in2_type, out0_type, 1><<<grid, 256>>>(in0_p, in1_p, in2_p, out0_p, blocks, width, tiles);
CHECK(hipGetLastError() == hipSuccess);
'''


class _FusedLogSumExpGradient(jt.Function):
    def execute(self, x, dy, stats):
        dy_c = dy.reshape((-1,)).contiguous()
        self.saved = x, dy_c, tuple(dy.shape), dy.dtype
        return jt.code(x.shape, x.dtype, [x, stats, dy_c], backend='rocm',
                       cuda_header=_HEADER + _LSE_BWD_HEADER, cuda_src=_LSE_BWD)

    def grad(self, direction):
        x, dy, dy_shape, dy_dtype = self.saved
        xf = x.float32()
        df = direction.float32()
        p = jt.nn.softmax(xf, dim=-1)
        dot = (p * df).sum(-1, keepdims=True)
        seed = dy.float32().reshape(tuple(x.shape[:-1]) + (1,)).broadcast(x.shape)
        dx = seed * p * (df - dot)
        return dx.cast(x.dtype), dot.reshape(dy_shape).cast(dy_dtype), None


class _FusedLogSumExp(jt.Function):
    def execute(self, x, keepdim):
        stats = _row_stats(x)
        out_shape = tuple(x.shape[:-1]) + ((1,) if keepdim else ())
        out = jt.code(out_shape, x.dtype, [stats], backend='rocm',
                      cuda_header=_HEADER, cuda_src=_LSE_OUT)
        out.start_grad()
        self.saved = x, stats
        return out

    def grad(self, dy):
        x, stats = self.saved
        return _FusedLogSumExpGradient.apply(x, dy, stats), None


def logsumexp(x, dim=-1, keepdim=False):
    if _output_requires_grad(x):
        return _FusedLogSumExp.apply(x, bool(keepdim))
    stats = _row_stats(x)
    out_shape = tuple(x.shape[:-1]) + ((1,) if keepdim else ())
    return _stop_grad_outputs(jt.code(out_shape, x.dtype, [stats], backend='rocm',
                                      cuda_header=_HEADER, cuda_src=_LSE_OUT))
