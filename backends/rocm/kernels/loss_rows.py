"""Tiled HIP normalization for class-index cross entropy and log-softmax."""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

_FLOATS = {'float32', 'float16', 'bfloat16'}
_TILE = 4096
_MAX_PARTIALS = 1 << 21  # 16 MiB of row statistics.


def _geometry(x):
    if (not isinstance(x, jt.Var) or x.ndim < 2 or jt.flags.amp_reg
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
            and dim in (-1, x.ndim - 1) and not _output_requires_grad(x))


_HEADER = r'''
#include <hip/hip_runtime.h>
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
    #pragma unroll
    for (int i = 0; i < items / N; ++i) {
        const uint32_t column = start + 256 * i * N;
        Pack pack;
        if (column < width) pack = *reinterpret_cast<const Pack*>(input + column);
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const float v = column < width ? float(pack.value[k]) : -INFINITY;
            value[i * N + k] = v;
            maximum = fmaxf(maximum, v);
        }
    }
    maximum = row_reduce<true>(maximum, shared);
    // A tile of only -Inf contributes zero weight to any finite row. NaNs
    // still propagate through the sum, including in a tile containing NaNs.
    const float shift = maximum == -INFINITY ? 0.f : maximum;
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < items; ++i)
        total += expf(value[i] - shift);
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) {
        partials[2 * blockIdx.x] = maximum;
        partials[2 * blockIdx.x + 1] = total;
    }
    return;
}
'''

_PARTIALS = r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t tiles = (width + 4095u) / 4096u;
constexpr int pack = 4;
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
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x)
        maximum = fmaxf(maximum, data[2 * tile]);
    maximum = row_reduce<true>(maximum, shared);
    float total = 0.f;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
        const float top = data[2 * tile];
        total += data[2 * tile + 1] * (top == maximum ? 1.f : expf(top - maximum));
    }
    total = row_reduce<false>(total, shared);
    if (!threadIdx.x) {
        stats[2 * row] = maximum;
        stats[2 * row + 1] = logf(total);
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

_BACKWARD_HEADER = r'''
template<class T, class I, class O, int N>
__global__ __launch_bounds__(256) static void loss_row_gradient(const T* x, const I* target,
        const float* stats, const float* scale, O* dx, uint32_t blocks, uint32_t width, uint32_t tiles) {
    using In = LossPack<T, N>;
    using Out = LossPack<O, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const int64_t candidate = target[row];
        const uint32_t start = (block - row * tiles) * 1024 + threadIdx.x * N;
        const float g = scale[row], top = stats[2 * row], logsum = stats[2 * row + 1];
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 4 / N; ++i) {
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
const uint32_t tiles = (width + 1023u) / 1024u;
// _geometry bounds the number of 4096-element tiles by _MAX_PARTIALS;
// this gradient grid has at most four times that many logical blocks.
const uint32_t blocks = uint32_t(out0->shape[0]) * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = 4;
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
                       cuda_header=_HEADER + _BACKWARD_HEADER + '\n#include <algorithm>', cuda_src=_BACKWARD)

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


_LOG_SOFTMAX = r'''
__global__ __launch_bounds__(256) static void loss_log_softmax(const in0_type* x, const float* stats,
        out0_type* out, int64_t n, int64_t width) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = i / width;
        out[i] = out0_type((float(x[i]) - stats[2 * row]) - stats[2 * row + 1]);
    }
    return;
}
loss_log_softmax<<<std::min<int64_t>((out0->num + 255) / 256, 65535), 256>>>(
    in0_p, in1_p, out0_p, out0->num, out0->shape[out0->shape.size() - 1]);
CHECK(hipGetLastError() == hipSuccess);
'''


def log_softmax(x, log=False, zero_all_neg_inf=False, dim=-1):
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [x, _row_stats(x)], backend='rocm',
                                      cuda_header=_HEADER + '\n#include <algorithm>', cuda_src=_LOG_SOFTMAX))
