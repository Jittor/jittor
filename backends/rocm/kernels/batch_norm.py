"""ROCm training BatchNorm with FP32 statistics and affine gradients."""

import math

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library_ops


def supported(x, weight, bias, eps):
    return (isinstance(weight, jt.Var) and isinstance(bias, jt.Var)
            and x.ndim == 4 and dtype_name(x.dtype) in ("float32", "float16")
            and dtype_name(weight.dtype) == dtype_name(bias.dtype) == "float32"
            and tuple(weight.shape) == tuple(bias.shape) == (x.shape[1],)
            and all(v > 0 for v in x.shape) and x.numel() // x.shape[1] > 1
            and x.numel() <= 2147483647
            and math.isfinite(eps) and eps > 0
            and hasattr(get_library_ops("hipblas"), "miopen_bn_forward"))


# Large NCHW planes amortize the three launches and keep the packed tile
# reductions bandwidth-bound. Keep MIOpen for smaller or strided inputs.
def _use_tiled(x, eps):
    spatial = x.shape[2] * x.shape[3]
    if (dtype_name(x.dtype) != 'float32' or not x._storage_is_contiguous()
            or spatial < 8192 or spatial % 4 or x.numel() > 2**30
            or x.shape[0] * spatial < 262144 or not 2**-126 <= eps < 3.402823466e38):
        return False
    from .triton_causal import _device_arch
    backend, device = jt.core.dispatch_context([x])
    return backend == 'rocm' and device >= 0 and _device_arch(device) == 'gfx928'


_TILED_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {
constexpr int bn_threads = 128, bn_tile = 1024;
__device__ static float2 bn_sum(float2 v, float2* scratch) {
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    for (int d = 32; d; d >>= 1) {
        v.x += __shfl_down(v.x, d, 64); v.y += __shfl_down(v.y, d, 64);
    }
    if (!lane) scratch[wave] = v;
    __syncthreads();
    v = {scratch[0].x + scratch[1].x, scratch[0].y + scratch[1].y};
    __syncthreads();
    return v;
}
__device__ static float bn_max(float v, float2* scratch) {
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    for (int d = 32; d; d >>= 1) v = fmaxf(v, __shfl_down(v, d, 64));
    if (!lane) scratch[wave].x = v;
    __syncthreads();
    v = fmaxf(scratch[0].x, scratch[1].x);
    __syncthreads();
    return v;
}
// Per-plane tile reductions with channel-major partials for the merge.
template<int Pack> struct alignas(Pack == 1 ? 4 : 16) BnPack { float v[Pack]; };

template<int Pack>
__global__ __launch_bounds__(bn_threads) static void bn_partial(const float* x,
        float* partial, int spatial, int channels, int tiles, int batch) {
    const int plane = blockIdx.x / tiles, t = blockIdx.x % tiles;
    const int c = plane % channels, n = plane / channels;
    const int begin = t * bn_tile, end = min(begin + bn_tile, spatial), base = plane * spatial;
    const float anchor = x[c * spatial];
    float2 v = {0.f, 0.f};
    for (int i = begin + threadIdx.x * Pack; i < end; i += bn_threads * Pack) {
        auto p = *reinterpret_cast<const BnPack<Pack>*>(x + base + i);
        #pragma unroll
        for (int k = 0; k < Pack; k++) {
            float d = p.v[k] - anchor; v.x += d; v.y = fmaf(d, d, v.y);
        }
    }
    __shared__ float2 scratch[2];
    v = bn_sum(v, scratch);
    if (!threadIdx.x) reinterpret_cast<float2*>(partial)[(c * batch + n) * tiles + t] = v;
    return;
}

__global__ __launch_bounds__(bn_threads) static void bn_stats(const float* x,
        const float* partial, float* mean, float* var, float* inv, float* center,
        int spatial, int channels, int tiles, int batch, float eps) {
    const int c = blockIdx.x, count = batch * spatial, parts = batch * tiles;
    const float anchor = x[c * spatial];
    float2 v = {0.f, 0.f};
    for (int i = threadIdx.x; i < parts; i += bn_threads) {
        float2 p = reinterpret_cast<const float2*>(partial)[c * parts + i];
        v.x += p.x; v.y += p.y;
    }
    __shared__ float2 scratch[2];
    v = bn_sum(v, scratch);
    float m = v.x / count, sq = v.y / count, variance = fmaf(-m, m, sq);
    float out_mean = anchor + m, out_var = variance;
    float out_inv = rsqrtf(variance + eps), out_center = m;
    // The anchor removes large common offsets. If centered squares overflow or
    // the first-element anchor is an outlier cancelling against m, recompute
    // unanchored moments scaled by max_abs; otherwise refine variance when close.
    if (!isfinite(m) || !isfinite(sq) || !isfinite(variance)
            || (anchor != 0.f && fabsf(out_mean) < .25f * fabsf(anchor))) {
        float local_max = 0.f;
        for (int i = threadIdx.x; i < count; i += bn_threads) {
            float xi = x[(i / spatial * channels + c) * spatial + i % spatial];
            local_max = fmaxf(local_max, fabsf(xi));
        }
        const float max_abs = bn_max(local_max, scratch);
        if (isfinite(max_abs) && max_abs > 0.f) {
            float s1 = 0.f;
            for (int i = threadIdx.x; i < count; i += bn_threads)
                s1 += x[(i / spatial * channels + c) * spatial + i % spatial] / max_abs;
            const float ms = bn_sum({s1, 0.f}, scratch).x / count;
            float s2 = 0.f;
            for (int i = threadIdx.x; i < count; i += bn_threads) {
                float d = x[(i / spatial * channels + c) * spatial + i % spatial] / max_abs - ms;
                s2 = fmaf(d, d, s2);
            }
            const float vs = bn_sum({s2, 0.f}, scratch).x / count;
            const float inv_s = rsqrtf(vs + (eps / max_abs) / max_abs);
            out_mean = ms * max_abs;
            out_var = (vs * max_abs) * max_abs;
            out_inv = -(inv_s / max_abs);
            out_center = ms * inv_s;
        }
    } else if (variance <= .03125f * sq) {
        float z = 0.f;
        for (int i = threadIdx.x; i < count; i += bn_threads) {
            float d = (x[(i / spatial * channels + c) * spatial + i % spatial] - anchor) - m;
            z = fmaf(d, d, z);
        }
        out_var = bn_sum({z, 0.f}, scratch).x / count;
        out_inv = rsqrtf(out_var + eps);
    }
    if (!threadIdx.x) {
        mean[c] = out_mean; var[c] = out_var; inv[c] = out_inv; center[c] = out_center;
    }
    return;
}

template<int Pack>
__global__ __launch_bounds__(bn_threads) static void bn_apply(const float* x,
        const float* w, const float* b, const float* center, const float* inv,
        float* y, int spatial, int channels, int tiles) {
    const int plane = blockIdx.x / tiles, t = blockIdx.x % tiles, c = plane % channels;
    const int begin = t * bn_tile, end = min(begin + bn_tile, spatial), base = plane * spatial;
    const float a = x[c * spatial], m = center[c], raw_r = inv[c], scale = w[c], shift = b[c];
    const bool scaled_c = raw_r < 0.f;
    const float r = scaled_c ? -raw_r : raw_r;
    for (int i = begin + threadIdx.x * Pack; i < end; i += bn_threads * Pack) {
        auto p = *reinterpret_cast<const BnPack<Pack>*>(x + base + i);
        #pragma unroll
        for (int k = 0; k < Pack; k++) {
            float h = scaled_c ? (p.v[k] * r - m) : (((p.v[k] - a) - m) * r);
            p.v[k] = h * scale + shift;
        }
        *reinterpret_cast<BnPack<Pack>*>(y + base + i) = p;
    }
    return;
}

template<int Pack>
__global__ __launch_bounds__(bn_threads) static void bn_grad_partial(const float* x,
        const float* dy, const float* center, const float* inv, float* partial,
        int spatial, int channels, int tiles, int batch) {
    const int plane = blockIdx.x / tiles, t = blockIdx.x % tiles;
    const int c = plane % channels, n = plane / channels;
    const int begin = t * bn_tile, end = min(begin + bn_tile, spatial), base = plane * spatial;
    const float a = x[c * spatial], m = center[c], raw_r = inv[c];
    const bool scaled_c = raw_r < 0.f;
    const float r = scaled_c ? -raw_r : raw_r;
    float2 v = {0.f, 0.f};
    for (int i = begin + threadIdx.x * Pack; i < end; i += bn_threads * Pack) {
        auto p = *reinterpret_cast<const BnPack<Pack>*>(x + base + i);
        auto d = *reinterpret_cast<const BnPack<Pack>*>(dy + base + i);
        #pragma unroll
        for (int k = 0; k < Pack; k++) {
            float h = scaled_c ? (p.v[k] * r - m) : (((p.v[k] - a) - m) * r);
            v.x += d.v[k]; v.y = fmaf(d.v[k], h, v.y);
        }
    }
    __shared__ float2 scratch[2];
    v = bn_sum(v, scratch);
    if (!threadIdx.x) reinterpret_cast<float2*>(partial)[(c * batch + n) * tiles + t] = v;
    return;
}

__global__ __launch_bounds__(bn_threads) static void bn_grad_stats(const float* partial,
        float* dw, float* db, int parts) {
    const int c = blockIdx.x;
    float2 v = {0.f, 0.f};
    for (int i = threadIdx.x; i < parts; i += bn_threads) {
        float2 p = reinterpret_cast<const float2*>(partial)[c * parts + i]; v.x += p.x; v.y += p.y;
    }
    __shared__ float2 scratch[2];
    v = bn_sum(v, scratch);
    if (!threadIdx.x) { db[c] = v.x; dw[c] = v.y; }
    return;
}

template<int Pack>
__global__ __launch_bounds__(bn_threads) static void bn_grad_apply(const float* x,
        const float* dy, const float* w, const float* center, const float* inv,
        const float* dw, const float* db, float* dx, int spatial, int channels, int tiles, int batch) {
    const int plane = blockIdx.x / tiles, t = blockIdx.x % tiles, c = plane % channels;
    const int begin = t * bn_tile, end = min(begin + bn_tile, spatial), base = plane * spatial;
    const float a = x[c * spatial], m = center[c], raw_r = inv[c];
    const bool scaled_c = raw_r < 0.f;
    const float r = scaled_c ? -raw_r : raw_r, scale = w[c] * r;
    const float aa = db[c] / (batch * spatial), bb = dw[c] / (batch * spatial);
    for (int i = begin + threadIdx.x * Pack; i < end; i += bn_threads * Pack) {
        auto p = *reinterpret_cast<const BnPack<Pack>*>(x + base + i);
        auto d = *reinterpret_cast<const BnPack<Pack>*>(dy + base + i);
        #pragma unroll
        for (int k = 0; k < Pack; k++) {
            float h = scaled_c ? (p.v[k] * r - m) : (((p.v[k] - a) - m) * r);
            d.v[k] = scale * (d.v[k] - aa - h * bb);
        }
        *reinterpret_cast<BnPack<Pack>*>(dx + base + i) = d;
    }
    return;
}
}
'''
_TILED_DIMS = r'''
const int batch = in0->shape[0], channels = in0->shape[1];
const int spatial = in0->shape[2] * in0->shape[3];
const int tiles = (spatial + bn_tile - 1) / bn_tile, blocks = batch * channels * tiles;
'''
_TILED_FORWARD = _TILED_DIMS + r'''
bool aligned = ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p)) & 15) == 0;
if (aligned) bn_partial<4><<<blocks,bn_threads>>>(in0_p,out5_p,spatial,channels,tiles,batch);
else bn_partial<1><<<blocks,bn_threads>>>(in0_p,out5_p,spatial,channels,tiles,batch);
bn_stats<<<channels,bn_threads>>>(in0_p,out5_p,out1_p,out2_p,out3_p,out4_p,spatial,channels,tiles,batch,float(data["eps"]));
if (aligned) bn_apply<4><<<blocks,bn_threads>>>(in0_p,in1_p,in2_p,out4_p,out3_p,out0_p,spatial,channels,tiles);
else bn_apply<1><<<blocks,bn_threads>>>(in0_p,in1_p,in2_p,out4_p,out3_p,out0_p,spatial,channels,tiles);
CHECK(hipGetLastError() == hipSuccess);
'''
_TILED_BACKWARD = _TILED_DIMS + r'''
bool aligned = ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in2_p) |
    reinterpret_cast<uintptr_t>(out0_p)) & 15) == 0;
if (aligned) bn_grad_partial<4><<<blocks,bn_threads>>>(in0_p,in2_p,in3_p,in4_p,out3_p,spatial,channels,tiles,batch);
else bn_grad_partial<1><<<blocks,bn_threads>>>(in0_p,in2_p,in3_p,in4_p,out3_p,spatial,channels,tiles,batch);
bn_grad_stats<<<channels,bn_threads>>>(out3_p,out1_p,out2_p,batch*tiles);
if (aligned) bn_grad_apply<4><<<blocks,bn_threads>>>(in0_p,in2_p,in1_p,in3_p,in4_p,out1_p,out2_p,out0_p,spatial,channels,tiles,batch);
else bn_grad_apply<1><<<blocks,bn_threads>>>(in0_p,in2_p,in1_p,in3_p,in4_p,out1_p,out2_p,out0_p,spatial,channels,tiles,batch);
CHECK(hipGetLastError() == hipSuccess);
'''


def _partial_shape(x):
    spatial = x.shape[2] * x.shape[3]
    return (x.shape[0] * x.shape[1] * ((spatial + 1023) // 1024), 2)


class _Backward(jt.Function):
    def __init__(self, eps, tiled=False):
        self.eps, self.tiled = eps, tiled

    def execute(self, x, weight, dy, mean, invvar):
        self.saved = x, weight, dy
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            if self.tiled:
                outputs = jt.code([x.shape, weight.shape, weight.shape, _partial_shape(x)],
                                  ['float32'] * 4, [x, weight, dy.float32().contiguous(), mean, invvar],
                                  cuda_header=_TILED_HEADER, cuda_src=_TILED_BACKWARD, backend='rocm')
                return outputs[:3]
            return tuple(get_library_ops("hipblas").miopen_bn_backward(
                x, weight, dy.cast(x.dtype), mean, invvar, self.eps))

    def grad(self, grad_x, grad_weight, grad_bias):
        # The native SDK backward is a first derivative. Recompute its
        # differentiable closed form only when another derivative reaches it.
        x, weight, dy = self.saved
        with jt.enable_grad(), jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            wide = x.float32()
            dout = dy.cast(x.dtype).float32()
            dims = (0, 2, 3)
            shifted = wide - wide[:1, :, :1, :1]
            centered = shifted - shifted.mean(dims, keepdims=True)
            rstd = (centered.sqr().mean(dims, keepdims=True) + self.eps).rsqrt()
            xhat = centered * rstd
            weighted = dout * weight.reshape((1, -1, 1, 1))
            dx = (rstd * (weighted - weighted.mean(dims, keepdims=True)
                         - xhat * (weighted * xhat).mean(dims, keepdims=True))).cast(x.dtype)
            dw = (dout * xhat).sum(dims)
            db = dout.sum(dims)
            terms = [(value * seed).sum() for value, seed in
                     zip((dx, dw, db), (grad_x, grad_weight, grad_bias)) if seed is not None]
            if not terms:
                return None, None, None, None, None
            grads = jt.grad(sum(terms), [x, weight, dy], retain_graph=True)
        return grads[0], grads[1], grads[2], None, None


class _Training(jt.Function):
    def __init__(self, eps):
        self.eps = eps

    def execute(self, x, weight, bias):
        with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
            self.tiled = (_use_tiled(x, self.eps) and weight._storage_is_contiguous()
                          and bias._storage_is_contiguous())
            if self.tiled:
                y, mean, var, inv, center, _ = jt.code(
                    [x.shape] + [weight.shape] * 4 + [_partial_shape(x)], ['float32'] * 6,
                    [x, weight, bias], cuda_header=_TILED_HEADER, cuda_src=_TILED_FORWARD,
                    data={'eps': self.eps}, backend='rocm')
                self.statistics = mean.stop_grad(), var.stop_grad()
                self.saved = x, weight, center.stop_grad(), inv.stop_grad()
                return y
            y, mean, invvar, _, running_var = get_library_ops("hipblas").miopen_bn_forward(
                x, weight, bias, self.eps)
            # MIOpen returns the unbiased running variance. The shared
            # BatchNorm caller applies that correction itself.
            count = x.numel() // x.shape[1]
            var = running_var * ((count - 1) / count)
            self.statistics = mean.stop_grad(), var.stop_grad()
            self.saved = x, weight, mean.stop_grad(), invvar.stop_grad()
            return y

    def grad(self, dy):
        x, weight, mean, invvar = self.saved
        return _Backward(self.eps, self.tiled)(x, weight, dy, mean, invvar)


def training(x, weight, bias, eps):
    function = _Training(float(eps))._new_call_context()
    y = function._run_call(x, weight, bias)
    return (y,) + function.statistics
