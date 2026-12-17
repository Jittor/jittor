"""ROCm convolution through hipBLAS and direct depthwise inference."""

from contextlib import nullcontext
from functools import lru_cache
from numbers import Integral

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor.nn.functional._amp import bias_for_compute_dtype, prefers_half


def _depthwise_shape(x, weight, bias, stride, padding, dilation, groups, enabled):
    # The grouped fallback also handles channel multipliers and non-torch AMP.
    dtype = dtype_name(x.dtype)
    if (not enabled or (jt.flags.amp_reg and not torch_autocast_active())
            or dtype not in ('float16', 'bfloat16', 'float32')
            or x.ndim != 4 or weight.ndim != 4 or dtype_name(weight.dtype) != dtype
            or groups <= 1 or groups != x.shape[1] or tuple(weight.shape[:2]) != (groups, 1)
            or (bias is not None and (tuple(bias.shape) != (groups,) or dtype_name(bias.dtype) != dtype))):
        return None
    kh, kw = weight.shape[-2:]
    # Conv1d lowers to 2-D with a singleton spatial axis. Keep FP32 2-D
    # filtering on its existing provider, and reserve this path for short taps.
    if dtype == 'float32' and not (
            kw == x.shape[-1] == 1 and padding[1] == 0 and 1 < kh <= 9):
        return None
    if not (0 < kh * kw <= 49 and kh > 0 and kw > 0
            and all(0 < size <= 2147483647 for size in x.shape)
            and all(0 < step <= 2147483647 for steps in (stride, dilation) for step in steps)
            and all(0 <= pad <= 2147483647 for pad in padding)):
        return None
    n, channels, height, width = x.shape
    oh = (height + 2*padding[0] - dilation[0]*(kh-1) - 1)//stride[0] + 1
    ow = (width + 2*padding[1] - dilation[1]*(kw-1) - 1)//stride[1] + 1
    if (oh <= 0 or ow <= 0 or n*channels*oh*ow > 2147483647
            or x.numel() > 2147483647 or weight.numel() > 2147483647):
        return None
    return n, channels, oh, ow


@lru_cache(maxsize=128)
def _depthwise_source(kh, kw, stride, padding, dilation, with_bias):
    bias_arg = ', const in2_type* bias' if with_bias else ''
    bias_value = 'sum += float(bias[channel]);' if with_bias else ''
    bias_input = ', in2_p' if with_bias else ''
    return r'''
    __global__ static void hip_depthwise_conv2d(
            const in0_type* input, const in1_type* weight, out0_type* output%(bias_arg)s,
            int count, int channels, int height, int width, int oh, int ow) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count) return;
        const int col = i %% ow;
        const int row = i / ow %% oh;
        const int plane = i / ow / oh;
        const int channel = plane %% channels;
        const long long y0 = (long long)row * %(sh)d - %(ph)d;
        const long long x0 = (long long)col * %(sw)d - %(pw)d;
        const auto* image = input + plane * height * width;
        const auto* filter = weight + channel * %(kh)d * %(kw)d;
        float sum = 0.f;
        #pragma unroll
        for (int r = 0; r < %(kh)d; ++r) {
            const long long y = y0 + (long long)r * %(dh)d;
            #pragma unroll
            for (int c = 0; c < %(kw)d; ++c) {
                const long long x = x0 + (long long)c * %(dw)d;
                const float val = (y >= 0 && y < height && x >= 0 && x < width)
                    ? float(image[y * width + x]) : 0.f;
                sum = fmaf(val, float(filter[r * %(kw)d + c]), sum);
            }
        }
        %(bias_value)s
        output[i] = out0_type(sum);
    }
    constexpr int threads = 128;
    const int count = out0->num;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(out0->device_id >= 0 ? out0->device_id : current_device()));
    hip_depthwise_conv2d<<<(count + (long long)threads - 1) / threads, threads, 0, stream>>>(
        in0_p, in1_p, out0_p%(bias_input)s, count,
        in0->shape[1], in0->shape[2], in0->shape[3], out0->shape[2], out0->shape[3]);
    CHECK(hipGetLastError() == hipSuccess);
    ''' % dict(kh=kh, kw=kw, sh=stride[0], sw=stride[1], ph=padding[0], pw=padding[1],
               dh=dilation[0], dw=dilation[1], bias_arg=bias_arg, bias_input=bias_input,
               bias_value=bias_value)


_STREAM_HEADER = '#include "runtime/backend.h"\n#include "runtime/device.h"\n#include <hip/hip_runtime.h>'


@lru_cache(maxsize=128)
def _depthwise_dx_source(kh, kw, stride, padding, dilation):
    return r'''
    __global__ static void hip_depthwise_conv2d_dx(
            const in0_type* dy, const in1_type* weight, out0_type* dx,
            int count, int channels, int height, int width, int oh, int ow) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count) return;
        const int col = i %% width;
        const int row = i / width %% height;
        const int plane = i / width / height;
        const int channel = plane %% channels;
        const auto* grad_plane = dy + (long long)plane * oh * ow;
        const auto* filter = weight + (long long)channel * %(kh)d * %(kw)d;
        float sum = 0.f;
        #pragma unroll
        for (int r = 0; r < %(kh)d; ++r) {
            const long long hy = (long long)row + %(ph)d - (long long)r * %(dh)d;
            if (hy >= 0 && hy %% %(sh)d == 0) {
                const long long oy = hy / %(sh)d;
                if (oy < oh) {
                    #pragma unroll
                    for (int c = 0; c < %(kw)d; ++c) {
                        const long long hx = (long long)col + %(pw)d - (long long)c * %(dw)d;
                        if (hx >= 0 && hx %% %(sw)d == 0) {
                            const long long ox = hx / %(sw)d;
                            if (ox < ow)
                                sum = fmaf(float(grad_plane[oy * ow + ox]), float(filter[r * %(kw)d + c]), sum);
                        }
                    }
                }
            }
        }
        dx[i] = out0_type(sum);
    }
    constexpr int threads = 128;
    const int count = out0->num;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(out0->device_id >= 0 ? out0->device_id : current_device()));
    hip_depthwise_conv2d_dx<<<(count + (long long)threads - 1) / threads, threads, 0, stream>>>(
        in0_p, in1_p, out0_p, count,
        out0->shape[1], out0->shape[2], out0->shape[3], in0->shape[2], in0->shape[3]);
    CHECK(hipGetLastError() == hipSuccess);
    ''' % dict(kh=kh, kw=kw, sh=stride[0], sw=stride[1], ph=padding[0], pw=padding[1],
               dh=dilation[0], dw=dilation[1])


@lru_cache(maxsize=128)
def _depthwise_dw_source(kh, kw, stride, padding, dilation):
    return r'''
    __global__ __launch_bounds__(256) static void hip_depthwise_conv2d_dw(
            const in0_type* input, const in1_type* dy, out0_type* dw,
            int n, int channels, int height, int width, int oh, int ow) {
        const int blk = blockIdx.x;
        const int tap = blk %% (%(kh)d * %(kw)d);
        const int channel = blk / (%(kh)d * %(kw)d);
        const int r = tap / %(kw)d;
        const int c = tap %% %(kw)d;
        const long long total = (long long)n * oh * ow;
        const long long o_plane = (long long)oh * ow;
        const long long i_plane = (long long)height * width;
        float sum = 0.f;
        for (long long idx = threadIdx.x; idx < total; idx += 256) {
            const int ni = int(idx / o_plane);
            const int rem = int(idx - (long long)ni * o_plane);
            const int oy = rem / ow;
            const int ox = rem - oy * ow;
            const long long y = (long long)oy * %(sh)d - %(ph)d + (long long)r * %(dh)d;
            const long long x = (long long)ox * %(sw)d - %(pw)d + (long long)c * %(dw)d;
            if (y >= 0 && y < height && x >= 0 && x < width) {
                const long long plane = (long long)ni * channels + channel;
                sum = fmaf(float(dy[plane * o_plane + rem]),
                           float(input[plane * i_plane + y * width + x]), sum);
            }
        }
        const int lane = threadIdx.x %% warpSize, group = threadIdx.x / warpSize;
        for (int delta = warpSize / 2; delta; delta >>= 1)
            sum += __shfl_down(sum, delta);
        __shared__ float shared[8];
        if (!lane) shared[group] = sum;
        __syncthreads();
        if (!threadIdx.x) {
            float total_sum = shared[0];
            #pragma unroll
            for (int g = 1; g < 256 / warpSize; ++g) total_sum += shared[g];
            dw[blk] = out0_type(total_sum);
        }
    }
    const int blocks = out0->num;
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(out0->device_id >= 0 ? out0->device_id : current_device()));
    if (blocks) {
        hip_depthwise_conv2d_dw<<<blocks, 256, 0, stream>>>(
            in0_p, in1_p, out0_p,
            in0->shape[0], in0->shape[1], in0->shape[2], in0->shape[3], in1->shape[2], in1->shape[3]);
        CHECK(hipGetLastError() == hipSuccess);
    }
    ''' % dict(kh=kh, kw=kw, sh=stride[0], sw=stride[1], ph=padding[0], pw=padding[1],
               dh=dilation[0], dw=dilation[1])


_DEPTHWISE_DB_SOURCE = r'''
__global__ __launch_bounds__(256) static void hip_depthwise_conv2d_db(
        const in0_type* dy, out0_type* db, int n, int channels, int oh, int ow) {
    const int channel = blockIdx.x;
    const long long o_plane = (long long)oh * ow;
    const long long total = (long long)n * o_plane;
    float sum = 0.f;
    for (long long idx = threadIdx.x; idx < total; idx += 256) {
        const int ni = int(idx / o_plane);
        const int rem = int(idx - (long long)ni * o_plane);
        sum += float(dy[((long long)ni * channels + channel) * o_plane + rem]);
    }
    const int lane = threadIdx.x % warpSize, group = threadIdx.x / warpSize;
    for (int delta = warpSize / 2; delta; delta >>= 1)
        sum += __shfl_down(sum, delta);
    __shared__ float shared[8];
    if (!lane) shared[group] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        float total_sum = shared[0];
        #pragma unroll
        for (int g = 1; g < 256 / warpSize; ++g) total_sum += shared[g];
        db[channel] = out0_type(total_sum);
    }
}
const int channels = out0->num;
auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(out0->device_id >= 0 ? out0->device_id : current_device()));
if (channels) {
    hip_depthwise_conv2d_db<<<channels, 256, 0, stream>>>(
        in0_p, out0_p, in0->shape[0], channels, in0->shape[2], in0->shape[3]);
    CHECK(hipGetLastError() == hipSuccess);
}
'''


class _DepthwiseConv2dTraining(jt.Function):
    def execute(self, x, weight, bias, stride, padding, dilation, shape):
        x_c = x if x._storage_is_contiguous() else x.contiguous()
        w_c = weight if weight._storage_is_contiguous() else weight.contiguous()
        b_c = None if bias is None else (bias if bias._storage_is_contiguous() else bias.contiguous())
        inputs = [x_c, w_c] + ([b_c] if b_c is not None else [])
        kh, kw = map(int, w_c.shape[-2:])
        src = _depthwise_source(kh, kw, stride, padding, dilation, b_c is not None)
        out = jt.code(shape, x_c.dtype, inputs,
                      cuda_header=_STREAM_HEADER, cuda_src=src, backend='rocm')
        self.saved = (x_c, w_c, b_c is not None, stride, padding, dilation, kh, kw,
                      not x.is_stop_grad(), not weight.is_stop_grad(),
                      bias is not None and not bias.is_stop_grad())
        return out

    def grad(self, dy):
        x_c, w_c, has_bias, stride, padding, dilation, kh, kw, need_dx, need_dw, need_db = self.saved
        dy_c = dy if dy._storage_is_contiguous() and dy.dtype == x_c.dtype else dy.cast(x_c.dtype).contiguous()
        dx = None
        if need_dx:
            dx = jt.code(x_c.shape, x_c.dtype, [dy_c, w_c],
                         cuda_header=_STREAM_HEADER,
                         cuda_src=_depthwise_dx_source(kh, kw, stride, padding, dilation),
                         backend='rocm')
            dx._set_first_order_only()
        dw = None
        if need_dw:
            dw = jt.code(w_c.shape, w_c.dtype, [x_c, dy_c],
                         cuda_header=_STREAM_HEADER,
                         cuda_src=_depthwise_dw_source(kh, kw, stride, padding, dilation),
                         backend='rocm')
            dw._set_first_order_only()
        db = None
        if need_db:
            db = jt.code((w_c.shape[0],), x_c.dtype, [dy_c],
                         cuda_header=_STREAM_HEADER, cuda_src=_DEPTHWISE_DB_SOURCE,
                         backend='rocm')
            db._set_first_order_only()
        return dx, dw, db, None, None, None, None


def _depthwise_conv2d(x, weight, bias, stride, padding, dilation, shape):
    if _output_requires_grad(x, weight, bias):
        return _DepthwiseConv2dTraining.apply(x, weight, bias, stride, padding, dilation, shape)
    inputs = [x, weight] + ([bias] if bias is not None else [])
    # Conv1d reaches here with a singleton width and may come from a transpose.
    inputs = [v if v._storage_is_contiguous() else v.contiguous() for v in inputs]
    src = _depthwise_source(*map(int, weight.shape[-2:]), stride, padding, dilation, bias is not None)
    return _stop_grad_outputs(jt.code(shape, x.dtype, inputs,
        cuda_header=_STREAM_HEADER, cuda_src=src, backend='rocm'))


def _pointwise_vector_shape(x, weight, bias, stride, padding, dilation, groups):
    # A dense 1x1 feature map contracts a small input vector with each filter.
    # Avoid convolution plan/descriptor overhead and a separate bias launch
    # on this geometry, but keep the library paths for larger contractions.
    if (bias is None or groups != 1 or jt.flags.amp_reg or x.ndim != 4
            or weight.ndim != 4 or tuple(x.shape[-2:]) != (1, 1)
            or tuple(weight.shape[-2:]) != (1, 1) or tuple(stride) != (1, 1)
            or tuple(padding) != (0, 0) or min(dilation) <= 0
            or dtype_name(x.dtype) not in ('float16', 'bfloat16')
            or x.dtype != weight.dtype or x.dtype != bias.dtype
            or _output_requires_grad(x, weight, bias)):
        return None
    n, channels, _, _ = x.shape
    oc = weight.shape[0]
    if (not (0 < n <= 8 and 0 < channels <= 2048 and 0 < oc <= 2048
             and weight.shape[1] == channels and channels*oc <= (1 << 20))
            or tuple(bias.shape) != (oc,)
            or not all(v._storage_is_contiguous() for v in (x, weight, bias))):
        return None
    return n, oc, 1, 1


_POINTWISE_VECTOR_SOURCE = r'''
__global__ static void pointwise_vector(const in0_type* x,const in1_type* w,
        const in2_type* b,out0_type* y,int batch,int channels,int oc) {
    const int group=threadIdx.x/32,lane=threadIdx.x%32,row=blockIdx.x*4+group;
    float sum=0.f;
    if (row<batch*oc) {
        int n=row/oc,c=row%oc;
        for (int i=lane; i<channels; i+=32)
            sum=fmaf(float(x[n*channels+i]),float(w[c*channels+i]),sum);
    }
    for (int offset=16; offset; offset>>=1) sum+=__shfl_down(sum,offset,32);
    // Preserve the existing narrow convolution then narrow bias-add rounding.
    if (lane==0 && row<batch*oc)
        y[row]=out0_type(float(out0_type(sum))+float(b[row%oc]));
}
const int batch=in0->shape[0],channels=in0->shape[1],oc=in1->shape[0];
// More independent blocks for the small output vectors, without changing
// the per-row arithmetic or the logical 32-lane reduction.
auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(out0->device_id >= 0 ? out0->device_id : current_device()));
pointwise_vector<<<(batch*oc+3)/4,128,0,stream>>>(in0_p,in1_p,in2_p,out0_p,batch,channels,oc);
CHECK(hipGetLastError()==hipSuccess);
'''


def _pointwise_vector(x, weight, bias, shape):
    return _stop_grad_outputs(jt.code(shape, x.dtype, [x, weight, bias],
        cuda_header=_STREAM_HEADER, cuda_src=_POINTWISE_VECTOR_SOURCE, backend='rocm'))


def _narrow_grouped_shape(x, weight, bias, stride, padding, dilation, groups):
    if (type(groups) is not int or groups <= 1 or jt.flags.amp_reg or x.ndim != 4
            or weight.ndim != 4 or dtype_name(x.dtype) not in ('float16', 'bfloat16')
            or x.dtype != weight.dtype or _output_requires_grad(x, weight, bias)
            or not x._storage_is_contiguous() or not weight._storage_is_contiguous()):
        return None
    n, channels, h, w = x.shape
    oc, per_group, kh, kw = weight.shape
    if (groups >= channels or channels != groups*per_group or oc % groups
            or (bias is not None and (bias.dtype != x.dtype or tuple(bias.shape) != (oc,)))
            or not all(0 < v <= 2147483647 for v in (*x.shape, *weight.shape, *stride, *dilation))
            or not all(0 <= v <= 2147483647 for v in padding)
            or max(x.numel(), weight.numel()) > 2147483647):
        return None
    oh = (h + 2*padding[0] - dilation[0]*(kh-1) - 1)//stride[0] + 1
    ow = (w + 2*padding[1] - dilation[1]*(kw-1) - 1)//stride[1] + 1
    if oh <= 0 or ow <= 0 or n*oc*oh*ow > 2147483647:
        return None
    return n, oc, oh, ow


def _grouped_gemm_shape(x, weight, bias, stride, padding, dilation, groups):
    # Grouped reductions should contract each group as a matrix rather than
    # expanding every output channel into a rank-8 convolution graph. Keep the
    # initial fast path FP32, inference-only, and bound the packed columns.
    if (groups <= 1 or jt.flags.amp_reg or x.ndim != 4 or weight.ndim != 4
            or dtype_name(x.dtype) != 'float32' or dtype_name(weight.dtype) != 'float32'
            or _output_requires_grad(x, weight, bias)):
        return None
    n, channels, height, width = x.shape
    oc, cg, kh, kw = weight.shape
    if (groups == channels or channels != groups * cg or oc % groups
            or (bias is not None and (tuple(bias.shape) != (oc,) or dtype_name(bias.dtype) != 'float32'))
            or not all(0 < v <= 2147483647 for v in (*x.shape, *weight.shape, *stride, *dilation))
            or not all(0 <= v <= 2147483647 for v in padding)):
        return None
    oh = (height + 2*padding[0] - dilation[0]*(kh-1) - 1)//stride[0] + 1
    ow = (width + 2*padding[1] - dilation[1]*(kw-1) - 1)//stride[1] + 1
    inner, columns = cg * kh * kw, n * oh * ow
    if (oh <= 0 or ow <= 0 or inner > 2147483647 or columns > 2147483647
            or n*oc*oh*ow > 2147483647 or groups*inner*columns*4 > (256 << 20)):
        return None
    return n, oc, oh, ow


def _grouped_gemm_conv2d(x, weight, bias, stride, padding, dilation, groups, shape):
    n, oc, oh, ow = shape
    _, cg, kh, kw = weight.shape
    inner = cg * kh * kw
    columns = x.reindex((groups, inner, n*oh*ow), [
        f'i2/{oh*ow}', f'i0*{cg}+i1/{kh*kw}',
        f'(i2/{ow})%{oh}*{stride[0]}-{padding[0]}+(i1/{kw})%{kh}*{dilation[0]}',
        f'i2%{ow}*{stride[1]}-{padding[1]}+i1%{kw}*{dilation[1]}',
    ])
    dense = weight.contiguous().reshape((groups, oc//groups, inner))
    from jittor._runtime.backend_libraries import get_library_ops
    output = get_library_ops('hipblas').hipblas_batched_matmul(dense, columns)
    output = output.reshape((groups, oc//groups, n, oh, ow))
    output = output.transpose((2, 0, 1, 3, 4)).contiguous().reshape(shape)
    if bias is not None:
        output = output + bias.reshape((1, oc, 1, 1))
    return _stop_grad_outputs(output)


def supports_fast_path(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1,
              *, _depthwise_fast_path=True):
    params = _normalize_params(stride, padding, dilation, groups)
    if params is None:
        return False
    stride, padding, dilation, groups = params
    if groups != 1:
        return (_depthwise_shape(x, weight, bias, stride, padding, dilation, groups,
                                 _depthwise_fast_path) is not None
                or _grouped_gemm_shape(x, weight, bias, stride, padding, dilation, groups) is not None
                or _narrow_grouped_shape(x, weight, bias, stride, padding, dilation, groups) is not None)
    dtype = dtype_name(x.dtype)
    floating = ('float32', 'float16', 'bfloat16')
    amp = prefers_half()
    if (x.ndim != 4 or weight.ndim != 4
            or dtype not in floating or dtype_name(weight.dtype) not in floating
            or (bias is not None and dtype_name(bias.dtype) not in floating)
            or not weight._storage_is_contiguous()):
        return False
    if amp:
        dtype = dtype_name(jt.binary_dtype_infer("multiply", x.dtype, weight.dtype))
    elif dtype_name(weight.dtype) != dtype or (bias is not None and dtype_name(bias.dtype) != dtype):
        return False
    if any(size > 2147483647 for sizes in (x.shape, weight.shape, stride, padding, dilation)
           for size in sizes):
        return False
    n, channels, height, width = x.shape
    kh, kw = weight.shape[-2:]
    oh = (height + 2*padding[0] - dilation[0]*(kh-1) - 1)//stride[0] + 1
    ow = (width + 2*padding[1] - dilation[1]*(kw-1) - 1)//stride[1] + 1
    inner, columns = channels*kh*kw, n*oh*ow
    if not (oh > 0 and ow > 0 and oh*ow <= 2147483647 and inner <= 2147483647
            and columns <= 2147483647):
        return False
    workspace_limit = 256 << 20
    if (dtype in ('float16', 'bfloat16') and not jt.flags.amp_reg
            and not _output_requires_grad(x, weight, bias)
            and (bias is None or tuple(bias.shape) == (weight.shape[0],))):
        # For inference the typed core can tile its columns, including when
        # a channel bias is added after the convolution. A separate bias
        # add does not require the full im2col workspace.
        return inner*2 <= workspace_limit
    if inner*columns*4 <= workspace_limit:
        return True
    # A native MIOpen plan owns its bounded workspace independently of
    # the complete im2col tensor. Do not reject large training geometries
    # before the library can check its forward and adjoint solutions.
    if inner*4 > workspace_limit:
        return False
    if not _output_requires_grad(x, weight, bias):
        return dtype == "float32"
    from jittor._runtime.backend_libraries import get_library_ops
    return n > 0 and getattr(get_library_ops('hipblas'), 'miopen_conv2d', None) is not None



_FLOAT_DTYPES = frozenset(('float16', 'bfloat16', 'float32', 'float64'))
_I64_MAX = (1 << 63) - 1


def _ordinary_integer(v):
    return type(v) is int or (isinstance(v, Integral) and not isinstance(v, bool))


def _normalize_params(stride, padding, dilation, groups):
    from jittor.misc import _pair
    stride, padding, dilation = map(_pair, (stride, padding, dilation))
    if (not _ordinary_integer(groups)
            or any(len(dims) != 2 for dims in (stride, padding, dilation))
            or any(not _ordinary_integer(v) for v in (*stride, *padding, *dilation))):
        return None
    return tuple(map(int, stride)), tuple(map(int, padding)), tuple(map(int, dilation)), int(groups)


def _geometry(x, weight, bias, stride, padding, dilation, groups):
    # Shape/precision validity is independent of the chosen device plan.
    # Ordinary integer geometry is by far the common case: avoid invoking
    # numbers.Integral's ABC machinery for every dimension on every layer.
    if (x.ndim != 4 or weight.ndim != 4
            or not _ordinary_integer(groups)
            or any(len(dims) != 2 for dims in (stride, padding, dilation))
            or any(not _ordinary_integer(v) for v in (*stride, *padding, *dilation))):
        return None
    stride = tuple(map(int, stride))
    padding = tuple(map(int, padding))
    dilation = tuple(map(int, dilation))
    groups = int(groups)
    if (not 1 <= groups <= _I64_MAX
            or any(v > _I64_MAX for v in (*stride, *padding, *dilation))
            or min(*stride, *dilation) <= 0 or min(padding) < 0):
        return None
    xd, wd = dtype_name(x.dtype), dtype_name(weight.dtype)
    bd = dtype_name(bias.dtype) if bias is not None else None
    if xd not in _FLOAT_DTYPES or wd not in _FLOAT_DTYPES or (bd is not None and bd not in _FLOAT_DTYPES):
        return None
    if 'float64' in (xd, wd, bd):
        from .convolution3d import precision_supported
        if not precision_supported(x, weight, bias):
            return None
    n, ci, h, w = map(int, x.shape)
    co, ci_group, kh, kw = map(int, weight.shape)
    if (max(n, ci, h, w, co, ci_group, kh, kw) > _I64_MAX
            or min(ci, h, w, co, kh, kw) <= 0 or n < 0
            or ci != ci_group * groups or co % groups
            or (bias is not None and tuple(bias.shape) != (co,))):
        return None
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    return (n, co, oh, ow) if 0 < oh <= _I64_MAX and 0 < ow <= _I64_MAX else None


def supported(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1,
              *, _depthwise_fast_path=True):
    params = _normalize_params(stride, padding, dilation, groups)
    if params is None:
        return False
    stride, padding, dilation, groups = params
    return _geometry(x, weight, bias, stride, padding, dilation, groups) is not None


def _direct(x, weight, shape, stride, padding, dilation, groups):
    from .convolution3d import conv3d_direction
    n, co, oh, ow = shape
    return conv3d_direction(x.unsqueeze(2), weight.unsqueeze(2), (n, co, 1, oh, ow),
                            (1, *stride), (0, *padding), (1, *dilation), groups, 0).squeeze(2)


def _packed(x):
    return x if x._storage_is_contiguous() else x.contiguous()


def _grouped(x, weight, stride, padding, dilation, groups, shape, need_grad):
    from jittor._runtime.backend_libraries import get_library_ops
    dtype = dtype_name(x.dtype)
    # All of MIOpen's packed tensor descriptors and strides must fit int32.
    if (dtype != 'float64' and shape[0] > 0
            and max(x.numel(), weight.numel(), shape[0] * shape[1] * shape[2] * shape[3],
                    *stride, *dilation, *padding) <= 2147483647):
        # The existing small FP32 inference pack remains useful for dense
        # grouped GEMM. The grouped flag is part of every MIOpen plan key.
        if dtype == 'float32' and not need_grad:
            if (hasattr(get_library_ops('hipblas'), 'hipblas_batched_matmul')
                    and _grouped_gemm_shape(x, weight, None, stride, padding, dilation, groups) is not None):
                return _grouped_gemm_conv2d(x, weight, None, stride, padding, dilation, groups, shape)
        native = getattr(get_library_ops('hipblas'), 'miopen_conv2d', None)
        if native is not None:
            try:
                return native(_packed(x), _packed(weight), shape, stride, padding, dilation, 0, groups)
            except jt.JittorError as error:
                misses = ('MIOpen grouped convolution has no bounded forward solution',
                          'MIOpen training convolution has no bounded solution')
                if not any(miss in str(error) for miss in misses):
                    raise
    return _direct(x, weight, shape, stride, padding, dilation, groups)


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1,
           *, _depthwise_fast_path=True):
    params = _normalize_params(stride, padding, dilation, groups)
    if params is None:
        return None
    stride, padding, dilation, groups = params
    shape = _geometry(x, weight, bias, stride, padding, dilation, groups)
    if shape is None:
        return None
    # Promote the two convolution operands under the caller's AMP policy.
    # Casts stay on the tape, so their VJPs land in the original dtypes.
    if jt.flags.amp_reg or x.dtype != weight.dtype:
        compute_dtype = jt.binary_dtype_infer('multiply', x.dtype, weight.dtype)
        x, weight = x.cast(compute_dtype), weight.cast(compute_dtype)
    if bias is not None:
        bias = bias_for_compute_dtype(x, bias)
    if groups != 1 and _depthwise_shape(x, weight, bias, stride, padding, dilation,
                                        groups, _depthwise_fast_path) is not None:
        return _depthwise_conv2d(x, weight, bias, stride, padding, dilation, shape)
    # A wider native bias is promoted by the elementwise add after the
    # convolution. Under AMP the bias above instead follows the product.
    split_bias = bias is not None and bias.dtype != x.dtype
    scope = jt.flag_scope(amp_reg=jt.amp_flags.disabled) if jt.flags.amp_reg else nullcontext()
    with scope:
        requires_grad = _output_requires_grad(x, weight, bias)
        if groups != 1:
            output = _grouped(x, weight, stride, padding, dilation, groups, shape, requires_grad)
        else:
            weight = _packed(weight)
            fused_bias = None if split_bias else bias
            # Geometry and promoted dtype have already been checked. The
            # remaining native-plan admission is representability and one
            # column fitting the workspace budget. Rechecking the high-level
            # legacy predicate here repeated dtype, shape and gradient queries.
            dtype = dtype_name(x.dtype)
            column_bytes = 4 if requires_grad or dtype == 'float32' else 2
            if (dtype != 'float64' and shape[0] > 0
                    and max(x.numel(), weight.numel(), shape[0]*shape[1]*shape[2]*shape[3],
                            *stride, *padding, *dilation) <= 2147483647
                    and weight.numel() // shape[1] * column_bytes <= (256 << 20)):
                output = _dense(_packed(x), weight, fused_bias, stride, padding, dilation, requires_grad)
                if output is not None:
                    if not split_bias:
                        return output
                    return output + bias.reshape((1, shape[1], 1, 1))
            output = _direct(x, weight, shape, stride, padding, dilation, groups)
        if bias is not None:
            output = output + bias.reshape((1, shape[1], 1, 1))
        return output



def _dense(x, weight, bias, stride, padding, dilation, requires_grad):
    dtype = dtype_name(x.dtype)
    if bias is not None and not requires_grad:
        vector_shape = _pointwise_vector_shape(x, weight, bias, stride, padding, dilation, 1)
        if vector_shape is not None:
            return _pointwise_vector(x, weight, bias, vector_shape)
    from jittor._runtime.backend_libraries import get_library_ops
    ops = get_library_ops('hipblas')
    inference = getattr(ops, 'hipblas_conv_inference', None)
    if not requires_grad and (dtype == 'float32' or bias is None) and inference is not None:
        return _stop_grad_outputs(inference(x, weight, [] if bias is None else [bias],
                                            stride, padding, dilation))
    n, channels, height, width = x.shape
    out_channels, _, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    oh = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if (not requires_grad and inference is not None and bias is not None
            and dtype in ('float16', 'bfloat16') and x.dtype == weight.dtype == bias.dtype
            and tuple(bias.shape) == (out_channels,)
            and channels*kh*kw*n*oh*ow*4 > (256 << 20)):
        # The full FP32 columns would exceed the training budget. Use the
        # existing forward-only MIOpen/bounded hipBLAS op just as a bias-free
        # call would, then add the bias in the result dtype. Keep the existing
        # narrow convolution followed by narrow bias-add rounding contract.
        output = inference(x, weight, [], stride, padding, dilation)
        return _stop_grad_outputs(output + bias.reshape((1, out_channels, 1, 1)))
    if n > 0 and (requires_grad or dtype in ('float16', 'bfloat16')):
        native = getattr(ops, "miopen_conv2d", None)
        if native is not None:
            # Low-precision inference also benefits from the one-submission
            # MIOpen/hipBLAS path. Only a genuine capability miss returns to
            # the shared HIP convolution.
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                try:
                    output = native(x, weight, (n,out_channels,oh,ow),
                                    stride, padding, dilation, 0)
                except jt.JittorError as error:
                    if "MIOpen training convolution has no bounded solution" not in str(error):
                        raise
                else:
                    if bias is not None:
                        output = output + bias.reshape((1,out_channels,1,1))
                    return output if requires_grad else _stop_grad_outputs(output)
    return None
