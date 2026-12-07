"""Narrow dense max pooling and ordered value-only pooling on NCHW HIP operands."""
from functools import lru_cache
from math import prod
from numbers import Integral

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_INT_MAX = (1 << 31) - 1


def _geometry(x, kernel, stride, padding, ceil, torch_values):
    if (not isinstance(x, jt.Var) or x.ndim != 4 or jt.flags.amp_reg
            or dtype_name(x.dtype) not in ('float16', 'bfloat16') or _output_requires_grad(x)
            or not x._storage_is_contiguous() or x._storage_offset() or type(ceil) is not bool):
        return None
    for pair in (kernel, stride, padding):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return None
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in pair):
            return None
    n, c, h, w = x.shape
    if min(n, c, h, w) <= 0 or x.numel() > _INT_MAX:
        return None
    out = []
    for size, k, step, pad in zip((h, w), kernel, stride, padding):
        if not 1 <= k <= 15 or not 1 <= step <= _INT_MAX or not 0 <= pad <= k // 2:
            return None
        if size + 2 * pad < k and not (torch_values and ceil):
            return None
        length = (size + 2 * pad - k + (step - 1 if ceil else 0)) // step + 1
        if ceil and (length - 1) * step >= size + pad:
            if not torch_values:
                return None  # Native's existing ceil rule also exposes the final window.
            length -= 1
        if length <= 0:
            return None
        out.append(length)
    if kernel[0] * kernel[1] > 49:
        # Two passes amortize their scratch for wide, overlapping rows.
        if stride[0] != 1 or n * c * h * out[1] > _INT_MAX:
            return None
    if n * c * out[0] * out[1] > _INT_MAX:
        return None
    return tuple(out)


@lru_cache(maxsize=128)
def _window_source(kh, kw, sh, sw, ph, pw, torch_values):
    # Native max chooses the last equal element and retains the first NaN.
    # Torch keeps the first equal maximum and selects a later NaN. Keep the
    # selected narrow value, preserving the sign bit and any NaN payload.
    advance = '(v > best || isnan(v))' if torch_values else '(!(best > v) && !isnan(best))'
    return r'''
    __global__ static void hip_window_max_pool(const in0_type* input, out0_type* output,
            unsigned num, int h, int w, int H, int W) {
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= num) return;
        const unsigned area = unsigned(H)*W, plane = i / area;
        const unsigned pixel = i - plane*area;
        const int oy = pixel/W, ox = pixel-oy*W;
        const long long y0 = (long long)oy*%(sh)d - %(ph)d;
        const long long x0 = (long long)ox*%(sw)d - %(pw)d;
        const auto* src = input + plane*unsigned(h)*w;
        float best = -INFINITY;
        in0_type selected = in0_type(-INFINITY);
        #pragma unroll
        for (int dy=0; dy<%(kh)d; ++dy) {
            long long y=y0+dy;
            if ((unsigned long long)y >= (unsigned)h) continue;
            #pragma unroll
            for (int dx=0; dx<%(kw)d; ++dx) {
                long long x=x0+dx;
                if ((unsigned long long)x >= (unsigned)w) continue;
                in0_type elem=src[y*w+x];
                float v=float(elem);
                if (%(advance)s) { selected=elem; best=v; }
            }
        }
        output[i]=selected;
    }
    unsigned num=out0->num;
    hip_window_max_pool<<<(num+255)/256,256>>>(in0_p,out0_p,num,in0->shape[2],in0->shape[3],out0->shape[2],out0->shape[3]);
    CHECK(hipGetLastError()==hipSuccess);
    ''' % dict(kh=kh, kw=kw, sh=sh, sw=sw, ph=ph, pw=pw, advance=advance)


def _window(x, output_hw, kernel, stride, padding, torch_values):
    return jt.code((*x.shape[:2], *output_hw), x.dtype, [x], backend='rocm',
                   cuda_header='#include <hip/hip_runtime.h>',
                   cuda_src=_window_source(*kernel, *stride, *padding, torch_values))


def _pool_windows(x, output_hw, kernel, stride, padding, torch_values):
    if kernel[0] * kernel[1] > 49 and min(kernel) > 1 and stride[0] == 1:
        # A wide overlapping rectangle is a row max followed by a column max.
        # The narrow row results preserve window order and exceptional values.
        tmp = _window(x, (x.shape[2], output_hw[1]), (1, kernel[1]), (1, stride[1]), (0, padding[1]), torch_values)
        y = _window(tmp, output_hw, (kernel[0], 1), (stride[0], 1), (padding[0], 0), torch_values)
    else:
        y = _window(x, output_hw, kernel, stride, padding, torch_values)
    return _stop_grad_outputs(y)


def supported(x, kernel_size, stride, padding, dilation=None, return_indices=None,
              ceil_mode=False, count_include_pad=True, op='maximum'):
    if op != 'maximum' or return_indices or dilation is not None:
        return False
    return _geometry(x, kernel_size, stride, padding, ceil_mode, False) is not None


@lru_cache(maxsize=128)
def _source(kh, kw, sh, sw):
    return r'''
    __global__ static void hip_narrow_max_pool(const in0_type* x,out0_type* out,
            unsigned int num,int h,int w,int H,int W,int area_shift,int width_shift) {
        const unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i>=num)return;
        unsigned int area=H*W, plane=area_shift>=0 ? i>>area_shift : i/area;
        unsigned int pixel=i-plane*area;
        int row=width_shift>=0 ? pixel>>width_shift : pixel/W;
        int col=pixel-row*W;
        const auto* src=x+plane*h*w+row*%(sh)d*w+col*%(sw)d;
        float value=-INFINITY;
        #pragma unroll
        for(int y=0;y<%(kh)d;++y) {
            #pragma unroll
            for(int z=0;z<%(kw)d;++z) {
                const float v=float(src[y*w+z]);
                // Match native _max's last equal operand and NaN retention;
                // do not substitute maxNum or change signed-zero semantics.
                value=((value>v)|(value!=value))?value:v;
            }
        }
        out[i]=out0_type(value);
    }
    int h=in0->shape[2],w=in0->shape[3],H=out0->shape[2],W=out0->shape[3];
    unsigned int num=out0->num;
    int area=H*W;
    int a_shift=(area&(area-1))?-1:__builtin_ctz((unsigned)area);
    int w_shift=(W&(W-1))?-1:__builtin_ctz((unsigned)W);
    hip_narrow_max_pool<<<(num+255)/256,256>>>(in0_p,out0_p,num,h,w,H,W,a_shift,w_shift);
    CHECK(hipGetLastError()==hipSuccess);
    ''' % dict(kh=kh, kw=kw, sh=sh, sw=sw)


def pool2d(x, kernel_size, stride, padding, dilation=None, return_indices=None,
           ceil_mode=False, count_include_pad=True, op='maximum'):
    if op != 'maximum' or return_indices or dilation is not None:
        return None
    hw = _geometry(x, kernel_size, stride, padding, ceil_mode, False)
    if hw is None:
        return None
    if ceil_mode or any(padding) or max(kernel_size) > 7:
        return _pool_windows(x, hw, kernel_size, stride, padding, False)
    h, w = hw
    return _stop_grad_outputs(jt.code((*x.shape[:2], h, w), x.dtype, [x],
        cuda_header='#include <hip/hip_runtime.h>', cuda_src=_source(*kernel_size, *stride), backend='rocm'))


def supports_torch_values(x, kernel_size, stride, padding, ceil_mode):
    return _geometry(x, kernel_size, stride, padding, ceil_mode, True) is not None


def torch_values(x, kernel_size, stride, padding, ceil_mode):
    hw = _geometry(x, kernel_size, stride, padding, ceil_mode, True)
    if hw is None:
        return None
    return _pool_windows(x, hw, kernel_size, stride, padding, True)


def _dense_average(x, rank):
    return (isinstance(x, jt.Var) and x.ndim == rank + 2
            and dtype_name(x.dtype) in ('float16', 'bfloat16', 'float32')
            and not jt.flags.amp_reg and not _output_requires_grad(x)
            and x._storage_is_contiguous() and min(x.shape) > 0 and x.numel() <= _INT_MAX)


def _adaptive_geometry(x, size):
    if (not _dense_average(x, 2) or not isinstance(size, (tuple, list)) or len(size) != 2
            or any(type(v) is not int or not 0 < v <= _INT_MAX for v in size)):
        return None
    h, w = x.shape[2:]
    H, W = size
    # Large reductions and the global-mean case belong to the parallel mean
    # path. This kernel assigns a small bin to each output lane.
    if (H * W == 1 or prod(x.shape[:2]) * H * W > _INT_MAX
            or ((h + H - 1) // H + 1) * ((w + W - 1) // W + 1) > 256):
        return None
    return h, w, H, W


def supports_adaptive_avg_pool2d(x, size):
    return _adaptive_geometry(x, size) is not None


@lru_cache(maxsize=128)
def _adaptive_source(h, w, H, W):
    return f'''
__global__ __launch_bounds__(256) static void hip_adaptive_avg_pool2d(const in0_type* x, out0_type* y, unsigned n) {{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr unsigned h = {h}, w = {w}, H = {H}, W = {W};
    const unsigned plane = i / (H*W), oy = i / W % H, ox = i % W;
    const unsigned y0 = (uint64_t(oy)*h)/H, y1 = (uint64_t(oy+1)*h+H-1)/H;
    const unsigned x0 = (uint64_t(ox)*w)/W, x1 = (uint64_t(ox+1)*w+W-1)/W;
    const auto* src = x + plane*h*w;
    float sum = 0.f;
    for (unsigned row=y0; row<y1; ++row)
        for (unsigned col=x0; col<x1; ++col)
            sum += float(src[row*w+col]);
    y[i] = out0_type(sum / float((y1-y0)*(x1-x0)));
}}
const unsigned n = out0->num;
hip_adaptive_avg_pool2d<<<(n+255)/256,256>>>(in0_p,out0_p,n);
CHECK(hipGetLastError() == hipSuccess);
'''


_AVERAGE_HEADER = '#include <hip/hip_runtime.h>\n#include <cstdint>'


def adaptive_avg_pool2d(x, size):
    geometry = _adaptive_geometry(x, size)
    if geometry is None:
        return None
    return _stop_grad_outputs(jt.code((*x.shape[:2], *size), x.dtype, [x], backend='rocm',
        cuda_header=_AVERAGE_HEADER, cuda_src=_adaptive_source(*geometry)))


def _avg3d_geometry(x, kernel, stride, padding, ceil, include_pad):
    if (not _dense_average(x, 3) or type(ceil) is not bool or type(include_pad) is not bool
            or any(not isinstance(v, (tuple, list)) or len(v) != 3 for v in (kernel, stride, padding))
            or any(type(v) is not int for values in (kernel, stride, padding) for v in values)
            or not 0 < prod(kernel) <= 256):
        return None
    output = []
    for size, k, s, p in zip(x.shape[2:], kernel, stride, padding):
        if k < 1 or not 1 <= s <= _INT_MAX or not 0 <= p <= k // 2:
            return None
        out = (size + 2*p - k + (s-1 if ceil else 0)) // s + 1
        if ceil and (out-1)*s >= size+p:
            out -= 1
        if out <= 0:
            return None
        output.append(out)
    return tuple(output) if prod(x.shape[:2]) * prod(output) <= _INT_MAX else None


def supports_avg_pool3d(x, kernel, stride, padding, ceil, include_pad):
    return _avg3d_geometry(x, kernel, stride, padding, ceil, include_pad) is not None


@lru_cache(maxsize=128)
def _avg3d_source(kernel, stride, padding, include_pad):
    kd, kh, kw = kernel
    sd, sh, sw = stride
    pd, ph, pw = padding
    counts = ('max(1LL, min(start+width, size+pad)-start)' if include_pad else
              'max(1LL, min(start+width, size)-max(start, 0LL))')
    return f'''
__device__ static int hip_avg3d_count(long long start, long long size, int width, int pad) {{
    {'(void)pad;' if not include_pad else ''}
    return int({counts});
}}
__global__ __launch_bounds__(256) static void hip_avg_pool3d(const in0_type* x, out0_type* y, unsigned n,
                                      unsigned d, unsigned h, unsigned w,
                                      unsigned D, unsigned H, unsigned W) {{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned plane = i/(D*H*W), od = i/(H*W)%D, oh = i/W%H, ow = i%W;
    const long long z = (long long)od*{sd}-{pd}, a = (long long)oh*{sh}-{ph}, b = (long long)ow*{sw}-{pw};
    const auto* src = x + plane*d*h*w;
    float sum = 0.f;
    for (long long iz=max(z,0LL); iz<min(z+{kd},(long long)d); ++iz)
        for (long long iy=max(a,0LL); iy<min(a+{kh},(long long)h); ++iy)
            for (long long ix=max(b,0LL); ix<min(b+{kw},(long long)w); ++ix)
                sum += float(src[(iz*h+iy)*w+ix]);
    const int count = hip_avg3d_count(z,d,{kd},{pd}) * hip_avg3d_count(a,h,{kh},{ph}) * hip_avg3d_count(b,w,{kw},{pw});
    y[i] = out0_type(sum / count);
}}
const unsigned n = out0->num;
hip_avg_pool3d<<<(n+255)/256,256>>>(in0_p,out0_p,n,
    in0->shape[2],in0->shape[3],in0->shape[4],out0->shape[2],out0->shape[3],out0->shape[4]);
CHECK(hipGetLastError() == hipSuccess);
'''


def avg_pool3d(x, kernel, stride, padding, ceil, include_pad):
    output = _avg3d_geometry(x, kernel, stride, padding, ceil, include_pad)
    if output is None:
        return None
    return _stop_grad_outputs(jt.code((*x.shape[:2], *output), x.dtype, [x], backend='rocm',
        cuda_header=_AVERAGE_HEADER,
        cuda_src=_avg3d_source(tuple(kernel), tuple(stride), tuple(padding), include_pad)))
