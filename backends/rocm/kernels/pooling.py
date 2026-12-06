"""Narrow dense max pooling and ordered value-only pooling on NCHW HIP operands."""
from functools import lru_cache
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
