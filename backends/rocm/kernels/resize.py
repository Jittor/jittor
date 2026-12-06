"""Dense inference resampling on HIP, with one sampling/rounding pass.

The native resize entry retains its existing float32 mixed-type interpolation
result and edge sampling. The Torch entry carries the original scale factors
and follows Torch's opmath/rounding and border rules instead. The Torch bilinear path also accepts dense channels-last views and preserves
that memory format in its output.
"""
from functools import lru_cache
from numbers import Integral, Real
import math

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


DTYPES = frozenset(('float16', 'bfloat16', 'float32'))
_MAX_NUMEL = (1 << 31) - 1


def _channels_last_2d(x):
    # A dense NHWC allocation exposed as logical NCHW. Singleton axes do
    # not contribute to the address; unbatched feature maps commonly give
    # their singleton N a non-canonical stride.
    expected = 1
    strides = x._storage_strides()
    for axis in (1, 3, 2, 0):
        length = x.shape[axis]
        if length > 1 and strides[axis] != expected:
            return False
        expected *= length
    return True


def _admit(x, size, mode, align_corners, *, allow_channels_last=False, allow_bicubic=False):
    if (not isinstance(x, jt.Var) or x.ndim != 4 or jt.flags.amp_reg
            or _output_requires_grad(x) or dtype_name(x.dtype) not in DTYPES
            or x._storage_offset()
            or type(align_corners) is not bool
            or mode not in ('nearest', 'nearest-exact', 'bilinear', 'bicubic')
            or (mode == 'bicubic' and not allow_bicubic)
            or (mode in ('nearest', 'nearest-exact') and align_corners)):
        return False
    if not x._storage_is_contiguous() and not (allow_channels_last and mode in ('bilinear', 'bicubic') and _channels_last_2d(x)):
        return False
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or any(not isinstance(v, Integral) or isinstance(v, bool) for v in size)):
        return False
    n, c, h, w = x.shape
    H, W = size
    if (min(n, c, h, w, H, W) <= 0 or max(h, w, H, W) > 32768
            or x.numel() > _MAX_NUMEL or n * c * H * W > _MAX_NUMEL):
        return False
    # Ordinary nearest already uses index-only reindex. The twofold path
    # coalesces adjacent writes and shares each source with four outputs.
    if mode in ('nearest', 'nearest-exact') and (H != 2 * h or W != 2 * w):
        return False
    return True


def supports_resize(x, size, mode='nearest', align_corners=False, tf_mode=False):
    return tf_mode is False and _admit(x, size, mode, align_corners)


def _torch_geometry(x, size, scale_factor, mode, align_corners, recompute_scale_factor):
    if not isinstance(x, jt.Var) or x.ndim != 4:
        return None
    if recompute_scale_factor is not None and type(recompute_scale_factor) is not bool:
        return None
    if (size is None) == (scale_factor is None):
        return None
    factors = None
    if size is not None:
        if recompute_scale_factor:
            return None
        if isinstance(size, Integral):
            size = (size, size)
    else:
        factors = (scale_factor, scale_factor) if isinstance(scale_factor, Real) else scale_factor
        if (not isinstance(factors, (tuple, list)) or len(factors) != 2
                or not all(isinstance(f, Real) and not isinstance(f, bool) and math.isfinite(f)
                           and f > 0 for f in factors)):
            return None
        targets = tuple(float(dim) * f for dim, f in zip(x.shape[-2:], factors))
        if not all(math.isfinite(v) and 1 <= v <= 32768 for v in targets):
            return None
        size = tuple(int(v) for v in targets)
    if not _admit(x, size, mode, align_corners, allow_channels_last=True, allow_bicubic=True):
        return None
    if mode in ('nearest', 'nearest-exact') and factors is not None and not recompute_scale_factor:
        if not all(f == 2.0 for f in factors):
            return None
    size = tuple(map(int, size))
    # An explicit scale is not necessarily input_size/output_size after
    # integer output-shape rounding. It must reach the sampling kernel.
    ratios = (None, None) if factors is None or recompute_scale_factor or align_corners else tuple(1.0 / f for f in factors)
    if any(r is not None and (not math.isfinite(r) or r <= 0 or r > 32768) for r in ratios):
        return None
    return size, ratios


def supports_interpolate(x, size=None, scale_factor=None, mode='nearest', align_corners=False, recompute_scale_factor=None):
    return _torch_geometry(x, size, scale_factor, mode, align_corners, recompute_scale_factor) is not None


_HEADER = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
namespace jittor {
struct ResizeAxis { int a, b; float t; };
template<class T> struct alignas(2*sizeof(T)) ResizePair { T a, b; };

__device__ static inline ResizeAxis resize_axis(int i, int in, int out, float ratio,
                                                bool aligned, bool torch_semantics) {
    float p;
    if (torch_semantics) {
        p=aligned ? ratio*float(i) : ratio*(float(i)+0.5f)-0.5f;
        p=fmaxf(p,0.f);
    } else if (aligned) {
        p=float(i*(in-1))/float(out>1?out-1:1);
    } else {
        p=(float(i)+0.5f)*float(in)/float(out)-0.5f;
        if(out>in)p=fminf(fmaxf(p,0.f),float(in-1));
    }
    int a=int(p), b=a+1;
    // The legacy native graph reads a zero sentinel outside the source.
    // Torch instead replicates the last source element at both neighbors.
    if(torch_semantics){a=min(a,in-1);b=min(b,in-1);}
    return {a,b,p-float(a)};
}

template<typename T>
__device__ static inline float resize_load(const T* x,int y,int xcol,int h,int w) {
    return (unsigned)y<(unsigned)h && (unsigned)xcol<(unsigned)w ? float(x[y*w+xcol]) : 0.f;
}

template<typename T>
__device__ static inline float resize_blend(const T* src,ResizeAxis y,ResizeAxis x,int h,int w,bool torch_semantics) {
    float a=resize_load(src,y.a,x.a,h,w), b=resize_load(src,y.b,x.a,h,w);
    float c=resize_load(src,y.a,x.b,h,w), d=resize_load(src,y.b,x.b,h,w);
    if(torch_semantics) {
        float upper=(1.f-x.t)*a+x.t*c, lower=(1.f-x.t)*b+x.t*d;
        return (1.f-y.t)*upper+y.t*lower;
    }
    float left=y.t*b+(1.f-y.t)*a, right=y.t*d+(1.f-y.t)*c;
    return left*(1.f-x.t)+right*x.t;
}

template<class T> struct alignas(4*sizeof(T)) ResizeFour { T el[4]; };
template<class T> __device__ static inline void resize_horizontal_pair(const T* src,int w,int col,int row,float* a,float* b){
    int prevx=max(col-1,0),nextx=min(col+2,w-1);
    float x[4]={float(src[row*w+prevx]),float(src[row*w+col]),float(src[row*w+col+1]),float(src[row*w+nextx])};
    // The first output reads the next element with weight zero at the
    // Torch left border. Retain that term so NaN/Inf behavior is identical.
    a[0]=col==0 ? 1.f*x[1]+0.f*x[2] : .25f*x[0]+.75f*x[1];
    a[1]=.75f*x[1]+.25f*x[2];
    b[0]=.25f*x[1]+.75f*x[2];
    b[1]=.75f*x[2]+.25f*x[3];
}
}
'''


@lru_cache(maxsize=16)
def _source(mode, native, align_corners, implicit_scale):
    # Static policy only; tensor extents and scale are passed from the host.
    if implicit_scale:
        ratio_init = '''float ry=aligned?(H>1?float(h-1)/float(H-1):0.f):float(h)/float(H);
        float rx=aligned?(W>1?float(w-1)/float(W-1):0.f):float(w)/float(W);'''
    else:
        ratio_init = 'float ry=data["ry"], rx=data["rx"];'
    nearest = mode != 'bilinear'
    return r'''

    __global__ static void hip_resize_four(const in0_type* x,out0_type* y,unsigned count,int h,int w,int area_shift,int width_shift){
        unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
        const unsigned area=h*w/2, plane=area_shift>=0?i>>area_shift:i/area,pix=i-plane*area;
        int row=width_shift>=0?pix>>width_shift:pix/(w/2),col=2*(pix-row*(w/2));
        const auto* src=x+plane*h*w;
        float a[2],b[2],c[2],d[2],e[2],f[2];
        resize_horizontal_pair(src,w,col,max(row-1,0),a,b);
        resize_horizontal_pair(src,w,col,row,c,d);
        resize_horizontal_pair(src,w,col,min(row+1,h-1),e,f);
        ResizeFour<out0_type> upper,lower;
        #pragma unroll
        for(int k=0;k<2;k++){
            upper.el[k]=out0_type(row==0?1.f*c[k]+0.f*e[k]:.25f*a[k]+.75f*c[k]);
            upper.el[k+2]=out0_type(row==0?1.f*d[k]+0.f*f[k]:.25f*b[k]+.75f*d[k]);
            lower.el[k]=out0_type(.75f*c[k]+.25f*e[k]);
            lower.el[k+2]=out0_type(.75f*d[k]+.25f*f[k]);
        }
        auto* dest=y+plane*4*h*w+row*4*w+col*2;
        *reinterpret_cast<ResizeFour<out0_type>*>(dest)=upper;
        *reinterpret_cast<ResizeFour<out0_type>*>(dest+2*w)=lower;
    }

    __global__ static void hip_resize_bilinear(const in0_type* x,out0_type* y,
        unsigned int num,int h,int w,int H,int W,float ry,float rx) {
        constexpr bool aligned=%(aligned)s, torch_semantics=%(torch)s;
        const unsigned int idx=blockIdx.x*blockDim.x+threadIdx.x;
        if(idx>=num)return;
        unsigned int area=H*W, plane=idx/area, pixel=idx-plane*area;
        int oy=pixel/W, ox=pixel-oy*W;
        ResizeAxis yy=resize_axis(oy,h,H,ry,aligned,torch_semantics);
        ResizeAxis xx=resize_axis(ox,w,W,rx,aligned,torch_semantics);
        y[idx]=out0_type(resize_blend(x+plane*h*w,yy,xx,h,w,torch_semantics));
    }
    __global__ static void hip_resize_twice(const in0_type* x,out0_type* y,
        unsigned int num,int h,int w,int height_shift,int width_shift,bool packed) {
        constexpr bool torch_semantics=%(torch)s, nearest=%(nearest)s;
        unsigned int idx=blockIdx.x*blockDim.x+threadIdx.x;
        if(idx>=num)return;
        unsigned int area=h*w, plane=height_shift>=0 ? idx>>height_shift : idx/area;
        unsigned int pixel=idx-plane*area;
        int row=width_shift>=0 ? pixel>>width_shift : pixel/w, col=pixel-row*w;
        int H=h*2, W=w*2;
        unsigned int dest=plane*H*W+row*2*W+col*2;
        out0_type a,b,c,d;
        if(nearest) {
            a=b=c=d=out0_type(x[idx]);
        } else {
            // For exact twofold Torch resampling the integer neighbors and
            // weights are known without running the more general coordinate
            // mapper. Keep both edge samples (even when their weight is zero).
            if (torch_semantics) {
                const auto* src=x+plane*area;
                const int prevx=max(col-1,0),nextx=min(col+1,w-1);
                const int prevy=max(row-1,0),nexty=min(row+1,h-1);
                const int xupper=col==0?nextx:col;
                const float xt=col==0?0.f:.75f;
                const float yl=row==0?0.f:.75f;
                const int yupper=row==0?nexty:row;
                float al=float(src[prevy*w+prevx]), am=float(src[prevy*w+col]), ar=float(src[prevy*w+nextx]);
                float bl=float(src[yupper*w+prevx]), bm=float(src[yupper*w+col]), br=float(src[yupper*w+nextx]);
                float cl=float(src[row*w+prevx]), cm=float(src[row*w+col]), cr=float(src[row*w+nextx]);
                float dl=float(src[nexty*w+prevx]), dm=float(src[nexty*w+col]), dr=float(src[nexty*w+nextx]);
                float ax=col==0?ar:am,bx=col==0?br:bm,cx=col==0?cr:cm,dx=col==0?dr:dm;
                float a0=(1.f-xt)*al+xt*ax, a1=.75f*am+.25f*ar;
                float b0=(1.f-xt)*bl+xt*bx, b1=.75f*bm+.25f*br;
                float c0=(1.f-xt)*cl+xt*cx, c1=.75f*cm+.25f*cr;
                float d0=(1.f-xt)*dl+xt*dx, d1=.75f*dm+.25f*dr;
                a=out0_type((1.f-yl)*a0+yl*b0);
                b=out0_type((1.f-yl)*a1+yl*b1);
                c=out0_type(.75f*c0+.25f*d0);
                d=out0_type(.75f*c1+.25f*d1);
            } else {
                const auto* src=x+plane*area;
                ResizeAxis y0=resize_axis(2*row,h,H,0.5f,false,torch_semantics);
                ResizeAxis y1=resize_axis(2*row+1,h,H,0.5f,false,torch_semantics);
                ResizeAxis x0=resize_axis(2*col,w,W,0.5f,false,torch_semantics);
                ResizeAxis x1=resize_axis(2*col+1,w,W,0.5f,false,torch_semantics);
                a=out0_type(resize_blend(src,y0,x0,h,w,torch_semantics));
                b=out0_type(resize_blend(src,y0,x1,h,w,torch_semantics));
                c=out0_type(resize_blend(src,y1,x0,h,w,torch_semantics));
                d=out0_type(resize_blend(src,y1,x1,h,w,torch_semantics));
            }
        }
        if (packed) {
            using Pair=ResizePair<out0_type>;
            *reinterpret_cast<Pair*>(y+dest)={a,b};
            *reinterpret_cast<Pair*>(y+dest+W)={c,d};
        } else {
            y[dest]=a;y[dest+1]=b;y[dest+W]=c;y[dest+W+1]=d;
        }
    }
    __global__ static void hip_resize_identity(const in0_type* x, out0_type* y,unsigned int num) {
        unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i<num)y[i]=out0_type(x[i]);
    }
    constexpr bool aligned=%(aligned)s;
    int h=in0->shape[2], w=in0->shape[3], H=out0->shape[2], W=out0->shape[3];
    unsigned int num=out0->num;
    %(ratio_init)s
    if(!%(native)s && h==H && w==W) {
        hip_resize_identity<<<(num+255)/256,256>>>(in0_p,out0_p,num);
    } else if(!aligned && H==2*h && W==2*w && ry==0.5f && rx==0.5f) {
        const int area=h*w;
        int a_shift=(area&(area-1))?-1:__builtin_ctz((unsigned)area);
        int w_shift=(w&(w-1))?-1:__builtin_ctz((unsigned)w);
        bool packed=reinterpret_cast<uintptr_t>(out0_p)%%(sizeof(out0_type)*2)==0;
        unsigned int inputs=in0->num;
        // Narrow outputs with an even input row can be written four at a
        // time, sharing the horizontal halo between neighboring source pixels.
        // Leave small workloads and FP32 on the single-input-thread path.
        if (!%(native)s && !%(nearest)s && sizeof(out0_type)==2 && inputs>=(1u<<20)
                && w%%2==0 && reinterpret_cast<uintptr_t>(out0_p)%%(4*sizeof(out0_type))==0) {
            hip_resize_four<<<(inputs/2+255)/256,256>>>(in0_p,out0_p,inputs/2,h,w,
                a_shift<0?-1:a_shift-1,w_shift<0?-1:w_shift-1);
        } else {
            hip_resize_twice<<<(inputs+255)/256,256>>>(in0_p,out0_p,inputs,h,w,a_shift,w_shift,packed);
        }
    } else {
        hip_resize_bilinear<<<(num+255)/256,256>>>(in0_p,out0_p,num,h,w,H,W,ry,rx);
    }
    CHECK(hipGetLastError()==hipSuccess);
    ''' % dict(aligned='true' if align_corners else 'false',torch='false' if native else 'true',
               native='true' if native else 'false',nearest='true' if nearest else 'false',ratio_init=ratio_init)


def _resize(x, size, mode, align_corners, native=False, ratios=(None, None)):
    dtype = x.dtype
    kwargs = {}
    implicit = ratios == (None, None)
    if not implicit:
        kwargs['data'] = {'ry': float(ratios[0]), 'rx': float(ratios[1])}
    return _stop_grad_outputs(jt.code((*x.shape[:2], *size), dtype, [x],
        cuda_header=_HEADER, cuda_src=_source(mode, native, align_corners, implicit), backend='rocm', **kwargs))


def resize(x, size, mode='nearest', align_corners=False, tf_mode=False):
    if not supports_resize(x, size, mode, align_corners, tf_mode):
        return None
    return _resize(x, size, mode, align_corners, native=True)


@lru_cache(maxsize=4)
def _channels_last_source(aligned, implicit_scale):
    if implicit_scale:
        scale_init = """float ry = aligned ? (H > 1 ? float(h-1) / float(H-1) : 0.f) : float(h) / float(H);
        float rx = aligned ? (W > 1 ? float(w-1) / float(W-1) : 0.f) : float(w) / float(W);"""
    else:
        scale_init = 'float ry = data["ry"], rx = data["rx"];'
    return r'''
    __global__ static void hip_channels_last_bilinear(const in0_type* input, out0_type* output,
            unsigned count, int h, int w, int H, int W, int channels, float ry, float rx) {
        unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= count) return;
        if (h == H && w == W) {
            output[idx] = input[idx];
            return;
        }
        unsigned pixel = idx / channels;
        unsigned batch = pixel / (H*W);
        int channel = idx - pixel*channels;
        int oy = pixel/W %% H, ox = pixel %% W;
        auto yy = resize_axis(oy,h,H,ry,%(aligned)s,true);
        auto xx = resize_axis(ox,w,W,rx,%(aligned)s,true);
        const auto* src = input + batch*h*w*channels + channel;
        float upper = (1.f-xx.t)*float(src[(yy.a*w+xx.a)*channels]) + xx.t*float(src[(yy.a*w+xx.b)*channels]);
        float lower = (1.f-xx.t)*float(src[(yy.b*w+xx.a)*channels]) + xx.t*float(src[(yy.b*w+xx.b)*channels]);
        output[idx] = out0_type((1.f-yy.t)*upper + yy.t*lower);
    }
    constexpr bool aligned = %(aligned)s;
    int h=in0->shape[1], w=in0->shape[2], channels=in0->shape[3];
    int H=out0->shape[1], W=out0->shape[2];
    %(scales)s
    unsigned count = out0->num;
    hip_channels_last_bilinear<<<(count+255)/256,256>>>(in0_p,out0_p,count,h,w,H,W,channels,ry,rx);
    CHECK(hipGetLastError()==hipSuccess);
    ''' % dict(aligned='true' if aligned else 'false', scales=scale_init)


def _channels_last_bilinear(x, size, align_corners, ratios):
    n, channels, _, _ = x.shape
    implicit = ratios == (None, None)
    kwargs = {} if implicit else {'data': {'ry': float(ratios[0]), 'rx': float(ratios[1])}}
    # Give CodeOp the dense physical NHWC view. The output follows this
    # layout, and permuting its metadata restores the public NCHW dimensions.
    physical = x.permute(0, 2, 3, 1)
    output = jt.code((n, *size, channels), x.dtype, [physical], cuda_header=_HEADER,
                     cuda_src=_channels_last_source(align_corners, implicit), backend='rocm', **kwargs)
    return _stop_grad_outputs(output.permute(0, 3, 1, 2))


_CUBIC_HEADER = r'''#include <hip/hip_runtime.h>
namespace jittor {
__device__ static inline float cubic1(float x) {
    constexpr float A = -.75f;
    return ((A+2.f)*x-(A+3.f))*x*x+1.f;
}
__device__ static inline float cubic2(float x) {
    constexpr float A = -.75f;
    return ((A*x-5.f*A)*x+8.f*A)*x-4.f*A;
}
__device__ static inline void cubic_coeff(float t,float* c) {
    c[0]=cubic2(t+1.f);c[1]=cubic1(t);c[2]=cubic1(1.f-t);c[3]=cubic2(2.f-t);
}
__device__ static inline float cubic_blend(float a,float b,float c,float d,const float* w) {
    return a*w[0]+b*w[1]+c*w[2]+d*w[3];
}
}
'''


@lru_cache(maxsize=8)
def _bicubic_source(channel_last, aligned, implicit_scale):
    scales = ('''float ry = aligned ? (H > 1 ? float(h-1) / float(H-1) : 0.f) : float(h) / float(H);
    float rx = aligned ? (W > 1 ? float(w-1) / float(W-1) : 0.f) : float(w) / float(W);'''
        if implicit_scale else 'float ry=data["ry"], rx=data["rx"];')
    return r'''
__global__ static void hip_resize_bicubic(const in0_type* x,out0_type* y,unsigned count,
        int h,int w,int H,int W,int c,float ry,float rx) {
    constexpr bool channel_last=%(last)s, aligned=%(aligned)s;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    if(h==H && w==W) { y[i]=out0_type(x[i]);return; }
    unsigned pixel=channel_last?i/c:i%%(H*W), plane=channel_last?pixel/(H*W):i/(H*W);
    int oy=(pixel/W)%%H, ox=pixel%%W;
    const auto* src=channel_last?x+plane*h*w*c+i%%c:x+plane*h*w;
    int spatial_stride=channel_last?c:1;
    // Bicubic uses the unclamped half-pixel coordinate and clamps each of
    // the four tap positions separately. This differs from linear borders.
    float sy=aligned?ry*float(oy):ry*(float(oy)+.5f)-.5f;
    float sx=aligned?rx*float(ox):rx*(float(ox)+.5f)-.5f;
    int iy=int(floorf(sy)), ix=int(floorf(sx));
    float wy[4],wx[4],rows[4];
    cubic_coeff(sy-float(iy),wy);cubic_coeff(sx-float(ix),wx);
    int xs[4];
    #pragma unroll
    for(int j=0;j<4;++j) xs[j]=min(max(ix+j-1,0),w-1);
    #pragma unroll
    for(int j=0;j<4;++j) {
        const auto* row=src+min(max(iy+j-1,0),h-1)*w*spatial_stride;
        rows[j]=cubic_blend(float(row[xs[0]*spatial_stride]),float(row[xs[1]*spatial_stride]),
            float(row[xs[2]*spatial_stride]),float(row[xs[3]*spatial_stride]),wx);
    }
    y[i]=out0_type(cubic_blend(rows[0],rows[1],rows[2],rows[3],wy));
}
constexpr bool channel_last=%(last)s,aligned=%(aligned)s;
int h=in0->shape[channel_last?1:2],w=in0->shape[channel_last?2:3];
int H=out0->shape[channel_last?1:2],W=out0->shape[channel_last?2:3],c=in0->shape[channel_last?3:1];
%(scales)s
unsigned count=out0->num;
hip_resize_bicubic<<<(count+255)/256,256>>>(in0_p,out0_p,count,h,w,H,W,c,ry,rx);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(last='true' if channel_last else 'false', aligned='true' if aligned else 'false',scales=scales)


def _bicubic_resize(x, size, align_corners, ratios):
    n,c,_,_=x.shape
    channel_last=not x._storage_is_contiguous()
    implicit=ratios==(None,None)
    kwargs={} if implicit else {'data':{'ry':float(ratios[0]),'rx':float(ratios[1])}}
    physical=x.permute(0,2,3,1) if channel_last else x
    shape=(n,*size,c) if channel_last else (n,c,*size)
    result=jt.code(shape,x.dtype,[physical],cuda_header=_CUBIC_HEADER,
        cuda_src=_bicubic_source(channel_last,align_corners,implicit),backend='rocm',**kwargs)
    return _stop_grad_outputs(result.permute(0,3,1,2) if channel_last else result)


def interpolate(x, size=None, scale_factor=None, mode='nearest', align_corners=False, recompute_scale_factor=None):
    geometry = _torch_geometry(x, size, scale_factor, mode, align_corners, recompute_scale_factor)
    if geometry is None:
        return None
    size, ratios = geometry
    if mode == 'bicubic':
        return _bicubic_resize(x, size, align_corners, ratios)
    if mode == 'bilinear' and not x._storage_is_contiguous():
        return _channels_last_bilinear(x, size, align_corners, ratios)
    return _resize(x, size, mode, align_corners, ratios=ratios)
