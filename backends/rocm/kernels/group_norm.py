"""Specialized FP16 GroupNorm inference kernels (dense channel-tiled and segmented wide-row) for HIP."""
from functools import lru_cache
import math

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs
from jittor.nn.functional.activation import offer_activation
from .normalization import supports_group_norm


_DENSE_HEADER = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace jittor {
struct alignas(16) GroupHalfPack { __half2 values[4]; };

template<int Threads>
__device__ static float2 gn_reduce(float2 value, float2* scratch) {
    const int wave = warpSize;
    const int lane = threadIdx.x % wave;
    const int subgroup = threadIdx.x / wave;
    for (int offset = wave / 2; offset; offset >>= 1) {
        value.x += __shfl_down(value.x, offset, wave);
        value.y += __shfl_down(value.y, offset, wave);
    }
    if (!lane) scratch[subgroup] = value;
    __syncthreads();
    if (!subgroup) {
        const int waves = Threads / wave;
        value = lane < waves ? scratch[lane] : float2{0.f, 0.f};
        for (int offset = waves / 2; offset; offset >>= 1) {
            value.x += __shfl_down(value.x, offset, wave);
            value.y += __shfl_down(value.y, offset, wave);
        }
        if (!lane) scratch[0] = value;
    }
    __syncthreads();
    const float2 total = scratch[0];
    __syncthreads();  // All waves must read the result before reusing scratch.
    return total;
}

template<int Threads>
__global__ __launch_bounds__(Threads) static void gn_row_stats(
        const in0_type* input, float* stats, int width, float eps) {
    const auto* row = reinterpret_cast<const __half*>(input) + int64_t(blockIdx.x) * width;
    const int thread = threadIdx.x;
    __shared__ float2 scratch[Threads / 32];
    float2 moments[4] = {};
    if (!(width % 8) && !(reinterpret_cast<uintptr_t>(row) % 16)) {
        const auto* packed = reinterpret_cast<const GroupHalfPack*>(row);
        for (int i = thread; i < width / 8; i += Threads) {
            const GroupHalfPack pack = packed[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = __half22float2(pack.values[j]);
                moments[j].x += x.x + x.y;
                moments[j].y = fmaf(x.y, x.y, fmaf(x.x, x.x, moments[j].y));
            }
        }
    } else {
        for (int i = thread; i < width; i += Threads) {
            const float x = __half2float(row[i]);
            moments[0].x += x;
            moments[0].y = fmaf(x, x, moments[0].y);
        }
    }
    const float2 total = gn_reduce<Threads>({(moments[0].x + moments[1].x) + (moments[2].x + moments[3].x),
                                    (moments[0].y + moments[1].y) + (moments[2].y + moments[3].y)}, scratch);
    float center = total.x / width;
    const float average_square = total.y / width;
    float variance = fmaf(-center, center, average_square);
    float anchor = 0.f;
    if (isfinite(average_square) && variance <= .03125f * average_square) {
        // Recompute centered moments when subtraction of raw moments can
        // magnify their rounding error. Keep the anchor separate in the output.
        anchor = __half2float(row[0]);
        float sum = 0.f;
        for (int i = thread; i < width; i += Threads) sum += __half2float(row[i]) - anchor;
        center = gn_reduce<Threads>({sum, 0.f}, scratch).x / width;
        float squares = 0.f;
        for (int i = thread; i < width; i += Threads) {
            const float d = (__half2float(row[i]) - anchor) - center;
            squares = fmaf(d, d, squares);
        }
        variance = gn_reduce<Threads>({squares, 0.f}, scratch).x / width;
    }
    if (!thread) {
        stats[blockIdx.x * 3] = anchor;
        stats[blockIdx.x * 3 + 1] = center;
        stats[blockIdx.x * 3 + 2] = rsqrtf(variance + eps);
    }
    return;
}

__device__ static float gn_apply_value(float input, float anchor, float center, float inverse,
                                      float scale, float shift) {
    float value = ((input - anchor) - center) * inverse;
    value = value * scale + shift;
    GN_ACTIVATION
    return value;
}

__global__ __launch_bounds__(128) static void gn_channel_tiles(
        const in0_type* input, const in1_type* weight, const in2_type* bias,
        const float* stats, out0_type* output, int spatial, unsigned channels, unsigned channels_per_group, unsigned tiles) {
    const unsigned plane = blockIdx.x / tiles;
    const unsigned tile = blockIdx.x % tiles;
    const unsigned channel = plane % channels;
    const unsigned group = plane / channels_per_group;
    const int64_t base = int64_t(plane) * spatial;
    const float anchor = stats[group * 3];
    const float center = stats[group * 3 + 1];
    const float inverse = stats[group * 3 + 2];
    const float scale = float(weight[channel]), shift = float(bias[channel]);
    const auto* x = reinterpret_cast<const __half*>(input) + base;
    auto* y = reinterpret_cast<__half*>(output) + base;
    constexpr int tile_width = 1024;
    const int end = min(spatial, int((tile + 1) * tile_width));
    const int start = tile * tile_width;
    if (!(spatial % 8) && !(reinterpret_cast<uintptr_t>(x) % 16) && !(reinterpret_cast<uintptr_t>(y) % 16)) {
        const int j = start / 8 + threadIdx.x;
        if (j < end / 8) {
            GroupHalfPack pack = reinterpret_cast<const GroupHalfPack*>(x)[j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto pair = __half22float2(pack.values[i]);
                const float a = gn_apply_value(pair.x, anchor, center, inverse, scale, shift);
                const float b = gn_apply_value(pair.y, anchor, center, inverse, scale, shift);
                pack.values[i] = __floats2half2_rn(a, b);
            }
            reinterpret_cast<GroupHalfPack*>(y)[j] = pack;
        }
    } else if (!(spatial % 2) && !(reinterpret_cast<uintptr_t>(x) % 4) && !(reinterpret_cast<uintptr_t>(y) % 4)) {
        // Rows that cannot promise 128-bit alignment can still use packed pairs.
        for (int j = start / 2 + threadIdx.x; j < end / 2; j += blockDim.x) {
            const auto pair = __half22float2(reinterpret_cast<const __half2*>(x)[j]);
            const float a = gn_apply_value(pair.x, anchor, center, inverse, scale, shift);
            const float b = gn_apply_value(pair.y, anchor, center, inverse, scale, shift);
            reinterpret_cast<__half2*>(y)[j] = __floats2half2_rn(a, b);
        }
    } else {
        for (int j = start + threadIdx.x; j < end; j += blockDim.x) {
            y[j] = __float2half(gn_apply_value(__half2float(x[j]), anchor, center, inverse, scale, shift));
        }
    }
    return;
}
}
'''


@lru_cache(maxsize=128)
def _dense_source(groups, eps, act, wide_block):
    header = _DENSE_HEADER.replace('GN_ACTIVATION',
        'value = float(out0_type(value)); value = value / (1.f + expf(-value));' if act else '')
    wide_launch = f'''\n    if (width >= 16384 && !(width % 8) && !(reinterpret_cast<uintptr_t>(in0_p) % 16))\n        gn_row_stats<1024><<<rows,1024>>>(in0_p,out1_p,width,{eps:.9e}f);\n    else\n    ''' if wide_block else ''
    source = f'''
    const int channels = in0->shape[1], channels_per_group = channels / {groups};
    const int spatial = in0->shape[2] * in0->shape[3];
    const int rows = in0->shape[0] * {groups};
    const int tiles = (spatial + 1023) / 1024;
    const int width = channels_per_group * spatial;
    {wide_launch}gn_row_stats<256><<<rows,256>>>(in0_p,out1_p,width,{eps:.9e}f);
    gn_channel_tiles<<<in0->shape[0]*channels*tiles,128>>>(in0_p,in1_p,in2_p,out1_p,
        out0_p,spatial,channels,channels_per_group,tiles);
    CHECK(hipGetLastError() == hipSuccess);
    '''
    return header, source


def supports_dense(x, num_groups, weight=1, bias=0, eps=1e-5):
    if not (isinstance(x, jt.Var) and x.ndim == 4 and dtype_name(x.dtype) == 'float16'
            and all(isinstance(v, jt.Var) and v._storage_is_contiguous() for v in (x, weight, bias))
            and supports_group_norm(x, num_groups, weight, bias, eps)
            and 1.1754944e-38 <= eps <= 3.4028234e38 and x.numel() <= 2147483647):
        return False
    spatial = math.prod(x.shape[2:])
    rows = x.shape[0] * num_groups
    width = x.shape[1] // num_groups * spatial
    # Many independent, medium-width groups keep the statistics grid busy.
    # The low-row-count regime uses the segmented provider at higher priority.
    return rows > 128 and spatial >= 1024 and 4096 <= width <= 65536


def dense_group_norm(x, num_groups, weight=1, bias=0, eps=1e-5):
    if not supports_dense(x, num_groups, weight, bias, eps):
        return None
    rows = x.shape[0] * num_groups
    width = x.numel() // rows
    wide_block = False
    if width >= 16384 and width % 8 == 0:
        # The FP16 row exceeds gfx928's 16 KiB vector L1. Use 16 waves
        # to overlap global reads; each lane still gets at least two
        # 128-bit packs. Check the live pointer alignment at launch.
        from .triton_causal import _device_arch
        backend, device = jt.core.dispatch_context([x, weight, bias])
        wide_block = backend == 'rocm' and device >= 0 and _device_arch(device) == 'gfx928'

    def build(act):
        if act not in ('', 'silu'):
            return None
        header, source = _dense_source(num_groups, float(eps), act, wide_block)
        out, _ = jt.code([x.shape, (rows, 3)], [x.dtype, 'float32'], [x, weight, bias],
                         cuda_header=header, cuda_src=source, backend='rocm')
        return _stop_grad_outputs(out)

    y = build('')
    offer_activation(y, build)
    return y


# Segmented FP16 group normalization for wide rows with few independent groups.
_WIDE_TILE = 2048
_WIDE_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {
__device__ static float wide_gn_sum(float v,float* shared) {
    int lane=threadIdx.x%32,g=threadIdx.x/32;
    for (int s=16;s;s>>=1) v+=__shfl_down(v,s,32);
    if(!lane) shared[g]=v;
    __syncthreads();
    if(!g) {
        v=lane<8?shared[lane]:0.f;
        for (int s=16;s;s>>=1) v+=__shfl_down(v,s,32);
        if(!lane) shared[0]=v;
    }
    __syncthreads();float value=shared[0];__syncthreads();return value;
}
}
'''
_WIDE_SOURCE = r'''
__global__ static void segment_stats(const in0_type* x,float* out,int size,int segments) {
    const int seg=blockIdx.x, group=blockIdx.y;
    const int base=group*size+seg*2048, len=min(2048,size-seg*2048), tid=threadIdx.x;
    const float anchor=float(x[base]);
    __shared__ float scratch[8];
    float diff[8],sum=0.f;
    #pragma unroll
    for(int i=0;i<8;++i) {
        const int j=i*256+tid;
        diff[i]=j<len?(float(x[base+j])-anchor):0.f; sum+=diff[i];
    }
    const float center=wide_gn_sum(sum,scratch)/len;
    float m2=0.f;
    #pragma unroll
    for(int i=0;i<8;++i) {
        const float delta=diff[i]-center;
        if(i*256+tid<len) m2=fmaf(delta,delta,m2);
    }
    m2=wide_gn_sum(m2,scratch);
    if(!tid) {out[(group*segments+seg)*2]=anchor+center;out[(group*segments+seg)*2+1]=m2;}
}
__global__ static void final_stats(const float* partial,float* stats,int size,int segments,float eps) {
    const int group=blockIdx.x,tid=threadIdx.x,base=group*segments;
    __shared__ float scratch[8]; const float anchor=partial[base*2];
    float weighted=0.f;
    for(int i=tid;i<segments;i+=256) {
        const int len=min(2048,size-i*2048); weighted+=(partial[(base+i)*2]-anchor)*float(len);
    }
    float mean_delta=wide_gn_sum(weighted,scratch)/size;
    float sum=0.f;
    for(int i=tid;i<segments;i+=256) {
        const int len=min(2048,size-i*2048);
        const float d=(partial[(base+i)*2]-anchor)-mean_delta;
        sum+=fmaf(d*d,float(len),partial[(base+i)*2+1]);
    }
    const float v=wide_gn_sum(sum,scratch)/size;
    if(!tid){stats[group*3]=anchor;stats[group*3+1]=mean_delta;stats[group*3+2]=rsqrtf(v+eps);}
}
__global__ static void wide_gn_apply(const in0_type* x,const in1_type* w,const in2_type* b,
             const float* stats,out0_type* y,int size,int n,int spatial,int channels) {
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    const int row=t/size,c=t/spatial%%channels;
    float v=((float(x[t])-stats[row*3])-stats[row*3+1])*stats[row*3+2];
    v=v*float(w[c])+float(b[c]);
    %(act)s
    y[t]=out0_type(v);
}
int groups=%(groups)d,spatial=in0->shape[2]*in0->shape[3],channels=in0->shape[1];
int rows=in0->shape[0]*groups, width=(channels/groups)*spatial, segments=(width+2047)/2048;
segment_stats<<<dim3(segments,rows),256>>>(in0_p,out1_p,width,segments);
final_stats<<<rows,256>>>(out1_p,out2_p,width,segments,%(eps).9ef);
wide_gn_apply<<<(in0->num+255)/256,256>>>(in0_p,in1_p,in2_p,out2_p,out0_p,width,in0->num,spatial,channels);
CHECK(hipGetLastError()==hipSuccess);
'''


def supports_wide(x, num_groups, weight=1, bias=0, eps=1e-5):
    if not (isinstance(x, jt.Var) and x.ndim == 4 and dtype_name(x.dtype) == 'float16' and jt.flags.amp_reg == 0
            and isinstance(num_groups, int) and 0 < num_groups <= x.shape[1] and x.shape[1] % num_groups == 0
            and x._storage_is_contiguous() and x.numel() <= 2147483647
            and isinstance(weight, jt.Var) and isinstance(bias, jt.Var)
            and all(v.dtype == x.dtype and v._storage_is_contiguous() and tuple(v.shape) == (x.shape[1],) for v in (weight, bias))
            and not _output_requires_grad(x, weight, bias) and type(eps) in (float, int)
            and math.isfinite(eps) and 1.1754944e-38 <= eps <= 3.4028234e38):
        return False
    rows = x.shape[0] * num_groups
    if not 0 < rows <= 128:
        return False
    width = x.numel() // rows
    # Splitting the row pays sooner when the number of rows cannot fill the
    # device. Avoid launch/scratch overhead for small groups or enough rows
    # to distribute the ordinary one-block kernel across the compute units.
    return (8192 if rows <= 64 else 32768) <= width <= 4194304


def wide_group_norm(x, num_groups, weight=1, bias=0, eps=1e-5):
    if not supports_wide(x, num_groups, weight, bias, eps):
        return None
    rows = x.shape[0] * num_groups
    segments = (x.numel() // rows + _WIDE_TILE - 1) // _WIDE_TILE

    def build(act):
        if act not in ('', 'silu'):
            return None
        code = _WIDE_SOURCE % dict(
            groups=num_groups, eps=float(eps),
            act='v=float(out0_type(v));v=v/(1.f+expf(-v));' if act else '')
        out, _, _ = jt.code(
            [x.shape, (rows, segments, 2), (rows, 3)],
            [x.dtype, 'float32', 'float32'],
            [x, weight, bias],
            cuda_header=_WIDE_HEADER, cuda_src=code, backend='rocm')
        return _stop_grad_outputs(out)

    y = build('')
    offer_activation(y, build)
    return y
