"""HIP GroupNorm inference and channel-tiled training kernels."""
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

// Keep a whole aligned group in registers through statistics and affine
// application. Re-read only on the cancellation-sensitive branch; this keeps
// the live register set small enough even with a 1024-thread block.
template<int Threads, int Packs>
__global__ __launch_bounds__(Threads) static void gn_cached_row(
        const in0_type* input, const in1_type* weight, const in2_type* bias,
        out0_type* output, int spatial, int cpg, int channels, float eps) {
    constexpr int width = Threads * Packs * 8;
    const auto* x = reinterpret_cast<const GroupHalfPack*>(input) + int64_t(blockIdx.x) * width / 8;
    auto* y = reinterpret_cast<GroupHalfPack*>(output) + int64_t(blockIdx.x) * width / 8;
    GroupHalfPack packs[Packs];
    float2 moments[4] = {};
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        packs[i] = x[threadIdx.x + i * Threads];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto v = __half22float2(packs[i].values[j]);
            moments[j].x += v.x + v.y;
            moments[j].y = fmaf(v.y, v.y, fmaf(v.x, v.x, moments[j].y));
        }
    }
    __shared__ float2 scratch[Threads / 32];
    float2 total = gn_reduce<Threads>({(moments[0].x + moments[1].x) + (moments[2].x + moments[3].x),
                                    (moments[0].y + moments[1].y) + (moments[2].y + moments[3].y)}, scratch);
    float center = total.x / width, average_square = total.y / width;
    float variance = fmaf(-center, center, average_square), anchor = 0.f;
    if (isfinite(average_square) && variance <= .03125f * average_square) {
        anchor = __half2float(reinterpret_cast<const __half*>(x)[0]);
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < Packs; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto v = __half22float2(x[threadIdx.x + i * Threads].values[j]);
                sum += (v.x - anchor) + (v.y - anchor);
            }
        }
        center = gn_reduce<Threads>({sum, 0.f}, scratch).x / width;
        float squares = 0.f;
        #pragma unroll
        for (int i = 0; i < Packs; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto v = __half22float2(x[threadIdx.x + i * Threads].values[j]);
                float a = (v.x - anchor) - center, b = (v.y - anchor) - center;
                squares = fmaf(b, b, fmaf(a, a, squares));
            }
        }
        variance = gn_reduce<Threads>({squares, 0.f}, scratch).x / width;
    }
    const float inv = rsqrtf(variance + eps);
    const int group_channel = (blockIdx.x * cpg) % channels;
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        int index = threadIdx.x + i * Threads;
        const int c = group_channel + index / (spatial / 8);
        float scale = float(weight[c]), shift = float(bias[c]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto v = __half22float2(packs[i].values[j]);
            packs[i].values[j] = __floats2half2_rn(
                gn_apply_value(v.x, anchor, center, inv, scale, shift),
                gn_apply_value(v.y, anchor, center, inv, scale, shift));
        }
        y[index] = packs[i];
    }
    return;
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
def _dense_source(groups, eps, act, wide_block, cached_packs=0):
    header = _DENSE_HEADER.replace('GN_ACTIVATION',
        'value = float(out0_type(value)); value = value / (1.f + expf(-value));' if act else '')
    wide_launch = f'''\n    if (width >= 16384 && !(width % 8) && !(reinterpret_cast<uintptr_t>(in0_p) % 16))\n        gn_row_stats<1024><<<rows,1024>>>(in0_p,out1_p,width,{eps:.9e}f);\n    else\n    ''' if wide_block else ''
    cached_launch = f'''
    if (width == 1024 * {cached_packs} * 8 && spatial % 8 == 0 &&
        ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(out0_p)) & 15) == 0) {{
        gn_cached_row<1024,{cached_packs}><<<rows,1024>>>(in0_p,in1_p,in2_p,out0_p,
            spatial,channels_per_group,channels,{eps:.9e}f);
    }} else
    ''' if cached_packs else ''
    source = f'''
    const int channels = in0->shape[1], channels_per_group = channels / {groups};
    const int spatial = in0->shape[2] * in0->shape[3];
    const int rows = in0->shape[0] * {groups};
    const int tiles = (spatial + 1023) / 1024;
    const int width = channels_per_group * spatial;
    {cached_launch}{{
        {wide_launch}gn_row_stats<256><<<rows,256>>>(in0_p,out1_p,width,{eps:.9e}f);
        gn_channel_tiles<<<in0->shape[0]*channels*tiles,128>>>(in0_p,in1_p,in2_p,out1_p,
            out0_p,spatial,channels,channels_per_group,tiles);
    }}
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
        # Fully occupied packs avoid per-element tails and keep the largest
        # rows within the register budget. Preserve the split provider for
        # other widths, unaligned planes, and devices.
        cached_packs = width // 8192 if (wide_block and not act and width % 8192 == 0
                                         and 2 <= width // 8192 <= 4
                                         and math.prod(x.shape[2:]) % 8 == 0) else 0
        header, source = _dense_source(num_groups, float(eps), act, wide_block, cached_packs)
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


# Training uses channel-aligned spatial tiles so both group and affine
# reductions can reuse the same partials without atomics or full-size scratch.
_TRAIN_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {
constexpr int tile = 1024;
constexpr int threads = 128;
template<class T, int N> struct alignas(N == 1 ? alignof(T) : 16) GroupTrainPack { T values[N]; };
__device__ static float2 group_pair_sum(float2 v, float2* scratch) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    for (int d = warpSize / 2; d; d /= 2) {
        v.x += __shfl_down(v.x, d, warpSize);
        v.y += __shfl_down(v.y, d, warpSize);
    }
    if (!lane) scratch[wave] = v;
    __syncthreads();
    v = {0.f, 0.f};
    for (int i = 0; i < threads / warpSize; ++i) {
        v.x += scratch[i].x; v.y += scratch[i].y;
    }
    __syncthreads();  // All waves have consumed the LDS partials.
    return v;
}
}
'''

_TRAIN_FORWARD = r'''
// With enough independent groups, reduce a short row and write it in one
// block. The segmented path remains preferable when rows cannot fill the CUs.
template<int Pack>
__global__ __launch_bounds__(threads) static void gn_train_row(const in0_type* x,
        const in1_type* w, const in2_type* b, float* stats, out0_type* y,
        int spatial, int channels, int cpg, float eps) {
    const int row = blockIdx.x, width = cpg * spatial, base = row * width;
    const float anchor = float(x[base]);
    using P = GroupTrainPack<in0_type, Pack>;
    using Q = GroupTrainPack<out0_type, Pack>;
    float2 v = {0.f, 0.f};
    for (int i = threadIdx.x * Pack; i < width; i += threads * Pack) {
        P p = *reinterpret_cast<const P*>(x + base + i);
        #pragma unroll
        for (int k = 0; k < Pack; ++k) {
            float d = float(p.values[k]) - anchor;
            v.x += d; v.y = fmaf(d, d, v.y);
        }
    }
    __shared__ float2 scratch[8];
    v = group_pair_sum(v, scratch);
    float center = v.x / width;
    float variance = fmaf(-center, center, v.y / width);
    if (variance <= .03125f * (v.y / width)) {
        float sum = 0.f;
        for (int i = threadIdx.x * Pack; i < width; i += threads * Pack) {
            P p = *reinterpret_cast<const P*>(x + base + i);
            #pragma unroll
            for (int k = 0; k < Pack; ++k) {
                float d = (float(p.values[k]) - anchor) - center;
                sum = fmaf(d, d, sum);
            }
        }
        variance = group_pair_sum({sum, 0.f}, scratch).x / width;
    }
    float inv = rsqrtf(variance + eps);
    if (!threadIdx.x) {
        stats[2 * row] = center; stats[2 * row + 1] = inv;
    }
    for (int i = threadIdx.x * Pack; i < width; i += threads * Pack) {
        int channel = (row * cpg + i / spatial) % channels;
        float scale = float(w[channel]), shift = float(b[channel]);
        P p = *reinterpret_cast<const P*>(x + base + i);
        Q q;
        #pragma unroll
        for (int k = 0; k < Pack; ++k)
            q.values[k] = out0_type(((float(p.values[k]) - anchor) - center) * inv * scale + shift);
        *reinterpret_cast<Q*>(y + base + i) = q;
    }
    return;
}
template<int Pack>
__global__ __launch_bounds__(threads) static void gn_train_partial(const in0_type* x,
        float* partial, int spatial, int tiles, int cpg) {
    const int plane = blockIdx.x / tiles, t = blockIdx.x % tiles;
    const int begin = t * tile, end = min(begin + tile, spatial);
    const float anchor = float(x[(plane / cpg) * cpg * spatial]);
    float2 v = {0.f, 0.f};
    using P = GroupTrainPack<in0_type, Pack>;
    for (int i = begin + threadIdx.x * Pack; i < end; i += threads * Pack) {
        const P p = *reinterpret_cast<const P*>(x + plane * spatial + i);
        #pragma unroll
        for (int k = 0; k < Pack; ++k) {
            float d = float(p.values[k]) - anchor;
            v.x += d; v.y = fmaf(d, d, v.y);
        }
    }
    __shared__ float2 scratch[8];
    v = group_pair_sum(v, scratch);
    if (!threadIdx.x) {
        partial[2 * blockIdx.x] = v.x;
        partial[2 * blockIdx.x + 1] = v.y;
    }
    return;
}
__global__ __launch_bounds__(threads) static void gn_train_stats(const in0_type* x,
        const float* partial, float* stats, int width, int parts, float eps) {
    float2 v = {0.f, 0.f};
    for (int i = threadIdx.x; i < parts; i += threads) {
        v.x += partial[2 * (blockIdx.x * parts + i)];
        v.y += partial[2 * (blockIdx.x * parts + i) + 1];
    }
    __shared__ float2 scratch[8];
    v = group_pair_sum(v, scratch);
    float center = v.x / width;
    float variance = fmaf(-center, center, v.y / width);
    if (variance <= .03125f * (v.y / width)) {
        // Recover accurately when the first sample is an outlier relative
        // to the variance. All waves enter the same block-wide reduction.
        float anchor = float(x[blockIdx.x * width]);
        float sum = 0.f;
        for (int i = threadIdx.x; i < width; i += threads) {
            float d = (float(x[blockIdx.x * width + i]) - anchor) - center;
            sum = fmaf(d, d, sum);
        }
        variance = group_pair_sum({sum, 0.f}, scratch).x / width;
    }
    if (!threadIdx.x) {
        stats[2 * blockIdx.x] = center;
        stats[2 * blockIdx.x + 1] = rsqrtf(variance + eps);
    }
    return;
}
template<int Pack>
__global__ __launch_bounds__(threads) static void gn_train_apply(const in0_type* x,
        const in1_type* w, const in2_type* b, const float* stats,
        out0_type* y, int spatial, int tiles, int channels, int cpg) {
    int plane = blockIdx.x / tiles, t = blockIdx.x % tiles, row = plane / cpg;
    float anchor = float(x[row * cpg * spatial]);
    float center = stats[2 * row], inv = stats[2 * row + 1];
    float scale = float(w[plane % channels]), shift = float(b[plane % channels]);
    using P = GroupTrainPack<in0_type, Pack>;
    using Q = GroupTrainPack<out0_type, Pack>;
    for (int i = t * tile + threadIdx.x * Pack; i < min((t + 1) * tile, spatial); i += threads * Pack) {
        int j = plane * spatial + i;
        P p = *reinterpret_cast<const P*>(x + j);
        Q q;
        #pragma unroll
        for (int k = 0; k < Pack; ++k)
            q.values[k] = out0_type(((float(p.values[k]) - anchor) - center) * inv * scale + shift);
        *reinterpret_cast<Q*>(y + j) = q;
    }
    return;
}
'''
_TRAIN_FORWARD_LAUNCH = r'''
int spatial = in0->num / (in0->shape[0] * in0->shape[1]);
int channels = in0->shape[1], cpg = channels / int(data["groups"]);
int tiles = (spatial + tile - 1) / tile, planes = in0->num / spatial;
constexpr int pack = 16 / sizeof(in0_type);
bool aligned = spatial % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) |
    reinterpret_cast<uintptr_t>(out0_p)) & 15) == 0;
if (tiles == 1 && spatial * cpg <= 4096 && planes / cpg >= 128) {
    if (aligned) gn_train_row<pack><<<planes / cpg, threads>>>(in0_p, in1_p, in2_p, out2_p,
        out0_p, spatial, channels, cpg, float(data["eps"]));
    else gn_train_row<1><<<planes / cpg, threads>>>(in0_p, in1_p, in2_p, out2_p,
        out0_p, spatial, channels, cpg, float(data["eps"]));
} else {
if (aligned) gn_train_partial<pack><<<planes * tiles, threads>>>(in0_p, out1_p, spatial, tiles, cpg);
else gn_train_partial<1><<<planes * tiles, threads>>>(in0_p, out1_p, spatial, tiles, cpg);
gn_train_stats<<<planes / cpg, threads>>>(in0_p, out1_p, out2_p, spatial * cpg,
    tiles * cpg, float(data["eps"]));
if (aligned) gn_train_apply<pack><<<planes * tiles, threads>>>(in0_p, in1_p, in2_p, out2_p, out0_p,
    spatial, tiles, channels, cpg);
else gn_train_apply<1><<<planes * tiles, threads>>>(in0_p, in1_p, in2_p, out2_p, out0_p,
    spatial, tiles, channels, cpg);
}
CHECK(hipGetLastError() == hipSuccess);
'''

_TRAIN_BACKWARD = r'''
// One wave owns each channel in turn. Reuse its unweighted sums for the
// affine VJP, and reduce the weighted sums in LDS before writing dx.
// Only valid for one spatial tile per plane.
template<int Pack>
__global__ __launch_bounds__(threads) static void gn_grad_row(const in0_type* x,
        const in1_type* dy, const in2_type* w, const float* stats, float* partial,
        out0_type* dx, int spatial, int channels, int cpg) {
    const int row = blockIdx.x, width = spatial * cpg, base = row * width;
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int waves = threads / warpSize;
    float anchor = float(x[base]), center = stats[2 * row], inv = stats[2 * row + 1];
    using P = GroupTrainPack<in0_type, Pack>;
    using D = GroupTrainPack<in1_type, Pack>;
    using Q = GroupTrainPack<out0_type, Pack>;
    float2 total = {0.f, 0.f};
    for (int c = wave; c < cpg; c += waves) {
        float2 v = {0.f, 0.f};
        int start = base + c * spatial;
        for (int i = lane * Pack; i < spatial; i += warpSize * Pack) {
            P p = *reinterpret_cast<const P*>(x + start + i);
            D d = *reinterpret_cast<const D*>(dy + start + i);
            #pragma unroll
            for (int k = 0; k < Pack; ++k) {
                float h = ((float(p.values[k]) - anchor) - center) * inv;
                float g = float(d.values[k]);
                v.x += g; v.y = fmaf(g, h, v.y);
            }
        }
        for (int d = warpSize / 2; d; d >>= 1) {
            v.x += __shfl_down(v.x, d, warpSize);
            v.y += __shfl_down(v.y, d, warpSize);
        }
        if (!lane) {
            int plane = row * cpg + c;
            partial[2 * plane] = v.x; partial[2 * plane + 1] = v.y;
            float scale = float(w[plane % channels]);
            total.x = fmaf(scale, v.x, total.x);
            total.y = fmaf(scale, v.y, total.y);
        }
    }
    __shared__ float2 scratch[8];
    if (!lane) scratch[wave] = total;
    __syncthreads();
    total = {0.f, 0.f};
    for (int i = 0; i < waves; ++i) {
        total.x += scratch[i].x; total.y += scratch[i].y;
    }
    float a = total.x / width, b = total.y / width;
    for (int i = threadIdx.x * Pack; i < width; i += threads * Pack) {
        int channel = (row * cpg + i / spatial) % channels;
        float scale = float(w[channel]);
        P p = *reinterpret_cast<const P*>(x + base + i);
        D d = *reinterpret_cast<const D*>(dy + base + i);
        Q q;
        #pragma unroll
        for (int k = 0; k < Pack; ++k) {
            float h = ((float(p.values[k]) - anchor) - center) * inv;
            q.values[k] = out0_type(inv * (float(d.values[k]) * scale - a - h * b));
        }
        *reinterpret_cast<Q*>(dx + base + i) = q;
    }
    return;
}
template<int Pack>
__global__ __launch_bounds__(threads) static void gn_grad_partial(const in0_type* x,
        const in1_type* dy, const float* stats, float* partial,
        int spatial, int tiles, int cpg) {
    int plane = blockIdx.x / tiles, t = blockIdx.x % tiles, row = plane / cpg;
    float anchor = float(x[row * cpg * spatial]);
    float center = stats[2 * row], inv = stats[2 * row + 1];
    float2 v = {0.f, 0.f};
    using P = GroupTrainPack<in0_type, Pack>;
    using D = GroupTrainPack<in1_type, Pack>;
    for (int i = t * tile + threadIdx.x * Pack; i < min((t + 1) * tile, spatial); i += threads * Pack) {
        int j = plane * spatial + i;
        const P p = *reinterpret_cast<const P*>(x + j);
        const D d = *reinterpret_cast<const D*>(dy + j);
        #pragma unroll
        for (int k = 0; k < Pack; ++k) {
            float h = ((float(p.values[k]) - anchor) - center) * inv;
            float g = float(d.values[k]);
            v.x += g; v.y = fmaf(g, h, v.y);
        }
    }
    __shared__ float2 scratch[8];
    v = group_pair_sum(v, scratch);
    if (!threadIdx.x) {
        partial[2 * blockIdx.x] = v.x;
        partial[2 * blockIdx.x + 1] = v.y;
    }
    return;
}
__global__ __launch_bounds__(threads) static void gn_grad_group(const float* partial,
        const in2_type* w, float* sums, int spatial, int tiles, int channels, int cpg) {
    int row = blockIdx.x, parts = cpg * tiles;
    float2 v = {0.f, 0.f};
    for (int i = threadIdx.x; i < parts; i += threads) {
        float scale = float(w[(row * cpg + i / tiles) % channels]);
        int j = 2 * (row * parts + i);
        v.x = fmaf(scale, partial[j], v.x);
        v.y = fmaf(scale, partial[j+1], v.y);
    }
    __shared__ float2 scratch[8];
    v = group_pair_sum(v, scratch);
    if (!threadIdx.x) {
        sums[2 * row] = v.x / (spatial * cpg);
        sums[2 * row + 1] = v.y / (spatial * cpg);
    }
    return;
}
__global__ __launch_bounds__(threads) static void gn_grad_affine(const float* partial,
        out1_type* dw, out2_type* db, int tiles, int channels, int batch) {
    int c = blockIdx.x;
    float2 v = {0.f, 0.f};
    for (int i = threadIdx.x; i < batch * tiles; i += threads) {
        int j = 2 * ((i / tiles * channels + c) * tiles + i % tiles);
        v.x += partial[j]; v.y += partial[j+1];
    }
    __shared__ float2 scratch[8];
    v = group_pair_sum(v, scratch);
    if (!threadIdx.x) { db[c] = out2_type(v.x); dw[c] = out1_type(v.y); }
    return;
}
template<int Pack>
__global__ __launch_bounds__(threads) static void gn_grad_apply(const in0_type* x,
        const in1_type* dy, const in2_type* w, const float* stats, const float* sums,
        out0_type* dx, int spatial, int tiles, int channels, int cpg) {
    int plane = blockIdx.x / tiles, t = blockIdx.x % tiles, row = plane / cpg;
    float anchor = float(x[row * cpg * spatial]);
    float center = stats[2 * row], inv = stats[2 * row + 1];
    float scale = float(w[plane % channels]);
    float a = sums[2 * row], b = sums[2 * row + 1];
    using P = GroupTrainPack<in0_type, Pack>;
    using D = GroupTrainPack<in1_type, Pack>;
    using Q = GroupTrainPack<out0_type, Pack>;
    for (int i = t * tile + threadIdx.x * Pack; i < min((t + 1) * tile, spatial); i += threads * Pack) {
        int j = plane * spatial + i;
        const P p = *reinterpret_cast<const P*>(x + j);
        const D d = *reinterpret_cast<const D*>(dy + j);
        Q q;
        #pragma unroll
        for (int k = 0; k < Pack; ++k) {
            float h = ((float(p.values[k]) - anchor) - center) * inv;
            q.values[k] = out0_type(inv * (float(d.values[k]) * scale - a - h * b));
        }
        *reinterpret_cast<Q*>(dx + j) = q;
    }
    return;
}
'''
_TRAIN_BACKWARD_LAUNCH = r'''
int spatial = in0->num / (in0->shape[0] * in0->shape[1]);
int channels = in0->shape[1], cpg = channels / int(data["groups"]);
int tiles = (spatial + tile - 1) / tile, planes = in0->num / spatial;
constexpr int pack = sizeof(in0_type) == sizeof(in1_type) ? 16 / sizeof(in0_type) : 1;
bool aligned = spatial % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) |
    reinterpret_cast<uintptr_t>(in1_p) | reinterpret_cast<uintptr_t>(out0_p)) & 15) == 0;
if (tiles == 1 && spatial * cpg <= 4096 && planes / cpg >= 128 && cpg >= 2 && cpg <= 16) {
    if (aligned && spatial >= 64 * pack) gn_grad_row<pack><<<planes / cpg, threads>>>(
        in0_p, in1_p, in2_p, in3_p, out3_p, out0_p, spatial, channels, cpg);
    else gn_grad_row<1><<<planes / cpg, threads>>>(
        in0_p, in1_p, in2_p, in3_p, out3_p, out0_p, spatial, channels, cpg);
    gn_grad_affine<<<channels, threads>>>(out3_p, out1_p, out2_p, tiles, channels, in0->shape[0]);
} else {
if (aligned) gn_grad_partial<pack><<<planes * tiles, threads>>>(in0_p, in1_p, in3_p, out3_p, spatial, tiles, cpg);
else gn_grad_partial<1><<<planes * tiles, threads>>>(in0_p, in1_p, in3_p, out3_p, spatial, tiles, cpg);
gn_grad_group<<<planes / cpg, threads>>>(out3_p, in2_p, out4_p, spatial, tiles, channels, cpg);
gn_grad_affine<<<channels, threads>>>(out3_p, out1_p, out2_p, tiles, channels, in0->shape[0]);
if (aligned) gn_grad_apply<pack><<<planes * tiles, threads>>>(in0_p, in1_p, in2_p, in3_p, out4_p, out0_p,
    spatial, tiles, channels, cpg);
else gn_grad_apply<1><<<planes * tiles, threads>>>(in0_p, in1_p, in2_p, in3_p, out4_p, out0_p,
    spatial, tiles, channels, cpg);
}
CHECK(hipGetLastError() == hipSuccess);
'''


_TRAIN_FORWARD_HEADER = _TRAIN_HEADER + '\nnamespace jittor {\n' + _TRAIN_FORWARD + '\n}'
_TRAIN_BACKWARD_HEADER = _TRAIN_HEADER + '\nnamespace jittor {\n' + _TRAIN_BACKWARD + '\n}'


def supports_training(x, groups, weight, bias, eps):
    return (isinstance(x, jt.Var) and x.ndim >= 2 and not jt.flags.amp_reg
            and dtype_name(x.dtype) in ('float32', 'float16', 'bfloat16')
            and type(groups) is int and 0 < groups <= x.shape[1] and x.shape[1] % groups == 0
            and 0 < x.numel() <= 2**30 and math.prod(x.shape[2:]) >= 32
            and all(isinstance(v, jt.Var) and v.dtype == x.dtype and tuple(v.shape) == (x.shape[1],)
                    for v in (weight, bias))
            and _output_requires_grad(x, weight, bias)
            and type(eps) in (float, int) and 2.0**-126 <= eps < 3.402823466e38)


def _training_shapes(x, groups):
    spatial = math.prod(x.shape[2:])
    return (x.shape[0] * x.shape[1] * ((spatial + 1023) // 1024), 2), (x.shape[0] * groups, 2)


class _GroupBackward(jt.Function):
    def __init__(self, groups, eps):
        self.groups, self.eps = groups, eps

    def execute(self, x, dy, weight, stats):
        self.saved = x, dy, weight
        partial, rows = _training_shapes(x, self.groups)
        outputs = jt.code([x.shape, weight.shape, weight.shape, partial, rows],
                          [x.dtype, weight.dtype, weight.dtype, 'float32', 'float32'],
                          [x, dy, weight, stats], cuda_header=_TRAIN_BACKWARD_HEADER,
                          cuda_src=_TRAIN_BACKWARD_LAUNCH, data={'groups': self.groups}, backend='rocm')
        return outputs[:3]

    def grad(self, u, a, b):
        # Differentiate the VJP for higher-order autograd; the saved statistics
        # are detached and must not be used to differentiate the normalization.
        x, dy, w = self.saved
        shape = (x.shape[0], self.groups, -1)
        affine = (1, x.shape[1]) + (1,) * (x.ndim - 2)
        axes = (0,) + tuple(range(2, x.ndim))
        with jt.enable_grad(), jt.flag_scope(amp_reg=0):
            z = x.float32().reshape(shape)
            d = dy.float32()
            c = z - z.mean(-1, keepdims=True)
            r = (c.sqr().mean(-1, keepdims=True) + self.eps).rsqrt()
            h = c * r
            def avg(v):
                return v.mean(-1, keepdims=True)
            def project(v):
                return r * (v - avg(v) - h * avg(v * h))
            g = (d * w.float32().reshape(affine)).reshape(shape)
            gx = gd = gw = None
            if u is not None:
                u = u.float32().reshape(shape)
                gh, uh = avg(g * h), avg(u * h)
                gx = project(-r * (u * gh + g * uh)) - r.sqr() * h * avg(u * (g - avg(g) - h * gh))
                t = project(u).reshape(x.shape)
                gd = t * w.float32().reshape(affine)
                gw = (t * d).sum(axes).cast(w.dtype)
            if a is not None:
                term = project((d * a.float32().reshape(affine)).reshape(shape))
                gx = term if gx is None else gx + term
                term = h.reshape(x.shape) * a.float32().reshape(affine)
                gd = term if gd is None else gd + term
            if b is not None:
                term = b.float32().reshape(affine).broadcast(x.shape)
                gd = term if gd is None else gd + term
        return (gx.reshape(x.shape).cast(x.dtype) if gx is not None else None,
                gd.cast(dy.dtype) if gd is not None else None, gw, None)


class _GroupTraining(jt.Function):
    def __init__(self, groups, eps):
        self.groups, self.eps = groups, eps

    def execute(self, x, weight, bias):
        self.saved = x, weight
        partial, rows = _training_shapes(x, self.groups)
        y, _, stats = jt.code([x.shape, partial, rows], [x.dtype, 'float32', 'float32'],
                              [x, weight, bias], cuda_header=_TRAIN_FORWARD_HEADER,
                              cuda_src=_TRAIN_FORWARD_LAUNCH,
                              data={'groups': self.groups, 'eps': self.eps}, backend='rocm')
        self.stats = stats.stop_grad()
        return y

    def grad(self, dy):
        x, weight = self.saved
        return _GroupBackward(self.groups, self.eps)(x, dy.contiguous(), weight, self.stats)


def training_group_norm(x, groups, weight, bias, eps):
    if not supports_training(x, groups, weight, bias, eps):
        return None
    return _GroupTraining(groups, float(eps))(x.contiguous(), weight.contiguous(), bias.contiguous())
