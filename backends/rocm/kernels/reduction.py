"""Hierarchical contiguous FP32 sum and mean on HIP.

A full scalar reduction uses bounded block partials. For contiguous reduction
axes the logical tensor is [outer, reduced, inner]. Last-axis rows use
independent subgroups or bounded block partials for a few wide rows;
interior axes read coalesced column tiles and reduce
bounded chunks in a second pass. No global atomic reductions or transposes.
"""
from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_HEADER = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
namespace jittor {
__device__ static float hip_reduce_group(float value, unsigned width) {
    for (unsigned delta=width/2; delta; delta>>=1)
        value += __shfl_down(value,delta,width);
    return value;
}
__device__ static float hip_reduce_block(float value) {
    const unsigned lane=threadIdx.x%32, group=threadIdx.x/32;
    __shared__ float sums[8];
    value=hip_reduce_group(value,32);
    if (lane==0) sums[group]=value;
    __syncthreads();
    return group==0 ? hip_reduce_group(lane<8?sums[lane]:0.f,32) : 0.f;
}
}
'''


@lru_cache(maxsize=16)
def _full_source(mean):
    return r'''
__global__ __launch_bounds__(256) static void hip_reduce_full_partial(const float* x,float* y,unsigned n,float scale) {
    constexpr unsigned tile=1024;
    float a=0.f,b=0.f,c=0.f,d=0.f;
    const unsigned tid=threadIdx.x;
    for (unsigned base=blockIdx.x*tile;base<n;base+=gridDim.x*tile) {
        if (base+tid<n) a+=x[base+tid]*scale;
        if (base+tid+256<n) b+=x[base+tid+256]*scale;
        if (base+tid+512<n) c+=x[base+tid+512]*scale;
        if (base+tid+768<n) d+=x[base+tid+768]*scale;
    }
    float v=hip_reduce_block((a+b)+(c+d));
    if (tid==0) y[blockIdx.x]=v;
    return;
}
__global__ __launch_bounds__(256) static void hip_reduce_full_finish(const float* x,float* y,unsigned blocks) {
    float v=0.f;
    for (unsigned i=threadIdx.x;i<blocks;i+=256) v+=x[i];
    v=hip_reduce_block(v);
    if (threadIdx.x==0) y[0]=v;
    return;
}
const unsigned n=in0->num, blocks=(n+1023)/1024<2048u?(n+1023)/1024:2048u;
const float scale=%(scale)s;
if (blocks==1) {
    hip_reduce_full_partial<<<1,256>>>(in0_p,out0_p,n,scale);
} else {
    hip_reduce_full_partial<<<blocks,256>>>(in0_p,out1_p,n,scale);
    hip_reduce_full_finish<<<1,256>>>(out1_p,out0_p,blocks);
}
CHECK(hipGetLastError()==hipSuccess);
return;
''' % dict(scale='float(1.0/n)' if mean else '1.f')


@lru_cache(maxsize=32)
def _row_source(rank,start,stop,mean,group):
    return r'''
__global__ static void hip_reduce_rows(const float* x,float* y,unsigned rows,unsigned width,float scale) {
    // On wave32 devices use a safe smaller subgroup for a requested wave64.
    const unsigned group=warpSize<%(group)d?warpSize:%(group)d;
    const unsigned lane=threadIdx.x%%group;
    const unsigned row=blockIdx.x*(256/group)+threadIdx.x/group;
    float total=0.f;
    if (row<rows) {
        const float* src=x+uint64_t(row)*width;
        for (unsigned i=lane;i<width;i+=group) total+=src[i]*scale;
    }
    total=hip_reduce_group(total,group);
    if (lane==0&&row<rows) y[row]=total;
}
unsigned width=1;
for(int i=%(start)d;i<%(stop)d;++i)width*=in0->shape[i];
const unsigned rows=in0->num/width;
// Extra blocks are harmless if a requested wave64 is run on wave32.
hip_reduce_rows<<<(rows+256/%(group)d-1)/(256/%(group)d),256>>>(
    in0_p,out0_p,rows,width,%(scale)s);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(start=start,stop=stop,group=group,scale='float(1.0/width)' if mean else '1.f')


_WIDE_TILE = 1024
_WIDE_BLOCK_BUDGET = 2048


def _wide_row_splits(rows, width):
    if rows > 64 or width < 16384 or (rows == 1 and width >= (1 << 23)):
        return 1
    return min((width + _WIDE_TILE - 1) // _WIDE_TILE, _WIDE_BLOCK_BUDGET // rows)


@lru_cache(maxsize=4)
def _wide_row_source(mean):
    return r'''
__global__ __launch_bounds__(256) static void hip_reduce_wide_partials(
        const float* x, float* partial, unsigned width, float scale) {
    constexpr unsigned tile = %(tile)d, pack = 4;
    const unsigned tid = threadIdx.x;
    const float* src = x + uint64_t(blockIdx.y) * width;
    const unsigned head = ((16 - (reinterpret_cast<uintptr_t>(src) & 15)) & 15) / sizeof(float);
    const unsigned packed_end = width - (width-head) %% pack;
    float a=0.f,b=0.f,c=0.f,d=0.f;
    for (unsigned base=head+blockIdx.x*tile; base<packed_end; base+=gridDim.x*tile) {
        const unsigned i = base+tid*pack;
        if (i<packed_end) {
            float lanes[pack];
            __builtin_memcpy(lanes, __builtin_assume_aligned(src+i,16), 16);
            a+=lanes[0]*scale; b+=lanes[1]*scale; c+=lanes[2]*scale; d+=lanes[3]*scale;
        }
    }
    if (blockIdx.x==0) {
        if (tid<head) a+=src[tid]*scale;
        if (tid<width-packed_end) b+=src[packed_end+tid]*scale;
    }
    const float sum=hip_reduce_block((a+b)+(c+d));
    if (tid==0) partial[blockIdx.y*gridDim.x+blockIdx.x]=sum;
    return;
}
__global__ __launch_bounds__(256) static void hip_reduce_wide_finish(
        const float* partial, float* y, unsigned splits) {
    const float* src=partial+blockIdx.x*splits;
    float sum=0.f;
    for (unsigned i=threadIdx.x; i<splits; i+=256) sum+=src[i];
    sum=hip_reduce_block(sum);
    if (threadIdx.x==0) y[blockIdx.x]=sum;
    return;
}
const unsigned rows=out1->shape[0], splits=out1->shape[1];
const unsigned width=in0->num/rows;
hip_reduce_wide_partials<<<dim3(splits, rows),256>>>(in0_p,out1_p,width,%(scale)s);
CHECK(hipGetLastError()==hipSuccess);
hip_reduce_wide_finish<<<rows,256>>>(out1_p,out0_p,splits);
CHECK(hipGetLastError()==hipSuccess);
return;
''' % dict(tile=_WIDE_TILE, scale='float(1.0/width)' if mean else '1.f')


@lru_cache(maxsize=32)
def _middle_source(rank,start,stop,mean):
    return r'''
__global__ static void hip_reduce_middle(const float* x,float* y,unsigned red,unsigned inner,unsigned outputs,unsigned splits,float scale) {
    constexpr unsigned cols=64, tile=64, groups=256/cols;
    unsigned linear=blockIdx.x, split=linear%%splits;
    linear/=splits;
    const unsigned col_blocks=(inner+cols-1)/cols;
    const unsigned col=(linear%%col_blocks)*cols+threadIdx.x%%cols;
    const unsigned outer=linear/col_blocks, group=threadIdx.x/cols;
    const unsigned begin=split*tile,end=(begin+tile<red?begin+tile:red);
    float value=0.f;
    if(col<inner) {
        for(unsigned i=begin+group;i<end;i+=groups)
            value+=x[(uint64_t(outer)*red+i)*inner+col]*scale;
    }
    __shared__ float tmp[256];
    tmp[threadIdx.x]=value;
    __syncthreads();
    if(group==0&&col<inner) {
        value=(value+tmp[threadIdx.x+cols])+(tmp[threadIdx.x+cols*2]+tmp[threadIdx.x+cols*3]);
        y[uint64_t(split)*outputs+outer*inner+col]=value;
    }
}
__global__ static void hip_reduce_middle_finish(const float* x,float* y,unsigned outputs,unsigned splits) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i<outputs) {
        float v=0.f;
        for(unsigned s=0;s<splits;++s)v+=x[uint64_t(s)*outputs+i];
        y[i]=v;
    }
}
unsigned outer=1,red=1,inner=1;
for(int i=0;i<%(start)d;++i)outer*=in0->shape[i];
for(int i=%(start)d;i<%(stop)d;++i)red*=in0->shape[i];
for(int i=%(stop)d;i<%(rank)d;++i)inner*=in0->shape[i];
const unsigned splits=(red+63)/64, outputs=outer*inner;
const float scale=%(scale)s;
hip_reduce_middle<<<outer*((inner+63)/64)*splits,256>>>(
    in0_p,splits==1?out0_p:out1_p,red,inner,outputs,splits,scale);
if(splits>1) hip_reduce_middle_finish<<<(outputs+255)/256,256>>>(out1_p,out0_p,outputs,splits);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(rank=rank,start=start,stop=stop,scale='float(1.0/red)' if mean else '1.f')


def _geometry(x, axes, mean, keepdim):
    if not isinstance(x, jt.Var) or not (1 << 14) <= x.numel() <= 0x7fffffff:
        return None
    if (dtype_name(x.dtype) != 'float32' or (jt.flags.amp_reg and not torch_autocast_active())
            or jt.flags.compile_options or x.compile_options
            or not x._storage_is_contiguous() or getattr(x, '_jittor_torch_force_cpu', False)
            or getattr(x, '_rocm_join_mean_provenance', None) is not None):
        return None
    # Keep a pending producer available to the ordinary fuser. Opaque copies
    # can otherwise materialize expanded views or a large elementwise temporary.
    if not x.is_finished:
        return None
    shape = tuple(int(d) for d in x.shape)
    if not shape or min(shape) <= 0:
        return None
    if not axes or len(set(axes))!=len(axes) or type(mean) is not bool or type(keepdim) is not bool:
        return None
    if not all(type(d) is int and 0<=d<len(shape) for d in axes):
        return None
    axes=tuple(sorted(axes))
    first,last=axes[0],axes[-1]+1
    if axes!=tuple(range(first,last)):
        return None
    outer,red,inner=prod(shape[:first]),prod(shape[first:last]),prod(shape[last:])
    if red<2:
        return None
    # A two-stage accelerator kernel and Python dispatch do not pay off on
    # small reductions. Many short rows are the exception: the generated
    # generic kernel has particularly inefficient contended atomics there.
    if not (inner == 1 and _wide_row_splits(outer, red) > 1):
        if x.numel() < (1 << 22) and not (inner == 1 and red <= 32 and outer >= 16384
                                          and x.numel() >= (1 << 19)):
            return None
        if outer*inner == 1 and x.numel() < (1 << 23):
            return None
        if outer*inner > 1:
            if inner == 1:
                if outer < 128 or red > 8192:
                    return None
            elif (inner < 32 or red < 16 or (red+63)//64 * outer*inner > (1 << 23)):
                return None
    kept=shape[:first]+(1,)*(last-first)+shape[last:]
    out=kept if keepdim else shape[:first]+shape[last:]
    return shape, kept, out, first, last, outer, red, inner


_BVM_FWD_SRC = r'''
__global__ __launch_bounds__(64) static void hip_bvm_fp32_fwd(
        const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y,
        int B, int R, int C) {
    const int n = blockIdx.x;
    const int c = threadIdx.x;
    __shared__ float sa[64];
    if (c < R) sa[c] = a[(long long)n * R + c];
    __syncthreads();
    if (c < C) {
        const float* bn = b + (long long)n * R * C + c;
        float acc = 0.0f;
        for (int r = 0; r < R; ++r)
            acc = fmaf(sa[r], bn[r * C], acc);
        y[(long long)n * C + c] = acc;
    }
}
const int R = in0->shape[in0->shape.size() - 2];
const int C = in1->shape[in1->shape.size() - 1];
const int B = (int)(in1->num / ((long long)R * C));
if (B > 0) {
    hip_bvm_fp32_fwd<<<B, 64>>>(in0_p, in1_p, out0_p, B, R, C);
    CHECK(hipGetLastError() == hipSuccess);
}
'''

_BVM_DA_SRC = r'''
__global__ __launch_bounds__(64) static void hip_bvm_fp32_da(
        const float* __restrict__ dy, const float* __restrict__ b, float* __restrict__ da,
        int B, int R, int C) {
    const int n = blockIdx.x;
    const int r = threadIdx.x;
    __shared__ float sdy[64];
    if (r < C) sdy[r] = dy[(long long)n * C + r];
    __syncthreads();
    if (r < R) {
        const float* br = b + ((long long)n * R + r) * C;
        float acc = 0.0f;
        for (int c = 0; c < C; ++c)
            acc = fmaf(br[c], sdy[c], acc);
        da[(long long)n * R + r] = acc;
    }
}
const int R = in1->shape[in1->shape.size() - 2];
const int C = in1->shape[in1->shape.size() - 1];
const int B = (int)(in1->num / ((long long)R * C));
if (B > 0) {
    hip_bvm_fp32_da<<<B, 64>>>(in0_p, in1_p, out0_p, B, R, C);
    CHECK(hipGetLastError() == hipSuccess);
}
'''

_BVM_DB_SRC = r'''
__global__ __launch_bounds__(256) static void hip_bvm_fp32_db(
        const float* __restrict__ a, const float* __restrict__ dy, float* __restrict__ db,
        int B, int R, int C) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sa[64];
    __shared__ float sdy[64];
    if (tid < R) sa[tid] = a[(long long)n * R + tid];
    if (tid < C) sdy[tid] = dy[(long long)n * C + tid];
    __syncthreads();
    const int rc = R * C;
    float* dst = db + (long long)n * rc;
    for (int idx = tid; idx < rc; idx += 256) {
        const int r = idx / C;
        const int c = idx - r * C;
        dst[idx] = sa[r] * sdy[c];
    }
}
const int R = out0->shape[out0->shape.size() - 2];
const int C = out0->shape[out0->shape.size() - 1];
const int B = (int)(out0->num / ((long long)R * C));
if (B > 0) {
    hip_bvm_fp32_db<<<B, 256>>>(in0_p, in1_p, out0_p, B, R, C);
    CHECK(hipGetLastError() == hipSuccess);
}
'''


def _bvm_match(x, axes, mean, keepdim):
    if (not isinstance(x, jt.Var) or x.is_finished or x.ndim < 3
            or type(mean) is not bool or mean or type(keepdim) is not bool):
        return None
    if (dtype_name(x.dtype) != 'float32' or (jt.flags.amp_reg and not torch_autocast_active())
            or jt.flags.compile_options or x.compile_options
            or getattr(x, '_jittor_torch_force_cpu', False)
            or getattr(x, '_rocm_join_mean_provenance', None) is not None):
        return None
    if not axes or len(axes) != 1:
        return None
    axis = axes[0]
    if type(axis) is not int:
        return None
    if axis < 0:
        axis += x.ndim
    if axis != x.ndim - 2:
        return None
    if x._producer_op() != 'binary.multiply':
        return None
    ins = x._inputs()
    if len(ins) != 2:
        return None
    shape = tuple(int(d) for d in x.shape)
    batch_shape, R, C = shape[:-2], shape[-2], shape[-1]
    if not (2 <= R <= 64 and 2 <= C <= 64):
        return None
    B = prod(batch_shape)
    if B < 16 or B > 0x7fffffff:
        return None
    for vec_bc, mat in ((ins[0], ins[1]), (ins[1], ins[0])):
        if vec_bc._producer_op() != 'broadcast_to':
            continue
        vec_ins = vec_bc._inputs()
        if len(vec_ins) != 1:
            continue
        vec = vec_ins[0]
        if (dtype_name(vec.dtype) != 'float32' or dtype_name(mat.dtype) != 'float32'
                or tuple(int(d) for d in vec.shape) != batch_shape + (R, 1)
                or tuple(int(d) for d in mat.shape) != shape):
            continue
        out_shape = batch_shape + ((1, C) if keepdim else (C,))
        return vec, mat, out_shape
    return None


class _BvmFp32(jt.Function):
    def __init__(self, out_shape):
        self.out_shape = out_shape

    def execute(self, vec, mat):
        self.saved = (vec, mat)
        return jt.code(self.out_shape, 'float32', [vec, mat],
                       cuda_header='#include <hip/hip_runtime.h>',
                       cuda_src=_BVM_FWD_SRC, backend='rocm')

    def grad(self, dy):
        vec, mat = self.saved
        if dtype_name(dy.dtype) != 'float32':
            dy = dy.float32()
        da = None
        db = None
        if not vec.is_stop_grad():
            da = jt.code(vec.shape, 'float32', [dy, mat],
                         cuda_header='#include <hip/hip_runtime.h>',
                         cuda_src=_BVM_DA_SRC, backend='rocm')
            da._set_first_order_only()
        if not mat.is_stop_grad():
            db = jt.code(mat.shape, 'float32', [vec, dy],
                         cuda_header='#include <hip/hip_runtime.h>',
                         cuda_src=_BVM_DB_SRC, backend='rocm')
            db._set_first_order_only()
        return da, db


_WIDE_ROW_HEADER = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
#include <algorithm>
namespace jittor {
template<class T, int N> struct alignas(N * sizeof(T) < 16 ? N * sizeof(T) : 16) WideRedPack { T value[N]; };

__device__ __forceinline__ static float wide_red_block_sum(float v) {
    const int lane = threadIdx.x % warpSize;
    const int wave = threadIdx.x / warpSize;
    for (int d = warpSize / 2; d; d >>= 1)
        v += __shfl_down(v, d);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = v;
    __syncthreads();
    if (wave == 0) {
        const int num_waves = 256 / warpSize;
        v = lane < num_waves ? smem[lane] : 0.0f;
        for (int d = num_waves / 2; d; d >>= 1)
            v += __shfl_down(v, d);
    }
    return v;
}

template<class T, class O, int N>
__global__ __launch_bounds__(256) static void hip_wide_sum_rows_kernel(
        const T* __restrict__ x, O* __restrict__ y,
        uint32_t rows, uint32_t width, float scale) {
    using Pack = WideRedPack<T, N>;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* src = x + int64_t(row) * width;
        float acc = 0.0f;
        for (uint32_t col = threadIdx.x * N; col < width; col += 256 * N) {
            Pack p = *reinterpret_cast<const Pack*>(src + col);
            #pragma unroll
            for (int k = 0; k < N; ++k) acc += float(p.value[k]);
        }
        acc = wide_red_block_sum(acc);
        if (threadIdx.x == 0) y[row] = O(acc * scale);
    }
}

template<class T, class O, int N>
__global__ __launch_bounds__(256) static void hip_wide_mul_sum_rows_kernel(
        const T* __restrict__ a, const T* __restrict__ b, O* __restrict__ y,
        uint32_t rows, uint32_t width) {
    using Pack = WideRedPack<T, N>;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* pa = a + int64_t(row) * width;
        const T* pb = b + int64_t(row) * width;
        float acc = 0.0f;
        for (uint32_t col = threadIdx.x * N; col < width; col += 256 * N) {
            Pack va = *reinterpret_cast<const Pack*>(pa + col);
            Pack vb = *reinterpret_cast<const Pack*>(pb + col);
            #pragma unroll
            for (int k = 0; k < N; ++k) acc = fmaf(float(va.value[k]), float(vb.value[k]), acc);
        }
        acc = wide_red_block_sum(acc);
        if (threadIdx.x == 0) y[row] = O(acc);
    }
}

template<class T, class DY, int N, bool NeedA, bool NeedB>
__global__ __launch_bounds__(256) static void hip_wide_mul_sum_bwd_kernel(
        const T* __restrict__ a, const T* __restrict__ b, const DY* __restrict__ dy,
        T* __restrict__ da, T* __restrict__ db,
        uint32_t blocks, uint32_t width, uint32_t tiles) {
    using Pack = WideRedPack<T, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const float g = float(dy[row]);
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t col = start + 256 * i * N;
            if (col < width) {
                if (NeedA) {
                    Pack vb = *reinterpret_cast<const Pack*>(b + base + col);
                    Pack out_a;
                    #pragma unroll
                    for (int k = 0; k < N; ++k) out_a.value[k] = T(g * float(vb.value[k]));
                    *reinterpret_cast<Pack*>(da + base + col) = out_a;
                }
                if (NeedB) {
                    Pack va = *reinterpret_cast<const Pack*>(a + base + col);
                    Pack out_b;
                    #pragma unroll
                    for (int k = 0; k < N; ++k) out_b.value[k] = T(g * float(va.value[k]));
                    *reinterpret_cast<Pack*>(db + base + col) = out_b;
                }
            }
        }
    }
}

template<class T, class DY, int N>
__global__ __launch_bounds__(256) static void hip_wide_sum_bwd_kernel(
        const DY* __restrict__ dy, T* __restrict__ dx,
        uint32_t blocks, uint32_t width, uint32_t tiles, float scale) {
    using Pack = WideRedPack<T, N>;
    for (uint32_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const uint32_t row = block / tiles;
        const uint32_t start = (block - row * tiles) * 2048 + threadIdx.x * N;
        const T gv = T(float(dy[row]) * scale);
        Pack out_v;
        #pragma unroll
        for (int k = 0; k < N; ++k) out_v.value[k] = gv;
        const int64_t base = int64_t(row) * width;
        #pragma unroll
        for (int i = 0; i < 8 / N; ++i) {
            const uint32_t col = start + 256 * i * N;
            if (col < width)
                *reinterpret_cast<Pack*>(dx + base + col) = out_v;
        }
    }
}
}
'''

_WIDE_SUM_SRC = r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t rows = uint32_t(in0->num / width);
const uint32_t grid = std::min<uint32_t>(rows, 65535);
const float scale = %(scale)s;
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (rows > 0) {
    if (width %% pack == 0 && (reinterpret_cast<uintptr_t>(in0_p) & (pack * sizeof(in0_type) - 1)) == 0)
        hip_wide_sum_rows_kernel<in0_type, out0_type, pack><<<grid, 256>>>(in0_p, out0_p, rows, width, scale);
    else
        hip_wide_sum_rows_kernel<in0_type, out0_type, 1><<<grid, 256>>>(in0_p, out0_p, rows, width, scale);
    CHECK(hipGetLastError() == hipSuccess);
}
'''

_WIDE_SUM_BWD_SRC = r'''
const uint32_t width = out0->shape[out0->shape.size() - 1];
const uint32_t rows = uint32_t(out0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
const float scale = %(scale)s;
constexpr int pack = sizeof(out0_type) == 2 ? 8 : 4;
if (blocks > 0) {
    if (width %% pack == 0 && (reinterpret_cast<uintptr_t>(out0_p) & (pack * sizeof(out0_type) - 1)) == 0)
        hip_wide_sum_bwd_kernel<out0_type, in0_type, pack><<<grid, 256>>>(in0_p, out0_p, blocks, width, tiles, scale);
    else
        hip_wide_sum_bwd_kernel<out0_type, in0_type, 1><<<grid, 256>>>(in0_p, out0_p, blocks, width, tiles, scale);
    CHECK(hipGetLastError() == hipSuccess);
}
'''

_WIDE_MUL_SUM_SRC = r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t rows = uint32_t(in0->num / width);
const uint32_t grid = std::min<uint32_t>(rows, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (rows > 0) {
    if (width % pack == 0 && ((reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)) & (pack * sizeof(in0_type) - 1)) == 0)
        hip_wide_mul_sum_rows_kernel<in0_type, out0_type, pack><<<grid, 256>>>(in0_p, in1_p, out0_p, rows, width);
    else
        hip_wide_mul_sum_rows_kernel<in0_type, out0_type, 1><<<grid, 256>>>(in0_p, in1_p, out0_p, rows, width);
    CHECK(hipGetLastError() == hipSuccess);
}
'''


def _wide_mul_sum_bwd_src(need_a, need_b):
    outs = 'out0_p, out1_p' if (need_a and need_b) else ('out0_p, (in0_type*)nullptr' if need_a else '(in0_type*)nullptr, out0_p')
    align = 'reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p) | reinterpret_cast<uintptr_t>(out0_p)'
    if need_a and need_b:
        align += ' | reinterpret_cast<uintptr_t>(out1_p)'
    return r'''
const uint32_t width = in0->shape[in0->shape.size() - 1];
const uint32_t rows = uint32_t(in0->num / width);
const uint32_t tiles = (width + 2047u) / 2048u;
const uint32_t blocks = rows * tiles;
const uint32_t grid = std::min<uint32_t>(blocks, 65535);
constexpr int pack = sizeof(in0_type) == 2 ? 8 : 4;
if (blocks > 0) {
    if (width %% pack == 0 && ((%(align)s) & (pack * sizeof(in0_type) - 1)) == 0)
        hip_wide_mul_sum_bwd_kernel<in0_type, in2_type, pack, %(na)s, %(nb)s><<<grid, 256>>>(
            in0_p, in1_p, in2_p, %(outs)s, blocks, width, tiles);
    else
        hip_wide_mul_sum_bwd_kernel<in0_type, in2_type, 1, %(na)s, %(nb)s><<<grid, 256>>>(
            in0_p, in1_p, in2_p, %(outs)s, blocks, width, tiles);
    CHECK(hipGetLastError() == hipSuccess);
}
''' % dict(align=align, na='true' if need_a else 'false', nb='true' if need_b else 'false', outs=outs)


_WIDE_DTYPES = ('float32', 'bfloat16', 'float16')


def _wide_last_axis_match(x, axes, mean, keepdim):
    if (not isinstance(x, jt.Var) or x.ndim < 2 or type(mean) is not bool or type(keepdim) is not bool):
        return None
    dt = dtype_name(x.dtype)
    if (dt not in _WIDE_DTYPES or (jt.flags.amp_reg and not torch_autocast_active())
            or jt.flags.compile_options or x.compile_options
            or getattr(x, '_jittor_torch_force_cpu', False)
            or getattr(x, '_rocm_join_mean_provenance', None) is not None):
        return None
    if not axes or len(axes) != 1:
        return None
    axis = axes[0]
    if type(axis) is not int:
        return None
    if axis < 0:
        axis += x.ndim
    if axis != x.ndim - 1:
        return None
    shape = tuple(int(d) for d in x.shape)
    width = shape[-1]
    if width <= 8192 or min(shape) <= 0 or x.numel() > 0x7fffffff:
        return None
    rows = x.numel() // width
    if rows < 2:
        return None
    out_shape = shape[:-1] + ((1,) if keepdim else ())
    if not x.is_finished and not mean and x._producer_op() == 'binary.multiply':
        ins = x._inputs()
        if len(ins) == 2:
            a, b = ins[0], ins[1]
            if (dtype_name(a.dtype) == dt and dtype_name(b.dtype) == dt
                    and tuple(int(d) for d in a.shape) == shape
                    and tuple(int(d) for d in b.shape) == shape):
                return ('mul_sum', a, b, out_shape, dt, mean)
    if x.is_finished and x._storage_is_contiguous():
        return ('sum', x, None, out_shape, dt, mean)
    return None


class _WideMulSumRows(jt.Function):
    def __init__(self, out_shape, dt):
        self.out_shape = out_shape
        self.dt = dt

    def execute(self, a, b):
        ac = a if a._storage_is_contiguous() else a.contiguous()
        bc = b if b._storage_is_contiguous() else b.contiguous()
        self.saved = (ac, bc)
        return jt.code(self.out_shape, self.dt, [ac, bc], backend='rocm',
                       cuda_header=_WIDE_ROW_HEADER, cuda_src=_WIDE_MUL_SUM_SRC)

    def grad(self, dy):
        a, b = self.saved
        need_a = not a.is_stop_grad()
        need_b = not b.is_stop_grad()
        if not need_a and not need_b:
            return None, None
        dy_c = dy if dy._storage_is_contiguous() else dy.contiguous()
        if need_a and need_b:
            da, db = jt.code([a.shape, b.shape], [self.dt, self.dt], [a, b, dy_c], backend='rocm',
                             cuda_header=_WIDE_ROW_HEADER, cuda_src=_wide_mul_sum_bwd_src(True, True))
            da._set_first_order_only()
            db._set_first_order_only()
            return da, db
        if need_a:
            da = jt.code(a.shape, self.dt, [a, b, dy_c], backend='rocm',
                         cuda_header=_WIDE_ROW_HEADER, cuda_src=_wide_mul_sum_bwd_src(True, False))
            da._set_first_order_only()
            return da, None
        db = jt.code(b.shape, self.dt, [a, b, dy_c], backend='rocm',
                     cuda_header=_WIDE_ROW_HEADER, cuda_src=_wide_mul_sum_bwd_src(False, True))
        db._set_first_order_only()
        return None, db


class _WideSumRows(jt.Function):
    def __init__(self, out_shape, dt, mean):
        self.out_shape = out_shape
        self.dt = dt
        self.mean = mean

    def execute(self, x):
        xc = x if x._storage_is_contiguous() else x.contiguous()
        self.x_shape = xc.shape
        scale = 'float(1.0 / width)' if self.mean else '1.0f'
        return jt.code(self.out_shape, self.dt, [xc], backend='rocm',
                       cuda_header=_WIDE_ROW_HEADER, cuda_src=_WIDE_SUM_SRC % dict(scale=scale))

    def grad(self, dy):
        dy_c = dy if dy._storage_is_contiguous() else dy.contiguous()
        scale = 'float(1.0 / width)' if self.mean else '1.0f'
        dx = jt.code(self.x_shape, self.dt, [dy_c], backend='rocm',
                     cuda_header=_WIDE_ROW_HEADER, cuda_src=_WIDE_SUM_BWD_SRC % dict(scale=scale))
        dx._set_first_order_only()
        return dx


def supports_axis_reduce(x, axes, mean=False, keepdim=False):
    return (_geometry(x,axes,mean,keepdim) is not None
            or _bvm_match(x,axes,mean,keepdim) is not None
            or _wide_last_axis_match(x,axes,mean,keepdim) is not None)


def _can_full_reduce_pending(x):
    if (not isinstance(x, jt.Var) or x.is_finished or x.ndim < 2
            or not (1 << 14) <= x.numel() <= 0x7fffffff):
        return False
    if (dtype_name(x.dtype) != 'float32' or jt.flags.amp_reg
            or jt.flags.compile_options or x.compile_options
            or getattr(x, '_jittor_torch_force_cpu', False)
            or getattr(x, '_rocm_join_mean_provenance', None) is not None):
        return False
    shape = tuple(int(d) for d in x.shape)
    return bool(shape) and min(shape) > 0 and shape[-1] >= 64


def supports_full_reduce(x, divisor=None):
    if (not isinstance(x,jt.Var) or not x.ndim
            or (divisor is not None and divisor!=x.numel())):
        return False
    if not x.is_finished:
        return _can_full_reduce_pending(x)
    # Below the existing full-reduction threshold, route tensors whose last
    # axis is at least one wavefront wide (or a single wide row); leave many
    # short rows to the fuser.
    n = x.numel()
    if n < (1 << 23) and not (n >= (1 << 14) and x.shape[-1] >= 64):
        return False
    return supports_axis_reduce(x, tuple(range(x.ndim)), divisor is not None)


def _execute(x, geometry, mean):
    shape,_,output,first,last,outer,red,inner=geometry
    splits = _wide_row_splits(outer, red) if inner == 1 else 1
    if splits > 1:
        out, _ = jt.code([output, (outer, splits)], ['float32', 'float32'], [x],
                         cuda_header=_HEADER, cuda_src=_wide_row_source(mean), backend='rocm')
        return out
    if outer*inner==1:
        n=int(x.numel());blocks=min(2048,(n+1023)//1024)
        out,_=jt.code([output,(blocks,)],['float32','float32'],[x],
                      cuda_header=_HEADER,cuda_src=_full_source(mean),backend='rocm')
        return out
    if inner==1:
        group=4 if red<=4 else 8 if red<=8 else 16 if red<=16 else 32 if red<256 else 64
        return jt.code(output,'float32',[x],cuda_header=_HEADER,
                       cuda_src=_row_source(len(shape),first,last,mean,group),backend='rocm')
    splits=(red+63)//64
    out,_=jt.code([output,(max(1,splits*outer*inner) if splits>1 else 1,)],
                  ['float32','float32'],[x],cuda_header=_HEADER,
                  cuda_src=_middle_source(len(shape),first,last,mean),backend='rocm')
    return out


class DenseReduction(jt.Function):
    def __init__(self,geometry,mean):
        self.geometry=geometry
        self.mean=mean

    def execute(self,x):
        return _execute(x,self.geometry,self.mean)

    def grad(self,dout):
        shape,kept,_,_,_,_,red,_=self.geometry
        dx=dout.reshape(kept).broadcast(shape)
        return dx * (1.0/red) if self.mean else dx


def axis_reduce(x, axes, mean=False, keepdim=False):
    wide = _wide_last_axis_match(x, axes, mean, keepdim)
    if wide is not None:
        kind, a, b, out_shape, dt, is_mean = wide
        if kind == 'mul_sum':
            if not _output_requires_grad(x):
                ac = a if a._storage_is_contiguous() else a.contiguous()
                bc = b if b._storage_is_contiguous() else b.contiguous()
                return _stop_grad_outputs(
                    jt.code(out_shape, dt, [ac, bc], backend='rocm',
                            cuda_header=_WIDE_ROW_HEADER, cuda_src=_WIDE_MUL_SUM_SRC))
            return _WideMulSumRows(out_shape, dt)(a, b)
        if not _output_requires_grad(x):
            scale = 'float(1.0 / width)' if is_mean else '1.0f'
            return _stop_grad_outputs(
                jt.code(out_shape, dt, [a], backend='rocm',
                        cuda_header=_WIDE_ROW_HEADER, cuda_src=_WIDE_SUM_SRC % dict(scale=scale)))
        return _WideSumRows(out_shape, dt, is_mean)(a)
    bvm = _bvm_match(x, axes, mean, keepdim)
    if bvm is not None:
        vec, mat, out_shape = bvm
        if not _output_requires_grad(x):
            return _stop_grad_outputs(
                jt.code(out_shape, 'float32', [vec, mat],
                        cuda_header='#include <hip/hip_runtime.h>',
                        cuda_src=_BVM_FWD_SRC, backend='rocm'))
        return _BvmFp32(out_shape)(vec, mat)
    geom=_geometry(x,axes,mean,keepdim)
    if geom is None:
        return None
    if not _output_requires_grad(x):
        return _stop_grad_outputs(_execute(x,geom,mean))
    return DenseReduction(geom,mean)(x)


def full_reduce(x, divisor=None):
    if not supports_full_reduce(x,divisor):
        return None
    mean = divisor is not None
    if not x.is_finished:
        # Fuse the pending producer into last-axis row partials, then fold
        # those partials deterministically without contended global atomics.
        partial = jt.reduce(x, 'mean' if mean else 'add', [len(x.shape) - 1])
        p_shape = tuple(int(d) for d in partial.shape)
        p_num = prod(p_shape)
        if p_num == 1:
            return partial.reshape(())
        p_geom = (p_shape, (1,) * len(p_shape), (), 0, len(p_shape), 1, p_num, 1)
        if not _output_requires_grad(partial):
            return _stop_grad_outputs(_execute(partial, p_geom, mean))
        return DenseReduction(p_geom, mean)(partial)
    return axis_reduce(x,tuple(range(x.ndim)),mean)
