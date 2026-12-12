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
    if (dtype_name(x.dtype) != 'float32' or jt.flags.amp_reg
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


def supports_axis_reduce(x, axes, mean=False, keepdim=False):
    return _geometry(x,axes,mean,keepdim) is not None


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
