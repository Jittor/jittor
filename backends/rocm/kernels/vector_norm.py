"""Dense Euclidean column norms on ROCm, with FP32 opmath.

A contiguous interval of reduced axes gives a logical [outer, rows, columns]
layout. Adjacent lanes read adjacent columns without a transpose. Bounded row
chunks keep even a single outer batch well distributed, and a second pass
combines the small partials. Narrow values are rounded only at the public
norm output, as in the Torch vector norm, not at intermediate axis sums.
"""
from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_CHUNK = 64
_COLS = 64
_PACK = 2
_HEADER = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>
namespace jittor {
template <unsigned P, unsigned C, unsigned R, bool FINAL, typename I, typename O>
__global__ void column_l2(const I* input, O* output, float* partial,
    unsigned rows, unsigned inner, unsigned outputs, unsigned splits, unsigned chunk) {
    const unsigned t=threadIdx.x, group=t/C, lane=t%C;
    const unsigned col_blocks=(inner+P*C-1)/(P*C);
    const unsigned split=blockIdx.x%splits, block=blockIdx.x/splits;
    const unsigned outer=block/col_blocks, col=(block%col_blocks*C+lane)*P;
    const unsigned start=split*chunk, end=min(rows,start+chunk);
    float sum[P]={};
    if (col<inner) {
        for (unsigned row=start+group;row<end;row+=R) {
            const I* p=input+(outer*rows+row)*inner+col;
            alignas(P*sizeof(I)) I values[P];
            if (P>1)
                __builtin_memcpy(values,__builtin_assume_aligned(p,P*sizeof(I)),P*sizeof(I));
            else values[0]=p[0];
            #pragma unroll
            for (unsigned j=0;j<P;++j) {
                const float v=float(values[j]);
                sum[j]+=v*v;
            }
        }
    }
    __shared__ float shared[R][P][C];
    #pragma unroll
    for (unsigned j=0;j<P;++j) shared[group][j][lane]=sum[j];
    __syncthreads();
    if (group==0 && col<inner) {
        #pragma unroll
        for (unsigned j=0;j<P;++j) {
            #pragma unroll
            for (unsigned i=1;i<R;++i) sum[j]+=shared[i][j][lane];
            if (FINAL) output[outer*inner+col+j]=O(sqrtf(sum[j]));
            else partial[split*outputs+outer*inner+col+j]=sum[j];
        }
    }
}

template <typename O>
__global__ void column_l2_finish(const float* partial,O* output,unsigned outputs,unsigned splits) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=outputs)return;
    float sum=0.f;
    for(unsigned s=0;s<splits;++s)sum+=partial[s*outputs+i];
    output[i]=O(sqrtf(sum));
}
}
'''


@lru_cache(maxsize=32)
def _source(rank, first, last):
    return r'''
unsigned outer=1,rows=1,inner=1;
for(int i=0;i<%(first)d;++i)outer*=in0->shape[i];
for(int i=%(first)d;i<%(last)d;++i)rows*=in0->shape[i];
for(int i=%(last)d;i<%(rank)d;++i)inner*=in0->shape[i];
const unsigned splits=(rows+%(chunk)d-1)/%(chunk)d, outputs=outer*inner;
const auto ptr=reinterpret_cast<uintptr_t>(in0_p);
constexpr unsigned threads=256, groups=threads/%(cols)d;
auto launch=[&](auto v) {
    constexpr unsigned pack=decltype(v)::value;
    const unsigned blocks=outer*((inner+pack*%(cols)d-1)/(pack*%(cols)d))*splits;
    if(splits==1)
        column_l2<pack,%(cols)d,groups,true><<<blocks,threads>>>(
            in0_p,out0_p,nullptr,rows,inner,outputs,splits,%(chunk)d);
    else {
        column_l2<pack,%(cols)d,groups,false><<<blocks,threads>>>(
            in0_p,out0_p,out1_p,rows,inner,outputs,splits,%(chunk)d);
        column_l2_finish<<<(outputs+255)/256,256>>>(out1_p,out0_p,outputs,splits);
    }
};
// The scalar variant covers odd column counts and unaligned dense views.
if(inner%%%(pack)d==0 && (ptr&(%(pack)d*sizeof(in0_type)-1))==0)
    launch(std::integral_constant<unsigned,%(pack)d>{});
else launch(std::integral_constant<unsigned,1>{});
CHECK(hipGetLastError()==hipSuccess);
''' % dict(first=first,last=last,rank=rank,chunk=_CHUNK,pack=_PACK,cols=_COLS)


def _geometry(x, ord, dim, keepdim):
    if (not isinstance(x,jt.Var) or type(ord) not in (int,float) or ord!=2
            or type(keepdim) is not bool or jt.flags.amp_reg
            or jt.flags.compile_options or x.compile_options
            or _output_requires_grad(x) or not x._storage_is_contiguous()
            or getattr(x,'_jittor_torch_force_cpu',False)
            or dtype_name(x.dtype) not in ('float16','bfloat16','float32')):
        return None
    axes=(dim,) if type(dim) is int else dim
    if not isinstance(axes,(tuple,list)) or not axes:
        return None
    rank=x.ndim
    if any(type(a) is not int or not -rank<=a<rank for a in axes):
        return None
    axes=sorted(a%rank for a in axes)
    first,last=axes[0],axes[-1]+1
    if axes!=list(range(first,last)) or last==rank:
        return None
    shape=tuple(int(a) for a in x.shape)
    if min(shape)<=0:
        return None
    outer,rows,inner=prod(shape[:first]),prod(shape[first:last]),prod(shape[last:])
    splits=(rows+_CHUNK-1)//_CHUNK
    # Limit workspace and retain the ordinary fuser for tiny reductions.
    if (not (1<<17)<=x.numel()<=0x7fffffff or rows<32 or inner<64
            or outer*inner*splits>(1<<22)):
        return None
    output=shape[:first]+((1,)*(last-first) if keepdim else ())+shape[last:]
    return rank,first,last,output,(outer*inner*splits if splits>1 else 1)


def supported(x, ord=2, dim=None, keepdim=False):
    return _geometry(x,ord,dim,keepdim) is not None


def vector_norm(x, ord=2, dim=None, keepdim=False):
    geometry=_geometry(x,ord,dim,keepdim)
    if geometry is None:
        return None
    rank,first,last,output,workspace=geometry
    result,_=jt.code([output,(workspace,)],[dtype_name(x.dtype),'float32'],[x],
        cuda_header=_HEADER,cuda_src=_source(rank,first,last),backend='rocm')
    return _stop_grad_outputs(result)
