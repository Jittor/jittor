"""HIP fused single-query attention without expanding grouped key/value heads.

Each block reads one query head and the associated KV head. Short score vectors
remain in shared memory; their length is a runtime argument (including the
changing lengths of dynamic caches). No KV address or mask value is cached.
"""
from functools import lru_cache
import math

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _stop_grad_outputs
from .triton_causal import _device_arch


SPLIT_MIN_LENGTH = 128

def _geometry(q, k, v, *, attn_mask=None, dropout_p=0., is_causal=False,
              scale=None, allow_reduced_precision=False, enable_gqa=False):
    if (not jt.flags.no_grad
            or jt.flags.amp_reg or not jt.flags.use_cuda or is_causal or dropout_p
            or jt.core.graph_capture_active()):
        return None
    if not all(isinstance(t, jt.Var) and t.ndim == 4 and t.dtype == q.dtype
               for t in (q, k, v)):
        return None
    dtype = dtype_name(q.dtype)
    if dtype not in ('float16', 'bfloat16', 'float32'):
        return None
    if dtype != 'float32' and allow_reduced_precision is not True:
        return None
    batch, heads, q_len, dim = q.shape
    kb, kv_heads, length, kd = k.shape
    if (q_len != 1 or tuple(k.shape) != tuple(v.shape) or batch != kb or dim != kd
            or not 1 <= dim <= 256 or not 1 <= length <= 4096 or not 0 < batch*heads <= 2147483647
            or not 0 < kv_heads <= heads or heads % kv_heads
            or (heads != kv_heads and not enable_gqa)):
        return None
    # Pass the FP32 default scale at launch so a binary serves a range of head widths.
    default_scale = 1./math.sqrt(dim)
    if scale is not None and (type(scale) not in (int,float) or not math.isfinite(scale)
                              or abs(scale-default_scale) > 1e-12):
        return None
    values = [q, k, v]
    kind = 'none'
    if attn_mask is not None:
        if not isinstance(attn_mask, jt.Var) or attn_mask.ndim != 4:
            return None
        mb, mh, mq, mk = attn_mask.shape
        kind = dtype_name(attn_mask.dtype)
        if (mb not in (1,batch) or mh not in (1,heads) or mq != 1 or mk != length
                or kind not in ('bool','float32',dtype)):
            return None
        values.append(attn_mask)
    backend, device = jt.core.dispatch_context(values)
    if backend != 'rocm' or device < 0 or _device_arch(device) != 'gfx928':
        return None
    math_layout = any(t._storage_strides()[-1] != 1 for t in (q,k,v))
    return kind, dtype == 'float32' or math_layout


def supported(*args, **kw):
    return _geometry(*args, **kw) is not None


@lru_cache(maxsize=160)
def _source(kind, strict_fp32, split, tile, exact):
    # Match the additive mask semantics of the admitted Torch path. In
    # particular a masked nonfinite dot can remain NaN and 0 * nonfinite V
    # is still evaluated. A finite fully-masked row has zero probability.
    mask_args = '' if kind == 'none' else ', const in3_type* mask, int mb, int mh'
    mask_pass = '' if kind == 'none' else ', in3_p, in3->shape[0], in3->shape[1]'
    apply_mask = '' if kind == 'none' else r'''
                const auto m = mask[((uint64_t)(mb == 1 ? 0 : b) * mh + (mh == 1 ? 0 : h)) * length + pos];
                score += %s;
    ''' % ('m ? 0.f : -INFINITY' if kind == 'bool' else 'float(m)')
    # The unmasked vendor fused path scales the completed dot, whereas an
    # explicit mask takes the FP32 math path with a scaled query. This
    # ordering matters for finite inputs near the FP32 overflow limit.
    zero_neg_inf = kind != 'none'
    max_shift = 'if (maximum == -INFINITY) maximum = 0.f;' if zero_neg_inf else ''
    inv_expr = 'sum == 0.f ? 0.f : 1.f / sum' if zero_neg_inf else '1.f / sum'
    prescale = kind != 'none' or strict_fp32
    scale_expr = str(1./math.sqrt(tile)) + 'f' if exact else 'scale'
    query_scale = (' * ' + scale_expr) if prescale else ''
    score_scale = '' if prescale else 'score *= ' + scale_expr + ';'
    width = str(tile) if exact else 'dim_arg'
    load_valid = '' if exact else '(d<dim) ? '
    load_else = '' if exact else ' : 0.f'

    workspace = 'out1_p' if split else 'nullptr'
    params = f'in0_p,in1_p,in2_p,out0_p,{workspace},length,in0->shape[1],in1->shape[1],dim,scale' + mask_pass
    host = r'''
const int length=in1->shape[2], dim=in0->shape[3], heads=in0->shape[0]*in0->shape[1];
const float scale = float(1./std::sqrt(double(dim)));
'''
    if split:
        host += f'''const int score_tile = length <= 512 ? 16 : 128;
        dim3 score_grid(heads,(length+score_tile-1)/score_tile);
        hip_single_query_scores<<<score_grid,256>>>({params});
        CHECK(hipGetLastError() == hipSuccess);
        dim3 pv_grid(heads,(dim+31)/32);
        hip_single_query_values<<<pv_grid,256,length*sizeof(float)>>>({params});'''
    else:
        host += f'''if (length >= 128 && length <= 512 && heads < 64) {{
            dim3 direct_grid(heads,(dim+31)/32);
            hip_single_query_fused<<<direct_grid,1024,length*sizeof(float)>>>({params});
        }} else {{
            hip_single_query_direct<<<heads,256,length*sizeof(float)>>>({params});
        }}'''
    host += '\nCHECK(hipGetLastError() == hipSuccess);'
    kernel = r'''
__global__ __launch_bounds__(BLOCK) static void FUNCTION(const in0_type* q, const in1_type* k,
        const in2_type* v, out0_type* output, float* workspace, int length, int heads, int kv_heads, int dim_arg, float scale %(mask_args)s) {
    constexpr int Stage = STAGE;
    const int dim = %(width)s;
    const int h = blockIdx.x %% heads, b = blockIdx.x / heads;
    const int kv_head = h / (heads / kv_heads);
    const int tid = threadIdx.x, subgroup = tid / 16, lane = tid %% 16;
    extern __shared__ float scores[];
    constexpr int Threads = BLOCK;
    constexpr int Groups = Threads / 32;
    __shared__ float maxima[Groups], sums[Groups];
    const auto* query = q + uint64_t(blockIdx.x) * dim;
    const auto* key = k + uint64_t(b * kv_heads + kv_head) * length * dim;
    const auto* value = v + uint64_t(b * kv_heads + kv_head) * length * dim;
    float* global_scores=workspace?workspace+uint64_t(blockIdx.x)*length:nullptr;
    if (Stage==2) {
        for (int i=tid;i<length;i+=Threads) scores[i]=global_scores[i];
    } else {
        // Each subgroup lane handles its strided channels including a partial
        // last group. Query components remain in registers during the QK pass.
        float qreg[%(tile)d/16];
        #pragma unroll
        for (int j=0;j<%(tile)d/16;++j) {
            int d=j*16+lane;
            qreg[j] = %(load_valid)sfloat(query[d])%(query_scale)s%(load_else)s;
        }
        const int score_tile = length <= 512 ? 16 : 128;
        const int first=Stage==1?blockIdx.y*score_tile:0;
        const int end=Stage==1?min(length,first+score_tile):length;
        for (int tile=first; tile<end; tile+=Threads/16) {
            const int pos = tile + subgroup;
            float score = 0.f;
            if (pos < length) {
                #pragma unroll
                for (int j=0;j<%(tile)d/16;++j) {
                    int d=j*16+lane;
                    %(guard)s score += qreg[j] * float(key[pos*dim+d]);
                }
            }
            for (int offset=8; offset; offset>>=1) score += __shfl_down(score, offset, 16);
            if (pos < length && lane == 0) {
                %(score_scale)s
                %(apply_mask)s
                if (Stage==1) global_scores[pos] = score;
                else scores[pos] = score;
            }
        }
        if (Stage==1) return;
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int i=tid; i<length; i+=Threads) maximum = fmaxf(maximum, scores[i]);
    for (int offset=16; offset; offset>>=1) maximum = fmaxf(maximum, __shfl_down(maximum,offset,32));
    if (tid %% 32 == 0) maxima[tid/32] = maximum;
    __syncthreads();
    maximum = maxima[0];
    #pragma unroll
    for (int i=1; i<Groups; ++i) maximum = fmaxf(maximum,maxima[i]);
    %(max_shift)s
    float sum = 0.f;
    for (int i=tid; i<length; i+=Threads) {
        const float w = expf(scores[i]-maximum);
        scores[i] = w;
        sum += w;
    }
    for (int offset=16; offset; offset>>=1) sum += __shfl_down(sum,offset,32);
    if (tid %% 32 == 0) sums[tid/32] = sum;
    __syncthreads();
    sum = sums[0];
    #pragma unroll
    for (int i=1; i<Groups; ++i) sum += sums[i];
    const float inverse = %(inv_expr)s;
    for (int i=tid; i<length; i+=Threads) scores[i] *= inverse;
    __syncthreads();
    if (Stage==2 || Stage==3) {
        // Each channel tile uses Groups logical warps to consume the
        // complete normalized row. Keep masked 0*nonfinite products.
        __shared__ float partials[Threads];
        const int channel=blockIdx.y*32+tid%%32;
        float z=0.f;
        if (channel<dim)
            for (int pos=tid/32;pos<length;pos+=Groups) z+=scores[pos]*float(value[pos*dim+channel]);
        partials[tid]=z;
        __syncthreads();
        if (tid<32 && channel<dim) {
            for (int i=1;i<Groups;++i) z+=partials[i*32+tid];
            output[uint64_t(blockIdx.x)*dim+channel]=out0_type(z);
        }
    } else if (tid < dim) {
        float z=0.f;
        for (int pos=0;pos<length;++pos) z+=scores[pos]*float(value[pos*dim+tid]);
        output[uint64_t(blockIdx.x)*dim+tid]=out0_type(z);
    }
    return;
}
''' % dict(query_scale=query_scale, score_scale=score_scale, mask_args=mask_args, apply_mask=apply_mask,
           width=width, tile=tile, load_valid=load_valid, load_else=load_else,
           max_shift=max_shift, inv_expr=inv_expr,
           guard='' if exact else 'if (d<dim)')
    variants = ((1,'scores',256), (2,'values',256)) if split else ((0,'direct',256), (3,'fused',1024))
    return ''.join(kernel.replace('FUNCTION','hip_single_query_'+name).replace('STAGE',str(stage))
                   .replace('BLOCK',str(block)) for stage,name,block in variants) + host


_CODE_HEADER = '#include <cstdint>\n#include <cmath>\n#include <hip/hip_runtime.h>'


@lru_cache(maxsize=160)
def _prepared(header, source):
    # Shape extents and tensor addresses are read on each launch. Reuse the
    # prepared source/entry, not a JIT key or graph specialized to cache length.
    return jt.compile_code(cuda_header=header, cuda_src=source, backend='rocm')


def inference(q, k, v, **kw):
    geometry = _geometry(q, k, v, **kw)
    if geometry is None:
        return None
    return _launch(q, k, v, kw.get('attn_mask'), geometry)


def pending_decode(q, k, v, *, scale, enable_gqa):
    """Keep KV projections and updates lazy when the eager launch declines."""
    from jittor.nn.functional.attention import _repeated_heads

    if not all(isinstance(t, jt.Var) for t in (q, k, v)):
        return None
    if not enable_gqa and k._producer_name() in ('clone', 'reshape') \
            and v._producer_name() in ('clone', 'reshape'):
        repeated_k, repeated_v = _repeated_heads(k), _repeated_heads(v)
        if repeated_k is not None and repeated_v is not None and repeated_k[1] == repeated_v[1]:
            k, v, enable_gqa = repeated_k[0], repeated_v[0], True
    geometry = _geometry(q, k, v, scale=scale, enable_gqa=enable_gqa,
                         allow_reduced_precision=True)
    if geometry is None:
        return None
    return _launch(q, k, v, None, geometry)


def _launch(q, k, v, mask, geometry):
    inputs = [q, k, v]
    if mask is not None:
        inputs.append(mask)
    inputs = [value if value._storage_is_contiguous() else value.contiguous() for value in inputs]
    batch, heads = q.shape[:2]
    length = k.shape[2]
    # For short rows, recompute the dot products per output-channel tile
    # and consume probabilities directly from LDS. This both fills more CUs
    # and avoids the score workspace and second launch. Keep independent
    # score tiles for long rows where recomputation is more expensive.
    split = length > 512 and batch*heads*length <= (1<<23)
    width = q.shape[-1]
    source = _source(*geometry, split, (width + 15) // 16 * 16, width % 16 == 0)
    shape = [q.shape, (batch * heads, length)] if split else q.shape
    dtype = [q.dtype, 'float32'] if split else q.dtype
    if jt.code is jt._native_code:
        out = _prepared(_CODE_HEADER, source)(shape, dtype, inputs)
    else:
        out = jt.code(shape, dtype, inputs, cuda_header=_CODE_HEADER,
                      cuda_src=source, backend='rocm')
    return _stop_grad_outputs(out[0] if split else out)
