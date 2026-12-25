"""Strict FP32 training attention with bounded GEMM/row epilogues on HIP.

The canonical memory-efficient Function owns the saved Q/K/V. Do not retain
per-layer scores or probabilities in either custom Function. If another
derivative reaches the backward, recompute its differentiable math formula.
"""
import math
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.amp_context import torch_autocast_active
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime import step_capture
from jittor.nn.functional.attention import (
    _MemoryEfficientAttention, _attention_gradients, _attention_probabilities,
    _attention_scale_factors, _opmath_scope, _softmax_precision, _product,
)


_SCORE_TILE_ELEMENTS = (32 << 20) // 8
_MAX_TILED_GRAPH_BYTES = 384 << 20


def _bool_mask_supported(mask, q, k):
    if mask is None:
        return True
    if not isinstance(mask, jt.Var) or dtype_name(mask.dtype) != 'bool' or not 1 <= mask.ndim <= 4:
        return False
    target = (q.shape[0], q.shape[1], q.shape[2], k.shape[2])
    shape = (1,) * (4 - mask.ndim) + tuple(mask.shape)
    return all(n == 1 or n == extent for n, extent in zip(shape, target))


def _query_tile_count(q, k, v, scale):
    # Keep the full key and value ranges. Only independent FP32 query rows
    # may be split, and the native backward must fit two score buffers.
    if (type(scale) not in (float, int) or not -1.0 <= scale <= 1.0
            or any(dtype_name(x.dtype) != 'float32' for x in (q, k, v))):
        return 0
    batch, heads, queries, channels = q.shape
    keys, value_channels = v.shape[2:]
    matrices = batch * heads
    max_rows = min(_SCORE_TILE_ELEMENTS // keys, (1 << 26) // (matrices * keys))
    if max_rows == 0:
        return 0
    count = (queries + max_rows - 1) // max_rows
    if not 2 <= count <= 4:
        return 0
    smallest = queries // count
    largest = (queries + count - 1) // count
    if smallest < 256 or matrices * smallest * keys < (1 << 17):
        return 0
    # Packed FP32 operands can need a temporary for each active native head.
    # Use the forward head capacity as a conservative staging bound for both
    # passes, and include the outer graph's partial results and gradients.
    capacity = min(matrices, (32 << 20) // (4 * smallest * keys))
    staging = capacity * (largest + keys) * (channels + value_channels)
    outputs = matrices * queries * value_channels
    graph = (count + 3) * (q.numel() + k.numel() + v.numel() + outputs)
    return count if 4 * (staging + graph) <= _MAX_TILED_GRAPH_BYTES else 0


def supported(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    if (type(is_causal) is not bool or (jt.flags.amp_reg and not torch_autocast_active())
            or jt.core.graph_capture_active() or type(scale) not in (float,int)
            or not math.isfinite(scale) or abs(scale)>3.4028234663852886e38
            or not all(isinstance(x,jt.Var) and x.ndim==4 for x in (q,k,v))):
        return False
    dtype=dtype_name(q.dtype)
    # Grouped-query math widens K/V before repeating heads. Their expanded
    # gradients must keep that dtype until the shared-head reduction.
    if dtype not in ('float32', 'float16', 'bfloat16') or any(
            dtype_name(x.dtype) not in (dtype, 'float32') for x in (k, v)):
        return False
    # Native staging tiles per active head capacity (bounded by the 32 MiB
    # score tile), so narrow and FP32 operands share the same element budget.
    max_elements = 1 << 26
    b,h,lq,dim=q.shape
    if (q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3] or dim != k.shape[3]
            or not all(n>0 for n in (b,h,lq)) or not 1<=k.shape[2]<=4096
            or dim <= 0 or v.shape[3] <= 0
            or b*h*lq*k.shape[2] < (1 << 17)):
        return False
    if lq*k.shape[2] > _SCORE_TILE_ELEMENTS or b*h*lq*k.shape[2] > max_elements:
        if (is_causal or attn_mask is not None
                or not _query_tile_count(q, k, v, scale)):
            return False
    # In addition to the native 32 MiB score tile, bound the potentially
    # widened/packed Q/K/V and dO operands. Decline atypical cross-attention
    # geometries with few query rows and enormous K/V matrices.
    if q.numel()+k.numel()+v.numel()+b*h*lq*v.shape[3] > max_elements:
        return False
    if not _bool_mask_supported(attn_mask, q, k):
        return False
    return hasattr(get_library_ops('hipblas'), 'hipblas_attention_rows')


def _dense(x):
    return x if x._storage_is_contiguous() else x.contiguous()


def _mask_args(mask):
    if mask is None:
        return []
    if mask.ndim < 4:
        mask = jt.ops.reshape(mask, (1,) * (4 - mask.ndim) + tuple(mask.shape))
    return [_dense(mask)]


def _compute(a, b, v, dy, causal, mask=None):
    # A small contiguous Q/K/V copy is permitted; the large score workspace
    # is privately tiled by the SDK op across independent batch/head entries.
    gs=[] if dy is None else [_dense(dy)]
    return get_library_ops('hipblas').hipblas_attention_rows(
        _dense(a),_dense(b),_dense(v),gs,causal,1.,1.,_mask_args(mask))


def _narrow(tensor):
    return dtype_name(tensor.dtype) in ('float16','bfloat16')


def _pack_original_views():
    # The native pack amortizes its staging allocations under StepCapture.
    # Eager retains the existing graph-owned conversion/elementwise fusion;
    # only construct the packed owner when building a replayable step.
    return step_capture.tracing() or step_capture.active()


def _use_packed_operands(q,k,v,dy=None):
    # Capturing FP32 strided storage retains the same row math but does not
    # need graph-owned copies of each view and a separate scaling tensor.
    # Leave existing eager and already-dense FP32 owner's policy unchanged.
    return _pack_original_views() and (_narrow(q) or (
        dtype_name(q.dtype) == 'float32' and any(
            not t._storage_is_contiguous() for t in (q,k,v,dy) if t is not None)))


def _packed_compute(q,k,v,dy,causal,scale,mask=None):
    # The canonical scale policy widens first and splits expanding FP32 scales.
    # No score, weight or GEMM product is rounded to narrow storage.
    if abs(scale)>1.:
        ks=math.sqrt(abs(scale))
        qs=-ks if scale<0 else ks
    else:
        qs,ks=scale,1.
    gs=[] if dy is None else [dy]
    return get_library_ops('hipblas').hipblas_attention_rows(q,k,v,gs,causal,qs,ks,_mask_args(mask))


def _operands(q,k,scale):
    wide_q,wide_k=_softmax_precision(q),_softmax_precision(k)
    qs,ks=_attention_scale_factors(wide_q,scale)
    return wide_q*qs, wide_k if ks==1.0 else wide_k*ks, qs, ks


def _short_fp32_rows(q, k, v, causal, mask):
    """Use a full batch of short rows without the native 32 MiB tiling.

    The score tensors belong to this invocation only. No probability is
    retained by the training tape. Limit their expansion and byte size;
    long attention continues to use the bounded native workspace.
    """
    if (causal or mask is not None or jt.flags.float32_matmul_precision != 'highest'
            or not all(dtype_name(t.dtype) == 'float32' for t in (q, k, v))):
        return False
    b, h, m, d = q.shape
    n, dv = v.shape[2:]
    # Full-batch GEMMs amortize launch and workspace costs only for large
    # score batches. Small batches are faster with the native in-place rows.
    # Four floats per lane cover 256 aligned columns or up to 252 columns
    # with a row-dependent leading partial pack.
    if not (0 < m <= 256 and 0 < n <= (256 if n % 4 == 0 else 252)
            and 0 < d <= 128 and 0 < dv <= 128
            and (1 << 23) <= b*h*m*n <= (32 << 20)):
        return False
    from .triton_causal import _device_arch
    backend, device = jt.core.dispatch_context([q, k, v])
    return backend == 'rocm' and device >= 0 and _device_arch(device) == 'gfx928'


@lru_cache(maxsize=64)
def _short_row_source(width, project):
    # One complete wave per row. For an odd width, round the address down
    # to a float4 boundary and use scalar IO only for the two edge packs.
    # No lane reads or writes across a logical row boundary.
    return r'''
__global__ __launch_bounds__(256) static void short_attention_rows(
        const float* __restrict__ x, const float* __restrict__ p,
        float* __restrict__ y, unsigned rows) {
    constexpr unsigned width = @WIDTH@;
    constexpr bool project = @PROJECT@;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 64;
    const unsigned base = row * width;
    const unsigned misalign = base % 4;
    const int col = int(lane * 4) - int(misalign);
    const uintptr_t pointers = reinterpret_cast<uintptr_t>(x) |
        reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(y);
    const bool whole = !(pointers & 15) && col >= 0 && col + 3 < int(width);
    using Pack = float __attribute__((ext_vector_type(4)));
    Pack a{}, g{};
    if (whole) {
        a = *reinterpret_cast<const Pack*>((project ? p : x) + base + col);
        if (project) g = *reinterpret_cast<const Pack*>(x + base + col);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool valid = unsigned(col + i) < width;
            a[i] = valid ? (project ? p : x)[base + col + i] : (project ? 0.f : -INFINITY);
            if (project) g[i] = valid ? x[base + col + i] : 0.f;
        }
    }
    if (!project) {
        float mx = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
        bool nan = isnan(a[0]) || isnan(a[1]) || isnan(a[2]) || isnan(a[3]);
        for (int step = 32; step; step >>= 1) mx = fmaxf(mx, __shfl_down(mx, step, 64));
        mx = __shfl(mx, 0, 64);
        const bool any_nan = __any(nan);
        if (mx == -INFINITY) mx = 0.f;
        if (mx == INFINITY || any_nan) mx = NAN;
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = expf(a[i] - mx);
    }
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) total += project ? a[i] * g[i] : a[i];
    for (int step = 32; step; step >>= 1) total += __shfl_down(total, step, 64);
    total = __shfl(total, 0, 64);
    const float inv = project ? 0.f : __frcp_rn(total > 0.f ? total : 1.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = project ? a[i] * (g[i] - total) : a[i] * inv;
    if (whole) *reinterpret_cast<Pack*>(y + base + col) = a;
    else {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (unsigned(col + i) < width) y[base + col + i] = a[i];
    }
    return;
}
const unsigned rows = out0->num / @WIDTH@;
short_attention_rows<<<(rows+3)/4,256>>>(in0_p, @PROB@, out0_p, rows);
CHECK(hipGetLastError() == hipSuccess);
'''.replace('@WIDTH@', str(width)).replace('@PROJECT@', str(project).lower()).replace(
        '@PROB@', 'in1_p' if project else 'nullptr')


def _short_row(x, p=None):
    width = x.shape[-1]
    return jt.code(x.shape, 'float32', [x] if p is None else [x, p],
                   cuda_header='#include <hip/hip_runtime.h>\n#include <stdint.h>',
                   cuda_src=_short_row_source(width, p is not None), backend='rocm')


def _short_compute(q, k, v, dy, scale):
    a, b, qs, ks = _operands(q, k, scale)
    # hipBLAS assumes contiguous matrices and equally spaced batches.
    # Pack each reused operand once, rather than letting each GEMM insert
    # its own contiguous conversion (especially K/V in the backward).
    a, b, v = map(_dense, (a, b, v))
    p = _short_row(_product(a, b, trans_b=True))
    if dy is None:
        return _product(p, v)
    dy = _dense(dy)
    dv = _product(p, dy, trans_a=True)
    ds = _short_row(_product(dy, v, trans_b=True), p)
    dq = _product(ds, b) * qs
    dk = _product(ds, a, trans_a=True)
    return dq, dk if ks == 1. else dk * ks, dv


class _Backward(jt.Function):
    def __init__(self, scale, causal, mask=None):
        self.scale, self.causal, self.mask = scale, causal, mask

    def _run_call(self,q,k,v,dout):
        if (_use_packed_operands(q,k,v,dout)
                and dtype_name(dout.dtype) in ('float32','float16','bfloat16')):
            self.raw_saved=tuple(jt.ops.reshape(t,t.shape) for t in (q,k,v,dout))
        return super()._run_call(q,k,v,dout)

    def execute(self,q,k,v,dout):
        self.saved = q,k,v,dout
        with _opmath_scope(q):
            if _short_fp32_rows(q, k, v, self.causal, self.mask) and dtype_name(dout.dtype) == 'float32':
                if hasattr(self, 'raw_saved'):
                    self.saved = self.raw_saved
                    del self.raw_saved
                return _short_compute(*self.saved, self.scale)
            if ((hasattr(self,'raw_saved') or _use_packed_operands(q,k,v,dout))
                    and dtype_name(dout.dtype) in ('float32','float16','bfloat16')):
                if hasattr(self,'raw_saved'):
                    self.saved=self.raw_saved
                    del self.raw_saved
                return _packed_compute(*self.saved,self.causal,self.scale,self.mask)
            a,b,qs,ks=_operands(q,k,self.scale)
            wide_v=_softmax_precision(v)
            dy=dout.cast(wide_v.dtype)
            dq,dk,dv=_compute(a,b,wide_v,dy,self.causal,self.mask)
            dq=dq*qs
            if ks!=1.0:
                dk=dk*ks
            return dq.cast(q.dtype),dk.cast(k.dtype),dv.cast(v.dtype)

    def grad(self,hq,hk,hv):
        q,k,v,dout=self.saved
        with jt.enable_grad(),_opmath_scope(q):
            p=_attention_probabilities(q,k,self.mask,self.causal,self.scale)
            first=_attention_gradients(q,k,v,p,dout,self.scale)
            terms=[(g*h).sum() for g,h in zip(first,(hq,hk,hv)) if h is not None]
            if not terms:
                return None,None,None,None
            return tuple(jt.grad(sum(terms),[q,k,v,dout],retain_graph=True))


class _Training(_MemoryEfficientAttention):
    def execute(self,q,k,v,attn_mask,is_causal,scale):
        self.attn_mask,self.is_causal,self.scale=attn_mask,is_causal,scale
        with _opmath_scope(q):
            source=getattr(self,'saved',(q,k,v))
            if _short_fp32_rows(*source, is_causal, attn_mask):
                return _short_compute(*source, None, scale)
            if _use_packed_operands(*source):
                return _packed_compute(*source,None,is_causal,scale,attn_mask)[0]
            a,b,_,_=_operands(q,k,scale)
            return _compute(a,b,_softmax_precision(v),None,is_causal,attn_mask)[0].cast(q.dtype)

    def grad(self,dout):
        q,k,v=self.saved
        first=_Backward(self.scale,self.is_causal,self.attn_mask)(q,k,v,dout)
        return tuple(first)+(None,None,None)


def training(q,k,v,*,attn_mask=None,is_causal=False,scale=None):
    if (attn_mask is None and not is_causal
            and (q.shape[2] * k.shape[2] > _SCORE_TILE_ELEMENTS
                 or q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] > (1 << 26))):
        count = _query_tile_count(q, k, v, scale)
        if count:
            # Concat restores the logical shape. The ordinary tape sums each
            # tile's FP32 K/V gradients and keeps the existing HVP owner.
            queries = q.shape[2]
            return jt.concat([
                _Training.apply(q[..., i * queries // count:(i + 1) * queries // count, :],
                                k, v, None, False, float(scale))
                for i in range(count)
            ], dim=-2)
    return _Training.apply(q,k,v,attn_mask,is_causal,float(scale))
