"""FP32 inclusive scan for ordered affine composition on ROCm."""
from functools import lru_cache
from math import prod

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


_HEADER = r'''
#include <hip/hip_runtime.h>
namespace jittor {

__device__ static void compose_affine_prefix(float* scale, float* bias, int dst, int src) {
    const float right_scale = scale[dst];
    scale[dst] = __fmul_rn(scale[src], right_scale);
    bias[dst] = __fadd_rn(__fmul_rn(right_scale, bias[src]), bias[dst]);
    return;
}

template<unsigned affine_lanes, unsigned pack = 1>
__global__ __launch_bounds__(256) static void affine_prefix_rows(const float* in_scale, const float* in_bias,
    float* out_scale, float* out_bias, unsigned rows, unsigned length, unsigned inner) {
    extern __shared__ __align__(16) float storage[];
    const unsigned tile_size = length * affine_lanes;
    float* scale = storage;
    float* bias = storage + tile_size;
    for (unsigned i = threadIdx.x * pack; i < tile_size; i += blockDim.x * pack) {
        const unsigned lane = i % affine_lanes;
        const unsigned time = i / affine_lanes;
        const unsigned row = blockIdx.x * affine_lanes + lane;
        if (row < rows) {
            const unsigned pos = (row / inner * length + time) * inner + row % inner;
            if constexpr (pack == 4) {
                *reinterpret_cast<float4*>(scale + i) = *reinterpret_cast<const float4*>(in_scale + pos);
                *reinterpret_cast<float4*>(bias + i) = *reinterpret_cast<const float4*>(in_bias + pos);
            } else {
                scale[i] = in_scale[pos];
                bias[i] = in_bias[pos];
            }
        } else {
            #pragma unroll
            for (unsigned j = 0; j < pack; ++j) {
                scale[i + j] = 1.0f;
                bias[i + j] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Form adjacent pair aggregates and then fill the intervening prefixes.
    // Each level uses the same group ordering as the tensor prefix tree.
    unsigned half = 1;
    for (; half * 2 <= length; half *= 2) {
        unsigned active = length / (half * 2) * affine_lanes;
        for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
            const unsigned dst = ((i / affine_lanes + 1) * 2 * half - 1) * affine_lanes + i % affine_lanes;
            compose_affine_prefix(scale, bias, dst, dst - half * affine_lanes);
        }
        __syncthreads();
    }
    // No destination exists until the third branch. Starting there
    // avoids full workgroup barriers that would not publish any updates.
    while (half > 1 && length / half < 3) half /= 2;
    for (; half > 0; half /= 2) {
        unsigned branches = length / half;
        unsigned active = (branches - 1) / 2 * affine_lanes;
        for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
            const unsigned dst = ((2 * (i / affine_lanes + 1) + 1) * half - 1) * affine_lanes + i % affine_lanes;
            compose_affine_prefix(scale, bias, dst, dst - half * affine_lanes);
        }
        __syncthreads();
    }
    for (unsigned i = threadIdx.x * pack; i < tile_size; i += blockDim.x * pack) {
        const unsigned lane = i % affine_lanes;
        const unsigned time = i / affine_lanes;
        const unsigned row = blockIdx.x * affine_lanes + lane;
        if (row < rows) {
            const unsigned pos = (row / inner * length + time) * inner + row % inner;
            if constexpr (pack == 4) {
                *reinterpret_cast<float4*>(out_scale + pos) = *reinterpret_cast<const float4*>(scale + i);
                *reinterpret_cast<float4*>(out_bias + pos) = *reinterpret_cast<const float4*>(bias + i);
            } else {
                out_scale[pos] = scale[i];
                out_bias[pos] = bias[i];
            }
        }
    }
    return;
}
}
'''


@lru_cache(maxsize=16)
def _source(dim, narrow_tile):
    return f'''
const unsigned length = in0->shape[{dim}];
unsigned inner = 1;
for (unsigned i = {dim}+1; i < in0->shape.size(); ++i)
    inner *= in0->shape[i];
const unsigned rows = in0->num / length;
// Narrower row tiles for medium-length scans reduce LDS per block
// while aligning each tile with the contiguous inner dimension.
if ({'true' if narrow_tile else 'false'} && length > 32 && length <= 64 && inner % 16 == 0 && rows >= 4096) {{
    const auto addresses = reinterpret_cast<uintptr_t>(in0_p) | reinterpret_cast<uintptr_t>(in1_p)
        | reinterpret_cast<uintptr_t>(out0_p) | reinterpret_cast<uintptr_t>(out1_p);
    if ((addresses & 15) == 0)
        affine_prefix_rows<16, 4><<<(rows+15)/16, 256, 2 * 16 * length * sizeof(float)>>>(
            in0_p, in1_p, out0_p, out1_p, rows, length, inner);
    else
        affine_prefix_rows<16><<<(rows+15)/16, 256, 2 * 16 * length * sizeof(float)>>>(
            in0_p, in1_p, out0_p, out1_p, rows, length, inner);
}} else {{
    affine_prefix_rows<32><<<(rows+31)/32, 256, 2 * 32 * length * sizeof(float)>>>(
        in0_p, in1_p, out0_p, out1_p, rows, length, inner);
}}
CHECK(hipGetLastError() == hipSuccess);
'''



class _Coefficients:
    """Inline a bounded FP32 product/exp tree over compact broadcasts."""
    def __init__(self, shape):
        self.shape = shape
        self.inputs = []
        self.ids = {}
        self.work = 0

    def emit(self, v, depth=0):
        if depth < 4 and not v.is_finished and tuple(v.shape) == self.shape:
            op = v._producer_op()
            if op not in ('binary.multiply', 'unary.exp', 'broadcast_to'):
                return self.leaf(v, self.shape)
            args = v._inputs()
            if op == 'binary.multiply' and len(args) == 2 and all(
                    a.dtype == v.dtype and tuple(a.shape) == self.shape for a in args):
                self.work += 1
                return f'__fmul_rn({self.emit(args[0], depth+1)}, {self.emit(args[1], depth+1)})'
            if (op == 'unary.exp' and len(args) == 1 and args[0].dtype == v.dtype
                    and tuple(args[0].shape) == self.shape):
                self.work += 1
                return f'expf({self.emit(args[0], depth+1)})'
            if op == 'broadcast_to' and len(args) == 1 and args[0].dtype == v.dtype:
                source = args[0]
                pad = len(self.shape) - source.ndim
                if pad >= 0:
                    dims = (1,) * pad + tuple(source.shape)
                    strides = (0,) * pad + tuple(source._storage_strides())
                    mapping = tuple(s if n != 1 else 0 for s, n in zip(strides, dims))
                    if all(a == b or a == 1 for a, b in zip(dims, self.shape)) and all(
                            n == 1 or a == b for n, a, b in zip(self.shape, mapping, v._storage_strides())):
                        self.work += 1
                        return self.leaf(source, dims)
        return self.leaf(v, self.shape)

    def leaf(self, v, dims):
        key = v.id
        if key not in self.ids:
            self.ids[key] = len(self.inputs)
            self.inputs.append(v)
        index = self.ids[key]
        terms = []
        for i, n in enumerate(dims):
            if n != 1:
                stride = prod(dims[i+1:])
                div = prod(self.shape[i+1:])
                terms.append(f'((pos/{div}u)%{n}u)*{stride}u')
        return f'p{index}[{"+".join(terms) or "0"}]'


@lru_cache(maxsize=64)
def _fused_source(dim, shape, expr_a, expr_b, ninputs):
    # The scan keeps its existing ordered prefix tree. Only the initial
    # coefficient loads differ; all output lanes still use aligned stores.
    args = ', '.join(f'const float* p{i}' for i in range(ninputs))
    header = _HEADER.replace('const float* in_scale, const float* in_bias,', args + ',')
    start = header.index('            const unsigned pos =')
    end = header.index('\n        } else {', start)
    header = header[:start] + f'''            #pragma unroll
            for (unsigned j = 0; j < pack; ++j) {{
                const unsigned pos = (row / inner * length + time) * inner + row % inner + j;
                scale[i + j] = {expr_a};
                bias[i + j] = {expr_b};
            }}''' + header[end:]
    rows = prod(shape) // shape[dim]
    length = shape[dim]
    inner = prod(shape[dim+1:])
    pointers = ', '.join(f'in{i}_p' for i in range(ninputs))
    source = f'''
    if (((reinterpret_cast<uintptr_t>(out0_p) | reinterpret_cast<uintptr_t>(out1_p)) & 15) == 0)
        affine_prefix_rows<16, 4><<<{rows//16}, 256, {2*16*length*4}>>>(
            {pointers}, out0_p, out1_p, {rows}, {length}, {inner});
    else
        affine_prefix_rows<16, 1><<<{rows//16}, 256, {2*16*length*4}>>>(
            {pointers}, out0_p, out1_p, {rows}, {length}, {inner});
    CHECK(hipGetLastError() == hipSuccess);'''
    return header, source


def _fused_scan(scale, bias, dim):
    shape = tuple(scale.shape)
    if (not jt.flags.keep_graph or prod(shape[dim+1:]) % 16
            or not 32 < shape[dim] <= 64 or scale.numel() < 262144):
        return None
    plan = _Coefficients(shape)
    a = plan.emit(scale)
    b = plan.emit(bias)
    if (plan.work < 3 or len(plan.inputs) > 6
            or sum(v.numel() for v in plan.inputs) >= scale.numel()
            or any(v.placement_backend not in (-1, 3) or v.device_id not in (-1, scale.device_id)
                   for v in plan.inputs)):
        return None
    inputs = [v if v._storage_is_contiguous() else v.contiguous() for v in plan.inputs]
    header, source = _fused_source(dim, shape, a, b, len(inputs))
    return jt.code([shape, shape], [scale.dtype, bias.dtype], inputs, backend='rocm',
                   cuda_header=header, cuda_src=source)


def affine_scan(scale, bias, dim):
    if (jt.flags.amp_reg or not jt.compiler.has_rocm
            or scale.shape != bias.shape
            or dtype_name(scale.dtype) != 'float32' or bias.dtype != scale.dtype
            or not 0 <= dim < scale.ndim or not 2 <= scale.shape[dim] <= 128
            or not 0 < scale.numel() <= 2147483647
            or not scale._storage_is_contiguous() or not bias._storage_is_contiguous()
            or scale._storage_offset() or bias._storage_offset()
            or _output_requires_grad(scale, bias)):
        return None
    backend, device = jt.core.dispatch_context([scale, bias])
    if backend != 'rocm' or device != jt.current_device():
        return None
    from .triton_causal import _device_arch
    narrow_tile = _device_arch(device) == 'gfx928'
    if narrow_tile:
        fused = _fused_scan(scale, bias, dim)
        if fused is not None:
            return tuple(_stop_grad_outputs(fused))
    outputs = jt.code([scale.shape, bias.shape], [scale.dtype, bias.dtype],
                      [scale, bias], backend='rocm', cuda_header=_HEADER,
                      cuda_src=_source(dim, narrow_tile))
    return tuple(_stop_grad_outputs(outputs))
