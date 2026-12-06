"""Bounded multi-tensor gradient L2 norm and clipping scale kernels for ROCm."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime import step_capture
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs

_CHUNK = 32
_TILE = 2048
_MAX_BLOCKS = 1024
_DTYPES = frozenset(('float16', 'bfloat16', 'float32'))

_NORM_HEADER = r'''
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
namespace jittor {
template<class T, int N> struct HipNormInputs { const T* ptr[N]; uint64_t size[N]; };
__device__ static float hip_grad_norm_block_sum(float value) {
    unsigned lane = threadIdx.x % 32, group = threadIdx.x / 32;
    __shared__ float sums[8];
    for (unsigned delta = 16; delta; delta >>= 1)
        value += __shfl_down(value, delta, 32);
    if (lane == 0) sums[group] = value;
    __syncthreads();
    if (group == 0) {
        value = lane < 8 ? sums[lane] : 0.f;
        for (unsigned delta = 16; delta; delta >>= 1)
            value += __shfl_down(value, delta, 32);
    }
    return value;
}
}
'''

_SCALE_HEADER = r'''
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>

namespace jittor {
template<class T, int N> struct ClipScaleBatch {
    const T* source[N];
    T* result[N];
    uint64_t sizes[N];
};

template<class S, class T, int N>
__global__ static void scale_clip_gradients(const S* coefficient, ClipScaleBatch<T, N> batch) {
    const unsigned tensor = blockIdx.y;
    // The portable updater casts the coefficient to the gradient dtype first.
    const float scale = float(T(float(*coefficient)));
    const auto* source = batch.source[tensor];
    auto* result = batch.result[tensor];
    const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < batch.sizes[tensor]; i += step)
        result[i] = T(float(source[i]) * scale);
}
}
'''


def _eligible(grads, dtypes):
    # Exclude differentiable, distributed/mixed-device and unusual storage
    # contracts. Repeated operands are intentionally counted once per input.
    if (not isinstance(grads, (tuple, list)) or len(grads) < 2
            or jt.flags.amp_reg or not all(isinstance(g, jt.Var) for g in grads)
            or _output_requires_grad(grads)):
        return False
    if any(dtype_name(g.dtype) not in dtypes or not g._storage_is_contiguous()
           or getattr(g, '_jittor_torch_force_cpu', False)
           for g in grads):
        return False
    backend, device = jt.core.dispatch_context(grads)
    return (backend == 'rocm' and device == jt.current_device()
            and all(int(g.device_id) < 0 or int(g.device_id) == device for g in grads))


def supported_l2_squared(grads):
    return _eligible(grads, {'float32'})


def supports_narrow(grads):
    return (_eligible(grads, _DTYPES)
            and any(dtype_name(g.dtype) != 'float32' for g in grads))


@lru_cache(maxsize=_CHUNK)
def _norm_source(count):
    pointers = ', '.join(f'in{i}_p' for i in range(count))
    lengths = ', '.join(f'uint64_t(in{i}->num)' for i in range(count))
    return r'''
__global__ static void hip_norm_partials(HipNormInputs<in0_type, %(count)d> args, float* output) {
    const unsigned input = blockIdx.y;
    const uint64_t size = args.size[input];
    const auto* x = args.ptr[input];
    float values[8] = {};
    for (uint64_t base = uint64_t(blockIdx.x) * %(tile)d; base < size; base += uint64_t(gridDim.x) * %(tile)d) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            uint64_t index = base + j * 256 + threadIdx.x;
            if (index < size) {
                float value = float(x[index]);
                values[j] += value * value;
            }
        }
    }
    float total = ((values[0]+values[1])+(values[2]+values[3]))
                + ((values[4]+values[5])+(values[6]+values[7]));
    total = hip_grad_norm_block_sum(total);
    if (threadIdx.x == 0) output[input * gridDim.x + blockIdx.x] = total;
}
HipNormInputs<in0_type, %(count)d> args{{%(pointers)s},{%(lengths)s}};
const unsigned blocks = out0->num / %(count)d;
hip_norm_partials<<<dim3(blocks,%(count)d),256>>>(args,out0_p);
CHECK(hipGetLastError()==hipSuccess);
''' % dict(count=count, pointers=pointers, lengths=lengths, tile=_TILE, max_blocks=_MAX_BLOCKS)


def _partials(inputs):
    blocks = max(1, min(_MAX_BLOCKS, (max(g.numel() for g in inputs) + _TILE - 1) // _TILE))
    return _stop_grad_outputs(jt.code((len(inputs), blocks), 'float32', inputs,
        cuda_header=_NORM_HEADER, cuda_src=_norm_source(len(inputs)), backend='rocm'))


def l2_squared(grads):
    """Read every FP32 gradient directly and sum its squared elements."""
    if not supported_l2_squared(grads):
        return None
    chunks = [_partials(list(grads[i:i + _CHUNK])).sum() for i in range(0, len(grads), _CHUNK)]
    return chunks[0] if len(chunks) == 1 else jt.stack(chunks).sum()


def narrow_l2(grads):
    """Torch rounds each tensor norm before taking the norm of the stacked norms."""
    if not supports_narrow(grads):
        return None
    by_dtype = {}
    for grad in grads:
        by_dtype.setdefault(dtype_name(grad.dtype), []).append(grad)
    chunks = []
    for dtype, values in by_dtype.items():
        for offset in range(0, len(values), _CHUNK):
            partial = _partials(values[offset:offset + _CHUNK])
            norms = jt.sqrt(partial.sum(dim=1)).cast(dtype).float32()
            chunks.append((norms * norms).sum())
    squared = chunks[0] if len(chunks) == 1 else jt.stack(chunks).sum()
    out_dtype = next(iter(by_dtype)) if len(by_dtype) == 1 else 'float32'
    return jt.sqrt(squared).cast(out_dtype)


@lru_cache(maxsize=_CHUNK)
def _scale_source(count):
    inputs = ', '.join(f'in{i + 1}_p' for i in range(count))
    outputs = ', '.join(f'out{i}_p' for i in range(count))
    lengths = ', '.join(f'uint64_t(in{i + 1}->num)' for i in range(count))
    return f'''
ClipScaleBatch<in1_type, {count}> batch{{{{{inputs}}}, {{{outputs}}}, {{{lengths}}}}};
uint64_t longest = 0;
for (auto n : batch.sizes) longest = std::max(longest, n);
if (longest) {{
    unsigned blocks = std::min<uint64_t>(256, 1 + (longest - 1) / 256);
    scale_clip_gradients<in0_type, in1_type, {count}><<<dim3(blocks, {count}), 256>>>(in0_p, batch);
    CHECK(hipGetLastError() == hipSuccess);
}}
'''


def supports_scale(grads, coefficient):
    if (len(grads) < 2 or coefficient.numel() != 1 or dtype_name(coefficient.dtype) not in _DTYPES
            or jt.flags.amp_reg
            or step_capture.active() or step_capture.tracing() or jt.core.graph_capture_active()
            or _output_requires_grad(grads, coefficient)):
        return False
    nodes = set()
    for grad in grads:
        if (dtype_name(grad.dtype) not in _DTYPES or not grad._storage_is_contiguous() or grad._has_view_provenance()
                or grad._storage_offset() or getattr(grad, '_torch_data_owner', None) is not None
                or getattr(grad, '_jittor_torch_force_cpu', False)):
            return False
        node = grad.var_ptr
        if node in nodes:
            return False
        nodes.add(node)
    backend, device = jt.core.dispatch_context([coefficient, *grads])
    return backend == 'rocm' and device == jt.current_device()


def scale(grads, coefficient):
    batches = {}
    for grad in grads:
        batches.setdefault(dtype_name(grad.dtype), []).append(grad)
    for dtype, group in batches.items():
        for start in range(0, len(group), _CHUNK):
            chunk = group[start:start + _CHUNK]
            outputs = jt.code([grad.shape for grad in chunk], [dtype] * len(chunk),
                              [coefficient, *chunk], backend='rocm', cuda_header=_SCALE_HEADER,
                              cuda_src=_scale_source(len(chunk)))
            # Keep version and view-reader behavior in the existing updater.
            for grad, output in zip(chunk, outputs):
                grad.update(output)
    return True
