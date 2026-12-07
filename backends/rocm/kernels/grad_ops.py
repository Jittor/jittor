"""Bounded multi-tensor gradient L2 norm and clipping scale kernels for ROCm."""
from functools import lru_cache

import jittor as jt
from jittor._core.dtypes import var_dtype_name
from jittor._runtime import step_capture
from jittor._runtime.core_api import _stop_grad_outputs

# The largest by-value HIP launch argument (the scale batch) is 3 KiB.
_CHUNK = 128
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
    const unsigned lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    __shared__ float sums[8];
    for (unsigned delta = warpSize / 2; delta; delta >>= 1)
        value += __shfl_down(value, delta);
    if (lane == 0) sums[wave] = value;
    __syncthreads();
    if (wave == 0) {
        value = lane < blockDim.x / warpSize ? sums[lane] : 0.f;
        for (unsigned delta = warpSize / 2; delta; delta >>= 1)
            value += __shfl_down(value, delta);
    }
    return value;
}

__global__ static void __launch_bounds__(256) hip_finish_grad_norm(const float* partial, float* out, unsigned n) {
    float sum = 0.f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) sum += partial[i];
    sum = hip_grad_norm_block_sum(sum);
    if (threadIdx.x == 0) *out = sum;
    return;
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
__global__ static void __launch_bounds__(256) scale_clip_gradients(const S* coefficient, ClipScaleBatch<T, N> batch) {
    const unsigned tensor = blockIdx.y;
    // The portable updater casts the coefficient to the gradient dtype first.
    const float scale = float(T(float(*coefficient)));
    const auto* source = batch.source[tensor];
    auto* result = batch.result[tensor];
    const uint64_t start = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t step = uint64_t(gridDim.x) * blockDim.x;
    const uint64_t size = batch.sizes[tensor];
    constexpr unsigned pack = 16 / sizeof(T);
    if (((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(result)) & 15) == 0) {
        const uint64_t packs = size / pack;
        for (uint64_t i = start; i < packs; i += step) {
            alignas(16) T values[pack];
            __builtin_memcpy(values, __builtin_assume_aligned(source + i * pack, 16), 16);
            #pragma unroll
            for (unsigned j = 0; j < pack; ++j) values[j] = T(float(values[j]) * scale);
            __builtin_memcpy(__builtin_assume_aligned(result + i * pack, 16), values, 16);
        }
        for (uint64_t i = packs * pack + start; i < size; i += step)
            result[i] = T(float(source[i]) * scale);
    } else {
        for (uint64_t i = start; i < size; i += step)
            result[i] = T(float(source[i]) * scale);
    }
    return;
}
}
'''


def _eligible(grads, dtypes):
    # Exclude differentiable, distributed/mixed-device and unusual storage
    # contracts. Repeated operands are intentionally counted once per input.
    if not isinstance(grads, (tuple, list)) or len(grads) < 2 or jt.flags.amp_reg:
        return False
    device = jt.current_device()
    no_grad = jt.flags.no_grad
    for g in grads:
        if (not isinstance(g, jt.Var) or (not no_grad and g.requires_grad)
                or var_dtype_name(g) not in dtypes or not g._storage_is_contiguous()
                or getattr(g, '_jittor_torch_force_cpu', False)):
            return False
        index = g.device_id
        if index >= 0 and index != device:
            return False
    return jt.core.dispatch_context(grads) == ('rocm', device)


def supported_l2_squared(grads):
    return _eligible(grads, {'float32'})


def supports_narrow(grads):
    return (_eligible(grads, _DTYPES)
            and any(var_dtype_name(g) != 'float32' for g in grads))


_NORM_PARTIALS = r'''
__global__ static void __launch_bounds__(256) hip_norm_partials(HipNormInputs<in0_type, %(count)d> args, float* output) {
    const unsigned input = blockIdx.y;
    const uint64_t size = args.size[input];
    const auto* x = args.ptr[input];
    float values[8] = {};
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    for (uint64_t base = uint64_t(blockIdx.x) * %(tile)d; base < size; base += uint64_t(gridDim.x) * %(tile)d) {
        if (aligned && sizeof(in0_type) == 4 && size - base >= %(tile)d) {
            #pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                alignas(16) in0_type pack[4];
                const auto* p = x + base + 4 * (threadIdx.x + k * 256);
                __builtin_memcpy(pack, __builtin_assume_aligned(p, 16), 16);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float value = float(pack[j]);
                    values[k * 4 + j] += value * value;
                }
            }
        } else {
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const uint64_t index = base + j * 256 + threadIdx.x;
                if (index < size) {
                    const float value = float(x[index]);
                    values[j] += value * value;
                }
            }
        }
    }
    float total = ((values[0]+values[1])+(values[2]+values[3]))
                + ((values[4]+values[5])+(values[6]+values[7]));
    total = hip_grad_norm_block_sum(total);
    if (threadIdx.x == 0) output[input * gridDim.x + blockIdx.x] = total;
    return;
}
'''


def _norm_launch(count, partial, pointers, lengths):
    return f'''
HipNormInputs<in0_type, {count}> args{{{{{pointers}}}, {{{lengths}}}}};
const unsigned blocks = {partial}->num / {count};
hip_norm_partials<<<dim3(blocks,{count}),256>>>(args,{partial}_p);
CHECK(hipGetLastError()==hipSuccess);
'''


@lru_cache(maxsize=_CHUNK)
def _norm_source(count, finish):
    pointers = ', '.join(f'in{i}_p' for i in range(count))
    lengths = ', '.join(f'uint64_t(in{i}->num)' for i in range(count))
    return (_NORM_PARTIALS % dict(count=count, tile=_TILE)
            + _norm_launch(count, 'out1' if finish else 'out0', pointers, lengths)
            + ('hip_finish_grad_norm<<<1,256>>>(out1_p,out0_p,out1->num);\n'
               'CHECK(hipGetLastError()==hipSuccess);' if finish else ''))


@lru_cache(maxsize=_CHUNK)
def _clip_l2_source(count):
    # The second pass reduces a small L2-resident workspace per block, then
    # applies the same coefficient to a tile. No extra scalar op or readback.
    partial = f'out{count + 1}'
    srcs = ', '.join(f'in{i}_p' for i in range(count))
    dsts = ', '.join(f'out{i + 1}_p' for i in range(count))
    sizes = ', '.join(f'uint64_t(in{i}->num)' for i in range(count))
    scale = f'''
namespace jittor {{
template<int N> struct HipClipBatch {{
    HipNormInputs<float, N> inputs;
    float* outputs[N];
}};

__global__ static void __launch_bounds__(256) hip_clip_l2_scale(
        HipClipBatch<{count}> batch, const float* partials, unsigned n,
        float limit, float* norm) {{
    float sum = 0.f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
        sum += partials[i];
    sum = hip_grad_norm_block_sum(sum);
    __shared__ float coefficient;
    if (threadIdx.x == 0) {{
        const float total = sqrtf(sum);
        const float raw = limit / (total + 1e-6f);
        coefficient = raw > 1.f ? 1.f : raw; // Preserve NaN.
        if (blockIdx.x == 0 && blockIdx.y == 0) *norm = total;
    }}
    __syncthreads();
    const auto* src = batch.inputs.ptr[blockIdx.y];
    auto* dst = batch.outputs[blockIdx.y];
    const auto size = batch.inputs.size[blockIdx.y];
    const auto start = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto step = uint64_t(gridDim.x) * blockDim.x;
    for (auto i = start; i < size; i += step)
        dst[i] = src[i] * coefficient;
    return;
}}
}}
'''
    partials = _NORM_PARTIALS % dict(count=count, tile=_TILE)
    header = _NORM_HEADER + '\nnamespace jittor {\n' + partials + '}\n' + scale
    return header, _norm_launch(count, partial, srcs, sizes) + f'''
const HipClipBatch<{count}> clip{{args, {{{dsts}}}}};
uint64_t longest = 0;
for (auto n : clip.inputs.size) longest = std::max(longest, n);
const unsigned tiles = std::min<uint64_t>(128, (longest + 2047) / 2048);
hip_clip_l2_scale<<<dim3(tiles, {count}), 256>>>(
    clip, {partial}_p, {partial}->num, float(scalar_args[0]), out0_p);
CHECK(hipGetLastError() == hipSuccess);
'''


@lru_cache(maxsize=2 * _CHUNK)
def _norm_kernel(count, finish):
    return jt.compile_code(cuda_src=_norm_source(count, finish), cuda_header=_NORM_HEADER,
                           backend='rocm')


def _partials(inputs, reduce_all=False):
    blocks = max(1, min(_MAX_BLOCKS, (max(g.numel() for g in inputs) + _TILE - 1) // _TILE))
    shape = (len(inputs), blocks)
    # One workgroup can finish a small workspace without an extra reduction
    # stage. Keep the parallel Jittor reduction for larger workspaces.
    if reduce_all and len(inputs) * blocks <= 8192:
        result, _ = _norm_kernel(len(inputs), True)([(), shape], ['float32'] * 2, inputs)
    else:
        result = _norm_kernel(len(inputs), False)(shape, 'float32', inputs)
        if reduce_all:
            result = result.sum()
    return _stop_grad_outputs(result)


def l2_squared(grads):
    """Read every FP32 gradient directly and sum its squared elements."""
    if not supported_l2_squared(grads):
        return None
    chunks = [_partials(grads[i:i + _CHUNK], reduce_all=True) for i in range(0, len(grads), _CHUNK)]
    return chunks[0] if len(chunks) == 1 else jt.stack(chunks).sum()


def narrow_l2(grads):
    """Torch rounds each tensor norm before taking the norm of the stacked norms."""
    if not supports_narrow(grads):
        return None
    by_dtype = {}
    for grad in grads:
        by_dtype.setdefault(var_dtype_name(grad), []).append(grad)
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
    unsigned blocks = std::min<uint64_t>(256, 1 + (longest - 1) / 1024);
    scale_clip_gradients<in0_type, in1_type, {count}><<<dim3(blocks, {count}), 256>>>(in0_p, batch);
    CHECK(hipGetLastError() == hipSuccess);
}}
'''


@lru_cache(maxsize=_CHUNK)
def _scale_kernel(count):
    return jt.compile_code(cuda_src=_scale_source(count), cuda_header=_SCALE_HEADER,
                           backend='rocm')


def supports_scale(grads, coefficient):
    if (len(grads) < 2 or coefficient.numel() != 1 or var_dtype_name(coefficient) not in _DTYPES
            or jt.flags.amp_reg
            or step_capture.active() or step_capture.tracing() or jt.core.graph_capture_active()):
        return False
    no_grad = jt.flags.no_grad
    if not no_grad and coefficient.requires_grad:
        return False
    nodes = set()
    for grad in grads:
        if ((not no_grad and grad.requires_grad)
                or var_dtype_name(grad) not in _DTYPES or not grad._storage_is_contiguous() or grad._has_view_provenance()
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
        batches.setdefault(var_dtype_name(grad), []).append(grad)
    for dtype, group in batches.items():
        for start in range(0, len(group), _CHUNK):
            chunk = group[start:start + _CHUNK]
            outputs = _scale_kernel(len(chunk))([grad.shape for grad in chunk],
                                               [dtype] * len(chunk), [coefficient, *chunk])
            # Keep version and view-reader behavior in the existing updater.
            for grad, output in zip(chunk, outputs):
                grad.update(output)
    return True
