"""Single-round FP32-opmath hard activations for native HIP inference."""
from functools import lru_cache
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.core_api import _output_requires_grad, _stop_grad_outputs


def supported(x):
    return (isinstance(x, jt.Var) and not jt.flags.amp_reg
            and dtype_name(x.dtype) in ('float32', 'float16', 'bfloat16')
            and 0 < x.numel() <= 2147483647 and not _output_requires_grad(x))


@lru_cache(maxsize=3)
def _source(kind):
    # Widen before forming x+3 and the product, so the narrow intermediate
    # cannot overflow or round a second time. Propagate NaN explicitly (HIP
    # fminf/fmaxf otherwise choose the non-NaN operand). The multiply by 1/6
    # is the same FP32 arithmetic used by the native HIP activation.
    expr = {
        'hardswish': 'value * clipped * (1.f / 6.f)',
        'hardsigmoid': 'clipped * (1.f / 6.f)',
        'silu': 'value / (1.f + expf(-value))',
    }[kind]
    return r'''
    __global__ static void hip_hard_activation(const in0_type* input, out0_type* output, int count) {
        const int64_t stride = int64_t(gridDim.x) * blockDim.x;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
            const float value = float(input[i]);
            const float clipped = fminf(fmaxf(value + 3.f, 0.f), 6.f);
            const float result = isnan(value) ? value : %s;
            output[i] = out0_type(result);
        }
    }
    const int count = out0->num;
    const int blocks = int(std::min<int64_t>((int64_t(count) + 255) / 256, 65535));
    hip_hard_activation<<<blocks, 256>>>(in0_p, out0_p, count);
    CHECK(hipGetLastError() == hipSuccess);
    ''' % expr


def hard_activation(x, kind):
    source = x if x._storage_is_contiguous() else x.contiguous()
    return _stop_grad_outputs(jt.code(x.shape, x.dtype, [source],
        cuda_header='#include <hip/hip_runtime.h>\n#include <algorithm>\n#include <cmath>',
        cuda_src=_source(kind)))


def hardswish(x):
    return hard_activation(x, 'hardswish')


def hardsigmoid(x):
    return hard_activation(x, 'hardsigmoid')


def silu(x):
    # Keep inexpensive activations on the single CodeOp. For large dense
    # operands, constructing the scalar expression lets the ordinary fuser
    # absorb an adjacent consumer (for example the public gate product),
    # without recognizing its caller. The crossover was measured with both
    # standalone and consumer timings, including unaligned element counts.
    if (x.numel() < (1 << 21) or not x._storage_is_contiguous()
            or x._storage_offset()):
        return hard_activation(x, 'silu')
    wide = jt.unary(x, 'float32')
    neg = jt.unary(wide, 'negative')
    denominator = jt.binary(jt.unary(neg, 'exp'), 1., 'add')
    value = jt.binary(wide, denominator, 'divide')
    # The public activation rounds to its own dtype even when the result
    # remains in registers inside the consumer's generated kernel.
    return _stop_grad_outputs(jt.unary(value, dtype_name(x.dtype)))
